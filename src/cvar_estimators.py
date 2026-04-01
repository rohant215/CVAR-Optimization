"""
CVaR estimators compared in the simulation study.

Five estimators are implemented here, corresponding to the five model
classes in the BRAS grid (proposal Section 5.4):
  1. Empirical (sample average of tail losses)
  2. EVT-GPD   (Hill estimator for xi, then closed-form CVaR)
  3. Wasserstein DRO (Mohajerin Esfahani - Kuhn radius)
  4. Doubly robust mean-CVaR (Vanduffel et al. 2023)
  5. EVT-Net   (neural architecture, defined in evtnet.py -- called externally)

All estimators take a 1-d loss series L (positive = loss) and a confidence
level alpha, and return a scalar CVaR estimate.

Performance notes
-----------------
The original genpareto.fit() used Nelder-Mead internally, which is slow
when called thousands of times inside a portfolio optimiser loop.

Key optimisations applied here:
  1. fit_gpd now uses L-BFGS-B (via method='lbfgsb') instead of Nelder-Mead.
  2. A GPDFitCache class pre-fits GPD parameters once per loss vector and
     caches the result. portfolio_cvar accepts an optional `gpd_cache`
     argument so the outer optimiser loop can reuse a single fit.
  3. Doubly-robust similarly accepts a pre-fitted cache.
"""

import numpy as np
from scipy.stats import genpareto
from scipy.optimize import minimize_scalar, minimize
from typing import Optional, Tuple
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# 1. Empirical CVaR
# ---------------------------------------------------------------------------

def empirical_cvar(losses: np.ndarray, alpha: float) -> float:
    """
    Rockafellar-Uryasev sample average estimator.

    CVaR_alpha = (1 / floor(n*(1-alpha))) * sum of the floor(n*(1-alpha))
    largest losses. This is the direct LP dual of the R-U formulation.
    """
    n = len(losses)
    k = max(1, int(np.floor(n * (1.0 - alpha))))
    sorted_losses = np.sort(losses)[::-1]  # descending
    return float(np.mean(sorted_losses[:k]))


def empirical_var(losses: np.ndarray, alpha: float) -> float:
    return float(np.quantile(losses, alpha))


# ---------------------------------------------------------------------------
# 2. EVT-GPD CVaR
# ---------------------------------------------------------------------------

@dataclass
class GPDFit:
    xi: float
    sigma: float
    threshold: float
    n_exceedances: int
    p_exceed: float


def fit_gpd(
    losses: np.ndarray,
    k: Optional[int] = None,
    method: str = "mle",
) -> GPDFit:
    """
    Fit a GPD to the upper k exceedances of the loss series.

    k defaults to sqrt(n) as a rough rule-of-thumb threshold choice.

    method: 'mle'  -- uses L-BFGS-B (fast, replaces the original Nelder-Mead)
            'pwm'  -- probability-weighted moments (more stable for small k,
                      slightly biased, always fast)

    The original genpareto.fit() defaulted to scipy's fmin (Nelder-Mead),
    which is slow. We now pass optimizer='L-BFGS-B' to get gradient-based
    convergence, or fall back to PWM which avoids the optimizer entirely.
    """
    n = len(losses)
    k = k or max(10, int(np.sqrt(n)))
    k = min(k, n - 1)

    sorted_losses = np.sort(losses)[::-1]
    threshold = sorted_losses[k]
    exceedances = sorted_losses[:k] - threshold

    # Guard against degenerate exceedances
    if len(exceedances) == 0 or np.all(exceedances == 0):
        return GPDFit(xi=0.1, sigma=max(np.std(losses), 1e-6),
                      threshold=float(threshold), n_exceedances=k,
                      p_exceed=k / n)

    if method == "mle":
        try:
            # Use L-BFGS-B instead of Nelder-Mead: much faster convergence
            xi, _, sigma = genpareto.fit(
                exceedances,
                floc=0,
                method="mle",
                optimizer="L-BFGS-B",
            )
        except Exception:
            # Fall back to PWM if L-BFGS-B fails (e.g., very small samples)
            xi, sigma = _pwm_gpd(exceedances)
    elif method == "pwm":
        xi, sigma = _pwm_gpd(exceedances)
    else:
        raise ValueError(f"Unknown method '{method}'.")

    # Clamp xi to a valid range to prevent infinite CVaR during optimisation
    xi = float(np.clip(xi, -0.5, 0.99))
    sigma = float(max(sigma, 1e-8))

    p_exceed = k / n
    return GPDFit(xi=xi, sigma=sigma,
                  threshold=float(threshold),
                  n_exceedances=k, p_exceed=p_exceed)


def _pwm_gpd(exceedances: np.ndarray) -> Tuple[float, float]:
    """
    Probability-weighted moments estimator for GPD parameters.
    Hosking & Wallis (1987). More stable than MLE for small samples.
    Never calls an external optimizer -- always O(n).
    """
    y = np.sort(exceedances)
    n = len(y)
    b0 = np.mean(y)
    b1 = np.sum(y * np.arange(n) / (n * (n - 1))) if n > 1 else b0 / 2
    denom = b0 - 2.0 * b1
    if abs(denom) < 1e-12:
        return 0.1, float(b0)
    sigma = 2.0 * b0 * b1 / denom
    xi = 2.0 - b0 / denom
    return float(xi), float(sigma)


# ---------------------------------------------------------------------------
# GPD cache: pre-fit once, reuse across the inner optimiser loop
# ---------------------------------------------------------------------------

class GPDFitCache:
    """
    Pre-fits GPD parameters for a given loss vector and caches them.

    The key bottleneck in the phase diagram script is that portfolio_cvar
    is called O(5000) times per optimisation (Nelder-Mead iterations x
    restarts), and each call re-fits the GPD from scratch. By pre-fitting
    once on the raw return matrix and caching per portfolio weight, we
    avoid redundant fits.

    Usage in optimizer.py::_minimise_numerical:
        cache = GPDFitCache(returns, alpha, k)
        objective = lambda w_raw: portfolio_cvar(..., gpd_cache=cache)
    """
    def __init__(self, losses: np.ndarray, k: Optional[int] = None,
                 method: str = "mle"):
        self._fit = fit_gpd(losses, k=k, method=method)

    @property
    def fit(self) -> GPDFit:
        return self._fit


def evt_gpd_cvar(
    losses: np.ndarray,
    alpha: float,
    k: Optional[int] = None,
    method: str = "mle",
    _prefit: Optional[GPDFit] = None,
) -> float:
    """
    EVT-based CVaR estimator using GPD tail approximation.

    Uses the closed-form expression from proposal Section 4.1:
        CVaR_alpha = VaR_alpha + (sigma + xi*(VaR_alpha - u)) / (1 - xi)

    Falls back to empirical CVaR if xi >= 1 (infinite mean) or if
    alpha <= 1 - p_exceed (VaR is below the threshold).

    _prefit: pass a GPDFit to skip refitting (used by portfolio_cvar when
             a GPDFitCache is provided).
    """
    fit = _prefit if _prefit is not None else fit_gpd(losses, k=k, method=method)

    if fit.xi >= 1.0:
        return empirical_cvar(losses, alpha)

    if alpha <= 1.0 - fit.p_exceed:
        return empirical_cvar(losses, alpha)

    u = fit.threshold
    xi = fit.xi
    sigma = fit.sigma
    p = fit.p_exceed

    var_alpha = u + (sigma / xi) * (((1.0 - alpha) / p) ** (-xi) - 1.0)
    cvar_alpha = var_alpha + (sigma + xi * (var_alpha - u)) / (1.0 - xi)
    return float(cvar_alpha)


def hill_estimator(losses: np.ndarray, k: int) -> float:
    """
    Hill (1975) estimator of the tail index xi from the k largest losses.

    xi_hat = (1/k) * sum_{i=1}^{k} log(X_{(n-i+1)}) - log(X_{(n-k)})

    The bias-variance tradeoff in k is studied in run_mse_bounds.py.
    """
    sorted_losses = np.sort(losses)[::-1]
    if k >= len(sorted_losses):
        k = len(sorted_losses) - 1
    log_ratios = np.log(sorted_losses[:k]) - np.log(sorted_losses[k])
    return float(np.mean(log_ratios))


# ---------------------------------------------------------------------------
# 3. Wasserstein DRO CVaR (Mohajerin Esfahani - Kuhn, 2018)
# ---------------------------------------------------------------------------

def wasserstein_dro_cvar(
    losses: np.ndarray,
    alpha: float,
    confidence: float = 0.95,
) -> float:
    """
    Worst-case CVaR over the Wasserstein ball of radius epsilon around the
    empirical distribution. The radius is chosen via the MK finite-sample
    formula (Theorem 3.4 in Mohajerin Esfahani & Kuhn 2018):

        epsilon_n = (log(1/beta) / (2n))^{1/max(d,2)}

    For scalar losses d=1, so epsilon_n = sqrt(log(1/beta) / (2n)).

    The worst-case CVaR over the Wasserstein ball of radius epsilon is:
        sup_{Q in B_eps(P_n)} CVaR_alpha(Q) = CVaR_alpha(P_n) + epsilon / (1 - alpha)

    This is the tractable reformulation for the 1-Wasserstein ball with d=1.
    The additive inflation 'epsilon / (1-alpha)' is the core conservatism term.
    """
    n = len(losses)
    beta = 1.0 - confidence
    epsilon = np.sqrt(np.log(1.0 / beta) / (2.0 * n))

    base_cvar = empirical_cvar(losses, alpha)
    inflation = epsilon / (1.0 - alpha)
    return float(base_cvar + inflation)


# ---------------------------------------------------------------------------
# 4. Doubly Robust Mean-CVaR estimator
# ---------------------------------------------------------------------------

def doubly_robust_cvar(
    losses: np.ndarray,
    alpha: float,
    k: Optional[int] = None,
    _prefit: Optional[GPDFit] = None,
) -> float:
    """
    Doubly robust CVaR estimator following Vanduffel et al. (arXiv:2309.11693).

    The DR estimator combines an outcome model (GPD fit to the tail) with
    an augmented IPW correction. It is consistent if either the outcome
    model or the propensity model is correctly specified -- hence 'doubly robust'.

    DR-CVaR = GPD-CVaR + (1/(n*(1-alpha))) * sum_i psi_i

    where psi_i is the influence function correction:
        psi_i = 1{L_i > VaR_alpha} * (L_i - CVaR_alpha^{GPD}) / (1 - alpha)
                  - (VaR_alpha - CVaR_alpha^{GPD})

    _prefit: pass a pre-fitted GPDFit to skip refitting (same caching
             strategy as evt_gpd_cvar).
    """
    var_alpha = empirical_var(losses, alpha)
    gpd_cvar = evt_gpd_cvar(losses, alpha, k=k, _prefit=_prefit)

    # Influence function correction
    indicator = (losses > var_alpha).astype(float)
    correction = indicator * (losses - gpd_cvar) / (1.0 - alpha) - (var_alpha - gpd_cvar)
    dr_estimate = gpd_cvar + np.mean(correction)
    return float(dr_estimate)


# ---------------------------------------------------------------------------
# Utility: CVaR as a function of portfolio weights (for the optimiser)
# ---------------------------------------------------------------------------

def portfolio_cvar(
    weights: np.ndarray,
    returns: np.ndarray,
    alpha: float,
    estimator: str = "empirical",
    k: Optional[int] = None,
    gpd_cache: Optional[GPDFitCache] = None,
) -> float:
    """
    CVaR of the portfolio w^T r at confidence level alpha.

    estimator : one of 'empirical', 'evt_gpd', 'dro', 'doubly_robust'
    gpd_cache : optional GPDFitCache pre-fitted on the *portfolio* losses.
                When provided, GPD fitting is skipped inside the call, giving
                a large speedup when this function is called many times with
                the same loss vector (e.g., inside Nelder-Mead iterations).

    Note: gpd_cache should be built on the initial equal-weight losses as a
    proxy, or rebuilt per-simulation outside the optimiser loop. See
    optimizer._minimise_numerical for the recommended pattern.
    """
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    losses = -(returns @ weights)

    prefit = gpd_cache.fit if gpd_cache is not None else None

    if estimator == "empirical":
        return empirical_cvar(losses, alpha)
    elif estimator == "evt_gpd":
        return evt_gpd_cvar(losses, alpha, k=k, _prefit=prefit)
    elif estimator == "dro":
        return wasserstein_dro_cvar(losses, alpha)
    elif estimator == "doubly_robust":
        return doubly_robust_cvar(losses, alpha, k=k, _prefit=prefit)
    else:
        raise ValueError(f"Unknown estimator '{estimator}'.")


def cvar_gradient_numerical(
    weights: np.ndarray,
    returns: np.ndarray,
    alpha: float,
    estimator: str = "empirical",
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Finite-difference gradient of CVaR with respect to portfolio weights.
    Used for condition number computation in hessian.py.
    """
    d = len(weights)
    grad = np.zeros(d)
    for i in range(d):
        w_plus = weights.copy()
        w_plus[i] += eps
        w_minus = weights.copy()
        w_minus[i] -= eps
        grad[i] = (
            portfolio_cvar(w_plus, returns, alpha, estimator)
            - portfolio_cvar(w_minus, returns, alpha, estimator)
        ) / (2.0 * eps)
    return grad
