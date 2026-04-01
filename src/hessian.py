"""
Hessian analysis for CVaR portfolio optimisation.

The central object is the CVaR Hessian H*_alpha = nabla^2_w CVaR_alpha(w*)
evaluated at the optimal portfolio w*. The minimum eigenvalue lambda_min(H*)
is the ill-posedness criterion from proposal Section 4.3:

    - lambda_min -> 0 as alpha -> 1 or xi -> 1/2^+

When this occurs, the sensitivity bound ||w_hat - w*|| <= ||grad error|| / lambda_min
blows up regardless of estimation quality. This file computes lambda_min
numerically and analytically (under simplifying distributional assumptions).

The key theoretical result being tested:
    lambda_min(H*_alpha) ~ (1-alpha)^{2*xi} * C(xi, d)

so the condition number blows up at a rate governed by the tail index.
"""

import numpy as np
from scipy.optimize import approx_fprime
from typing import Tuple, Optional

from cvar_estimators import portfolio_cvar


def cvar_hessian_numerical(
    weights: np.ndarray,
    returns: np.ndarray,
    alpha: float,
    estimator: str = "empirical",
    eps: float = 1e-4,
) -> np.ndarray:
    """
    Numerical Hessian of CVaR(w) via second-order finite differences.

    H_{ij} = (CVaR(w + eps*e_i + eps*e_j) - CVaR(w + eps*e_i - eps*e_j)
              - CVaR(w - eps*e_i + eps*e_j) + CVaR(w - eps*e_i - eps*e_j)) / (4*eps^2)

    This is the symmetric cross-derivative formula. For the diagonal we use
    the standard three-point stencil.

    NOTE: The Hessian of CVaR is zero almost everywhere in the empirical sense
    (CVaR is piecewise linear in w). This function computes a smoothed version
    by using a differentiable approximation. See cvar_hessian_smoothed() for
    the version used in the condition number analysis.
    """
    d = len(weights)
    H = np.zeros((d, d))

    def f(w):
        return portfolio_cvar(w, returns, alpha, estimator)

    for i in range(d):
        for j in range(i, d):
            ei = np.zeros(d); ei[i] = eps
            ej = np.zeros(d); ej[j] = eps

            H[i, j] = (
                f(weights + ei + ej)
                - f(weights + ei - ej)
                - f(weights - ei + ej)
                + f(weights - ei - ej)
            ) / (4.0 * eps ** 2)
            H[j, i] = H[i, j]

    return H


def cvar_hessian_smoothed(
    weights: np.ndarray,
    returns: np.ndarray,
    alpha: float,
    bandwidth: float = 0.02,
) -> np.ndarray:
    """
    Smoothed CVaR Hessian using a kernel-regularised CVaR.

    Replace the indicator 1{loss > VaR_alpha} with a logistic approximation:
        K_h(x) = sigmoid((x - VaR_alpha) / h)

    This makes CVaR differentiable everywhere and the Hessian well-defined.
    The smoothed CVaR converges to the true CVaR as h -> 0, so for small
    bandwidth the Hessian approximates H*_alpha.

    The bandwidth h controls the trade-off: too small -> numerical instability,
    too large -> Hessian reflects a blurred risk measure.
    """
    from cvar_estimators import empirical_var

    n, d = returns.shape
    losses_matrix = -(returns)  # (n, d) individual asset losses

    def smoothed_cvar(w):
        w = np.asarray(w)
        w = w / w.sum()
        losses = losses_matrix @ w  # (n,) portfolio losses
        var_a = empirical_var(losses, alpha)
        # Smooth indicator
        k_h = _sigmoid((losses - var_a) / bandwidth)
        normaliser = k_h.sum()
        if normaliser < 1e-12:
            return float(np.mean(losses))
        return float(np.dot(k_h, losses) / normaliser)

    def grad(w):
        return approx_fprime(w, smoothed_cvar, 1e-5)

    H = np.zeros((d, d))
    eps = 1e-4
    for i in range(d):
        ei = np.zeros(d); ei[i] = eps
        H[:, i] = (grad(weights + ei) - grad(weights - ei)) / (2.0 * eps)

    # Symmetrise to correct for finite-difference asymmetry
    H = 0.5 * (H + H.T)
    return H


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def condition_number_analysis(
    weights: np.ndarray,
    returns: np.ndarray,
    alpha: float,
    bandwidth: float = 0.02,
) -> dict:
    """
    Compute eigenspectrum and condition number of the smoothed CVaR Hessian.

    Returns a dict with:
      lambda_min    : smallest eigenvalue (ill-posedness criterion)
      lambda_max    : largest eigenvalue
      condition_num : lambda_max / lambda_min (standard condition number)
      eigenvalues   : full sorted eigenvalue array
      is_ill_posed  : True if lambda_min < 1e-3 (practical threshold)
    """
    H = cvar_hessian_smoothed(weights, returns, alpha, bandwidth)
    eigenvalues = np.linalg.eigvalsh(H)
    eigenvalues_sorted = np.sort(eigenvalues)

    lam_min = float(eigenvalues_sorted[0])
    lam_max = float(eigenvalues_sorted[-1])

    cond = lam_max / lam_min if abs(lam_min) > 1e-15 else np.inf

    return {
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "condition_num": cond,
        "eigenvalues": eigenvalues_sorted,
        "is_ill_posed": lam_min < 1e-3,
    }


# ---------------------------------------------------------------------------
# Theoretical lambda_min scaling prediction
# ---------------------------------------------------------------------------

def theoretical_lambda_min(
    alpha: float,
    xi: float,
    d: int,
    C: float = 1.0,
) -> float:
    """
    Conjectured asymptotic scaling of lambda_min from proposal Section 4.3:

        lambda_min(H*_alpha) ~ C * (1 - alpha)^{2*xi} / d

    This is the rate at which the Hessian becomes singular as alpha -> 1
    for a distribution with tail index xi. The 1/d factor captures the
    spreading of weight mass across d assets.

    Used in run_hessian_grid.py to overlay the theoretical curve on top of
    the numerically computed eigenvalues.
    """
    return C * ((1.0 - alpha) ** (2.0 * xi)) / d


def sensitivity_bound(
    lambda_min: float,
    grad_error_norm: float,
) -> float:
    """
    Upper bound on portfolio weight error from Robinson (1980):

        ||w_hat - w*|| <= ||nabla[CVaR_hat - CVaR]|| / lambda_min

    When lambda_min -> 0, this bound diverges -- the formal definition of
    ill-posedness used throughout the project.
    """
    if lambda_min < 1e-15:
        return np.inf
    return grad_error_norm / lambda_min


def compute_grad_error_norm(
    weights_true: np.ndarray,
    returns_train: np.ndarray,
    returns_population: np.ndarray,
    alpha: float,
    estimator: str = "empirical",
) -> float:
    """
    Estimate ||nabla[CVaR_hat - CVaR]|| by comparing gradients computed on
    a finite training sample versus a large population sample.

    In the simulation study, returns_population is a very large draw (n=50000)
    that approximates the true distribution. The difference in gradients at
    the same point weights_true gives the estimation error in the gradient.
    """
    from cvar_estimators import cvar_gradient_numerical

    grad_hat = cvar_gradient_numerical(weights_true, returns_train, alpha, estimator)
    grad_true = cvar_gradient_numerical(weights_true, returns_population, alpha, estimator)
    return float(np.linalg.norm(grad_hat - grad_true))


# ---------------------------------------------------------------------------
# Grid sweep: lambda_min as a function of (alpha, xi, n)
# ---------------------------------------------------------------------------

def lambda_min_grid(
    alpha_grid: np.ndarray,
    xi_grid: np.ndarray,
    n: int,
    d: int,
    n_sim: int = 200,
    rng_seed: int = 0,
) -> np.ndarray:
    """
    Compute median lambda_min over n_sim replicates for each (alpha, xi) pair.

    Returns an array of shape (len(xi_grid), len(alpha_grid)).
    This is the primary input to the phase diagram heatmap in notebook 02.
    """
    from distributions import sample_student_t, tail_index_from_nu
    from optimizer import minimise_cvar

    rng = np.random.default_rng(rng_seed)
    results = np.zeros((len(xi_grid), len(alpha_grid)))

    for i, xi in enumerate(xi_grid):
        nu = 1.0 / xi
        for j, alpha in enumerate(alpha_grid):
            lam_mins = []
            for _ in range(n_sim):
                returns = sample_student_t(n, d, nu, rng=rng)
                opt = minimise_cvar(returns, alpha, estimator="empirical")
                if not opt.converged:
                    continue
                ca = condition_number_analysis(opt.weights, returns, alpha)
                lam_mins.append(ca["lambda_min"])

            results[i, j] = np.median(lam_mins) if lam_mins else np.nan

    return results
