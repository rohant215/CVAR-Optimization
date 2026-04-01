"""
Distributions for tail-risk simulation.

Everything is parameterised by the tail index xi = 1/nu for Student-t,
and (xi, sigma) for the GPD. Positive losses follow the convention that
L = -r > 0, so we sample returns and negate where needed.
"""

import numpy as np
from scipy.stats import t as student_t, genpareto
from scipy.special import gamma as gamma_fn
from dataclasses import dataclass
from typing import Optional


@dataclass
class TailParams:
    xi: float       # shape / tail index (xi > 0 => Frechet domain)
    sigma: float    # scale
    mu: float = 0.0 # location (threshold u in the GPD context)

    def __post_init__(self):
        if self.xi <= 0:
            raise ValueError(f"Tail index xi must be positive, got {self.xi}")
        if self.sigma <= 0:
            raise ValueError(f"Scale sigma must be positive, got {self.sigma}")


def sample_student_t(
    n: int,
    d: int,
    nu: float,
    rng: Optional[np.random.Generator] = None,
    copula: str = "independence",
    copula_param: float = 2.0,
) -> np.ndarray:
    """
    Sample (n, d) returns from a multivariate Student-t with nu degrees of freedom.

    Tail index is xi = 1/nu. Three dependence structures:
      - 'independence' : marginals drawn independently
      - 'gaussian'     : Gaussian copula (no tail dependence)
      - 'clayton'      : Clayton copula (lower tail dependence, param = copula_param)

    Returns array of shape (n, d). Convention: returns, not losses.
    """
    rng = rng or np.random.default_rng()

    if copula == "independence":
        return student_t.rvs(df=nu, size=(n, d), random_state=rng)

    if copula == "gaussian":
        # Draw standard normals, correlate via Cholesky, then apply t quantile
        z = rng.standard_normal((n, d))
        # equicorrelation with rho = 0.3 as a default structure
        rho = 0.3
        L = np.linalg.cholesky((1 - rho) * np.eye(d) + rho * np.ones((d, d)))
        z = z @ L.T
        u = student_t.cdf(z, df=nu)  # probability integral transform
        return student_t.ppf(u, df=nu)

    if copula == "clayton":
        theta = copula_param
        # Clayton copula via the Laplace transform method
        # Generator phi(t) = (1 + t)^{-1/theta}
        v = rng.gamma(shape=1.0 / theta, scale=1.0, size=n)
        e = rng.exponential(size=(n, d))
        # u_ij = phi(e_ij / v_i)
        u = (1.0 + e / v[:, None]) ** (-1.0 / theta)
        return student_t.ppf(u, df=nu)

    raise ValueError(f"Unknown copula '{copula}'. Choose from: independence, gaussian, clayton.")


def sample_gpd_exceedances(
    n: int,
    params: TailParams,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sample n iid exceedances Y = L - u | L > u from GPD(xi, sigma).

    These are positive by construction. Add params.mu to recover the
    loss level above the threshold.
    """
    rng = rng or np.random.default_rng()
    return genpareto.rvs(c=params.xi, scale=params.sigma, size=n, random_state=rng)


def sample_portfolio_losses(
    weights: np.ndarray,
    returns: np.ndarray,
) -> np.ndarray:
    """
    Compute portfolio losses L = -(w^T r_t) for each time step t.

    weights : (d,)
    returns : (n, d)
    Returns : (n,) loss series
    """
    weights = np.asarray(weights)
    weights = weights / weights.sum()  # normalise to simplex
    return -(returns @ weights)


def gpd_cvar_closed_form(alpha: float, params: TailParams, p_exceed: float) -> float:
    """
    Closed-form CVaR under the GPD tail approximation (Rockafellar-Uryasev + EVT).

    Given that losses above threshold u follow GPD(xi, sigma), and
    P(L > u) = p_exceed, CVaR at level alpha is:

        CVaR_alpha = VaR_alpha + (sigma_u + xi * (VaR_alpha - u)) / (1 - xi)

    where VaR_alpha = u + sigma/xi * ( ((1-alpha)/p_exceed)^{-xi} - 1 ).

    Requires alpha > 1 - p_exceed (i.e., VaR_alpha lies above threshold u).
    Requires xi < 1 for finite CVaR.
    """
    if params.xi >= 1.0:
        raise ValueError("CVaR is infinite when xi >= 1.")
    if alpha <= 1.0 - p_exceed:
        raise ValueError("alpha must exceed 1 - p_exceed for EVT extrapolation.")

    u = params.mu
    xi = params.xi
    sigma = params.sigma

    var_alpha = u + (sigma / xi) * (((1.0 - alpha) / p_exceed) ** (-xi) - 1.0)
    cvar_alpha = var_alpha + (sigma + xi * (var_alpha - u)) / (1.0 - xi)
    return float(cvar_alpha)


def tail_index_from_nu(nu: float) -> float:
    """xi = 1/nu maps degrees of freedom to Pareto tail index."""
    return 1.0 / nu


def nu_from_tail_index(xi: float) -> float:
    return 1.0 / xi


def moment_exists(xi: float, order: int) -> bool:
    """
    The k-th moment of a Pareto-tailed distribution exists iff xi < 1/k.
    Finite variance: xi < 1/2. Finite fourth moment: xi < 1/4.
    """
    return xi < 1.0 / order


def theoretical_cvar_variance(
    xi: float,
    k: int,
) -> Optional[float]:
    """
    Asymptotic variance of the empirical CVaR estimator as a function of
    the number of tail observations k and tail index xi.

    Regimes (from proposal Section 4.2):
      xi < 1/2  : Var ~ O(1/k)          -- finite, classical CLT holds
      xi = 1/2  : Var ~ O(log(k)/k)     -- borderline
      xi > 1/2  : Var ~ O(k^{-(1-xi)/xi}) -- diverges as k -> inf

    Returns None when variance is theoretically infinite (xi >= 1/2 exactly
    in the strict sense, or xi >= 1 where even the mean diverges).
    """
    if xi >= 1.0:
        return None  # mean of the distribution doesn't exist

    if xi < 0.5:
        return 1.0 / k

    if abs(xi - 0.5) < 1e-10:
        return np.log(k) / k

    # xi in (0.5, 1): variance of the estimator is infinite in the strict
    # asymptotic sense, but we can compute the rate of divergence
    rate = k ** (-(1.0 - xi) / xi)
    return rate  # this blows up as xi -> 1
