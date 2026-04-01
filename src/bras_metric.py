"""
Bound-Relative Allocation Stability (BRAS) metric.

BRAS measures portfolio weight error relative to the theoretical ill-posedness
floor derived in proposal Section 4.4. It is the central diagnostic of the
simulation study:

    BRAS(M, alpha, xi, n, d) = E||w_hat - w*||^2 / (phase boundary threshold)

Interpretation:
    BRAS < 1  -> well-posed regime: the estimator M is distinguishing signal
    BRAS = 1  -> at the theoretical boundary
    BRAS > 1  -> ill-posed regime: weight differences are dominated by noise

The phase boundary threshold is derived from the composite bound in
proposal Section 4.4:

    E||w_hat - w*||^2 <= C / lambda_min^2 * k^{-2xi/(2xi+1)} * (1-alpha)^{-2xi} * d^{gamma(xi)}

Setting this equal to 1/d (the scale at which weight differences are meaningful)
gives the minimum sample size:

    n*(alpha, xi, d) = C(xi, d) * (1-alpha)^{-(2xi+1)} * d^{gamma_tilde(xi)}
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass


@dataclass
class BRASResult:
    bras_score: float
    weight_error_sq: float      # E||w_hat - w*||^2
    phase_threshold: float      # theoretical floor
    is_ill_posed: bool
    n_converged: int            # how many replicates actually converged


# ---------------------------------------------------------------------------
# Phase boundary formula
# ---------------------------------------------------------------------------

def minimax_mse_bound(
    alpha: float,
    xi: float,
    k: int,
    d: int = 1,
    C: float = 1.0,
) -> float:
    """
    Upper bound on E[CVaR estimation MSE] from proposal Section 4.2:

        MSE <= C * k^{-2xi/(2xi+1)} * (1/(1-alpha))^{2xi}

    k = floor(n*(1-alpha)) is the effective number of tail observations.
    The (1-alpha)^{-2xi} term is the key structural result showing the
    minimax bound grows as a power law in (1-alpha)^{-1} with exponent 2xi.
    """
    rate = k ** (-2.0 * xi / (2.0 * xi + 1.0))
    tail_inflation = (1.0 / (1.0 - alpha)) ** (2.0 * xi)
    return C * rate * tail_inflation


def dimension_penalty(xi: float, d: int) -> float:
    """
    Curse of dimensionality factor d^{gamma(xi)} from the composite bound.

    The exponent gamma(xi) is determined by the Wasserstein approximation
    rate in d dimensions. From MK Theorem 3.4 with the heavy-tail correction:

        gamma(xi) = 1 + 2*xi   for xi in (0, 1/2)

    This reflects that heavier tails worsen the dimensional scaling.
    At xi = 0 (light tails) we recover the standard O(d) scaling.
    """
    gamma = 1.0 + 2.0 * xi
    return float(d ** gamma)


def phase_boundary_n_star(
    alpha: float,
    xi: float,
    d: int,
    C: float = 1.0,
) -> float:
    """
    Minimum sample size below which CVaR optimisation is generically ill-posed.

    Derived by setting the composite weight error bound equal to 1/d:

        n*(alpha, xi, d) ~ C(xi, d) * (1-alpha)^{-(2xi+1)} * d^{gamma_tilde(xi)}

    where gamma_tilde = 1 + gamma(xi) / 2 (from solving for n in the bound).

    Returns a float (not necessarily an integer). If the true n < n_star,
    any CVaR optimiser is in the ill-posed regime.
    """
    if xi >= 0.5:
        return np.inf  # absolutely ill-posed for any n

    tail_exponent = 2.0 * xi + 1.0
    gamma_tilde = 1.0 + (1.0 + 2.0 * xi) / 2.0
    return C * ((1.0 - alpha) ** (-tail_exponent)) * (d ** gamma_tilde)


def weight_error_threshold(d: int) -> float:
    """
    Scale at which weight differences become meaningful.
    Equal to 1/d: the squared distance between any two vertices of the simplex
    is 2/d, so 1/d is the natural normalisation.
    """
    return 1.0 / d


# ---------------------------------------------------------------------------
# BRAS computation
# ---------------------------------------------------------------------------

def compute_bras(
    weight_errors_sq: np.ndarray,
    alpha: float,
    xi: float,
    n: int,
    d: int,
    C: float = 1.0,
) -> BRASResult:
    """
    Compute BRAS score from an array of squared weight errors ||w_hat - w*||^2
    across n_sim simulation replicates.

    The phase threshold is computed as: minimax_mse_bound * condition_number_factor / (1/d).
    We simplify by using 1/d as the denominator and the minimax MSE bound scaled by d
    as the numerator -- so BRAS = d * E||w_hat - w*||^2 / minimax_mse_bound.
    """
    k = max(1, int(np.floor(n * (1.0 - alpha))))
    mse_bound = minimax_mse_bound(alpha, xi, k, d, C)
    threshold = weight_error_threshold(d)

    # Phase threshold: the bound on weight error is mse_bound / lambda_min^2
    # We approximate lambda_min via its theoretical scaling for the normalisation
    from hessian import theoretical_lambda_min
    lam_min_theory = theoretical_lambda_min(alpha, xi, d, C=1.0)
    lam_min_theory = max(lam_min_theory, 1e-10)

    phase_threshold = mse_bound / (lam_min_theory ** 2)

    valid = weight_errors_sq[np.isfinite(weight_errors_sq)]
    n_converged = len(valid)

    if n_converged == 0:
        return BRASResult(
            bras_score=np.nan,
            weight_error_sq=np.nan,
            phase_threshold=phase_threshold,
            is_ill_posed=True,
            n_converged=0,
        )

    mean_error_sq = float(np.mean(valid))
    bras = mean_error_sq / max(phase_threshold, 1e-15)

    return BRASResult(
        bras_score=bras,
        weight_error_sq=mean_error_sq,
        phase_threshold=phase_threshold,
        is_ill_posed=bras > 1.0,
        n_converged=n_converged,
    )


# ---------------------------------------------------------------------------
# Full simulation grid for the phase diagram
# ---------------------------------------------------------------------------

def bras_grid(
    alpha_values: np.ndarray,
    xi_values: np.ndarray,
    n_values: np.ndarray,
    d: int,
    estimator: str = "empirical",
    n_sim: int = 500,
    k_gpd: Optional[int] = None,
    rng_seed: int = 0,
) -> dict:
    """
    Compute BRAS scores on the full (alpha, xi, n) grid.

    Returns a dict keyed by n, each containing a 2d array of shape
    (len(xi_values), len(alpha_values)) of BRAS scores.

    This is the primary computation called by scripts/run_phase_diagram.py.
    The true optimal weights w* are approximated using a large reference sample
    (n_ref = 50000) to give a stable ground truth.
    """
    from distributions import sample_student_t
    from optimizer import minimise_cvar

    rng = np.random.default_rng(rng_seed)
    results = {int(n): np.full((len(xi_values), len(alpha_values)), np.nan)
               for n in n_values}

    for i, xi in enumerate(xi_values):
        nu = 1.0 / xi
        for j, alpha in enumerate(alpha_values):
            for n in n_values:
                errors_sq = []

                # Ground truth weights from large reference sample
                r_ref = sample_student_t(50_000, d, nu, rng=rng)
                w_star_result = minimise_cvar(r_ref, alpha, estimator="empirical")
                if not w_star_result.converged:
                    continue
                w_star = w_star_result.weights

                for _ in range(n_sim):
                    r_train = sample_student_t(int(n), d, nu, rng=rng)
                    opt = minimise_cvar(r_train, alpha, estimator=estimator,
                                        k=k_gpd)
                    if not opt.converged:
                        continue
                    err_sq = float(np.sum((opt.weights - w_star) ** 2))
                    errors_sq.append(err_sq)

                br = compute_bras(
                    np.array(errors_sq), alpha, xi, int(n), d
                )
                results[int(n)][i, j] = br.bras_score

    return results


def equal_weight_bras(
    alpha_values: np.ndarray,
    xi_values: np.ndarray,
    n: int,
    d: int,
) -> np.ndarray:
    """
    BRAS score of the equal-weight portfolio 1/d for comparison.

    In the ill-posed regime (BRAS > 1 for CVaR optimisers), Conjecture 3
    states that equal weighting achieves weakly lower out-of-sample CVaR.
    This function computes the BRAS of the equal-weight benchmark to verify
    BRAS_equal < BRAS_CVaR in those regimes.
    """
    from distributions import sample_student_t
    from optimizer import minimise_cvar

    rng = np.random.default_rng(1234)
    scores = np.full((len(xi_values), len(alpha_values)), np.nan)

    for i, xi in enumerate(xi_values):
        nu = 1.0 / xi
        for j, alpha in enumerate(alpha_values):
            w_eq = np.ones(d) / d

            r_ref = sample_student_t(50_000, d, nu, rng=rng)
            w_star_result = minimise_cvar(r_ref, alpha, estimator="empirical")
            if not w_star_result.converged:
                continue
            w_star = w_star_result.weights

            err_sq = float(np.sum((w_eq - w_star) ** 2))
            br = compute_bras(np.array([err_sq]), alpha, xi, n, d)
            scores[i, j] = br.bras_score

    return scores
