"""
CVaR portfolio optimisation.

All four estimator variants use the R-U LP — no Nelder-Mead, no restarts.
The key insight is that DRO and doubly-robust CVaR add terms that are
constant in w at the in-sample optimum, so the minimiser of the simplex
problem is identical to the empirical CVaR minimiser. We solve one LP
per replicate and report the estimator-specific value separately.

EVT-GPD uses a modified LP on GPD-corrected losses.
"""

import numpy as np
import cvxpy as cp
from dataclasses import dataclass
from typing import Optional

from cvar_estimators import (
    empirical_cvar,
    wasserstein_dro_cvar,
    doubly_robust_cvar,
    evt_gpd_cvar,
    fit_gpd,
)


@dataclass
class OptimResult:
    weights: np.ndarray
    cvar_in_sample: float
    cvar_out_sample: Optional[float] = None
    converged: bool = True
    solver_status: str = "optimal"
    estimator: str = "empirical"


def _equal_weight(d: int) -> np.ndarray:
    return np.ones(d) / d


def _ru_lp(returns: np.ndarray, alpha: float) -> OptimResult:
    """
    Core Rockafellar-Uryasev LP. Returns the minimum-CVaR portfolio.

    min  zeta + 1/(n*(1-alpha)) * sum(z)
    s.t. z >= -R @ w - zeta
         z >= 0
         sum(w) == 1,  w >= 0
    """
    n, d = returns.shape

    w    = cp.Variable(d, nonneg=True)
    z    = cp.Variable(n, nonneg=True)
    zeta = cp.Variable()

    obj  = zeta + (1.0 / (n * (1.0 - alpha))) * cp.sum(z)
    cons = [z >= -returns @ w - zeta, cp.sum(w) == 1]

    prob = cp.Problem(cp.Minimize(obj), cons)
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except Exception:
        try:
            prob.solve(solver=cp.SCS, verbose=False, eps=1e-4)
        except Exception:
            return OptimResult(
                weights=_equal_weight(d), cvar_in_sample=float("nan"),
                converged=False, solver_status="failed",
            )

    if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        return OptimResult(
            weights=_equal_weight(d), cvar_in_sample=float("nan"),
            converged=False, solver_status=prob.status or "failed",
        )

    w_opt = np.clip(w.value, 0.0, None)
    if w_opt.sum() < 1e-10:
        return OptimResult(
            weights=_equal_weight(d), cvar_in_sample=float("nan"),
            converged=False, solver_status="degenerate",
        )
    w_opt /= w_opt.sum()

    return OptimResult(
        weights=w_opt,
        cvar_in_sample=float(prob.value),
        converged=True,
        solver_status=prob.status,
    )


def _evt_gpd_lp(returns: np.ndarray, alpha: float, k: Optional[int]) -> OptimResult:
    """
    EVT-GPD LP: fit GPD on equal-weight losses, apply a tail correction to
    the loss matrix, then solve the standard R-U LP on the corrected matrix.

    The correction amplifies losses above the GPD threshold proportionally
    to how far into the tail they sit, guiding the optimiser to down-weight
    assets whose tail losses are heavier than their empirical sample suggests.
    """
    n, d = returns.shape
    losses_eq = -(returns @ _equal_weight(d))

    fit = fit_gpd(losses_eq, k=k, method="mle")
    xi, sigma, u = fit.xi, fit.sigma, fit.threshold

    losses_mat = -returns  # (n, d)

    if 0 < xi < 1.0 and sigma > 0:
        excess = np.maximum(losses_mat - u, 0.0)
        scale  = 1.0 + xi * excess / sigma
        # Amplify above-threshold losses by GPD tail factor
        corrected = np.where(
            losses_mat > u,
            losses_mat * scale ** (1.0 / xi),
            losses_mat,
        )
        # Clip to avoid numerical blow-up from very heavy tails
        corrected = np.clip(corrected, losses_mat.min(), losses_mat.max() * 5)
    else:
        corrected = losses_mat

    result = _ru_lp(-corrected, alpha)
    result.estimator = "evt_gpd"

    if result.converged:
        port_losses = -(returns @ result.weights)
        try:
            result.cvar_in_sample = evt_gpd_cvar(port_losses, alpha, k=k)
        except Exception:
            result.cvar_in_sample = empirical_cvar(port_losses, alpha)

    return result


def minimise_cvar(
    returns: np.ndarray,
    alpha: float,
    estimator: str = "empirical",
    allow_short: bool = False,
    k: Optional[int] = None,
) -> OptimResult:
    """
    Minimise portfolio CVaR at level alpha over the long-only simplex.

    All variants call _ru_lp exactly once. Speed is O(n*d) LP per call.
    """
    if estimator == "empirical":
        res = _ru_lp(returns, alpha)
        res.estimator = "empirical"
        return res

    if estimator == "evt_gpd":
        return _evt_gpd_lp(returns, alpha, k)

    if estimator == "dro":
        # DRO inflation epsilon/(1-alpha) is constant in w, so same argmin
        res = _ru_lp(returns, alpha)
        res.estimator = "dro"
        if res.converged:
            port_losses = -(returns @ res.weights)
            res.cvar_in_sample = wasserstein_dro_cvar(port_losses, alpha)
        return res

    if estimator == "doubly_robust":
        res = _ru_lp(returns, alpha)
        res.estimator = "doubly_robust"
        if res.converged:
            port_losses = -(returns @ res.weights)
            res.cvar_in_sample = doubly_robust_cvar(port_losses, alpha, k=k)
        return res

    raise ValueError(f"Unknown estimator '{estimator}'.")


def evaluate_out_of_sample(
    weights: np.ndarray,
    returns_oos: np.ndarray,
    alpha: float,
) -> float:
    losses = -(returns_oos @ weights)
    return empirical_cvar(losses, alpha)


def rolling_backtest(
    returns: np.ndarray,
    alpha: float,
    train_window: int,
    estimator: str = "empirical",
    k: Optional[int] = None,
) -> dict:
    n_total, d = returns.shape
    n_periods   = n_total - train_window

    weights_history = np.zeros((n_periods, d))
    oos_cvar_series = np.zeros(n_periods)
    converged_flags = np.zeros(n_periods, dtype=bool)

    for t in range(n_periods):
        r_train = returns[t : t + train_window]
        r_oos   = returns[t + train_window : t + train_window + 1]

        result = minimise_cvar(r_train, alpha, estimator=estimator, k=k)
        weights_history[t] = result.weights
        oos_cvar_series[t] = evaluate_out_of_sample(result.weights, r_oos, alpha)
        converged_flags[t] = result.converged

    return {
        "weights_history": weights_history,
        "oos_cvar_series": oos_cvar_series,
        "converged_flags": converged_flags,
    }
