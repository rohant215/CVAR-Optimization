"""
Simulate finite-sample MSE of the empirical CVaR estimator across the
(alpha, xi, n) parameter grid and verify the theoretical variance regimes
from proposal Section 4.2.

Three regimes under test:
  xi < 1/2  : Var(CVaR_hat) ~ O(1/k)
  xi = 1/2  : Var(CVaR_hat) ~ O(log(k)/k)
  xi > 1/2  : Var(CVaR_hat) ~ O(k^{-(1-xi)/xi})  [diverges]

For each (alpha, xi, n) triple we draw n_sim independent samples, compute
empirical CVaR on each, and record the MSE against the closed-form true CVaR
from the GPD formula.

Output saved to results/raw/mse_bounds.pkl as a dict with keys:
  alpha_grid, xi_grid, n_grid, mse_array, bias_array, var_array,
  theoretical_var_array, k_array
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from distributions import (
    sample_student_t,
    tail_index_from_nu,
    theoretical_cvar_variance,
    TailParams,
    gpd_cvar_closed_form,
)
from cvar_estimators import empirical_cvar


def true_cvar(alpha: float, xi: float, sigma: float = 1.0) -> float:
    """
    True CVaR for a GPD(xi, sigma) distribution with threshold u=0
    and p_exceed=1 (all observations are exceedances).
    """
    params = TailParams(xi=xi, sigma=sigma, mu=0.0)
    try:
        return gpd_cvar_closed_form(alpha, params, p_exceed=1.0)
    except ValueError:
        return np.nan


def run_mse_grid(
    alpha_grid: np.ndarray,
    xi_grid: np.ndarray,
    n_grid: np.ndarray,
    n_sim: int,
    rng_seed: int,
) -> dict:
    rng = np.random.default_rng(rng_seed)

    shape = (len(xi_grid), len(alpha_grid), len(n_grid))
    mse_array = np.full(shape, np.nan)
    bias_array = np.full(shape, np.nan)
    var_array = np.full(shape, np.nan)
    theoretical_var_array = np.full(shape, np.nan)
    k_array = np.full(shape, np.nan)

    total = len(xi_grid) * len(alpha_grid) * len(n_grid)
    done = 0
    t0 = time.time()

    for i, xi in enumerate(xi_grid):
        nu = 1.0 / xi
        sigma = 1.0

        for j, alpha in enumerate(alpha_grid):
            cvar_true = true_cvar(alpha, xi, sigma)
            if np.isnan(cvar_true):
                done += len(n_grid)
                continue

            for l, n in enumerate(n_grid):
                k = max(1, int(np.floor(n * (1.0 - alpha))))
                k_array[i, j, l] = k

                estimates = np.zeros(n_sim)
                for s in range(n_sim):
                    # Sample from GPD directly (pure tail, p_exceed=1)
                    from scipy.stats import genpareto
                    losses = genpareto.rvs(
                        c=xi, scale=sigma, size=int(n), random_state=rng
                    )
                    estimates[s] = empirical_cvar(losses, alpha)

                finite_mask = np.isfinite(estimates)
                if finite_mask.sum() < 2:
                    done += 1
                    continue

                est_finite = estimates[finite_mask]
                bias = np.mean(est_finite) - cvar_true
                variance = np.var(est_finite, ddof=1)
                mse = bias**2 + variance

                mse_array[i, j, l] = mse
                bias_array[i, j, l] = bias
                var_array[i, j, l] = variance
                theoretical_var_array[i, j, l] = (
                    theoretical_cvar_variance(xi, k) or np.nan
                )

                done += 1
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 1.0
                remaining = (total - done) / rate
                print(
                    f"\r  {done}/{total}  xi={xi:.2f}  alpha={alpha:.3f}"
                    f"  n={int(n):5d}  MSE={mse:.4f}  ETA {remaining:.0f}s   ",
                    end="",
                    flush=True,
                )

    print()
    return {
        "alpha_grid": alpha_grid,
        "xi_grid": xi_grid,
        "n_grid": n_grid,
        "mse_array": mse_array,
        "bias_array": bias_array,
        "var_array": var_array,
        "theoretical_var_array": theoretical_var_array,
        "k_array": k_array,
        "n_sim": n_sim,
    }


def run_threshold_sensitivity(
    xi: float,
    alpha: float,
    n: int,
    n_sim: int,
    rng_seed: int,
) -> dict:
    """
    Study the bias-variance tradeoff in Hill estimator threshold k for a
    fixed (xi, alpha, n). Returns MSE of EVT-GPD CVaR as a function of k.

    This produces the Hill plot diagnostic used in notebook 01.
    """
    from scipy.stats import genpareto
    from cvar_estimators import evt_gpd_cvar

    rng = np.random.default_rng(rng_seed)
    sigma = 1.0
    cvar_true = true_cvar(alpha, xi, sigma)

    k_range = np.arange(5, max(6, int(0.5 * n)), 5)
    mse_by_k = np.full(len(k_range), np.nan)

    for idx, k in enumerate(k_range):
        ests = []
        for _ in range(n_sim):
            losses = genpareto.rvs(c=xi, scale=sigma, size=n, random_state=rng)
            try:
                ests.append(evt_gpd_cvar(losses, alpha, k=int(k)))
            except Exception:
                pass
        if len(ests) > 1:
            ests = np.array([e for e in ests if np.isfinite(e)])
            if len(ests) > 1:
                mse_by_k[idx] = np.mean((ests - cvar_true) ** 2)

    return {"k_range": k_range, "mse_by_k": mse_by_k, "cvar_true": cvar_true}


def main():
    parser = argparse.ArgumentParser(description="Simulate CVaR MSE bounds.")
    parser.add_argument("--n_sim", type=int, default=1000,
                        help="Number of simulation replicates per cell.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true",
                        help="Reduced grid for testing.")
    parser.add_argument("--outdir", type=str,
                        default=os.path.join(os.path.dirname(__file__),
                                             "..", "results", "raw"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if args.quick:
        alpha_grid = np.array([0.90, 0.95, 0.99])
        xi_grid    = np.array([0.1, 0.25, 0.33, 0.5])
        n_grid     = np.array([100, 500, 1000])
        n_sim      = 200
    else:
        alpha_grid = np.array([0.90, 0.95, 0.975, 0.99, 0.995])
        xi_grid    = np.array([0.1, 0.17, 0.25, 0.33, 0.5])
        n_grid     = np.array([100, 250, 500, 1000, 2500])
        n_sim      = args.n_sim

    print(f"MSE bounds grid: {len(xi_grid)} xi x {len(alpha_grid)} alpha "
          f"x {len(n_grid)} n  x  {n_sim} sims")
    print(f"Total cells: {len(xi_grid) * len(alpha_grid) * len(n_grid)}")

    results = run_mse_grid(alpha_grid, xi_grid, n_grid, n_sim, args.seed)

    # Also run threshold sensitivity at a representative configuration
    print("\nRunning threshold sensitivity study...")
    thresh_results = run_threshold_sensitivity(
        xi=0.3, alpha=0.99, n=500, n_sim=500, rng_seed=args.seed
    )
    results["threshold_sensitivity"] = thresh_results

    outpath = os.path.join(args.outdir, "mse_bounds.pkl")
    with open(outpath, "wb") as f:
        pickle.dump(results, f)

    print(f"\nSaved to {outpath}")
    _print_summary(results)


def _print_summary(results: dict):
    mse = results["mse_array"]
    xi_grid = results["xi_grid"]
    alpha_grid = results["alpha_grid"]
    n_grid = results["n_grid"]

    print("\n--- MSE summary (median across n) ---")
    print(f"{'xi':>6}  {'alpha':>7}  {'median MSE':>12}  {'regime':>12}")
    for i, xi in enumerate(xi_grid):
        regime = "well-posed" if xi < 0.25 else ("borderline" if xi < 0.5 else "ill-posed")
        for j, alpha in enumerate(alpha_grid):
            median_mse = np.nanmedian(mse[i, j, :])
            print(f"  {xi:>4.2f}    {alpha:>5.3f}    {median_mse:>12.4f}  {regime:>12}")


if __name__ == "__main__":
    main()
