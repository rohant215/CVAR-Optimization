"""
Compute the minimum eigenvalue of the smoothed CVaR Hessian across the
(alpha, xi, n, d) parameter grid.

This is the numerical validation of the ill-posedness criterion from
proposal Section 4.3:

    lambda_min(H*_alpha) -> 0  as  alpha -> 1  or  xi -> 1/2^+

For each configuration we:
  1. Draw a large reference sample (n_ref=10000) to approximate w*
  2. Compute the smoothed Hessian at w* for bandwidth h in {0.01, 0.02, 0.05}
  3. Record lambda_min, condition number, and the theoretical prediction

Output saved to results/raw/hessian_grid.pkl.
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from distributions import sample_student_t
from optimizer import minimise_cvar
from hessian import (
    condition_number_analysis,
    theoretical_lambda_min,
    compute_grad_error_norm,
    sensitivity_bound,
)


def run_hessian_grid(
    alpha_grid: np.ndarray,
    xi_grid: np.ndarray,
    n_grid: np.ndarray,
    d: int,
    n_sim: int,
    bandwidths: list,
    rng_seed: int,
) -> dict:
    rng = np.random.default_rng(rng_seed)
    shape = (len(xi_grid), len(alpha_grid), len(n_grid))

    # Store median lambda_min, condition number, and sensitivity bound
    lambda_min_median = {h: np.full(shape, np.nan) for h in bandwidths}
    lambda_min_std    = {h: np.full(shape, np.nan) for h in bandwidths}
    condition_median  = {h: np.full(shape, np.nan) for h in bandwidths}
    theoretical_lmin  = np.full(shape, np.nan)
    sensitivity_med   = np.full(shape, np.nan)

    total = len(xi_grid) * len(alpha_grid) * len(n_grid)
    done = 0
    t0 = time.time()

    for i, xi in enumerate(xi_grid):
        nu = 1.0 / xi
        for j, alpha in enumerate(alpha_grid):

            # Ground-truth optimal weights from a large reference draw
            r_ref = sample_student_t(10_000, d, nu, rng=rng)
            ref_result = minimise_cvar(r_ref, alpha, estimator="empirical")
            if not ref_result.converged:
                done += len(n_grid)
                continue
            w_star = ref_result.weights

            theoretical_lmin[i, j, :] = theoretical_lambda_min(alpha, xi, d)

            for l, n in enumerate(n_grid):
                lm_by_h  = {h: [] for h in bandwidths}
                cond_by_h = {h: [] for h in bandwidths}
                sens_list = []

                for _ in range(n_sim):
                    r_train = sample_student_t(int(n), d, nu, rng=rng)

                    for h in bandwidths:
                        ca = condition_number_analysis(w_star, r_train, alpha,
                                                       bandwidth=h)
                        lm_by_h[h].append(ca["lambda_min"])
                        cond_by_h[h].append(ca["condition_num"])

                    # Sensitivity bound requires a grad error estimate
                    grad_err = compute_grad_error_norm(
                        w_star, r_train, r_ref, alpha, estimator="empirical"
                    )
                    lmin_sample = lm_by_h[bandwidths[0]][-1]
                    sens_list.append(sensitivity_bound(lmin_sample, grad_err))

                for h in bandwidths:
                    vals = [v for v in lm_by_h[h] if np.isfinite(v)]
                    cond_vals = [v for v in cond_by_h[h]
                                 if np.isfinite(v) and v < 1e10]
                    if vals:
                        lambda_min_median[h][i, j, l] = np.median(vals)
                        lambda_min_std[h][i, j, l]    = np.std(vals)
                    if cond_vals:
                        condition_median[h][i, j, l] = np.median(cond_vals)

                finite_sens = [v for v in sens_list if np.isfinite(v)]
                if finite_sens:
                    sensitivity_med[i, j, l] = np.median(finite_sens)

                done += 1
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 1.0
                remaining = (total - done) / rate
                lm_repr = lambda_min_median[bandwidths[0]][i, j, l]
                print(
                    f"\r  {done}/{total}  xi={xi:.2f}  alpha={alpha:.3f}"
                    f"  n={int(n):5d}  lam_min={lm_repr:.5f}  "
                    f"ETA {remaining:.0f}s   ",
                    end="",
                    flush=True,
                )

    print()
    return {
        "alpha_grid":       alpha_grid,
        "xi_grid":          xi_grid,
        "n_grid":           n_grid,
        "d":                d,
        "bandwidths":       bandwidths,
        "lambda_min_median": lambda_min_median,
        "lambda_min_std":    lambda_min_std,
        "condition_median":  condition_median,
        "theoretical_lmin":  theoretical_lmin,
        "sensitivity_med":   sensitivity_med,
        "n_sim":             n_sim,
    }


def run_eigenvalue_path(
    xi: float,
    d: int,
    n: int,
    n_sim: int,
    rng_seed: int,
) -> dict:
    """
    Trace lambda_min as alpha increases from 0.90 to 0.999 for a fixed (xi, n, d).
    Produces the eigenvalue decay curve shown in notebook 02.
    """
    rng = np.random.default_rng(rng_seed)
    nu = 1.0 / xi
    alpha_path = np.linspace(0.90, 0.999, 40)

    lmin_path = np.full(len(alpha_path), np.nan)
    theory_path = np.full(len(alpha_path), np.nan)

    r_ref = sample_student_t(10_000, d, nu, rng=rng)

    for j, alpha in enumerate(alpha_path):
        ref_result = minimise_cvar(r_ref, alpha, estimator="empirical")
        if not ref_result.converged:
            continue

        lmins = []
        for _ in range(n_sim):
            r_train = sample_student_t(n, d, nu, rng=rng)
            ca = condition_number_analysis(ref_result.weights, r_train,
                                           alpha, bandwidth=0.02)
            lmins.append(ca["lambda_min"])

        finite = [v for v in lmins if np.isfinite(v)]
        if finite:
            lmin_path[j] = np.median(finite)
        theory_path[j] = theoretical_lambda_min(alpha, xi, d)

    return {
        "alpha_path": alpha_path,
        "lmin_path": lmin_path,
        "theory_path": theory_path,
        "xi": xi,
        "n": n,
        "d": d,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute CVaR Hessian condition numbers across parameter grid."
    )
    parser.add_argument("--d", type=int, default=5,
                        help="Number of assets.")
    parser.add_argument("--n_sim", type=int, default=100,
                        help="Replicates per cell.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--outdir", type=str,
                        default=os.path.join(os.path.dirname(__file__),
                                             "..", "results", "raw"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if args.quick:
        alpha_grid  = np.array([0.90, 0.95, 0.99])
        xi_grid     = np.array([0.1, 0.25, 0.5])
        n_grid      = np.array([100, 500])
        n_sim       = 20
        bandwidths  = [0.02]
    else:
        alpha_grid  = np.array([0.90, 0.95, 0.975, 0.99, 0.995])
        xi_grid     = np.array([0.1, 0.17, 0.25, 0.33, 0.5])
        n_grid      = np.array([100, 250, 500, 1000, 2500])
        n_sim       = args.n_sim
        bandwidths  = [0.01, 0.02, 0.05]

    print(f"Hessian grid: d={args.d}  {len(xi_grid)} xi x {len(alpha_grid)} alpha "
          f"x {len(n_grid)} n  x  {n_sim} sims  x  {len(bandwidths)} bandwidths")

    results = run_hessian_grid(
        alpha_grid, xi_grid, n_grid,
        d=args.d, n_sim=n_sim,
        bandwidths=bandwidths,
        rng_seed=args.seed,
    )

    # Eigenvalue decay path at two representative configurations
    print("\nRunning eigenvalue decay paths...")
    paths = {}
    for xi in [0.2, 0.35, 0.5]:
        paths[xi] = run_eigenvalue_path(
            xi=xi, d=args.d, n=500, n_sim=50, rng_seed=args.seed
        )
    results["eigenvalue_paths"] = paths

    outpath = os.path.join(args.outdir, "hessian_grid.pkl")
    with open(outpath, "wb") as f:
        pickle.dump(results, f)

    print(f"\nSaved to {outpath}")
    _print_summary(results)


def _print_summary(results: dict):
    h = results["bandwidths"][0]
    lm = results["lambda_min_median"][h]
    xi_grid = results["xi_grid"]
    alpha_grid = results["alpha_grid"]

    print(f"\n--- lambda_min summary (bandwidth={h}, median across n) ---")
    print(f"{'xi':>6}  {'alpha':>7}  {'median lam_min':>15}  {'ill-posed?':>10}")
    for i, xi in enumerate(xi_grid):
        for j, alpha in enumerate(alpha_grid):
            med = np.nanmedian(lm[i, j, :])
            ill = "YES" if med < 1e-3 else "no"
            print(f"  {xi:>4.2f}    {alpha:>5.3f}    {med:>15.6f}  {ill:>10}")


if __name__ == "__main__":
    main()
