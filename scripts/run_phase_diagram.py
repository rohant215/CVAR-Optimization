"""
Compute the BRAS phase diagram across the (alpha, xi, n, d) grid.

Speed design:
  - One LP per replicate (no Nelder-Mead, no restarts)
  - Parallel across (xi, alpha) pairs via multiprocessing
  - OOS evaluation on 500 draws, not 2000
  - Default n_sim=100 (sufficient for median BRAS); use --n_sim 500 for final runs
  - Results saved per estimator immediately so a crash loses at most one estimator

Typical runtimes on a MacBook (d=10, n_sim=100, full alpha/xi grid):
  empirical      ~4 min
  evt_gpd        ~6 min
  dro            ~4 min   (same LP as empirical, different value)
  doubly_robust  ~4 min

Usage:
    python -m scripts.run_phase_diagram --estimator evt_gpd --quick
    python -m scripts.run_phase_diagram --estimator all --n_sim 100
    python -m scripts.run_phase_diagram --estimator empirical --n_sim 500 --d 20
"""

import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool, cpu_count
from typing import Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from distributions import sample_student_t
from optimizer import minimise_cvar, evaluate_out_of_sample
from bras_metric import compute_bras, phase_boundary_n_star

ESTIMATORS = ["empirical", "evt_gpd", "dro", "doubly_robust"]


# ---------------------------------------------------------------------------
# Single-cell worker — runs in a subprocess
# ---------------------------------------------------------------------------

def _cell_worker(args):
    """
    Compute BRAS for one (xi, alpha, n) cell. Called by multiprocessing.Pool.

    Returns (i_xi, i_alpha, i_n, bras_score, mean_weight_error, mean_oos_cvar, n_conv).
    """
    (
        i_xi, xi, i_alpha, alpha, i_n, n,
        d, n_sim, estimator, k_gpd, n_ref, n_oos, rng_seed,
    ) = args

    rng = np.random.default_rng(rng_seed)
    nu  = 1.0 / xi

    # Ground-truth weights from large reference draw
    r_ref    = sample_student_t(n_ref, d, nu, rng=rng)
    ref_opt  = minimise_cvar(r_ref, alpha, estimator="empirical")
    if not ref_opt.converged:
        return (i_xi, i_alpha, i_n, np.nan, np.nan, np.nan, 0)
    w_star = ref_opt.weights

    weight_errors, oos_cvars = [], []

    for _ in range(n_sim):
        r_train = sample_student_t(int(n), d, nu, rng=rng)
        r_oos   = sample_student_t(n_oos, d, nu, rng=rng)

        opt = minimise_cvar(r_train, alpha, estimator=estimator, k=k_gpd)
        if not opt.converged:
            continue

        weight_errors.append(float(np.sum((opt.weights - w_star) ** 2)))
        oos_cvars.append(evaluate_out_of_sample(opt.weights, r_oos, alpha))

    if len(weight_errors) < 2:
        return (i_xi, i_alpha, i_n, np.nan, np.nan, np.nan, len(weight_errors))

    br = compute_bras(np.array(weight_errors), alpha, xi, int(n), d)
    return (
        i_xi, i_alpha, i_n,
        br.bras_score,
        br.weight_error_sq,
        float(np.mean(oos_cvars)),
        len(weight_errors),
    )


# ---------------------------------------------------------------------------
# Run one estimator across the full grid
# ---------------------------------------------------------------------------

def run_single_estimator(
    estimator: str,
    alpha_grid: np.ndarray,
    xi_grid: np.ndarray,
    n_grid: np.ndarray,
    d: int,
    n_sim: int,
    rng_seed: int,
    k_gpd: Optional[int],
    n_ref: int,
    n_oos: int,
    n_workers: int,
) -> dict:
    shape = (len(xi_grid), len(alpha_grid), len(n_grid))
    bras_array         = np.full(shape, np.nan)
    weight_error_array = np.full(shape, np.nan)
    oos_cvar_array     = np.full(shape, np.nan)
    n_converged_array  = np.zeros(shape, dtype=int)

    # Build task list — one entry per (xi, alpha, n) cell
    tasks = []
    for i, xi in enumerate(xi_grid):
        for j, alpha in enumerate(alpha_grid):
            for l, n in enumerate(n_grid):
                # Unique seed per cell so replicates are independent
                cell_seed = rng_seed + i * 10000 + j * 1000 + l * 100
                tasks.append((
                    i, xi, j, alpha, l, n,
                    d, n_sim, estimator, k_gpd, n_ref, n_oos, cell_seed,
                ))

    total = len(tasks)
    done  = 0
    t0    = time.time()

    print(f"  {total} cells, {n_workers} workers")

    with Pool(processes=n_workers) as pool:
        for result in pool.imap_unordered(_cell_worker, tasks, chunksize=1):
            i_xi, i_alpha, i_n, bras, werr, oos_c, n_conv = result
            bras_array[i_xi, i_alpha, i_n]         = bras
            weight_error_array[i_xi, i_alpha, i_n] = werr
            oos_cvar_array[i_xi, i_alpha, i_n]     = oos_c
            n_converged_array[i_xi, i_alpha, i_n]  = n_conv

            done += 1
            elapsed   = time.time() - t0
            rate      = done / elapsed if elapsed > 0 else 1.0
            remaining = (total - done) / rate

            xi_val    = xi_grid[i_xi]
            alpha_val = alpha_grid[i_alpha]
            n_val     = int(n_grid[i_n])
            bras_str  = f"{bras:.3f}" if not np.isnan(bras) else "nan "
            print(
                f"\r  [{estimator}] {done}/{total}"
                f"  xi={xi_val:.2f}  alpha={alpha_val:.3f}  n={n_val:5d}"
                f"  BRAS={bras_str}  ETA {remaining:5.0f}s   ",
                end="",
                flush=True,
            )

    print()
    return {
        "estimator":          estimator,
        "alpha_grid":         alpha_grid,
        "xi_grid":            xi_grid,
        "n_grid":             n_grid,
        "d":                  d,
        "n_sim":              n_sim,
        "bras_array":         bras_array,
        "weight_error_array": weight_error_array,
        "oos_cvar_array":     oos_cvar_array,
        "n_converged_array":  n_converged_array,
    }


# ---------------------------------------------------------------------------
# Equal-weight baseline and phase boundary
# ---------------------------------------------------------------------------

def run_equal_weight_baseline(
    alpha_grid, xi_grid, n_grid, d, n_sim, rng_seed, n_oos,
):
    rng     = np.random.default_rng(rng_seed)
    shape   = (len(xi_grid), len(alpha_grid), len(n_grid))
    oos_arr = np.full(shape, np.nan)
    w_eq    = np.ones(d) / d

    for i, xi in enumerate(xi_grid):
        nu = 1.0 / xi
        for j, alpha in enumerate(alpha_grid):
            for l in range(len(n_grid)):
                vals = [
                    evaluate_out_of_sample(
                        w_eq, sample_student_t(n_oos, d, nu, rng=rng), alpha
                    )
                    for _ in range(n_sim)
                ]
                oos_arr[i, j, l] = float(np.mean(vals))

    return {
        "estimator":    "equal_weight",
        "alpha_grid":   alpha_grid,
        "xi_grid":      xi_grid,
        "n_grid":       n_grid,
        "d":            d,
        "oos_cvar_array": oos_arr,
    }


def run_phase_boundary(alpha_grid, xi_grid, d):
    boundary = np.array([
        [phase_boundary_n_star(a, x, d) for a in alpha_grid]
        for x in xi_grid
    ])
    return {"boundary": boundary, "alpha_grid": alpha_grid,
            "xi_grid": xi_grid, "d": d}


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def _print_summary(results_by_estimator, xi_grid, alpha_grid, n_grid):
    print("\n--- BRAS at largest n (median across xi) ---")
    l = len(n_grid) - 1
    header = f"{'alpha':>7}" + "".join(
        f"  {e[:12]:>12}" for e in results_by_estimator
    )
    print(header)
    for j, alpha in enumerate(alpha_grid):
        row = f"  {alpha:>5.3f}"
        for est, res in results_by_estimator.items():
            med = np.nanmedian(res["bras_array"][:, j, l])
            flag = " *" if med > 1.0 else "  "
            row += f"  {med:>10.3f}{flag}"
        print(row)
    print("  (* BRAS > 1 = ill-posed regime)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute BRAS phase diagram."
    )
    parser.add_argument("--estimator", default="all",
                        choices=ESTIMATORS + ["all"])
    parser.add_argument("--d",      type=int, default=10)
    parser.add_argument("--n_sim",  type=int, default=100,
                        help="Replicates per cell. 100 is fast; use 500 for final runs.")
    parser.add_argument("--seed",   type=int, default=0)
    parser.add_argument("--quick",  action="store_true",
                        help="Tiny grid for smoke-testing.")
    parser.add_argument("--workers", type=int, default=max(1, cpu_count() - 1),
                        help="Parallel workers. Default: nCPU - 1.")
    parser.add_argument("--outdir", default=os.path.join(
        os.path.dirname(__file__), "..", "results", "raw"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if args.quick:
        alpha_grid = np.array([0.90, 0.95, 0.99])
        xi_grid    = np.array([0.10, 0.25, 0.50])
        n_grid     = np.array([100, 250, 500])
        n_sim      = 20
        n_ref      = 5_000
        n_oos      = 200
    else:
        alpha_grid = np.array([0.90, 0.95, 0.975, 0.99, 0.995])
        xi_grid    = np.array([0.10, 0.17, 0.25, 0.33, 0.50])
        n_grid     = np.array([100, 250, 500, 1000, 2500])
        n_sim      = args.n_sim
        n_ref      = 20_000
        n_oos      = 500

    estimators_to_run = ESTIMATORS if args.estimator == "all" else [args.estimator]

    print(f"Phase diagram  d={args.d}  estimators={estimators_to_run}")
    print(f"Grid: {len(xi_grid)} xi × {len(alpha_grid)} alpha × {len(n_grid)} n  "
          f"× {n_sim} sims  |  workers={args.workers}")
    cells = len(xi_grid) * len(alpha_grid) * len(n_grid)
    print(f"Cells per estimator: {cells}\n")

    results_by_estimator = {}

    for est in estimators_to_run:
        print(f"=== {est} ===")
        res = run_single_estimator(
            est, alpha_grid, xi_grid, n_grid,
            d=args.d, n_sim=n_sim, rng_seed=args.seed,
            k_gpd=None, n_ref=n_ref, n_oos=n_oos,
            n_workers=args.workers,
        )
        results_by_estimator[est] = res

        ind_path = os.path.join(args.outdir, f"phase_diagram_{est}.pkl")
        with open(ind_path, "wb") as f:
            pickle.dump(res, f)
        print(f"  Saved to {ind_path}\n")

    print("=== equal-weight baseline ===")
    eq = run_equal_weight_baseline(
        alpha_grid, xi_grid, n_grid,
        d=args.d, n_sim=n_sim, rng_seed=args.seed + 99,
        n_oos=n_oos,
    )

    print("Computing phase boundary...")
    boundary = run_phase_boundary(alpha_grid, xi_grid, d=args.d)

    combined = {
        "estimators":    results_by_estimator,
        "equal_weight":  eq,
        "phase_boundary": boundary,
    }
    combined_path = os.path.join(args.outdir, "phase_diagram_combined.pkl")
    with open(combined_path, "wb") as f:
        pickle.dump(combined, f)
    print(f"Combined results saved to {combined_path}")

    _print_summary(results_by_estimator, xi_grid, alpha_grid, n_grid)


if __name__ == "__main__":
    main()
