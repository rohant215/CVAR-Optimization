"""
Train EVT-Net and the ill-posedness shrinkage scorer, then evaluate both
on the synthetic simulation grid.

Two experiments are run here:

  Experiment A -- EVT-Net vs baselines on the BRAS grid.
    For each (xi, alpha, n) configuration we train EVT-Net on synthetic
    data and compute its BRAS score. This tests whether the neural
    architecture pushes the phase boundary relative to the classical estimators.

  Experiment B -- Shrinkage scorer training and evaluation.
    We build a training dataset from the phase diagram results, train the
    IllPosednessScorer MLP, then compare the shrinkage portfolio against
    both w_CVaR and w_equal across the grid.

Output saved to:
  results/raw/evtnet_results.pkl
  results/models/evtnet_{xi}_{alpha}.pt    (one model per configuration)
  results/models/shrinkage_scorer.pt
  results/logs/evtnet_training.json
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from distributions import sample_student_t
from optimizer import minimise_cvar, evaluate_out_of_sample
from bras_metric import compute_bras
from evtnet import EVTNet, TrainingConfig, train_evtnet, predict_weights
from shrinkage import (
    IllPosednessScorer,
    ShrinkageTrainingConfig,
    train_shrinkage_scorer,
    shrinkage_portfolio,
    estimate_xi_from_losses,
)
from cvar_estimators import empirical_cvar


def run_evtnet_bras(
    alpha_grid: np.ndarray,
    xi_grid: np.ndarray,
    n_grid: np.ndarray,
    d: int,
    n_sim_eval: int,
    train_cfg: TrainingConfig,
    rng_seed: int,
    model_dir: str,
    device: str,
) -> dict:
    """
    For each (xi, alpha) pair, train one EVT-Net on a large synthetic dataset
    then evaluate BRAS on n_sim_eval replicates across n_grid.

    We train one model per (xi, alpha) pair -- not per (xi, alpha, n) -- since
    the model should generalise across sample sizes at test time.
    """
    rng = np.random.default_rng(rng_seed)
    shape = (len(xi_grid), len(alpha_grid), len(n_grid))

    bras_array     = np.full(shape, np.nan)
    oos_cvar_array = np.full(shape, np.nan)
    training_log   = {}

    for i, xi in enumerate(xi_grid):
        nu = 1.0 / xi

        for j, alpha in enumerate(alpha_grid):
            print(f"\n  Training EVT-Net: xi={xi:.2f}  alpha={alpha:.3f}")

            model = EVTNet(d=d, hidden_dim=64, n_tcn_layers=4, alpha=alpha)

            # Training data: large synthetic series
            r_train_full = sample_student_t(
                train_cfg.train_window * 20, d, nu, rng=rng
            )
            train_cfg_copy = TrainingConfig(**train_cfg.__dict__)
            history = train_evtnet(
                model, r_train_full, train_cfg_copy,
                device=device, verbose=False,
            )

            key = f"xi={xi:.2f}_alpha={alpha:.3f}"
            training_log[key] = history

            # Save model weights
            model_path = os.path.join(model_dir,
                                      f"evtnet_xi{xi:.2f}_alpha{alpha:.3f}.pt")
            torch.save(model.state_dict(), model_path)

            # Ground-truth weight
            r_ref = sample_student_t(50_000, d, nu, rng=rng)
            ref_opt = minimise_cvar(r_ref, alpha, estimator="empirical")
            if not ref_opt.converged:
                continue
            w_star = ref_opt.weights

            # Evaluate across n_grid
            for l, n in enumerate(n_grid):
                weight_errors = []
                oos_cvars = []

                for _ in range(n_sim_eval):
                    r_eval = sample_student_t(int(n), d, nu, rng=rng)
                    r_oos  = sample_student_t(2_000, d, nu, rng=rng)

                    w_hat = predict_weights(model, r_eval, device=device)
                    err_sq = float(np.sum((w_hat - w_star) ** 2))
                    oos_c  = evaluate_out_of_sample(w_hat, r_oos, alpha)

                    weight_errors.append(err_sq)
                    oos_cvars.append(oos_c)

                br = compute_bras(np.array(weight_errors), alpha, xi, int(n), d)
                bras_array[i, j, l]     = br.bras_score
                oos_cvar_array[i, j, l] = float(np.mean(oos_cvars))

                print(f"    n={int(n):5d}  BRAS={br.bras_score:.3f}", flush=True)

    return {
        "estimator":      "evtnet",
        "alpha_grid":     alpha_grid,
        "xi_grid":        xi_grid,
        "n_grid":         n_grid,
        "d":              d,
        "bras_array":     bras_array,
        "oos_cvar_array": oos_cvar_array,
        "training_log":   training_log,
    }


def build_shrinkage_training_data(
    alpha_grid: np.ndarray,
    xi_grid: np.ndarray,
    n_values: list,
    d: int,
    n_per_cell: int,
    rng_seed: int,
) -> list:
    """
    Build the training dataset for the IllPosednessScorer.
    Each entry contains the features and labels needed by train_shrinkage_scorer.
    """
    rng = np.random.default_rng(rng_seed)
    data = []

    for xi in xi_grid:
        nu = 1.0 / xi
        for alpha in alpha_grid:
            for n in n_values:
                for _ in range(n_per_cell):
                    r_train = sample_student_t(int(n), d, nu, rng=rng)
                    r_oos   = sample_student_t(2_000, d, nu, rng=rng)

                    opt_cvar = minimise_cvar(r_train, alpha, estimator="empirical")
                    if not opt_cvar.converged:
                        continue

                    w_cvar  = opt_cvar.weights
                    w_equal = np.ones(d) / d

                    oos_cvar_cvar  = evaluate_out_of_sample(w_cvar,  r_oos, alpha)
                    oos_cvar_equal = evaluate_out_of_sample(w_equal, r_oos, alpha)

                    # Hill estimate of xi from the in-sample losses
                    losses = -(r_train @ w_cvar)
                    xi_hat = estimate_xi_from_losses(losses)

                    data.append({
                        "xi":             xi_hat,
                        "n":              int(n),
                        "alpha":          alpha,
                        "d":              d,
                        "w_cvar":         w_cvar,
                        "w_equal":        w_equal,
                        "oos_cvar_cvar":  oos_cvar_cvar,
                        "oos_cvar_equal": oos_cvar_equal,
                        "returns_oos":    r_oos,
                    })

    return data


def evaluate_shrinkage(
    scorer: IllPosednessScorer,
    alpha_grid: np.ndarray,
    xi_grid: np.ndarray,
    n_grid: np.ndarray,
    d: int,
    n_sim: int,
    rng_seed: int,
) -> dict:
    """
    Evaluate the shrinkage portfolio (both analytical and learned versions)
    against the CVaR optimiser and equal-weight benchmarks.
    """
    rng = np.random.default_rng(rng_seed)
    shape = (len(xi_grid), len(alpha_grid), len(n_grid))

    oos_cvar_shrink_analytical = np.full(shape, np.nan)
    oos_cvar_shrink_learned    = np.full(shape, np.nan)
    lambda_analytical          = np.full(shape, np.nan)
    lambda_learned             = np.full(shape, np.nan)

    for i, xi in enumerate(xi_grid):
        nu = 1.0 / xi
        for j, alpha in enumerate(alpha_grid):
            for l, n in enumerate(n_grid):
                oos_a, oos_l, lam_a, lam_l = [], [], [], []

                for _ in range(n_sim):
                    r_train = sample_student_t(int(n), d, nu, rng=rng)
                    r_oos   = sample_student_t(2_000, d, nu, rng=rng)

                    opt = minimise_cvar(r_train, alpha, estimator="empirical")
                    if not opt.converged:
                        continue

                    losses  = -(r_train @ opt.weights)
                    xi_hat  = estimate_xi_from_losses(losses)

                    shrink_a = shrinkage_portfolio(
                        opt.weights, alpha, xi_hat, int(n), method="analytical"
                    )
                    shrink_l = shrinkage_portfolio(
                        opt.weights, alpha, xi_hat, int(n),
                        scorer=scorer, method="learned"
                    )

                    oos_a.append(evaluate_out_of_sample(shrink_a["weights"], r_oos, alpha))
                    oos_l.append(evaluate_out_of_sample(shrink_l["weights"], r_oos, alpha))
                    lam_a.append(shrink_a["lambda"])
                    lam_l.append(shrink_l["lambda"])

                if oos_a:
                    oos_cvar_shrink_analytical[i, j, l] = np.mean(oos_a)
                    oos_cvar_shrink_learned[i, j, l]    = np.mean(oos_l)
                    lambda_analytical[i, j, l]           = np.mean(lam_a)
                    lambda_learned[i, j, l]              = np.mean(lam_l)

    return {
        "oos_cvar_shrink_analytical": oos_cvar_shrink_analytical,
        "oos_cvar_shrink_learned":    oos_cvar_shrink_learned,
        "lambda_analytical":          lambda_analytical,
        "lambda_learned":             lambda_learned,
        "alpha_grid": alpha_grid,
        "xi_grid":    xi_grid,
        "n_grid":     n_grid,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate EVT-Net and shrinkage estimator."
    )
    parser.add_argument("--d", type=int, default=10)
    parser.add_argument("--n_sim_eval", type=int, default=100,
                        help="Evaluation replicates for BRAS computation.")
    parser.add_argument("--n_sim_shrinkage", type=int, default=50,
                        help="Replicates for shrinkage evaluation.")
    parser.add_argument("--n_epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip_evtnet", action="store_true",
                        help="Skip EVT-Net training; only run shrinkage.")
    parser.add_argument("--outdir", type=str,
                        default=os.path.join(os.path.dirname(__file__),
                                             "..", "results"))
    args = parser.parse_args()

    raw_dir   = os.path.join(args.outdir, "raw")
    model_dir = os.path.join(args.outdir, "models")
    log_dir   = os.path.join(args.outdir, "logs")
    for d_ in [raw_dir, model_dir, log_dir]:
        os.makedirs(d_, exist_ok=True)

    if args.quick:
        alpha_grid = np.array([0.95, 0.99])
        xi_grid    = np.array([0.2, 0.35])
        n_grid     = np.array([250, 500])
        n_per_cell = 10
    else:
        alpha_grid = np.array([0.90, 0.95, 0.975, 0.99, 0.995])
        xi_grid    = np.array([0.1, 0.17, 0.25, 0.33, 0.5])
        n_grid     = np.array([100, 250, 500, 1000, 2500])
        n_per_cell = 30

    train_cfg = TrainingConfig(
        n_epochs=args.n_epochs,
        train_window=200,
        val_window=50,
        batch_size=16,
        patience=12,
    )

    all_results = {}

    if not args.skip_evtnet:
        print("=== Experiment A: EVT-Net BRAS ===")
        evtnet_results = run_evtnet_bras(
            alpha_grid, xi_grid, n_grid,
            d=args.d,
            n_sim_eval=args.n_sim_eval,
            train_cfg=train_cfg,
            rng_seed=args.seed,
            model_dir=model_dir,
            device=args.device,
        )
        all_results["evtnet"] = evtnet_results

        # Save training logs separately for inspection
        log_path = os.path.join(log_dir, "evtnet_training.json")
        with open(log_path, "w") as f:
            # Convert numpy arrays in training_log to lists for JSON serialisation
            serialisable = {
                k: {kk: [float(v) for v in vv] for kk, vv in hist.items()}
                for k, hist in evtnet_results["training_log"].items()
            }
            json.dump(serialisable, f, indent=2)
        print(f"Training logs saved to {log_path}")

    print("\n=== Experiment B: Shrinkage scorer ===")
    print("Building training data...")
    shrink_train_data = build_shrinkage_training_data(
        alpha_grid, xi_grid,
        n_values=[100, 250, 500, 1000],
        d=args.d,
        n_per_cell=n_per_cell,
        rng_seed=args.seed + 1,
    )
    print(f"  {len(shrink_train_data)} training examples generated.")

    scorer = IllPosednessScorer(hidden=32)
    shrink_cfg = ShrinkageTrainingConfig(n_epochs=200, lr=5e-4, batch_size=64)
    shrink_history = train_shrinkage_scorer(
        scorer, shrink_train_data, shrink_cfg, verbose=True
    )
    all_results["shrinkage_training_history"] = shrink_history

    scorer_path = os.path.join(model_dir, "shrinkage_scorer.pt")
    torch.save(scorer.state_dict(), scorer_path)
    print(f"Shrinkage scorer saved to {scorer_path}")

    print("\nEvaluating shrinkage portfolios...")
    shrink_eval = evaluate_shrinkage(
        scorer, alpha_grid, xi_grid, n_grid,
        d=args.d, n_sim=args.n_sim_shrinkage, rng_seed=args.seed + 2,
    )
    all_results["shrinkage_eval"] = shrink_eval

    out_path = os.path.join(raw_dir, "evtnet_results.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(all_results, f)
    print(f"\nAll results saved to {out_path}")

    _print_summary(shrink_eval)


def _print_summary(shrink_eval: dict):
    xi_grid    = shrink_eval["xi_grid"]
    alpha_grid = shrink_eval["alpha_grid"]
    n_grid     = shrink_eval["n_grid"]

    print("\n--- Shrinkage lambda (analytical) at largest n ---")
    print(f"{'xi':>6}  {'alpha':>7}  {'lambda':>8}  {'retreating?':>12}")
    l = len(n_grid) - 1
    for i, xi in enumerate(xi_grid):
        for j, alpha in enumerate(alpha_grid):
            lam = shrink_eval["lambda_analytical"][i, j, l]
            retreating = "YES" if lam > 0.5 else "no"
            print(f"  {xi:>4.2f}    {alpha:>5.3f}    {lam:>8.3f}  {retreating:>12}")


if __name__ == "__main__":
    main()
