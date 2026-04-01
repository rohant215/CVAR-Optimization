"""
Empirical validation on real equity return data.

Applies the full pipeline (empirical CVaR, EVT-GPD, DRO, EVT-Net, shrinkage)
to historical equity returns and compares out-of-sample performance.

Data source: expects a CSV at data/returns.csv with columns:
    date, ticker_1, ticker_2, ..., ticker_d

If the file is not present, a synthetic dataset mimicking the key properties
of S&P 500 constituents (Student-t marginals, Gaussian copula, nu~4) is used
as a stand-in so the script always runs.

Two rolling-window protocols are run:
  Protocol 1 -- Fixed window (train=252 days, OOS=1 day)
    Standard 1-year backtest. Measures realised portfolio CVaR.
  Protocol 2 -- Expanding window (train grows, OOS=1 day)
    Tests whether more data helps. Key question: does BRAS decrease as n grows?

Output saved to results/raw/real_data_results.pkl and
results/tables/real_data_summary.csv.
"""

import argparse
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from distributions import sample_student_t
from optimizer import minimise_cvar, evaluate_out_of_sample
from cvar_estimators import empirical_cvar, hill_estimator
from shrinkage import shrinkage_portfolio, estimate_xi_from_losses
from evtnet import EVTNet, TrainingConfig, train_evtnet, predict_weights


warnings.filterwarnings("ignore", category=RuntimeWarning)

ESTIMATORS = ["empirical", "evt_gpd", "dro", "doubly_robust"]


def load_returns(data_path: str, max_assets: int = 50) -> pd.DataFrame:
    """
    Load return data from CSV. Expects date column and one column per asset.
    Drops assets with more than 5% missing values, forward-fills the rest.
    """
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    df = df.dropna(axis=1, thresh=int(0.95 * len(df)))
    df = df.ffill().dropna()
    # Restrict to max_assets to keep computation tractable
    df = df.iloc[:, :max_assets]
    print(f"  Loaded {df.shape[0]} days x {df.shape[1]} assets from {data_path}")
    return df


def generate_synthetic_returns(
    n_days: int = 2520,
    d: int = 30,
    nu: float = 4.0,
    rng_seed: int = 99,
) -> pd.DataFrame:
    """
    Synthetic equity returns mimicking S&P 500 properties:
      - Student-t marginals, nu=4 (xi=0.25, borderline regime)
      - Gaussian copula with moderate correlation (rho~0.3)
      - Daily scale (~1% daily vol)
    """
    rng = np.random.default_rng(rng_seed)
    returns = sample_student_t(n_days, d, nu, rng=rng, copula="gaussian")
    returns = returns * 0.01  # scale to daily returns

    dates = pd.date_range("2015-01-02", periods=n_days, freq="B")
    cols  = [f"asset_{i+1:02d}" for i in range(d)]
    df    = pd.DataFrame(returns, index=dates, columns=cols)
    print(f"  Using synthetic data: {n_days} days x {d} assets  (nu={nu}, xi=0.25)")
    return df


def rolling_backtest_all_estimators(
    returns: np.ndarray,
    alpha: float,
    train_window: int,
    estimators: list,
    evtnet_model: EVTNet = None,
    device: str = "cpu",
) -> dict:
    """
    Run a fixed-window rolling backtest for all estimators simultaneously,
    advancing one period at a time.

    Returns a dict keyed by estimator name, each containing:
      weights_history : (n_periods, d)
      oos_losses      : (n_periods,)
      oos_cvar_rolling: (n_periods,) -- CVaR of last 22 losses (approx 1-month)
    """
    n_total, d = returns.shape
    n_periods   = n_total - train_window

    results = {
        est: {
            "weights_history":  np.zeros((n_periods, d)),
            "oos_losses":       np.zeros(n_periods),
            "oos_cvar_rolling": np.full(n_periods, np.nan),
        }
        for est in (estimators + (["evtnet"] if evtnet_model is not None else []))
    }

    for t in range(n_periods):
        r_train = returns[t : t + train_window]
        r_next  = returns[t + train_window : t + train_window + 1]

        for est in estimators:
            opt = minimise_cvar(r_train, alpha, estimator=est)
            w   = opt.weights if opt.converged else np.ones(d) / d
            results[est]["weights_history"][t] = w
            results[est]["oos_losses"][t]       = float(-(r_next @ w).sum())

        if evtnet_model is not None:
            w_nn = predict_weights(evtnet_model, r_train, device=device)
            results["evtnet"]["weights_history"][t] = w_nn
            results["evtnet"]["oos_losses"][t]       = float(-(r_next @ w_nn).sum())

        # Equal weight
        if "equal_weight" not in results:
            results["equal_weight"] = {
                "weights_history":  np.ones((n_periods, d)) / d,
                "oos_losses":       np.zeros(n_periods),
                "oos_cvar_rolling": np.full(n_periods, np.nan),
            }
        w_eq = np.ones(d) / d
        results["equal_weight"]["oos_losses"][t] = float(-(r_next @ w_eq).sum())

        # Rolling 22-day CVaR for each estimator
        if t >= 21:
            for est in results:
                window_losses = results[est]["oos_losses"][t - 21 : t + 1]
                results[est]["oos_cvar_rolling"][t] = empirical_cvar(
                    window_losses, alpha
                )

        if t % 50 == 0:
            print(f"\r  t={t}/{n_periods}   ", end="", flush=True)

    print()
    return results


def expanding_window_backtest(
    returns: np.ndarray,
    alpha: float,
    min_train: int,
    estimator: str = "empirical",
) -> dict:
    """
    Expanding-window protocol: train on all data up to t, evaluate at t+1.
    Tracks how BRAS and OOS CVaR evolve as the training window grows.
    """
    from bras_metric import compute_bras
    from distributions import tail_index_from_nu

    n_total, d = returns.shape
    n_periods = n_total - min_train

    oos_losses     = np.zeros(n_periods)
    bras_estimates = np.full(n_periods, np.nan)
    xi_estimates   = np.full(n_periods, np.nan)
    n_train_sizes  = np.zeros(n_periods, dtype=int)

    for t in range(n_periods):
        n_train  = min_train + t
        r_train  = returns[:n_train]
        r_next   = returns[n_train : n_train + 1]

        opt = minimise_cvar(r_train, alpha, estimator=estimator)
        w   = opt.weights if opt.converged else np.ones(d) / d

        oos_losses[t]    = float(-(r_next @ w).sum())
        n_train_sizes[t] = n_train

        # Estimate BRAS using current training data
        losses_train = -(r_train @ w)
        xi_hat = estimate_xi_from_losses(losses_train)
        xi_estimates[t] = xi_hat

        # Proxy weight error: weight distance from equal weighting
        # (stand-in for ||w_hat - w*|| when w* is unknown)
        err_sq = float(np.sum((w - np.ones(d) / d) ** 2))
        br = compute_bras(np.array([err_sq]), alpha, xi_hat, n_train, d)
        bras_estimates[t] = br.bras_score

    return {
        "oos_losses":     oos_losses,
        "bras_estimates": bras_estimates,
        "xi_estimates":   xi_estimates,
        "n_train_sizes":  n_train_sizes,
        "estimator":      estimator,
    }


def compute_performance_table(
    backtest_results: dict,
    alpha: float,
) -> pd.DataFrame:
    """
    Summarise OOS performance across estimators.
    Reports: mean OOS CVaR, OOS CVaR standard deviation, Sharpe-like ratio,
    max drawdown of the loss series, and mean portfolio turnover.
    """
    rows = []
    for est, res in backtest_results.items():
        losses = res["oos_losses"]
        finite = losses[np.isfinite(losses)]
        if len(finite) < 10:
            continue

        cvar_oos  = empirical_cvar(finite, alpha)
        cvar_std  = np.std([
            empirical_cvar(finite[max(0, t-21):t+1], alpha)
            for t in range(21, len(finite))
            if len(finite[max(0, t-21):t+1]) > 5
        ]) if len(finite) > 21 else np.nan

        sharpe = -np.mean(finite) / (np.std(finite) + 1e-10)
        max_dd = _max_drawdown(finite)

        weights_hist = res.get("weights_history")
        if weights_hist is not None and len(weights_hist) > 1:
            turnover = np.mean(
                np.sum(np.abs(np.diff(weights_hist, axis=0)), axis=1)
            )
        else:
            turnover = np.nan

        rows.append({
            "estimator":   est,
            "oos_cvar":    round(cvar_oos, 5),
            "cvar_std":    round(cvar_std, 5) if not np.isnan(cvar_std) else np.nan,
            "sharpe":      round(sharpe, 4),
            "max_drawdown": round(max_dd, 4),
            "turnover":    round(turnover, 4) if not np.isnan(turnover) else np.nan,
        })

    df = pd.DataFrame(rows).set_index("estimator")
    df = df.sort_values("oos_cvar")
    return df


def _max_drawdown(losses: np.ndarray) -> float:
    cum_losses = np.cumsum(losses)
    running_max = np.maximum.accumulate(cum_losses)
    drawdowns = running_max - cum_losses
    return float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(
        description="Empirical backtest on real or synthetic equity returns."
    )
    parser.add_argument("--data", type=str, default=None,
                        help="Path to returns CSV. If omitted, uses synthetic data.")
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--train_window", type=int, default=252,
                        help="Fixed rolling window size in trading days.")
    parser.add_argument("--max_assets", type=int, default=30)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--outdir", type=str,
                        default=os.path.join(os.path.dirname(__file__),
                                             "..", "results"))
    args = parser.parse_args()

    raw_dir    = os.path.join(args.outdir, "raw")
    tables_dir = os.path.join(args.outdir, "tables")
    model_dir  = os.path.join(args.outdir, "models")
    for d_ in [raw_dir, tables_dir, model_dir]:
        os.makedirs(d_, exist_ok=True)

    print("Loading data...")
    if args.data and os.path.exists(args.data):
        df = load_returns(args.data, max_assets=args.max_assets)
    else:
        if args.quick:
            df = generate_synthetic_returns(n_days=504, d=10, rng_seed=args.seed)
        else:
            df = generate_synthetic_returns(n_days=2520, d=args.max_assets,
                                            rng_seed=args.seed)

    returns = df.values.astype(float)
    n_total, d = returns.shape

    # Optionally train EVT-Net on the first half of data
    evtnet_model = None
    evtnet_model_path = os.path.join(model_dir, "evtnet_real_data.pt")

    if not args.quick:
        print("\nTraining EVT-Net on first half of data...")
        half = n_total // 2
        train_cfg = TrainingConfig(
            n_epochs=60, train_window=min(200, args.train_window),
            val_window=50, batch_size=16, patience=10,
        )
        evtnet_model = EVTNet(d=d, hidden_dim=64, n_tcn_layers=3, alpha=args.alpha)
        train_evtnet(evtnet_model, returns[:half], train_cfg,
                     device=args.device, verbose=True)
        import torch
        torch.save(evtnet_model.state_dict(), evtnet_model_path)
        print(f"EVT-Net saved to {evtnet_model_path}")

    print(f"\nRunning rolling backtest: train={args.train_window}, "
          f"alpha={args.alpha}, d={d}...")

    rolling = rolling_backtest_all_estimators(
        returns, args.alpha,
        train_window=args.train_window,
        estimators=ESTIMATORS,
        evtnet_model=evtnet_model,
        device=args.device,
    )

    print("\nRunning expanding-window backtest (empirical CVaR)...")
    expanding = expanding_window_backtest(
        returns, args.alpha,
        min_train=args.train_window,
        estimator="empirical",
    )

    perf_table = compute_performance_table(rolling, args.alpha)
    print("\n--- Out-of-sample performance ---")
    print(perf_table.to_string())

    # Save results
    results = {
        "rolling":      rolling,
        "expanding":    expanding,
        "perf_table":   perf_table,
        "alpha":        args.alpha,
        "train_window": args.train_window,
        "n_assets":     d,
        "n_obs":        n_total,
        "dates":        df.index.tolist(),
        "asset_names":  df.columns.tolist(),
    }
    out_pkl = os.path.join(raw_dir, "real_data_results.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump(results, f)

    out_csv = os.path.join(tables_dir, "real_data_summary.csv")
    perf_table.to_csv(out_csv)

    print(f"\nResults saved to {out_pkl}")
    print(f"Summary table saved to {out_csv}")


if __name__ == "__main__":
    main()
