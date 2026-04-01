"""
Tail-aware shrinkage estimator (proposal Section 5.3).

The key idea is to interpolate between the CVaR optimiser and the equal-weight
benchmark as a function of estimated ill-posedness:

    w_shrink = (1 - lambda_hat) * w_CVaR + lambda_hat * (1/d)

where lambda_hat in [0,1] is an ill-posedness score predicted from features
(xi_hat, n, alpha, d).

Two approaches are implemented:
  1. Rule-based shrinkage: lambda = f(BRAS_hat) derived analytically
  2. Learned shrinkage: lambda predicted by a small MLP trained to minimise
     regret of w_shrink relative to both w_CVaR and w_equal on a validation set.

The theoretical question (Section 5.3) is whether knowing the ill-posedness
score (even approximately) provides gains over blind equal weighting. We test
this by comparing the out-of-sample CVaR of w_shrink against both endpoints.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from typing import Optional
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Rule-based shrinkage
# ---------------------------------------------------------------------------

def analytical_lambda(
    alpha: float,
    xi: float,
    n: int,
    d: int,
) -> float:
    """
    Shrinkage intensity derived from the phase boundary formula.

    lambda = sigmoid( log(n / n_star(alpha, xi, d)) )

    When n >> n_star, lambda -> 0 (trust the CVaR optimiser).
    When n << n_star, lambda -> 1 (retreat to equal weighting).
    When n = n_star,  lambda = 0.5 (equal blend at the boundary).

    This is a smooth monotone function of the log-ratio n/n_star.
    """
    from bras_metric import phase_boundary_n_star

    n_star = phase_boundary_n_star(alpha, xi, d)
    if np.isinf(n_star):
        return 1.0  # absolutely ill-posed: always retreat

    log_ratio = np.log(float(n) / max(n_star, 1.0))
    return float(1.0 / (1.0 + np.exp(log_ratio)))  # sigmoid(-log(n/n*))


def rule_based_shrinkage(
    w_cvar: np.ndarray,
    alpha: float,
    xi_hat: float,
    n: int,
) -> np.ndarray:
    """
    Apply analytical shrinkage towards equal weighting.

    xi_hat is an estimate of the tail index, typically from the Hill estimator
    applied to the empirical loss series.
    """
    d = len(w_cvar)
    lam = analytical_lambda(alpha, xi_hat, n, d)
    w_equal = np.ones(d) / d
    return (1.0 - lam) * w_cvar + lam * w_equal


# ---------------------------------------------------------------------------
# Learned shrinkage: auxiliary MLP
# ---------------------------------------------------------------------------

class IllPosednessScorer(nn.Module):
    """
    Small MLP that maps features (xi_hat, log(n), alpha, log(d)) to lambda in [0,1].

    Input features (4-dimensional):
      xi_hat  -- estimated tail index (Hill estimator)
      log(n)  -- log sample size
      alpha   -- confidence level
      log(d)  -- log number of assets

    Output: scalar lambda in [0, 1] via sigmoid.
    """

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)

    def predict(self, xi: float, n: int, alpha: float, d: int) -> float:
        feats = torch.FloatTensor([[xi, np.log(n), alpha, np.log(d)]])
        with torch.no_grad():
            return float(self.forward(feats))


@dataclass
class ShrinkageTrainingConfig:
    n_epochs: int = 200
    lr: float = 5e-4
    batch_size: int = 64
    regret_weight: float = 0.5  # balance between CVaR regret and equal-weight regret


def train_shrinkage_scorer(
    scorer: IllPosednessScorer,
    training_data: list,
    config: ShrinkageTrainingConfig,
    verbose: bool = True,
) -> dict:
    """
    Train the ill-posedness scorer on simulation data.

    training_data is a list of dicts, each containing:
      {
        'xi': float,
        'n': int,
        'alpha': float,
        'd': int,
        'w_cvar': np.ndarray,
        'w_equal': np.ndarray,
        'oos_cvar_cvar': float,      # out-of-sample CVaR of w_CVaR
        'oos_cvar_equal': float,     # out-of-sample CVaR of w_equal
        'returns_oos': np.ndarray,   # OOS returns for evaluation
      }

    The loss is the regret of the shrinkage portfolio relative to the better
    of w_CVaR and w_equal on the OOS sample.
    """
    from cvar_estimators import empirical_cvar

    optimiser = Adam(scorer.parameters(), lr=config.lr)
    history = {"loss": []}

    for epoch in range(config.n_epochs):
        np.random.shuffle(training_data)
        epoch_losses = []

        for i in range(0, len(training_data), config.batch_size):
            batch = training_data[i : i + config.batch_size]
            if not batch:
                continue

            features = torch.FloatTensor([
                [item["xi"], np.log(item["n"]), item["alpha"], np.log(item["d"])]
                for item in batch
            ])
            lambdas = scorer(features)  # (batch,)

            batch_loss = torch.tensor(0.0)
            for b_idx, item in enumerate(batch):
                lam = lambdas[b_idx]
                w_c = torch.FloatTensor(item["w_cvar"])
                w_e = torch.FloatTensor(item["w_equal"])
                w_shrink = (1.0 - lam) * w_c + lam * w_e

                # Compute OOS CVaR of the shrinkage portfolio
                w_np = w_shrink.detach().numpy()
                oos_losses = -(item["returns_oos"] @ w_np)
                oos_cvar_shrink = empirical_cvar(oos_losses, item["alpha"])

                # Regret vs the better endpoint
                best_oos = min(item["oos_cvar_cvar"], item["oos_cvar_equal"])
                regret = torch.tensor(oos_cvar_shrink - best_oos, dtype=torch.float32)

                # Differentiable component: push lambda toward 1 when CVaR is bad
                if item["oos_cvar_equal"] < item["oos_cvar_cvar"]:
                    # equal weighting wins: push lambda up
                    diff_loss = (1.0 - lam) ** 2
                else:
                    # CVaR optimiser wins: push lambda down
                    diff_loss = lam ** 2

                batch_loss = batch_loss + regret.detach() + config.regret_weight * diff_loss

            batch_loss = batch_loss / len(batch)
            optimiser.zero_grad()
            batch_loss.backward()
            optimiser.step()
            epoch_losses.append(batch_loss.item())

        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        history["loss"].append(mean_loss)

        if verbose and epoch % 20 == 0:
            print(f"Epoch {epoch:4d} | shrinkage loss: {mean_loss:.5f}")

    return history


# ---------------------------------------------------------------------------
# Unified shrinkage portfolio interface
# ---------------------------------------------------------------------------

def shrinkage_portfolio(
    w_cvar: np.ndarray,
    alpha: float,
    xi_hat: float,
    n: int,
    scorer: Optional[IllPosednessScorer] = None,
    method: str = "analytical",
) -> dict:
    """
    Compute the shrinkage portfolio and return diagnostic information.

    method: 'analytical' uses the rule-based formula.
            'learned'    uses the trained IllPosednessScorer (scorer must be provided).

    Returns dict with keys: weights, lambda, method, xi_hat, is_retreating.
    """
    d = len(w_cvar)
    w_equal = np.ones(d) / d

    if method == "analytical":
        lam = analytical_lambda(alpha, xi_hat, n, d)
    elif method == "learned":
        if scorer is None:
            raise ValueError("scorer must be provided for method='learned'.")
        lam = scorer.predict(xi_hat, n, alpha, d)
    else:
        raise ValueError(f"Unknown method '{method}'.")

    w_shrink = (1.0 - lam) * w_cvar + lam * w_equal

    return {
        "weights": w_shrink,
        "lambda": lam,
        "method": method,
        "xi_hat": xi_hat,
        "is_retreating": lam > 0.5,
    }


def estimate_xi_from_losses(losses: np.ndarray, k: Optional[int] = None) -> float:
    """
    Estimate the tail index xi from an empirical loss series via the Hill estimator.
    This is the xi_hat fed into both the rule-based and learned shrinkage.
    """
    from cvar_estimators import hill_estimator
    n = len(losses)
    k = k or max(10, int(np.sqrt(n)))
    return hill_estimator(losses, k)
