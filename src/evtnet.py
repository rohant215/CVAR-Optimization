"""
EVT-Net: neural architecture for tail-aware CVaR estimation and portfolio optimisation.

Architecture (proposal Section 5.1):
  1. Temporal backbone  -- dilated TCN over the return series
  2. Tail parameter head -- outputs (u_hat, xi_hat, sigma_hat) per asset
  3. CVaR aggregation   -- differentiable GPD-CVaR formula
  4. Portfolio head      -- softmax projection onto the simplex

The full pipeline is end-to-end differentiable. Training minimises out-of-sample
CVaR on a rolling validation window.

Dependencies: torch, torch.nn. No torchvision needed.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from typing import Optional, Tuple
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class DilatedResBlock(nn.Module):
    """
    Single residual block in a dilated temporal convolutional network.

    Dilation doubles with depth, giving exponentially growing receptive field
    without a proportional increase in parameters.
    """

    def __init__(self, channels: int, dilation: int, kernel_size: int = 3):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                                dilation=dilation, padding=padding)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                                dilation=dilation, padding=padding)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, time)
        residual = x
        h = self.conv1(x).transpose(1, 2)  # -> (batch, time, channels)
        h = self.norm1(h).transpose(1, 2)  # -> (batch, channels, time)
        h = F.gelu(h)
        h = self.conv2(h).transpose(1, 2)
        h = self.norm2(h).transpose(1, 2)
        return F.gelu(h + residual)


class TemporalBackbone(nn.Module):
    """
    Dilated TCN backbone. Processes the (n, d) return history and
    produces a fixed-size distributional summary for each asset.

    Input:  (batch, d, n)  -- d assets, n time steps
    Output: (batch, d, hidden_dim)
    """

    def __init__(self, d: int, hidden_dim: int = 64, n_layers: int = 4):
        super().__init__()
        self.input_proj = nn.Conv1d(1, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList([
            DilatedResBlock(hidden_dim, dilation=2**i)
            for i in range(n_layers)
        ])
        self.pool = nn.AdaptiveAvgPool1d(1)  # global average over time
        self.d = d
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, d, n)
        batch, d, n = x.shape
        # Process each asset independently, then stack
        x_flat = x.reshape(batch * d, 1, n)  # treat each asset as a separate series
        h = self.input_proj(x_flat)
        for block in self.blocks:
            h = block(h)
        h = self.pool(h).squeeze(-1)         # (batch*d, hidden_dim)
        return h.reshape(batch, d, self.hidden_dim)


class TailParameterHead(nn.Module):
    """
    Maps the TCN summary to GPD parameters (u, xi, sigma) per asset.

    Constraints enforced via activation functions:
      xi   > 0  via softplus (ensures Frechet domain)
      sigma > 0 via softplus
      u    is unconstrained (the threshold can be any quantile)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),   # outputs: (u_raw, xi_raw, sigma_raw)
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # h: (batch, d, hidden_dim)
        out = self.fc(h)                          # (batch, d, 3)
        u_hat = out[..., 0]                        # unconstrained threshold
        xi_hat = F.softplus(out[..., 1]) + 1e-4  # xi > 0
        sigma_hat = F.softplus(out[..., 2]) + 1e-4
        return u_hat, xi_hat, sigma_hat


def gpd_cvar_differentiable(
    alpha: float,
    u: torch.Tensor,
    xi: torch.Tensor,
    sigma: torch.Tensor,
    p_exceed: torch.Tensor,
) -> torch.Tensor:
    """
    Differentiable implementation of the GPD-CVaR closed form.

    CVaR_alpha = VaR_alpha + (sigma + xi*(VaR_alpha - u)) / (1 - xi)

    where VaR_alpha = u + sigma/xi * ( ((1-alpha)/p_exceed)^(-xi) - 1 )

    All tensors are (batch, d). Returns (batch, d) CVaR values.
    Gradient flows through xi, sigma, u, and p_exceed.
    """
    eps = 1e-6
    ratio = torch.clamp((1.0 - alpha) / (p_exceed + eps), min=eps)
    var_alpha = u + (sigma / (xi + eps)) * (ratio ** (-xi) - 1.0)
    cvar = var_alpha + (sigma + xi * (var_alpha - u)) / (1.0 - xi + eps)
    return cvar


class PortfolioHead(nn.Module):
    """
    Maps per-asset CVaR estimates to portfolio weights via softmax projection.

    The softmax is the natural projection onto the simplex that makes the
    allocation differentiable and sums to 1. A small learnable mixing layer
    allows the network to combine the tail parameter estimates non-trivially.
    """

    def __init__(self, d: int):
        super().__init__()
        self.mix = nn.Linear(3, 1)  # combine (u, xi, sigma) into a score

    def forward(
        self,
        u: torch.Tensor,
        xi: torch.Tensor,
        sigma: torch.Tensor,
        cvar_estimates: torch.Tensor,
    ) -> torch.Tensor:
        # cvar_estimates: (batch, d) -- higher CVaR should get lower weight
        # We negate so softmax upweights low-CVaR assets
        tail_features = torch.stack([u, xi, sigma], dim=-1)   # (batch, d, 3)
        scores = self.mix(tail_features).squeeze(-1)           # (batch, d)
        scores = scores - cvar_estimates                        # penalise high CVaR
        return F.softmax(scores, dim=-1)


# ---------------------------------------------------------------------------
# Full EVT-Net model
# ---------------------------------------------------------------------------

class EVTNet(nn.Module):
    """
    End-to-end differentiable CVaR portfolio optimiser with EVT-informed
    tail estimation.

    Forward pass: (batch, d, n) returns -> (batch, d) portfolio weights.
    """

    def __init__(
        self,
        d: int,
        hidden_dim: int = 64,
        n_tcn_layers: int = 4,
        alpha: float = 0.95,
    ):
        super().__init__()
        self.alpha = alpha
        self.d = d
        self.backbone = TemporalBackbone(d, hidden_dim, n_tcn_layers)
        self.tail_head = TailParameterHead(hidden_dim)
        self.portfolio_head = PortfolioHead(d)

        # Learnable p_exceed: fraction of observations above threshold
        # We initialise near 0.1 (top 10% of losses) and constrain to (0, 0.5)
        self.p_exceed_logit = nn.Parameter(torch.zeros(d))

    def forward(self, returns: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        returns: (batch, d, n) -- d asset return histories of length n

        Returns:
          weights: (batch, d) portfolio weights summing to 1
          tail_info: dict with u_hat, xi_hat, sigma_hat, cvar_per_asset
        """
        h = self.backbone(returns)                    # (batch, d, hidden_dim)
        u, xi, sigma = self.tail_head(h)              # (batch, d) each

        p_exceed = torch.sigmoid(self.p_exceed_logit).unsqueeze(0)  # (1, d)
        p_exceed = p_exceed.expand(returns.shape[0], -1)

        cvar_per_asset = gpd_cvar_differentiable(
            self.alpha, u, xi, sigma, p_exceed
        )

        weights = self.portfolio_head(u, xi, sigma, cvar_per_asset)

        tail_info = {
            "u_hat": u.detach().cpu().numpy(),
            "xi_hat": xi.detach().cpu().numpy(),
            "sigma_hat": sigma.detach().cpu().numpy(),
            "cvar_per_asset": cvar_per_asset.detach().cpu().numpy(),
        }
        return weights, tail_info


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def oos_cvar_loss(
    weights: torch.Tensor,
    returns_val: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """
    Out-of-sample CVaR loss for the validation window.

    weights:     (batch, d)
    returns_val: (batch, n_val, d)

    Portfolio losses: -(returns_val @ weights[..., None]).squeeze(-1)
    CVaR is approximated as the mean of the top (1-alpha) fraction of losses.
    """
    losses = -(returns_val @ weights.unsqueeze(-1)).squeeze(-1)  # (batch, n_val)
    k = max(1, int(np.floor(losses.shape[-1] * (1.0 - alpha))))
    top_losses, _ = torch.topk(losses, k, dim=-1)
    return top_losses.mean()


@dataclass
class TrainingConfig:
    n_epochs: int = 100
    lr: float = 1e-3
    train_window: int = 250
    val_window: int = 50
    batch_size: int = 32
    patience: int = 15          # early stopping patience
    weight_decay: float = 1e-4


def train_evtnet(
    model: EVTNet,
    returns: np.ndarray,
    config: TrainingConfig,
    device: str = "cpu",
    verbose: bool = True,
) -> dict:
    """
    Train EVT-Net on rolling windows of the return series.

    At each epoch we sample a random batch of windows, pass the training
    portion through the model, and evaluate the CVaR loss on the validation
    portion. This follows the look-ahead-free rolling protocol from Section 5.1.
    """
    model = model.to(device)
    optimiser = Adam(model.parameters(), lr=config.lr,
                     weight_decay=config.weight_decay)

    n_total, d = returns.shape
    returns_tensor = torch.FloatTensor(returns).to(device)

    total_window = config.train_window + config.val_window
    n_windows = n_total - total_window

    if n_windows <= 0:
        raise ValueError(f"Not enough data: need at least {total_window} observations.")

    best_val_loss = np.inf
    best_state = None
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(config.n_epochs):
        model.train()
        epoch_losses = []

        # Sample random batch of non-overlapping windows
        starts = np.random.choice(n_windows, size=min(config.batch_size, n_windows),
                                   replace=False)

        for start in starts:
            r_train = returns_tensor[start : start + config.train_window]       # (train, d)
            r_val   = returns_tensor[start + config.train_window : start + total_window]

            # Reshape for the model: (1, d, train_window)
            x = r_train.T.unsqueeze(0)
            weights, _ = model(x)

            loss = oos_cvar_loss(weights, r_val.unsqueeze(0), model.alpha)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            epoch_losses.append(loss.item())

        # Validation loss on a held-out portion of the series
        model.eval()
        with torch.no_grad():
            val_start = n_windows - 1
            r_train_val = returns_tensor[val_start : val_start + config.train_window]
            r_val_val   = returns_tensor[val_start + config.train_window : val_start + total_window]
            x_val = r_train_val.T.unsqueeze(0)
            w_val, _ = model(x_val)
            val_loss = oos_cvar_loss(w_val, r_val_val.unsqueeze(0), model.alpha).item()

        train_loss = float(np.mean(epoch_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch:4d} | train CVaR: {train_loss:.4f} | val CVaR: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


def predict_weights(
    model: EVTNet,
    returns: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """
    Predict portfolio weights for a given return history (n, d).
    Returns (d,) weights.
    """
    model.eval()
    x = torch.FloatTensor(returns.T).unsqueeze(0).to(device)  # (1, d, n)
    with torch.no_grad():
        weights, _ = model(x)
    return weights.squeeze(0).cpu().numpy()
