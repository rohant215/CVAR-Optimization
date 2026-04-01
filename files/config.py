"""
Load the simulation grid configuration from simulation_grid.yaml.
Import this in scripts and notebooks to avoid hardcoding grids.

Usage:
    from experiments.config import cfg, grid, quick_grid
    alpha_grid = np.array(grid["alpha"])
"""

import os
import numpy as np
import yaml


_HERE = os.path.dirname(os.path.abspath(__file__))
_CONFIG_PATH = os.path.join(_HERE, "simulation_grid.yaml")

with open(_CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)

grid       = cfg["grid"]
quick_grid = cfg["quick_grid"]


def get_grid(quick: bool = False) -> dict:
    """Return numpy arrays for the parameter grid."""
    g = quick_grid if quick else grid
    return {k: np.array(v) for k, v in g.items()}


def results_path(subdir: str, filename: str) -> str:
    base = os.path.join(_HERE, cfg["paths"][subdir])
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, filename)
