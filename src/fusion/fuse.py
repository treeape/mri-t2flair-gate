"""Voxel-wise image blending for contract v1.0. DNI predictions come from A."""

import numpy as np


def fuse(
    method,
    mu,
    sharp,
    brain,
    *,
    tau=None,
    alpha=None,
    b=None,
    mc_var=None,
    dni=None,
    seed=0,
):
    mask = np.asarray(brain, dtype=bool)
    mu, sharp = np.asarray(mu, np.float32), np.asarray(sharp, np.float32)
    if mu.shape != sharp.shape or mu.shape != mask.shape:
        raise ValueError("Fusion arrays must share one geometry")
    if method == "DNI":
        if dni is None or np.shape(dni) != mask.shape:
            raise ValueError(
                "DNI requires an exported parameter-interpolation prediction"
            )
        return np.where(mask, dni, 0).astype(np.float32)
    if method == "Global":
        if alpha is None or not 0 <= alpha <= 1:
            raise ValueError("Global alpha must be in [0, 1]")
        gate = alpha
    else:
        if tau is None or not tau > 0:
            raise ValueError("tau must be positive")
        if method in ("G-b", "G-rand"):
            signal = b
        elif method == "G-mc":
            if mc_var is None or np.any(np.asarray(mc_var)[mask] < 0):
                raise ValueError("G-mc needs nonnegative MC variance")
            signal = np.sqrt(np.asarray(mc_var, np.float32))
        elif method == "G-dis":
            signal = np.abs(sharp - mu)
        else:
            raise ValueError(f"Unknown fusion method {method}")
        if signal is None or np.shape(signal) != mask.shape:
            raise ValueError(f"{method} requires a signal with the image geometry")
        u = np.asarray(signal, dtype=np.float32)
        if not np.isfinite(u[mask]).all() or np.any(u[mask] < 0):
            raise ValueError("Invalid gate signal")
        gate = np.exp(-u / tau)
        if method == "G-rand":
            gate[mask] = np.random.default_rng(seed).permutation(gate[mask])
    return np.where(mask, mu + gate * (sharp - mu), 0).astype(np.float32)
