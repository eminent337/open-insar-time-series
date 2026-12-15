"""
SBAS InSAR processing:
1. Reference-patch phase calibration
2. Triangle loop-closure unwrapping diagnostic
3. Topographic phase-elevation delay correction
4. PyTorch GPU/CPU Weighted Least-Squares SBAS time-series inversion
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import torch

SENTINEL1_C_WAVELENGTH_MM = 55.465763


def build_design_matrix(pairs: List[str]) -> Tuple[np.ndarray, List[str], np.ndarray]:
    epochs = sorted({d for p in pairs for d in p.split("_")})
    epoch_idx = {e: i for i, e in enumerate(epochs)}
    # Fix first epoch as reference (0 displacement) -> solve for epochs[1:]
    n_ifgs = len(pairs)
    n_unknowns = len(epochs) - 1
    G = np.zeros((n_ifgs, n_unknowns), dtype=np.float32)
    for row, pair in enumerate(pairs):
        d1, d2 = pair.split("_")
        if epoch_idx[d1] > 0:
            G[row, epoch_idx[d1] - 1] = -1.0
        if epoch_idx[d2] > 0:
            G[row, epoch_idx[d2] - 1] = 1.0

    t0 = datetime.strptime(epochs[0], "%Y%m%d")
    days = np.array([(datetime.strptime(e, "%Y%m%d") - t0).days for e in epochs], dtype=np.float32)
    return G, epochs, days


def find_triangle_loops(pairs: List[str]) -> List[Tuple[int, int, int]]:
    pair_map = {p: i for i, p in enumerate(pairs)}
    epochs = sorted({d for p in pairs for d in p.split("_")})
    loops = []
    for i in range(len(epochs)):
        for j in range(i + 1, len(epochs)):
            for k in range(j + 1, len(epochs)):
                p12 = f"{epochs[i]}_{epochs[j]}"
                p23 = f"{epochs[j]}_{epochs[k]}"
                p13 = f"{epochs[i]}_{epochs[k]}"
                if p12 in pair_map and p23 in pair_map and p13 in pair_map:
                    loops.append((pair_map[p12], pair_map[p23], pair_map[p13]))
    return loops


def compute_loop_closure_rms(unw: np.ndarray, pairs: List[str]) -> Tuple[float, int]:
    loops = find_triangle_loops(pairs)
    if not loops:
        return 0.0, 0
    rms_vals = []
    for i12, i23, i13 in loops:
        res = unw[i12] + unw[i23] - unw[i13]
        valid = np.isfinite(res)
        if valid.any():
            rms_vals.append(float(np.sqrt(np.mean(res[valid] ** 2))))
    return (float(np.mean(rms_vals)) if rms_vals else 0.0), len(loops)


def remove_topographic_phase(unw: np.ndarray, cc: np.ndarray, hgt: np.ndarray, cc_thresh: float = 0.35) -> np.ndarray:
    """Linear phase-elevation stratified delay removal per interferogram."""
    out = unw.copy()
    hgt_valid = np.isfinite(hgt)
    for k in range(unw.shape[0]):
        m = np.isfinite(unw[k]) & np.isfinite(cc[k]) & hgt_valid & (cc[k] >= cc_thresh)
        if m.sum() < 50:
            continue
        hk = hgt[m]
        pk = unw[k][m]
        # Reference subtract median phase first
        pk_med = float(np.median(pk))
        pk = pk - pk_med
        A = np.column_stack([hk, np.ones_like(hk)])
        slope, intercept = np.linalg.lstsq(A, pk, rcond=None)[0]
        out[k] = (unw[k] - pk_med) - (slope * hgt + intercept)
    return out


def invert_sbas_torch(
    unw_rad: np.ndarray,
    cc: np.ndarray,
    pairs: List[str],
    device: str = "cpu",
    cc_thresh: float = 0.35,
) -> Dict[str, np.ndarray]:
    """
    Solve weighted least-squares SBAS per pixel in PyTorch (CUDA/CPU).
    Returns cumulative LOS displacement (mm) per epoch and linear LOS velocity (mm/yr).
    """
    G_np, epochs, days = build_design_matrix(pairs)
    n_ifgs, h, w = unw_rad.shape
    n_px = h * w

    # Convert radians -> LOS mm (positive = away/subsidence or sign convention -lambda/(4*pi)*phi)
    rad_to_mm = -SENTINEL1_C_WAVELENGTH_MM / (4.0 * np.pi)
    disp_ifgs = (unw_rad * rad_to_mm).reshape(n_ifgs, n_px)
    weights = np.where((cc >= cc_thresh) & np.isfinite(unw_rad), np.clip(cc, 0.05, 1.0) ** 2, 0.0).reshape(n_ifgs, n_px)
    disp_ifgs = np.nan_to_num(disp_ifgs, nan=0.0)

    dev = torch.device(device)
    G = torch.from_numpy(G_np).to(dev)  # (N_ifg, N_ep-1)
    y = torch.from_numpy(disp_ifgs).to(dev)  # (N_ifg, N_px)
    wt = torch.from_numpy(weights).to(dev)  # (N_ifg, N_px)

    # Batched weighted normal equations: (G^T W G + eps*I) x = G^T W y
    # Shape: (N_px, N_ep-1, N_ep-1)
    wt_t = wt.T.unsqueeze(2)  # (N_px, N_ifg, 1)
    G_exp = G.unsqueeze(0)  # (1, N_ifg, N_ep-1)
    GtW = (G_exp * wt_t).transpose(1, 2)  # (N_px, N_ep-1, N_ifg)
    lhs = torch.bmm(GtW, G_exp.expand(n_px, -1, -1))
    reg = 1e-4 * torch.eye(G.shape[1], device=dev).unsqueeze(0)
    rhs = torch.bmm(GtW, y.T.unsqueeze(2))  # (N_px, N_ep-1, 1)

    sol = torch.linalg.solve(lhs + reg, rhs).squeeze(2)  # (N_px, N_ep-1)
    zeros = torch.zeros((n_px, 1), device=dev)
    ts_mm = torch.cat([zeros, sol], dim=1)  # (N_px, N_ep)

    # Linear velocity (mm/yr)
    years = torch.from_numpy(days / 365.25).to(dev)
    t_centered = years - years.mean()
    ts_centered = ts_mm - ts_mm.mean(dim=1, keepdim=True)
    vel_mm_yr = (ts_centered * t_centered.unsqueeze(0)).sum(dim=1) / torch.clamp((t_centered ** 2).sum(), min=1e-6)

    mean_cc = np.nanmean(cc, axis=0)
    valid_px = (weights > 0).sum(axis=0).reshape(h, w) >= max(3, G_np.shape[1])

    vel_map = np.where(valid_px, vel_mm_yr.cpu().numpy().reshape(h, w), np.nan)
    ts_cube = ts_mm.cpu().numpy().reshape(h, w, len(epochs)).transpose(2, 0, 1)
    return {
        "velocity_mm_yr": vel_map.astype(np.float32),
        "ts_mm": ts_cube.astype(np.float32),
        "mean_coherence": mean_cc.astype(np.float32),
        "valid_mask": valid_px,
        "epochs": np.array(epochs),
        "days": days,
    }
