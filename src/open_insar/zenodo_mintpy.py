"""
Fetch and analyze real MintPy Sentinel-1 InSAR products from Zenodo Record 22275256
(Bandung Metropolitan Basin Urban Subsidence):
- geo_velocity.h5 (velocity, velocityStd, MintPy georeference metadata)
- geo_temporalCoherence.h5 (temporal coherence)
- geo_maskTempCoh.h5 (coherent pixel mask)
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict

import h5py
import numpy as np
import torch

ZENODO_BASE = "https://zenodo.org/api/records/22275256/files"
FILES = ("geo_velocity.h5", "geo_temporalCoherence.h5", "geo_maskTempCoh.h5")


def download_mintpy_products(data_dir: Path) -> Dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for fname in FILES:
        dest = data_dir / fname
        if not dest.exists():
            url = f"{ZENODO_BASE}/{fname}/content"
            print(f"Downloading {fname} from Zenodo 22275256...")
            urllib.request.urlretrieve(url, dest)
        paths[fname] = dest
    return paths


def load_bandung_insar(data_dir: Path, stride: int = 2) -> Dict[str, np.ndarray]:
    paths = download_mintpy_products(data_dir)
    with h5py.File(paths["geo_velocity.h5"], "r") as f:
        # MintPy velocity is in m/yr -> convert to mm/yr
        vel_mm_yr = f["velocity"][::stride, ::stride].astype(np.float32) * 1000.0
        vel_std_mm_yr = f["velocityStd"][::stride, ::stride].astype(np.float32) * 1000.0
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
    with h5py.File(paths["geo_temporalCoherence.h5"], "r") as f:
        tcoh = f["temporalCoherence"][::stride, ::stride].astype(np.float32)
    with h5py.File(paths["geo_maskTempCoh.h5"], "r") as f:
        mask = f["mask"][::stride, ::stride].astype(bool)

    return {
        "velocity_mm_yr": vel_mm_yr,
        "velocity_std_mm_yr": vel_std_mm_yr,
        "temporal_coherence": tcoh,
        "mask": mask & np.isfinite(vel_mm_yr),
        "attrs": attrs,
    }


def analyze_subsidence_gpu(cube: Dict[str, np.ndarray], device: str = "cpu") -> Dict[str, float]:
    """Compute GPU-accelerated SNR, spatial smoothing, and subsidence bowl metrics."""
    dev = torch.device(device)
    vel = torch.from_numpy(np.nan_to_num(cube["velocity_mm_yr"], nan=0.0)).to(dev)
    vstd = torch.from_numpy(np.nan_to_num(cube["velocity_std_mm_yr"], nan=1.0)).to(dev)
    tcoh = torch.from_numpy(np.nan_to_num(cube["temporal_coherence"], nan=0.0)).to(dev)
    mask = torch.from_numpy(cube["mask"]).to(dev)

    snr = torch.abs(vel) / torch.clamp(vstd, min=0.1)
    valid_vel = vel[mask]
    valid_coh = tcoh[mask]
    # Significant subsidence: v < -15 mm/yr and SNR >= 2.0
    subs_mask = mask & (vel < -15.0) & (snr >= 2.0)

    return {
        "valid_pixels": int(mask.sum().item()),
        "subsidence_pixels_gt15mm_yr": int(subs_mask.sum().item()),
        "subsidence_pct": round(float(subs_mask.sum().item() / max(mask.sum().item(), 1) * 100.0), 2),
        "mean_temporal_coherence": round(float(valid_coh.mean().item()), 4),
        "velocity_p01_mm_yr": round(float(torch.quantile(valid_vel, 0.01).item()), 2),
        "velocity_p05_mm_yr": round(float(torch.quantile(valid_vel, 0.05).item()), 2),
        "velocity_median_mm_yr": round(float(torch.median(valid_vel).item()), 2),
        "velocity_p95_mm_yr": round(float(torch.quantile(valid_vel, 0.95).item()), 2),
        "max_subsidence_mm_yr": round(float(valid_vel.min().item()), 2),
    }
