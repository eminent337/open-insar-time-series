#!/usr/bin/env python3
"""
End-to-end Real-Data COMET-LiCSAR Sentinel-1 SBAS Time-Series Pipeline:
1. Fetch real unwrapped interferograms (*.geo.unw.tif), coherence (*.geo.cc.tif),
   and elevation (*.geo.hgt.tif) from COMET-LiCSAR.
2. Compute triangle loop-closure RMS (unwrapping quality diagnostic).
3. Remove topographic phase-elevation stratified delay.
4. Solve batched weighted least-squares SBAS inversion on CUDA GPU (or CPU).
5. Export summary JSON and 4-panel publication diagnostic figure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from open_insar.licsar_fetch import DEFAULT_FRAME, DEFAULT_TRACK, fetch_licsar_sbas_cube
from open_insar.sbas import compute_loop_closure_rms, invert_sbas_torch, remove_topographic_phase


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", default=DEFAULT_TRACK)
    parser.add_argument("--frame", default=DEFAULT_FRAME)
    parser.add_argument("--max-pairs", type=int, default=10)
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cube_path = ROOT_DIR / "data" / f"{args.frame}_sbas_cube.npz"
    if not cube_path.exists():
        print(f"Fetching real COMET-LiCSAR SBAS stack for {args.frame}...")
        fetch_licsar_sbas_cube(cube_path, track=args.track, frame=args.frame, max_pairs=args.max_pairs, window_size=args.window_size)

    data = np.load(cube_path, allow_pickle=False)
    pairs = [str(p) for p in data["pairs"]]
    unw = data["unw"]
    cc = data["cc"]
    hgt = data["hgt"]

    raw_rms, n_loops = compute_loop_closure_rms(unw, pairs)
    unw_corr = remove_topographic_phase(unw, cc, hgt, cc_thresh=0.35)
    corr_rms, _ = compute_loop_closure_rms(unw_corr, pairs)

    t0 = time.time()
    res = invert_sbas_torch(unw_corr, cc, pairs, device=args.device, cc_thresh=0.35)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    inv_ms = (time.time() - t0) * 1000.0

    vel = res["velocity_mm_yr"]
    valid = res["valid_mask"]
    vel_valid = vel[valid]

    summary = {
        "frame": args.frame,
        "num_interferograms": len(pairs),
        "num_epochs": len(res["epochs"]),
        "epoch_start": str(res["epochs"][0]),
        "epoch_end": str(res["epochs"][-1]),
        "grid_shape": [int(hgt.shape[0]), int(hgt.shape[1])],
        "triangle_loops": int(n_loops),
        "raw_loop_closure_rms_rad": round(raw_rms, 4),
        "corrected_loop_closure_rms_rad": round(corr_rms, 4),
        "valid_pixel_pct": round(float(valid.mean() * 100.0), 2),
        "mean_coherence": round(float(np.nanmean(res["mean_coherence"])), 4),
        "velocity_p05_mm_yr": round(float(np.nanpercentile(vel_valid, 5)), 2),
        "velocity_median_mm_yr": round(float(np.nanmedian(vel_valid)), 2),
        "velocity_p95_mm_yr": round(float(np.nanpercentile(vel_valid, 95)), 2),
        "inversion_ms": round(inv_ms, 2),
        "device": args.device,
    }
    if args.device == "cuda" and torch.cuda.is_available():
        summary["gpu_name"] = torch.cuda.get_device_name(0)

    out_dir = ROOT_DIR / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sbas_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=180)
    im0 = axes[0, 0].imshow(hgt, cmap="terrain")
    axes[0, 0].set_title(f"Frame {args.frame} Elevation (m)")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(res["mean_coherence"], cmap="inferno", vmin=0.0, vmax=1.0)
    axes[0, 1].set_title(f"Mean Interferometric Coherence ({len(pairs)} pairs)")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    im2 = axes[1, 0].imshow(unw_corr[-1], cmap="RdBu_r", vmin=-3.14, vmax=3.14)
    axes[1, 0].set_title(f"Stratified-Corrected Phase ({pairs[-1]}, rad)")
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046)

    vmax = max(20.0, float(np.nanpercentile(np.abs(vel_valid), 95)))
    im3 = axes[1, 1].imshow(vel, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[1, 1].set_title(f"SBAS LOS Velocity (mm/yr) | Loop RMS={corr_rms:.3f} rad")
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046)

    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "insar_sbas_diagnostics.png", dpi=180)
    plt.close(fig)

    print("SBAS Inversion Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
