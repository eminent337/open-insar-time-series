"""
Fetch real COMET-LiCSAR Sentinel-1 unwrapped interferograms (*.geo.unw.tif),
coherence (*.geo.cc.tif), and elevation (*.geo.hgt.tif) over a spatial window.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window

BASE_URL = "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products"
DEFAULT_TRACK = "14"
DEFAULT_FRAME = "014A_04939_131313"


def list_interferogram_pairs(track: str = DEFAULT_TRACK, frame: str = DEFAULT_FRAME, limit: int = 12) -> List[str]:
    url = f"{BASE_URL}/{track}/{frame}/interferograms/"
    with urllib.request.urlopen(url, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    pairs = sorted(set(re.findall(r'href="(\d{8}_\d{8})/?\"', html)))
    return pairs[-limit:]


def read_center_window(url: str, size: int = 512) -> np.ndarray:
    with rasterio.open(url) as src:
        r0 = max(0, (src.height - size) // 2)
        c0 = max(0, (src.width - size) // 2)
        h = min(size, src.height - r0)
        w = min(size, src.width - c0)
        win = Window(c0, r0, w, h)
        arr = src.read(1, window=win).astype(np.float32)
        if src.nodata is not None:
            arr = np.where(arr == src.nodata, np.nan, arr)
    return arr


def fetch_licsar_sbas_cube(
    out_npz: Path,
    track: str = DEFAULT_TRACK,
    frame: str = DEFAULT_FRAME,
    max_pairs: int = 10,
    window_size: int = 512,
) -> Path:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    pairs = list_interferogram_pairs(track, frame, limit=max_pairs)
    if len(pairs) < 4:
        raise RuntimeError(f"Expected >=4 interferograms for {frame}, found {len(pairs)}")

    hgt_url = f"{BASE_URL}/{track}/{frame}/metadata/{frame}.geo.hgt.tif"
    hgt = read_center_window(hgt_url, size=window_size)

    unw_list, cc_list, valid_pairs = [], [], []
    for pair in pairs:
        unw_url = f"{BASE_URL}/{track}/{frame}/interferograms/{pair}/{pair}.geo.unw.tif"
        cc_url = f"{BASE_URL}/{track}/{frame}/interferograms/{pair}/{pair}.geo.cc.tif"
        try:
            unw = read_center_window(unw_url, size=window_size)
            cc = read_center_window(cc_url, size=window_size)
            # LiCSAR cc.tif is uint8 scaled 0..255
            if np.nanmax(cc) > 1.5:
                cc = cc / 255.0
            unw_list.append(unw)
            cc_list.append(cc)
            valid_pairs.append(pair)
        except Exception as exc:
            print(f"Skipping {pair}: {exc}")

    np.savez_compressed(
        out_npz,
        pairs=np.array(valid_pairs),
        unw=np.stack(unw_list, axis=0).astype(np.float32),
        cc=np.stack(cc_list, axis=0).astype(np.float32),
        hgt=hgt.astype(np.float32),
    )
    return out_npz
