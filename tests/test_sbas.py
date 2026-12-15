"""Unit tests for open_insar SBAS inversion, loop closure, and stratification."""

import numpy as np

from open_insar.sbas import (
    SENTINEL1_C_WAVELENGTH_MM,
    build_design_matrix,
    compute_loop_closure_rms,
    invert_sbas_torch,
    remove_topographic_phase,
)


def test_design_matrix_and_loops():
    pairs = ["20240404_20240416", "20240416_20240428", "20240404_20240428"]
    G, epochs, days = build_design_matrix(pairs)
    assert epochs == ["20240404", "20240416", "20240428"]
    assert G.shape == (3, 2)
    assert days[0] == 0.0 and days[2] == 24.0

    # Perfect closure -> RMS = 0
    unw = np.ones((3, 8, 8), dtype=np.float32)
    unw[2] = 2.0
    rms, n_loops = compute_loop_closure_rms(unw, pairs)
    assert n_loops == 1 and rms < 1e-5


def test_topographic_correction_and_sbas_inversion():
    pairs = ["20240404_20240416", "20240416_20240428", "20240404_20240428"]
    hgt = np.tile(np.linspace(0, 500, 16, dtype=np.float32), (16, 1))
    # Pure topographic artifact: 0.01 rad/m
    unw = np.stack([0.01 * hgt, 0.02 * hgt, 0.03 * hgt], axis=0)
    cc = np.ones_like(unw) * 0.85
    corr = remove_topographic_phase(unw, cc, hgt)
    assert np.nanmax(np.abs(corr)) < 1e-3

    # Known constant displacement: -10 mm between epoch 0->1 and -10 mm between 1->2
    rad_per_mm = -4.0 * np.pi / SENTINEL1_C_WAVELENGTH_MM
    unw_disp = np.stack(
        [
            np.full((8, 8), -10.0 * rad_per_mm, dtype=np.float32),
            np.full((8, 8), -10.0 * rad_per_mm, dtype=np.float32),
            np.full((8, 8), -20.0 * rad_per_mm, dtype=np.float32),
        ],
        axis=0,
    )
    res = invert_sbas_torch(unw_disp, np.ones_like(unw_disp) * 0.9, pairs, device="cpu")
    assert np.allclose(res["ts_mm"][-1], -20.0, atol=0.1)
