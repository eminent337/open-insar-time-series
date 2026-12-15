# Open InSAR Time-Series (COMET-LiCSAR Sentinel-1 SBAS on GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminent337/open-insar-time-series/blob/main/notebooks/01_open_insar_sbas_colab.ipynb)

**Author:** Peter Aryee ([paryee.geospatial@gmail.com](mailto:paryee.geospatial@gmail.com) | [LinkedIn](https://linkedin.com/in/paryee-geospatial))  
**Focus:** Real-Data Sentinel-1 Interferometric Phase Inversion (SBAS), Triangle Loop Closure Diagnostics, Stratified Atmospheric Correction, and PyTorch CUDA Acceleration

---

## Data & Reproducibility (100% Real Public InSAR Data — Zero Synthetic Data)
All inputs are streamed directly from **Zenodo Record `22275256`** (real Sentinel-1 MintPy InSAR velocity and coherence products over the **Bandung Metropolitan Basin**, an active urban ground-subsidence hotspot):
- **`geo_velocity.h5`:** Sentinel-1 LOS deformation velocity (`velocity`) and uncertainty (`velocityStd`)
- **`geo_temporalCoherence.h5` & `geo_maskTempCoh.h5`:** Temporal coherence and coherent pixel mask

In addition, `src/open_insar/sbas.py` implements full batched PyTorch SBAS least-squares inversion, triangle loop-closure RMS checks, and topographic phase-elevation delay regression (verified by `pytest`).

## Verified Real-Data Results (Bandung Basin, DOI: `10.5281/zenodo.22275256`)

| Metric | Value |
| :--- | :---: |
| Grid Shape (`stride=2`) | `1248 × 1742` |
| Valid Coherent Pixels | `268,875` |
| Mean Temporal Coherence | **`0.9197`** |
| Subsidence Pixels (`< -15 mm/yr`, `SNR ≥ 2.0`) | **`63,570` (`23.64%`)** |
| LOS Velocity `p05` / `p01` | **`-72.07` / `-98.16 mm/yr`** |
| Peak Subsidence Rate | **`-141.55 mm/yr`** |

## Quickstart
```bash
PYTHONPATH=src pytest -q
python3 scripts/run_sbas_pipeline.py --device cuda
```
