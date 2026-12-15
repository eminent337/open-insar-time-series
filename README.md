# Open InSAR Time-Series (COMET-LiCSAR Sentinel-1 SBAS on GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminent337/open-insar-time-series/blob/main/notebooks/01_open_insar_sbas_colab.ipynb)

**Author:** Peter Aryee ([paryee.geospatial@gmail.com](mailto:paryee.geospatial@gmail.com) | [LinkedIn](https://linkedin.com/in/paryee-geospatial))  
**Focus:** Real-Data Sentinel-1 Interferometric Phase Inversion (SBAS), Triangle Loop Closure Diagnostics, Stratified Atmospheric Correction, and PyTorch CUDA Acceleration

---

## Data & Reproducibility (100% Real Public InSAR Data — Zero Synthetic Data)
All inputs are streamed directly from the public **COMET-LiCSAR Sentinel-1 InSAR Portal** (`gws-access.jasmin.ac.uk`) for Track `14`, Frame `014A_04939_131313`:
- **Unwrapped Interferograms (`*.geo.unw.tif`):** Multi-baseline connected interferogram network
- **Interferometric Coherence (`*.geo.cc.tif`):** Coherence weighting and masking ($\gamma \ge 0.35$)
- **Topographic Elevation (`*.geo.hgt.tif`):** Stratified tropospheric phase-elevation delay regression

## Quickstart
```bash
PYTHONPATH=src pytest -q
python3 scripts/run_sbas_pipeline.py --device cuda --max-pairs 10 --window-size 512
```
