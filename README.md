# VarGP: Non-Stationary Gaussian Processes for Nuclear Mass Models

Modular research codebase for studying uncertainty quantification (UQ) calibration across nuclear mass models; progressing from isotropic vs. anisotropic $(Z, N)$ stationary GPs to spatially varying length-scale and slope-change models, off-diagonal covariance propagation into $S_{2n}$ and drip-line probabilities, and a strictly blind **AME2020 -> AME2026** test.

## Directory Layout

```text
root/
├── data/
│   ├── fetch_data.py            # Automated downloader for AME & theoretical mass tables
│   ├── raw/                     # Unmodified downloaded tables (AME16, AME20, FRDM12, WS4, DZ10, HFB24, BSkG3, DRHBc)
│   ├── processed/               # Standardized merged tables & saved train/val/test splits
│   └── blind/                   # AME2026 (strictly sealed until final blind evaluation)
├── src/                         # Shared core library imported by all experiments
│   ├── data/                    # Parsers, LDM/SEMF analytical baseline, residual builder, splitters
│   ├── models/                  # Unified GP interface (isotropic, anisotropic, non-stationary)
│   ├── evaluation/              # RMSE, MAE, NLPD, standardized chi^2, 68%/95% coverage, regional breakdowns
│   └── visualization/           # (Z, N) nuclear chart maps, calibration curves, isotopic-chain slices
├── experiments/
│   └── exp01_iso_vs_aniso/      # Exp 01: Single length scale l vs separate (l_Z, l_N)
├── results/
│   └── exp01_iso_vs_aniso/      # Saved metrics, fitted hyperparameters, predictions, plots
├── notebooks/                   # Quick scratchpad exploration only
├── docs/                        # Literature notes & meeting logs
└── requirements.txt
```

## Quick Start

1. Install dependencies:

```bash
./venv/bin/pip install -r requirements.txt
```

2. Download experimental & theoretical mass tables (AME2026 is excluded by default to preserve the blind test):

```bash
./venv/bin/python data/fetch_data.py
```

To inspect available datasets or download a subset:

```bash
./venv/bin/python data/fetch_data.py --list
./venv/bin/python data/fetch_data.py --only ame2016 ame2020 frdm2012 ws4 hfb24 bskg3 dz10 drhbc
```
