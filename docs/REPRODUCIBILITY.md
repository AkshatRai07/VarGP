# Reproducibility Guide

This guide documents how to reproduce every table, CSV, and figure across `exp01`–`exp06` from a clean clone of `VarGP`.

---

## 1. Environment Setup

Tested with Python 3.13 (CPU-only JAX `float64` + SciPy LAPACK `dpotrf`/`dpotrs`/`dpotri`).

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

To keep multi-worker JAX/BLAS jobs from oversubscribing CPU cores, all parallel runners (`exp03`, `exp04`, `exp06`) launch clean worker subprocesses with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `XLA_FLAGS` set before importing JAX. Never use `os.fork()` after importing JAX.

---

## 2. Data Acquisition

Download all development tables (AME2016, AME2020, and all 8 theoretical mass models) into `data/raw/`:

```bash
./venv/bin/python data/fetch_data.py
```

Verify available datasets and SHA-256 hashes (stored in `data/raw/manifest.json`):

```bash
./venv/bin/python data/fetch_data.py --list
```

**AME2026 blind evaluation table** is strictly opt-in and stored separately in `data/blind/ame2026/`:

```bash
./venv/bin/python data/fetch_data.py --include-blind --only ame2026
```

`src/data/loaders.py` enforces `load_ame("2026", allow_blind=True)` and raises `PermissionError` otherwise, preventing accidental leakage in `exp01`–`exp05` and Stage 1 of `exp06`.

---

## 3. Running Experiments `exp01`–`exp06`

### Experiment 01: Stationary Isotropic vs. Anisotropic Baseline

- **Script:** `experiments/exp01_iso_vs_aniso/run.py`
- **Command:**

  ```bash
  ./venv/bin/python experiments/exp01_iso_vs_aniso/run.py
  ```

- **Typical runtime:** ~5–10 min (16-thread CPU).
- **Key outputs (`results/exp01_iso_vs_aniso/`):** `summary_metrics.csv`, `hyperparameters.csv`, `report.md`, and `figures/`.

### Experiment 02: Residual Structure & Physics Diagnostics

- **Command:**

  ```bash
  ./venv/bin/python experiments/exp02_residual_diagnostics/run.py
  ```

- **Typical runtime:** < 1 min (pure diagnostic statistics, no GP fitting).
- **Key outputs (`results/exp02_residual_diagnostics/`):** Semivariograms, mass-number roughness power laws ($A^b$), variance partition, cross-family correlation matrix (showing `BSkG3`/`BSkG4` $r=0.96$), deformation-rate $|\Delta\beta_2/\Delta N|$ partial correlations, `report.md`, and `figures/`.

### Experiment 03: Non-Stationary GP Ablations & Sensitivity Studies

- **Runner:** `experiments/exp03_nonstationary_ablations/run_all.sh`
- **Commands:**

  ```bash
  # Quick sanity check (~10 min on 16-thread laptop)
  bash ./experiments/exp03_nonstationary_ablations/run_all.sh --quick

  # Full suite: 567 core fold-fits + 5-kernel & cut sensitivity (~25-35 min on 192-thread Xeon)
  bash ./experiments/exp03_nonstationary_ablations/run_all.sh
  ```

- **Parallelism override:** `WORKERS=32 THREADS=4 bash ./experiments/exp03_nonstationary_ablations/run_all.sh`
- **Key outputs (`results/exp03_nonstationary_ablations/`):**
  - Committed: `report.md`, `sensitivity_report.md`, `summary_core.csv`, `summary_bootstrap.csv`, `summary_sensitivity.csv`, `figures/`.
  - Gitignored raw caches: `core/` (~72 MB), `sensitivity/` (~85 MB). *(Required locally if re-running `exp04` Stage 3 from scratch.)*

### Experiment 04: Regional Case Studies, Iconic Chains & Appendix Robustness

- **Runner:** `experiments/exp04_regional_chains_appendix/run_all.sh`
- **Dependency:** Stage 3 reuses `results/exp03_nonstationary_ablations/core/` for the 9-region, distance-bin, $|z|$-tail, and deformation-outlier analyses.
- **Commands:**

  ```bash
  # Full suite: 60 interleaved LCO fold-jobs + 4 iconic chain-slice jobs + analysis (~11 min on 192-thread Xeon)
  bash ./experiments/exp04_regional_chains_appendix/run_all.sh

  # Zero-fitting analysis refresh only (~20 s)
  bash ./experiments/exp04_regional_chains_appendix/run_all.sh --analysis-only
  ```

- **Key outputs (`results/exp04_regional_chains_appendix/`):**
  - Committed: `report.md`, `nine_regions_*.csv`, `distance_bins_*.csv`, `residual_tails_s2n.csv`, `deformation_outliers_s2n.csv`, `lco_summary.csv`, `lco_bootstrap.csv`, `chain_slices/`, `figures/fig01`–`fig06`.
  - Gitignored raw cache: `lco/` (~12 MB).

### Experiment 05: Correlated Drip-Line Probabilities & Prospective Catalogue

- **Scripts:** `01_fit_and_propagate.py` and `02_make_catalogue_and_plots.py`
- **Commands:**

  ```bash
  ./venv/bin/python experiments/exp05_dripline_and_catalogue/01_fit_and_propagate.py
  ./venv/bin/python experiments/exp05_dripline_and_catalogue/02_make_catalogue_and_plots.py
  ```

- **Typical runtime:** ~10–15 min for Stage 1 (14 AME2020 fits + 5,000 Monte Carlo draws/chain), ~15 s for Stage 2.
- **Key outputs (`results/exp05_dripline_and_catalogue/`):** `report.md`, `prospective_catalogue.csv` (965 nuclei), `top20_targets.csv`, `waiting_point_targets.csv`, `dripline_summary_by_Z.csv`, `dripline_by_theory.csv`, `heldout_check.csv`, `core/` (3.5 MB compressed), and `figures/`.

### Experiment 06: Sealed Prospective AME2020 $\to$ AME2026 Evaluation

- **Runner:** `experiments/exp06_ame2026_blind/run_all.sh`
- **Commands:**

  ```bash
  # Full suite: all 9 GP presets x 6 exp05 families (warm-started from exp05) + SHA-256 seal + unseal (~22 min on Xeon)
  bash ./experiments/exp06_ame2026_blind/run_all.sh

  # Primary head-to-head only (S_aniso vs A_both, reuses exact exp05 hyperparameters, ~1 min)
  bash ./experiments/exp06_ame2026_blind/run_all.sh --primary-only

  # Stage 1 freeze & SHA-256 seal only (never touches AME2026)
  bash ./experiments/exp06_ame2026_blind/run_all.sh --freeze-only
  ```

- **Key outputs (`results/exp06_ame2026_blind/`):**
  - Committed: `seal_manifest.json`, `report.md`, `primary_summary.csv`, `all_models_summary.csv`, `bootstrap_comparison.csv`, `exp05_catalogue_check.csv`, `refined_cohort_summary.csv`, `new_ame2026_consensus_*.csv`, `figures/fig01`–`fig04`.
  - Gitignored raw cache: `frozen/` (~18 MB).

---

## 4. Mapping Results to Paper Components

| Paper Component | Experiment | Primary Output Files |
| :--- | :--- | :--- |
| Residual structure & mass-number roughness law | `exp02` | `results/exp02_residual_diagnostics/report.md`, `figures/` |
| Main non-stationary ablation (9 presets, 6 families) | `exp03` | `results/exp03_nonstationary_ablations/report.md`, `summary_bootstrap.csv` |
| Kernel smoothness (5 kernels) & uncertainty-cut sensitivity | `exp03` | `results/exp03_nonstationary_ablations/sensitivity_report.md` |
| 9-region calibration, $d_{\text{beyond}}$, $\lvert z \rvert$ tails, $\lvert \Delta\beta_2/\Delta N \rvert$ | `exp04` | `results/exp04_regional_chains_appendix/figures/fig01`–`fig04` |
| Iconic 5 isotopic chains (`Ca, Sr, Sn, Dy, Pb`) | `exp04` | `results/exp04_regional_chains_appendix/figures/fig05_iconic_chains_s2n.png` |
| Interleaved Leave-Chain-Out (unseen $Z$) | `exp04` | `results/exp04_regional_chains_appendix/figures/fig06_lco_comparison.png` |
| Drip-line probabilities, $r$-process waiting points, catalogue | `exp05` | `results/exp05_dripline_and_catalogue/report.md`, `prospective_catalogue.csv`, `figures/` |
| Prospective AME2020 $\to$ AME2026 validation & catalogue check | `exp06` | `results/exp06_ame2026_blind/report.md`, `seal_manifest.json`, `figures/fig01`–`fig04` |
