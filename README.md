# VarGP: Non-Stationary Gaussian Processes for Nuclear Mass Models

Modular research codebase investigating **uncertainty quantification (UQ) miscalibration** of stationary Gaussian Processes (GPs) on nuclear binding-energy residuals $r(Z, N) = B_{\text{exp}}(Z, N) - B_{\text{th}}(Z, N)$, exact off-diagonal covariance propagation into two-neutron separation energies ($S_{2n}$) and neutron drip-line probabilities, and a SHA-256 sealed prospective **AME2020 $\to$ AME2026** evaluation.

---

## Core Scientific Finding

Stationary 2D GP kernels, even anisotropic ones with separate proton/neutron length scales $(\ell_Z, \ell_N)$ and odd–even parity blocks force a single correlation scale and amplitude across the entire nuclear chart. Because nuclear mass residuals are systematically larger and rougher in light nuclei ($A < 60$) than in heavy nuclei ($A \ge 120$), stationary GPs **severely under-cover light nuclei** and **over-cover heavy nuclei**.

Adding just **three mass-number scaling parameters** (`A_both`, power-law scaling of length scale and main/parity amplitudes with $A / 100$ inside an exact 2D Paciorek–Schervish Matérn-3/2 + parity kernel) fixes this global miscalibration across every tested nuclear-physics family without overfitting:

| Benchmark | Observable | `S_aniso` Light 95% | `A_both` Light 95% | `S_aniso` Heavy 95% | `A_both` Heavy 95% | CRPS Change (`A_both` vs. `S_aniso`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`exp03`** 6-fold `hiding_cv` (6 families) | $S_{2n}$ | 68.9% | **89.9%** | 99.2% | **94.7%** | **$-8.76\%$** |
| **`exp04`** 10-fold Leave-Chain-Out (unseen $Z$) | $S_{2n}$ | 75.0% | **92.5%** | 99.0% | **95.1%** | **$-8.14\%$** `[-9.75, -6.64]` |
| **`exp06`** Sealed AME2020 $\to$ AME2026 (144 new) | $S_{2n}$ | 52.6% | **83.3%** | 98.4% | **93.8%** | **$-7.13\%$** `[-11.82, -2.98]` |
| **`exp06`** Sealed AME2020 $\to$ AME2026 (139 new) | Mass $B$ | 50.0% | **83.3%** | 98.2% | **93.5%** | **$-7.45\%$** `[-12.28, -3.13]` |

Additional key takeaways:

- **Parsimony wins:** 3-parameter `A_both` matches or outperforms 57-parameter spatially varying knot fields (`V`/`AV`) across all benchmarks.
- **Exact covariance matters:** Propagating off-diagonal GP covariance $\Sigma_{ij}$ into $S_{2n}$ shrinks uncertainties by **0.67×** within 6 neutrons of AME2020 and **0.42×** toward the drip line.
- **Drip-line impact (`exp05`):** Switching from `S_aniso` to `A_both` widens light-nucleus 95% drip-line bands (**1.21×**, $Z=8\text{–}28$) while tightening heavy (**0.72×**, $Z=50\text{–}82$) and very-heavy (**0.62×**, $Z=83\text{–}110$) bands unanimously across all 6 theories.
- **Prospective catalogue verified (`exp05` $\to$ `exp06`):** 109 nuclei from `exp05`'s 965-nucleus prospective catalogue were newly measured in AME2026, **108/109 (99.1%)** fell inside our 95% interval, including **9/9 named targets** ($^{133}\text{In}$ error $0$ keV, $^{201}\text{Ir}$ $+20$ keV, $^{204}\text{Au}$ $-38$ keV, $^{263}\text{Sg}$ $-15$ keV).

---

## Repository Structure

```text
VarGP/
├── data/
│   ├── fetch_data.py                # Automated downloader (AME2026 excluded unless --include-blind)
│   ├── raw/                         # Development tables (AME16, AME20, WS4, FRDM12, DZ, HFB24, BSkG3/4, UNEDF1, DRHBc)
│   └── blind/                       # Sealed AME2026 evaluation table (opt-in only)
├── src/                             # Shared core library imported by all experiments
│   ├── data/                        # Standardized parsers, SEMF baseline, CV/LCO/regional splits
│   ├── models/                      # Stationary (sklearn) & exact JAX+LAPACK non-stationary GP engines
│   ├── evaluation/                  # CRPS, NLPD, calibration, chain-block bootstrap, S2n & drip-line propagation
│   └── visualization/               # Reusable nuclear chart, calibration, chain, and drip-line plots
├── experiments/
│   ├── exp01_iso_vs_aniso/          # Exp 01: Isotropic vs. anisotropic stationary GP baseline (10 models)
│   ├── exp02_residual_diagnostics/  # Exp 02: Residual structure, A^b roughness scaling, cross-model r, |Δβ2/ΔN|
│   ├── exp03_nonstationary_ablations/ # Exp 03: 9-model GP ablation + 5-kernel & cut sensitivity studies
│   ├── exp04_regional_chains_appendix/ # Exp 04: 9 Z-regions, distance bins, |z| tails, LCO, 5 iconic chains
│   ├── exp05_dripline_and_catalogue/ # Exp 05: Monte Carlo 2n drip lines, r-process waiting points, 965-nucleus catalogue
│   └── exp06_ame2026_blind/         # Exp 06: SHA-256 sealed prospective AME2020 -> AME2026 evaluation
├── results/                         # Committed reports, summary CSVs, and figures (raw per-fold caches gitignored)
├── docs/
│   ├── METHODS.md                   # Complete mathematical specification of kernels, UQ, and metrics
│   ├── DATA_SOURCES.md              # Dataset conventions, URLs, and BibTeX-ready references
│   └── REPRODUCIBILITY.md           # End-to-end commands, runtimes, and figure/table index
└── requirements.txt
```

---

## Quick Start

1. **Create environment & install dependencies** (Python 3.11+ recommended):

   ```bash
   python3 -m venv venv
   ./venv/bin/pip install -r requirements.txt
   ```

2. **Download development datasets** (AME2026 is excluded by default to protect the blind seal):

   ```bash
   ./venv/bin/python data/fetch_data.py
   ```

3. **Run any experiment** (see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for all flags, multi-core scaling, and runtimes):

   ```bash
   # Example: Exp 03 quick test or Exp 05 drip-line + catalogue pipeline
   bash ./experiments/exp03_nonstationary_ablations/run_all.sh --quick
   ./venv/bin/python experiments/exp05_dripline_and_catalogue/01_fit_and_propagate.py
   ./venv/bin/python experiments/exp05_dripline_and_catalogue/02_make_catalogue_and_plots.py
   ```

4. **Prospective AME2026 evaluation** (requires explicit opt-in download & unseal flag):

   ```bash
   ./venv/bin/python data/fetch_data.py --include-blind --only ame2026
   bash ./experiments/exp06_ame2026_blind/run_all.sh
   ```

---

## Documentation

- **[docs/METHODS.md](docs/METHODS.md)**: Exact kernel equations (`S_iso` through `AH`), 2D Paciorek–Schervish mass-size scaling, exact $S_{2n}$ covariance propagation, drip-line Monte Carlo, and scoring/bootstrap metrics.
- **[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)**: Experimental and theoretical mass tables, atomic binding-energy convention, URLs, and primary references.
- **[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)**: Full reproduction commands, parallelism settings, and artifact-to-script mapping for `exp01`–`exp06`.
