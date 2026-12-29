# Experiment 06: Prospective AME2020 → AME2026 Evaluation

Frozen-specification out-of-sample evaluation of our AME2020-trained non-stationary GP models (`Matérn-3/2 + parity`) on newly measured experimental masses and two-neutron separation energies ($S_{2n}$) published in **AME2026**.

## Design & Seal Protocol

- **Primary head-to-head hypothesis** (locked from `exp03`–`exp05` prior to reading AME2026):
  - **`A_both`** (3-parameter mass-size scaling of length scale & amplitude) vs. **`S_aniso`** (stationary anisotropic baseline) across the **6 independent `exp05` nuclear-physics families** (`ws4, frdm2012, dz, hfb24, bskg3, drhbc`), plus their **6-family equal-weight consensus** and `exp05`'s **prospective catalogue**.
- **Secondary diagnostic ablation**: All 9 presets (`S_iso, S_aniso, A_amp, A_len, A_both, V, AV, H, AH`) evaluated on the exact same strictly-new AME2026 cohorts.
- **Two-stage SHA-256 seal**:
  1. `01_fit_and_freeze.py` **never accesses `data/blind/`**. It fits (reusing exact `exp05` AME2020 hyperparameters when present so predictions match `exp05` bit-for-bit), predicts every un-trained nucleus with exact chain-level $S_{2n}$ covariance, and writes SHA-256 checksums to `results/exp06_ame2026_blind/seal_manifest.json`.
  2. `02_unseal_and_evaluate.py --unseal-ame2026` verifies every SHA-256 hash before loading `data/blind/ame2026/mass_1.mas26.txt` read-only.

## Quick Run

```bash
# Full run: all 9 models x 6 theories + unseal & evaluate (auto-scales threads/workers)
bash ./experiments/exp06_ame2026_blind/run_all.sh

# Fast primary-only test (S_aniso vs A_both only, reuses exp05 AME2020 fits, ~30s)
bash ./experiments/exp06_ame2026_blind/run_all.sh --primary-only

# Stage 1 only (freeze & seal predictions without reading AME2026)
bash ./experiments/exp06_ame2026_blind/run_all.sh --freeze-only
```
