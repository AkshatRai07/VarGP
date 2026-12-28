# Experiment 03: Non-Stationary GP Models & Physics Ablations

Modular 3-stage pipeline built on the JAX + LAPACK engine (`src/models/nonstationary_gp.py`)
with exact off-diagonal covariance propagation into two-neutron separation energies ($S_{2n}$).

## Model Presets

- `S_iso`, `S_aniso`: Stationary baselines (shared $\ell$ vs. separate $\ell_Z, \ell_N$) with Matérn-3/2 + parity kernel.
- `A_len`, `A_amp`, `A_both`: Size-scaling decomposition — power laws in $A = Z + N$ for length scale only, amplitude only, or both.
- `V`, `AV`: 50-knot Paciorek–Schervish spatially varying $\ell(Z, N)$ (standalone and combined with size scaling).
- `H`, `AH`: Magic-number slope-change kernel past $N = 28, 50, 82, 126$ (standalone and combined with size scaling).

## How to Run

Optional — download BSkG4 (2025) if not already in `data/raw/bskg4/`:

```bash
./venv/bin/python data/fetch_data.py --only bskg4
```

### Stage 1: Core models (cached & resumable per `(split, theory, model)`)

```bash
# Quick test on 2 theories & chronological split:
OPENBLAS_NUM_THREADS=4 ./venv/bin/python experiments/exp03_nonstationary_ablations/01_run_core_models.py \
  --theories ws4 hfb24 --splits chronological

# Full core run (hiding_cv + chronological across all configured theories):
OPENBLAS_NUM_THREADS=4 ./venv/bin/python experiments/exp03_nonstationary_ablations/01_run_core_models.py
```

### Stage 2: Appendix sensitivity checks (kernels, data cuts, optimizer convergence)

```bash
OPENBLAS_NUM_THREADS=4 ./venv/bin/python experiments/exp03_nonstationary_ablations/02_run_sensitivity.py
# Or selectively: --checks kernels datacut convergence
```

### Stage 3: Summarize, chain-block bootstrap CIs, and generate figures (<5s, zero refitting)

```bash
./venv/bin/python experiments/exp03_nonstationary_ablations/03_analyze_and_plot.py
```
