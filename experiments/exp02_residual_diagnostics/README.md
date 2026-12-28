# Experiment 02: Pre-ML Residual Physics Diagnostics

Characterizes the raw theory residuals $r = B_{exp} - B_{th}$ **before** any GP is fitted,
transferring Sec. 2, Figs. 1 & S3 and Tables S2–S4 of Kar et al. (arXiv:2608.25624) from charge
radii to masses and $S_{2n}$.

## What is computed

- Directional semivariograms $\gamma_N(h), \gamma_Z(h)$, exponential-fit lengths $\xi_N, \xi_Z$, lag-1 autocorrelations, parity structure.
- Semivariograms and $\Delta N = 1, 2$ roughness in size bins (`A < 60`, `60–119`, `A >= 120`).
- Chain roughness vs. $|\Delta\beta_2/\Delta N|$ and $|\beta_2|$, with each theory's own $\beta_2$ and with FRDM2012 for all (as in the paper).
- Cross-model residual correlation and variance partition.

## Additions beyond the paper

- Partial Spearman ρ controlling for mean A, since both roughness and $|\Delta\beta_2/\Delta N|$ can fall with A.
- $\Delta N = 2$ roughness, which is free of odd–even staggering.
- Chain-block bootstrap intervals throughout.

## How to Run

```bash
./venv/bin/python data/fetch_data.py
./venv/bin/python experiments/exp02_residual_diagnostics/run.py
```

Statistics live in `src/evaluation/diagnostics.py`, figures in `src/visualization/plots.py`,
outputs in `results/exp02_residual_diagnostics/`.
