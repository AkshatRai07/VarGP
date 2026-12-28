# Experiment 04: Regional Case Studies, Iconic Chains & Appendix Robustness

Mirrors Kar et al. (*arXiv:2608.25624*) Figs. 2–4, Fig. S4, and Tables 4 & S8–S12,
evaluating 6 independent nuclear-physics families (`WS4`, `FRDM2012`, `DZ`, `HFB24`,
`BSkG4`, `DRHBc`) to avoid `BSkG3`/`BSkG4` double-counting ($r = 0.96$ in `exp02`).

## Scripts

1. `01_run_lco.py` — 10-fold interleaved-by-$Z$ Leave-Chain-Out CV (60 independent fold-jobs, `S_aniso` vs. `A_both`).
2. `02_run_chain_slices.py` — Full-chain mass & correlated $S_{2n}$ curves with 68%/95% bands for Ca ($Z=20$), Sr ($Z=38$), Sn ($Z=50$), Dy ($Z=66$), Pb ($Z=82$).
3. `03_analyze_and_plot.py` — Instant (<10s) analyzer generating:
   - 9-region structural breakdown (from `exp03/core/` cache)
   - Extrapolation-distance calibration & width for $d_{\text{beyond}} = 1..4$
   - Standardized residual $|z|$ tail distributions & $\tau_{95}$ by nuclear size
   - Remaining `A_both` outliers ($|z|>2$) vs. each theory's own $|\Delta\beta_2 / \Delta N|$
   - LCO summary + 10,000-replicate chain-block bootstrap
   - Iconic 5-chain figures & protocol-aware literature comparison table

## Usage

```bash
# Instant analysis on existing exp03/core/ cache (<10s, zero GP fitting):
./experiments/exp04_regional_chains_appendix/run_all.sh --analysis-only

# Full run (Stage 1 LCO + Stage 2 Chains + Stage 3 Analysis; ~3-5 min on 192-thread Xeon):
./experiments/exp04_regional_chains_appendix/run_all.sh
```
