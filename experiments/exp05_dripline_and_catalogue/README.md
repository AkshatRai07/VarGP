# Experiment 05: Drip-Line Probabilities and Prospective Catalogue

Propagates the `S_aniso` and `A_both` GPs of Experiment 03, trained on all of AME2020, to the
two-neutron drip line, and builds a catalogue of mass and $S_{2n}$ predictions for nuclei within
6 neutrons of the measured edge. AME2026 is never read.

## How to Run

```bash
./venv/bin/python data/fetch_data.py
./venv/bin/python experiments/exp05_dripline_and_catalogue/01_fit_and_propagate.py
./venv/bin/python experiments/exp05_dripline_and_catalogue/02_make_catalogue_and_plots.py
```

Stage 1 caches every (theory, model) in `results/exp05_dripline_and_catalogue/core/`; use `--force` to refit.

## Choices worth knowing

- **BSkG3, not BSkG4.** The BSkG4 table stops while nuclei are still 2n-bound in 84 of 103 chains.
- **Table continuation.** Several tables stop near their drip line, which would cut off the sampled distribution.
  Each chain is continued by 24 isotopes with linear $S_{2n}$. These rows never enter the catalogue, and
  `*_table_only` columns give the drip line without them.
- **Excluded chains.** If a table ends with $S_{2n} > 1$ MeV (e.g. DZ, which stops near A = 298), the drip line
  is out of its reach: the chain is not continued and contributes no drip-line result.
- **Drip line** = heaviest even-N isotope with $S_{2n} > 0$. `first_crossing` columns give the other common definition.
- **"Unmeasured"** means absent from AME2020 at any precision. 118 nuclei were measured but fail the 100 keV
  training cut; they are left out of the catalogue and used as a held-out check.
- **Catalogue uncertainties** are $\sqrt{\text{mean GP variance} + \text{between-theory variance}}$.

Propagation lives in `src/evaluation/dripline.py`, figures in `src/visualization/plots.py`.
