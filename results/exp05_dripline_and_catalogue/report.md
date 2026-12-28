# Experiment 05: Drip-Line Probabilities and Prospective Catalogue

GPs trained on all AME2020 nuclei with σ < 100 keV (2339 nuclei). Theories: WS4, FRDM2012, DZ, HFB24, BSKG3, DRHBC. AME2026 was not read.

## 1. Drip-line width: size-scaled vs. stationary GP

95% width of $N_{drip}$ in neutrons (last 2n-bound even-N isotope), averaged over elements and 6 theories. Brackets: 95% bootstrap over elements.

| Z range | S_aniso | A_both | Ratio A_both / S_aniso |
| :--- | ---: | ---: | ---: |
| light (Z = 8–28) | 4.7 | 5.6 | 1.21 [1.11, 1.35] |
| medium (Z = 29–49) | 6.8 | 5.9 | 0.87 [0.83, 0.91] |
| heavy (Z = 50–82) | 7.0 | 5.1 | 0.72 [0.68, 0.76] |
| very heavy (Z = 83–110) | 8.5 | 5.2 | 0.62 [0.57, 0.65] |

Chains whose table ends above S2n = 1.0 MeV never reach the drip line and are excluded. Chains used: WS4 102, FRDM2012 98, DZ 87, HFB24 101, BSKG3 87, DRHBC 101.

Per theory, ratio of mean widths:

| Theory | light (Z = 8–28) | medium (Z = 29–49) | heavy (Z = 50–82) | very heavy (Z = 83–110) |
| :--- | ---: | ---: | ---: | ---: |
| **WS4** | 1.46 | 0.97 | 0.74 | 0.55 |
| **FRDM2012** | 1.38 | 0.77 | 0.61 | 0.50 |
| **DZ** | 1.10 | 0.98 | 0.88 | 0.72 |
| **HFB24** | 1.49 | 0.83 | 0.62 | 0.63 |
| **BSKG3** | 1.22 | 0.84 | 0.65 | 0.50 |
| **DRHBC** | 1.05 | 0.89 | 0.80 | 0.81 |

## 2. Within-GP vs. between-theory uncertainty (A_both)

Standard deviation of $N_{drip}$ in neutrons. `past table` is the share of draws whose drip line lies beyond the published table, where S2n is a linear continuation. The drip line usually lies many correlation lengths beyond the data, so the GP width there is its learned prior spread extrapolated in A, not information from nearby measurements.

| Z range | GP, within a theory | Between theories | Between theories, without DRHBC | Draws past table |
| :--- | ---: | ---: | ---: | ---: |
| light (Z = 8–28) | 2.0 | 5.1 | 2.0 | 7% |
| medium (Z = 29–49) | 2.0 | 8.3 | 3.3 | 16% |
| heavy (Z = 50–82) | 2.0 | 9.4 | 4.7 | 12% |
| very heavy (Z = 83–110) | 2.0 | 17.6 | 5.6 | 25% |

## 3. 2n-bound isotopes heavier than any measured one

Expected number with S2n > 0, summed over the 73 elements where all theories reach the drip line. The ± is the Monte Carlo spread treating elements as independent, which understates it. One-neutron emission of odd-N nuclei is not tested, so this is an upper estimate.

| Theory | S_aniso | A_both |
| :--- | ---: | ---: |
| **WS4** | 1951 ± 6 | 1950 ± 6 |
| **FRDM2012** | 2259 ± 10 | 2253 ± 9 |
| **DZ** | 2050 ± 8 | 2052 ± 9 |
| **HFB24** | 2416 ± 9 | 2418 ± 9 |
| **BSKG3** | 2334 ± 10 | 2332 ± 10 |
| **DRHBC** | 3538 ± 16 | 3558 ± 16 |

## 4. Covariance effect on S2n (A_both, both partners unmeasured)

Median correlated σ / uncorrelated σ: **0.67** within 6 neutrons of the data, **0.42** beyond.

## 5. Check on measured nuclei excluded from training

These masses exist in AME2020 but failed the uncertainty cut. Coverage includes the experimental uncertainty, which is large here, so this is a weak test.

| Model, prediction, size | Nuclei | RMSE (keV) | Median exp. σ (keV) | 68% cov. | 95% cov. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| S_aniso, single theory, all | 118 | 694 | 165 | 69% | 87% |
| S_aniso, single theory, A < 60 | 41 | 1035 | 160 | 45% | 71% |
| S_aniso, single theory, A >= 60 | 77 | 408 | 200 | 81% | 96% |
| S_aniso, consensus, all | 118 | 439 | 170 | 89% | 99% |
| S_aniso, consensus, A < 60 | 41 | 633 | 160 | 80% | 98% |
| S_aniso, consensus, A >= 60 | 77 | 285 | 200 | 94% | 100% |
| A_both, single theory, all | 118 | 804 | 165 | 73% | 93% |
| A_both, single theory, A < 60 | 41 | 1233 | 160 | 63% | 87% |
| A_both, single theory, A >= 60 | 77 | 423 | 200 | 78% | 96% |
| A_both, consensus, all | 118 | 459 | 170 | 94% | 100% |
| A_both, consensus, A < 60 | 41 | 664 | 160 | 98% | 100% |
| A_both, consensus, A >= 60 | 77 | 297 | 200 | 92% | 100% |

## 6. Stability: 57-parameter AV model

Mean 95% drip-line width (neutrons).

| Theory, Z range | S_aniso | A_both | AV |
| :--- | ---: | ---: | ---: |
| HFB24, light (Z = 8–28) | 3.9 | 5.8 | 5.0 |
| HFB24, medium (Z = 29–49) | 6.8 | 5.6 | 7.2 |
| HFB24, heavy (Z = 50–82) | 5.8 | 3.6 | 3.5 |
| HFB24, very heavy (Z = 83–110) | 10.4 | 6.5 | 6.2 |
| WS4, light (Z = 8–28) | 1.2 | 1.8 | 1.6 |
| WS4, medium (Z = 29–49) | 2.9 | 2.8 | 3.0 |
| WS4, heavy (Z = 50–82) | 4.6 | 3.4 | 3.1 |
| WS4, very heavy (Z = 83–110) | 6.5 | 3.6 | 3.8 |

## 7. Prospective catalogue

**965 nuclei** within 6 neutrons of the measured edge: 616 neutron-rich, 349 proton-rich; 91 carry the deformation flag. Uncertainties combine GP and between-theory variance. Nuclei measured with σ above the cut are not listed. On the proton-rich side p_ex is not an existence probability, because proton emission is not modelled.

### Top 20 neutron-rich targets (one per element, smallest σ95(S2n))

| Z | N | A | d | S2n (MeV) | σ95 S2n | GP part | Theory part | B (MeV) | σ95 B | β₂ flag |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 103 | 154 | 257 | 1 | 13.52 | 0.25 | 0.24 | 0.07 | 1901.18 | 0.25 | no |
| 95 | 152 | 247 | 2 | 10.89 | 0.28 | 0.27 | 0.08 | 1852.14 | 0.28 | no |
| 97 | 155 | 252 | 1 | 10.63 | 0.28 | 0.26 | 0.12 | 1879.62 | 0.28 | no |
| 99 | 157 | 256 | 1 | 10.94 | 0.29 | 0.28 | 0.07 | 1901.61 | 0.29 | no |
| 106 | 157 | 263 | 1 | 14.05 | 0.31 | 0.28 | 0.13 | 1929.73 | 0.31 | no |
| 91 | 148 | 239 | 1 | 10.34 | 0.31 | 0.31 | 0.06 | 1804.52 | 0.31 | no |
| 88 | 147 | 235 | 1 | 9.41 | 0.31 | 0.30 | 0.08 | 1776.85 | 0.31 | no |
| 85 | 140 | 225 | 1 | 9.32 | 0.32 | 0.30 | 0.11 | 1719.30 | 0.32 | no |
| 90 | 148 | 238 | 1 | 9.91 | 0.33 | 0.32 | 0.08 | 1798.08 | 0.33 | no |
| 96 | 156 | 252 | 1 | 10.02 | 0.34 | 0.33 | 0.06 | 1879.76 | 0.34 | no |
| 86 | 145 | 231 | 2 | 9.10 | 0.35 | 0.33 | 0.09 | 1750.79 | 0.34 | no |
| 93 | 150 | 243 | 1 | 10.57 | 0.35 | 0.34 | 0.09 | 1828.58 | 0.36 | no |
| 58 | 94 | 152 | 1 | 10.16 | 0.36 | 0.34 | 0.10 | 1240.32 | 0.36 | no |
| 83 | 136 | 219 | 1 | 8.61 | 0.36 | 0.31 | 0.19 | 1686.42 | 0.36 | no |
| 70 | 109 | 179 | 1 | 11.91 | 0.37 | 0.36 | 0.07 | 1436.75 | 0.37 | no |
| 108 | 159 | 267 | 1 | 14.39 | 0.37 | 0.34 | 0.14 | 1947.89 | 0.37 | no |
| 94 | 153 | 247 | 1 | 10.19 | 0.37 | 0.32 | 0.19 | 1850.94 | 0.37 | no |
| 105 | 156 | 261 | 2 | 13.89 | 0.38 | 0.32 | 0.20 | 1920.23 | 0.36 | no |
| 61 | 101 | 162 | 1 | 9.35 | 0.38 | 0.37 | 0.08 | 1305.93 | 0.38 | no |
| 98 | 157 | 255 | 1 | 10.59 | 0.38 | 0.31 | 0.21 | 1896.66 | 0.38 | no |

This ranking favours heavy nuclei one step from the data, which are the easiest to predict.

### Targets within 2 neutrons of N = 82 or 126 (one per element, smallest σ95(S2n))

| Z | N | A | d | S2n (MeV) | σ95 S2n | GP part | Theory part | B (MeV) | σ95 B | β₂ flag |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 49 | 84 | 133 | 1 | 5.80 | 0.40 | 0.38 | 0.11 | 1092.83 | 0.40 | no |
| 79 | 125 | 204 | 1 | 12.47 | 0.40 | 0.31 | 0.26 | 1605.42 | 0.40 | yes |
| 78 | 125 | 203 | 1 | 12.09 | 0.51 | 0.38 | 0.35 | 1597.14 | 0.50 | yes |
| 77 | 124 | 201 | 2 | 11.80 | 0.58 | 0.40 | 0.42 | 1582.15 | 0.57 | no |
| 47 | 82 | 129 | 4 | 9.32 | 0.58 | 0.56 | 0.14 | 1056.08 | 0.92 | no |
| 76 | 124 | 200 | 4 | 11.17 | 0.60 | 0.48 | 0.36 | 1573.55 | 0.69 | no |
| 46 | 81 | 127 | 4 | 9.22 | 0.77 | 0.68 | 0.35 | 1036.19 | 0.98 | no |
| 75 | 124 | 199 | 6 | 10.78 | 0.80 | 0.57 | 0.56 | 1562.70 | 0.88 | no |
| 45 | 80 | 125 | 4 | 8.75 | 0.81 | 0.77 | 0.26 | 1015.52 | 1.26 | no |

## 8. Fitted hyperparameters

| Theory, model | $\ell_N$ | $\ell_Z$ | α_len | α_amp | α_par | LML | Converged |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BSKG3, A_both | 3.45 | 3.35 | +0.57 | -0.32 | -0.36 | 647 | True |
| BSKG3, S_aniso | 2.31 | 2.02 | - | - | - | -190 | True |
| DRHBC, A_both | 3.63 | 3.46 | +0.51 | -0.21 | -0.58 | -1429 | True |
| DRHBC, S_aniso | 3.82 | 3.47 | - | - | - | -1819 | True |
| DZ, A_both | 4.74 | 4.35 | +0.73 | +0.11 | -0.41 | 1153 | True |
| DZ, S_aniso | 3.54 | 3.15 | - | - | - | 646 | True |
| FRDM2012, A_both | 3.96 | 3.49 | +0.39 | -0.44 | -0.63 | 771 | True |
| FRDM2012, S_aniso | 3.97 | 3.33 | - | - | - | 239 | True |
| HFB24, AV | 2.76 | 2.42 | +0.51 | -0.41 | -0.70 | 39 | True |
| HFB24, A_both | 3.67 | 2.95 | +0.51 | -0.37 | -0.85 | -87 | True |
| HFB24, S_aniso | 3.44 | 2.23 | - | - | - | -665 | True |
| WS4, AV | 2.71 | 2.41 | +0.31 | -0.25 | -0.40 | 1366 | True |
| WS4, A_both | 2.40 | 2.21 | +0.39 | -0.29 | -0.40 | 1262 | True |
| WS4, S_aniso | 2.15 | 1.90 | - | - | - | 890 | True |

