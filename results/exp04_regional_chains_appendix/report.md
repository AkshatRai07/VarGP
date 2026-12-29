# Experiment 04: Regional Case Studies, Iconic Chains & Appendix Robustness

Evaluated across **6 independent nuclear-physics families** (WS4, FRDM2012, DZ, HFB24, BSKG4, DRHBC),
explicitly avoiding `BSkG3`/`BSkG4` double-counting ($r = 0.96$ in `exp02`).

## 1. Nine-Region Structural Breakdown ($S_{2n}$, `hiding_cv`, Kar et al. Fig. 3 analog)

| Region | Mean $n$ | Bare RMSE | S_aniso RMSE | A_both RMSE | S_aniso CRPS | A_both CRPS | S_aniso Cov95 | A_both Cov95 | AV Cov95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Light (Z<20)** | 232 | 882 | 709 | 712 | 421.2 | **391.7** | 69.3% | **93.1%** | 93.1% |
| **Ca-Ni (20-28)** | 198 | 601 | 586 | 604 | 313.9 | **317.8** | 81.9% | **89.7%** | 84.5% |
| **pf-g (29-49)** | 498 | 495 | 349 | 348 | 190.4 | **188.3** | 94.7% | **93.9%** | 92.0% |
| **Sn-La (50-57)** | 192 | 324 | 253 | 248 | 145.8 | **135.7** | 97.6% | **96.1%** | 92.6% |
| **Rare-earth onset (58-64)** | 168 | 415 | 252 | 244 | 145.7 | **133.8** | 99.3% | **95.2%** | 87.4% |
| **Deformed rare earths (65-72)** | 192 | 243 | 175 | 171 | 115.2 | **97.2** | 99.5% | **97.4%** | 90.1% |
| **Ta-Ir (73-77)** | 110 | 240 | 197 | 194 | 123.5 | **107.7** | 99.8% | **94.7%** | 92.4% |
| **Pt-Pb (78-82)** | 115 | 370 | 269 | 263 | 151.4 | **146.2** | 98.7% | **85.9%** | 89.3% |
| **Trans-Pb (Z>82)** | 437 | 268 | 180 | 167 | 116.7 | **92.0** | 99.8% | **96.2%** | 94.2% |

## 2. Calibration & Width vs. Extrapolation Distance ($d_{\text{beyond}}$, Kar et al. Table S12 analog)

| Size Bin | $d_{\text{beyond}}$ | S_aniso $\tilde{\sigma}_{68}$ (keV) | A_both $\tilde{\sigma}_{68}$ (keV) | Ratio (A/S) | S_aniso Cov95 | A_both Cov95 | S_aniso CRPS | A_both CRPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| light | 1 | 287.5 | 486.1 | 1.69x | 73.4% | **93.5%** | 314.8 | **289.7** |
| light | 2 | 356.5 | 584.7 | 1.64x | 70.2% | **91.0%** | 397.9 | **380.4** |
| light | 3 | 404.3 | 658.8 | 1.63x | 69.8% | **88.9%** | 464.6 | **449.4** |
| light | 4 | 423.7 | 683.6 | 1.61x | 71.2% | **88.6%** | 467.9 | **443.4** |
| medium | 1 | 282.4 | 259.2 | 0.92x | 94.2% | **94.1%** | 152.4 | **149.6** |
| medium | 2 | 328.6 | 323.4 | 0.98x | 93.6% | **94.4%** | 191.2 | **189.6** |
| medium | 3 | 392.3 | 381.8 | 0.97x | 94.7% | **94.4%** | 222.9 | **225.9** |
| medium | 4 | 418.1 | 420.2 | 1.01x | 94.4% | **95.1%** | 235.5 | **237.1** |
| heavy | 1 | 282.2 | 164.4 | 0.58x | 99.2% | **95.4%** | 102.5 | **88.4** |
| heavy | 2 | 328.7 | 202.7 | 0.62x | 98.6% | **94.1%** | 132.9 | **117.1** |
| heavy | 3 | 393.5 | 230.9 | 0.59x | 99.1% | **95.8%** | 142.0 | **123.7** |
| heavy | 4 | 417.0 | 251.5 | 0.60x | 98.9% | **94.2%** | 149.3 | **132.0** |
| all | 1 | 282.9 | 205.8 | 0.73x | 93.2% | **94.7%** | 153.9 | **140.6** |
| all | 2 | 332.7 | 250.8 | 0.75x | 92.6% | **93.6%** | 192.0 | **179.3** |
| all | 3 | 394.6 | 292.7 | 0.74x | 93.5% | **94.4%** | 211.4 | **198.9** |
| all | 4 | 419.6 | 314.3 | 0.75x | 94.1% | **93.7%** | 213.6 | **200.3** |

## 3. Standardized Residual Tail Behavior ($|z| = |e|/\sigma$, Kar et al. Fig. S4 analog)

Empirical tail factor $\tau = Q_{95}(|z|) / 1.96$ (ideal Gaussian = 1.00; >1 = heavy tails / under-covered; <1 = over-covered).

| Model | Size Bin | $n_{\text{pooled}}$ | $z_{\text{rms}}$ | $Q_{95}(\lvert z \rvert)$ | $\tau_{95}$ | $P(\lvert z \rvert>2)$ | $P(\lvert z \rvert>3)$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **S_aniso** | light | 2058 | 2.06 | 4.34 | **2.21** | 28.1% | 12.6% |
| **S_aniso** | medium | 3216 | 0.99 | 2.03 | **1.04** | 5.3% | 1.0% |
| **S_aniso** | heavy | 7579 | 0.62 | 1.25 | **0.64** | 1.0% | 0.1% |
| **S_aniso** | all | 12853 | 1.07 | 2.23 | **1.14** | 6.4% | 2.3% |
| **A_both** | light | 2058 | 1.23 | 2.41 | **1.23** | 8.8% | 3.0% |
| **A_both** | medium | 3216 | 1.00 | 2.01 | **1.03** | 5.2% | 0.9% |
| **A_both** | heavy | 7579 | 0.98 | 1.97 | **1.01** | 4.7% | 0.9% |
| **A_both** | all | 12853 | 1.03 | 2.05 | **1.05** | 5.5% | 1.2% |

## 4. Remaining `A_both` Outliers vs. Theory's Own $|\Delta\beta_2 / \Delta N|$ (`exp02` Tie-In)

| Theory | $n$ | Spearman $\rho(\lvert z \rvert, \lvert \Delta\beta_2/\Delta N \rvert)$ | $p$-value | $P(\lvert z \rvert>2)$ Calm 90% | $P(\lvert z \rvert>2)$ Top 10% Rapid $\Delta\beta_2$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **WS4** | 2142 | +0.056 | 9.88e-03 | 5.2% | **7.7%** |
| **FRDM2012** | 2142 | +0.069 | 1.35e-03 | 6.6% | **6.0%** |
| **HFB24** | 2142 | -0.037 | 9.01e-02 | 5.2% | **1.8%** |
| **BSKG4** | 2142 | -0.019 | 3.89e-01 | 4.1% | **4.1%** |
| **DRHBC** | 2143 | +0.150 | 2.56e-12 | 3.2% | **13.8%** |

## 5. Interleaved Leave-Chain-Out (LCO, Unseen Element $Z$) Validation

10-fold interleaved-by-$Z$ LCO (held-out chains spaced 10 protons apart $\gg \ell_Z$, retaining $Z\pm 1$ neighbors).

| Observable | Model | RMSE (keV) | CRPS (keV) | NLPD | Cov68 | Cov95 | Light 95% | Med 95% | Heavy 95% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S2N | **S_aniso** | 298.6 | 146.2 | +0.109 | 83.3% | 95.3% | 75.0% | 95.6% | 99.0% |
| S2N | **A_both** | 298.0 | 134.3 | -0.212 | 76.0% | 94.9% | 92.5% | 95.4% | 95.1% |
| MASS | **S_aniso** | 308.0 | 155.5 | +0.188 | 73.8% | 91.7% | 66.7% | 90.2% | 97.6% |
| MASS | **A_both** | 305.8 | 147.6 | +0.016 | 64.9% | 89.4% | 89.3% | 88.7% | 89.7% |

### LCO Chain-Block Bootstrap (`A_both` vs. `S_aniso`, 10,000 replicates)

| Observable | Size Bin | CRPS % Change [95% CI] | NLPD Diff [95% CI] | Chains |
| :--- | :--- | :---: | :---: | ---: |
| S2N | all | -8.14% [-9.75, -6.64] | -0.321 [-0.435, -0.231] | 99 |
| S2N | light | -4.49% [-6.60, -2.26] | -1.241 [-2.073, -0.588] | 22 |
| S2N | medium | -2.77% [-3.99, -1.42] | -0.065 [-0.084, -0.047] | 32 |
| S2N | heavy | -13.86% [-16.22, -11.51] | -0.259 [-0.303, -0.212] | 61 |
| MASS | all | -5.08% [-6.91, -3.25] | -0.172 [-0.307, -0.043] | 103 |
| MASS | light | -7.28% [-9.55, -5.13] | -1.295 [-1.843, -0.818] | 23 |
| MASS | medium | -0.88% [-2.50, +0.80] | +0.032 [-0.028, +0.099] | 32 |
| MASS | heavy | -6.48% [-10.16, -3.07] | -0.030 [-0.166, +0.125] | 65 |

## 6. Protocol-Aware Literature Comparison (Kar et al. Table 4 Analog)

| Study | Observable | Method / Kernel | Eval Protocol | Cov. / Calib. Tested? | Size-Resolved UQ? | Correlated $S_{2n}$ Cov.? |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Neufcourt et al. (2018–2020) | $S_{1n}, S_{2n}, S_{1p}, S_{2p}$ | Stationary aniso RBF GP + BMA | Boundary / chrono | Yes (overall) | No | Fits $S_{2n}$ directly |
| Shelley & Pastore (2021) | DZ10 masses | Stationary aniso RBF GP | Chrono (AME16→20) | Yes (50% vs 68%) | No | No |
| Wu & Pan (2024); Wu (2026) | WS4 masses | AKRR / WKRRoe | LOO (2,340 nuclei) | No (point-only) | No | No |
| Huang, Fujii & Liang (2026) | 8 mass models | Stationary Matérn-3/2 & RBF (2D/8D) | Chrono (AME16→20) | Yes (overall) | No | No |
| Knight et al. (2026) | EDF masses & $S_{1n}$ | Heteroscedastic BMC (HeEM, non-GP) | 30/70 Z=46–52 holdout | Yes | No | Ensemble spread |
| Rozalén Sarmiento et al. (2026) | Mass excesses | Physics-guided stationary GP (10D/13D) | Random / chrono | Yes (NLPD, $\chi^2$) | No | No |
| Kar et al. (2026, ARCUS) | Charge radii | Anisotropic NW kernel + OOF calib. | 5-fold + blind (129) | Yes (ECE, reliability) | 9 Z-regions | N/A |
| **This Work (VarGP)** | **Masses & $S_{2n}$ (6 families)** | **Size-scaled Matérn-3/2 + parity GP (`A_both`)** | **Hiding CV + LCO + Chrono + Sealed Blind AME2026** | **Yes (CRPS, NLPD, 68/95%, tails)** | **Yes ($A$-bins & 9 Z-regions)** | **Yes (exact $\Sigma$ propagation)** |

