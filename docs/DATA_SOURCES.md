# Data Sources, Conventions & References

All experimental and theoretical mass tables are downloaded programmatically by [data/fetch_data.py](../data/fetch_data.py) and standardized into a uniform atomic binding-energy convention by [src/data/loaders.py](../src/data/loaders.py).

---

## 1. Energy & Selection Conventions

- **Coordinates:** Integer proton number $Z$, neutron number $N$, and mass number $A = Z + N$, restricted to $Z \ge 8,\; N \ge 8$.
- **Positive Atomic Binding Energy $B(Z, N)$ (MeV):**
  $$B(Z, N) = Z\,\Delta_H + N\,\Delta_n - M_{\text{exc}}(Z, N)$$
  using AME2020 atomic mass excesses $\Delta_H = 7.288971064\text{ MeV}$ and $\Delta_n = 8.07131806\text{ MeV}$.
- **Atomic vs. Nuclear Binding Energy Trap (`BSkG3` / `BSkG4`):** The `Ebind` column in `2023-BSkG3.txt` and `2025-BSkG4.txt` omits the atomic electron binding energy $B_e(Z)$ ($\sim 0.57$ MeV at $^{208}\text{Pb}$), whereas `Mth` is the atomic mass excess consistent with AME. Our loader computes $B_{\text{th}}$ strictly from `Mth` (verified to $< 1$ keV on $^{208}\text{Pb}$ across all models).
- **Residual Definition:**
  $$r(Z, N) = B_{\text{exp}}(Z, N) - B_{\text{th}}(Z, N) \quad (\text{MeV}),$$
  so positive residuals indicate nuclei that are experimentally more bound than the theoretical baseline.
- **Experimental Quality Cut:** Only purely experimental (non-`#` extrapolated) AME entries with $\sigma_{\text{exp}} < 100\text{ keV}$ enter training (`2,271` nuclei in AME2016; `2,339` nuclei in AME2020; `2,519` nuclei in AME2026). Sensitivity to a relaxed `< 150 keV` cut is verified in `exp03`.

---

## 2. Experimental Atomic Mass Evaluations (AME)

| Key | Dataset | File Path | Primary Source | Reference |
| :--- | :--- | :--- | :--- | :--- |
| `ame2016` | AME2016 | `data/raw/ame2016/mass16.txt` | IAEA AMDC (`www-nds.iaea.org/amdc/ame2016/`) | M. Wang *et al.*, *Chin. Phys. C* **41**, 030003 (2017) |
| `ame2020` | AME2020 | `data/raw/ame2020/mass_1.mas20.txt` | IAEA AMDC (`www-nds.iaea.org/amdc/ame2020/`) | M. Wang *et al.*, *Chin. Phys. C* **45**, 030003 (2021) |
| `ame2026` | **AME2026 (Blind)** | `data/blind/ame2026/mass_1.mas26.txt` | IAEA AMDC (`www-nds.iaea.org/amdc/ame2026/`) | W. J. Huang, R. Chakma, M. Wang, F. G. Kondev & S. Naimi, *Chin. Phys. C* **50**, 120002 & 120003 (2026) |

---

## 3. Theoretical Nuclear Mass Models

Our six primary independent nuclear-physics families span macroscopic–microscopic (`WS4`, `FRDM2012`), algebraic shell-model (`DZ`), non-relativistic Skyrme HFB (`HFB24`, `BSkG3`/`BSkG4`), and relativistic density functional (`DRHBc`) theories, supplemented by `UNEDF1` and an analytical 5-term Liquid Drop Model (`LDM/SEMF`) in baseline diagnostics.

| Key | Model Family | Deformation $\beta_2$? | Download Mirror Used | Primary Reference |
| :--- | :--- | :---: | :--- | :--- |
| `ws4` | Weizsäcker–Skyrme 4 (Mac–Mic) | Yes | IMQMD (`imqmd.com/mass/WS4.txt`) | N. Wang, M. Liu, X. Wu & J. Meng, *Phys. Lett. B* **734**, 215 (2014) |
| `frdm2012` | Finite-Range Droplet Model 2012 (Mac–Mic) | Yes | FRIB BMEX (`massexplorer/bmex-db`) | P. Möller, A. J. Sierk, T. Ichikawa & H. Sagawa, *At. Data Nucl. Data Tables* **109–110**, 1 (2016) |
| `dz` | Duflo–Zuker (Algebraic Shell Model) | No | `nucleardatapy` (`1995-DZ.txt`) | J. Duflo & A. P. Zuker, *Phys. Rev. C* **52**, R23 (1995) |
| `hfb24` | Brussels–Montreal HFB-24 (Skyrme HFB) | Yes | FRIB BMEX (`massexplorer/bmex-db`) | S. Goriely, N. Chamel & J. M. Pearson, *Phys. Rev. C* **88**, 024308 (2013) |
| `bskg3` | Brussels–Skyrme-on-a-Grid BSkG3 (3D Skyrme HFB) | Yes | `nucleardatapy` (`2023-BSkG3.txt`) | G. Grams, W. Ryssens, G. Scamps, S. Goriely & N. Chamel, *Eur. Phys. J. A* **59**, 270 (2023) |
| `bskg4` | Brussels–Skyrme-on-a-Grid BSkG4 (3D Skyrme HFB) | Yes | `nucleardatapy` (`2025-BSkG4.txt`) | G. Grams *et al.*, *Eur. Phys. J. A* **61** (2025) |
| `unedf1` | UNEDF1 (Skyrme EDF) | Yes | FRIB BMEX (`massexplorer/bmex-db`) | M. Kortelainen *et al.*, *Phys. Rev. C* **85**, 024304 (2012) |
| `drhbc` | Deformed Relativistic Hartree–Bogoliubov in Continuum ($Z=8\text{–}120$) | Yes | arXiv ancillary (`arXiv:2610.04886`) | DRHBc Mass Table Collaboration (*At. Data Nucl. Data Tables* / `arXiv:2610.04886`, 2026) |
| `ldm` | 5-term Semi-Empirical Mass Formula (SEMF) | No | Analytical OLS fit in `src/data/baselines.py` | Leak-free training-set OLS fit (volume, surface, Coulomb, asymmetry, pairing) |

### Note on `BSkG3` vs. `BSkG4` Across Experiments

`exp02` established that `BSkG3` and `BSkG4` share a residual correlation of $r = 0.96$ (far higher than the $r = 0.14\text{–}0.37$ between independent model families). To avoid double-counting one Skyrme family:

- **`exp04`** uses the 6 independent families `{ws4, frdm2012, dz, hfb24, bskg4, drhbc}`.
- **`exp05` and `exp06`** substitute `bskg3` for `bskg4` (`{ws4, frdm2012, dz, hfb24, bskg3, drhbc}`) because the published `BSkG4` table terminates while nuclei are still 2n-bound in 84 of 103 chains, whereas `BSkG3` reaches the neutron drip line across 87 chains.

---

## 4. Key Methodological References

- C. J. Paciorek & M. J. Schervish, *"Spatial modelling using a new class of nonstationary covariance functions,"* *Environmetrics* **17**, 483 (2006).
- D. Kar *et al.*, *"ARCUS: Anisotropic Residual Calibration for Nuclear Charge Radii,"* `arXiv:2608.25624v1` (2026).
- L. Neufcourt *et al.*, *"Quantified limits of the nuclear landscape,"* *Phys. Rev. C* **101**, 044307 (2020).
- N. Schunck *et al.*, *"Machine learning for nuclear density functional theory"* (Dec 2026 review, `arXiv:2612.01855v1`).
