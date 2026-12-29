# Mathematical Methods Reference

This document specifies the exact Gaussian Process (GP) models, non-stationary kernel hierarchy, exact $S_{2n}$ covariance propagation, drip-line Monte Carlo, validation protocols, and proper-scoring metrics implemented in `src/`.

---

## 1. Residual Regression Setup

For a given theoretical mass model $B_{\text{th}}(Z, N)$ and experimental AME binding energies $B_{\text{exp}}(Z, N)$ with experimental uncertainties $\sigma_{\text{exp}}(Z, N)$, we model the residual surface on the 2D nuclear chart $\mathbf{x} = (Z, N)$:
$$y_i = B_{\text{exp}}(\mathbf{x}_i) - B_{\text{th}}(\mathbf{x}_i) = f(\mathbf{x}_i) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}\!\left(0,\; \sigma_{\text{exp},i}^2 + \sigma_{\text{nug}}^2\right),$$
with GP prior $f(\mathbf{x}) \sim \mathcal{GP}\!\left(\mu,\; k(\mathbf{x}, \mathbf{x}')\right)$, where $\mu$ is a learned constant mean and $\sigma_{\text{nug}}^2$ is a learned nugget (unresolved short-range / experimental-floor variance).

---

## 2. Unified Non-Stationary Kernel Hierarchy

Implemented in [src/models/nonstationary_gp.py](../src/models/nonstationary_gp.py).

### 2.1 Base Smoothness Functions $k_{\text{base}}(r^2)$

For squared scaled distance $r^2 \ge 0$, five base correlation functions are supported (with **Matérn-3/2** selected as primary after `exp03` sensitivity testing):

- **Matérn-1/2 (Exponential):** $k_{\text{M1/2}}(r^2) = \exp\!\left(-\sqrt{r^2}\right)$
- **Matérn-3/2 (Primary):** $k_{\text{M3/2}}(r^2) = \left(1 + \sqrt{3 r^2}\right)\exp\!\left(-\sqrt{3 r^2}\right)$
- **Matérn-5/2:** $k_{\text{M5/2}}(r^2) = \left(1 + \sqrt{5 r^2} + \tfrac{5}{3}r^2\right)\exp\!\left(-\sqrt{5 r^2}\right)$
- **RBF (Squared Exponential):** $k_{\text{RBF}}(r^2) = \exp\!\left(-\tfrac{1}{2}r^2\right)$
- **Rational Quadratic:** $k_{\text{RQ}}(r^2;\,\alpha) = \left(1 + \tfrac{r^2}{2\alpha}\right)^{-\alpha}$

### 2.2 Anisotropic Distance & 2D Paciorek–Schervish Non-Stationary Length Scaling

Define the baseline anisotropic squared distance:
$$r_{\text{base}}^2(\mathbf{x}_i, \mathbf{x}_j) = \frac{(Z_i - Z_j)^2}{\ell_Z^2} + \frac{(N_i - N_j)^2}{\ell_N^2},$$
where isotropic models enforce $\ell_Z = \ell_N$. Let the centered log-mass-number be $x_A(\mathbf{x}) = \ln(A / 100)$ with $A = Z + N$.

In non-stationary length-scale models, each nucleus carries a local log-length-scale modifier $w(\mathbf{x})$ so the effective local length scales are $\ell_Z(\mathbf{x}) = \ell_Z e^{w(\mathbf{x})}$ and $\ell_N(\mathbf{x}) = \ell_N e^{w(\mathbf{x})}$:

- **Mass-size scaling (`A_len`, `A_both`):** $w(\mathbf{x}) = \alpha_{\text{len}}\,x_A(\mathbf{x})$ (1 extra parameter).
- **2D knot field (`V`, `AV`):** adds $\mathbf{f}(\mathbf{x})^\top \mathbf{v}$, where $\mathbf{f}(\mathbf{x}) \in \mathbb{R}^{50}$ is a separable Gaussian RBF basis of 32 neutron knots ($N \in [10, 165]$, spacing $5$, width $4$) and 18 proton knots ($Z \in [10, 112]$, spacing $6$, width $5$).

To guarantee exact positive semi-definiteness in 2D, we apply the **Paciorek–Schervish (2006)** kernel transformation with $s_i = e^{w(\mathbf{x}_i)}$ and $q_{ij} = \tfrac{1}{2}(s_i^2 + s_j^2)$:
$$k_{\text{main}}(\mathbf{x}_i, \mathbf{x}_j) = \sigma_f^2\, e^{a(\mathbf{x}_i) + a(\mathbf{x}_j)}\, \frac{s_i s_j}{q_{ij}}\, k_{\text{base}}\!\left(\frac{r_{\text{base}}^2(\mathbf{x}_i, \mathbf{x}_j)}{q_{ij}}\right),$$
where the local log-amplitude modifier is $a(\mathbf{x}) = \alpha_{\text{amp}}\, x_A(\mathbf{x})$ when size-scaled amplitude is active (`A_amp`, `A_both`, `AV`, `AH`), and $a(\mathbf{x}) = 0$ otherwise.

### 2.3 Odd–Even Parity Channel Block

To capture odd–even staggering without compressing the smooth correlation length $(\ell_Z, \ell_N)$, we add a block-diagonal same-parity covariance over the four parity classes $g(\mathbf{x}) \in \{\text{ee}, \text{eo}, \text{oe}, \text{oo}\}$:
$$k_{\text{par}}(\mathbf{x}_i, \mathbf{x}_j) = \mathbb{I}[g(\mathbf{x}_i) = g(\mathbf{x}_j)]\, \sigma_{\text{par}}^2\, e^{c(\mathbf{x}_i) + c(\mathbf{x}_j)}\, k_{\text{base}}\!\left(\frac{(Z_i - Z_j)^2 + (N_i - N_j)^2}{\ell_{\text{par}}^2}\right),$$
with $c(\mathbf{x}) = \alpha_{\text{par}}\, x_A(\mathbf{x})$ when size-scaled amplitude is active (`A_amp`, `A_both`, `AV`, `AH`), and $c(\mathbf{x}) = 0$ otherwise.

### 2.4 Magic-Number Decaying Hinge (`H`, `AH`)

To test localized slope changes just beyond major neutron shell closures $M \in \{28, 50, 82, 126\}$, we optionally add:
$$k_{\text{hinge}}(\mathbf{x}_i, \mathbf{x}_j) = \exp\!\left(-\frac{(Z_i - Z_j)^2}{2\ell_{h,Z}^2}\right) \sum_{M \in \{28,50,82,126\}} h_M^2\, \phi_M(N_i)\, \phi_M(N_j), \qquad \phi_M(N) = (N - M)_+ \exp\!\left(-\frac{(N - M)_+}{\ell_{h,d}}\right).$$

### 2.5 Summary of the 9 Model Presets (`EXP03_MODEL_PRESETS`)

| Preset | Aniso $(\ell_Z, \ell_N)$ | Size-Scaled Amp $(\alpha_{\text{amp}}, \alpha_{\text{par}})$ | Size-Scaled Length $(\alpha_{\text{len}})$ | 50-Knot Field (`V`) | Magic Hinge (`H`) | Total Params (M3/2 + Parity) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S_iso` | No | No | No | No | No | 6 |
| `S_aniso` | Yes | No | No | No | No | 7 |
| `A_amp` | Yes | Yes | No | No | No | 9 |
| `A_len` | Yes | No | Yes | No | No | 8 |
| **`A_both`** | **Yes** | **Yes** | **Yes** | **No** | **No** | **10** |
| `V` | Yes | No | No | Yes | No | 57 |
| `AV` | Yes | Yes | Yes | Yes | No | 60 |
| `H` | Yes | No | No | No | Yes | 13 |
| `AH` | Yes | Yes | Yes | No | Yes | 16 |

---

## 3. Exact Inference & MAP Optimization

Given $n$ training nuclei, let $\mathbf{K}_y = \mathbf{K} + \operatorname{diag}(\sigma_{\text{exp},i}^2 + \sigma_{\text{nug}}^2)$ with Cholesky factor $\mathbf{L}\mathbf{L}^\top = \mathbf{K}_y$ (`scipy.linalg.lapack.dpotrf` in `float64`) and $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}(\mathbf{y} - \mu\mathbf{1})$. Hyperparameters $\boldsymbol{\theta}$ minimize the weakly regularized negative log marginal likelihood via L-BFGS-B (`maxiter=500`) using exact reverse-mode JAX gradients:
$$\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{2}(\mathbf{y} - \mu\mathbf{1})^\top \boldsymbol{\alpha} + \sum_{i=1}^n \ln L_{ii} + \frac{n}{2}\ln(2\pi) + \frac{1}{2}\sum_k \left(\frac{\theta_k - m_k}{s_k}\right)^2.$$

For any query block $\mathbf{X}_*$ (e.g., an entire isotopic chain), the joint posterior distribution over residuals is exact multivariate Gaussian:
$$\hat{\mathbf{f}}_* = \mu\mathbf{1} + \mathbf{K}_* \boldsymbol{\alpha}, \qquad \boldsymbol{\Sigma}_* = \mathbf{K}_{**} - \mathbf{K}_* \mathbf{K}_y^{-1} \mathbf{K}_*^\top + \sigma_{\text{nug}}^2 \mathbf{I}.$$

---

## 4. Exact Covariance Propagation into $S_{2n}$ and Drip-Line Probabilities

Implemented in [src/evaluation/s2n.py](../src/evaluation/s2n.py) and [src/evaluation/dripline.py](../src/evaluation/dripline.py).

For $S_{2n}(Z, N) = B(Z, N) - B(Z, N-2)$ with predicted binding energy $\hat{B}(\mathbf{x}) = B_{\text{th}}(\mathbf{x}) + \hat{f}(\mathbf{x})$, three exact covariance cases occur depending on whether $(Z, N)$ and $(Z, N-2)$ lie in the training set $\mathcal{T}$:

- **Case A (both un-trained):**
  $$\hat{S}_{2n} = \hat{B}(Z, N) - \hat{B}(Z, N-2), \qquad \operatorname{Var}(S_{2n}) = \Sigma_{ii} + \Sigma_{jj} - 2\Sigma_{ij}.$$
- **Case B ($(Z, N) \notin \mathcal{T}$, $(Z, N-2) \in \mathcal{T}$ — neutron-rich boundary):**
  $$\hat{S}_{2n} = \hat{B}(Z, N) - B_{\text{exp}}(Z, N-2), \qquad \operatorname{Var}(S_{2n}) = \Sigma_{ii} + \sigma_{\text{exp}}^2(Z, N-2).$$
- **Case C ($(Z, N) \in \mathcal{T}$, $(Z, N-2) \notin \mathcal{T}$ — proton-rich boundary):**
  $$\hat{S}_{2n} = B_{\text{exp}}(Z, N) - \hat{B}(Z, N-2), \qquad \operatorname{Var}(S_{2n}) = \sigma_{\text{exp}}^2(Z, N) + \Sigma_{jj}.$$

### Two-Neutron Existence Probability & Drip-Line Monte Carlo (`exp05`)

- Marginal 2n existence probability: $p_{\text{ex}}(Z, N) = P(S_{2n}(Z, N) > 0) = \Phi\!\left(\hat{S}_{2n} / \sigma_{S_{2n}}\right)$.
- Joint drip-line distribution per element $Z$: draw $M = 5{,}000$ correlated mass-vector samples $\mathbf{B}^{(m)} \sim \mathcal{N}(\hat{\mathbf{B}}_*, \boldsymbol{\Sigma}_*)$ via eigendecomposition of the full chain covariance $\boldsymbol{\Sigma}_*$ (using common random numbers per $Z$ across presets), form $S_{2n}^{(m)}(Z, N)$, and define $N_{\text{drip}}^{(m)}(Z)$ as the largest even $N$ with $S_{2n}^{(m)} > 0$.

### Six-Family Equal-Weight Consensus (`exp05` & `exp06`)

Combining $M = 6$ independent nuclear-physics families via the law of total variance for an equal-weight mixture:
$$\bar{\mu} = \frac{1}{M}\sum_{m=1}^M \mu_m, \qquad \sigma_{\text{total}}^2 = \underbrace{\frac{1}{M}\sum_{m=1}^M \sigma_m^2}_{\text{within-GP variance}} + \underbrace{\frac{1}{M}\sum_{m=1}^M (\mu_m - \bar{\mu})^2}_{\text{between-theory variance}}.$$

---

## 5. Validation Protocols & Proper Scoring Metrics

Implemented in [src/data/splits.py](../src/data/splits.py) and [src/evaluation/metrics.py](../src/evaluation/metrics.py).

- **Validation splits:**
  1. **6-fold `hiding_cv`** (`exp03`, `exp04`): Smoothly hides progressive neutron-rich tails ($d_{\text{beyond}} \in \{1, 2, 3, 4\}$) across 6 folds so every held-out nucleus tests real outward extrapolation.
  2. **Chronological AME2016 $\to$ AME2020** (`exp01`, `exp03`): Historical forward time split.
  3. **10-fold Interleaved Leave-Chain-Out (LCO)** (`exp04`): Holds out entire isotopic chains spaced 10 protons apart ($\gg \ell_Z \approx 2\text{–}4$), testing unseen-element generalization while preserving $Z \pm 1$ neighbors.
  4. **Sealed Prospective AME2020 $\to$ AME2026** (`exp06`): SHA-256 frozen predictions evaluated on strictly-new AME2026 measurements (139 masses, 144 $S_{2n}$ pairs).
- **Primary UQ Metrics** (using total std $\sigma_i = \sqrt{\sigma_{\text{pred},i}^2 + \sigma_{\text{exp},i}^2}$ and standardized residual $z_i = (y_i - \hat{y}_i) / \sigma_i$):
  - **CRPS** (strictly proper, in keV): $\operatorname{CRPS}(y, \hat{y}, \sigma) = \sigma\!\left[z(2\Phi(z) - 1) + 2\phi(z) - \pi^{-1/2}\right]$.
  - **NLPD** (strictly proper, in nats): $\operatorname{NLPD}(y, \hat{y}, \sigma) = \tfrac{1}{2}\ln(2\pi\sigma^2) + \tfrac{1}{2}z^2$.
  - **Calibration:** Empirical 68% ($|z| \le 1$) and 95% ($|z| \le 1.96$) coverage, $z_{\text{rms}} = \sqrt{\overline{z^2}}$, and tail factor $\tau_{95} = Q_{95}(|z|) / 1.96$.
  - **Uncertainty on Comparisons:** 10,000-replicate **chain-block bootstrap** resampling entire isotopic chains $Z$ to respect along-chain residual correlation.
