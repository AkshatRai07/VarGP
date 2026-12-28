"""JAX + LAPACK exact Gaussian Process engine for stationary & non-stationary mass models.

Supports a clean, unified hierarchy of kernels on the 2D (Z, N) nuclear chart:
  - Base smoothness : 'rbf', 'matern32', 'matern52'
  - Anisotropy      : isotropic (shared l) or anisotropic (separate l_Z, l_N)
  - Parity channel  : block-diagonal same-parity kernel for (ee, eo, oe, oo) staggering
  - Size scaling    : power-law scaling with mass number A = Z + N:
                        - 'amp'  : main & parity amplitudes scale as (A/100)^alpha
                        - 'len'  : length scale scales as (A/100)^alpha
                        - 'both' : both length scale and amplitudes scale with A
  - Varying length  : 2D Paciorek-Schervish non-stationary kernel where log l(Z, N)
                      varies smoothly over 50 regularized separable RBF knots (32 N + 18 Z)
  - Slope change    : decaying hinge covariance turning on past N = 28, 50, 82, 126

Optimization uses exact LAPACK Cholesky (dpotrf/dpotrs/dpotri) paired with exact
reverse-mode JAX gradients in float64 and L-BFGS-B.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import lapack
from scipy.optimize import minimize

from src.models.base import BaseMassGP, GPPrediction

jax.config.update("jax_enable_x64", True)

MAGIC_N = (28.0, 50.0, 82.0, 126.0)
KNOTS_N = np.arange(10.0, 166.0, 5.0)  # 32 knots in N
KNOTS_Z = np.arange(10.0, 113.0, 6.0)  # 18 knots in Z
N_BASIS = len(KNOTS_N) + len(KNOTS_Z)  # 50 total knots

# Cache JIT-compiled kernel & gradient callables per discrete model configuration
_JIT_CACHE: dict[tuple, tuple] = {}


def local_basis_features(X: np.ndarray) -> np.ndarray:
    """Evaluate separable 1D Gaussian RBF basis in N (32 knots) and Z (18 knots).

    Input X has columns [Z, N]. Returns shape (n, 50).
    """
    z = np.asarray(X[:, 0:1], dtype=float)
    n = np.asarray(X[:, 1:2], dtype=float)
    fn = np.exp(-0.5 * ((n - KNOTS_N[None, :]) / 4.0) ** 2)
    fz = np.exp(-0.5 * ((z - KNOTS_Z[None, :]) / 5.0) ** 2)
    return np.concatenate([fn, fz], axis=1)


def _base_kernel_fn(kernel_type: str):
    if kernel_type == "rbf":
        return lambda r2, rq_alpha=None: jnp.exp(-0.5 * r2)
    if kernel_type == "matern12":
        return lambda r2, rq_alpha=None: jnp.exp(-jnp.sqrt(r2 + 1e-12))
    if kernel_type == "matern32":
        def m32(r2, rq_alpha=None):
            s = jnp.sqrt(3.0 * r2 + 1e-12)
            return (1.0 + s) * jnp.exp(-s)
        return m32
    if kernel_type == "matern52":
        def m52(r2, rq_alpha=None):
            s = jnp.sqrt(5.0 * r2 + 1e-12)
            return (1.0 + s + (5.0 / 3.0) * r2) * jnp.exp(-s)
        return m52
    if kernel_type == "rq":
        def rq(r2, rq_alpha=1.0):
            return jnp.power(1.0 + r2 / (2.0 * rq_alpha), -rq_alpha)
        return rq
    raise ValueError(
        f"Unsupported kernel_type '{kernel_type}'. "
        "Choose 'rbf', 'matern12', 'matern32', 'matern52', or 'rq'."
    )


@dataclass(frozen=True)
class ParamLayout:
    """Maps named physical parameters and blocks to exact indices in vector `p`."""

    names: tuple[str, ...]
    idx: dict[str, int]
    v_slice: slice | None
    h_slice: slice | None

    @property
    def n_params(self) -> int:
        return len(self.names)


def build_param_layout(
    *,
    kernel_type: str,
    anisotropic: bool,
    use_parity_kernel: bool,
    size_mode: str | None,
    varying_length_scale: bool,
    slope_change: bool,
) -> ParamLayout:
    names: list[str] = ["log_sf", "log_lN"]
    if anisotropic:
        names.append("log_lZ")
    if kernel_type == "rq":
        names.append("log_rq_alpha")
    if use_parity_kernel:
        names.extend(["log_spar", "log_lpar"])
    names.extend(["log_nug", "mean"])

    if size_mode in ("len", "both"):
        names.append("alpha_len")
    if size_mode in ("amp", "both"):
        names.append("alpha_amp")
        if use_parity_kernel:
            names.append("alpha_par")

    v_slice = None
    if varying_length_scale:
        start = len(names)
        names.extend([f"v_{i}" for i in range(N_BASIS)])
        v_slice = slice(start, len(names))

    h_slice = None
    if slope_change:
        start = len(names)
        names.extend(["log_h28", "log_h50", "log_h82", "log_h126", "log_hz", "log_hd"])
        h_slice = slice(start, len(names))

    idx = {name: i for i, name in enumerate(names)}
    return ParamLayout(names=tuple(names), idx=idx, v_slice=v_slice, h_slice=h_slice)


def _get_jitted_ops(
    *,
    kernel_type: str,
    anisotropic: bool,
    use_parity_kernel: bool,
    size_mode: str | None,
    varying_length_scale: bool,
    slope_change: bool,
):
    key = (kernel_type, anisotropic, use_parity_kernel, size_mode, varying_length_scale, slope_change)
    if key in _JIT_CACHE:
        return _JIT_CACHE[key]

    layout = build_param_layout(
        kernel_type=kernel_type,
        anisotropic=anisotropic,
        use_parity_kernel=use_parity_kernel,
        size_mode=size_mode,
        varying_length_scale=varying_length_scale,
        slope_change=slope_change,
    )
    idx = layout.idx
    k_base = _base_kernel_fn(kernel_type)
    has_nonstat_len = (size_mode in ("len", "both")) or varying_length_scale

    def kernel_matrix(p, X1, F1, X2, F2):
        Z1, N1 = X1[:, 0], X1[:, 1]
        Z2, N2 = X2[:, 0], X2[:, 1]
        dZ2 = (Z1[:, None] - Z2[None, :]) ** 2
        dN2 = (N1[:, None] - N2[None, :]) ** 2

        log_lN = p[idx["log_lN"]]
        log_lZ = p[idx["log_lZ"]] if anisotropic else log_lN

        # Log-mass-number centered at A = 100
        xA1 = jnp.log((Z1 + N1) / 100.0)
        xA2 = jnp.log((Z2 + N2) / 100.0)

        w1 = jnp.zeros_like(Z1)
        w2 = jnp.zeros_like(Z2)
        a1 = jnp.zeros_like(Z1)
        a2 = jnp.zeros_like(Z2)
        c1 = jnp.zeros_like(Z1)
        c2 = jnp.zeros_like(Z2)

        if size_mode in ("len", "both"):
            al = p[idx["alpha_len"]]
            w1 = w1 + al * xA1
            w2 = w2 + al * xA2

        if size_mode in ("amp", "both"):
            aa = p[idx["alpha_amp"]]
            a1 = a1 + aa * xA1
            a2 = a2 + aa * xA2
            if use_parity_kernel:
                ap = p[idx["alpha_par"]]
                c1 = c1 + ap * xA1
                c2 = c2 + ap * xA2

        if varying_length_scale:
            v_w = p[layout.v_slice]
            w1 = w1 + F1 @ v_w
            w2 = w2 + F2 @ v_w

        r2_base = dN2 / jnp.exp(2.0 * log_lN) + dZ2 / jnp.exp(2.0 * log_lZ)
        rq_alpha = jnp.exp(p[idx["log_rq_alpha"]]) if kernel_type == "rq" else 1.0

        if has_nonstat_len:
            # 2D Paciorek-Schervish exact PSD non-stationary transformation:
            # prefactor = (s1 * s2) / ((s1^2 + s2^2)/2), s = exp(w)
            q = 0.5 * (jnp.exp(2.0 * w1)[:, None] + jnp.exp(2.0 * w2)[None, :])
            pref = jnp.exp(w1[:, None] + w2[None, :]) / q
            K = pref * k_base(r2_base / q, rq_alpha)
        else:
            K = k_base(r2_base, rq_alpha)

        K = K * jnp.exp(2.0 * p[idx["log_sf"]] + a1[:, None] + a2[None, :])

        if use_parity_kernel:
            g1 = (jnp.round(Z1).astype(jnp.int32) % 2) * 2 + (jnp.round(N1).astype(jnp.int32) % 2)
            g2 = (jnp.round(Z2).astype(jnp.int32) % 2) * 2 + (jnp.round(N2).astype(jnp.int32) % 2)
            same_par = (g1[:, None] == g2[None, :]).astype(jnp.float64)
            r2_par = (dN2 + dZ2) / jnp.exp(2.0 * p[idx["log_lpar"]])
            K = K + same_par * jnp.exp(2.0 * p[idx["log_spar"]] + c1[:, None] + c2[None, :]) * k_base(r2_par, rq_alpha)

        if slope_change:
            hq = p[layout.h_slice]
            kz = jnp.exp(-0.5 * dZ2 / jnp.exp(2.0 * hq[4]))
            ld = jnp.exp(hq[5])
            for m_idx, m_val in enumerate(MAGIC_N):
                u1 = jnp.maximum(N1 - m_val, 0.0)
                u2 = jnp.maximum(N2 - m_val, 0.0)
                g1_m = u1 * jnp.exp(-u1 / ld)
                g2_m = u2 * jnp.exp(-u2 / ld)
                K = K + jnp.exp(2.0 * hq[m_idx]) * (g1_m[:, None] * g2_m[None, :]) * kz

        return K

    kj = jax.jit(kernel_matrix)
    gj = jax.jit(
        lambda p, X, F, W: jax.grad(lambda q: jnp.sum(W * kernel_matrix(q, X, F, X, F)))(p)
    )
    _JIT_CACHE[key] = (layout, kj, gj)
    return _JIT_CACHE[key]


class NonStationaryMassGP(BaseMassGP):
    """Exact 2D GP supporting stationary, size-scaling, varying-length, and slope-change kernels."""

    def __init__(
        self,
        *,
        name: str = "nonstationary_gp",
        kernel_type: str = "matern32",
        anisotropic: bool = True,
        use_parity_kernel: bool = True,
        size_mode: str | None = None,
        varying_length_scale: bool = False,
        slope_change: bool = False,
        maxiter: int = 500,
        ftol: float = 1e-9,
        gtol: float = 1e-6,
        warm_start_params: dict[str, float] | None = None,
    ) -> None:
        if size_mode not in (None, "amp", "len", "both"):
            raise ValueError(f"Invalid size_mode '{size_mode}'. Expected None, 'amp', 'len', or 'both'.")

        self.name = name
        self.kernel_type = kernel_type.lower()
        self.anisotropic = bool(anisotropic)
        self.use_parity_kernel = bool(use_parity_kernel)
        self.size_mode = size_mode
        self.varying_length_scale = bool(varying_length_scale)
        self.slope_change = bool(slope_change)
        self.maxiter = int(maxiter)
        self.ftol = float(ftol)
        self.gtol = float(gtol)
        self.warm_start_params = dict(warm_start_params) if warm_start_params else None

        self.layout, self._kj, self._gj = _get_jitted_ops(
            kernel_type=self.kernel_type,
            anisotropic=self.anisotropic,
            use_parity_kernel=self.use_parity_kernel,
            size_mode=self.size_mode,
            varying_length_scale=self.varying_length_scale,
            slope_change=self.slope_change,
        )

        # Fitted state
        self.params_: np.ndarray | None = None
        self._X_train: np.ndarray | None = None
        self._F_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._L_chol: np.ndarray | None = None
        self._alpha_vec: np.ndarray | None = None
        self._opt_info: dict[str, Any] = {}

    def _prior_mean_sd(self, y_std: float) -> tuple[np.ndarray, np.ndarray]:
        """Weakly informative Gaussian priors on log-hyperparameters (for MAP stability)."""
        mu_map: dict[str, float] = {
            "log_sf": float(np.log(max(y_std, 0.05))),
            "log_lN": float(np.log(5.0)),
            "log_lZ": float(np.log(3.0)),
            "log_rq_alpha": float(np.log(2.0)),
            "log_spar": float(np.log(0.2)),
            "log_lpar": float(np.log(5.0)),
            "log_nug": float(np.log(0.05)),
            "mean": 0.0,
            "alpha_len": 0.0,
            "alpha_amp": 0.0,
            "alpha_par": 0.0,
            "log_h28": float(np.log(0.3)),
            "log_h50": float(np.log(0.3)),
            "log_h82": float(np.log(0.3)),
            "log_h126": float(np.log(0.3)),
            "log_hz": float(np.log(8.0)),
            "log_hd": float(np.log(8.0)),
        }
        sd_map: dict[str, float] = {
            "log_sf": 2.0,
            "log_lN": 2.0,
            "log_lZ": 2.0,
            "log_rq_alpha": 1.5,
            "log_spar": 2.0,
            "log_lpar": 2.0,
            "log_nug": 2.0,
            "mean": 5.0,
            "alpha_len": 1.0,
            "alpha_amp": 1.0,
            "alpha_par": 1.0,
            "log_h28": 1.0,
            "log_h50": 1.0,
            "log_h82": 1.0,
            "log_h126": 1.0,
            "log_hz": 1.0,
            "log_hd": 1.0,
        }

        mu = np.zeros(self.layout.n_params, dtype=float)
        sd = np.ones(self.layout.n_params, dtype=float)
        for i, name in enumerate(self.layout.names):
            if name.startswith("v_"):
                mu[i] = 0.0
                sd[i] = 0.5
            else:
                mu[i] = mu_map[name]
                sd[i] = sd_map[name]
        return mu, sd

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_err: np.ndarray | None = None,
    ) -> "NonStationaryMassGP":
        X = np.asarray(X_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)
        err2 = (
            np.asarray(y_err, dtype=np.float64) ** 2 + 1e-10
            if y_err is not None
            else np.full(len(y), 1e-10, dtype=np.float64)
        )
        F = local_basis_features(X)
        n = len(y)

        mu_pr, sd_pr = self._prior_mean_sd(float(np.std(y)))
        p0 = mu_pr.copy()
        if self.warm_start_params:
            for pname, pval in self.warm_start_params.items():
                if pname in self.layout.idx:
                    p0[self.layout.idx[pname]] = float(pval)

        idx_nug = self.layout.idx["log_nug"]
        idx_mean = self.layout.idx["mean"]
        diag_ix = np.diag_indices(n)

        # Conservative box bounds prevent numerical overflow in exp(2*p)
        bounds = []
        for pname in self.layout.names:
            if pname == "mean":
                bounds.append((-20.0, 20.0))
            elif pname.startswith("alpha_"):
                bounds.append((-4.0, 4.0))
            elif pname.startswith("v_"):
                bounds.append((-3.0, 3.0))
            elif pname == "log_rq_alpha":
                bounds.append((-3.0, 5.0))
            elif pname == "log_nug":
                bounds.append((np.log(1e-4), np.log(5.0)))
            elif pname in ("log_lN", "log_lZ", "log_lpar", "log_hz", "log_hd"):
                bounds.append((np.log(0.25), np.log(80.0)))
            else:
                bounds.append((np.log(1e-4), np.log(50.0)))

        def nll_and_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
            nug = float(np.exp(2.0 * p[idx_nug]))
            K = np.array(self._kj(p, X, F, X, F), dtype=np.float64, copy=True)
            K[diag_ix] += err2 + nug

            L, info = lapack.dpotrf(K, lower=1, overwrite_a=1)
            if info != 0:
                return 1e12, np.zeros_like(p)

            r = y - p[idx_mean]
            alpha, _ = lapack.dpotrs(L, r, lower=1)
            logdet = float(np.sum(np.log(np.diag(L))))
            z_pr = (p - mu_pr) / sd_pr
            val = (
                0.5 * float(r @ alpha)
                + logdet
                + 0.5 * n * np.log(2.0 * np.pi)
                + 0.5 * float(z_pr @ z_pr)
            )

            K_inv, info_inv = lapack.dpotri(L, lower=1, overwrite_c=0)
            if info_inv != 0:
                return 1e12, np.zeros_like(p)
            K_inv = np.tril(K_inv)
            K_inv = K_inv + np.tril(K_inv, -1).T

            W = 0.5 * (K_inv - np.outer(alpha, alpha))
            g = np.array(self._gj(p, X, F, W), dtype=np.float64, copy=True)
            g[idx_nug] += 2.0 * nug * float(np.trace(W))
            g[idx_mean] -= float(np.sum(alpha))
            g += z_pr / sd_pr
            return float(val), g

        t0 = time.perf_counter()
        res = minimize(
            nll_and_grad,
            p0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.maxiter, "ftol": self.ftol, "gtol": self.gtol},
        )
        fit_time = time.perf_counter() - t0

        self.params_ = np.asarray(res.x, dtype=np.float64)
        self._X_train = X
        self._F_train = F
        self._y_train = y

        # Cache final Cholesky & alpha vector for fast predictions
        nug = float(np.exp(2.0 * self.params_[idx_nug]))
        K_fin = np.array(self._kj(self.params_, X, F, X, F), dtype=np.float64, copy=True)
        K_fin[diag_ix] += err2 + nug
        L_fin, info = lapack.dpotrf(K_fin, lower=1, overwrite_a=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"Final Cholesky factorization failed for {self.name} (info={info}).")
        self._L_chol = L_fin
        r_fin = y - self.params_[idx_mean]
        self._alpha_vec, _ = lapack.dpotrs(L_fin, r_fin, lower=1)

        # Compute pure log marginal likelihood (without prior penalty) for reporting
        pure_lml = -(
            0.5 * float(r_fin @ self._alpha_vec)
            + float(np.sum(np.log(np.diag(L_fin))))
            + 0.5 * n * np.log(2.0 * np.pi)
        )

        self._opt_info = {
            "converged": bool(res.success),
            "status_msg": str(res.message),
            "n_iter": int(res.nit),
            "n_fev": int(res.nfev),
            "penalized_nll": float(res.fun),
            "log_marginal_likelihood": float(pure_lml),
            "grad_inf_norm": float(np.max(np.abs(res.jac))) if res.jac is not None else float("nan"),
            "fit_time_sec": float(fit_time),
        }
        return self

    def predict(
        self,
        X_test: np.ndarray,
        *,
        return_cov: bool = False,
    ) -> GPPrediction:
        if self.params_ is None or self._L_chol is None or self._X_train is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        X_star = np.asarray(X_test, dtype=np.float64)
        F_star = local_basis_features(X_star)
        idx_nug = self.layout.idx["log_nug"]
        idx_mean = self.layout.idx["mean"]
        nug = float(np.exp(2.0 * self.params_[idx_nug]))

        Ks = np.array(
            self._kj(self.params_, X_star, F_star, self._X_train, self._F_train),
            dtype=np.float64,
        )
        mean = self.params_[idx_mean] + Ks @ self._alpha_vec

        V, _ = lapack.dpotrs(self._L_chol, Ks.T, lower=1)
        Kss = np.array(
            self._kj(self.params_, X_star, F_star, X_star, F_star),
            dtype=np.float64,
            copy=True,
        )
        cov = Kss - Ks @ V
        cov = 0.5 * (cov + cov.T)
        cov[np.diag_indices(len(X_star))] += nug
        std = np.sqrt(np.maximum(np.diag(cov), 1e-18))

        return GPPrediction(mean=mean, std=std, cov=cov if return_cov else None)

    def raw_param_dict(self) -> dict[str, float]:
        """Return raw optimization parameter dictionary (for warm-starting child models)."""
        if self.params_ is None:
            raise RuntimeError("Model must be fitted first.")
        return {name: float(self.params_[i]) for i, name in enumerate(self.layout.names)}

    def hyperparameters(self) -> dict[str, float | str | bool | None]:
        if self.params_ is None:
            raise RuntimeError("Model must be fitted before inspecting hyperparameters.")

        p = self.params_
        idx = self.layout.idx
        ell_n = float(np.exp(p[idx["log_lN"]]))
        ell_z = float(np.exp(p[idx["log_lZ"]])) if self.anisotropic else ell_n

        out: dict[str, float | str | bool | None] = {
            "model_name": self.name,
            "kernel_type": self.kernel_type,
            "anisotropic": self.anisotropic,
            "use_parity_kernel": self.use_parity_kernel,
            "size_mode": self.size_mode or "none",
            "varying_length_scale": self.varying_length_scale,
            "slope_change": self.slope_change,
            "n_params": int(self.layout.n_params),
            "sigma_f_mev": float(np.exp(p[idx["log_sf"]])),
            "ell_Z": ell_z,
            "ell_N": ell_n,
            "anisotropy_ratio_N_over_Z": ell_n / ell_z if ell_z > 0 else float("nan"),
            "sigma_n_mev": float(np.exp(p[idx["log_nug"]])),
            "y_mean_mev": float(p[idx["mean"]]),
        }
        if "log_rq_alpha" in idx:
            out["rq_alpha"] = float(np.exp(p[idx["log_rq_alpha"]]))
        if self.use_parity_kernel:
            out["sigma_par_mev"] = float(np.exp(p[idx["log_spar"]]))
            out["ell_par"] = float(np.exp(p[idx["log_lpar"]]))
        if "alpha_len" in idx:
            out["alpha_len"] = float(p[idx["alpha_len"]])
        if "alpha_amp" in idx:
            out["alpha_amp"] = float(p[idx["alpha_amp"]])
        if "alpha_par" in idx:
            out["alpha_par"] = float(p[idx["alpha_par"]])
        if self.layout.v_slice is not None:
            vw = p[self.layout.v_slice]
            out["v_weights_rms"] = float(np.sqrt(np.mean(vw**2)))
        if self.layout.h_slice is not None:
            hq = p[self.layout.h_slice]
            out["h28_mev"] = float(np.exp(hq[0]))
            out["h50_mev"] = float(np.exp(hq[1]))
            out["h82_mev"] = float(np.exp(hq[2]))
            out["h126_mev"] = float(np.exp(hq[3]))
            out["h_ell_Z"] = float(np.exp(hq[4]))
            out["h_decay_N"] = float(np.exp(hq[5]))

        out.update(self._opt_info)
        return out


EXP03_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "S_iso": dict(anisotropic=False, size_mode=None, varying_length_scale=False, slope_change=False),
    "S_aniso": dict(anisotropic=True, size_mode=None, varying_length_scale=False, slope_change=False),
    "A_amp": dict(anisotropic=True, size_mode="amp", varying_length_scale=False, slope_change=False),
    "A_len": dict(anisotropic=True, size_mode="len", varying_length_scale=False, slope_change=False),
    "A_both": dict(anisotropic=True, size_mode="both", varying_length_scale=False, slope_change=False),
    "V": dict(anisotropic=True, size_mode=None, varying_length_scale=True, slope_change=False),
    "AV": dict(anisotropic=True, size_mode="both", varying_length_scale=True, slope_change=False),
    "H": dict(anisotropic=True, size_mode=None, varying_length_scale=False, slope_change=True),
    "AH": dict(anisotropic=True, size_mode="both", varying_length_scale=False, slope_change=True),
}


def make_exp03_model(
    preset: str,
    *,
    kernel_type: str = "matern32",
    use_parity_kernel: bool = True,
    maxiter: int = 500,
    warm_start_params: dict[str, float] | None = None,
) -> NonStationaryMassGP:
    """Instantiate one of the canonical Experiment 03 GP presets."""
    if preset not in EXP03_MODEL_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(EXP03_MODEL_PRESETS)}")
    cfg = EXP03_MODEL_PRESETS[preset]
    return NonStationaryMassGP(
        name=preset,
        kernel_type=kernel_type,
        use_parity_kernel=use_parity_kernel,
        maxiter=maxiter,
        warm_start_params=warm_start_params,
        **cfg,
    )
