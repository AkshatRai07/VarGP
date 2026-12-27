"""Stationary Gaussian Process models (isotropic vs. anisotropic in Z and N)."""

from __future__ import annotations

import time
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel

from src.models.base import BaseMassGP, GPPrediction


class StationaryMassGP(BaseMassGP):
    """2D stationary GP on (Z, N) with either shared l or separate (l_Z, l_N).

    Kernel form:
        k(x, x') = sigma_f^2 * k_base(x, x'; l) + sigma_n^2 * delta(x, x')
    Known experimental variance `y_err**2` is passed through `alpha`.
    """

    def __init__(
        self,
        kernel_type: str = "rbf",
        *,
        anisotropic: bool = False,
        length_scale_init: float | tuple[float, float] = 3.0,
        length_scale_bounds: tuple[float, float] = (0.2, 50.0),
        sigma_f_init: float | None = None,
        noise_init: float | None = None,
        noise_bounds: tuple[float, float] = (1e-5, 10.0),
        n_restarts_optimizer: int = 0,
        center_y: bool = True,
        random_state: int = 42,
    ) -> None:
        self.kernel_type = kernel_type.lower()
        self.anisotropic = anisotropic
        self.length_scale_init = length_scale_init
        self.length_scale_bounds = length_scale_bounds
        self.sigma_f_init = sigma_f_init
        self.noise_init = noise_init
        self.noise_bounds = noise_bounds
        self.n_restarts_optimizer = n_restarts_optimizer
        self.center_y = center_y
        self.random_state = random_state

        mode = "anisotropic" if anisotropic else "isotropic"
        self.name = f"{self.kernel_type}_{mode}"

        self._gpr: GaussianProcessRegressor | None = None
        self._y_mean: float = 0.0
        self._fit_time_sec: float = 0.0

    def _build_kernel(self):
        if self.anisotropic:
            if isinstance(self.length_scale_init, (tuple, list)):
                ls_init = list(self.length_scale_init)
            else:
                ls_init = [float(self.length_scale_init), float(self.length_scale_init)]
            ls_bounds = [self.length_scale_bounds, self.length_scale_bounds]
        else:
            ls_init = float(
                self.length_scale_init[0]
                if isinstance(self.length_scale_init, (tuple, list))
                else self.length_scale_init
            )
            ls_bounds = self.length_scale_bounds

        if self.kernel_type == "rbf":
            base = RBF(length_scale=ls_init, length_scale_bounds=ls_bounds)
        elif self.kernel_type == "matern32":
            base = Matern(length_scale=ls_init, length_scale_bounds=ls_bounds, nu=1.5)
        elif self.kernel_type == "matern52":
            base = Matern(length_scale=ls_init, length_scale_bounds=ls_bounds, nu=2.5)
        else:
            raise ValueError(f"Unsupported kernel_type '{self.kernel_type}'.")

        amp = ConstantKernel(constant_value=1.0, constant_value_bounds=(1e-4, 1e3))
        white = WhiteKernel(noise_level=0.04, noise_level_bounds=self.noise_bounds)
        return amp * base + white

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_err: np.ndarray | None = None,
    ) -> "StationaryMassGP":
        X = np.asarray(X_train, dtype=float)
        y = np.asarray(y_train, dtype=float)

        self._y_mean = float(np.mean(y)) if self.center_y else 0.0
        y_centered = y - self._y_mean

        if y_err is not None:
            alpha = np.asarray(y_err, dtype=float) ** 2 + 1e-8
        else:
            alpha = 1e-8

        # Scale initial signal variance and noise to match target spread (or use warm start)
        y_var = max(float(np.var(y_centered)), 1e-3)
        sf_var = (self.sigma_f_init ** 2) if self.sigma_f_init is not None else y_var
        sn_var = (
            self.noise_init
            if self.noise_init is not None
            else min(max(0.1 * y_var, self.noise_bounds[0] * 10), self.noise_bounds[1] * 0.5)
        )
        sf_var = float(np.clip(sf_var, 1e-3, 9e2))
        sn_var = float(np.clip(sn_var, self.noise_bounds[0] * 2, self.noise_bounds[1] * 0.5))

        kernel = self._build_kernel()
        kernel.set_params(
            k1__k1__constant_value=sf_var,
            k2__noise_level=sn_var,
        )

        self._gpr = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            optimizer="fmin_l_bfgs_b",
            n_restarts_optimizer=self.n_restarts_optimizer,
            normalize_y=False,
            random_state=self.random_state,
        )

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            self._gpr.fit(X, y_centered)
        self._fit_time_sec = time.perf_counter() - t0
        return self

    def predict(
        self,
        X_test: np.ndarray,
        *,
        return_cov: bool = False,
    ) -> GPPrediction:
        if self._gpr is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X = np.asarray(X_test, dtype=float)
        if return_cov:
            mean, cov = self._gpr.predict(X, return_cov=True)
            std = np.sqrt(np.maximum(np.diag(cov), 0.0))
            return GPPrediction(mean=mean + self._y_mean, std=std, cov=cov)

        mean, std = self._gpr.predict(X, return_std=True)
        return GPPrediction(mean=mean + self._y_mean, std=std, cov=None)

    def hyperparameters(self) -> dict[str, float | str | None]:
        if self._gpr is None:
            raise RuntimeError("Model must be fitted before inspecting hyperparameters.")

        k = self._gpr.kernel_
        sigma_f = float(np.sqrt(k.k1.k1.constant_value))
        sigma_n = float(np.sqrt(k.k2.noise_level))
        ls = k.k1.k2.length_scale

        if np.ndim(ls) == 0:
            ell_z = float(ls)
            ell_n = float(ls)
        else:
            ell_z = float(ls[0])
            ell_n = float(ls[1])

        return {
            "model_name": self.name,
            "kernel_type": self.kernel_type,
            "anisotropic": bool(self.anisotropic),
            "y_mean_mev": self._y_mean,
            "ell_Z": ell_z,
            "ell_N": ell_n,
            "anisotropy_ratio_N_over_Z": ell_n / ell_z if ell_z > 0 else float("nan"),
            "sigma_f_mev": sigma_f,
            "sigma_n_mev": sigma_n,
            "log_marginal_likelihood": float(self._gpr.log_marginal_likelihood_value_),
            "fit_time_sec": float(self._fit_time_sec),
        }
