"""Analytical Liquid Drop Model (SEMF / Bethe-Weizsacker) baseline.

All energies are in MeV, following the positive binding-energy convention:
    B(Z, N) = a_V * A - a_S * A^(2/3) - a_C * Z(Z-1) / A^(1/3)
              - a_A * (N - Z)^2 / A + delta(Z, N) * a_P / A^(1/2)
where delta = +1 (even-even), 0 (odd-A), -1 (odd-odd).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SEMFParams:
    a_v: float = 15.75
    a_s: float = 17.80
    a_c: float = 0.711
    a_a: float = 23.70
    a_p: float = 11.18


def semf_design_matrix(z: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Construct the 5-column Bethe-Weizsacker design matrix for (Z, N)."""
    z = np.asarray(z, dtype=float)
    n = np.asarray(n, dtype=float)
    a = z + n

    # Pairing sign: +1 for even-even, -1 for odd-odd, 0 for odd-A
    z_even = (z.astype(int) % 2 == 0)
    n_even = (n.astype(int) % 2 == 0)
    delta = np.where(z_even & n_even, 1.0, np.where((~z_even) & (~n_even), -1.0, 0.0))

    return np.column_stack(
        [
            a,
            -np.power(a, 2.0 / 3.0),
            -z * (z - 1.0) / np.power(a, 1.0 / 3.0),
            -((n - z) ** 2) / a,
            delta / np.sqrt(a),
        ]
    )


def fit_semf(df_train: pd.DataFrame) -> SEMFParams:
    """Fit 5-parameter SEMF via ordinary least squares strictly on `df_train`."""
    x = semf_design_matrix(df_train["Z"].to_numpy(), df_train["N"].to_numpy())
    y = df_train["B_exp"].to_numpy(dtype=float)
    coeffs, *_ = np.linalg.lstsq(x, y, rcond=None)
    return SEMFParams(*(float(c) for c in coeffs))


def predict_semf(z: np.ndarray, n: np.ndarray, params: SEMFParams) -> np.ndarray:
    """Predict total binding energy B_th (MeV) using SEMF parameters."""
    x = semf_design_matrix(z, n)
    w = np.array([params.a_v, params.a_s, params.a_c, params.a_a, params.a_p], dtype=float)
    return x @ w


def build_ldm_table(
    ame_df: pd.DataFrame,
    fit_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, SEMFParams]:
    """Return a standardized LDM/SEMF theory table evaluated on `ame_df`'s (Z, N)."""
    params = fit_semf(fit_df if fit_df is not None else ame_df)
    out = ame_df[["Z", "N", "A"]].drop_duplicates().copy()
    out["B_th"] = predict_semf(out["Z"].to_numpy(), out["N"].to_numpy(), params)
    out["beta2"] = np.nan
    return out.reset_index(drop=True), params
