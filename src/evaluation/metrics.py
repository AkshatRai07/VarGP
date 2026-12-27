"""Accuracy and uncertainty-calibration metrics for nuclear mass GPs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def total_predictive_std(y_std: np.ndarray, y_err: np.ndarray | None = None) -> np.ndarray:
    """Combine GP predictive std with known experimental uncertainty in quadrature."""
    std = np.asarray(y_std, dtype=float)
    if y_err is None:
        return np.maximum(std, 1e-12)
    err = np.asarray(y_err, dtype=float)
    return np.sqrt(np.maximum(std**2 + err**2, 1e-24))


def calibration_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    y_err: np.ndarray | None = None,
    levels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute empirical coverage across nominal central confidence levels."""
    if levels is None:
        levels = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.6827, 0.8, 0.9, 0.95, 0.99])
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tot_std = total_predictive_std(y_std, y_err)
    abs_z = np.abs((y_true - y_pred) / tot_std)

    z_thresh = norm.ppf(0.5 + 0.5 * levels)
    observed = np.array([float(np.mean(abs_z <= zt)) for zt in z_thresh], dtype=float)
    return levels, observed


def _core_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tot_std: np.ndarray,
) -> dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "rmse_mev": float("nan"),
            "rmse_kev": float("nan"),
            "mae_mev": float("nan"),
            "bias_mev": float("nan"),
            "nlpd": float("nan"),
            "mean_std_mev": float("nan"),
            "median_std_mev": float("nan"),
            "reduced_chi2": float("nan"),
            "cov_68": float("nan"),
            "cov_95": float("nan"),
            "mace": float("nan"),
        }

    err = y_true - y_pred
    z = err / tot_std
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    nlpd = float(np.mean(0.5 * np.log(2.0 * np.pi * tot_std**2) + 0.5 * z**2))
    reduced_chi2 = float(np.mean(z**2))
    cov_68 = float(np.mean(np.abs(z) <= 1.0))
    cov_95 = float(np.mean(np.abs(z) <= norm.ppf(0.975)))

    levels, obs = calibration_curve(y_true, y_pred, tot_std, y_err=None)
    mace = float(np.mean(np.abs(obs - levels)))

    return {
        "n": int(n),
        "rmse_mev": rmse,
        "rmse_kev": rmse * 1000.0,
        "mae_mev": mae,
        "bias_mev": bias,
        "nlpd": nlpd,
        "mean_std_mev": float(np.mean(tot_std)),
        "median_std_mev": float(np.median(tot_std)),
        "reduced_chi2": reduced_chi2,
        "cov_68": cov_68,
        "cov_95": cov_95,
        "mace": mace,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    *,
    y_err: np.ndarray | None = None,
    region_series: pd.Series | None = None,
) -> dict[str, float]:
    """Compute overall and regional (near_magic vs. mid_shell) accuracy and UQ metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tot_std = total_predictive_std(y_std, y_err)

    metrics = _core_metrics(y_true, y_pred, tot_std)

    # Also compute bare (zero-GP-correction) RMSE for immediate gain reference
    bare_rmse = float(np.sqrt(np.mean(y_true**2))) if len(y_true) > 0 else float("nan")
    metrics["bare_rmse_kev"] = bare_rmse * 1000.0

    if region_series is not None:
        regions = region_series.to_numpy()
        for reg in ("near_magic", "mid_shell"):
            mask = regions == reg
            sub = _core_metrics(y_true[mask], y_pred[mask], tot_std[mask])
            for k in ("n", "rmse_kev", "nlpd", "mean_std_mev", "reduced_chi2", "cov_68", "cov_95", "mace"):
                metrics[f"{reg}_{k}"] = sub[k]

    return metrics
