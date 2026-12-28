"""Accuracy, proper-scoring (CRPS/NLPD), calibration, and chain-block bootstrap metrics."""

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


def gaussian_crps(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tot_std: np.ndarray,
) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score (CRPS) for Gaussian N(y_pred, tot_std^2).

    Strictly proper scoring rule rewarding both accuracy and calibrated sharpness (lower is better).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    s = np.maximum(np.asarray(tot_std, dtype=float), 1e-12)
    z = (y_true - y_pred) / s
    return s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def gaussian_nlpd(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tot_std: np.ndarray,
) -> np.ndarray:
    """Pointwise Negative Log Predictive Density (nats) for Gaussian N(y_pred, tot_std^2)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    s = np.maximum(np.asarray(tot_std, dtype=float), 1e-12)
    z = (y_true - y_pred) / s
    return 0.5 * np.log(2.0 * np.pi * s**2) + 0.5 * z**2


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
            "crps_mev": float("nan"),
            "nlpd": float("nan"),
            "mean_std_mev": float("nan"),
            "median_std_mev": float("nan"),
            "reduced_chi2": float("nan"),
            "zrms": float("nan"),
            "cov_68": float("nan"),
            "cov_95": float("nan"),
            "mace": float("nan"),
        }

    err = y_true - y_pred
    z = err / tot_std
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    crps = float(np.mean(gaussian_crps(y_true, y_pred, tot_std)))
    nlpd = float(np.mean(gaussian_nlpd(y_true, y_pred, tot_std)))
    reduced_chi2 = float(np.mean(z**2))
    zrms = float(np.sqrt(reduced_chi2))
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
        "crps_mev": crps,
        "nlpd": nlpd,
        "mean_std_mev": float(np.mean(tot_std)),
        "median_std_mev": float(np.median(tot_std)),
        "reduced_chi2": reduced_chi2,
        "zrms": zrms,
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
    size_series: pd.Series | None = None,
    past_magic_series: pd.Series | None = None,
) -> dict[str, float]:
    """Compute overall, magic-region, and nuclear-size-bin accuracy and UQ metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tot_std = total_predictive_std(y_std, y_err)

    metrics = _core_metrics(y_true, y_pred, tot_std)

    bare_rmse = float(np.sqrt(np.mean(y_true**2))) if len(y_true) > 0 else float("nan")
    metrics["bare_rmse_kev"] = bare_rmse * 1000.0

    stat_keys = ("n", "rmse_kev", "crps_mev", "nlpd", "mean_std_mev", "reduced_chi2", "zrms", "cov_68", "cov_95", "mace")

    if region_series is not None:
        regions = region_series.to_numpy()
        for reg in ("near_magic", "mid_shell"):
            mask = regions == reg
            sub = _core_metrics(y_true[mask], y_pred[mask], tot_std[mask])
            for k in stat_keys:
                metrics[f"{reg}_{k}"] = sub[k]

    if size_series is not None:
        sizes = size_series.to_numpy()
        for sb in ("light", "medium", "heavy"):
            mask = sizes == sb
            sub = _core_metrics(y_true[mask], y_pred[mask], tot_std[mask])
            for k in stat_keys:
                metrics[f"size_{sb}_{k}"] = sub[k]

    if past_magic_series is not None:
        pms = past_magic_series.to_numpy()
        for pm in ("past_N28", "past_N50_82_126"):
            mask = pms == pm
            sub = _core_metrics(y_true[mask], y_pred[mask], tot_std[mask])
            for k in stat_keys:
                metrics[f"{pm}_{k}"] = sub[k]

    return metrics


def chain_block_bootstrap_comparison(
    z_chains: np.ndarray,
    crps_a: np.ndarray,
    crps_b: np.ndarray,
    nlpd_a: np.ndarray,
    nlpd_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Chain-block bootstrap comparing Model A vs baseline Model B.

    Resamples whole isotopic chains (unique Z values) to preserve along-chain
    autocorrelation. Negative CRPS % change and negative NLPD diff mean A beats B.
    """
    z_chains = np.asarray(z_chains)
    unique_z = np.unique(z_chains)
    n_chains = len(unique_z)
    if n_chains < 2:
        nan = float("nan")
        return {
            "n_chains": int(n_chains),
            "crps_pct": nan,
            "crps_pct_lo": nan,
            "crps_pct_hi": nan,
            "nlpd_diff": nan,
            "nlpd_diff_lo": nan,
            "nlpd_diff_hi": nan,
        }

    # Aggregate sums and counts per chain for O(n_chains * n_boot) vectorized resampling
    counts = np.zeros(n_chains, dtype=float)
    sa_c = np.zeros(n_chains, dtype=float)
    sb_c = np.zeros(n_chains, dtype=float)
    sa_n = np.zeros(n_chains, dtype=float)
    sb_n = np.zeros(n_chains, dtype=float)

    for idx, z_val in enumerate(unique_z):
        m = z_chains == z_val
        counts[idx] = float(np.sum(m))
        sa_c[idx] = float(np.sum(crps_a[m]))
        sb_c[idx] = float(np.sum(crps_b[m]))
        sa_n[idx] = float(np.sum(nlpd_a[m]))
        sb_n[idx] = float(np.sum(nlpd_b[m]))

    point_crps_pct = 100.0 * (np.sum(sa_c) - np.sum(sb_c)) / max(np.sum(sb_c), 1e-12)
    point_nlpd_diff = (np.sum(sa_n) - np.sum(sb_n)) / max(np.sum(counts), 1.0)

    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_chains, size=(n_boot, n_chains))
    w_tot = np.sum(counts[draw], axis=1)
    boot_sa_c = np.sum(sa_c[draw], axis=1)
    boot_sb_c = np.sum(sb_c[draw], axis=1)
    boot_sa_n = np.sum(sa_n[draw], axis=1)
    boot_sb_n = np.sum(sb_n[draw], axis=1)

    boot_crps_pct = 100.0 * (boot_sa_c - boot_sb_c) / np.maximum(boot_sb_c, 1e-12)
    boot_nlpd_diff = (boot_sa_n - boot_sb_n) / np.maximum(w_tot, 1.0)

    return {
        "n_chains": int(n_chains),
        "crps_pct": float(point_crps_pct),
        "crps_pct_lo": float(np.percentile(boot_crps_pct, 2.5)),
        "crps_pct_hi": float(np.percentile(boot_crps_pct, 97.5)),
        "nlpd_diff": float(point_nlpd_diff),
        "nlpd_diff_lo": float(np.percentile(boot_nlpd_diff, 2.5)),
        "nlpd_diff_hi": float(np.percentile(boot_nlpd_diff, 97.5)),
    }
