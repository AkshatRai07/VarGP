#!/usr/bin/env python3
"""Stage 3 of Experiment 04: Fast analyzer, tables & publication figures (<10s).

Produces all 6 deliverables of Experiment 04 (mirroring Kar et al. arXiv:2608.25624):
  1. 9-region structural breakdown (from exp03/core/ cache; zero refitting)
  2. Extrapolation-distance calibration & width for d_beyond = 1..4 (from exp03/core/)
  3. Standardized |z| tail distributions & empirical tau = Q95(|z|)/1.96 by A-bin
  4. Deformation-rate outlier check: |z| and P(|z|>2) vs theory's own |Δβ2/ΔN|
  5. Interleaved Leave-Chain-Out (LCO) summary & 10,000-replicate bootstrap CIs (Stage 1)
  6. Iconic 5-chain S2n & mass residual plots: Ca, Sr, Sn, Dy, Pb (Stage 2)
  7. Protocol-aware literature comparison table (Kar et al. Table 4 analog)

Works gracefully even before Stages 1 & 2 are run (builds items 1, 2, 3, 4, 7
immediately from exp03/core/ cache, then adds 5 & 6 once Stages 1 & 2 finish).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_vargp")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import halfnorm, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_theory_model, theory_model_available
from src.data.splits import NINE_REGIONS, assign_nine_region
from src.evaluation.metrics import (
    chain_block_bootstrap_comparison,
    evaluate_predictions,
    gaussian_crps,
    gaussian_nlpd,
    total_predictive_std,
)

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
EXP03_CORE_DIR = PROJECT_ROOT / "results" / "exp03_nonstationary_ablations" / "core"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp04_regional_chains_appendix"
LCO_DIR = RESULTS_DIR / "lco"
CHAINS_DIR = RESULTS_DIR / "chain_slices"
FIG_DIR = RESULTS_DIR / "figures"

REGION_NAMES = [r[0] for r in NINE_REGIONS]


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)


def _extract_arrays(df: pd.DataFrame, obs: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if obs == "s2n":
        yt = df["S2n_true"].to_numpy(dtype=float)
        yp = df["S2n_pred"].to_numpy(dtype=float)
        ys = df["S2n_gp_std"].to_numpy(dtype=float)
        ye = df["S2n_exp_unc"].to_numpy(dtype=float)
    else:
        yt = df["residual"].to_numpy(dtype=float)
        yp = df["pred_mean"].to_numpy(dtype=float)
        ys = df["pred_std"].to_numpy(dtype=float)
        ye = df["B_exp_unc"].to_numpy(dtype=float)
    return yt, yp, ys, ye


def load_cached_runs(cache_dir: Path, split_filter: str) -> dict[tuple[str, str], dict[str, pd.DataFrame]]:
    """Aggregate per-fold CSVs in `cache_dir` into `(theory, preset) -> {'mass', 's2n'}`."""
    grouped: dict[tuple[str, str], dict[str, list[pd.DataFrame]]] = {}
    if not cache_dir.exists():
        return {}

    for meta_p in sorted(cache_dir.glob("*_meta.json")):
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("split") != split_filter:
            continue
        prefix = meta_p.name[: -len("_meta.json")]
        mp = cache_dir / f"{prefix}_mass.csv"
        sp = cache_dir / f"{prefix}_s2n.csv"
        if not (mp.exists() and sp.exists()):
            continue
        key = (meta["theory"], meta["preset"])
        entry = grouped.setdefault(key, {"mass": [], "s2n": []})
        entry["mass"].append(pd.read_csv(mp))
        entry["s2n"].append(pd.read_csv(sp))

    out: dict[tuple[str, str], dict[str, pd.DataFrame]] = {}
    for key, parts in grouped.items():
        m_df = pd.concat(parts["mass"], ignore_index=True).drop_duplicates(["fold", "Z", "N"], keep="last")
        s_df = pd.concat(parts["s2n"], ignore_index=True).drop_duplicates(["fold", "Z", "N"], keep="last")
        m_df["nine_region"] = assign_nine_region(m_df["Z"])
        s_df["nine_region"] = assign_nine_region(s_df["Z"])
        out[key] = {"mass": m_df, "s2n": s_df}
    return out


# ---------------------------------------------------------------------------
# 1. Nine-region structural breakdown
# ---------------------------------------------------------------------------
def compute_nine_regions(
    runs: dict[tuple[str, str], dict[str, pd.DataFrame]],
    theories: list[str],
    presets: list[str],
    obs: str,
) -> pd.DataFrame:
    rows = []
    for theory in theories:
        for preset in presets:
            if (theory, preset) not in runs:
                continue
            df = runs[(theory, preset)][obs]
            for rname in REGION_NAMES:
                sub = df[df["nine_region"] == rname]
                if sub.empty:
                    continue
                yt, yp, ys, ye = _extract_arrays(sub, obs)
                sc = evaluate_predictions(yt, yp, ys, y_err=ye)
                # Bare theory RMSE for improvement factor (Kar et al. Fig. 3)
                if obs == "s2n":
                    bare_err = sub["S2n_true"].to_numpy(float) - sub["S2n_th"].to_numpy(float)
                else:
                    bare_err = yt
                bare_rmse_kev = float(np.sqrt(np.mean(bare_err**2))) * 1000.0
                rows.append(
                    {
                        "theory": theory,
                        "preset": preset,
                        "nine_region": rname,
                        "n": sc["n"],
                        "bare_rmse_kev": bare_rmse_kev,
                        "rmse_kev": sc["rmse_kev"],
                        "imp_factor": bare_rmse_kev / max(sc["rmse_kev"], 1e-9),
                        "crps_kev": sc["crps_mev"] * 1000.0,
                        "nlpd": sc["nlpd"],
                        "mean_std_kev": sc["mean_std_mev"] * 1000.0,
                        "cov_68": sc["cov_68"],
                        "cov_95": sc["cov_95"],
                        "zrms": sc["zrms"],
                    }
                )
    return pd.DataFrame(rows)


def plot_nine_regions(df_reg: pd.DataFrame, obs: str, out_path: Path) -> None:
    if df_reg.empty:
        return
    avg = df_reg.groupby(["preset", "nine_region"]).mean(numeric_only=True).reset_index()
    present_regions = [r for r in REGION_NAMES if r in set(avg["nine_region"])]
    models = [m for m in ("S_aniso", "A_both", "AV") if m in set(avg["preset"])]
    if not models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=200, sharey=True)
    y = np.arange(len(present_regions))
    colors = {"S_aniso": "#666666", "A_both": "#0072B2", "AV": "#009E73"}
    markers = {"S_aniso": "o", "A_both": "s", "AV": "^"}

    # Left: 95% empirical coverage across the 9 Z-regions
    ax = axes[0]
    for m, dy in zip(models, np.linspace(-0.20, 0.20, len(models))):
        sub = avg[avg["preset"] == m].set_index("nine_region").reindex(present_regions)
        ax.scatter(
            sub["cov_95"] * 100.0,
            y + dy,
            s=72,
            color=colors[m],
            marker=markers[m],
            label=m,
            zorder=4,
        )
    ax.axvline(95.0, color="#222222", linestyle="--", linewidth=1.1, label="Nominal 95%")
    ax.set_yticks(y, present_regions)
    ax.invert_yaxis()
    ax.set_xlim(50, 103)
    ax.set_xlabel("Empirical 95% Coverage (%)")
    ax.set_title("95% Interval Calibration by Region")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    _style_ax(ax)

    # Right: Mean CRPS (keV) across the 9 Z-regions
    ax = axes[1]
    w = 0.34
    s_sub = avg[avg["preset"] == "S_aniso"].set_index("nine_region").reindex(present_regions)
    a_sub = avg[avg["preset"] == "A_both"].set_index("nine_region").reindex(present_regions)
    ax.barh(y - w / 2, s_sub["crps_kev"], height=w, color="#888888", alpha=0.85, label="S_aniso")
    ax.barh(y + w / 2, a_sub["crps_kev"], height=w, color="#0072B2", alpha=0.90, label="A_both")
    for i, rname in enumerate(present_regions):
        cs = s_sub.loc[rname, "crps_kev"]
        ca = a_sub.loc[rname, "crps_kev"]
        if pd.notna(cs) and pd.notna(ca) and cs > 0:
            pct = 100.0 * (ca - cs) / cs
            ax.text(max(cs, ca) + 5.0, i, f"{pct:+.1f}%", va="center", fontsize=8.5, color="#222222")
    ax.set_xlabel("Mean CRPS (keV, lower is better)")
    ax.set_title("Proper Score (CRPS): S_aniso vs. A_both")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax * 1.15)
    _style_ax(ax)

    n_th = df_reg["theory"].nunique()
    fig.suptitle(
        f"Exp 04 Nine-Region Structural Breakdown ({obs.upper()} | hiding_cv | {n_th} independent families)",
        fontweight="bold",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Extrapolation-distance calibration & width (d_beyond = 1..4)
# ---------------------------------------------------------------------------
def compute_distance_bins(
    runs: dict[tuple[str, str], dict[str, pd.DataFrame]],
    theories: list[str],
    presets: list[str],
    obs: str,
) -> pd.DataFrame:
    rows = []
    for theory in theories:
        for preset in presets:
            if (theory, preset) not in runs:
                continue
            df = runs[(theory, preset)][obs]
            for sb in ("all", "light", "medium", "heavy"):
                df_sb = df if sb == "all" else df[df["size_bin"] == sb]
                for step in (1, 2, 3, 4):
                    sub = df_sb[df_sb["steps_beyond"] == step]
                    if sub.empty:
                        continue
                    yt, yp, ys, ye = _extract_arrays(sub, obs)
                    sc = evaluate_predictions(yt, yp, ys, y_err=ye)
                    rows.append(
                        {
                            "theory": theory,
                            "preset": preset,
                            "size_bin": sb,
                            "d_beyond": step,
                            "n": sc["n"],
                            "rmse_kev": sc["rmse_kev"],
                            "crps_kev": sc["crps_mev"] * 1000.0,
                            "median_std_kev": sc["median_std_mev"] * 1000.0,
                            "cov_68": sc["cov_68"],
                            "cov_95": sc["cov_95"],
                            "zrms": sc["zrms"],
                        }
                    )
    return pd.DataFrame(rows)


def plot_distance_calibration(df_dist: pd.DataFrame, obs: str, out_path: Path) -> None:
    if df_dist.empty:
        return
    avg = df_dist.groupby(["preset", "size_bin", "d_beyond"]).mean(numeric_only=True).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=200)
    styles = [
        ("S_aniso", "light", "#D55E00", "--", "o", "S_aniso: Light (A<60)"),
        ("A_both", "light", "#D55E00", "-", "s", "A_both: Light (A<60)"),
        ("S_aniso", "heavy", "#0072B2", "--", "o", "S_aniso: Heavy (A≥120)"),
        ("A_both", "heavy", "#0072B2", "-", "s", "A_both: Heavy (A≥120)"),
    ]

    for preset, sb, col, ls, mk, lbl in styles:
        sub = avg[(avg["preset"] == preset) & (avg["size_bin"] == sb)].sort_values("d_beyond")
        if sub.empty:
            continue
        axes[0].plot(sub["d_beyond"], sub["median_std_kev"], color=col, linestyle=ls, marker=mk, linewidth=2.0, label=lbl)
        axes[1].plot(sub["d_beyond"], sub["cov_95"] * 100.0, color=col, linestyle=ls, marker=mk, linewidth=2.0, label=lbl)

    axes[0].set_xticks([1, 2, 3, 4])
    axes[0].set_xlabel("Neutron steps beyond training boundary ($d_{\\mathrm{beyond}}$)")
    axes[0].set_ylabel("Median predictive $\\sigma_{68}$ (keV)")
    axes[0].set_title("Uncertainty Width vs. Extrapolation Distance")
    axes[0].legend(frameon=False, fontsize=8.8)
    _style_ax(axes[0])

    axes[1].axhline(95.0, color="#222222", linestyle=":", linewidth=1.2, label="Nominal 95%")
    axes[1].set_xticks([1, 2, 3, 4])
    axes[1].set_ylim(48, 104)
    axes[1].set_xlabel("Neutron steps beyond training boundary ($d_{\\mathrm{beyond}}$)")
    axes[1].set_ylabel("Empirical 95% Coverage (%)")
    axes[1].set_title("Calibration Transfer vs. Extrapolation Distance")
    axes[1].legend(frameon=False, fontsize=8.3, loc="lower right")
    _style_ax(axes[1])

    fig.suptitle(f"Exp 04 Extrapolation-Distance Diagnostics ({obs.upper()} | hiding_cv)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Standardized |z| tail distributions & empirical tail factor tau
# ---------------------------------------------------------------------------
def compute_and_plot_tails(
    runs: dict[tuple[str, str], dict[str, pd.DataFrame]],
    theories: list[str],
    obs: str,
    out_path: Path,
) -> pd.DataFrame:
    rows = []
    pooled_z: dict[tuple[str, str], list[np.ndarray]] = {}

    for preset in ("S_aniso", "A_both"):
        for sb in ("light", "medium", "heavy", "all"):
            z_all = []
            for theory in theories:
                if (theory, preset) not in runs:
                    continue
                df = runs[(theory, preset)][obs]
                sub = df if sb == "all" else df[df["size_bin"] == sb]
                if sub.empty:
                    continue
                yt, yp, ys, ye = _extract_arrays(sub, obs)
                ts = total_predictive_std(ys, ye)
                z_abs = np.abs((yt - yp) / ts)
                z_all.append(z_abs)
            if not z_all:
                continue
            z_cat = np.concatenate(z_all)
            pooled_z[(preset, sb)] = z_cat
            q95 = float(np.percentile(z_cat, 95))
            q99 = float(np.percentile(z_cat, 99))
            rows.append(
                {
                    "preset": preset,
                    "size_bin": sb,
                    "n_pooled": int(len(z_cat)),
                    "zrms": float(np.sqrt(np.mean(z_cat**2))),
                    "q95_abs_z": q95,
                    "tau_95": q95 / 1.959964,
                    "q99_abs_z": q99,
                    "frac_gt_2": float(np.mean(z_cat > 2.0)),
                    "frac_gt_3": float(np.mean(z_cat > 3.0)),
                }
            )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200, sharey=True)
    x_grid = np.linspace(0, 4.5, 300)
    bins = np.linspace(0, 4.5, 28)

    for ax, (sb, title) in zip(
        axes,
        [("light", "Light (A < 60)"), ("medium", "Medium (60–119)"), ("heavy", "Heavy (A ≥ 120)")],
    ):
        ax.plot(x_grid, halfnorm.pdf(x_grid), color="#222222", linewidth=1.8, label="Half-normal (τ=1.00)")
        ax.axvline(1.96, color="#555555", linestyle=":", linewidth=1.1)

        if ("S_aniso", sb) in pooled_z:
            zs = pooled_z[("S_aniso", sb)]
            tau_s = float(np.percentile(zs, 95)) / 1.959964
            ax.hist(np.clip(zs, 0, 4.5), bins=bins, density=True, histtype="step", linewidth=1.8, color="#888888",
                    label=f"S_aniso (τ={tau_s:.2f})")
        if ("A_both", sb) in pooled_z:
            za = pooled_z[("A_both", sb)]
            tau_a = float(np.percentile(za, 95)) / 1.959964
            ax.hist(np.clip(za, 0, 4.5), bins=bins, density=True, alpha=0.35, color="#0072B2", edgecolor="#0072B2",
                    linewidth=1.2, label=f"A_both (τ={tau_a:.2f})")

        ax.set_xlim(0, 4.5)
        ax.set_xlabel("|z| = |error| / σ")
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5)
        _style_ax(ax)

    axes[0].set_ylabel("Probability density")
    fig.suptitle(f"Exp 04 Standardized Residual Tail Distributions ({obs.upper()} | Kar et al. Fig. S4 analog)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Deformation-rate outlier diagnostic (exp02 -> exp03 -> exp04 tie-in)
# ---------------------------------------------------------------------------
def compute_and_plot_deformation_outliers(
    runs: dict[tuple[str, str], dict[str, pd.DataFrame]],
    theories: list[str],
    obs: str,
    out_path: Path,
) -> pd.DataFrame:
    """Test whether A_both's remaining |z|>2 misses concentrate at rapid |Δβ2/ΔN| jumps."""
    summary_rows = []
    quartile_rows = []

    for theory in theories:
        if (theory, "A_both") not in runs or not theory_model_available(theory):
            continue
        th_df = load_theory_model(theory)
        if "beta2" not in th_df.columns or th_df["beta2"].isna().all():
            continue

        b2_map = {
            (int(r.Z), int(r.N)): float(r.beta2)
            for r in th_df.dropna(subset=["beta2"]).itertuples(index=False)
        }
        df = runs[(theory, "A_both")][obs].copy()
        yt, yp, ys, ye = _extract_arrays(df, obs)
        df["abs_z"] = np.abs((yt - yp) / total_predictive_std(ys, ye))

        # Local 2-neutron deformation change |β2(Z,N) - β2(Z,N-2)| / 2
        db2 = []
        for z, n in zip(df["Z"], df["N"]):
            b_now = b2_map.get((int(z), int(n)))
            b_prev = b2_map.get((int(z), int(n) - 2))
            if b_now is not None and b_prev is not None:
                db2.append(abs(b_now - b_prev) / 2.0)
            else:
                db2.append(np.nan)
        df["dbeta2_dN"] = db2
        sub = df.dropna(subset=["dbeta2_dN"]).copy()
        if len(sub) < 40:
            continue

        rho, pval = spearmanr(sub["dbeta2_dN"], sub["abs_z"])
        p90 = float(np.percentile(sub["dbeta2_dN"], 90))
        hi = sub[sub["dbeta2_dN"] >= p90]
        lo = sub[sub["dbeta2_dN"] < p90]
        summary_rows.append(
            {
                "theory": theory,
                "n": int(len(sub)),
                "spearman_rho": float(rho),
                "p_value": float(pval),
                "p90_dbeta2": p90,
                "out2_low90_pct": float(np.mean(lo["abs_z"] > 2.0)) * 100.0,
                "out2_top10_pct": float(np.mean(hi["abs_z"] > 2.0)) * 100.0,
                "mean_z_low90": float(np.mean(lo["abs_z"])),
                "mean_z_top10": float(np.mean(hi["abs_z"])),
            }
        )

        # Bin into Q1..Q4 (using rank to handle ties cleanly at zero deformation)
        ranks = sub["dbeta2_dN"].rank(method="first")
        sub["qbin"] = pd.qcut(ranks, 4, labels=["Q1 (smooth)", "Q2", "Q3", "Q4 (rapid Δβ₂)"])
        for q, grp in sub.groupby("qbin", observed=True):
            quartile_rows.append(
                {
                    "theory": theory,
                    "qbin": str(q),
                    "out2_pct": float(np.mean(grp["abs_z"] > 2.0)) * 100.0,
                    "mean_abs_z": float(np.mean(grp["abs_z"])),
                }
            )

    df_sum = pd.DataFrame(summary_rows)
    df_q = pd.DataFrame(quartile_rows)
    if not df_sum.empty and not df_q.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200)
        x = np.arange(len(df_sum))
        w = 0.35
        axes[0].bar(x - w / 2, df_sum["out2_low90_pct"], width=w, color="#56B4E9", label="Calm 90% (|Δβ₂/ΔN| < P90)")
        axes[0].bar(x + w / 2, df_sum["out2_top10_pct"], width=w, color="#D55E00", label="Top 10% rapid shape change")
        axes[0].axhline(4.55, color="#222222", linestyle="--", linewidth=1.1, label="Gaussian nominal (4.6%)")
        axes[0].set_xticks(x, [t.upper() for t in df_sum["theory"]])
        axes[0].set_ylabel("Outlier rate P(|z| > 2) (%)")
        axes[0].set_title("A_both Tail Misses: Calm vs. Rapid Deformation Jumps")
        axes[0].legend(frameon=False, fontsize=8.5)
        _style_ax(axes[0])

        q_order = ["Q1 (smooth)", "Q2", "Q3", "Q4 (rapid Δβ₂)"]
        q_avg = df_q.groupby("qbin").mean(numeric_only=True).reindex(q_order)
        axes[1].bar(np.arange(len(q_order)), q_avg["out2_pct"], color="#0072B2", width=0.55)
        axes[1].axhline(4.55, color="#222222", linestyle="--", linewidth=1.1, label="Nominal 4.6%")
        axes[1].set_xticks(np.arange(len(q_order)), q_order, rotation=12)
        axes[1].set_ylabel("Mean P(|z| > 2) across theories (%)")
        axes[1].set_title("A_both Outlier Rate by |Δβ₂/ΔN| Quartile")
        axes[1].legend(frameon=False, fontsize=8.5)
        _style_ax(axes[1])

        fig.suptitle(f"Exp 04 Residual Outliers vs. Theory's Own |Δβ₂/ΔN| ({obs.upper()} | exp02 tie-in)", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    return df_sum


# ---------------------------------------------------------------------------
# 5. Leave-Chain-Out (LCO) summary & bootstrap
# ---------------------------------------------------------------------------
def summarize_lco(
    lco_runs: dict[tuple[str, str], dict[str, pd.DataFrame]],
    theories: list[str],
    n_boot: int,
    boot_seed: int,
    out_fig: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    boot_rows = []
    if not lco_runs:
        return pd.DataFrame(), pd.DataFrame()

    for obs in ("s2n", "mass"):
        for theory in theories:
            for preset in ("S_aniso", "A_both"):
                if (theory, preset) not in lco_runs:
                    continue
                df = lco_runs[(theory, preset)][obs]
                yt, yp, ys, ye = _extract_arrays(df, obs)
                sc = evaluate_predictions(
                    yt, yp, ys, y_err=ye, size_series=df["size_bin"], region_series=df["region"]
                )
                rows.append({"observable": obs, "theory": theory, "preset": preset, **sc})

        shared = [t for t in theories if (t, "S_aniso") in lco_runs and (t, "A_both") in lco_runs]
        if shared:
            for sb in ("all", "light", "medium", "heavy"):
                zs, ca, cb, na, nb = [], [], [], [], []
                for t in shared:
                    da = lco_runs[(t, "A_both")][obs]
                    db = lco_runs[(t, "S_aniso")][obs]
                    if sb != "all":
                        da = da[da["size_bin"] == sb]
                        db = db[db["size_bin"] == sb]
                    if len(da) != len(db) or len(da) == 0:
                        continue
                    yta, ypa, ysa, yea = _extract_arrays(da, obs)
                    ytb, ypb, ysb, yeb = _extract_arrays(db, obs)
                    tsa = total_predictive_std(ysa, yea)
                    tsb = total_predictive_std(ysb, yeb)
                    zs.append(da["Z"].to_numpy(int))
                    ca.append(gaussian_crps(yta, ypa, tsa))
                    cb.append(gaussian_crps(ytb, ypb, tsb))
                    na.append(gaussian_nlpd(yta, ypa, tsa))
                    nb.append(gaussian_nlpd(ytb, ypb, tsb))
                if zs:
                    br = chain_block_bootstrap_comparison(
                        np.concatenate(zs),
                        np.concatenate(ca),
                        np.concatenate(cb),
                        np.concatenate(na),
                        np.concatenate(nb),
                        n_boot=n_boot,
                        seed=boot_seed,
                    )
                    boot_rows.append({"observable": obs, "size_bin": sb, "n_theories": len(shared), **br})

    df_lco = pd.DataFrame(rows)
    df_boot = pd.DataFrame(boot_rows)

    if not df_lco.empty:
        sub = df_lco[df_lco["observable"] == "s2n"]
        avg = sub.groupby("preset").mean(numeric_only=True)
        if "S_aniso" in avg.index and "A_both" in avg.index:
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
            bins = [("size_light", "Light\n(A<60)"), ("size_medium", "Medium\n(60-119)"), ("size_heavy", "Heavy\n(A≥120)"), ("", "All")]
            x = np.arange(len(bins))
            w = 0.34

            cov_s = [avg.loc["S_aniso", f"{k}_cov_95" if k else "cov_95"] * 100 for k, _ in bins]
            cov_a = [avg.loc["A_both", f"{k}_cov_95" if k else "cov_95"] * 100 for k, _ in bins]
            crps_s = [avg.loc["S_aniso", f"{k}_crps_mev" if k else "crps_mev"] * 1000 for k, _ in bins]
            crps_a = [avg.loc["A_both", f"{k}_crps_mev" if k else "crps_mev"] * 1000 for k, _ in bins]

            axes[0].bar(x - w / 2, cov_s, width=w, color="#888888", label="S_aniso")
            axes[0].bar(x + w / 2, cov_a, width=w, color="#0072B2", label="A_both")
            axes[0].axhline(95.0, color="#222222", linestyle="--", linewidth=1.1, label="Nominal 95%")
            axes[0].set_ylim(50, 105)
            axes[0].set_xticks(x, [lbl for _, lbl in bins])
            axes[0].set_ylabel("Empirical 95% Coverage (%)")
            axes[0].set_title("Leave-Chain-Out 95% Calibration (S2n)")
            axes[0].legend(frameon=False, fontsize=8.8)
            _style_ax(axes[0])

            axes[1].bar(x - w / 2, crps_s, width=w, color="#888888", label="S_aniso")
            axes[1].bar(x + w / 2, crps_a, width=w, color="#0072B2", label="A_both")
            axes[1].set_xticks(x, [lbl for _, lbl in bins])
            axes[1].set_ylabel("Mean CRPS (keV, lower is better)")
            axes[1].set_title("Leave-Chain-Out CRPS (S2n)")
            axes[1].legend(frameon=False, fontsize=8.8)
            _style_ax(axes[1])

            fig.suptitle("Exp 04 Interleaved Leave-Chain-Out (Unseen Element Z) Validation", fontweight="bold")
            fig.tight_layout(rect=(0, 0, 1, 0.93))
            out_fig.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_fig, bbox_inches="tight")
            plt.close(fig)

    return df_lco, df_boot


# ---------------------------------------------------------------------------
# 6. Iconic 5-chain plots (Ca, Sr, Sn, Dy, Pb — Kar et al. Fig. 4 analog)
# ---------------------------------------------------------------------------
def plot_iconic_chains(theories: list[str], z_chains: list[int], out_dir: Path) -> list[str]:
    if not CHAINS_DIR.exists():
        return []
    available = [
        t for t in theories
        if (CHAINS_DIR / f"chains__{t}__S_aniso.csv").exists()
        and (CHAINS_DIR / f"chains__{t}__A_both.csv").exists()
    ]
    if not available:
        return []

    chain_meta = {
        20: ("Ca (Z=20)", [28], "N=28"),
        38: ("Sr (Z=38)", [50, 60], "N=60"),
        50: ("Sn (Z=50)", [50, 82], "N=82"),
        66: ("Dy (Z=66)", [82], "N=82"),
        82: ("Pb (Z=82)", [126], "N=126"),
    }
    created = []

    for obs, y_true_col, y_pred_col, y_std_col, y_th_col, ylabel, fname in (
        ("S2n residual (S2n - S2n_th, MeV)", "S2n_true", "S2n_pred", "S2n_gp_std", "S2n_th", "S₂ₙ − S₂ₙ(th) (MeV)", "fig05_iconic_chains_s2n.png"),
        ("Mass residual (B_exp - B_th, MeV)", "residual_true", "residual_pred", "residual_std", None, "B_exp − B_th (MeV)", "fig05_iconic_chains_mass.png"),
    ):
        nrows = len(available)
        ncols = len(z_chains)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 2.8 * nrows), dpi=200, squeeze=False)

        for r_idx, theory in enumerate(available):
            df_s = pd.read_csv(CHAINS_DIR / f"chains__{theory}__S_aniso.csv")
            df_a = pd.read_csv(CHAINS_DIR / f"chains__{theory}__A_both.csv")

            for c_idx, z_val in enumerate(z_chains):
                ax = axes[r_idx, c_idx]
                sub_s = df_s[df_s["Z"] == z_val].sort_values("N")
                sub_a = df_a[df_a["Z"] == z_val].sort_values("N")
                if sub_a.empty:
                    ax.axis("off")
                    continue

                if y_th_col is not None:
                    sub_s = sub_s.dropna(subset=[y_pred_col, y_th_col])
                    sub_a = sub_a.dropna(subset=[y_pred_col, y_th_col])
                    ys_m = sub_s[y_pred_col] - sub_s[y_th_col]
                    ya_m = sub_a[y_pred_col] - sub_a[y_th_col]
                    y_tr_vals = sub_a[y_true_col] - sub_a[y_th_col]
                else:
                    ys_m = sub_s[y_pred_col]
                    ya_m = sub_a[y_pred_col]
                    y_tr_vals = sub_a[y_true_col]

                n_s = sub_s["N"].to_numpy()
                n_a = sub_a["N"].to_numpy()
                sd_s = sub_s[y_std_col].to_numpy()
                sd_a = sub_a[y_std_col].to_numpy()

                # S_aniso 95% envelope (dashed grey)
                ax.plot(n_s, ys_m + 1.96 * sd_s, color="#777777", linestyle="--", linewidth=1.0,
                        label="S_aniso 95% CI" if (r_idx == 0 and c_idx == 0) else None)
                ax.plot(n_s, ys_m - 1.96 * sd_s, color="#777777", linestyle="--", linewidth=1.0)

                # A_both 95% and 68% shaded bands
                ax.fill_between(n_a, ya_m - 1.96 * sd_a, ya_m + 1.96 * sd_a, color="#0072B2", alpha=0.18,
                                label="A_both 95% CI" if (r_idx == 0 and c_idx == 0) else None)
                ax.fill_between(n_a, ya_m - sd_a, ya_m + sd_a, color="#0072B2", alpha=0.32,
                                label="A_both 68% CI" if (r_idx == 0 and c_idx == 0) else None)
                ax.plot(n_a, ya_m, color="#0072B2", linewidth=1.4)

                # Training & held-out experimental points
                tr_mask = (sub_a["status"] == "train").to_numpy() & pd.notna(y_tr_vals).to_numpy()
                te_mask = (sub_a["status"] == "test_holdout").to_numpy() & pd.notna(y_tr_vals).to_numpy()
                ax.scatter(n_a[tr_mask], y_tr_vals.to_numpy()[tr_mask], s=14, facecolors="white",
                           edgecolors="#222222", linewidth=0.8, zorder=4,
                           label="Train (AME)" if (r_idx == 0 and c_idx == 0) else None)
                ax.scatter(n_a[te_mask], y_tr_vals.to_numpy()[te_mask], s=36, marker="D", color="#D62728",
                           edgecolors="white", linewidth=0.6, zorder=5,
                           label="Held-out tail" if (r_idx == 0 and c_idx == 0) else None)

                ax.axhline(0.0, color="#AAAAAA", linewidth=0.7)
                title_str, vlines, _ = chain_meta.get(z_val, (f"Z={z_val}", [], ""))
                for vl in vlines:
                    if n_a.min() <= vl <= n_a.max():
                        ax.axvline(vl, color="#444444", linestyle=":", linewidth=0.9)
                if r_idx == 0:
                    ax.set_title(title_str, fontweight="bold", fontsize=11)
                if c_idx == 0:
                    ax.set_ylabel(f"{theory.upper()}\n{ylabel}", fontsize=9)
                if r_idx == nrows - 1:
                    ax.set_xlabel("Neutron number N", fontsize=9)
                _style_ax(ax)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.99), fontsize=9.5)
        fig.suptitle(f"Exp 04 Iconic Isotopic Chains: {obs}", fontweight="bold", y=1.03, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out_p = out_dir / fname
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, bbox_inches="tight")
        plt.close(fig)
        created.append(fname)

    return created


# ---------------------------------------------------------------------------
# 7. Markdown Report Writer (including Protocol-Aware Literature Table)
# ---------------------------------------------------------------------------
def write_report(
    df_reg_s2n: pd.DataFrame,
    df_dist_s2n: pd.DataFrame,
    df_tails_s2n: pd.DataFrame,
    df_def_s2n: pd.DataFrame,
    df_lco: pd.DataFrame,
    df_lco_boot: pd.DataFrame,
    theories: list[str],
    out_path: Path,
) -> None:
    lines = [
        "# Experiment 04: Regional Case Studies, Iconic Chains & Appendix Robustness",
        "",
        f"Evaluated across **6 independent nuclear-physics families** ({', '.join(t.upper() for t in theories)}),",
        "explicitly avoiding `BSkG3`/`BSkG4` double-counting ($r = 0.96$ in `exp02`).",
        "",
    ]

    # Section 1: 9-region structural breakdown
    if not df_reg_s2n.empty:
        avg = df_reg_s2n.groupby(["preset", "nine_region"]).mean(numeric_only=True)
        lines.extend([
            "## 1. Nine-Region Structural Breakdown ($S_{2n}$, `hiding_cv`, Kar et al. Fig. 3 analog)",
            "",
            "| Region | Mean $n$ | Bare RMSE | S_aniso RMSE | A_both RMSE | S_aniso CRPS | A_both CRPS | S_aniso Cov95 | A_both Cov95 | AV Cov95 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for rname in REGION_NAMES:
            if ("S_aniso", rname) not in avg.index or ("A_both", rname) not in avg.index:
                continue
            rs = avg.loc[("S_aniso", rname)]
            ra = avg.loc[("A_both", rname)]
            av_c95 = f"{avg.loc[('AV', rname), 'cov_95']*100:.1f}%" if ("AV", rname) in avg.index else "-"
            lines.append(
                f"| **{rname}** | {rs['n']:.0f} | {rs['bare_rmse_kev']:.0f} | {rs['rmse_kev']:.0f} | "
                f"{ra['rmse_kev']:.0f} | {rs['crps_kev']:.1f} | **{ra['crps_kev']:.1f}** | "
                f"{rs['cov_95']*100:.1f}% | **{ra['cov_95']*100:.1f}%** | {av_c95} |"
            )
        lines.append("")

    # Section 2: Extrapolation distance bins
    if not df_dist_s2n.empty:
        avg_d = df_dist_s2n.groupby(["size_bin", "preset", "d_beyond"]).mean(numeric_only=True)
        lines.extend([
            "## 2. Calibration & Width vs. Extrapolation Distance ($d_{\\text{beyond}}$, Kar et al. Table S12 analog)",
            "",
            "| Size Bin | $d_{\\text{beyond}}$ | S_aniso $\\tilde{\\sigma}_{68}$ (keV) | A_both $\\tilde{\\sigma}_{68}$ (keV) | Ratio (A/S) | S_aniso Cov95 | A_both Cov95 | S_aniso CRPS | A_both CRPS |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for sb in ("light", "medium", "heavy", "all"):
            for step in (1, 2, 3, 4):
                if (sb, "S_aniso", step) not in avg_d.index or (sb, "A_both", step) not in avg_d.index:
                    continue
                rs = avg_d.loc[(sb, "S_aniso", step)]
                ra = avg_d.loc[(sb, "A_both", step)]
                ratio = ra["median_std_kev"] / max(rs["median_std_kev"], 1e-9)
                lines.append(
                    f"| {sb} | {step} | {rs['median_std_kev']:.1f} | {ra['median_std_kev']:.1f} | "
                    f"{ratio:.2f}x | {rs['cov_95']*100:.1f}% | **{ra['cov_95']*100:.1f}%** | "
                    f"{rs['crps_kev']:.1f} | **{ra['crps_kev']:.1f}** |"
                )
        lines.append("")

    # Section 3: Standardized residual tails
    if not df_tails_s2n.empty:
        lines.extend([
            "## 3. Standardized Residual Tail Behavior ($|z| = |e|/\\sigma$, Kar et al. Fig. S4 analog)",
            "",
            "Empirical tail factor $\\tau = Q_{95}(|z|) / 1.96$ (ideal Gaussian = 1.00; >1 = heavy tails / under-covered; <1 = over-covered).",
            "",
            "| Model | Size Bin | $n_{\\text{pooled}}$ | $z_{\\text{rms}}$ | $Q_{95}(\\lvert z \\rvert)$ | $\\tau_{95}$ | $P(\\lvert z \\rvert>2)$ | $P(\\lvert z \\rvert>3)$ |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for _, r in df_tails_s2n.iterrows():
            lines.append(
                f"| **{r['preset']}** | {r['size_bin']} | {int(r['n_pooled'])} | {r['zrms']:.2f} | "
                f"{r['q95_abs_z']:.2f} | **{r['tau_95']:.2f}** | {r['frac_gt_2']*100:.1f}% | {r['frac_gt_3']*100:.1f}% |"
            )
        lines.append("")

    # Section 4: Deformation-rate outlier check
    if not df_def_s2n.empty:
        lines.extend([
            "## 4. Remaining `A_both` Outliers vs. Theory's Own $|\\Delta\\beta_2 / \\Delta N|$ (`exp02` Tie-In)",
            "",
            "| Theory | $n$ | Spearman $\\rho(\\lvert z \\rvert, \\lvert \\Delta\\beta_2/\\Delta N \\rvert)$ | $p$-value | $P(\\lvert z \\rvert>2)$ Calm 90% | $P(\\lvert z \\rvert>2)$ Top 10% Rapid $\\Delta\\beta_2$ |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for _, r in df_def_s2n.iterrows():
            lines.append(
                f"| **{r['theory'].upper()}** | {int(r['n'])} | {r['spearman_rho']:+.3f} | {r['p_value']:.2e} | "
                f"{r['out2_low90_pct']:.1f}% | **{r['out2_top10_pct']:.1f}%** |"
            )
        lines.append("")

    # Section 5: Leave-Chain-Out (LCO)
    if not df_lco.empty:
        lines.extend([
            "## 5. Interleaved Leave-Chain-Out (LCO, Unseen Element $Z$) Validation",
            "",
            "10-fold interleaved-by-$Z$ LCO (held-out chains spaced 10 protons apart $\\gg \\ell_Z$, retaining $Z\\pm 1$ neighbors).",
            "",
            "| Observable | Model | RMSE (keV) | CRPS (keV) | NLPD | Cov68 | Cov95 | Light 95% | Med 95% | Heavy 95% |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for obs in ("s2n", "mass"):
            sub = df_lco[df_lco["observable"] == obs]
            avg_l = sub.groupby("preset").mean(numeric_only=True)
            for p in ("S_aniso", "A_both"):
                if p not in avg_l.index:
                    continue
                r = avg_l.loc[p]
                lines.append(
                    f"| {obs.upper()} | **{p}** | {r['rmse_kev']:.1f} | {r['crps_mev']*1000:.1f} | {r['nlpd']:+.3f} | "
                    f"{r['cov_68']*100:.1f}% | {r['cov_95']*100:.1f}% | {r['size_light_cov_95']*100:.1f}% | "
                    f"{r['size_medium_cov_95']*100:.1f}% | {r['size_heavy_cov_95']*100:.1f}% |"
                )
        lines.append("")
        if not df_lco_boot.empty:
            lines.extend([
                "### LCO Chain-Block Bootstrap (`A_both` vs. `S_aniso`, 10,000 replicates)",
                "",
                "| Observable | Size Bin | CRPS % Change [95% CI] | NLPD Diff [95% CI] | Chains |",
                "| :--- | :--- | :---: | :---: | ---: |",
            ])
            for _, br in df_lco_boot.iterrows():
                lines.append(
                    f"| {br['observable'].upper()} | {br['size_bin']} | "
                    f"{br['crps_pct']:+.2f}% [{br['crps_pct_lo']:+.2f}, {br['crps_pct_hi']:+.2f}] | "
                    f"{br['nlpd_diff']:+.3f} [{br['nlpd_diff_lo']:+.3f}, {br['nlpd_diff_hi']:+.3f}] | "
                    f"{int(br['n_chains'])} |"
                )
            lines.append("")
    else:
        lines.extend([
            "## 5. Interleaved Leave-Chain-Out (LCO)",
            "*Not yet run — execute `01_run_lco.py` and re-run `03_analyze_and_plot.py`.*",
            "",
        ])

    # Section 6: Protocol-aware literature comparison table (Kar et al. Table 4 analog)
    lines.extend([
        "## 6. Protocol-Aware Literature Comparison (Kar et al. Table 4 Analog)",
        "",
        "| Study | Observable | Method / Kernel | Eval Protocol | Cov. / Calib. Tested? | Size-Resolved UQ? | Correlated $S_{2n}$ Cov.? |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
        "| Neufcourt et al. (2018–2020) | $S_{1n}, S_{2n}, S_{1p}, S_{2p}$ | Stationary aniso RBF GP + BMA | Boundary / chrono | Yes (overall) | No | Fits $S_{2n}$ directly |",
        "| Shelley & Pastore (2021) | DZ10 masses | Stationary aniso RBF GP | Chrono (AME16→20) | Yes (50% vs 68%) | No | No |",
        "| Wu & Pan (2024); Wu (2026) | WS4 masses | AKRR / WKRRoe | LOO (2,340 nuclei) | No (point-only) | No | No |",
        "| Huang, Fujii & Liang (2026) | 8 mass models | Stationary Matérn-3/2 & RBF (2D/8D) | Chrono (AME16→20) | Yes (overall) | No | No |",
        "| Knight et al. (2026) | EDF masses & $S_{1n}$ | Heteroscedastic BMC (HeEM, non-GP) | 30/70 Z=46–52 holdout | Yes | No | Ensemble spread |",
        "| Rozalén Sarmiento et al. (2026) | Mass excesses | Physics-guided stationary GP (10D/13D) | Random / chrono | Yes (NLPD, $\\chi^2$) | No | No |",
        "| Kar et al. (2026, ARCUS) | Charge radii | Anisotropic NW kernel + OOF calib. | 5-fold + blind (129) | Yes (ECE, reliability) | 9 Z-regions | N/A |",
        "| **This Work (VarGP)** | **Masses & $S_{2n}$ (6 families)** | **Size-scaled Matérn-3/2 + parity GP (`A_both`)** | **Hiding CV + LCO + Chrono + Sealed Blind AME2026** | **Yes (CRPS, NLPD, 68/95%, tails)** | **Yes ($A$-bins & 9 Z-regions)** | **Yes (exact $\\Sigma$ propagation)** |",
        "",
    ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    theories = list(cfg["data"]["independent_theories"])
    def_theories = list(cfg["data"]["deformation_theories"])
    cache_presets = list(cfg["models"]["cache_presets"])
    ccfg = cfg["chain_slices"]
    acfg = cfg["analysis"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load Stage 1 exp03 hiding_cv predictions (zero refitting!)
    exp03_hiding = load_cached_runs(EXP03_CORE_DIR, "hiding_cv")
    if not exp03_hiding:
        print(
            f"[warn] No exp03 hiding_cv cache found in {EXP03_CORE_DIR.relative_to(PROJECT_ROOT)}. "
            "Regional, distance, tail, and deformation diagnostics require exp03/core/."
        )

    # 1. Nine-region breakdown (S2n & mass)
    df_reg_s2n = compute_nine_regions(exp03_hiding, theories, cache_presets, "s2n")
    df_reg_mass = compute_nine_regions(exp03_hiding, theories, cache_presets, "mass")
    if not df_reg_s2n.empty:
        df_reg_s2n.to_csv(RESULTS_DIR / "nine_regions_s2n.csv", index=False)
        plot_nine_regions(df_reg_s2n, "s2n", FIG_DIR / "fig01_nine_regions_s2n.png")
    if not df_reg_mass.empty:
        df_reg_mass.to_csv(RESULTS_DIR / "nine_regions_mass.csv", index=False)
        plot_nine_regions(df_reg_mass, "mass", FIG_DIR / "fig01_nine_regions_mass.png")

    # 2. Extrapolation-distance bins
    df_dist_s2n = compute_distance_bins(exp03_hiding, theories, ["S_aniso", "A_both", "AV"], "s2n")
    df_dist_mass = compute_distance_bins(exp03_hiding, theories, ["S_aniso", "A_both", "AV"], "mass")
    if not df_dist_s2n.empty:
        df_dist_s2n.to_csv(RESULTS_DIR / "distance_bins_s2n.csv", index=False)
        plot_distance_calibration(df_dist_s2n, "s2n", FIG_DIR / "fig02_distance_calibration_s2n.png")
    if not df_dist_mass.empty:
        df_dist_mass.to_csv(RESULTS_DIR / "distance_bins_mass.csv", index=False)
        plot_distance_calibration(df_dist_mass, "mass", FIG_DIR / "fig02_distance_calibration_mass.png")

    # 3. Residual tails & tau factors
    df_tails_s2n = compute_and_plot_tails(
        exp03_hiding, theories, "s2n", FIG_DIR / "fig03_residual_tails_s2n.png"
    )
    if not df_tails_s2n.empty:
        df_tails_s2n.to_csv(RESULTS_DIR / "residual_tails_s2n.csv", index=False)

    # 4. Deformation-rate outlier diagnostic
    df_def_s2n = compute_and_plot_deformation_outliers(
        exp03_hiding, def_theories, "s2n", FIG_DIR / "fig04_deformation_outliers_s2n.png"
    )
    if not df_def_s2n.empty:
        df_def_s2n.to_csv(RESULTS_DIR / "deformation_outliers_s2n.csv", index=False)

    # 5. Leave-Chain-Out (LCO) summary
    lco_runs = load_cached_runs(LCO_DIR, "lco")
    df_lco, df_lco_boot = summarize_lco(
        lco_runs,
        list(cfg["lco"]["theories"]),
        int(acfg["n_bootstrap"]),
        int(acfg["bootstrap_seed"]),
        FIG_DIR / "fig06_lco_comparison.png",
    )
    if not df_lco.empty:
        df_lco.to_csv(RESULTS_DIR / "lco_summary.csv", index=False)
    if not df_lco_boot.empty:
        df_lco_boot.to_csv(RESULTS_DIR / "lco_bootstrap.csv", index=False)

    # 6. Iconic isotopic chains
    chain_figs = plot_iconic_chains(
        list(ccfg["theories"]), [int(z) for z in ccfg["z_chains"]], FIG_DIR
    )

    # 7. Master report
    write_report(
        df_reg_s2n,
        df_dist_s2n,
        df_tails_s2n,
        df_def_s2n,
        df_lco,
        df_lco_boot,
        theories,
        RESULTS_DIR / "report.md",
    )

    print(
        f"Exp 04 analysis complete -> {RESULTS_DIR.relative_to(PROJECT_ROOT)} "
        f"(LCO runs: {len(lco_runs)}, chain figs: {len(chain_figs)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
