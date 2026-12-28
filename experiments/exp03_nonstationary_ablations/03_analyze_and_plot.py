#!/usr/bin/env python3
"""Stage 3 of Experiment 03: Aggregate cached predictions, bootstrap CIs, reports & plots.

Reads only saved CSV/JSON outputs from Stage 1 (`core/`) and Stage 2 (`sensitivity/`),
so it completes in a few seconds with zero GP refitting—even on partial runs.

Outputs in `results/exp03_nonstationary_ablations/`:
  - `summary_s2n.csv`, `summary_mass.csv`
  - `pairwise_bootstrap.csv`
  - `report.md` (main tables + size/magic breakdowns + bootstrap CIs)
  - `sensitivity_report.md` (kernel, data-cut, and convergence tables)
  - `figures/` (size-calibration plot, CRPS forest plot, amp-vs-len decomposition, sensitivity plot)

Usage:
  ./venv/bin/python experiments/exp03_nonstationary_ablations/03_analyze_and_plot.py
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (
    chain_block_bootstrap_comparison,
    evaluate_predictions,
    gaussian_crps,
    gaussian_nlpd,
    total_predictive_std,
)

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp03_nonstationary_ablations"
CORE_DIR = RESULTS_DIR / "core"
SENS_DIR = RESULTS_DIR / "sensitivity"
FIG_DIR = RESULTS_DIR / "figures"

# Key scientific pairwise comparisons: (model_A, baseline_B, readable_label)
PAIRWISE_COMPARISONS = [
    ("S_aniso", "S_iso", "Aniso vs Iso"),
    ("A_len", "S_aniso", "Size-len vs Fixed"),
    ("A_amp", "S_aniso", "Size-amp vs Fixed"),
    ("A_both", "S_aniso", "Size-both vs Fixed"),
    ("A_amp", "A_len", "Size-amp vs Size-len"),
    ("A_both", "A_amp", "Size-both vs Size-amp"),
    ("V", "S_aniso", "Varying vs Fixed"),
    ("V", "A_both", "Varying vs Size-both"),
    ("AV", "A_both", "Size+Varying vs Size-both"),
    ("H", "S_aniso", "Slope-chg vs Fixed"),
    ("AH", "A_both", "Size+Slope vs Size-both"),
]


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)


def _score_df(df: pd.DataFrame, obs: str) -> dict[str, float]:
    if obs == "s2n":
        y_true = df["S2n_true"].to_numpy(dtype=float)
        y_pred = df["S2n_pred"].to_numpy(dtype=float)
        y_std = df["S2n_gp_std"].to_numpy(dtype=float)
        y_err = df["S2n_exp_unc"].to_numpy(dtype=float)
    elif obs == "mass":
        y_true = df["residual"].to_numpy(dtype=float)
        y_pred = df["pred_mean"].to_numpy(dtype=float)
        y_std = df["pred_std"].to_numpy(dtype=float)
        y_err = df["B_exp_unc"].to_numpy(dtype=float)
    else:
        raise ValueError(obs)

    return evaluate_predictions(
        y_true,
        y_pred,
        y_std,
        y_err=y_err,
        region_series=df["region"] if "region" in df.columns else None,
        size_series=df["size_bin"] if "size_bin" in df.columns else None,
        past_magic_series=df["past_magic_zone"] if "past_magic_zone" in df.columns else None,
    )


def _pointwise_scores(df: pd.DataFrame, obs: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if obs == "s2n":
        yt = df["S2n_true"].to_numpy(dtype=float)
        yp = df["S2n_pred"].to_numpy(dtype=float)
        ts = total_predictive_std(df["S2n_gp_std"].to_numpy(dtype=float), df["S2n_exp_unc"].to_numpy(dtype=float))
    else:
        yt = df["residual"].to_numpy(dtype=float)
        yp = df["pred_mean"].to_numpy(dtype=float)
        ts = total_predictive_std(df["pred_std"].to_numpy(dtype=float), df["B_exp_unc"].to_numpy(dtype=float))
    return df["Z"].to_numpy(dtype=int), gaussian_crps(yt, yp, ts), gaussian_nlpd(yt, yp, ts)


def load_core_runs() -> dict[tuple[str, str, str], dict]:
    """Load and aggregate all cached Stage 1 `(split, theory, preset)` outputs across folds."""
    grouped: dict[tuple[str, str, str], dict] = {}
    if not CORE_DIR.exists():
        return grouped

    for meta_path in sorted(CORE_DIR.glob("*_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        split = meta["split"]
        theory = meta["theory"]
        preset = meta["preset"]
        prefix = meta_path.name[: -len("_meta.json")]
        mass_p = CORE_DIR / f"{prefix}_mass.csv"
        s2n_p = CORE_DIR / f"{prefix}_s2n.csv"
        if not (mass_p.exists() and s2n_p.exists()):
            continue

        key = (split, theory, preset)
        entry = grouped.setdefault(key, {"mass_parts": [], "s2n_parts": [], "folds": {}})
        entry["mass_parts"].append(pd.read_csv(mass_p))
        entry["s2n_parts"].append(pd.read_csv(s2n_p))

        # Support both new per-fold metas (`hyperparameters` at top level) and legacy multi-fold metas (`folds` dict)
        if "folds" in meta:
            entry["folds"].update(meta["folds"])
        else:
            fid = str(meta.get("fold", prefix))
            entry["folds"][fid] = {
                "n_train": meta.get("n_train"),
                "n_test_mass": meta.get("n_test_mass"),
                "n_test_s2n": meta.get("n_test_s2n"),
                "hyperparameters": meta.get("hyperparameters", {}),
            }

    runs: dict[tuple[str, str, str], dict] = {}
    for key, entry in grouped.items():
        mass_df = pd.concat(entry["mass_parts"], ignore_index=True).drop_duplicates(
            subset=["fold", "Z", "N"], keep="last"
        )
        s2n_df = pd.concat(entry["s2n_parts"], ignore_index=True).drop_duplicates(
            subset=["fold", "Z", "N"], keep="last"
        )
        runs[key] = {
            "meta": {"folds": entry["folds"]},
            "mass": mass_df,
            "s2n": s2n_df,
        }
    return runs


def summarize_core_runs(
    runs: dict[tuple[str, str, str], dict],
    core_theories: list[str],
    n_boot: int,
    boot_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build per-theory summaries and multi-theory chain-block bootstrap comparisons."""
    s2n_rows = []
    mass_rows = []

    for (split, theory, preset), payload in sorted(runs.items()):
        folds_meta = payload["meta"].get("folds", {})
        conv_rate = float(
            np.mean([1.0 if fd["hyperparameters"].get("converged", False) else 0.0 for fd in folds_meta.values()])
        ) if folds_meta else float("nan")
        mean_iter = float(
            np.mean([fd["hyperparameters"].get("n_iter", np.nan) for fd in folds_meta.values()])
        ) if folds_meta else float("nan")

        # Extract mean learned size exponents where present
        exps = {}
        for key in ("alpha_len", "alpha_amp", "alpha_par", "ell_Z", "ell_N", "n_params"):
            vals = [fd["hyperparameters"].get(key) for fd in folds_meta.values() if key in fd["hyperparameters"]]
            exps[key] = float(np.mean(vals)) if vals else float("nan")

        base_info = {
            "split": split,
            "theory": theory,
            "preset": preset,
            "is_core_theory": theory in core_theories,
            "conv_rate": conv_rate,
            "mean_iter": mean_iter,
            **exps,
        }
        s2n_rows.append({**base_info, **_score_df(payload["s2n"], "s2n")})
        mass_rows.append({**base_info, **_score_df(payload["mass"], "mass")})

    df_s2n = pd.DataFrame(s2n_rows)
    df_mass = pd.DataFrame(mass_rows)

    # Chain-block bootstrap across core modern theories
    boot_rows = []
    splits_present = sorted({k[0] for k in runs})
    for split in splits_present:
        for obs in ("s2n", "mass"):
            for mod_a, mod_b, label in PAIRWISE_COMPARISONS:
                # Use all core theories that have BOTH mod_a and mod_b cached
                shared = [
                    t for t in core_theories
                    if (split, t, mod_a) in runs and (split, t, mod_b) in runs
                ]
                if not shared:
                    continue

                for subset_name, mask_fn in (
                    ("all", lambda d: np.ones(len(d), dtype=bool)),
                    ("light", lambda d: d["size_bin"].to_numpy() == "light"),
                    ("medium", lambda d: d["size_bin"].to_numpy() == "medium"),
                    ("heavy", lambda d: d["size_bin"].to_numpy() == "heavy"),
                    ("past_N28", lambda d: d["past_magic_zone"].to_numpy() == "past_N28"),
                    ("past_N50_82_126", lambda d: d["past_magic_zone"].to_numpy() == "past_N50_82_126"),
                ):
                    zs_list, ca_list, cb_list, na_list, nb_list = [], [], [], [], []
                    for t in shared:
                        da = runs[(split, t, mod_a)][obs]
                        db = runs[(split, t, mod_b)][obs]
                        if len(da) != len(db):
                            continue
                        m = mask_fn(da)
                        if not np.any(m):
                            continue
                        za, ca, na = _pointwise_scores(da[m], obs)
                        _, cb, nb = _pointwise_scores(db[m], obs)
                        zs_list.append(za)
                        ca_list.append(ca)
                        cb_list.append(cb)
                        na_list.append(na)
                        nb_list.append(nb)

                    if not zs_list:
                        continue
                    res = chain_block_bootstrap_comparison(
                        np.concatenate(zs_list),
                        np.concatenate(ca_list),
                        np.concatenate(cb_list),
                        np.concatenate(na_list),
                        np.concatenate(nb_list),
                        n_boot=n_boot,
                        seed=boot_seed,
                    )
                    boot_rows.append(
                        {
                            "split": split,
                            "observable": obs,
                            "region": subset_name,
                            "model_a": mod_a,
                            "model_b": mod_b,
                            "label": label,
                            "n_theories": len(shared),
                            "theories": ",".join(shared),
                            **res,
                        }
                    )

    df_boot = pd.DataFrame(boot_rows)
    return df_s2n, df_mass, df_boot


def plot_size_calibration(df_sum: pd.DataFrame, split: str, obs: str, out_path: Path) -> None:
    """Compare 95% coverage across size bins & magic zones for key models (core theory mean)."""
    sub = df_sum[(df_sum["split"] == split) & (df_sum["is_core_theory"])]
    if sub.empty:
        return

    models = [m for m in ("S_aniso", "A_len", "A_amp", "A_both", "V", "AV") if m in set(sub["preset"])]
    if not models:
        return
    avg = sub.groupby("preset").mean(numeric_only=True).reindex(models)

    regions = [
        ("size_light_cov_95", "Light (A < 60)"),
        ("size_medium_cov_95", "Medium (60–119)"),
        ("size_heavy_cov_95", "Heavy (A ≥ 120)"),
        ("past_N28_cov_95", "Past N=28"),
        ("past_N50_82_126_cov_95", "Past N=50/82/126"),
    ]
    colors = {
        "S_aniso": "#666666",
        "A_len": "#56B4E9",
        "A_amp": "#E69F00",
        "A_both": "#0072B2",
        "V": "#D55E00",
        "AV": "#009E73",
    }

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
    y_pos = np.arange(len(regions))
    offsets = np.linspace(-0.28, 0.28, len(models))

    for m, dy in zip(models, offsets):
        vals = [avg.loc[m, col] * 100.0 if col in avg.columns else np.nan for col, _ in regions]
        ax.scatter(vals, y_pos + dy, s=65, label=m, color=colors.get(m, "#333333"), zorder=4)

    ax.axvline(95.0, color="#222222", linestyle="--", linewidth=1.2, label="Nominal 95%")
    ax.set_yticks(y_pos, [lbl for _, lbl in regions])
    ax.invert_yaxis()
    ax.set_xlim(45, 103)
    ax.set_xlabel("Empirical 95% Interval Coverage (%)")
    ax.set_title(f"Exp 03 Regional 95% Calibration ({split} | {obs.upper()} | core theory mean)", fontweight="bold")
    ax.legend(frameon=False, ncol=4, loc="lower left")
    _style_ax(ax)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_crps_forest(df_boot: pd.DataFrame, split: str, obs: str, out_path: Path) -> None:
    """Forest plot of chain-block bootstrap CRPS % change (negative = Model A wins)."""
    sub = df_boot[
        (df_boot["split"] == split) & (df_boot["observable"] == obs) & (df_boot["region"] == "all")
    ]
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(sub) + 1.8), dpi=200)
    y = np.arange(len(sub))
    pts = sub["crps_pct"].to_numpy()
    lo = sub["crps_pct_lo"].to_numpy()
    hi = sub["crps_pct_hi"].to_numpy()
    labels = sub["label"].tolist()

    for i in range(len(sub)):
        sig_better = hi[i] < 0
        sig_worse = lo[i] > 0
        col = "#0072B2" if sig_better else ("#D55E00" if sig_worse else "#666666")
        ax.errorbar(
            pts[i],
            y[i],
            xerr=[[pts[i] - lo[i]], [hi[i] - pts[i]]],
            fmt="o",
            color=col,
            elinewidth=2.0,
            capsize=3.5,
            markersize=6.5,
            zorder=4,
        )
        ax.text(
            hi[i] + 0.4,
            y[i],
            f"{pts[i]:+.1f}% [{lo[i]:+.1f}, {hi[i]:+.1f}]",
            va="center",
            fontsize=8.5,
            color="#333333",
        )

    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("CRPS % Change (negative = first model better; 95% chain-block CI)")
    ax.set_title(f"Exp 03 Pairwise CRPS Comparison ({split} | {obs.upper()})", fontweight="bold")
    _style_ax(ax)

    # Pad right xlim for text annotations
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin - 1.0, xmax + max(4.0, 0.35 * (xmax - xmin)))
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_decomposition(df_sum: pd.DataFrame, split: str, obs: str, out_path: Path) -> None:
    """Focused 2-panel plot isolating amplitude vs. length-scale size scaling."""
    sub = df_sum[(df_sum["split"] == split) & (df_sum["is_core_theory"])]
    order = [m for m in ("S_aniso", "A_len", "A_amp", "A_both", "V", "AV") if m in set(sub["preset"])]
    if len(order) < 2:
        return
    avg = sub.groupby("preset").mean(numeric_only=True).reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)
    x = np.arange(len(order))

    axes[0].bar(x, avg["crps_mev"] * 1000.0, color="#3B75AF", width=0.58)
    axes[0].set_xticks(x, order, rotation=20)
    axes[0].set_ylabel("Mean CRPS (keV)")
    axes[0].set_title(f"Overall CRPS ({obs.upper()}, lower is better)")
    _style_ax(axes[0])

    axes[1].bar(x, avg["nlpd"], color="#D95F02", width=0.58)
    axes[1].set_xticks(x, order, rotation=20)
    axes[1].set_ylabel("Mean NLPD (nats)")
    axes[1].set_title(f"Overall NLPD ({obs.upper()}, lower is better)")
    _style_ax(axes[1])

    fig.suptitle(f"Size Decomposition: Length vs. Amplitude vs. Local Varying ({split})", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_core_report(
    df_s2n: pd.DataFrame,
    df_mass: pd.DataFrame,
    df_boot: pd.DataFrame,
    out_path: Path,
) -> None:
    lines = [
        "# Experiment 03: Non-Stationary GP Models & Physics Ablations",
        "",
        "Model hierarchy: `S_iso` (isotropic), `S_aniso` (fixed separate $\\ell_Z, \\ell_N$),",
        "`A_len` (size length-scale only), `A_amp` (size amplitude only), `A_both` (size length + amplitude),",
        "`V` (50-knot local varying $\\ell(Z,N)$), `AV` (size + varying), `H` (magic slope change), `AH` (size + slope).",
        "",
    ]

    for obs_label, df_sum, obs_key in (
        ("Two-Neutron Separation Energies ($S_{2n}$, correlated covariance)", df_s2n, "s2n"),
        ("Binding Energies / Masses $B(Z, N)$", df_mass, "mass"),
    ):
        if df_sum.empty:
            continue
        lines.append(f"## {obs_label}")
        lines.append("")
        for split in sorted(df_sum["split"].unique()):
            core_sub = df_sum[(df_sum["split"] == split) & (df_sum["is_core_theory"])]
            if core_sub.empty:
                continue
            theories_used = sorted(core_sub["theory"].unique())
            lines.append(f"### Split: `{split}` (average over core theories: {', '.join(t.upper() for t in theories_used)})")
            lines.append("")
            lines.append(
                "| Model | Params | Conv | RMSE (keV) | CRPS (keV) | NLPD | Width (keV) | "
                "Cov68 | Cov95 | Light 95% | Med 95% | Heavy 95% | Past N=28 95% | Past 50/82/126 95% |"
            )
            lines.append(
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            )
            avg = core_sub.groupby("preset").mean(numeric_only=True)
            for preset in ("S_iso", "S_aniso", "A_len", "A_amp", "A_both", "V", "AV", "H", "AH"):
                if preset not in avg.index:
                    continue
                r = avg.loc[preset]
                lines.append(
                    f"| **{preset}** | {r['n_params']:.0f} | {r['conv_rate']*100:.0f}% | "
                    f"{r['rmse_kev']:.1f} | {r['crps_mev']*1000:.1f} | {r['nlpd']:+.3f} | "
                    f"{r['mean_std_mev']*1000:.1f} | {r['cov_68']*100:.1f}% | {r['cov_95']*100:.1f}% | "
                    f"{r['size_light_cov_95']*100:.1f}% | {r['size_medium_cov_95']*100:.1f}% | "
                    f"{r['size_heavy_cov_95']*100:.1f}% | {r['past_N28_cov_95']*100:.1f}% | "
                    f"{r['past_N50_82_126_cov_95']*100:.1f}% |"
                )
            lines.append("")

            bsub = df_boot[
                (df_boot["split"] == split) & (df_boot["observable"] == obs_key) & (df_boot["region"] == "all")
            ]
            if not bsub.empty:
                lines.append("#### Pairwise Chain-Block Bootstrap (95% CI, negative = first model better)")
                lines.append("")
                lines.append("| Comparison | CRPS % Change [95% CI] | NLPD Diff [95% CI] | Chains |")
                lines.append("| :--- | :---: | :---: | ---: |")
                for _, br in bsub.iterrows():
                    lines.append(
                        f"| {br['label']} | {br['crps_pct']:+.2f}% [{br['crps_pct_lo']:+.2f}, {br['crps_pct_hi']:+.2f}] | "
                        f"{br['nlpd_diff']:+.3f} [{br['nlpd_diff_lo']:+.3f}, {br['nlpd_diff_hi']:+.3f}] | "
                        f"{int(br['n_chains'])} |"
                    )
                lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_sensitivity(out_md: Path) -> None:
    """Aggregate per-fold Stage 2 sensitivity runs (kernels, datacut, convergence) into Markdown."""
    if not SENS_DIR.exists():
        return

    lines = ["# Experiment 03: Appendix Sensitivity & Convergence Checks", ""]
    found_any = False

    for check_name in ("kernels", "datacut", "convergence"):
        cdir = SENS_DIR / check_name
        if not cdir.exists():
            continue

        grouped: dict[tuple[str, str, str, str], dict] = {}
        for meta_p in sorted(cdir.glob("*_meta.json")):
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            prefix = meta_p.name[: -len("_meta.json")]
            s2n_p = cdir / f"{prefix}_s2n.csv"
            if not s2n_p.exists():
                continue

            variant = meta.get("variant")
            if not variant:
                variant = (
                    meta["kernel_type"]
                    if check_name == "kernels"
                    else (f"it{meta['maxiter']}" if check_name == "convergence" else prefix.split("__")[2])
                )
            key = (meta["split"], meta["theory"], str(variant), meta["preset"])
            entry = grouped.setdefault(key, {"s2n_parts": [], "hps": []})
            entry["s2n_parts"].append(pd.read_csv(s2n_p))
            if "folds" in meta:
                entry["hps"].extend([fd["hyperparameters"] for fd in meta["folds"].values()])
            elif "hyperparameters" in meta:
                entry["hps"].append(meta["hyperparameters"])

        rows = []
        for (split, theory, variant, preset), entry in sorted(grouped.items()):
            df_s = pd.concat(entry["s2n_parts"], ignore_index=True).drop_duplicates(
                subset=["fold", "Z", "N"], keep="last"
            )
            sc = _score_df(df_s, "s2n")
            hps = entry["hps"]
            conv_rate = float(np.mean([1.0 if h.get("converged", False) else 0.0 for h in hps])) if hps else float("nan")
            mean_it = float(np.mean([h.get("n_iter", np.nan) for h in hps])) if hps else float("nan")
            rows.append(
                {
                    "split": split,
                    "theory": theory,
                    "variant": variant,
                    "preset": preset,
                    "conv_rate": conv_rate,
                    "mean_iter": mean_it,
                    **sc,
                }
            )
        if not rows:
            continue
        found_any = True
        df_c = pd.DataFrame(rows)
        avg = df_c.groupby(["variant", "preset"]).mean(numeric_only=True).reset_index()

        lines.append(f"## Check: `{check_name}` (averaged over {df_c['theory'].nunique()} theories, $S_{{2n}}$)")
        lines.append("")
        lines.append("| Variant | Model | Conv | Iter | RMSE (keV) | CRPS (keV) | NLPD | Cov68 | Cov95 | Light 95% | Heavy 95% |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in avg.iterrows():
            lines.append(
                f"| {r['variant']} | **{r['preset']}** | {r['conv_rate']*100:.0f}% | {r['mean_iter']:.0f} | "
                f"{r['rmse_kev']:.1f} | {r['crps_mev']*1000:.1f} | {r['nlpd']:+.3f} | "
                f"{r['cov_68']*100:.1f}% | {r['cov_95']*100:.1f}% | "
                f"{r['size_light_cov_95']*100:.1f}% | {r['size_heavy_cov_95']*100:.1f}% |"
            )
        lines.append("")

    if found_any:
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    core_theories = list(cfg["data"]["core_theories"])
    n_boot = int(cfg["analysis"]["n_bootstrap"])
    boot_seed = int(cfg["analysis"]["bootstrap_seed"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    runs = load_core_runs()
    if not runs:
        print(f"No Stage 1 cached runs found in {CORE_DIR.relative_to(PROJECT_ROOT)}. Run 01_run_core_models.py first.")
    else:
        print(f"Loaded {len(runs)} cached Stage 1 runs. Computing summaries & chain-block bootstrap...")
        df_s2n, df_mass, df_boot = summarize_core_runs(runs, core_theories, n_boot, boot_seed)
        df_s2n.to_csv(RESULTS_DIR / "summary_s2n.csv", index=False)
        df_mass.to_csv(RESULTS_DIR / "summary_mass.csv", index=False)
        df_boot.to_csv(RESULTS_DIR / "pairwise_bootstrap.csv", index=False)
        write_core_report(df_s2n, df_mass, df_boot, RESULTS_DIR / "report.md")

        for split in sorted(df_s2n["split"].unique()):
            for obs, df_sum in (("s2n", df_s2n), ("mass", df_mass)):
                plot_size_calibration(
                    df_sum, split, obs, FIG_DIR / f"exp03_size_calibration_{split}_{obs}.png"
                )
                plot_crps_forest(
                    df_boot, split, obs, FIG_DIR / f"exp03_crps_forest_{split}_{obs}.png"
                )
                plot_decomposition(
                    df_sum, split, obs, FIG_DIR / f"exp03_decomposition_{split}_{obs}.png"
                )
        print(f"Core report & figures written to {RESULTS_DIR.relative_to(PROJECT_ROOT)}")

    analyze_sensitivity(RESULTS_DIR / "sensitivity_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
