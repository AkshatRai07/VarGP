#!/usr/bin/env python3
"""Stage 2 of Experiment 06: Verify SHA-256 seal, unseal AME2026, and evaluate.

Requires explicit `--unseal-ame2026` flag. Verifies every frozen prediction file
against `results/exp06_ame2026_blind/seal_manifest.json` before reading
`data/blind/ame2026/mass_1.mas26.txt` read-only.

Evaluation cohorts:
  1. PRIMARY (`strictly_new`):
     - Mass B(Z, N): Z >= 8, N >= 8, NOT experimentally measured in AME2020
       (absent or `#` extrapolated), and experimentally measured with
       sigma_exp < 100 keV in AME2026.
     - S2n(Z, N): both (Z, N) and (Z, N-2) experimentally measured with
       sigma_exp < 100 keV in AME2026, and >= 1 of the two is in `strictly_new`
       (captures both neutron-rich and proton-rich new S2n measurements).
  2. SECONDARY (`refined_from_noisy`):
     - Nuclei measured in AME2020 with sigma_exp >= 100 keV (excluded from
       training) that improved to sigma_exp < 100 keV in AME2026.

Also verifies `results/exp05_dripline_and_catalogue/prospective_catalogue.csv`
directly against the strictly-new AME2026 nuclei!
"""

from __future__ import annotations

import argparse
import hashlib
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
from scipy.stats import halfnorm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_ame
from src.data.splits import annotate_regions
from src.evaluation.metrics import (
    _core_metrics,
    chain_block_bootstrap_comparison,
    gaussian_crps,
    gaussian_nlpd,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, tot_std: np.ndarray) -> dict[str, float]:
    """Compute core accuracy & proper-scoring metrics with CRPS in keV."""
    m = _core_metrics(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float), np.asarray(tot_std, dtype=float))
    m["crps_kev"] = float(m["crps_mev"] * 1000.0)
    return m

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp06_ame2026_blind"
FROZEN_DIR = RESULTS_DIR / "frozen"
FIG_DIR = RESULTS_DIR / "figures"
EXP05_CAT_PATH = PROJECT_ROOT / "results" / "exp05_dripline_and_catalogue" / "prospective_catalogue.csv"
EXP05_WAIT_PATH = PROJECT_ROOT / "results" / "exp05_dripline_and_catalogue" / "waiting_point_targets.csv"
EXP05_TOP20_PATH = PROJECT_ROOT / "results" / "exp05_dripline_and_catalogue" / "top20_targets.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_seal(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        raise SystemExit("Seal manifest not found! Run `01_fit_and_freeze.py` first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("sha256", {})
    if not expected:
        raise SystemExit("Seal manifest contains no SHA-256 entries.")

    mismatches = []
    for rel, exp_hash in expected.items():
        fpath = RESULTS_DIR / rel
        if not fpath.exists():
            mismatches.append(f"MISSING: {rel}")
            continue
        got = sha256_file(fpath)
        if got != exp_hash:
            mismatches.append(f"MISMATCH: {rel} (expected {exp_hash[:12]}..., got {got[:12]}...)")
    if mismatches:
        raise SystemExit("SHA-256 seal verification FAILED:\n  " + "\n  ".join(mismatches))
    print(f"SHA-256 seal VERIFIED ({len(expected)} frozen files intact, sealed {manifest['sealed_utc']}).", flush=True)
    return manifest


def build_ame2026_cohorts(cfg: dict) -> dict[str, pd.DataFrame]:
    """Identify strictly-new and refined AME2026 experimental masses and S2n pairs."""
    dcfg = cfg["data"]
    cut = dict(z_min=int(dcfg["z_min"]), n_min=int(dcfg["n_min"]))
    unc_cut = float(dcfg["max_exp_unc_kev"])

    ame20_all = load_ame("2020", measured_only=True, max_exp_unc_kev=None, **cut)
    ame20_train = load_ame("2020", measured_only=True, max_exp_unc_kev=unc_cut, **cut)
    ame26_clean = load_ame("2026", measured_only=True, max_exp_unc_kev=unc_cut, allow_blind=True, **cut)

    meas20_set = set(zip(ame20_all["Z"].astype(int), ame20_all["N"].astype(int)))
    train20_set = set(zip(ame20_train["Z"].astype(int), ame20_train["N"].astype(int)))
    edge20 = ame20_all.groupby("Z")["N"].agg(["min", "max"])

    # Classify AME2026 clean nuclei
    keys26 = list(zip(ame26_clean["Z"].astype(int), ame26_clean["N"].astype(int)))
    ame26_clean = ame26_clean.copy()
    ame26_clean["was_measured_2020"] = [k in meas20_set for k in keys26]
    ame26_clean["was_train_2020"] = [k in train20_set for k in keys26]

    strictly_new_mass = ame26_clean[~ame26_clean["was_measured_2020"]].copy()
    refined_mass = ame26_clean[ame26_clean["was_measured_2020"] & (~ame26_clean["was_train_2020"])].copy()

    def _add_side(df: pd.DataFrame) -> pd.DataFrame:
        out = df.merge(edge20, left_on="Z", right_index=True, how="left")
        out["side"] = np.where(
            out["max"].isna(),
            "new_Z",
            np.where(out["N"] > out["max"], "n_rich", np.where(out["N"] < out["min"], "p_rich", "interior")),
        )
        out["d_beyond_N"] = np.where(
            out["side"] == "n_rich",
            out["N"] - out["max"],
            np.where(out["side"] == "p_rich", out["min"] - out["N"], 0.0),
        )
        out = annotate_regions(out)
        return out.drop(columns=["min", "max"]).reset_index(drop=True)

    strictly_new_mass = _add_side(strictly_new_mass)
    refined_mass = _add_side(refined_mass)

    # Build AME2026 S2n pairs (both partners clean measured < 100 keV in AME2026)
    new_set = set(zip(strictly_new_mass["Z"].astype(int), strictly_new_mass["N"].astype(int)))
    ref_set = set(zip(refined_mass["Z"].astype(int), refined_mass["N"].astype(int)))

    p26 = ame26_clean[["Z", "N", "B_exp", "B_exp_unc"]].copy()
    prev = p26.assign(N=p26["N"] + 2).rename(columns={"B_exp": "B_prev", "B_exp_unc": "u_prev"})
    s2n_all = ame26_clean[["Z", "N", "A", "parity", "B_exp", "B_exp_unc"]].merge(prev, on=["Z", "N"])
    s2n_all["S2n_exp"] = s2n_all["B_exp"] - s2n_all["B_prev"]
    s2n_all["S2n_exp_unc"] = np.hypot(s2n_all["B_exp_unc"], s2n_all["u_prev"])

    k_i = list(zip(s2n_all["Z"].astype(int), s2n_all["N"].astype(int)))
    k_j = list(zip(s2n_all["Z"].astype(int), (s2n_all["N"] - 2).astype(int)))
    i_new = np.array([k in new_set for k in k_i])
    j_new = np.array([k in new_set for k in k_j])
    i_ref = np.array([k in ref_set for k in k_i])
    j_ref = np.array([k in ref_set for k in k_j])
    i_tr = np.array([k in train20_set for k in k_i])
    j_tr = np.array([k in train20_set for k in k_j])

    strictly_new_s2n = _add_side(s2n_all[i_new | j_new].copy())
    refined_s2n = _add_side(s2n_all[(~(i_new | j_new)) & (i_ref | j_ref) & (~(i_tr & j_tr))].copy())

    return {
        "ame20_train": ame20_train,
        "ame20_all": ame20_all,
        "ame26_clean": ame26_clean,
        "strictly_new_mass": strictly_new_mass,
        "strictly_new_s2n": strictly_new_s2n,
        "refined_mass": refined_mass,
        "refined_s2n": refined_s2n,
    }


def eval_merged(df: pd.DataFrame, obs: str) -> dict[str, float]:
    """Evaluate predictions against AME2026 with exact experimental uncertainty propagation."""
    if df.empty:
        return {}
    if obs == "mass":
        y_true = df["B_exp"].to_numpy(dtype=float)
        y_pred = df["B_pred"].to_numpy(dtype=float)
        sig_tot = np.hypot(df["sigma_B"].to_numpy(dtype=float), df["B_exp_unc"].to_numpy(dtype=float))
        y_bare = df["B_th"].to_numpy(dtype=float)
    else:
        y_true = df["S2n_exp"].to_numpy(dtype=float)
        y_pred = df["S2n_pred"].to_numpy(dtype=float)
        sig_p = df["sigma_S2n"].to_numpy(dtype=float)
        case = df["case"].to_numpy()
        # Exact experimental variance without double-counting AME2020 partner variance already in Case B/C
        u_i = df["B_exp_unc"].to_numpy(dtype=float)
        u_j = df["u_prev"].to_numpy(dtype=float)
        u_add2 = np.where(case == "A", u_i**2 + u_j**2, np.where(case == "B", u_i**2, u_j**2))
        sig_tot = np.sqrt(sig_p**2 + u_add2)
        y_bare = df["S2n_th"].to_numpy(dtype=float)

    m = compute_metrics(y_true, y_pred, sig_tot)
    m["bare_rmse_kev"] = float(np.sqrt(np.mean((y_true - y_bare) ** 2)) * 1000.0)
    m["median_sig_kev"] = float(np.median(sig_tot) * 1000.0)
    return m


def evaluate_all_models(
    cohorts: dict[str, pd.DataFrame],
    theories: list[str],
    presets: list[str],
    cohort_name: str,
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], pd.DataFrame]]:
    """Score every frozen (theory, preset) + 6-family consensus on `cohort_name`."""
    rows = []
    merged_cache: dict[tuple[str, str, str], pd.DataFrame] = {}

    for obs, key in (("s2n", f"{cohort_name}_s2n"), ("mass", f"{cohort_name}_mass")):
        truth = cohorts[key]
        for preset in presets:
            for th in [*theories, "consensus"]:
                fpath = FROZEN_DIR / f"{th}__{preset}_{obs}.csv.gz"
                if not fpath.exists():
                    continue
                pred = pd.read_csv(fpath)
                if th == "consensus":
                    pred = pred[pred["n_theories"] == len(theories)].copy()
                m_df = truth.merge(pred.drop(columns=["A", "parity"], errors="ignore"), on=["Z", "N"])
                if m_df.empty:
                    continue
                merged_cache[(obs, th, preset)] = m_df

                # Overall + size bins + neutron/proton side
                slices = [
                    ("all", m_df),
                    ("light", m_df[m_df["size_bin"] == "light"]),
                    ("medium", m_df[m_df["size_bin"] == "medium"]),
                    ("heavy", m_df[m_df["size_bin"] == "heavy"]),
                    ("n_rich", m_df[m_df["side"] == "n_rich"]),
                    ("p_rich", m_df[m_df["side"] == "p_rich"]),
                ]
                for sl_name, sub in slices:
                    if sub.empty:
                        continue
                    met = eval_merged(sub, obs)
                    rows.append(
                        {
                            "cohort": cohort_name,
                            "obs": obs,
                            "theory": th,
                            "preset": preset,
                            "slice": sl_name,
                            **met,
                        }
                    )
    return pd.DataFrame(rows), merged_cache


def compute_pooled_bootstrap(
    merged_cache: dict[tuple[str, str, str], pd.DataFrame],
    theories: list[str],
    baseline: str,
    champion: str,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Chain-block bootstrap comparing champion vs. baseline across theories + consensus."""
    rows = []
    for obs in ("s2n", "mass"):
        for mode in ("pooled_6theories", "consensus"):
            parts_b, parts_c = [], []
            src_list = theories if mode == "pooled_6theories" else ["consensus"]
            for th in src_list:
                if (obs, th, baseline) not in merged_cache or (obs, th, champion) not in merged_cache:
                    continue
                db = merged_cache[(obs, th, baseline)]
                dc = merged_cache[(obs, th, champion)]
                cols = ["Z", "N", "size_bin", "side"]
                if obs == "mass":
                    both = db[cols + ["B_exp", "B_exp_unc", "B_pred", "sigma_B"]].merge(
                        dc[["Z", "N", "B_pred", "sigma_B"]], on=["Z", "N"], suffixes=("_b", "_c")
                    )
                    both["y_true"] = both["B_exp"]
                    both["pred_b"], both["pred_c"] = both["B_pred_b"], both["B_pred_c"]
                    both["sig_b"] = np.hypot(both["sigma_B_b"], both["B_exp_unc"])
                    both["sig_c"] = np.hypot(both["sigma_B_c"], both["B_exp_unc"])
                else:
                    both = db[cols + ["S2n_exp", "B_exp_unc", "u_prev", "case", "S2n_pred", "sigma_S2n"]].merge(
                        dc[["Z", "N", "S2n_pred", "sigma_S2n"]], on=["Z", "N"], suffixes=("_b", "_c")
                    )
                    u_add2 = np.where(
                        both["case"] == "A",
                        both["B_exp_unc"] ** 2 + both["u_prev"] ** 2,
                        np.where(both["case"] == "B", both["B_exp_unc"] ** 2, both["u_prev"] ** 2),
                    )
                    both["y_true"] = both["S2n_exp"]
                    both["pred_b"], both["pred_c"] = both["S2n_pred_b"], both["S2n_pred_c"]
                    both["sig_b"] = np.sqrt(both["sigma_S2n_b"] ** 2 + u_add2)
                    both["sig_c"] = np.sqrt(both["sigma_S2n_c"] ** 2 + u_add2)
                parts_b.append(both)
            if not parts_b:
                continue
            df = pd.concat(parts_b, ignore_index=True)

            for sl_name, sub in (
                ("all", df),
                ("light", df[df["size_bin"] == "light"]),
                ("medium", df[df["size_bin"] == "medium"]),
                ("heavy", df[df["size_bin"] == "heavy"]),
                ("n_rich", df[df["side"] == "n_rich"]),
                ("p_rich", df[df["side"] == "p_rich"]),
            ):
                if len(sub) < 3 or sub["Z"].nunique() < 2:
                    continue
                yt = sub["y_true"].to_numpy(dtype=float)
                crps_c = gaussian_crps(yt, sub["pred_c"].to_numpy(dtype=float), sub["sig_c"].to_numpy(dtype=float))
                crps_b = gaussian_crps(yt, sub["pred_b"].to_numpy(dtype=float), sub["sig_b"].to_numpy(dtype=float))
                nlpd_c = gaussian_nlpd(yt, sub["pred_c"].to_numpy(dtype=float), sub["sig_c"].to_numpy(dtype=float))
                nlpd_b = gaussian_nlpd(yt, sub["pred_b"].to_numpy(dtype=float), sub["sig_b"].to_numpy(dtype=float))
                res = chain_block_bootstrap_comparison(
                    sub["Z"].to_numpy(),
                    crps_c,
                    crps_b,
                    nlpd_c,
                    nlpd_b,
                    n_boot=n_boot,
                    seed=seed,
                )
                rows.append({"obs": obs, "mode": mode, "slice": sl_name, "n_obs": len(sub), **res})
    return pd.DataFrame(rows)


def evaluate_exp05_catalogue(cohorts: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Directly verify exp05's prospective_catalogue.csv against strictly-new AME2026 nuclei."""
    if not EXP05_CAT_PATH.exists():
        return pd.DataFrame(), pd.DataFrame()
    cat = pd.read_csv(EXP05_CAT_PATH)

    rows = []
    # Mass check
    mm = cohorts["strictly_new_mass"].merge(cat.drop(columns=["A", "parity", "side", "d_beyond_N"], errors="ignore"), on=["Z", "N"])
    if not mm.empty:
        met = compute_metrics(
            mm["B_exp"].to_numpy(),
            mm["B_pred"].to_numpy(),
            np.hypot(mm["sigma_B_68"].to_numpy(), mm["B_exp_unc"].to_numpy()),
        )
        rows.append({"obs": "mass", "subset": "exp05_catalogue_all", **met})
        for flg, lbl in ((False, "calm_beta2"), (True, "high_dbeta2_flag")):
            sub = mm[mm["high_dbeta2_flag"] == flg]
            if not sub.empty:
                m2 = compute_metrics(
                    sub["B_exp"].to_numpy(),
                    sub["B_pred"].to_numpy(),
                    np.hypot(sub["sigma_B_68"].to_numpy(), sub["B_exp_unc"].to_numpy()),
                )
                rows.append({"obs": "mass", "subset": lbl, **m2})

    # S2n check (catalogue lists S2n_pred for (Z, N) - (Z, N-2))
    ms = cohorts["strictly_new_s2n"].merge(cat.drop(columns=["A", "parity", "side", "d_beyond_N"], errors="ignore"), on=["Z", "N"])
    if not ms.empty:
        met = compute_metrics(
            ms["S2n_exp"].to_numpy(),
            ms["S2n_pred"].to_numpy(),
            np.hypot(ms["sigma_S2n_68"].to_numpy(), ms["S2n_exp_unc"].to_numpy()),
        )
        rows.append({"obs": "s2n", "subset": "exp05_catalogue_all", **met})

    # Check if any exp05 waiting-point or top-20 targets were measured in AME2026!
    hits = []
    for label, path in (("waiting_point_target", EXP05_WAIT_PATH), ("top20_target", EXP05_TOP20_PATH)):
        if not path.exists():
            continue
        tdf = pd.read_csv(path)
        hm = cohorts["strictly_new_mass"].merge(tdf.drop(columns=["A", "parity", "side", "d_beyond_N"], errors="ignore"), on=["Z", "N"])
        for _, r in hm.iterrows():
            hits.append(
                {
                    "list": label,
                    "Z": int(r["Z"]),
                    "N": int(r["N"]),
                    "A": int(r["A"]),
                    "B_exp_2026": float(r["B_exp"]),
                    "B_pred_exp05": float(r["B_pred"]),
                    "err_kev": float((r["B_exp"] - r["B_pred"]) * 1000.0),
                    "sigma_B_95_kev": float(r["sigma_B_95"] * 1000.0),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(hits)


# ---------------------------------------------------------------------------
# Publication Figures
# ---------------------------------------------------------------------------
def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25)


def plot_primary_summary(df: pd.DataFrame, theories: list[str], baseline: str, champion: str, out_path: Path) -> None:
    """Fig 1: Primary head-to-head S_aniso vs A_both on AME2026 (Cov95 + CRPS by mass bin)."""
    sub = df[(df["cohort"] == "strictly_new") & (df["theory"].isin(theories)) & (df["preset"].isin([baseline, champion]))]
    bins = ["light", "medium", "heavy", "all"]
    labels = ["Light\n(A<60)", "Medium\n(60–119)", "Heavy\n(A≥120)", "All"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=200)
    x = np.arange(len(bins))
    w = 0.36

    for r_idx, (obs, obs_lbl) in enumerate([("s2n", "Two-Neutron Separation Energy ($S_{2n}$)"), ("mass", "Binding Energy ($B$)") ]):
        o = sub[sub["obs"] == obs].groupby(["preset", "slice"], as_index=False)[["cov_95", "crps_kev"]].mean()
        cov_b = [float(o[(o["preset"] == baseline) & (o["slice"] == b)]["cov_95"].iloc[0]) * 100 if not o[(o["preset"] == baseline) & (o["slice"] == b)].empty else np.nan for b in bins]
        cov_c = [float(o[(o["preset"] == champion) & (o["slice"] == b)]["cov_95"].iloc[0]) * 100 if not o[(o["preset"] == champion) & (o["slice"] == b)].empty else np.nan for b in bins]
        crps_b = [float(o[(o["preset"] == baseline) & (o["slice"] == b)]["crps_kev"].iloc[0]) if not o[(o["preset"] == baseline) & (o["slice"] == b)].empty else np.nan for b in bins]
        crps_c = [float(o[(o["preset"] == champion) & (o["slice"] == b)]["crps_kev"].iloc[0]) if not o[(o["preset"] == champion) & (o["slice"] == b)].empty else np.nan for b in bins]

        ax0, ax1 = axes[r_idx]
        ax0.bar(x - w / 2, cov_b, w, color="#999999", label=baseline)
        ax0.bar(x + w / 2, cov_c, w, color="#0072B2", label=champion)
        ax0.axhline(95.0, color="#222222", linestyle="--", linewidth=1.3, label="Nominal 95%")
        ax0.set_xticks(x)
        ax0.set_xticklabels(labels)
        ax0.set_ylim(45, 105)
        ax0.set_ylabel("Empirical 95% Coverage (%)")
        ax0.set_title(f"{obs_lbl}: Calibration", fontweight="bold")
        for xi, vb, vc in zip(x, cov_b, cov_c):
            if np.isfinite(vb):
                ax0.text(xi - w / 2, vb + 1.2, f"{vb:.0f}%", ha="center", va="bottom", fontsize=8)
            if np.isfinite(vc):
                ax0.text(xi + w / 2, vc + 1.2, f"{vc:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#005587")
        if r_idx == 0:
            ax0.legend(frameon=False, loc="lower right")
        _style_ax(ax0)

        ax1.bar(x - w / 2, crps_b, w, color="#999999", label=baseline)
        ax1.bar(x + w / 2, crps_c, w, color="#0072B2", label=champion)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylabel("Mean CRPS (keV, lower is better)")
        ax1.set_title(f"{obs_lbl}: Proper Score (CRPS)", fontweight="bold")
        ymax = float(np.nanmax(crps_b + crps_c)) if np.any(np.isfinite(crps_b + crps_c)) else 1.0
        for xi, vb, vc in zip(x, crps_b, crps_c):
            if np.isfinite(vb) and np.isfinite(vc) and vb > 0:
                pct = 100.0 * (vc - vb) / vb
                ax1.text(xi + w / 2, vc + ymax * 0.02, f"{pct:+.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#005587")
        ax1.set_ylim(0, ymax * 1.18)
        if r_idx == 0:
            ax1.legend(frameon=False)
        _style_ax(ax1)

    fig.suptitle("Exp 06 Prospective AME2020 → AME2026 Evaluation (6 Independent Families)", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_all_models_ablation(df: pd.DataFrame, theories: list[str], presets: list[str], out_path: Path) -> None:
    """Fig 2: All 9 GP presets on strictly-new AME2026 S2n and Mass."""
    sub = df[(df["cohort"] == "strictly_new") & (df["theory"].isin(theories)) & (df["slice"] == "all")]
    present = [p for p in presets if p in set(sub["preset"])]
    if len(present) < 2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=200)
    y = np.arange(len(present))

    for ax, obs, title in (
        (axes[0], "s2n", "AME2026 Strictly-New $S_{2n}$ (CRPS)"),
        (axes[1], "mass", "AME2026 Strictly-New Masses $B$ (CRPS)"),
    ):
        g = sub[sub["obs"] == obs].groupby("preset")[["crps_kev", "cov_95"]].mean().reindex(present)
        colors = [
            "#0072B2" if p == "A_both" else ("#56B4E9" if p.startswith("A_") else ("#999999" if p.startswith("S_") else "#D55E00"))
            for p in present
        ]
        ax.barh(y, g["crps_kev"], color=colors, height=0.68)
        ax.set_yticks(y)
        ax.set_yticklabels(present)
        ax.invert_yaxis()
        ax.set_xlabel("Mean CRPS across 6 families (keV, lower is better)")
        ax.set_title(title, fontweight="bold")
        max_v = float(g["crps_kev"].max())
        for yi, (crps, cov) in enumerate(zip(g["crps_kev"], g["cov_95"])):
            ax.text(crps + max_v * 0.015, yi, f"{crps:.1f} keV  (cov95={cov*100:.1f}%)", va="center", fontsize=8.3)
        ax.set_xlim(0, max_v * 1.42)
        _style_ax(ax)

    fig.suptitle("Exp 06 Secondary Diagnostic: All 9 Matérn-3/2 + Parity GP Presets on AME2026", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chart_and_tails(
    cohorts: dict[str, pd.DataFrame],
    merged_cache: dict[tuple[str, str, str], pd.DataFrame],
    theories: list[str],
    baseline: str,
    champion: str,
    out_path: Path,
) -> None:
    """Fig 3: Nuclear chart of brand-new AME2026 nuclei colored by consensus A_both z-score + |z| tails."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=200, gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left panel: nuclear chart
    ax = axes[0]
    tr = cohorts["ame20_all"]
    ax.scatter(tr["N"], tr["Z"], s=5, color="#dddddd", marker="s", linewidths=0, label="AME2020 measured")
    for m in (20, 28, 50, 82, 126):
        ax.axvline(m, color="#999999", linestyle=":", linewidth=0.7, zorder=0)
        if m <= 82:
            ax.axhline(m, color="#999999", linestyle=":", linewidth=0.7, zorder=0)

    cons_m = merged_cache.get(("mass", "consensus", champion))
    if cons_m is not None and not cons_m.empty:
        sig = np.hypot(cons_m["sigma_B"].to_numpy(), cons_m["B_exp_unc"].to_numpy())
        z = (cons_m["B_exp"].to_numpy() - cons_m["B_pred"].to_numpy()) / sig
        sc = ax.scatter(
            cons_m["N"],
            cons_m["Z"],
            c=np.clip(z, -3.0, 3.0),
            cmap="coolwarm",
            vmin=-3.0,
            vmax=3.0,
            s=28,
            edgecolors="#222222",
            linewidths=0.35,
            zorder=4,
            label=f"New AME2026 ({len(cons_m)} nuclei)",
        )
        cb = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.02)
        cb.set_label("Consensus A_both z = (B_exp − B_pred) / σ")
    ax.set_xlabel("Neutron number N")
    ax.set_ylabel("Proton number Z")
    ax.set_title("Strictly-New AME2026 Experimental Masses", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    _style_ax(ax)

    # Right panel: pooled |z| tail distribution on S2n (S_aniso vs A_both)
    ax2 = axes[1]
    x_grid = np.linspace(0, 4.5, 300)
    bins = np.linspace(0, 4.5, 22)
    ax2.plot(x_grid, halfnorm.pdf(x_grid), color="#222222", linewidth=1.8, label="Half-normal (τ=1.00)")
    ax2.axvline(1.96, color="#555555", linestyle=":", linewidth=1.1)

    for preset, col, style in ((baseline, "#888888", "step"), (champion, "#0072B2", "bar")):
        zs = []
        for th in theories:
            d = merged_cache.get(("s2n", th, preset))
            if d is None or d.empty:
                continue
            u_add2 = np.where(
                d["case"] == "A",
                d["B_exp_unc"] ** 2 + d["u_prev"] ** 2,
                np.where(d["case"] == "B", d["B_exp_unc"] ** 2, d["u_prev"] ** 2),
            )
            sig = np.sqrt(d["sigma_S2n"] ** 2 + u_add2)
            zs.append(np.abs((d["S2n_exp"] - d["S2n_pred"]) / sig).to_numpy())
        if zs:
            z_all = np.concatenate(zs)
            tau = float(np.percentile(z_all, 95)) / 1.959964
            if style == "step":
                ax2.hist(np.clip(z_all, 0, 4.5), bins=bins, density=True, histtype="step", linewidth=1.8, color=col,
                         label=f"{preset} (τ={tau:.2f})")
            else:
                ax2.hist(np.clip(z_all, 0, 4.5), bins=bins, density=True, alpha=0.35, color=col, edgecolor=col,
                         linewidth=1.2, label=f"{preset} (τ={tau:.2f})")

    ax2.set_xlim(0, 4.5)
    ax2.set_xlabel("|z| = |error| / σ (AME2026 new $S_{2n}$)")
    ax2.set_ylabel("Probability density")
    ax2.set_title("Standardized Residual Tails (Pooled 6 Families)", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    _style_ax(ax2)

    fig.suptitle("Exp 06 Geographic Coverage & Tail Calibration on AME2026", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_theory(df: pd.DataFrame, theories: list[str], baseline: str, champion: str, out_path: Path) -> None:
    """Fig 4: Per-theory + 6-family consensus CRPS & 95% coverage on AME2026 S2n."""
    sub = df[(df["cohort"] == "strictly_new") & (df["obs"] == "s2n") & (df["slice"] == "all")]
    order = [*theories, "consensus"]
    labels = [t.upper() if t != "consensus" else "6-FAMILY\nCONSENSUS" for t in order]
    x = np.arange(len(order))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=200)
    crps_b, crps_c, cov_b, cov_c = [], [], [], []
    for th in order:
        rb = sub[(sub["theory"] == th) & (sub["preset"] == baseline)]
        rc = sub[(sub["theory"] == th) & (sub["preset"] == champion)]
        crps_b.append(float(rb["crps_kev"].iloc[0]) if not rb.empty else np.nan)
        crps_c.append(float(rc["crps_kev"].iloc[0]) if not rc.empty else np.nan)
        cov_b.append(float(rb["cov_95"].iloc[0]) * 100 if not rb.empty else np.nan)
        cov_c.append(float(rc["cov_95"].iloc[0]) * 100 if not rc.empty else np.nan)

    axes[0].bar(x - w / 2, crps_b, w, color="#999999", label=baseline)
    axes[0].bar(x + w / 2, crps_c, w, color="#0072B2", label=champion)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("CRPS on new AME2026 $S_{2n}$ (keV)")
    axes[0].set_title("Per-Theory & Consensus CRPS ($S_{2n}$)", fontweight="bold")
    axes[0].legend(frameon=False)
    ymax = float(np.nanmax(crps_b + crps_c)) if np.any(np.isfinite(crps_b + crps_c)) else 1.0
    for xi, vb, vc in zip(x, crps_b, crps_c):
        if np.isfinite(vb) and np.isfinite(vc) and vb > 0:
            axes[0].text(xi + w / 2, vc + ymax * 0.02, f"{100*(vc-vb)/vb:+.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#005587")
    axes[0].set_ylim(0, ymax * 1.18)
    _style_ax(axes[0])

    axes[1].bar(x - w / 2, cov_b, w, color="#999999", label=baseline)
    axes[1].bar(x + w / 2, cov_c, w, color="#0072B2", label=champion)
    axes[1].axhline(95.0, color="#222222", linestyle="--", linewidth=1.3, label="Nominal 95%")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(55, 105)
    axes[1].set_ylabel("Empirical 95% Coverage (%)")
    axes[1].set_title("Per-Theory & Consensus Calibration ($S_{2n}$)", fontweight="bold")
    axes[1].legend(frameon=False, loc="lower right")
    _style_ax(axes[1])

    fig.suptitle("Exp 06 Model-by-Model & 6-Family Consensus Results on AME2026", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    align = [":---"] + ["---:"] * (len(header) - 1)
    return ["| " + " | ".join(r) + " |" for r in (header, align, *rows)] + [""]


def write_report(
    manifest: dict,
    cohorts: dict[str, pd.DataFrame],
    summary_new: pd.DataFrame,
    summary_ref: pd.DataFrame,
    boot_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    hits_df: pd.DataFrame,
    theories: list[str],
    presets: list[str],
    baseline: str,
    champion: str,
    out_path: Path,
) -> None:
    nm = cohorts["strictly_new_mass"]
    ns = cohorts["strictly_new_s2n"]
    rm = cohorts["refined_mass"]
    rs = cohorts["refined_s2n"]

    lines = [
        "# Experiment 06: Prospective AME2020 → AME2026 Evaluation",
        "",
        f"- **Sealed timestamp (UTC)**: `{manifest['sealed_utc']}` ({manifest['n_files_sealed']} frozen files SHA-256 verified)",
        f"- **Training set**: AME2020 (`Z >= 8, N >= 8, σ_exp < 100 keV`, {len(cohorts['ame20_train'])} nuclei)",
        f"- **Theories (6 independent `exp05` families)**: {', '.join(t.upper() for t in theories)}",
        f"- **Kernel**: `{manifest['kernel_type']}` + parity (`{baseline}` baseline vs. `{champion}` champion; all {len(presets)} presets evaluated)",
        f"- **Strictly-new AME2026 cohort** (unmeasured in AME2020 → measured with σ < 100 keV in AME2026):",
        f"  - **{len(nm)} brand-new masses** (Light: {(nm['size_bin']=='light').sum()}, Medium: {(nm['size_bin']=='medium').sum()}, Heavy: {(nm['size_bin']=='heavy').sum()}; n-rich: {(nm['side']=='n_rich').sum()}, p-rich: {(nm['side']=='p_rich').sum()})",
        f"  - **{len(ns)} brand-new $S_{{2n}}$ pairs** (Light: {(ns['size_bin']=='light').sum()}, Medium: {(ns['size_bin']=='medium').sum()}, Heavy: {(ns['size_bin']=='heavy').sum()}; n-rich: {(ns['side']=='n_rich').sum()}, p-rich: {(ns['side']=='p_rich').sum()})",
        f"- **Refined-from-noisy secondary cohort** (AME2020 σ ≥ 100 keV → AME2026 σ < 100 keV): **{len(rm)} masses**, **{len(rs)} $S_{{2n}}$ pairs**.",
        "",
        "## 1. Primary Head-to-Head (`S_aniso` vs. `A_both`, Strictly-New AME2026)",
        "",
        "Averaged across the 6 independent nuclear-physics families:",
        "",
    ]

    prim = summary_new[(summary_new["theory"].isin(theories)) & (summary_new["preset"].isin([baseline, champion]))]
    p_rows = []
    for obs in ("s2n", "mass"):
        for sl in ("all", "light", "medium", "heavy", "n_rich", "p_rich"):
            for pr in (baseline, champion):
                g = prim[(prim["obs"] == obs) & (prim["slice"] == sl) & (prim["preset"] == pr)]
                if g.empty:
                    continue
                p_rows.append(
                    [
                        obs.upper(),
                        sl,
                        f"**{pr}**",
                        f"{g['n'].mean():.0f}",
                        f"{g['bare_rmse_kev'].mean():.0f}",
                        f"{g['rmse_kev'].mean():.0f}",
                        f"{g['crps_kev'].mean():.1f}",
                        f"{g['nlpd'].mean():+.3f}",
                        f"{g['zrms'].mean():.2f}",
                        f"{g['cov_68'].mean()*100:.1f}%",
                        f"{g['cov_95'].mean()*100:.1f}%",
                    ]
                )
    lines += _md_table(
        ["Obs", "Slice", "Model", "Mean n", "Bare RMSE", "GP RMSE", "CRPS (keV)", "NLPD", "z_rms", "Cov68", "Cov95"],
        p_rows,
    )

    lines += [
        "### Chain-Block Bootstrap (`A_both` vs. `S_aniso`, 10,000 replicates)",
        "",
    ]
    b_rows = []
    for _, r in boot_df.iterrows():
        b_rows.append(
            [
                str(r["obs"]).upper(),
                str(r["mode"]),
                str(r["slice"]),
                f"{int(r['n_chains'])}",
                f"{r['crps_pct']:+.2f}% [{r['crps_pct_lo']:+.2f}, {r['crps_pct_hi']:+.2f}]",
                f"{r['nlpd_diff']:+.3f} [{r['nlpd_diff_lo']:+.3f}, {r['nlpd_diff_hi']:+.3f}]",
            ]
        )
    lines += _md_table(["Obs", "Mode", "Slice", "Chains", "CRPS % Change [95% CI]", "NLPD Diff [95% CI]"], b_rows)

    lines += ["## 2. Per-Theory & 6-Family Consensus Breakdown (Strictly-New AME2026)", ""]
    t_rows = []
    for obs in ("s2n", "mass"):
        for th in [*theories, "consensus"]:
            for pr in (baseline, champion):
                g = summary_new[(summary_new["obs"] == obs) & (summary_new["theory"] == th) & (summary_new["preset"] == pr) & (summary_new["slice"] == "all")]
                if g.empty:
                    continue
                r = g.iloc[0]
                t_rows.append(
                    [
                        obs.upper(),
                        th.upper(),
                        pr,
                        f"{int(r['n'])}",
                        f"{r['bare_rmse_kev']:.0f}",
                        f"{r['rmse_kev']:.0f}",
                        f"{r['crps_kev']:.1f}",
                        f"{r['nlpd']:+.3f}",
                        f"{r['cov_68']*100:.1f}%",
                        f"{r['cov_95']*100:.1f}%",
                    ]
                )
    lines += _md_table(
        ["Obs", "Theory", "Model", "n", "Bare RMSE", "GP RMSE", "CRPS", "NLPD", "Cov68", "Cov95"],
        t_rows,
    )

    lines += [
        "## 3. Direct Verification of `exp05` Prospective Catalogue Against AME2026",
        "",
    ]
    if not cat_df.empty:
        c_rows = [
            [
                str(r["obs"]).upper(),
                str(r["subset"]),
                f"{int(r['n'])}",
                f"{r['rmse_kev']:.0f}",
                f"{r['crps_kev']:.1f}",
                f"{r['nlpd']:+.3f}",
                f"{r['zrms']:.2f}",
                f"{r['cov_68']*100:.1f}%",
                f"{r['cov_95']*100:.1f}%",
            ]
            for _, r in cat_df.iterrows()
        ]
        lines += _md_table(["Obs", "Catalogue Subset", "n", "RMSE (keV)", "CRPS (keV)", "NLPD", "z_rms", "Cov68", "Cov95"], c_rows)
    if not hits_df.empty:
        lines += ["`exp05` named targets newly measured in AME2026:", ""]
        h_rows = [
            [str(r["list"]), f"{int(r['Z'])}", f"{int(r['N'])}", f"{int(r['A'])}", f"{r['B_exp_2026']:.3f}", f"{r['B_pred_exp05']:.3f}", f"{r['err_kev']:+.0f}", f"{r['sigma_B_95_kev']:.0f}"]
            for _, r in hits_df.iterrows()
        ]
        lines += _md_table(["Target List", "Z", "N", "A", "B_exp 2026 (MeV)", "B_pred exp05", "Error (keV)", "σ95 (keV)"], h_rows)
    else:
        lines += ["*None of the named Top-20 / waiting-point targets were newly measured with σ < 100 keV in AME2026 yet.*", ""]

    lines += [
        "## 4. Secondary Diagnostic: All 9 GP Presets on Strictly-New AME2026",
        "",
        "Averaged across the 6 independent families (all `Matérn-3/2 + parity`):",
        "",
    ]
    a_rows = []
    for obs in ("s2n", "mass"):
        for pr in presets:
            g = summary_new[(summary_new["obs"] == obs) & (summary_new["theory"].isin(theories)) & (summary_new["preset"] == pr)]
            if g.empty:
                continue
            ga = g[g["slice"] == "all"]
            gl = g[g["slice"] == "light"]
            gh = g[g["slice"] == "heavy"]
            a_rows.append(
                [
                    obs.upper(),
                    f"**{pr}**",
                    f"{ga['rmse_kev'].mean():.0f}",
                    f"{ga['crps_kev'].mean():.1f}",
                    f"{ga['nlpd'].mean():+.3f}",
                    f"{ga['cov_68'].mean()*100:.1f}%",
                    f"{ga['cov_95'].mean()*100:.1f}%",
                    f"{gl['cov_95'].mean()*100:.1f}%" if not gl.empty else "-",
                    f"{gh['cov_95'].mean()*100:.1f}%" if not gh.empty else "-",
                ]
            )
    lines += _md_table(["Obs", "Model", "RMSE", "CRPS", "NLPD", "Cov68", "Cov95", "Light 95%", "Heavy 95%"], a_rows)

    if not summary_ref.empty:
        lines += [
            "## 5. Secondary Cohort: Refined-from-Noisy AME2020 Nuclei (σ ≥ 100 keV → < 100 keV)",
            "",
        ]
        r_rows = []
        for obs in ("s2n", "mass"):
            for pr in (baseline, champion):
                g = summary_ref[(summary_ref["obs"] == obs) & (summary_ref["theory"].isin(theories)) & (summary_ref["preset"] == pr) & (summary_ref["slice"] == "all")]
                if g.empty:
                    continue
                r_rows.append(
                    [
                        obs.upper(),
                        f"**{pr}**",
                        f"{g['n'].mean():.0f}",
                        f"{g['rmse_kev'].mean():.0f}",
                        f"{g['crps_kev'].mean():.1f}",
                        f"{g['nlpd'].mean():+.3f}",
                        f"{g['cov_68'].mean()*100:.1f}%",
                        f"{g['cov_95'].mean()*100:.1f}%",
                    ]
                )
        lines += _md_table(["Obs", "Model", "Mean n", "RMSE", "CRPS", "NLPD", "Cov68", "Cov95"], r_rows)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2: Verify SHA-256 seal, unseal AME2026, and evaluate.")
    parser.add_argument(
        "--unseal-ame2026",
        action="store_true",
        help="Required explicit confirmation to read data/blind/ame2026/mass_1.mas26.txt.",
    )
    args = parser.parse_args()
    if not args.unseal_ame2026:
        raise SystemExit(
            "Refusing to read data/blind/ame2026/ without explicit `--unseal-ame2026` flag.\n"
            "Verify Stage 1 is complete and pass `--unseal-ame2026` when ready."
        )

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = verify_seal(RESULTS_DIR / "seal_manifest.json")

    theories = list(manifest["theories"])
    presets = list(manifest["presets_frozen"])
    baseline = str(manifest["primary_baseline"])
    champion = str(manifest["primary_champion"])
    ecfg = cfg["evaluation"]

    cohorts = build_ame2026_cohorts(cfg)
    print(
        f"AME2026 cohorts: strictly_new = {len(cohorts['strictly_new_mass'])} masses, "
        f"{len(cohorts['strictly_new_s2n'])} S2n | refined = {len(cohorts['refined_mass'])} masses, "
        f"{len(cohorts['refined_s2n'])} S2n",
        flush=True,
    )

    summary_new, merged_new = evaluate_all_models(cohorts, theories, presets, "strictly_new")
    summary_ref, _ = evaluate_all_models(cohorts, theories, presets, "refined")
    boot_df = compute_pooled_bootstrap(
        merged_new, theories, baseline, champion, int(ecfg["n_bootstrap"]), int(ecfg["seed"])
    )
    cat_df, hits_df = evaluate_exp05_catalogue(cohorts)

    # Save summary CSVs
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_new.round(5).to_csv(RESULTS_DIR / "all_models_summary.csv", index=False)
    summary_new[summary_new["preset"].isin([baseline, champion])].round(5).to_csv(
        RESULTS_DIR / "primary_summary.csv", index=False
    )
    if not summary_ref.empty:
        summary_ref.round(5).to_csv(RESULTS_DIR / "refined_cohort_summary.csv", index=False)
    boot_df.round(5).to_csv(RESULTS_DIR / "bootstrap_comparison.csv", index=False)
    if not cat_df.empty:
        cat_df.round(5).to_csv(RESULTS_DIR / "exp05_catalogue_check.csv", index=False)

    # Save detailed consensus per-nucleus predictions on strictly-new AME2026 masses & S2n
    for obs in ("mass", "s2n"):
        dm = merged_new.get((obs, "consensus", champion))
        if dm is not None and not dm.empty:
            dm.round(5).to_csv(RESULTS_DIR / f"new_ame2026_consensus_{obs}.csv", index=False)

    # Generate figures
    plot_primary_summary(summary_new, theories, baseline, champion, FIG_DIR / "fig01_ame2026_calibration_and_crps.png")
    plot_all_models_ablation(summary_new, theories, presets, FIG_DIR / "fig02_ame2026_all_models_ablation.png")
    plot_chart_and_tails(cohorts, merged_new, theories, baseline, champion, FIG_DIR / "fig03_ame2026_chart_and_zscores.png")
    plot_per_theory(summary_new, theories, baseline, champion, FIG_DIR / "fig04_ame2026_per_theory_and_consensus.png")

    write_report(
        manifest,
        cohorts,
        summary_new,
        summary_ref,
        boot_df,
        cat_df,
        hits_df,
        theories,
        presets,
        baseline,
        champion,
        RESULTS_DIR / "report.md",
    )
    print(f"Exp 06 evaluation COMPLETE -> {RESULTS_DIR.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
