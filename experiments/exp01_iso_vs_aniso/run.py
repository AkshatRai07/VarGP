#!/usr/bin/env python3
"""Experiment 01: Standard Isotropic GP vs. Anisotropic (l_Z, l_N) GP.

Directly implements the mentor's first milestone across all 8 nuclear mass
baselines (LDM, WS4, DZ, FRDM2012, HFB24, BSkG3, UNEDF1, DRHBc), evaluated on:
  1. Chronological extrapolation : AME2016 -> newly measured AME2020 masses
  2. Boundary extrapolation      : AME2020 holding out the 2 most neutron-rich
                                   measured isotopes per isotopic chain
and under two parity regimes (`all` nuclei vs. `even_even` sublattice).

Usage:
  ./venv/bin/python experiments/exp01_iso_vs_aniso/run.py
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_vargp")

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.baselines import build_ldm_table
from src.data.loaders import load_ame, load_theory_model
from src.data.splits import annotate_regions, boundary_holdout_split, chronological_split
from src.evaluation.metrics import evaluate_predictions
from src.models.stationary_gp import StationaryMassGP
from src.visualization.plots import (
    plot_calibration_grid,
    plot_iso_vs_aniso_summary,
    plot_isotopic_chains,
    plot_nuclear_chart_uq,
)

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp01_iso_vs_aniso"


def load_model_table_for_split(
    model_name: str,
    split_name: str,
    ame16: pd.DataFrame,
    ame20: pd.DataFrame,
    boundary_train_ref: pd.DataFrame,
) -> pd.DataFrame:
    """Load theory table; for LDM, fit SEMF strictly on training nuclei to prevent leakage."""
    if model_name != "ldm":
        return load_theory_model(model_name)

    union_coords = pd.concat(
        [ame16[["Z", "N", "A"]], ame20[["Z", "N", "A"]]], ignore_index=True
    ).drop_duplicates(["Z", "N"])
    fit_df = ame16 if split_name == "chronological" else boundary_train_ref
    ldm_df, _ = build_ldm_table(union_coords, fit_df=fit_df)
    return ldm_df


def _run_single_model_task(task: dict) -> dict:
    """Worker: fit Isotropic GP, warm-start & fit Anisotropic GP, evaluate & plot."""
    blas_threads = str(task["blas_threads"])
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = blas_threads

    model_name = task["model_name"]
    split_name = task["split_name"]
    parity_mode = task["parity_mode"]
    dcfg = task["dcfg"]
    gcfg = task["gcfg"]
    seed = task["seed"]
    do_highlight_plots = task["do_highlight_plots"]
    pred_dir = Path(task["pred_dir"])
    fig_dir = Path(task["fig_dir"])

    ame16 = load_ame(
        "2016",
        z_min=dcfg["z_min"],
        n_min=dcfg["n_min"],
        max_exp_unc_kev=dcfg["max_exp_unc_kev"],
    )
    ame20 = load_ame(
        "2020",
        z_min=dcfg["z_min"],
        n_min=dcfg["n_min"],
        max_exp_unc_kev=dcfg["max_exp_unc_kev"],
    )

    dummy_th = ame20[["Z", "N", "A"]].copy()
    dummy_th["B_th"] = 0.0
    dummy_th["beta2"] = np.nan
    boundary_train_ref, _ = boundary_holdout_split(
        ame20,
        dummy_th,
        n_neutron_rich=dcfg["boundary_n_neutron_rich"],
        min_chain_len=dcfg["boundary_min_chain_len"],
        parity_mode="all",
    )

    theory_df = load_model_table_for_split(model_name, split_name, ame16, ame20, boundary_train_ref)
    if split_name == "chronological":
        train_df, test_df = chronological_split(ame16, ame20, theory_df, parity_mode=parity_mode)
    elif split_name == "boundary":
        train_df, test_df = boundary_holdout_split(
            ame20,
            theory_df,
            n_neutron_rich=dcfg["boundary_n_neutron_rich"],
            min_chain_len=dcfg["boundary_min_chain_len"],
            parity_mode=parity_mode,
        )
    else:
        raise ValueError(f"Unknown split '{split_name}'.")

    test_df = annotate_regions(test_df, margin=dcfg["magic_margin"])

    X_train = train_df[["Z", "N"]].to_numpy(dtype=float)
    y_train = train_df["residual"].to_numpy(dtype=float)
    err_train = train_df["B_exp_unc"].to_numpy(dtype=float)

    X_test = test_df[["Z", "N"]].to_numpy(dtype=float)
    y_test = test_df["residual"].to_numpy(dtype=float)
    err_test = test_df["B_exp_unc"].to_numpy(dtype=float)

    rows = []
    fitted_pair = {}
    pred_dfs = {}
    iso_hp = None

    for aniso in (False, True):
        tag = "aniso" if aniso else "iso"
        if aniso and iso_hp is not None:
            ls_init = (
                float(np.clip(iso_hp["ell_Z"] * 0.9, gcfg["length_scale_bounds"][0] * 1.1, gcfg["length_scale_bounds"][1] * 0.9)),
                float(np.clip(iso_hp["ell_N"] * 1.1, gcfg["length_scale_bounds"][0] * 1.1, gcfg["length_scale_bounds"][1] * 0.9)),
            )
            sf_init = iso_hp["sigma_f_mev"]
            sn_init = iso_hp["sigma_n_mev"] ** 2
        else:
            ls_init = gcfg["length_scale_init"]
            sf_init = None
            sn_init = None

        gp = StationaryMassGP(
            kernel_type=gcfg["kernel_type"],
            anisotropic=aniso,
            length_scale_init=ls_init,
            length_scale_bounds=tuple(gcfg["length_scale_bounds"]),
            sigma_f_init=sf_init,
            noise_init=sn_init,
            noise_bounds=tuple(gcfg["noise_bounds"]),
            n_restarts_optimizer=gcfg["n_restarts_optimizer"],
            random_state=seed,
        )
        gp.fit(X_train, y_train, y_err=err_train)
        pred = gp.predict(X_test)
        hp = gp.hyperparameters()
        if not aniso:
            iso_hp = hp

        metrics = evaluate_predictions(
            y_test,
            pred.mean,
            pred.std,
            y_err=err_test,
            region_series=test_df["region"],
        )

        rows.append(
            {
                "split": split_name,
                "parity_mode": parity_mode,
                "mass_model": model_name,
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                **hp,
                **metrics,
            }
        )

        out_pred = test_df.copy()
        out_pred["pred_mean"] = pred.mean
        out_pred["pred_std"] = pred.std
        out_pred.to_csv(pred_dir / f"{split_name}_{parity_mode}_{model_name}_{tag}.csv", index=False)
        fitted_pair[tag] = gp
        pred_dfs[tag] = out_pred

    if do_highlight_plots:
        plot_nuclear_chart_uq(
            train_df,
            pred_dfs["iso"],
            pred_dfs["aniso"],
            model_name=model_name,
            split_name=split_name,
            out_path=fig_dir / f"chart_uq_{split_name}_{model_name}.png",
        )
        plot_isotopic_chains(
            train_df,
            pred_dfs["iso"],
            pred_dfs["aniso"],
            fitted_pair["iso"],
            fitted_pair["aniso"],
            model_name=model_name,
            split_name=split_name,
            out_path=fig_dir / f"chains_{split_name}_{model_name}.png",
        )

    return {
        "model_name": model_name,
        "rows": rows,
        "pred_dfs": pred_dfs,
    }


def write_markdown_report(summary_df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "# Experiment 01: Isotropic vs. Anisotropic ($\\ell_Z, \\ell_N$) Stationary GP",
        "",
        "Comparison of a standard 2D RBF GP (single length scale $\\ell$) against an",
        "anisotropic 2D RBF GP with separate proton and neutron length scales $(\\ell_Z, \\ell_N)$.",
        "",
    ]

    for split_name in ("chronological", "boundary"):
        for parity_mode in ("all", "even_even"):
            sub = summary_df[
                (summary_df["split"] == split_name) & (summary_df["parity_mode"] == parity_mode)
            ]
            if sub.empty:
                continue
            lines.append(f"## Split: `{split_name}` | Parity: `{parity_mode}`")
            lines.append("")
            lines.append(
                "| Model | Kernel | $\\ell_Z$ | $\\ell_N$ | $\\ell_N/\\ell_Z$ | LML | Bare RMSE (keV) | "
                "GP RMSE (keV) | NLPD | Mean $\\sigma$ (keV) | $\\chi^2/N$ | Cov 68% | Cov 95% | "
                "Magic 68% | Mid-shell 68% |"
            )
            lines.append(
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            )
            for _, r in sub.iterrows():
                klabel = "Aniso" if r["anisotropic"] else "Iso"
                lines.append(
                    f"| **{r['mass_model'].upper()}** | {klabel} | "
                    f"{r['ell_Z']:.2f} | {r['ell_N']:.2f} | {r['anisotropy_ratio_N_over_Z']:.2f} | "
                    f"{r['log_marginal_likelihood']:.1f} | {r['bare_rmse_kev']:.1f} | "
                    f"{r['rmse_kev']:.1f} | {r['nlpd']:.3f} | {r['mean_std_mev']*1000:.1f} | "
                    f"{r['reduced_chi2']:.2f} | {r['cov_68']*100:.1f}% | {r['cov_95']*100:.1f}% | "
                    f"{r['near_magic_cov_68']*100:.1f}% | {r['mid_shell_cov_68']*100:.1f}% |"
                )
            lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["experiment"]["seed"])
    dcfg = cfg["data"]
    gcfg = cfg["gp"]
    pcfg = cfg["plots"]

    max_workers = int(gcfg.get("max_workers", 4))
    blas_threads = int(gcfg.get("blas_threads", 4))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_dir = RESULTS_DIR / "predictions"
    fig_dir = RESULTS_DIR / "figures"
    pred_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    records: list[dict] = []

    for split_name in gcfg["splits"]:
        for parity_mode in gcfg["parity_modes"]:
            print(f"\n================ Split: {split_name} | Parity: {parity_mode} ================", flush=True)
            tasks = [
                {
                    "model_name": model_name,
                    "split_name": split_name,
                    "parity_mode": parity_mode,
                    "dcfg": dcfg,
                    "gcfg": gcfg,
                    "seed": seed,
                    "blas_threads": blas_threads,
                    "pred_dir": str(pred_dir),
                    "fig_dir": str(fig_dir),
                    "do_highlight_plots": (
                        parity_mode == "all"
                        and split_name == "boundary"
                        and model_name in pcfg["highlight_models"]
                    ),
                }
                for model_name in dcfg["models"]
            ]

            results_by_model: dict[str, dict] = {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                fut_to_model = {pool.submit(_run_single_model_task, t): t["model_name"] for t in tasks}
                for fut in as_completed(fut_to_model):
                    res = fut.result()
                    mname = res["model_name"]
                    results_by_model[mname] = res
                    for r in res["rows"]:
                        tag = "aniso" if r["anisotropic"] else "iso"
                        print(
                            f"  {mname:<9} [{tag:<5}] "
                            f"lZ={r['ell_Z']:5.2f}, lN={r['ell_N']:5.2f} | "
                            f"LML={r['log_marginal_likelihood']:7.1f} | "
                            f"RMSE={r['rmse_kev']:6.1f} keV | "
                            f"NLPD={r['nlpd']:+6.3f} | "
                            f"cov68={r['cov_68']*100:5.1f}% cov95={r['cov_95']*100:5.1f}% | "
                            f"chi2={r['reduced_chi2']:.2f} ({r['fit_time_sec']:.1f}s)",
                            flush=True,
                        )

            preds_for_grid: dict[str, dict[str, pd.DataFrame]] = {}
            for model_name in dcfg["models"]:
                res = results_by_model[model_name]
                records.extend(res["rows"])
                preds_for_grid[model_name] = res["pred_dfs"]

            plot_calibration_grid(
                preds_for_grid,
                split_name=split_name,
                parity_mode=parity_mode,
                out_path=fig_dir / f"calibration_grid_{split_name}_{parity_mode}.png",
            )

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(RESULTS_DIR / "summary_metrics.csv", index=False)
    (RESULTS_DIR / "summary_metrics.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown_report(summary_df, RESULTS_DIR / "report.md")

    for split_name in gcfg["splits"]:
        for parity_mode in gcfg["parity_modes"]:
            plot_iso_vs_aniso_summary(
                summary_df,
                split_name=split_name,
                parity_mode=parity_mode,
                out_path=fig_dir / f"summary_{split_name}_{parity_mode}.png",
            )

    print(f"\nDone! Results written to {RESULTS_DIR.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
