#!/usr/bin/env python3
"""Experiment 02: Pre-ML diagnostics of raw nuclear mass residuals (no GP fitted).

Mirrors Kar et al. (arXiv:2608.25624) Sec. 2 on B(Z, N) and S2n residuals of eight
modern theories (WS4, FRDM2012, DZ, HFB24, BSkG3, BSkG4, UNEDF1, DRHBc):
  1. Directional semivariograms, correlation lengths, lag-1/lag-2 autocorrelation, parity
  2. Size-stratified semivariograms and step-to-step roughness by A
  3. Chain roughness vs. |d beta2/dN| and static |beta2|, with and without control for A
  4. Cross-model residual correlation and variance partition

Usage:
  ./venv/bin/python experiments/exp02_residual_diagnostics/run.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_vargp")

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_ame, load_theory_model, merge_exp_and_theory, theory_model_available
from src.evaluation.diagnostics import (
    add_s2n_residual,
    chain_roughness_vs_deformation,
    cross_model_correlation,
    directional_semivariogram,
    fisher_z_difference,
    lag_autocorrelation,
    parity_structure,
    roughness_power_law,
    size_roughness,
    spearman_with_partial,
    variance_partition,
)
from src.visualization.plots import (
    plot_cross_model_correlation,
    plot_directional_semivariograms,
    plot_roughness_vs_deformation,
    plot_size_roughness,
    plot_size_semivariograms,
    plot_variance_partition,
)

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp02_residual_diagnostics"
OBS_LABEL = {"mass": "B(Z, N)", "s2n": "S2n"}


def load_residual_tables(dcfg: dict) -> dict[str, pd.DataFrame]:
    """AME residual table per theory, in config order; missing theories are skipped loudly."""
    ame = load_ame(
        str(dcfg["ame_version"]),
        z_min=dcfg["z_min"],
        n_min=dcfg["n_min"],
        max_exp_unc_kev=dcfg["max_exp_unc_kev"],
    )
    tables = {}
    for name in dcfg["models"]:
        if not theory_model_available(name):
            print(f"  [warn] Raw data for '{name}' not found. Run: python data/fetch_data.py --only {name}", flush=True)
            continue
        tables[name] = merge_exp_and_theory(ame, load_theory_model(name))
    if not tables:
        raise SystemExit("No theory tables found in data/raw/. Run: python data/fetch_data.py")
    return tables


def run_directional(tables, observable, vcfg, n_boot, seed):
    """Semivariograms, fits, autocorrelations and parity structure for one observable."""
    varios, fits, summary = [], [], []
    for name, df in tables.items():
        fit = {}
        for direction in ("N", "Z"):
            table, fit[direction] = directional_semivariogram(
                df, direction, vcfg[f"lags_{direction}"], min_pairs=vcfg["min_pairs"], n_boot=n_boot, seed=seed
            )
            tag = {"observable": observable, "mass_model": name}
            varios.append(table.assign(**tag))
            fits.append({**tag, "direction": direction, **fit[direction]})
        ac = {(d, k): lag_autocorrelation(df, d, k, n_boot=n_boot, seed=seed) for d in ("N", "Z") for k in (1, 2)}
        z, p = fisher_z_difference(ac["N", 1]["r"], ac["N", 1]["n_pairs"], ac["Z", 1]["r"], ac["Z", 1]["n_pairs"])
        g = {d: varios[-2 if d == "N" else -1].set_index("lag")["gamma"] for d in ("N", "Z")}
        row = {
            "observable": observable,
            "mass_model": name,
            "n": len(df),
            "rms_kev": float(np.sqrt(np.mean(df["residual"] ** 2))) * 1e3,
            "std_kev": float(np.std(df["residual"])) * 1e3,
            "xi_N": fit["N"]["xi"], "xi_N_lo": fit["N"]["xi_lo"], "xi_N_hi": fit["N"]["xi_hi"],
            "xi_Z": fit["Z"]["xi"], "xi_Z_lo": fit["Z"]["xi_lo"], "xi_Z_hi": fit["Z"]["xi_hi"],
            "xi_N_at_bound": fit["N"]["xi_at_bound"], "xi_Z_at_bound": fit["Z"]["xi_at_bound"],
            "xi_ratio_N_over_Z": fit["N"]["xi"] / fit["Z"]["xi"],
            "gamma1_ratio_Z_over_N": g["Z"][1] / g["N"][1],
            "gamma2_ratio_Z_over_N": g["Z"][2] / g["N"][2],
            "gamma_N_1_over_2": g["N"][1] / g["N"][2],
            "gamma_Z_1_over_2": g["Z"][1] / g["Z"][2],
            "fisher_z": z, "fisher_p": p,
        }
        for (d, k), a in ac.items():
            row.update({f"r_{d}{k}": a["r"], f"r_{d}{k}_lo": a["r_lo"], f"r_{d}{k}_hi": a["r_hi"], f"n_{d}{k}": a["n_pairs"]})
        row.update(parity_structure(df))
        summary.append(row)
        print(
            f"  {observable:<4} {name:<9} xi_N={row['xi_N']:5.2f} xi_Z={row['xi_Z']:5.2f} | "
            f"r_N={row['r_N1']:+.2f} r_Z={row['r_Z1']:+.2f} | gZ/gN(1)={row['gamma1_ratio_Z_over_N']:.2f}",
            flush=True,
        )
    return pd.concat(varios, ignore_index=True), pd.DataFrame(fits), pd.DataFrame(summary)


def run_size(tables, bins, vcfg, n_boot, seed):
    """Size-binned roughness, size-binned semivariograms and the roughness exponent in A."""
    rough, varios, power = [], [], []
    for name, df in tables.items():
        rough.append(size_roughness(df, bins, n_boot=n_boot, seed=seed).assign(mass_model=name))
        power.append({"mass_model": name, **roughness_power_law(df, step=2, n_boot=n_boot, seed=seed)})
        for sb, (lo, hi) in bins.items():
            sub = df[(df["A"] >= lo) & (df["A"] < hi)]
            table, _ = directional_semivariogram(
                sub, "N", vcfg["lags_N"], min_pairs=vcfg["min_pairs"], n_boot=n_boot, seed=seed
            )
            varios.append(table.assign(mass_model=name, size_bin=sb))
    return pd.concat(rough, ignore_index=True), pd.concat(varios, ignore_index=True), pd.DataFrame(power)


def run_deformation(tables, defcfg):
    """Spearman tests of chain roughness vs. deformation rate and static deformation."""
    ref_name = defcfg["reference_model"]
    ref = None
    if theory_model_available(ref_name):
        ref = load_theory_model(ref_name)[["Z", "N", "beta2"]].rename(columns={"beta2": "beta2_ref"})
    chains, corrs = [], []
    for name, df in tables.items():
        sources = {}
        if df["beta2"].notna().any():
            sources["own"] = (df, "beta2")
        if ref is not None:
            sources[ref_name] = (df.merge(ref, on=["Z", "N"], how="left"), "beta2_ref")
        for source, (d, col) in sources.items():
            for step in defcfg["steps"]:
                for min_steps in defcfg["min_steps"]:
                    c = chain_roughness_vs_deformation(d, step=step, min_steps=min_steps, beta_col=col)
                    tag = {"mass_model": name, "beta2_source": source, "step": step, "min_steps": min_steps}
                    if min_steps == defcfg["min_steps"][0]:
                        chains.append(c.assign(**tag))
                    for predictor in ("dbeta_dN", "abs_beta2"):
                        s = spearman_with_partial(c[predictor], c["roughness"], c["mean_A"])
                        corrs.append({**tag, "predictor": predictor, **s})
    return pd.concat(chains, ignore_index=True), pd.DataFrame(corrs)


def exp01_length_ratios() -> dict[str, float]:
    """GP-learned l_N/l_Z from exp01 (chronological, all nuclei), if that run is present."""
    path = PROJECT_ROOT / "results" / "exp01_iso_vs_aniso" / "summary_metrics.csv"
    if not path.exists():
        return {}
    d = pd.read_csv(path)
    d = d[(d["split"] == "chronological") & (d["parity_mode"] == "all") & d["anisotropic"]]
    return dict(zip(d["mass_model"], d["anisotropy_ratio_N_over_Z"]))


def _fmt(value: float, spec: str) -> str:
    return f"{value:{spec}}" if np.isfinite(value) else "-"


def _fmt_xi(row: pd.Series, d: str) -> str:
    """Correlation length with CI, or a flag when the fit ran to the edge of the xi grid."""
    if row[f"xi_{d}_at_bound"]:
        return "unresolved"
    return f"{row[f'xi_{d}']:.2f} [{row[f'xi_{d}_lo']:.2f}, {row[f'xi_{d}_hi']:.2f}]"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    align = [":---"] + ["---:"] * (len(header) - 1)
    return ["| " + " | ".join(r) + " |" for r in (header, align, *rows)] + [""]


def write_markdown_report(res: dict, out_path: Path) -> None:
    lines = [
        "# Experiment 02: Pre-ML Residual Physics Diagnostics",
        "",
        "Statistics of the raw residuals $r = B_{exp} - B_{th}$ on AME2020 (measured, $Z, N \\geq 8$, "
        "$\\sigma_{exp}$ < cut in `config.yaml`). **No GP is fitted.** Definitions follow Kar et al. "
        "(arXiv:2608.25624). Brackets are 95% chain-block bootstrap intervals. *Unresolved* means the "
        "semivariogram never levels off over the lags used, so no finite length can be fitted.",
        "",
    ]
    ratios = exp01_length_ratios()
    for obs in ("mass", "s2n"):
        d = res["directional"][res["directional"]["observable"] == obs]
        part = "1a" if obs == "mass" else "1b"
        lines += [f"## {part}. Directional correlations: {OBS_LABEL[obs]} residuals", ""]
        head = ["Model", "n", "σ (keV)", "$\\xi_N$", "$\\xi_Z$", "$\\gamma_Z/\\gamma_N$ (h=1)",
                "$\\gamma_Z/\\gamma_N$ (h=2)", "$r_N$", "$r_Z$", "Fisher z"]
        if obs == "mass":
            head.append("exp01 GP $\\ell_N/\\ell_Z$")
        rows = []
        for _, r in d.iterrows():
            row = [
                f"**{r['mass_model'].upper()}**", f"{r['n']}", f"{r['std_kev']:.0f}",
                _fmt_xi(r, "N"),
                _fmt_xi(r, "Z"),
                f"{r['gamma1_ratio_Z_over_N']:.2f}", f"{r['gamma2_ratio_Z_over_N']:.2f}",
                f"{r['r_N1']:.2f} [{r['r_N1_lo']:.2f}, {r['r_N1_hi']:.2f}]",
                f"{r['r_Z1']:.2f} [{r['r_Z1_lo']:.2f}, {r['r_Z1_hi']:.2f}]",
                f"{r['fisher_z']:+.1f}",
            ]
            if obs == "mass":
                row.append(f"{ratios[r['mass_model']]:.2f}" if r["mass_model"] in ratios else "-")
            rows.append(row)
        lines += _table(head, rows)
        if obs == "s2n":
            lines += [
                "S2n residuals at N and N+2 share B(Z, N) with opposite sign, which pushes the lag-2 correlation "
                "along N down by construction; $\\xi_N$ here is not a purely physical length.",
                "",
            ]

    d = res["directional"][res["directional"]["observable"] == "mass"]
    lines += ["## 2. Parity structure of mass residuals (keV)", "",
              "Class means, and mean three-point staggering (nonzero = mis-modelled pairing). "
              "$\\gamma(1)/\\gamma(2) > 1$ means neighbours differ more than next-nearest neighbours.", ""]
    lines += _table(
        ["Model", "ee", "eo", "oe", "oo", "Stagger N", "Stagger Z", "$\\gamma_N(1)/\\gamma_N(2)$", "$\\gamma_Z(1)/\\gamma_Z(2)$"],
        [[f"**{r['mass_model'].upper()}**", *(f"{r[f'mean_{p}']*1e3:+.0f}" for p in ("ee", "eo", "oe", "oo")),
          f"{r['oes_N_mean']*1e3:+.0f}", f"{r['oes_Z_mean']*1e3:+.0f}",
          f"{r['gamma_N_1_over_2']:.2f}", f"{r['gamma_Z_1_over_2']:.2f}"] for _, r in d.iterrows()],
    )

    s = res["size"].set_index(["mass_model", "size_bin"])
    pw = res["power"].set_index("mass_model")
    lines += ["## 3. Size dependence of mass residuals (keV)", "",
              "Exponent b: rms ΔN = 2 step ∝ $(A/100)^b$, fitted directly to residual pairs.", ""]
    rows = []
    for m in pw.index:
        cells = [f"{s.loc[(m, b), 'std']*1e3:.0f}" for b in ("light", "medium", "heavy")]
        cells += [
            f"{s.loc[(m, b), 'rough_dN2']*1e3:.0f} [{s.loc[(m, b), 'rough_dN2_lo']*1e3:.0f}, {s.loc[(m, b), 'rough_dN2_hi']*1e3:.0f}]"
            for b in ("light", "medium", "heavy")
        ]
        p = pw.loc[m]
        rows.append([f"**{m.upper()}**", *cells, f"{p['exponent']:+.2f} [{p['exponent_lo']:+.2f}, {p['exponent_hi']:+.2f}]"])
    lines += _table(["Model", "σ light", "σ medium", "σ heavy", "ΔN=2 light", "ΔN=2 medium", "ΔN=2 heavy", "b"], rows)
    u = res["size"].groupby("size_bin")["rms_exp_unc"].mean() * 1e3
    lines += [f"rms experimental uncertainty: light {u['light']:.0f}, medium {u['medium']:.0f}, heavy {u['heavy']:.0f} keV.", ""]

    lines += ["## 4. Chain roughness vs. deformation", "",
              "Spearman ρ between chain rms residual step and mean $|\\Delta\\beta_2/\\Delta N|$ or mean $|\\beta_2|$. "
              "ρ|A is the partial correlation controlling for the chain's mean A. p-values are not corrected for "
              "multiple tests.", ""]
    c = res["deformation"]
    for (source, step), grp in c[c["min_steps"] == c["min_steps"].min()].groupby(["beta2_source", "step"]):
        label = "each theory's own β₂" if source == "own" else f"{source.upper()} β₂ for all theories"
        lines += [f"### {label}, ΔN = {step}, chains with ≥ {grp['min_steps'].iloc[0]} steps", ""]
        piv = grp.set_index(["mass_model", "predictor"])
        lines += _table(
            ["Model", "Chains", "ρ (rate)", "p", "ρ given A (rate)", "p", "ρ (static)", "p", "ρ given A (static)", "p"],
            [[f"**{m.upper()}**", f"{piv.loc[(m, 'dbeta_dN'), 'n_chains']}",
              *(_fmt(piv.loc[(m, q), k], f) for q in ("dbeta_dN", "abs_beta2")
                for k, f in (("rho", "+.2f"), ("p", ".1e"), ("rho_partial", "+.2f"), ("p_partial", ".1e")))]
             for m in dict.fromkeys(grp["mass_model"])],
        )

    lines += [f"## 5. Cross-model residual correlation ({res['n_common']} common nuclei)", ""]
    for label, mat in (("Raw residuals", res["corr_raw"]), ("Per-element mean removed", res["corr_within"])):
        lines += [f"### {label}", ""]
        lines += _table(["", *(m.upper() for m in mat.columns)],
                        [[f"**{m.upper()}**", *(f"{v:.2f}" for v in mat.loc[m])] for m in mat.index])

    lines += ["## 6. Variance partition of mass residuals", "",
              "Parity share is the fraction of the fluctuation term explained by the four parity-class means.", ""]
    lines += _table(
        ["Model", "σ² (MeV²)", "Between-element", "Drift in N", "Fluctuation", "Parity share", "Chains with drift > 2 s.e."],
        [[f"**{r['mass_model'].upper()}**", f"{r['var_total']:.3f}", f"{r['frac_between']:.0%}", f"{r['frac_drift']:.0%}",
          f"{r['frac_fluct']:.0%}", f"{r['parity_frac_of_fluct']:.0%}", f"{r['frac_chains_sig_drift']:.0%}"]
         for _, r in res["partition"].iterrows()],
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["experiment"]["seed"])
    n_boot = int(cfg["analysis"]["n_bootstrap"])
    vcfg = cfg["semivariogram"]
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tables = load_residual_tables(cfg["data"])
    s2n_tables = {k: add_s2n_residual(v) for k, v in tables.items()}

    varios, fits, summaries = zip(
        run_directional(tables, "mass", vcfg, n_boot, seed),
        run_directional(s2n_tables, "s2n", vcfg, n_boot, seed),
    )
    vario_df = pd.concat(varios, ignore_index=True)
    fit_df = pd.concat(fits, ignore_index=True)
    size_df, size_vario_df, power_df = run_size(tables, cfg["size_bins"], vcfg, n_boot, seed)
    chain_df, corr_df = run_deformation(tables, cfg["deformation"])
    raw, within, n_common = cross_model_correlation(tables)
    part_df = pd.DataFrame(
        [{"mass_model": m, **variance_partition(d, **cfg["partition"])} for m, d in tables.items()]
    )

    res = {
        "directional": pd.concat(summaries, ignore_index=True),
        "size": size_df,
        "power": power_df,
        "deformation": corr_df,
        "corr_raw": raw,
        "corr_within": within,
        "n_common": n_common,
        "partition": part_df,
    }

    res["directional"].to_csv(RESULTS_DIR / "summary_directional.csv", index=False)
    vario_df.to_csv(RESULTS_DIR / "semivariograms.csv", index=False)
    size_df.merge(power_df, on="mass_model").to_csv(RESULTS_DIR / "summary_size.csv", index=False)
    size_vario_df.to_csv(RESULTS_DIR / "semivariograms_by_size.csv", index=False)
    corr_df.to_csv(RESULTS_DIR / "summary_deformation.csv", index=False)
    chain_df.to_csv(RESULTS_DIR / "chain_roughness.csv", index=False)
    part_df.to_csv(RESULTS_DIR / "variance_partition.csv", index=False)
    raw.to_csv(RESULTS_DIR / "cross_model_correlation_raw.csv")
    within.to_csv(RESULTS_DIR / "cross_model_correlation_within.csv")
    payload = {
        k: (json.loads(v.to_json(orient="records")) if isinstance(v, pd.DataFrame) else v) for k, v in res.items()
    }
    (RESULTS_DIR / "summary_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(res, RESULTS_DIR / "report.md")

    for obs in ("mass", "s2n"):
        plot_directional_semivariograms(
            vario_df, fit_df, observable=obs,
            title=f"Directional semivariograms of {OBS_LABEL[obs]} residuals",
            out_path=fig_dir / f"semivariograms_{obs}.png",
        )
    plot_size_semivariograms(size_vario_df, title="Isotopic semivariograms by nuclear size", out_path=fig_dir / "semivariograms_by_size.png")
    plot_size_roughness(size_df, title="Mass residual spread and roughness by nuclear size", out_path=fig_dir / "size_roughness.png")
    first = corr_df["min_steps"].min()
    for source in corr_df["beta2_source"].unique():
        for step in cfg["deformation"]["steps"]:
            sel_c = chain_df[(chain_df["beta2_source"] == source) & (chain_df["step"] == step)]
            sel_r = corr_df[
                (corr_df["beta2_source"] == source) & (corr_df["step"] == step)
                & (corr_df["min_steps"] == first) & (corr_df["predictor"] == "dbeta_dN")
            ]
            plot_roughness_vs_deformation(
                sel_c, sel_r,
                title=f"Chain roughness vs. deformation rate (ΔN = {step}, β₂: {source})",
                out_path=fig_dir / f"roughness_vs_deformation_{source}_dN{step}.png",
            )
    plot_cross_model_correlation(raw, within, title=f"Cross-model mass residual correlation ({n_common} nuclei)", out_path=fig_dir / "cross_model_correlation.png")
    plot_variance_partition(part_df, title="Variance partition of mass residuals", out_path=fig_dir / "variance_partition.png")

    print(f"\nDone! Results written to {RESULTS_DIR.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
