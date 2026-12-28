#!/usr/bin/env python3
"""Stage 2 of Experiment 05: six-family consensus, catalogue, target list, report and figures."""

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

from src.data.loaders import load_ame, load_theory_model
from src.visualization.plots import (
    plot_catalogue_map,
    plot_dripline_width,
    plot_pex_charts,
    plot_waiting_points,
)

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp05_dripline_and_catalogue"
CORE_DIR = RESULTS_DIR / "core"
Z95 = 1.959964


def load_core(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Concatenate every cached (theory, preset) output from Stage 1."""
    nuclei, drip, meta = [], [], []
    for path in sorted(CORE_DIR.glob("*_meta.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        if m["theory"] not in cfg["data"]["theories"]:
            continue
        stem = path.name.removesuffix("_meta.json")
        tag = {"mass_model": m["theory"], "preset": m["preset"]}
        nuclei.append(pd.read_csv(CORE_DIR / f"{stem}_nuclei.csv.gz").assign(**tag))
        drip.append(pd.read_csv(CORE_DIR / f"{stem}_dripline.csv").assign(**tag))
        meta.append({**tag, "n_train": m["n_train"], **m["hyperparameters"]})
    if not nuclei:
        raise SystemExit("No Stage 1 outputs found. Run 01_fit_and_propagate.py first.")
    table = pd.concat(nuclei, ignore_index=True).astype({"Z": int, "N": int, "A": int})
    return table, pd.concat(drip, ignore_index=True), pd.DataFrame(meta)


def build_consensus(nuclei: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight mixture over theories: total variance = mean GP variance + inter-model variance."""
    d = nuclei.assign(var_B=nuclei["sigma_B"] ** 2, var_S=nuclei["sigma_S2n"] ** 2)
    g = d.groupby(["preset", "Z", "N"])
    c = pd.DataFrame(
        {
            "n_theories": g.size(),
            "n_extended": g["extended"].sum(),
            "B_th_mean": g["B_th"].mean(),
            "B_pred": g["B_pred"].mean(),
            "S2n_pred": g["S2n_pred"].mean(),
            "p_ex": g["p_ex"].mean(),
            "var_B": g["var_B"].mean(),
            "var_S": g["var_S"].mean(),
            "inter_model_std_B": g["B_pred"].std(ddof=0),
            "inter_model_std_S2n": g["S2n_pred"].std(ddof=0),
        }
    ).reset_index()
    c["sigma_within_B"], c["sigma_within"] = np.sqrt(c.pop("var_B")), np.sqrt(c.pop("var_S"))
    c["sigma_B_68"] = np.hypot(c["sigma_within_B"], c["inter_model_std_B"])
    c["sigma_S2n_68"] = np.hypot(c["sigma_within"], c["inter_model_std_S2n"])
    c["sigma_B_95"], c["sigma_S2n_95"] = Z95 * c["sigma_B_68"], Z95 * c["sigma_S2n_68"]
    c["A"] = c["Z"] + c["N"]
    c["parity"] = np.where(c["Z"] % 2 == 0, "e", "o") + np.where(c["N"] % 2 == 0, "e", "o").astype(object)
    return c


def consensus_pex(nuclei: pd.DataFrame, preset: str) -> pd.DataFrame:
    """Theory-averaged p_ex on the union of all tables.

    A theory missing a nucleus counts as p_ex = 0 if its chain reaches the drip line (the nucleus is
    far past it), and is left out of the average if its table stopped while nuclei were still bound.
    """
    d = nuclei[nuclei["preset"] == preset]
    n_reach = d[d["reaches_dripline"]].groupby("Z")["mass_model"].nunique()
    g = d.dropna(subset=["p_ex"]).groupby(["Z", "N"])
    out = pd.DataFrame({"sum": g["p_ex"].sum(), "n_other": (~d["reaches_dripline"]).groupby([d["Z"], d["N"]]).sum()}).dropna().reset_index()
    out["p_ex"] = out["sum"] / (out["Z"].map(n_reach).fillna(0) + out["n_other"])
    return out[["Z", "N", "p_ex"]]


def deformation_rate(theory: pd.DataFrame) -> pd.DataFrame:
    """|beta2(Z, N) - beta2(Z, N-1)| for every nucleus of a theory table."""
    prev = theory[["Z", "N", "beta2"]].assign(N=theory["N"] + 1).rename(columns={"beta2": "prev"})
    out = theory[["Z", "N", "beta2"]].merge(prev, on=["Z", "N"])
    out["dbeta2"] = (out["beta2"] - out["prev"]).abs()
    return out[["Z", "N", "dbeta2"]]


def build_catalogue(cons: pd.DataFrame, measured: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Unmeasured nuclei within `max_beyond` neutrons of the measured edge of their chain."""
    ccfg, dcfg = cfg["catalogue"], cfg["data"]
    c = cons[(cons["preset"] == cfg["models"]["champion"]) & (cons["n_extended"] == 0)].drop(columns="preset")
    c = c[c["n_theories"] == len(dcfg["theories"])]
    edge = measured.groupby("Z")["N"].agg(["min", "max"])
    c = c.merge(edge, left_on="Z", right_index=True)
    c[["min", "max"]] = c[["min", "max"]].astype(int)
    c["side"] = np.select([c["N"] > c["max"], c["N"] < c["min"]], ["n_rich", "p_rich"], "")
    c["d_beyond_N"] = np.where(c["side"] == "n_rich", c["N"] - c["max"], c["min"] - c["N"])
    c = c[(c["side"] != "") & c["d_beyond_N"].between(1, ccfg["max_beyond"])]
    rate = deformation_rate(load_theory_model(ccfg["beta2_reference"]))
    cut = rate.loc[(rate["Z"] >= dcfg["z_min"]) & (rate["N"] >= dcfg["n_min"]), "dbeta2"].quantile(ccfg["beta2_quantile"])
    c = c.merge(rate, on=["Z", "N"], how="left")
    c["high_dbeta2_flag"] = c["dbeta2"] > cut
    cols = [
        "Z", "N", "A", "parity", "side", "d_beyond_N", "B_th_mean", "B_pred", "sigma_B_68", "sigma_B_95",
        "S2n_pred", "sigma_S2n_68", "sigma_S2n_95", "p_ex", "sigma_within_B", "sigma_within",
        "inter_model_std_B", "inter_model_std_S2n", "high_dbeta2_flag",
    ]
    c = c[cols].rename(columns={"sigma_within": "sigma_within_S2n"})
    return c.sort_values("sigma_S2n_95").reset_index(drop=True)


def waiting_point_targets(cat: pd.DataFrame, wcfg: dict) -> pd.DataFrame:
    """Smallest-sigma(S2n) neutron-rich targets near the r-process closures, one per element."""
    near = np.any([(cat["N"] - m).abs() <= wcfg["margin"] for m in wcfg["magic_n"]], axis=0)
    return cat[near & (cat["side"] == "n_rich")].drop_duplicates("Z").head(wcfg["n_targets"])


def _target_table(t: pd.DataFrame) -> list[str]:
    return _table(
        ["Z", "N", "A", "d", "S2n (MeV)", "σ95 S2n", "GP part", "Theory part", "B (MeV)", "σ95 B", "β₂ flag"],
        [[f"{r['Z']}", f"{r['N']}", f"{r['A']}", f"{r['d_beyond_N']}", f"{r['S2n_pred']:.2f}", f"{r['sigma_S2n_95']:.2f}",
          f"{Z95*r['sigma_within_S2n']:.2f}", f"{Z95*r['inter_model_std_S2n']:.2f}", f"{r['B_pred']:.2f}", f"{r['sigma_B_95']:.2f}",
          "yes" if r["high_dbeta2_flag"] else "no"] for _, r in t.iterrows()],
    )


def heldout_check(cons: pd.DataFrame, nuclei: pd.DataFrame, measured: pd.DataFrame, cut_kev: float) -> pd.DataFrame:
    """Predictions vs. measured nuclei that were excluded from training by the uncertainty cut."""
    held = measured[measured["B_exp_unc"] * 1e3 >= cut_kev][["Z", "N", "A", "B_exp", "B_exp_unc"]]
    rows = []
    for preset in ("S_aniso", "A_both"):
        per = nuclei[(nuclei["preset"] == preset)][["Z", "N", "B_pred", "sigma_B"]]
        con = cons[cons["preset"] == preset][["Z", "N", "B_pred", "sigma_B_68"]].rename(columns={"sigma_B_68": "sigma_B"})
        for label, src in (("single theory", per), ("consensus", con)):
            for size, lo, hi in (("all", 0, 999), ("A < 60", 0, 60), ("A >= 60", 60, 999)):
                m = held[(held["A"] >= lo) & (held["A"] < hi)].merge(src, on=["Z", "N"])
                err, sig = m["B_exp"] - m["B_pred"], np.hypot(m["sigma_B"], m["B_exp_unc"])
                rows.append(
                    {
                        "preset": preset, "prediction": label, "size": size, "n_nuclei": len(m[["Z", "N"]].drop_duplicates()),
                        "rmse_kev": float(np.sqrt((err**2).mean())) * 1e3,
                        "median_exp_unc_kev": float(m["B_exp_unc"].median()) * 1e3,
                        "cov_68": float((err.abs() < 0.994458 * sig).mean()),
                        "cov_95": float((err.abs() < Z95 * sig).mean()),
                    }
                )
    return pd.DataFrame(rows)


def z_group(z: pd.Series, groups: dict) -> pd.Series:
    out = pd.Series("", index=z.index, dtype=object)
    for name, (lo, hi) in groups.items():
        out[z.between(lo, hi)] = name
    return out


def summarize_by_z(drip: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-Z drip line of the equal-weight theory mixture for S_aniso and A_both."""
    rows = []
    for (preset, z), d in drip.groupby(["preset", "Z"]):
        if preset not in (cfg["models"]["baseline"], cfg["models"]["champion"]):
            continue
        rows.append(
            {
                "preset": preset, "Z": z, "n_theories": len(d), "n_last_bound_measured": d["n_start"].iloc[0],
                "N_drip_mean": d["last_bound_mean"].mean(),
                "N_drip_median_min": d["last_bound_median"].min(), "N_drip_median_max": d["last_bound_median"].max(),
                "width95_within_mean": d["last_bound_width95"].mean(),
                "std_within": np.sqrt((d["last_bound_std"] ** 2).mean()),
                "std_between_theories": d["last_bound_mean"].std(ddof=0),
                "std_between_no_outlier": d.loc[d["mass_model"] != cfg["dripline"]["outlier_theory"], "last_bound_mean"].std(ddof=0),
                "width95_first_crossing": d["first_crossing_width95"].mean(),
                "width95_table_only": d["table_only_width95"].mean(),
                "frac_past_table": d["frac_past_table"].mean(),
                "n_bound_new": d["n_bound_new_mean"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out.insert(2, "z_group", z_group(out["Z"], cfg["dripline"]["z_groups"]))
    return out


def width_change(drip: pd.DataFrame, cfg: dict, column: str, *, n_boot: int = 2000) -> pd.DataFrame:
    """A_both vs. S_aniso drip-line spread per Z group; CI resamples elements with all their theories."""
    rng = np.random.default_rng(cfg["experiment"]["seed"])
    d = drip.assign(z_group=z_group(drip["Z"], cfg["dripline"]["z_groups"]))
    rows = []
    for name in cfg["dripline"]["z_groups"]:
        w = d[d["z_group"] == name].pivot_table(index="Z", columns="preset", values=column)
        s, a = w[cfg["models"]["baseline"]].to_numpy(), w[cfg["models"]["champion"]].to_numpy()
        i = rng.integers(0, len(s), size=(n_boot, len(s)))
        boot = a[i].mean(axis=1) / s[i].mean(axis=1)
        rows.append({"z_group": name, "S_aniso": s.mean(), "A_both": a.mean(), "ratio": a.mean() / s.mean(),
                     "ratio_lo": np.percentile(boot, 2.5), "ratio_hi": np.percentile(boot, 97.5)})
    return pd.DataFrame(rows)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    align = [":---"] + ["---:"] * (len(header) - 1)
    return ["| " + " | ".join(r) + " |" for r in (header, align, *rows)] + [""]


def write_markdown_report(res: dict, cfg: dict, out_path: Path) -> None:
    n_th = len(cfg["data"]["theories"])
    lines = [
        "# Experiment 05: Drip-Line Probabilities and Prospective Catalogue",
        "",
        f"GPs trained on all AME2020 nuclei with σ < {cfg['data']['max_exp_unc_kev']:.0f} keV ({res['n_train']} nuclei). "
        f"Theories: {', '.join(t.upper() for t in cfg['data']['theories'])}. AME2026 was not read.",
        "",
        "## 1. Drip-line width: size-scaled vs. stationary GP",
        "",
        f"95% width of $N_{{drip}}$ in neutrons (last 2n-bound even-N isotope), averaged over elements and {n_th} theories. "
        "Brackets: 95% bootstrap over elements.",
        "",
    ]
    labels = {k: f"{k.replace('_', ' ')} (Z = {v[0]}–{v[1]})" for k, v in cfg["dripline"]["z_groups"].items()}
    lines += _table(
        ["Z range", "S_aniso", "A_both", "Ratio A_both / S_aniso"],
        [[labels[r["z_group"]], f"{r['S_aniso']:.1f}", f"{r['A_both']:.1f}", f"{r['ratio']:.2f} [{r['ratio_lo']:.2f}, {r['ratio_hi']:.2f}]"]
         for _, r in res["width"].iterrows()],
    )
    lines += [f"Chains whose table ends above S2n = {cfg['dripline']['max_end_s2n']} MeV never reach the drip line and are excluded. Chains used: "
              + ", ".join(f"{t.upper()} {res['n_chains'][t]}" for t in cfg["data"]["theories"]) + ".", ""]
    lines += ["Per theory, ratio of mean widths:", ""]
    piv = res["width_by_theory"]
    lines += _table(["Theory", *labels.values()], [[f"**{t.upper()}**", *(f"{piv.loc[t, g]:.2f}" for g in labels)] for t in piv.index])

    lines += ["## 2. Within-GP vs. between-theory uncertainty (A_both)", "",
              "Standard deviation of $N_{drip}$ in neutrons. `past table` is the share of draws whose drip line lies beyond "
              "the published table, where S2n is a linear continuation. The drip line usually lies many correlation lengths "
              "beyond the data, so the GP width there is its learned prior spread extrapolated in A, not information from "
              "nearby measurements.", ""]
    b = res["by_z"][res["by_z"]["preset"] == cfg["models"]["champion"]]
    g = b.groupby("z_group")
    lines += _table(
        ["Z range", "GP, within a theory", "Between theories", f"Between theories, without {cfg['dripline']['outlier_theory'].upper()}", "Draws past table"],
        [[labels[k], f"{np.sqrt((g.get_group(k)['std_within']**2).mean()):.1f}",
          f"{np.sqrt((g.get_group(k)['std_between_theories']**2).mean()):.1f}",
          f"{np.sqrt((g.get_group(k)['std_between_no_outlier']**2).mean()):.1f}", f"{g.get_group(k)['frac_past_table'].mean():.0%}"] for k in labels],
    )

    lines += ["## 3. 2n-bound isotopes heavier than any measured one", "",
              f"Expected number with S2n > 0, summed over the {len(res['common_z'])} elements where all theories reach the drip line. The ± is the Monte Carlo spread treating elements as "
              "independent, which understates it. One-neutron emission of odd-N nuclei is not tested, so this is an upper estimate.", ""]
    n = res["bound"]
    lines += _table(["Theory", "S_aniso", "A_both"],
                    [[f"**{t.upper()}**", *(f"{n.loc[(t, p), 'mean']:.0f} ± {n.loc[(t, p), 'std']:.0f}" for p in ("S_aniso", "A_both"))]
                     for t in cfg["data"]["theories"]])

    lines += ["## 4. Covariance effect on S2n (A_both, both partners unmeasured)", "",
              f"Median correlated σ / uncorrelated σ: **{res['cov_ratio']:.2f}** within {cfg['catalogue']['max_beyond']} neutrons of the data, "
              f"**{res['cov_ratio_far']:.2f}** beyond.", ""]

    lines += ["## 5. Check on measured nuclei excluded from training", "",
              "These masses exist in AME2020 but failed the uncertainty cut. Coverage includes the experimental uncertainty, "
              "which is large here, so this is a weak test.", ""]
    lines += _table(["Model, prediction, size", "Nuclei", "RMSE (keV)", "Median exp. σ (keV)", "68% cov.", "95% cov."],
                    [[f"{r['preset']}, {r['prediction']}, {r['size']}", f"{r['n_nuclei']}", f"{r['rmse_kev']:.0f}", f"{r['median_exp_unc_kev']:.0f}",
                      f"{r['cov_68']:.0%}", f"{r['cov_95']:.0%}"] for _, r in res["heldout"].iterrows()])

    if res["stability"] is not None:
        lines += ["## 6. Stability: 57-parameter AV model", "", "Mean 95% drip-line width (neutrons).", ""]
        s = res["stability"]
        lines += _table(["Theory, Z range", *s.columns], [[f"{t.upper()}, {labels[k]}", *(f"{v:.1f}" for v in row)] for (t, k), row in zip(s.index, s.to_numpy())])

    c, t = res["catalogue"], res["targets"]
    rich = c[c["side"] == "n_rich"]
    lines += ["## 7. Prospective catalogue", "",
              f"**{len(c)} nuclei** within {cfg['catalogue']['max_beyond']} neutrons of the measured edge: {len(rich)} neutron-rich, "
              f"{len(c) - len(rich)} proton-rich; {int(c['high_dbeta2_flag'].sum())} carry the deformation flag. "
              "Uncertainties combine GP and between-theory variance. Nuclei measured with σ above the cut are not listed. "
              "On the proton-rich side p_ex is not an existence probability, because proton emission is not modelled.", "",
              f"### Top {len(t)} neutron-rich targets (one per element, smallest σ95(S2n))", ""]
    lines += _target_table(t)
    lines += ["This ranking favours heavy nuclei one step from the data, which are the easiest to predict.", "",
              "### Targets within 2 neutrons of N = 82 or 126 (one per element, smallest σ95(S2n))", ""]
    lines += _target_table(res["waiting"])

    lines += ["## 8. Fitted hyperparameters", ""]
    lines += _table(["Theory, model", "$\\ell_N$", "$\\ell_Z$", "α_len", "α_amp", "α_par", "LML", "Converged"],
                    [[f"{r['mass_model'].upper()}, {r['preset']}", f"{r['ell_N']:.2f}", f"{r['ell_Z']:.2f}",
                      *(f"{r[k]:+.2f}" if np.isfinite(r.get(k, np.nan)) else "-" for k in ("alpha_len", "alpha_amp", "alpha_par")),
                      f"{r['log_marginal_likelihood']:.0f}", str(r["converged"])] for _, r in res["meta"].iterrows()])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    dcfg, champion, baseline = cfg["data"], cfg["models"]["champion"], cfg["models"]["baseline"]
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    measured = load_ame(str(dcfg["ame_version"]), z_min=dcfg["z_min"], n_min=dcfg["n_min"], max_exp_unc_kev=None)
    nuclei, drip, meta = load_core(cfg)
    cons = build_consensus(nuclei)
    by_z = summarize_by_z(drip, cfg)
    cat = build_catalogue(cons, measured, cfg)
    targets = cat[cat["side"] == "n_rich"].drop_duplicates("Z").head(cfg["catalogue"]["n_targets"])

    main_drip = drip[drip["preset"].isin([baseline, champion])]
    grouped = main_drip.assign(z_group=z_group(main_drip["Z"], cfg["dripline"]["z_groups"]))
    w = grouped.pivot_table(index=["mass_model", "z_group"], columns="preset", values="last_bound_width95")
    order = list(cfg["dripline"]["z_groups"])
    by_theory = (w[champion] / w[baseline]).unstack()[order].reindex(dcfg["theories"])

    stab_cfg, stability = cfg["models"]["stability"], None
    if (drip["preset"] == stab_cfg["preset"]).any():
        s = drip[drip["mass_model"].isin(stab_cfg["theories"])]
        s = s.assign(z_group=pd.Categorical(z_group(s["Z"], cfg["dripline"]["z_groups"]), order, ordered=True))
        stability = s.pivot_table(index=["mass_model", "z_group"], columns="preset", values="last_bound_width95", observed=True)
        stability = stability[[baseline, champion, stab_cfg["preset"]]]

    # Totals are only comparable over elements whose drip line every theory reaches
    n_ok = main_drip[main_drip["preset"] == champion].groupby("Z").size()
    common = n_ok.index[n_ok == len(dcfg["theories"])]
    bound = main_drip[main_drip["Z"].isin(common)].groupby(["mass_model", "preset"]).agg(mean=("n_bound_new_mean", "sum"), var=("n_bound_new_var", "sum"))
    bound["std"] = np.sqrt(bound["var"])
    edge = measured.groupby("Z")["N"].max()
    a = nuclei[(nuclei["preset"] == champion) & (nuclei["case"] == "A") & ~nuclei["extended"]]
    beyond = a["N"] - a["Z"].map(edge)
    ratio = a["sigma_S2n"] / a["sigma_S2n_naive"]
    near = beyond.between(1, cfg["catalogue"]["max_beyond"])

    res = {
        "n_train": int(meta["n_train"].max()),
        "width": width_change(main_drip, cfg, "last_bound_width95"),
        "width_by_theory": by_theory,
        "by_z": by_z,
        "bound": bound,
        "common_z": common,
        "n_chains": main_drip[main_drip["preset"] == champion].groupby("mass_model").size(),
        "cov_ratio": float(ratio[near].median()),
        "cov_ratio_far": float(ratio[beyond > cfg["catalogue"]["max_beyond"]].median()),
        "heldout": heldout_check(cons, nuclei, measured, dcfg["max_exp_unc_kev"]),
        "stability": stability,
        "catalogue": cat,
        "targets": targets,
        "waiting": waiting_point_targets(cat, cfg["catalogue"]["waiting_point_targets"]),
        "meta": meta,
    }
    by_z.round(4).to_csv(RESULTS_DIR / "dripline_summary_by_Z.csv", index=False)
    drip.to_csv(RESULTS_DIR / "dripline_by_theory.csv", index=False)
    cat.round(5).to_csv(RESULTS_DIR / "prospective_catalogue.csv", index=False)
    targets.round(5).to_csv(RESULTS_DIR / "top20_targets.csv", index=False)
    res["waiting"].round(5).to_csv(RESULTS_DIR / "waiting_point_targets.csv", index=False)
    res["heldout"].round(4).to_csv(RESULTS_DIR / "heldout_check.csv", index=False)
    write_markdown_report(res, cfg, RESULTS_DIR / "report.md")

    pex = consensus_pex(nuclei, champion)
    pex = pex[pex["N"] > pex["Z"].map(edge)]
    single = nuclei[(nuclei["mass_model"] == "ws4") & ~nuclei["extended"] & (nuclei["N"] > nuclei["Z"].map(edge))]
    plot_pex_charts(
        [(f"WS4 + {baseline}", single[single["preset"] == baseline]), (f"WS4 + {champion}", single[single["preset"] == champion]),
         (f"Six-theory consensus, {champion}", pex)],
        measured, title="Two-neutron existence probability", out_path=fig_dir / "dripline_pex_chart.png",
    )
    plot_dripline_width(main_drip, title="Drip-line uncertainty from the GP alone", out_path=fig_dir / "dripline_width_by_Z.png")
    partner = measured[["Z", "N", "B_exp"]].assign(N=measured["N"] + 2).rename(columns={"B_exp": "B2"})
    ms = measured.merge(partner, on=["Z", "N"])
    ms["S2n_exp"] = ms["B_exp"] - ms["B2"]
    panels = [(z, p["magic_n"]) for p in cfg["figures"]["waiting_points"] for z in p["z"]]
    plot_waiting_points(cons, ms, panels, title="S2n across the r-process waiting points (GP uncertainty only)", out_path=fig_dir / "rprocess_waiting_points.png")
    plot_catalogue_map(cat, targets, measured, title="Prospective S2n catalogue", out_path=fig_dir / "catalogue_uncertainty_map.png")
    print(f"Done! Results written to {RESULTS_DIR.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
