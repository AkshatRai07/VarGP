#!/usr/bin/env python3
"""Stage 1 of Experiment 05: fit AME2020 GPs and propagate them to the neutron drip line.

For each (theory, preset): fit on all measured AME2020 nuclei passing the uncertainty cut, then
predict every other isotope chain by chain. Saves into results/exp05_dripline_and_catalogue/core/:
  {theory}__{preset}_nuclei.csv.gz   per-nucleus B, S2n, uncertainties, p_ex
  {theory}__{preset}_dripline.csv    per-Z Monte Carlo drip-line summary
  {theory}__{preset}_meta.json       fitted hyperparameters
Finished (theory, preset) pairs are skipped unless --force is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_ame, load_theory_model, merge_exp_and_theory, theory_model_available
from src.evaluation.dripline import extend_theory_chain, propagate_chain, sample_dripline
from src.models.nonstationary_gp import make_exp03_model

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
CORE_OUT_DIR = PROJECT_ROOT / "results" / "exp05_dripline_and_catalogue" / "core"


def last_known_bound_even_n(measured_chain: pd.DataFrame) -> int:
    """Heaviest even-N measured isotope with S2n_exp > 0 (or no measured partner to test it)."""
    b = dict(zip(measured_chain["N"].astype(int), measured_chain["B_exp"]))
    even = [n for n in b if n % 2 == 0]
    ok = [n for n in even if n - 2 not in b or b[n] - b[n - 2] > 0]
    return max(ok) if ok else min(b)


def table_end_s2n(chain: pd.DataFrame) -> float:
    """Theory S2n of the heaviest even-N isotope in the published table."""
    b = dict(zip(chain["N"].astype(int), chain["B_th"]))
    n = max((n for n in b if n % 2 == 0 and n - 2 in b), default=None)
    return b[n] - b[n - 2] if n is not None else float("inf")


def propagate_theory(gp, theory: pd.DataFrame, train: pd.DataFrame, measured: pd.DataFrame, dcfg: dict, seed: int):
    nuclei, drip = [], []
    for z, meas_z in measured.groupby("Z"):
        chain = theory[theory["Z"] == z]
        train_z = train[train["Z"] == z]
        if chain.empty or train_z.empty:
            continue
        reached = table_end_s2n(chain) <= dcfg["max_end_s2n"]
        ext = extend_theory_chain(chain, dcfg["n_extra"] if reached else 0)
        # Same random numbers for every preset, so presets differ only through the GP
        rng = np.random.default_rng([seed, int(z)])
        table, s_draw, n_arr = propagate_chain(gp, ext, train_z, n_draws=dcfg["n_draws"], rng=rng)

        if not reached:
            nuclei.append(table.assign(reaches_dripline=False))
            continue
        n_start, n_end = last_known_bound_even_n(meas_z), int(chain["N"].max())
        d = sample_dripline(s_draw, n_arr, n_start=n_start, n_table_end=n_end)
        row = {"Z": int(z), "n_start": n_start, "n_table_end": n_end}
        for name, x in d.items():
            q = np.percentile(x, [2.5, 16, 50, 84, 97.5], method="nearest")
            row.update({f"{name}_{k}": v for k, v in zip(("q025", "q16", "median", "q84", "q975"), q)})
            row[f"{name}_width95"] = q[4] - q[0]
            row[f"{name}_mean"], row[f"{name}_std"] = x.mean(), x.std()
        row["frac_past_table"] = float(np.mean(d["last_bound"] > n_end))
        # 2n-bound isotopes (any N parity) heavier than every measured one
        new = (n_arr > int(meas_z["N"].max())) & np.isfinite(s_draw).all(axis=0)
        count = (s_draw[:, new] > 0).sum(axis=1)
        row["n_bound_new_mean"], row["n_bound_new_var"] = float(count.mean()), float(count.var())
        drip.append(row)
        nuclei.append(table.assign(reaches_dripline=True))
    return pd.concat(nuclei, ignore_index=True), pd.DataFrame(drip)


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    dcfg, mcfg = cfg["data"], cfg["models"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--theories", nargs="+", default=list(dcfg["theories"]))
    parser.add_argument("--force", action="store_true", help="Re-fit even if cached outputs exist.")
    args = parser.parse_args()

    cut = {"z_min": dcfg["z_min"], "n_min": dcfg["n_min"]}
    train_ame = load_ame(str(dcfg["ame_version"]), max_exp_unc_kev=dcfg["max_exp_unc_kev"], **cut)
    measured = load_ame(str(dcfg["ame_version"]), max_exp_unc_kev=None, **cut)
    CORE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name in args.theories:
        if not theory_model_available(name):
            print(f"  [warn] Raw data for '{name}' not found. Run: python data/fetch_data.py --only {name}", flush=True)
            continue
        theory = load_theory_model(name)
        theory = theory[(theory["Z"] >= dcfg["z_min"]) & (theory["N"] >= dcfg["n_min"])]
        train = merge_exp_and_theory(train_ame, theory)
        X = train[["Z", "N"]].to_numpy(dtype=float)
        presets = [mcfg["baseline"], mcfg["champion"]]
        if name in mcfg["stability"]["theories"]:
            presets.append(mcfg["stability"]["preset"])

        warm = None
        for preset in presets:  # each preset is warm-started from the previous, simpler one
            stem = CORE_OUT_DIR / f"{name}__{preset}"
            meta_path = Path(f"{stem}_meta.json")
            if meta_path.exists() and not args.force:
                print(f"  [skip] {stem.name} (cached)", flush=True)
                warm = json.loads(meta_path.read_text(encoding="utf-8"))["raw_params"]
                continue
            gp = make_exp03_model(
                preset,
                kernel_type=mcfg["kernel_type"],
                use_parity_kernel=mcfg["use_parity_kernel"],
                maxiter=mcfg["maxiter"],
                warm_start_params=warm,
            )
            gp.fit(X, train["residual"].to_numpy(), train["B_exp_unc"].to_numpy())
            warm = gp.raw_param_dict()
            nuclei, drip = propagate_theory(gp, theory, train, measured, cfg["dripline"], cfg["experiment"]["seed"])
            nuclei.round(5).to_csv(f"{stem}_nuclei.csv.gz", index=False)
            drip.round(4).to_csv(f"{stem}_dripline.csv", index=False)
            hp = gp.hyperparameters()
            meta = {"theory": name, "preset": preset, "n_train": len(train), "hyperparameters": hp, "raw_params": warm}
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            print(
                f"  [{stem.name}] conv={hp['converged']} it={hp['n_iter']} lZ={hp['ell_Z']:.2f} lN={hp['ell_N']:.2f} "
                f"LML={hp['log_marginal_likelihood']:.1f} ({hp['fit_time_sec']:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
