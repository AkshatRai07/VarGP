#!/usr/bin/env python3
"""Stage 2 of Experiment 04: Iconic isotopic-chain case studies (Ca, Sr, Sn, Dy, Pb).

For each configured theory, holds out the neutron-rich tail (`n_holdout_tail = 4`
measured isotopes) of the 5 iconic chains (Ca Z=20, Sr Z=38, Sn Z=50, Dy Z=66,
Pb Z=82), fits `S_aniso` and `A_both` strictly on the remaining AME2020 nuclei,
and predicts complete chain curves (both mass residuals and exact correlated S2n
with 68%/95% uncertainty bands) across the entire measured range PLUS 4 neutrons
beyond the AME2020 boundary.

Outputs lightweight CSVs into `results/exp04_regional_chains_appendix/chain_slices/`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_ame, load_theory_model, merge_exp_and_theory, theory_model_available
from src.models.nonstationary_gp import EXP03_MODEL_PRESETS, make_exp03_model

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp04_regional_chains_appendix"
CHAINS_OUT_DIR = RESULTS_DIR / "chain_slices"


def make_worker_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    t = str(max(1, int(threads)))
    env["OPENBLAS_NUM_THREADS"] = t
    env["OMP_NUM_THREADS"] = t
    env["MKL_NUM_THREADS"] = t
    env["NUMEXPR_NUM_THREADS"] = t
    env["XLA_FLAGS"] = f"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads={t}"
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_vargp")
    return env


def dispatch_parallel(args, available_theories: list[str]) -> int:
    tasks = []
    for t in available_theories:
        if not args.force and all(
            (CHAINS_OUT_DIR / f"chains__{t}__{p}.csv").exists() for p in args.models
        ):
            continue
        tasks.append(t)

    if not tasks:
        print("All Stage 2 chain-slice curves are already cached!", flush=True)
        return 0

    n_workers = min(args.workers, len(tasks))
    print(
        f"Dispatching {len(tasks)} chain-slice theory jobs across "
        f"{n_workers} workers x {args.threads} BLAS/JAX threads each...",
        flush=True,
    )
    env = make_worker_env(args.threads)
    t_all = time.perf_counter()
    failures: list[str] = []

    def _run_one(theory_name: str):
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--workers",
            "1",
            "--theories",
            theory_name,
            "--models",
            *args.models,
        ]
        if args.force:
            cmd.append("--force")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        return theory_name, proc.returncode, time.perf_counter() - t0, proc.stderr if proc.returncode != 0 else proc.stdout

    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for fut in as_completed([pool.submit(_run_one, t) for t in tasks]):
            tname, rc, dt, out = fut.result()
            done += 1
            if rc == 0:
                print(f"[{done}/{len(tasks)}] DONE chain_slices | {tname:<9} ({dt:.1f}s)", flush=True)
            else:
                failures.append(f"{tname} (rc={rc})")
                print(f"[{done}/{len(tasks)}] FAIL chain_slices | {tname}\n{out[-1200:]}", flush=True)

    print(f"\nStage 2 chain slices finished in {(time.perf_counter() - t_all)/60.0:.1f} min.", flush=True)
    return 1 if failures else 0


def compute_chain_curves(
    gp,
    full_merged: pd.DataFrame,
    theory_df: pd.DataFrame,
    held_keys: set[tuple[int, int]],
    z_chains: list[int],
    n_extrap_beyond: int,
) -> pd.DataFrame:
    """Predict mass residuals and correlated S2n along every integer N of each iconic chain."""
    exp_map = {
        (int(r.Z), int(r.N)): (float(r.B_exp), float(r.B_exp_unc), float(r.residual))
        for r in full_merged.itertuples(index=False)
    }
    th_map = {
        (int(r.Z), int(r.N)): (float(r.B_th), float(r.beta2) if pd.notna(r.beta2) else np.nan)
        for r in theory_df.itertuples(index=False)
    }

    rows = []
    for z_val in z_chains:
        meas_ns = sorted(n for (z, n) in exp_map if z == z_val)
        if not meas_ns:
            continue
        n_min = meas_ns[0]
        n_max = meas_ns[-1] + int(n_extrap_beyond)
        grid_ns = [n for n in range(n_min, n_max + 1) if (z_val, n) in th_map]
        if not grid_ns:
            continue

        X_chain = np.column_stack([np.full(len(grid_ns), float(z_val)), np.asarray(grid_ns, dtype=float)])
        pred = gp.predict(X_chain, return_cov=True)
        n_to_idx = {n: i for i, n in enumerate(grid_ns)}

        for i, n_val in enumerate(grid_ns):
            key = (z_val, n_val)
            b_th, beta2 = th_map[key]
            b_pred = b_th + float(pred.mean[i])
            b_std = float(pred.std[i])

            if key in exp_map:
                b_exp, b_unc, resid_true = exp_map[key]
                status = "test_holdout" if key in held_keys else "train"
            else:
                b_exp, b_unc, resid_true = np.nan, np.nan, np.nan
                status = "unmeasured"

            # Correlated S2n(Z, N) = B(Z, N) - B(Z, N - 2)
            p_key = (z_val, n_val - 2)
            s2n_th = np.nan
            s2n_true = np.nan
            s2n_exp_unc = np.nan
            s2n_pred = np.nan
            s2n_gp_std = np.nan

            if p_key in th_map and (n_val - 2) in n_to_idx:
                b_th_p, _ = th_map[p_key]
                j = n_to_idx[n_val - 2]
                s2n_th = b_th - b_th_p

                if key in exp_map and p_key in exp_map:
                    s2n_true = b_exp - exp_map[p_key][0]
                    s2n_exp_unc = float(np.hypot(b_unc, exp_map[p_key][1]))

                # Use exact posterior covariance across the chain for smooth S2n curve & bands
                b_pred_p = b_th_p + float(pred.mean[j])
                s2n_pred = b_pred - b_pred_p
                var_s2n = float(max(pred.cov[i, i] + pred.cov[j, j] - 2.0 * pred.cov[i, j], 1e-18))
                s2n_gp_std = float(np.sqrt(var_s2n))

            rows.append(
                {
                    "Z": z_val,
                    "N": n_val,
                    "A": z_val + n_val,
                    "status": status,
                    "B_th": b_th,
                    "B_exp": b_exp,
                    "B_exp_unc": b_unc,
                    "beta2": beta2,
                    "residual_true": resid_true,
                    "residual_pred": float(pred.mean[i]),
                    "residual_std": b_std,
                    "S2n_th": s2n_th,
                    "S2n_true": s2n_true,
                    "S2n_exp_unc": s2n_exp_unc,
                    "S2n_pred": s2n_pred,
                    "S2n_gp_std": s2n_gp_std,
                }
            )

    return pd.DataFrame(rows)


def main() -> int:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    mcfg = cfg["models"]
    ccfg = cfg["chain_slices"]

    parser = argparse.ArgumentParser(description="Run Stage 2 iconic isotopic-chain slices for Exp 04.")
    parser.add_argument("--theories", nargs="+", default=list(ccfg["theories"]), help="Theories to run.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ccfg["presets"]),
        choices=list(EXP03_MODEL_PRESETS.keys()),
        help="GP presets to fit.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel subprocess workers.")
    parser.add_argument("--threads", type=int, default=4, help="BLAS/OMP/JAX threads per worker.")
    parser.add_argument("--force", action="store_true", help="Re-fit cached curves.")
    args = parser.parse_args()

    available_theories = [t for t in args.theories if theory_model_available(t)]
    for t in args.theories:
        if t not in available_theories:
            print(f"  [warn] Missing theory '{t}'", flush=True)

    if args.workers > 1:
        return dispatch_parallel(args, available_theories)

    ame20 = load_ame(
        "2020",
        z_min=dcfg["z_min"],
        n_min=dcfg["n_min"],
        max_exp_unc_kev=dcfg["max_exp_unc_kev"],
    )
    z_chains = [int(z) for z in ccfg["z_chains"]]
    n_hold = int(ccfg["n_holdout_tail"])
    n_extrap = int(ccfg["n_extrap_beyond"])
    CHAINS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    for theory_name in available_theories:
        theory_df = load_theory_model(theory_name)
        merged = merge_exp_and_theory(ame20, theory_df)

        # Hold out the outer `n_hold` neutron-rich measured isotopes of each iconic chain
        held_keys: set[tuple[int, int]] = set()
        for z_val in z_chains:
            sub_z = merged[merged["Z"] == z_val].sort_values("N")
            for r in sub_z.tail(n_hold).itertuples(index=False):
                held_keys.add((int(r.Z), int(r.N)))

        is_held = [((int(z), int(n)) in held_keys) for z, n in zip(merged["Z"], merged["N"])]
        train_df = merged[[not h for h in is_held]].reset_index(drop=True)

        X_tr = train_df[["Z", "N"]].to_numpy(dtype=float)
        y_tr = train_df["residual"].to_numpy(dtype=float)
        e_tr = train_df["B_exp_unc"].to_numpy(dtype=float)

        warm_cache: dict[str, dict[str, float]] = {}
        for preset in args.models:
            out_csv = CHAINS_OUT_DIR / f"chains__{theory_name}__{preset}.csv"
            out_meta = CHAINS_OUT_DIR / f"chains__{theory_name}__{preset}_meta.json"
            if not args.force and out_csv.exists() and out_meta.exists():
                print(f"  [skip] chains__{theory_name}__{preset} (cached)", flush=True)
                warm_cache[preset] = dict(json.loads(out_meta.read_text(encoding="utf-8")).get("raw_params", {}))
                continue

            warm = warm_cache.get("S_aniso") if preset != "S_aniso" else None
            gp = make_exp03_model(
                preset,
                kernel_type=mcfg["kernel_type"],
                use_parity_kernel=bool(mcfg["use_parity_kernel"]),
                maxiter=int(mcfg["maxiter"]),
                warm_start_params=warm,
            )
            gp.fit(X_tr, y_tr, y_err=e_tr)
            hp = gp.hyperparameters()
            raw_p = gp.raw_param_dict()
            warm_cache[preset] = raw_p

            curves_df = compute_chain_curves(gp, merged, theory_df, held_keys, z_chains, n_extrap)
            curves_df.to_csv(out_csv, index=False)
            out_meta.write_text(
                json.dumps(
                    {
                        "theory": theory_name,
                        "preset": preset,
                        "z_chains": z_chains,
                        "n_holdout_tail": n_hold,
                        "n_extrap_beyond": n_extrap,
                        "hyperparameters": hp,
                        "raw_params": raw_p,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"  [chains__{theory_name}__{preset}] conv={hp['converged']} it={hp['n_iter']:3d} "
                f"LML={hp['log_marginal_likelihood']:.1f} ({hp['fit_time_sec']:.1f}s)",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
