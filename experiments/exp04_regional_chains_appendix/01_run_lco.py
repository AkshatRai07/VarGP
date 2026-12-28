#!/usr/bin/env python3
"""Stage 1 of Experiment 04: Interleaved Leave-Chain-Out (LCO) cross-validation.

Holds out entire isotopic chains Z using 10-fold interleaved-by-Z partitioning
(held-out chains spaced by 10 protons >> ell_Z ~ 2-3, so every held-out chain
retains its Z-1 and Z+1 neighbors in training—matching exact LOCO geometry at
~10x lower cost).

Evaluates both binding energies B(Z, N) and correlated S2n(Z, N) for `S_aniso`
and `A_both` across the 6 independent nuclear-physics families.

Parallelism:
  Pass `--workers W --threads T` to run the 60 independent `(theory, lco_fold)`
  jobs across `W` clean subprocesses (each with `T` BLAS/OMP/JAX threads).

Outputs saved per fold in `results/exp04_regional_chains_appendix/lco/` (gitignored).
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

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_ame, load_theory_model, theory_model_available
from src.data.splits import annotate_regions, assign_nine_region, interleaved_lco_splits
from src.evaluation.s2n import propagate_s2n
from src.models.nonstationary_gp import EXP03_MODEL_PRESETS, make_exp03_model

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp04_regional_chains_appendix"
LCO_OUT_DIR = RESULTS_DIR / "lco"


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


def _load_warm(meta_path: Path) -> dict[str, float]:
    if not meta_path.exists():
        return {}
    try:
        return dict(json.loads(meta_path.read_text(encoding="utf-8")).get("raw_params", {}))
    except Exception:
        return {}


def dispatch_parallel(args, lcfg: dict, available_theories: list[str]) -> int:
    n_folds = int(lcfg["n_folds"])
    fids = args.folds if args.folds else [f"lco{i}" for i in range(n_folds)]
    presets = list(args.models)

    tasks: list[tuple[str, str]] = []
    for theory_name in available_theories:
        for fid in fids:
            if not args.force and all(
                (LCO_OUT_DIR / f"lco__{theory_name}__{fid}__{p}_meta.json").exists()
                for p in presets
            ):
                continue
            tasks.append((theory_name, fid))

    if not tasks:
        print("All requested Stage 1 LCO tasks are already cached!", flush=True)
        return 0

    print(
        f"Dispatching {len(tasks)} independent LCO (theory, fold) jobs across "
        f"{args.workers} workers x {args.threads} BLAS/JAX threads each...",
        flush=True,
    )
    env = make_worker_env(args.threads)
    t_all = time.perf_counter()
    failures: list[str] = []

    def _run_one(task: tuple[str, str]):
        theory_name, fid = task
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--workers",
            "1",
            "--theories",
            theory_name,
            "--folds",
            fid,
            "--models",
            *presets,
        ]
        if args.force:
            cmd.append("--force")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        return task, proc.returncode, dt, proc.stderr if proc.returncode != 0 else proc.stdout

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            task, rc, dt, out = fut.result()
            done += 1
            theory_name, fid = task
            if rc == 0:
                print(f"[{done:3d}/{len(tasks)}] DONE lco | {theory_name:<9} | {fid:<6} ({dt:.1f}s)", flush=True)
            else:
                msg = f"lco | {theory_name} | {fid} (rc={rc})"
                failures.append(msg)
                print(f"[{done:3d}/{len(tasks)}] FAIL {msg}\n{out[-1200:]}", flush=True)

    tot_dt = time.perf_counter() - t_all
    print(f"\nStage 1 LCO finished {done - len(failures)}/{len(tasks)} jobs in {tot_dt/60.0:.1f} min.", flush=True)
    return 1 if failures else 0


def main() -> int:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    mcfg = cfg["models"]
    lcfg = cfg["lco"]

    parser = argparse.ArgumentParser(description="Run Stage 1 interleaved Leave-Chain-Out CV for Exp 04.")
    parser.add_argument("--theories", nargs="+", default=list(lcfg["theories"]), help="Theories to run.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(lcfg["presets"]),
        choices=list(EXP03_MODEL_PRESETS.keys()),
        help="GP presets to fit.",
    )
    parser.add_argument("--folds", nargs="+", default=None, help="Optional fold IDs (e.g. lco0 lco1).")
    parser.add_argument("--workers", type=int, default=1, help="Parallel subprocess workers.")
    parser.add_argument("--threads", type=int, default=4, help="BLAS/OMP/JAX threads per worker.")
    parser.add_argument("--force", action="store_true", help="Re-fit cached folds.")
    args = parser.parse_args()

    available_theories = []
    for t in args.theories:
        if theory_model_available(t):
            available_theories.append(t)
        else:
            print(f"  [warn] Missing theory '{t}' (fetch with data/fetch_data.py --only {t})", flush=True)

    if args.workers > 1:
        return dispatch_parallel(args, lcfg, available_theories)

    ame20 = load_ame(
        "2020",
        z_min=dcfg["z_min"],
        n_min=dcfg["n_min"],
        max_exp_unc_kev=dcfg["max_exp_unc_kev"],
    )
    LCO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    wanted_folds = set(args.folds) if args.folds else None

    for theory_name in available_theories:
        theory_df = load_theory_model(theory_name)
        folds = interleaved_lco_splits(ame20, theory_df, n_folds=int(lcfg["n_folds"]), parity_mode="all")

        for fold_id, train_df, test_df in folds:
            if wanted_folds is not None and fold_id not in wanted_folds:
                continue

            X_tr = train_df[["Z", "N"]].to_numpy(dtype=float)
            y_tr = train_df["residual"].to_numpy(dtype=float)
            e_tr = train_df["B_exp_unc"].to_numpy(dtype=float)
            X_te = test_df[["Z", "N"]].to_numpy(dtype=float)

            warm_cache: dict[str, dict[str, float]] = {}
            for preset in args.models:
                tag = f"lco__{theory_name}__{fold_id}__{preset}"
                mass_p = LCO_OUT_DIR / f"{tag}_mass.csv"
                s2n_p = LCO_OUT_DIR / f"{tag}_s2n.csv"
                meta_p = LCO_OUT_DIR / f"{tag}_meta.json"

                if not args.force and mass_p.exists() and s2n_p.exists() and meta_p.exists():
                    print(f"  [skip] {tag} (cached)", flush=True)
                    warm_cache[preset] = _load_warm(meta_p)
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
                pred = gp.predict(X_te, return_cov=True)
                hp = gp.hyperparameters()
                raw_p = gp.raw_param_dict()
                warm_cache[preset] = raw_p

                m_df = annotate_regions(test_df, margin=int(dcfg["magic_margin"])).copy()
                m_df["nine_region"] = assign_nine_region(m_df["Z"])
                m_df["fold"] = fold_id
                m_df["pred_mean"] = pred.mean
                m_df["pred_std"] = pred.std
                m_df.to_csv(mass_p, index=False)

                s_df = propagate_s2n(train_df, test_df, pred.mean, pred.cov)
                s_df = annotate_regions(s_df, margin=int(dcfg["magic_margin"]))
                s_df["nine_region"] = assign_nine_region(s_df["Z"])
                s_df["fold"] = fold_id
                s_df.to_csv(s2n_p, index=False)

                meta_p.write_text(
                    json.dumps(
                        {
                            "split": "lco",
                            "theory": theory_name,
                            "fold": fold_id,
                            "preset": preset,
                            "n_train": int(len(train_df)),
                            "n_test_mass": int(len(m_df)),
                            "n_test_s2n": int(len(s_df)),
                            "hyperparameters": hp,
                            "raw_params": raw_p,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                print(
                    f"  [{tag}] conv={hp['converged']} it={hp['n_iter']:3d} "
                    f"LML={hp['log_marginal_likelihood']:.1f} ({hp['fit_time_sec']:.1f}s)",
                    flush=True,
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
