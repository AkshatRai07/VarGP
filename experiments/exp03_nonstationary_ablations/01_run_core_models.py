#!/usr/bin/env python3
"""Stage 1 of Experiment 03: Fit and cache core stationary & non-stationary GP models.

Runs the full model hierarchy (`S_iso`, `S_aniso`, `A_amp`, `A_len`, `A_both`,
`V`, `AV`, `H`, `AH`) on:
  - `hiding_cv`     : 6 smooth neutron-rich hiding cuts across AME2020 (cv0..cv5)
  - `chronological` : AME2016 -> newly measured AME2020 masses (ame16_20)

Parallelism:
  Pass `--workers W --threads T` to dispatch independent `(split, theory, fold)`
  tasks across `W` clean subprocesses (each using `T` BLAS/OMP/JAX threads).
  For 9 theories x (6 cv + 1 chrono) = 63 independent tasks, e.g.:
    --workers 24 --threads 4   (saturates 96 physical cores cleanly on a 192-thread Xeon)

Every `(split, theory, fold, model)` is saved independently into
`results/exp03_nonstationary_ablations/core/`, so runs are 100% race-free and resumable.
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

from src.data.baselines import build_ldm_table
from src.data.loaders import load_ame, load_theory_model, theory_model_available
from src.data.splits import annotate_regions, chronological_split, smooth_hiding_split
from src.evaluation.s2n import propagate_s2n
from src.models.nonstationary_gp import EXP03_MODEL_PRESETS, make_exp03_model

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp03_nonstationary_ablations"
CORE_OUT_DIR = RESULTS_DIR / "core"

# Warm-start parent for each preset to improve convergence speed & stability
WARM_START_PARENT = {
    "S_iso": None,
    "S_aniso": "S_iso",
    "A_amp": "S_aniso",
    "A_len": "S_aniso",
    "A_both": "S_aniso",
    "V": "S_aniso",
    "AV": "A_both",
    "H": "S_aniso",
    "AH": "A_both",
}


def fold_ids_for_split(split_name: str, scfg: dict) -> list[str]:
    if split_name == "chronological":
        return ["ame16_20"]
    if split_name == "hiding_cv":
        return [f"cv{int(s)}" for s in scfg["hiding_cv"]["seeds"]]
    raise ValueError(f"Unsupported split '{split_name}'.")


def build_folds(
    theory_name: str,
    split_name: str,
    ame16: pd.DataFrame,
    ame20: pd.DataFrame,
    scfg: dict,
    *,
    only_folds: list[str] | None = None,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Return list of `(fold_id, train_df, test_df)` with leak-free LDM refitting."""
    wanted = set(only_folds) if only_folds else None
    folds: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []

    if split_name == "chronological":
        if wanted is not None and "ame16_20" not in wanted:
            return folds
        if theory_name == "ldm":
            union = pd.concat(
                [ame16[["Z", "N", "A"]], ame20[["Z", "N", "A"]]], ignore_index=True
            ).drop_duplicates(["Z", "N"])
            theory_df, _ = build_ldm_table(union, fit_df=ame16)
        else:
            theory_df = load_theory_model(theory_name)
        tr, te = chronological_split(ame16, ame20, theory_df, parity_mode="all")
        folds.append(("ame16_20", tr, te))
        return folds

    if split_name == "hiding_cv":
        hcfg = scfg["hiding_cv"]
        seeds = list(hcfg["seeds"])
        keep_range = tuple(hcfg["keep_range"])
        reach = int(hcfg["reach"])
        min_keep = int(hcfg["min_keep"])

        if theory_name != "ldm":
            theory_df = load_theory_model(theory_name)
            for seed in seeds:
                fid = f"cv{int(seed)}"
                if wanted is not None and fid not in wanted:
                    continue
                tr, te = smooth_hiding_split(
                    ame20,
                    theory_df,
                    seed=int(seed),
                    keep_range=keep_range,
                    reach=reach,
                    min_keep=min_keep,
                )
                folds.append((fid, tr, te))
            return folds

        dummy_th = ame20[["Z", "N", "A"]].copy()
        dummy_th["B_th"] = 0.0
        dummy_th["beta2"] = np.nan
        for seed in seeds:
            fid = f"cv{int(seed)}"
            if wanted is not None and fid not in wanted:
                continue
            tr_idx_df, _ = smooth_hiding_split(
                ame20,
                dummy_th,
                seed=int(seed),
                keep_range=keep_range,
                reach=reach,
                min_keep=min_keep,
            )
            ldm_df, _ = build_ldm_table(ame20[["Z", "N", "A"]], fit_df=tr_idx_df)
            tr, te = smooth_hiding_split(
                ame20,
                ldm_df,
                seed=int(seed),
                keep_range=keep_range,
                reach=reach,
                min_keep=min_keep,
            )
            folds.append((fid, tr, te))
        return folds

    raise ValueError(f"Unsupported split '{split_name}'.")


def load_warm_start_from_meta(meta_path: Path) -> dict[str, float]:
    if not meta_path.exists():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return dict(meta.get("raw_params", {}))
    except Exception:
        return {}


def run_and_save_single_fold(
    *,
    out_dir: Path,
    tag_prefix: str,
    split_name: str,
    theory_name: str,
    fold_id: str,
    preset: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    kernel_type: str,
    use_parity_kernel: bool,
    maxiter: int,
    magic_margin: int,
    warm_start: dict[str, float] | None = None,
    variant: str | None = None,
    force: bool = False,
) -> dict[str, float]:
    """Fit one `(split, theory, fold, preset)` and save CSV + JSON atomically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mass_path = out_dir / f"{tag_prefix}_mass.csv"
    s2n_path = out_dir / f"{tag_prefix}_s2n.csv"
    meta_path = out_dir / f"{tag_prefix}_meta.json"

    if not force and mass_path.exists() and s2n_path.exists() and meta_path.exists():
        print(f"  [skip] {tag_prefix} (cached)", flush=True)
        return load_warm_start_from_meta(meta_path)

    X_tr = train_df[["Z", "N"]].to_numpy(dtype=float)
    y_tr = train_df["residual"].to_numpy(dtype=float)
    e_tr = train_df["B_exp_unc"].to_numpy(dtype=float)
    X_te = test_df[["Z", "N"]].to_numpy(dtype=float)

    gp = make_exp03_model(
        preset,
        kernel_type=kernel_type,
        use_parity_kernel=use_parity_kernel,
        maxiter=maxiter,
        warm_start_params=warm_start or None,
    )
    gp.fit(X_tr, y_tr, y_err=e_tr)
    pred = gp.predict(X_te, return_cov=True)
    hp = gp.hyperparameters()
    raw_p = gp.raw_param_dict()

    m_df = annotate_regions(test_df, margin=magic_margin).copy()
    m_df["fold"] = fold_id
    m_df["pred_mean"] = pred.mean
    m_df["pred_std"] = pred.std

    s_df = propagate_s2n(train_df, test_df, pred.mean, pred.cov)
    s_df = annotate_regions(s_df, margin=magic_margin)
    s_df["fold"] = fold_id

    m_df.to_csv(mass_path, index=False)
    s_df.to_csv(s2n_path, index=False)

    meta_payload = {
        "split": split_name,
        "theory": theory_name,
        "fold": fold_id,
        "preset": preset,
        "variant": variant,
        "kernel_type": kernel_type,
        "use_parity_kernel": use_parity_kernel,
        "maxiter": maxiter,
        "n_train": int(len(train_df)),
        "n_test_mass": int(len(m_df)),
        "n_test_s2n": int(len(s_df)),
        "hyperparameters": hp,
        "raw_params": raw_p,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"  [{tag_prefix}] "
        f"conv={hp['converged']} it={hp['n_iter']:3d} "
        f"lZ={hp['ell_Z']:.2f} lN={hp['ell_N']:.2f} "
        f"LML={hp['log_marginal_likelihood']:.1f} "
        f"({hp['fit_time_sec']:.1f}s)",
        flush=True,
    )
    return raw_p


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


def dispatch_parallel(args, scfg: dict, available_theories: list[str], ordered_presets: list[str]) -> int:
    """Spawn clean per-(split, theory, fold) subprocesses across `args.workers` slots."""
    tasks: list[tuple[str, str, str]] = []
    for split_name in args.splits:
        fids = args.folds if args.folds else fold_ids_for_split(split_name, scfg)
        for theory_name in available_theories:
            for fid in fids:
                # Skip launching subprocess if every requested preset is already cached
                if not args.force and all(
                    (CORE_OUT_DIR / f"{split_name}__{theory_name}__{fid}__{p}_meta.json").exists()
                    for p in ordered_presets
                ):
                    continue
                tasks.append((split_name, theory_name, fid))

    if not tasks:
        print("All requested Stage 1 tasks are already cached!", flush=True)
        return 0

    print(
        f"Dispatching {len(tasks)} independent (split, theory, fold) jobs across "
        f"{args.workers} workers x {args.threads} BLAS/JAX threads each...",
        flush=True,
    )
    env = make_worker_env(args.threads)
    t_all = time.perf_counter()
    failures: list[str] = []

    def _run_one(task: tuple[str, str, str]) -> tuple[tuple[str, str, str], int, float, str]:
        split_name, theory_name, fid = task
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--workers",
            "1",
            "--splits",
            split_name,
            "--theories",
            theory_name,
            "--folds",
            fid,
            "--models",
            *ordered_presets,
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
            split_name, theory_name, fid = task
            if rc == 0:
                print(f"[{done:3d}/{len(tasks)}] DONE {split_name} | {theory_name:<9} | {fid:<8} ({dt:.1f}s)", flush=True)
            else:
                msg = f"{split_name} | {theory_name} | {fid} (rc={rc})"
                failures.append(msg)
                print(f"[{done:3d}/{len(tasks)}] FAIL {msg}\n{out[-1200:]}", flush=True)

    tot_dt = time.perf_counter() - t_all
    print(f"\nStage 1 finished {done - len(failures)}/{len(tasks)} jobs in {tot_dt/60.0:.1f} min.", flush=True)
    return 1 if failures else 0


def main() -> int:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    scfg = cfg["splits"]
    mcfg = cfg["core_models"]

    all_theories = (
        list(dcfg["core_theories"])
        + list(dcfg["extended_theories"])
        + list(dcfg["control_theories"])
    )

    parser = argparse.ArgumentParser(description="Run Stage 1 core non-stationary GP ablations.")
    parser.add_argument("--theories", nargs="+", default=all_theories, help="Nuclear mass theories to run.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(mcfg["presets"]),
        choices=list(EXP03_MODEL_PRESETS.keys()),
        help="GP presets to fit.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["hiding_cv", "chronological"],
        choices=["hiding_cv", "chronological"],
        help="Evaluation splits to run.",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        default=None,
        help="Optional subset of fold IDs (e.g. cv0 cv1 or ame16_20).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel subprocess workers across (split, theory, fold). Use e.g. 24 on 192-thread Xeon.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="BLAS/OMP/JAX threads per worker when --workers > 1.",
    )
    parser.add_argument("--force", action="store_true", help="Re-fit even if cached CSV/JSON files exist.")
    args = parser.parse_args()

    ordered_presets = [p for p in EXP03_MODEL_PRESETS if p in args.models]
    available_theories = []
    for theory_name in args.theories:
        if theory_model_available(theory_name):
            available_theories.append(theory_name)
        else:
            print(
                f"  [warn] Raw data for '{theory_name}' not found locally. "
                f"Run: python data/fetch_data.py --only {theory_name}",
                flush=True,
            )

    if args.workers > 1:
        return dispatch_parallel(args, scfg, available_theories, ordered_presets)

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

    for split_name in args.splits:
        for theory_name in available_theories:
            folds = build_folds(theory_name, split_name, ame16, ame20, scfg, only_folds=args.folds)
            for fold_id, train_df, test_df in folds:
                cached_params: dict[str, dict[str, float]] = {}
                for preset in ordered_presets:
                    parent = WARM_START_PARENT.get(preset)
                    if parent and parent in cached_params:
                        warm = cached_params[parent]
                    elif parent:
                        warm = load_warm_start_from_meta(
                            CORE_OUT_DIR / f"{split_name}__{theory_name}__{fold_id}__{parent}_meta.json"
                        )
                    else:
                        warm = {}

                    tag = f"{split_name}__{theory_name}__{fold_id}__{preset}"
                    fitted = run_and_save_single_fold(
                        out_dir=CORE_OUT_DIR,
                        tag_prefix=tag,
                        split_name=split_name,
                        theory_name=theory_name,
                        fold_id=fold_id,
                        preset=preset,
                        train_df=train_df,
                        test_df=test_df,
                        kernel_type=mcfg["kernel_type"],
                        use_parity_kernel=bool(mcfg["use_parity_kernel"]),
                        maxiter=int(mcfg["maxiter"]),
                        magic_margin=int(dcfg["magic_margin"]),
                        warm_start=warm,
                        force=args.force,
                    )
                    cached_params[preset] = fitted

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
