#!/usr/bin/env python3
"""Stage 2 of Experiment 03: Appendix sensitivity & convergence ablations.

Runs three independent robustness checks on representative theories:
  1. `kernels`     : Matérn-1/2 vs. Matérn-3/2 vs. Matérn-5/2 vs. RBF vs. Rational Quadratic (RQ)
  2. `datacut`     : Experimental error cut < 100 keV vs. < 150 keV
  3. `convergence` : Optimizer budget maxiter=100 vs. maxiter=500 for V & AV

Parallelism:
  Pass `--workers W --threads T` to run independent `(check, split, theory, variant, fold)`
  tasks across `W` clean subprocesses (216 total independent tasks across all 3 checks!).

All runs are cached per fold in `results/exp03_nonstationary_ablations/sensitivity/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_ame, theory_model_available

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
SENS_OUT_DIR = PROJECT_ROOT / "results" / "exp03_nonstationary_ablations" / "sensitivity"


def _load_stage1_helpers():
    spec = importlib.util.spec_from_file_location("exp03_stage1", EXP_DIR / "01_run_core_models.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _variants_and_presets(check_name: str, sens_cfg: dict) -> tuple[list[str], list[str]]:
    if check_name == "kernels":
        return list(sens_cfg["kernels_check"]["kernels"]), list(sens_cfg["kernels_check"]["presets"])
    if check_name == "datacut":
        cuts = [f"cut{int(c)}kev" for c in sens_cfg["datacut_check"]["cuts_kev"]]
        return cuts, list(sens_cfg["datacut_check"]["presets"])
    if check_name == "convergence":
        its = [f"it{int(m)}" for m in sens_cfg["convergence_check"]["maxiters"]]
        return its, list(sens_cfg["convergence_check"]["presets"])
    raise ValueError(check_name)


def dispatch_parallel(args, cfg: dict, stage1, available_theories: list[str]) -> int:
    sens_cfg = cfg["sensitivity"]
    scfg = cfg["splits"]
    split_names = list(sens_cfg["splits"])

    tasks: list[tuple[str, str, str, str, str]] = []
    for check_name in args.checks:
        variants, presets = _variants_and_presets(check_name, sens_cfg)
        if args.variants:
            variants = [v for v in variants if v in args.variants]
        out_dir = SENS_OUT_DIR / check_name
        for split_name in split_names:
            fids = args.folds if args.folds else stage1.fold_ids_for_split(split_name, scfg)
            for theory_name in available_theories:
                for variant in variants:
                    for fid in fids:
                        if not args.force and all(
                            (out_dir / f"{split_name}__{theory_name}__{variant}__{fid}__{p}_meta.json").exists()
                            for p in presets
                        ):
                            continue
                        tasks.append((check_name, split_name, theory_name, variant, fid))

    if not tasks:
        print("All requested Stage 2 sensitivity tasks are already cached!", flush=True)
        return 0

    print(
        f"Dispatching {len(tasks)} independent Stage 2 sensitivity jobs across "
        f"{args.workers} workers x {args.threads} BLAS/JAX threads each...",
        flush=True,
    )
    env = stage1.make_worker_env(args.threads)
    t_all = time.perf_counter()
    failures: list[str] = []

    def _run_one(task: tuple[str, str, str, str, str]):
        check_name, split_name, theory_name, variant, fid = task
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--workers",
            "1",
            "--checks",
            check_name,
            "--theories",
            theory_name,
            "--variants",
            variant,
            "--folds",
            fid,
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
            check_name, split_name, theory_name, variant, fid = task
            if rc == 0:
                print(
                    f"[{done:3d}/{len(tasks)}] DONE {check_name:<11} | {theory_name:<8} | "
                    f"{variant:<10} | {fid:<5} ({dt:.1f}s)",
                    flush=True,
                )
            else:
                msg = f"{check_name} | {theory_name} | {variant} | {fid} (rc={rc})"
                failures.append(msg)
                print(f"[{done:3d}/{len(tasks)}] FAIL {msg}\n{out[-1200:]}", flush=True)

    tot_dt = time.perf_counter() - t_all
    print(f"\nStage 2 finished {done - len(failures)}/{len(tasks)} jobs in {tot_dt/60.0:.1f} min.", flush=True)
    return 1 if failures else 0


def main() -> int:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    scfg = cfg["splits"]
    mcfg = cfg["core_models"]
    sens_cfg = cfg["sensitivity"]

    parser = argparse.ArgumentParser(description="Run Stage 2 sensitivity ablations for Experiment 03.")
    parser.add_argument(
        "--checks",
        nargs="+",
        default=["kernels", "datacut", "convergence"],
        choices=["kernels", "datacut", "convergence"],
        help="Which sensitivity check(s) to execute.",
    )
    parser.add_argument(
        "--theories",
        nargs="+",
        default=list(sens_cfg["theories"]),
        help="Override theories used for sensitivity checks.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Optional subset of variants (e.g. matern12 rq, cut150kev, it100).",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        default=None,
        help="Optional subset of fold IDs (e.g. cv0 cv1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel subprocess workers. Use e.g. 24-32 on 192-thread Xeon.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="BLAS/OMP/JAX threads per worker when --workers > 1.",
    )
    parser.add_argument("--force", action="store_true", help="Re-fit cached runs.")
    args = parser.parse_args()

    stage1 = _load_stage1_helpers()
    available_theories = [t for t in args.theories if theory_model_available(t)]
    for t in args.theories:
        if t not in available_theories:
            print(f"  [warn] Skipping missing theory '{t}' (fetch with data/fetch_data.py --only {t})")

    if args.workers > 1:
        return dispatch_parallel(args, cfg, stage1, available_theories)

    split_names = list(sens_cfg["splits"])
    ame16_100 = load_ame("2016", z_min=dcfg["z_min"], n_min=dcfg["n_min"], max_exp_unc_kev=100.0)
    ame20_100 = load_ame("2020", z_min=dcfg["z_min"], n_min=dcfg["n_min"], max_exp_unc_kev=100.0)

    # 1. Kernel smoothness & multi-scale check
    if "kernels" in args.checks:
        variants, presets = _variants_and_presets("kernels", sens_cfg)
        if args.variants:
            variants = [v for v in variants if v in args.variants]
        out_dir = SENS_OUT_DIR / "kernels"
        for split_name in split_names:
            for theory_name in available_theories:
                folds = stage1.build_folds(theory_name, split_name, ame16_100, ame20_100, scfg, only_folds=args.folds)
                for ktype in variants:
                    for fold_id, train_df, test_df in folds:
                        warm_cache: dict[str, dict[str, float]] = {}
                        for preset in presets:
                            parent = stage1.WARM_START_PARENT.get(preset)
                            tag = f"{split_name}__{theory_name}__{ktype}__{fold_id}__{preset}"
                            fitted = stage1.run_and_save_single_fold(
                                out_dir=out_dir,
                                tag_prefix=tag,
                                split_name=split_name,
                                theory_name=theory_name,
                                fold_id=fold_id,
                                preset=preset,
                                train_df=train_df,
                                test_df=test_df,
                                kernel_type=ktype,
                                use_parity_kernel=bool(mcfg["use_parity_kernel"]),
                                maxiter=int(mcfg["maxiter"]),
                                magic_margin=int(dcfg["magic_margin"]),
                                warm_start=warm_cache.get(parent, {}),
                                variant=ktype,
                                force=args.force,
                            )
                            warm_cache[preset] = fitted

    # 2. Data uncertainty cut check: <100 keV vs <150 keV
    if "datacut" in args.checks:
        variants, presets = _variants_and_presets("datacut", sens_cfg)
        if args.variants:
            variants = [v for v in variants if v in args.variants]
        out_dir = SENS_OUT_DIR / "datacut"
        for cut_tag in variants:
            cut_kev = float(cut_tag.replace("cut", "").replace("kev", ""))
            ame16_cut = load_ame("2016", z_min=dcfg["z_min"], n_min=dcfg["n_min"], max_exp_unc_kev=cut_kev)
            ame20_cut = load_ame("2020", z_min=dcfg["z_min"], n_min=dcfg["n_min"], max_exp_unc_kev=cut_kev)
            for split_name in split_names:
                for theory_name in available_theories:
                    folds = stage1.build_folds(theory_name, split_name, ame16_cut, ame20_cut, scfg, only_folds=args.folds)
                    for fold_id, train_df, test_df in folds:
                        warm_cache = {}
                        for preset in presets:
                            parent = stage1.WARM_START_PARENT.get(preset)
                            tag = f"{split_name}__{theory_name}__{cut_tag}__{fold_id}__{preset}"
                            fitted = stage1.run_and_save_single_fold(
                                out_dir=out_dir,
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
                                warm_start=warm_cache.get(parent, {}),
                                variant=cut_tag,
                                force=args.force,
                            )
                            warm_cache[preset] = fitted

    # 3. Optimizer convergence budget check: maxiter=100 vs maxiter=500
    if "convergence" in args.checks:
        variants, presets = _variants_and_presets("convergence", sens_cfg)
        if args.variants:
            variants = [v for v in variants if v in args.variants]
        out_dir = SENS_OUT_DIR / "convergence"
        for split_name in split_names:
            for theory_name in available_theories:
                folds = stage1.build_folds(theory_name, split_name, ame16_100, ame20_100, scfg, only_folds=args.folds)
                for it_tag in variants:
                    maxit = int(it_tag.replace("it", ""))
                    for fold_id, train_df, test_df in folds:
                        warm_s = stage1.load_warm_start_from_meta(
                            stage1.CORE_OUT_DIR / f"{split_name}__{theory_name}__{fold_id}__S_aniso_meta.json"
                        )
                        warm_a = stage1.load_warm_start_from_meta(
                            stage1.CORE_OUT_DIR / f"{split_name}__{theory_name}__{fold_id}__A_both_meta.json"
                        )
                        for preset in presets:
                            warm = warm_a if preset == "AV" else warm_s
                            tag = f"{split_name}__{theory_name}__{it_tag}__{fold_id}__{preset}"
                            stage1.run_and_save_single_fold(
                                out_dir=out_dir,
                                tag_prefix=tag,
                                split_name=split_name,
                                theory_name=theory_name,
                                fold_id=fold_id,
                                preset=preset,
                                train_df=train_df,
                                test_df=test_df,
                                kernel_type=mcfg["kernel_type"],
                                use_parity_kernel=bool(mcfg["use_parity_kernel"]),
                                maxiter=maxit,
                                magic_margin=int(dcfg["magic_margin"]),
                                warm_start=warm,
                                variant=it_tag,
                                force=args.force,
                            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
