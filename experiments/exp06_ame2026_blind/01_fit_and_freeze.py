#!/usr/bin/env python3
"""Stage 1 of Experiment 06: Train AME2020 GPs and freeze SHA-256 sealed predictions.

STRICT BLINDNESS GUARANTEE:
  This script NEVER imports, opens, or reads `data/blind/` (AME2026).
  It trains solely on AME2020 (Z >= 8, N >= 8, sigma_exp < 100 keV) across the
  6 independent exp05 nuclear-physics families and all 9 Matérn-3/2 + parity GP
  presets (`S_iso, S_aniso, A_amp, A_len, A_both, V, AV, H, AH`).

  When exact AME2020 hyperparameters already exist in
  `results/exp05_dripline_and_catalogue/core/{theory}__{preset}_meta.json`,
  they are used to warm-start the GP so `S_aniso` and `A_both` match `exp05`'s
  prospective catalogue bit-for-bit.

Outputs (written to `results/exp06_ame2026_blind/`):
  - `frozen/{theory}__{preset}_mass.csv.gz`   (gitignored raw prediction cache)
  - `frozen/{theory}__{preset}_s2n.csv.gz`    (gitignored raw prediction cache)
  - `frozen/{theory}__{preset}_meta.json`     (hyperparameters & convergence)
  - `frozen/consensus__{preset}_mass.csv.gz`  (6-family equal-weight consensus)
  - `frozen/consensus__{preset}_s2n.csv.gz`   (6-family equal-weight consensus)
  - `seal_manifest.json`                      (committed SHA-256 seal + protocol)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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

from src.data.loaders import load_ame, load_theory_model, merge_exp_and_theory, parity_label, theory_model_available
from src.models.nonstationary_gp import EXP03_MODEL_PRESETS, make_exp03_model

EXP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP_DIR / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "exp06_ame2026_blind"
FROZEN_DIR = RESULTS_DIR / "frozen"
EXP05_CORE_DIR = PROJECT_ROOT / "results" / "exp05_dripline_and_catalogue" / "core"

# Warm-start hierarchy (parent -> child) for fast, stable L-BFGS-B convergence
WARM_PARENT: dict[str, str | None] = {
    "S_iso": None,
    "S_aniso": "S_iso",
    "A_amp": "S_aniso",
    "A_len": "S_aniso",
    "A_both": "A_len",
    "V": "S_aniso",
    "AV": "A_both",
    "H": "S_aniso",
    "AH": "A_both",
}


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_raw_params(meta_path: Path) -> dict[str, float] | None:
    if not meta_path.exists():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        rp = data.get("raw_params")
        return dict(rp) if isinstance(rp, dict) and rp else None
    except Exception:
        return None


def predict_untrained_tables(
    gp,
    theory: pd.DataFrame,
    train: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict every un-trained nucleus and every S2n pair involving >=1 un-trained nucleus.

    Handles all three exact covariance cases:
      - Case A: both (Z, N) and (Z, N-2) are un-trained -> Var = S_ii + S_jj - 2 S_ij
      - Case B: (Z, N) un-trained, (Z, N-2) in AME2020 training -> Var = S_ii + u_{N-2}^2
      - Case C: (Z, N) in AME2020 training, (Z, N-2) un-trained (proton-rich partner)
                -> S2n = B_exp(N) - B_pred(N-2), Var = u_N^2 + S_jj
    """
    mass_chunks: list[pd.DataFrame] = []
    s2n_chunks: list[pd.DataFrame] = []

    train_by_z = {int(z): g for z, g in train.groupby("Z")}

    for z_val, th_z in theory.groupby("Z"):
        z_int = int(z_val)
        th_z = th_z.sort_values("N").reset_index(drop=True)
        b_th_map = dict(zip(th_z["N"].astype(int), th_z["B_th"].astype(float)))

        tr_z = train_by_z.get(z_int)
        if tr_z is not None and not tr_z.empty:
            known = {
                int(n): (float(b), float(u))
                for n, b, u in zip(tr_z["N"], tr_z["B_exp"], tr_z["B_exp_unc"])
            }
        else:
            known = {}

        cand = th_z[~th_z["N"].isin(known)].reset_index(drop=True)
        if cand.empty:
            continue

        pred = gp.predict(cand[["Z", "N"]].to_numpy(dtype=float), return_cov=True)
        cov = pred.cov
        b_hat = cand["B_th"].to_numpy(dtype=float) + pred.mean
        sig_b = pred.std
        n_arr = cand["N"].to_numpy(dtype=int)
        pos = {int(n): i for i, n in enumerate(n_arr)}

        m_df = pd.DataFrame(
            {
                "Z": z_int,
                "N": n_arr,
                "A": z_int + n_arr,
                "parity": parity_label(pd.Series(z_int, index=range(len(n_arr))), pd.Series(n_arr)).to_numpy(),
                "B_th": cand["B_th"].to_numpy(dtype=float),
                "B_pred": b_hat,
                "sigma_B": sig_b,
            }
        )
        mass_chunks.append(m_df)

        # Build S2n rows for every (Z, N) in th_z where (Z, N-2) also exists in th_z
        # and at least one of (Z, N), (Z, N-2) is un-trained.
        s_rows = []
        for n_int in sorted(b_th_map.keys()):
            n_prev = n_int - 2
            if n_prev not in b_th_map:
                continue
            in_tr_i = n_int in known
            in_tr_j = n_prev in known
            if in_tr_i and in_tr_j:
                continue  # Both already in AME2020 training

            s2n_th = b_th_map[n_int] - b_th_map[n_prev]
            if (not in_tr_i) and (not in_tr_j):
                i, j = pos[n_int], pos[n_prev]
                s_hat = float(b_hat[i] - b_hat[j])
                v_corr = float(max(cov[i, i] + cov[j, j] - 2.0 * cov[i, j], 1e-18))
                v_naive = float(max(cov[i, i] + cov[j, j], 1e-18))
                s_rows.append((z_int, n_int, z_int + n_int, s2n_th, s_hat, np.sqrt(v_corr), np.sqrt(v_naive), "A"))
            elif (not in_tr_i) and in_tr_j:
                i = pos[n_int]
                b_j, u_j = known[n_prev]
                s_hat = float(b_hat[i] - b_j)
                v = float(max(cov[i, i] + u_j**2, 1e-18))
                s_rows.append((z_int, n_int, z_int + n_int, s2n_th, s_hat, np.sqrt(v), np.sqrt(v), "B"))
            elif in_tr_i and (not in_tr_j):
                j = pos[n_prev]
                b_i, u_i = known[n_int]
                s_hat = float(b_i - b_hat[j])
                v = float(max(u_i**2 + cov[j, j], 1e-18))
                s_rows.append((z_int, n_int, z_int + n_int, s2n_th, s_hat, np.sqrt(v), np.sqrt(v), "C"))

        if s_rows:
            sdf = pd.DataFrame(
                s_rows,
                columns=["Z", "N", "A", "S2n_th", "S2n_pred", "sigma_S2n", "sigma_S2n_naive", "case"],
            )
            sdf.insert(3, "parity", parity_label(sdf["Z"], sdf["N"]))
            s2n_chunks.append(sdf)

    mass_all = pd.concat(mass_chunks, ignore_index=True).sort_values(["Z", "N"]).reset_index(drop=True)
    s2n_all = pd.concat(s2n_chunks, ignore_index=True).sort_values(["Z", "N"]).reset_index(drop=True)
    return mass_all, s2n_all


def run_single_theory(
    theory_name: str,
    presets: list[str],
    cfg: dict,
    *,
    force: bool = False,
    reuse_exp05: bool = True,
) -> None:
    dcfg, mcfg = cfg["data"], cfg["models"]
    train_ame = load_ame(
        str(dcfg["train_ame_version"]),
        z_min=int(dcfg["z_min"]),
        n_min=int(dcfg["n_min"]),
        max_exp_unc_kev=float(dcfg["max_exp_unc_kev"]),
    )
    theory = load_theory_model(theory_name)
    theory = theory[(theory["Z"] >= int(dcfg["z_min"])) & (theory["N"] >= int(dcfg["n_min"]))].reset_index(drop=True)
    train = merge_exp_and_theory(train_ame, theory)
    X_tr = train[["Z", "N"]].to_numpy(dtype=float)
    y_tr = train["residual"].to_numpy(dtype=float)
    e_tr = train["B_exp_unc"].to_numpy(dtype=float)

    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    fitted_params: dict[str, dict[str, float]] = {}

    for preset in presets:
        stem = FROZEN_DIR / f"{theory_name}__{preset}"
        meta_path = Path(f"{stem}_meta.json")
        mass_path = Path(f"{stem}_mass.csv.gz")
        s2n_path = Path(f"{stem}_s2n.csv.gz")

        if (not force) and meta_path.exists() and mass_path.exists() and s2n_path.exists():
            rp = _load_raw_params(meta_path)
            if rp is not None:
                fitted_params[preset] = rp
            print(f"  [skip] {theory_name:<9} | {preset:<8} (cached)", flush=True)
            continue

        # Choose best warm start: exact exp05 fit if present, else parent preset
        warm: dict[str, float] | None = None
        warm_source = "fresh"
        if reuse_exp05:
            exp05_meta = EXP05_CORE_DIR / f"{theory_name}__{preset}_meta.json"
            rp05 = _load_raw_params(exp05_meta)
            if rp05 is not None:
                warm = rp05
                warm_source = "exp05_exact"
        if warm is None:
            parent = WARM_PARENT.get(preset)
            if parent is not None and parent in fitted_params:
                warm = fitted_params[parent]
                warm_source = f"parent:{parent}"
            elif parent is not None:
                rp_p = _load_raw_params(FROZEN_DIR / f"{theory_name}__{parent}_meta.json")
                if rp_p is not None:
                    warm = rp_p
                    warm_source = f"parent_disk:{parent}"

        t0 = time.perf_counter()
        gp = make_exp03_model(
            preset,
            kernel_type=str(mcfg["kernel_type"]),
            use_parity_kernel=bool(mcfg["use_parity_kernel"]),
            maxiter=int(mcfg["maxiter"]),
            warm_start_params=warm,
        )
        gp.fit(X_tr, y_tr, e_tr)
        rp = gp.raw_param_dict()
        fitted_params[preset] = rp

        mass_df, s2n_df = predict_untrained_tables(gp, theory, train)
        mass_df.round(6).to_csv(mass_path, index=False)
        s2n_df.round(6).to_csv(s2n_path, index=False)

        hp = gp.hyperparameters()
        meta = {
            "theory": theory_name,
            "preset": preset,
            "train_ame_version": str(dcfg["train_ame_version"]),
            "n_train": int(len(train)),
            "n_untrained_mass": int(len(mass_df)),
            "n_untrained_s2n": int(len(s2n_df)),
            "warm_source": warm_source,
            "hyperparameters": hp,
            "raw_params": rp,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        dt_s = time.perf_counter() - t0
        print(
            f"  [{theory_name:<9} | {preset:<8}] conv={hp['converged']} it={hp['n_iter']:3d} "
            f"lZ={hp['ell_Z']:.2f} lN={hp['ell_N']:.2f} LML={hp['log_marginal_likelihood']:.1f} "
            f"({warm_source}, {dt_s:.1f}s)",
            flush=True,
        )


def build_frozen_consensus(theories: list[str], presets: list[str]) -> list[Path]:
    """Build equal-weight 6-family consensus predictions for each preset (strictly pre-unseal)."""
    created: list[Path] = []
    for preset in presets:
        mass_list, s2n_list = [], []
        for th in theories:
            mp = FROZEN_DIR / f"{th}__{preset}_mass.csv.gz"
            sp = FROZEN_DIR / f"{th}__{preset}_s2n.csv.gz"
            if mp.exists() and sp.exists():
                mass_list.append(pd.read_csv(mp).assign(theory=th))
                s2n_list.append(pd.read_csv(sp).assign(theory=th))
        if len(mass_list) < 2:
            continue

        # Mass consensus
        dm = pd.concat(mass_list, ignore_index=True)
        dm["var_B"] = dm["sigma_B"] ** 2
        gm = dm.groupby(["Z", "N", "A", "parity"], as_index=False).agg(
            n_theories=("theory", "size"),
            B_th=("B_th", "mean"),
            B_pred=("B_pred", "mean"),
            var_within=("var_B", "mean"),
            inter_model_std_B=("B_pred", lambda s: float(np.std(s, ddof=0))),
        )
        gm["sigma_within_B"] = np.sqrt(gm.pop("var_within"))
        gm["sigma_B"] = np.hypot(gm["sigma_within_B"], gm["inter_model_std_B"])
        out_m = FROZEN_DIR / f"consensus__{preset}_mass.csv.gz"
        gm.round(6).to_csv(out_m, index=False)
        created.append(out_m)

        # S2n consensus
        ds = pd.concat(s2n_list, ignore_index=True)
        ds["var_S"] = ds["sigma_S2n"] ** 2
        gs = ds.groupby(["Z", "N", "A", "parity", "case"], as_index=False).agg(
            n_theories=("theory", "size"),
            S2n_th=("S2n_th", "mean"),
            S2n_pred=("S2n_pred", "mean"),
            var_within=("var_S", "mean"),
            inter_model_std_S2n=("S2n_pred", lambda s: float(np.std(s, ddof=0))),
        )
        gs["sigma_within_S2n"] = np.sqrt(gs.pop("var_within"))
        gs["sigma_S2n"] = np.hypot(gs["sigma_within_S2n"], gs["inter_model_std_S2n"])
        out_s = FROZEN_DIR / f"consensus__{preset}_s2n.csv.gz"
        gs.round(6).to_csv(out_s, index=False)
        created.append(out_s)
    return created


def write_seal_manifest(cfg: dict, theories: list[str], presets: list[str]) -> Path:
    """Write SHA-256 checksum manifest locking all frozen AME2020-trained predictions."""
    files_to_seal: dict[str, str] = {}
    for path in sorted(FROZEN_DIR.glob("*")):
        if path.is_file() and (path.name.endswith(".csv.gz") or path.name.endswith("_meta.json")):
            rel = str(path.relative_to(RESULTS_DIR))
            files_to_seal[rel] = sha256_file(path)

    manifest = {
        "experiment": cfg["experiment"]["name"],
        "sealed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_ame_version": str(cfg["data"]["train_ame_version"]),
        "eval_ame_version": str(cfg["data"]["eval_ame_version"]),
        "max_exp_unc_kev": float(cfg["data"]["max_exp_unc_kev"]),
        "theories": theories,
        "primary_baseline": cfg["models"]["primary_baseline"],
        "primary_champion": cfg["models"]["primary_champion"],
        "presets_frozen": presets,
        "kernel_type": cfg["models"]["kernel_type"],
        "use_parity_kernel": bool(cfg["models"]["use_parity_kernel"]),
        "n_files_sealed": len(files_to_seal),
        "sha256": files_to_seal,
    }
    manifest_path = RESULTS_DIR / "seal_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def dispatch_parallel(args, theories: list[str], presets: list[str], cfg: dict) -> int:
    n_workers = min(args.workers, len(theories))
    print(
        f"Dispatching {len(theories)} theory jobs ({len(presets)} presets each) across "
        f"{n_workers} workers x {args.threads} BLAS/JAX threads...",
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
            "--presets",
            *presets,
        ]
        if args.force:
            cmd.append("--force")
        if args.no_reuse_exp05:
            cmd.append("--no-reuse-exp05")
        cmd.append("--skip-finalize")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        return theory_name, proc.returncode, time.perf_counter() - t0, proc.stdout, proc.stderr

    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for fut in as_completed([pool.submit(_run_one, th) for th in theories]):
            th, rc, dt_s, out, err = fut.result()
            done += 1
            if rc == 0:
                print(f"[{done}/{len(theories)}] DONE freeze | {th:<9} ({dt_s:.1f}s)", flush=True)
                for ln in out.strip().splitlines():
                    print(f"    {ln}", flush=True)
            else:
                failures.append(f"{th} (rc={rc})")
                print(f"[{done}/{len(theories)}] FAIL freeze | {th}\n{err[-1500:]}", flush=True)

    print(f"Parallel Stage 1 finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.", flush=True)
    if failures:
        print(f"FAILED jobs: {failures}", flush=True)
        return 1
    return 0


def main() -> int:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    dcfg, mcfg = cfg["data"], cfg["models"]

    parser = argparse.ArgumentParser(description="Stage 1: Fit AME2020 GPs and SHA-256 seal predictions.")
    parser.add_argument("--theories", nargs="+", default=list(dcfg["theories"]))
    parser.add_argument("--presets", nargs="+", default=None)
    parser.add_argument("--primary-only", action="store_true", help="Only freeze primary baseline & champion.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Re-fit even if cached.")
    parser.add_argument("--no-reuse-exp05", action="store_true", help="Ignore exp05 warm-start parameters.")
    parser.add_argument("--skip-finalize", action="store_true", help="Internal worker flag.")
    args = parser.parse_args()

    available = [t for t in args.theories if theory_model_available(t)]
    if not available:
        raise SystemExit("No requested theory models are available in data/raw/.")

    if args.presets is not None:
        presets = [p for p in args.presets if p in EXP03_MODEL_PRESETS]
    elif args.primary_only:
        presets = [mcfg["primary_baseline"], mcfg["primary_champion"]]
    else:
        presets = list(mcfg["all_presets"])

    if args.workers > 1 and len(available) > 1:
        rc = dispatch_parallel(args, available, presets, cfg)
        if rc != 0:
            return rc
    else:
        for th in available:
            run_single_theory(
                th,
                presets,
                cfg,
                force=args.force,
                reuse_exp05=not args.no_reuse_exp05,
            )

    if not args.skip_finalize:
        print("Building 6-family consensus tables and SHA-256 seal manifest...", flush=True)
        build_frozen_consensus(available, presets)
        manifest = write_seal_manifest(cfg, available, presets)
        print(f"Stage 1 COMPLETE & SEALED -> {manifest.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
