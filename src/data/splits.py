"""Reproducible train/test splitters and nuclear-structure region masks."""

from __future__ import annotations

import numpy as np
import pandas as pd

MAGIC_NUMBERS = (28, 50, 82, 126)

# Exact 9 non-overlapping nuclear-structure regions from Kar et al. (arXiv:2608.25624)
NINE_REGIONS: tuple[tuple[str, int, int], ...] = (
    ("Light (Z<20)", 0, 19),
    ("Ca-Ni (20-28)", 20, 28),
    ("pf-g (29-49)", 29, 49),
    ("Sn-La (50-57)", 50, 57),
    ("Rare-earth onset (58-64)", 58, 64),
    ("Deformed rare earths (65-72)", 65, 72),
    ("Ta-Ir (73-77)", 73, 77),
    ("Pt-Pb (78-82)", 78, 82),
    ("Trans-Pb (Z>82)", 83, 999),
)


def assign_nine_region(z_values: pd.Series | np.ndarray) -> np.ndarray:
    """Assign each nucleus to one of the 9 canonical Z-based nuclear-structure regions."""
    z = np.asarray(z_values, dtype=int)
    labels = np.full(len(z), "Other", dtype=object)
    for name, z_lo, z_hi in NINE_REGIONS:
        mask = (z >= z_lo) & (z <= z_hi)
        labels[mask] = name
    return labels


def interleaved_lco_splits(
    ame_df: pd.DataFrame,
    theory_df: pd.DataFrame,
    *,
    n_folds: int = 10,
    parity_mode: str = "all",
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Grouped-by-Z Leave-Chain-Out (LCO) CV using interleaved proton numbers.

    Assigns sorted unique Z chains modulo `n_folds`. With `n_folds = 10`, held-out
    chains within any fold are separated by 10 protons (>> ell_Z ~ 2-3), so every
    held-out chain has adjacent Z-1 and Z+1 chains intact in training—reproducing
    exact leave-one-chain-out geometry at ~10x lower cost.
    """
    from src.data.loaders import merge_exp_and_theory

    full = merge_exp_and_theory(ame_df, theory_df)
    full = _apply_parity_filter(full, parity_mode).sort_values(["Z", "N"]).reset_index(drop=True)

    unique_z = np.sort(full["Z"].unique())
    k_folds = min(int(n_folds), len(unique_z))
    folds: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []

    for f_idx in range(k_folds):
        held_z = set(unique_z[f_idx::k_folds].tolist())
        is_test = full["Z"].isin(held_z).to_numpy()
        tr = full[~is_test].reset_index(drop=True)
        te = full[is_test].reset_index(drop=True)
        # Nearest retained proton chain distance |Z - Z_train|
        train_z = np.sort(tr["Z"].unique())
        te["nearest_train_dZ"] = [int(np.min(np.abs(train_z - int(z)))) for z in te["Z"]]
        te["steps_beyond"] = 0
        folds.append((f"lco{f_idx}", tr, te))

    return folds


def _add_steps_beyond(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Attach `steps_beyond = N - max_N_train(Z)` (0 if Z not in train)."""
    out = test_df.copy()
    last_n = train_df.groupby("Z")["N"].max().to_dict()
    out["steps_beyond"] = [
        int(n - last_n[z]) if z in last_n else 0
        for z, n in zip(out["Z"], out["N"])
    ]
    return out


def _apply_parity_filter(df: pd.DataFrame, parity_mode: str) -> pd.DataFrame:
    if parity_mode == "all":
        return df
    if parity_mode in ("ee", "even_even"):
        return df[df["parity"] == "ee"]
    if parity_mode in ("eo", "oe", "oo"):
        return df[df["parity"] == parity_mode]
    raise ValueError(f"Unsupported parity_mode '{parity_mode}'.")


def chronological_split(
    ame16_df: pd.DataFrame,
    ame20_df: pd.DataFrame,
    theory_df: pd.DataFrame,
    *,
    parity_mode: str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on measured AME2016 nuclei; test on newly measured nuclei in AME2020.

    Returns (train_df, test_df) with `residual = B_exp - B_th` already merged.
    """
    from src.data.loaders import merge_exp_and_theory

    train_all = merge_exp_and_theory(ame16_df, theory_df)
    test_pool = merge_exp_and_theory(ame20_df, theory_df)

    train_keys = set(zip(train_all["Z"], train_all["N"]))
    is_new = [((z, n) not in train_keys) for z, n in zip(test_pool["Z"], test_pool["N"])]
    test_new = test_pool[is_new].copy()

    train_all = _apply_parity_filter(train_all, parity_mode)
    test_new = _apply_parity_filter(test_new, parity_mode)
    test_new = _add_steps_beyond(train_all, test_new)
    return train_all.reset_index(drop=True), test_new.reset_index(drop=True)


def boundary_holdout_split(
    ame_df: pd.DataFrame,
    theory_df: pd.DataFrame,
    *,
    n_neutron_rich: int = 2,
    min_chain_len: int = 6,
    parity_mode: str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the `n_neutron_rich` most neutron-rich measured isotopes per Z chain.

    Provides a large extrapolation benchmark (hundreds of nuclei) spanning both
    near-magic and mid-shell regions for reliable 68%/95% coverage estimation.
    """
    from src.data.loaders import merge_exp_and_theory

    full = merge_exp_and_theory(ame_df, theory_df)
    full = _apply_parity_filter(full, parity_mode).sort_values(["Z", "N"]).reset_index(drop=True)

    is_test = np.zeros(len(full), dtype=bool)
    for _, grp in full.groupby("Z", sort=False):
        if len(grp) >= min_chain_len:
            test_idx = grp.index[-n_neutron_rich:]
            is_test[test_idx] = True

    train_df = full[~is_test].reset_index(drop=True)
    test_df = _add_steps_beyond(train_df, full[is_test].reset_index(drop=True))
    return train_df, test_df


def smooth_hiding_split(
    ame_df: pd.DataFrame,
    theory_df: pd.DataFrame,
    *,
    seed: int = 0,
    keep_range: tuple[float, float] = (0.35, 0.95),
    reach: int = 4,
    min_keep: int = 4,
    parity_mode: str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hide the neutron-rich end of every isotopic chain using a Z-smooth cut.

    Because the cut fraction varies smoothly with proton number Z (interpolated
    across Z-knots spaced by 8), neighboring isotopic chains are hidden together,
    preventing easy lateral interpolation across adjacent Z chains. Test nuclei
    are kept up to `reach` neutrons past the retained training boundary.
    """
    from src.data.loaders import merge_exp_and_theory

    full = merge_exp_and_theory(ame_df, theory_df)
    full = _apply_parity_filter(full, parity_mode).sort_values(["Z", "N"]).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    z_knots = np.arange(8.0, 121.0, 8.0)
    keep_knots = rng.uniform(keep_range[0], keep_range[1], size=len(z_knots))

    train_idx = []
    test_idx = []
    for z_val, grp in full.groupby("Z", sort=False):
        ns = grp["N"].to_numpy()
        idxs = grp.index.to_numpy()
        q = float(np.interp(float(z_val), z_knots, keep_knots))
        n_keep = max(min_keep, int(round(q * len(ns))))
        n_last = int(ns[min(n_keep, len(ns)) - 1])
        for idx, n_val in zip(idxs, ns):
            if n_val <= n_last:
                train_idx.append(idx)
            elif n_val <= n_last + reach:
                test_idx.append(idx)

    train_df = full.loc[train_idx].sort_values(["Z", "N"]).reset_index(drop=True)
    test_df = full.loc[test_idx].sort_values(["Z", "N"]).reset_index(drop=True)
    test_df = _add_steps_beyond(train_df, test_df)
    return train_df, test_df


def annotate_regions(
    df: pd.DataFrame,
    magic_numbers: tuple[int, ...] = MAGIC_NUMBERS,
    margin: int = 2,
) -> pd.DataFrame:
    """Add magic-number distance flags, size bins (A<60, 60-119, >=120), and past-magic zones."""
    out = df.copy()
    z = out["Z"].to_numpy()[:, None]
    n_col = out["N"].to_numpy()
    n = n_col[:, None]
    a_col = out["A"].to_numpy() if "A" in out.columns else (out["Z"].to_numpy() + n_col)
    mag = np.asarray(magic_numbers)[None, :]

    dist_z = np.min(np.abs(z - mag), axis=1)
    dist_n = np.min(np.abs(n - mag), axis=1)

    out["dist_magic_Z"] = dist_z
    out["dist_magic_N"] = dist_n
    out["near_magic_Z"] = dist_z <= margin
    out["near_magic_N"] = dist_n <= margin
    out["near_magic"] = (dist_z <= margin) | (dist_n <= margin)
    out["region"] = np.where(out["near_magic"], "near_magic", "mid_shell")

    # Nuclear size bins (A < 60, 60 <= A < 120, A >= 120)
    out["size_bin"] = np.where(
        a_col < 60, "light", np.where(a_col < 120, "medium", "heavy")
    )

    # Just-past neutron magic closure zones (1..4 neutrons past shell closure)
    past_28 = (n_col >= 29) & (n_col <= 32)
    past_heavy_mag = (
        ((n_col >= 51) & (n_col <= 54))
        | ((n_col >= 83) & (n_col <= 86))
        | ((n_col >= 127) & (n_col <= 130))
    )
    out["past_magic_zone"] = np.where(
        past_28, "past_N28", np.where(past_heavy_mag, "past_N50_82_126", "other")
    )
    return out
