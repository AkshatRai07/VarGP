"""Reproducible train/test splitters and nuclear-structure region masks."""

from __future__ import annotations

import numpy as np
import pandas as pd

MAGIC_NUMBERS = (28, 50, 82, 126)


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
    test_df = full[is_test].reset_index(drop=True)
    return train_df, test_df


def annotate_regions(
    df: pd.DataFrame,
    magic_numbers: tuple[int, ...] = MAGIC_NUMBERS,
    margin: int = 2,
) -> pd.DataFrame:
    """Add distance-to-magic-number columns and region flags (`near_magic`, `mid_shell`)."""
    out = df.copy()
    z = out["Z"].to_numpy()[:, None]
    n = out["N"].to_numpy()[:, None]
    mag = np.asarray(magic_numbers)[None, :]

    dist_z = np.min(np.abs(z - mag), axis=1)
    dist_n = np.min(np.abs(n - mag), axis=1)

    out["dist_magic_Z"] = dist_z
    out["dist_magic_N"] = dist_n
    out["near_magic_Z"] = dist_z <= margin
    out["near_magic_N"] = dist_n <= margin
    out["near_magic"] = (dist_z <= margin) | (dist_n <= margin)
    out["region"] = np.where(out["near_magic"], "near_magic", "mid_shell")
    return out
