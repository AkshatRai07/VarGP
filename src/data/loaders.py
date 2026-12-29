"""Standardized loaders for AME experimental tables and theoretical mass models.

Conventions used uniformly across VarGP:
  - Coordinates : integer proton number Z, neutron number N, mass number A = Z + N.
  - Energies    : positive atomic binding energy B(Z, N) in MeV, where
                  B(Z, N) = Z * DELTA_H + N * DELTA_N - M_exc(Z, N)
                  using AME2020 hydrogen & neutron mass excesses (in MeV).
  - Residuals   : r(Z, N) = B_exp(Z, N) - B_th(Z, N) in MeV.
                  (Positive residual means experiment is more bound than theory.)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

# AME2020 atomic mass excesses (MeV) for 1H and neutron
DELTA_H_MEV = 7.288971064
DELTA_N_MEV = 8.07131806

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_BLIND_DIR = PROJECT_ROOT / "data" / "blind"


def mexc_to_binding_energy(z: np.ndarray, n: np.ndarray, m_exc_mev: np.ndarray) -> np.ndarray:
    """Convert atomic mass excess M_exc (MeV) to positive atomic binding energy B (MeV)."""
    return z * DELTA_H_MEV + n * DELTA_N_MEV - m_exc_mev


def parity_label(z: pd.Series, n: pd.Series) -> pd.Series:
    """Return parity channel label: 'ee', 'eo' (even Z, odd N), 'oe', or 'oo'."""
    z_par = np.where((z.to_numpy() % 2) == 0, "e", "o")
    n_par = np.where((n.to_numpy() % 2) == 0, "e", "o")
    return pd.Series([f"{zp}{np_}" for zp, np_ in zip(z_par, n_par)], index=z.index)


def _parse_ame_float(field: str) -> tuple[float, bool]:
    """Parse an AME numeric field, returning (value, is_extrapolated)."""
    text = field.strip()
    if not text or text == "*":
        return np.nan, True
    is_extrap = "#" in text
    val = float(text.replace("#", ""))
    return val, is_extrap


def load_ame(
    version: str = "2020",
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    measured_only: bool = True,
    z_min: int = 8,
    n_min: int = 8,
    max_exp_unc_kev: float | None = 100.0,
    allow_blind: bool = False,
    blind_dir: Path = DEFAULT_BLIND_DIR,
) -> pd.DataFrame:
    """Load AME2016, AME2020, or (explicitly opt-in) AME2026 mass table.

    Returns columns:
      Z, N, A, element, M_exc_mev, M_exc_unc_mev, B_exp, B_exp_unc, is_extrapolated, parity
    """
    if version == "2016":
        path = raw_dir / "ame2016" / "mass16.txt"
        # Fixed-width Fortran columns for mass16.txt (0-indexed Python slices)
        sl_n = slice(4, 9)
        sl_z = slice(9, 14)
        sl_a = slice(14, 19)
        sl_el = slice(20, 23)
        sl_m = slice(28, 41)
        sl_dm = slice(41, 52)
        start_marker = "1N-Z"
    elif version == "2020":
        path = raw_dir / "ame2020" / "mass_1.mas20.txt"
        # Fixed-width Fortran columns for mass_1.mas20.txt (wider mass excess fields)
        sl_n = slice(4, 9)
        sl_z = slice(9, 14)
        sl_a = slice(14, 19)
        sl_el = slice(20, 23)
        sl_m = slice(28, 42)
        sl_dm = slice(42, 54)
        start_marker = "1N-Z"
    elif version == "2026":
        if not allow_blind:
            raise PermissionError(
                "AME2026 is a sealed blind evaluation table. Pass allow_blind=True "
                "only inside the explicit Stage 2 unsealing script."
            )
        path = blind_dir / "ame2026" / "mass_1.mas26.txt"
        # Fixed-width Fortran columns for mass_1.mas26.txt (identical to AME2020)
        sl_n = slice(4, 9)
        sl_z = slice(9, 14)
        sl_a = slice(14, 19)
        sl_el = slice(20, 23)
        sl_m = slice(28, 42)
        sl_dm = slice(42, 54)
        start_marker = "1N-Z"
    else:
        raise ValueError(
            f"Unsupported AME version '{version}'. Expected '2016', '2020', or '2026' (with allow_blind=True)."
        )

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith(start_marker))
    data_lines = lines[header_idx + 2 :]

    records = []
    for ln in data_lines:
        if len(ln) < 52:
            continue
        try:
            n_val = int(ln[sl_n].strip())
            z_val = int(ln[sl_z].strip())
            a_val = int(ln[sl_a].strip())
        except ValueError:
            continue
        el = ln[sl_el].strip()
        m_kev, extrap_m = _parse_ame_float(ln[sl_m])
        dm_kev, extrap_dm = _parse_ame_float(ln[sl_dm])
        if np.isnan(m_kev) or np.isnan(dm_kev):
            continue
        is_extrap = extrap_m or extrap_dm
        m_mev = m_kev / 1000.0
        dm_mev = dm_kev / 1000.0
        b_exp = float(mexc_to_binding_energy(z_val, n_val, m_mev))
        records.append(
            {
                "Z": z_val,
                "N": n_val,
                "A": a_val,
                "element": el,
                "M_exc_mev": m_mev,
                "M_exc_unc_mev": dm_mev,
                "B_exp": b_exp,
                "B_exp_unc": dm_mev,
                "is_extrapolated": is_extrap,
            }
        )

    df = pd.DataFrame(records)
    df["parity"] = parity_label(df["Z"], df["N"])

    if measured_only:
        df = df[~df["is_extrapolated"]]
    if z_min is not None:
        df = df[df["Z"] >= z_min]
    if n_min is not None:
        df = df[df["N"] >= n_min]
    if max_exp_unc_kev is not None:
        df = df[df["B_exp_unc"] * 1000.0 < max_exp_unc_kev]

    return df.sort_values(["Z", "N"]).reset_index(drop=True)


def _load_frdm2012(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "frdm2012" / "FRDM12.csv")
    out = pd.DataFrame(
        {
            "Z": df["Z"].astype(int),
            "N": df["N"].astype(int),
            "B_th": pd.to_numeric(df["BE"], errors="coerce"),
            "beta2": pd.to_numeric(df.get("QDB2t", np.nan), errors="coerce"),
        }
    ).dropna(subset=["B_th"])
    out["A"] = out["Z"] + out["N"]
    return out[["Z", "N", "A", "B_th", "beta2"]].drop_duplicates(["Z", "N"]).reset_index(drop=True)


def _load_ws4(raw_dir: Path) -> pd.DataFrame:
    lines = (raw_dir / "ws4" / "WS4.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    # Find the dashed table header line ("A, Z, Beta2, ...")
    header_idx = next(i for i, ln in enumerate(lines) if "Beta2" in ln and "Mth" in ln)
    records = []
    for ln in lines[header_idx + 2 :]:
        parts = ln.split()
        if len(parts) < 11:
            continue
        try:
            a_val = int(parts[0])
            z_val = int(parts[1])
            n_val = a_val - z_val
            beta2 = float(parts[2])
            m_th = float(parts[10])
        except ValueError:
            continue
        b_th = float(mexc_to_binding_energy(z_val, n_val, m_th))
        records.append({"Z": z_val, "N": n_val, "A": a_val, "B_th": b_th, "beta2": beta2})
    return pd.DataFrame(records).drop_duplicates(["Z", "N"]).reset_index(drop=True)


def _load_dz(raw_dir: Path) -> pd.DataFrame:
    records = []
    with (raw_dir / "dz" / "1995-DZ.txt").open("r", newline=None, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            if len(parts) < 3:
                continue
            try:
                z_val = int(parts[0])
                n_val = int(parts[1])
                m_th = float(parts[2])
            except ValueError:
                continue
            b_th = float(mexc_to_binding_energy(z_val, n_val, m_th))
            records.append({"Z": z_val, "N": n_val, "A": z_val + n_val, "B_th": b_th, "beta2": np.nan})
    return pd.DataFrame(records).drop_duplicates(["Z", "N"]).reset_index(drop=True)


def _load_hfb24(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "hfb24" / "HFB24.csv")
    out = pd.DataFrame(
        {
            "Z": df["Z"].astype(int),
            "N": df["N"].astype(int),
            "B_th": pd.to_numeric(df["BE"], errors="coerce"),
            "beta2": pd.to_numeric(df.get("bet2", np.nan), errors="coerce"),
        }
    ).dropna(subset=["B_th"])
    out["A"] = out["Z"] + out["N"]
    return out[["Z", "N", "A", "B_th", "beta2"]].drop_duplicates(["Z", "N"]).reset_index(drop=True)


def _load_bskg_table(path: Path) -> pd.DataFrame:
    """Load BSkG3/BSkG4 using atomic mass excess `Mth` (consistent with atomic B_exp)."""
    records = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) < 9:
            continue
        try:
            z_val = int(parts[0])
            n_val = int(parts[1])
            m_th = float(parts[3])
            beta2 = float(parts[8])
        except ValueError:
            continue
        b_th = float(mexc_to_binding_energy(z_val, n_val, m_th))
        records.append({"Z": z_val, "N": n_val, "A": z_val + n_val, "B_th": b_th, "beta2": beta2})
    return pd.DataFrame(records).drop_duplicates(["Z", "N"]).reset_index(drop=True)


def _load_bskg3(raw_dir: Path) -> pd.DataFrame:
    return _load_bskg_table(raw_dir / "bskg3" / "2023-BSkG3.txt")


def _load_bskg4(raw_dir: Path) -> pd.DataFrame:
    return _load_bskg_table(raw_dir / "bskg4" / "2025-BSkG4.txt")


def _load_unedf1(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "unedf1" / "UNEDF1.csv")
    out = pd.DataFrame(
        {
            "Z": df["Z"].astype(int),
            "N": df["N"].astype(int),
            "B_th": pd.to_numeric(df["BE"], errors="coerce"),
            "beta2": pd.to_numeric(df.get("QDB2t", np.nan), errors="coerce"),
        }
    ).dropna(subset=["B_th"])
    out["A"] = out["Z"] + out["N"]
    return out[["Z", "N", "A", "B_th", "beta2"]].drop_duplicates(["Z", "N"]).reset_index(drop=True)


def _load_drhbc(raw_dir: Path) -> pd.DataFrame:
    """Load DRHBc Part III (Z=8..120), using `Ebrot_cal` as recommended by the authors."""
    lines = (
        raw_dir / "drhbc" / "DRHBc_part3_Supplementary_material.txt"
    ).read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("N\tZ\tA"))
    records = []
    for ln in lines[header_idx + 1 :]:
        parts = ln.split()
        if len(parts) < 18:
            continue
        try:
            n_val = int(parts[0])
            z_val = int(parts[1])
            a_val = int(parts[2])
            ebrot_cal = float(parts[4])
            beta_t = np.nan if "#" in parts[17] else float(parts[17])
        except ValueError:
            continue
        records.append({"Z": z_val, "N": n_val, "A": a_val, "B_th": ebrot_cal, "beta2": beta_t})
    return pd.DataFrame(records).drop_duplicates(["Z", "N"]).reset_index(drop=True)


THEORY_LOADERS = {
    "frdm2012": _load_frdm2012,
    "ws4": _load_ws4,
    "dz": _load_dz,
    "hfb24": _load_hfb24,
    "bskg3": _load_bskg3,
    "bskg4": _load_bskg4,
    "unedf1": _load_unedf1,
    "drhbc": _load_drhbc,
}


def theory_model_available(name: str, raw_dir: Path = DEFAULT_RAW_DIR) -> bool:
    """Return True if the raw data file for `name` exists locally (always True for 'ldm')."""
    key = name.lower()
    if key == "ldm":
        return True
    file_map = {
        "frdm2012": raw_dir / "frdm2012" / "FRDM12.csv",
        "ws4": raw_dir / "ws4" / "WS4.txt",
        "dz": raw_dir / "dz" / "1995-DZ.txt",
        "hfb24": raw_dir / "hfb24" / "HFB24.csv",
        "bskg3": raw_dir / "bskg3" / "2023-BSkG3.txt",
        "bskg4": raw_dir / "bskg4" / "2025-BSkG4.txt",
        "unedf1": raw_dir / "unedf1" / "UNEDF1.csv",
        "drhbc": raw_dir / "drhbc" / "DRHBc_part3_Supplementary_material.txt",
    }
    path = file_map.get(key)
    return path is not None and path.exists() and path.stat().st_size > 0


def load_theory_model(name: str, raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load a theoretical mass model by canonical name."""
    key = name.lower()
    if key not in THEORY_LOADERS:
        raise ValueError(f"Unknown theory model '{name}'. Choose from: {sorted(THEORY_LOADERS)}")
    return THEORY_LOADERS[key](raw_dir)


def merge_exp_and_theory(ame_df: pd.DataFrame, theory_df: pd.DataFrame) -> pd.DataFrame:
    """Merge experimental AME DataFrame with a theoretical mass table and compute residuals."""
    merged = ame_df.merge(
        theory_df[["Z", "N", "B_th", "beta2"]],
        on=["Z", "N"],
        how="inner",
    )
    merged["residual"] = merged["B_exp"] - merged["B_th"]
    return merged.sort_values(["Z", "N"]).reset_index(drop=True)
