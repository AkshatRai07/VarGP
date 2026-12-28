"""Pre-ML spatial diagnostics for raw theory residuals on the (Z, N) chart.

Definitions follow Kar et al. (arXiv:2608.25624), transferred from charge radii to
masses. No Gaussian Process is fitted anywhere in this module.

Directional semivariograms (fixed Z for 'N', fixed N for 'Z'):
    gamma(h) = 1/2 * mean[(r_i - r_j)^2]  over same-chain pairs separated by h
    gamma(h) ~ sill * (1 - exp(-h / xi))

Along `N` the chain is an isotopic chain (fixed Z); along `Z` it is an isotonic
chain (fixed N). All bootstrap intervals resample whole chains.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr, t as student_t

PARITY_LABELS = ("ee", "eo", "oe", "oo")
XI_GRID = np.geomspace(0.05, 100.0, 400)


def chain_columns(direction: str) -> tuple[str, str]:
    """Return `(chain_key, running_coordinate)` for direction 'N' or 'Z'."""
    if direction == "N":
        return "Z", "N"
    if direction == "Z":
        return "N", "Z"
    raise ValueError(f"Unsupported direction '{direction}'. Expected 'N' or 'Z'.")


def add_s2n_residual(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with an (Z, N-2) partner, with `residual` replaced by the S2n residual."""
    partner = df[["Z", "N", "residual"]].copy()
    partner["N"] += 2
    out = df.merge(partner.rename(columns={"residual": "_partner"}), on=["Z", "N"], how="inner")
    out["residual"] = out["residual"] - out["_partner"]
    return out.drop(columns="_partner").sort_values(["Z", "N"]).reset_index(drop=True)


def lag_pairs(df: pd.DataFrame, direction: str, lag: int, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """All same-chain pairs at exact separation `lag`: columns chain, A_mid, r1, r2 (+ extras)."""
    chain, coord = chain_columns(direction)
    cols = [chain, coord, "A", "residual", *extra]
    left = df[cols]
    right = df[cols].copy()
    right[coord] -= lag
    m = left.merge(right, on=[chain, coord], suffixes=("_1", "_2"))
    out = pd.DataFrame(
        {
            "chain": m[chain].to_numpy(),
            "coord": m[coord].to_numpy(),
            "A_1": m["A_1"].to_numpy(),
            "A_2": m["A_2"].to_numpy(),
            "A_mid": 0.5 * (m["A_1"] + m["A_2"]).to_numpy(),
            "r1": m["residual_1"].to_numpy(dtype=float),
            "r2": m["residual_2"].to_numpy(dtype=float),
        }
    )
    for c in extra:
        out[f"{c}_1"] = m[f"{c}_1"].to_numpy()
        out[f"{c}_2"] = m[f"{c}_2"].to_numpy()
    return out


def fit_exponential_variogram(
    lags: np.ndarray, gamma: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pair-count-weighted least-squares fit of sill * (1 - exp(-h/xi)).

    `gamma` and `weights` may be (n_lags,) or (n_boot, n_lags). The sill is solved in
    closed form on a log grid in xi, which stays stable when xi is below one step.
    Returns `(xi, sill)`.
    """
    g = np.atleast_2d(np.asarray(gamma, dtype=float))
    w = np.broadcast_to(np.atleast_2d(np.asarray(weights, dtype=float)), g.shape)
    ok = np.isfinite(g) & (w > 0)
    g0 = np.where(ok, g, 0.0)
    w0 = np.where(ok, w, 0.0)

    f = 1.0 - np.exp(-np.asarray(lags, dtype=float)[None, :] / XI_GRID[:, None])
    wgf = (w0 * g0) @ f.T
    wff = w0 @ (f**2).T
    # Weighted SSE up to a xi-independent constant, minimized over the sill
    best = np.argmax(wgf**2 / np.maximum(wff, 1e-300), axis=1)
    rows = np.arange(len(g))
    xi = XI_GRID[best]
    sill = wgf[rows, best] / np.maximum(wff[rows, best], 1e-300)
    empty = ok.sum(axis=1) < 3
    return np.where(empty, np.nan, xi), np.where(empty, np.nan, sill)


def directional_semivariogram(
    df: pd.DataFrame,
    direction: str,
    lags: np.ndarray,
    *,
    min_pairs: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Empirical semivariogram plus exponential fit with a chain-block bootstrap for xi."""
    chain, _ = chain_columns(direction)
    lags = np.asarray(lags, dtype=int)
    chains = np.unique(df[chain].to_numpy())
    pos = {c: i for i, c in enumerate(chains)}
    ss = np.zeros((len(chains), len(lags)))
    cnt = np.zeros_like(ss)
    for k, h in enumerate(lags):
        p = lag_pairs(df, direction, int(h))
        idx = np.array([pos[c] for c in p["chain"]], dtype=int)
        np.add.at(ss[:, k], idx, 0.5 * (p["r1"] - p["r2"]).to_numpy() ** 2)
        np.add.at(cnt[:, k], idx, 1.0)

    n_pairs = cnt.sum(axis=0)
    use = n_pairs >= min_pairs
    gamma = np.where(use, ss.sum(axis=0) / np.maximum(n_pairs, 1.0), np.nan)
    xi, sill = fit_exponential_variogram(lags, gamma, np.where(use, n_pairs, 0.0))

    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(chains), size=(n_boot, len(chains)))
    b_cnt = cnt[draw].sum(axis=1)
    b_gamma = ss[draw].sum(axis=1) / np.maximum(b_cnt, 1.0)
    b_xi, _ = fit_exponential_variogram(lags, b_gamma, np.where(use, b_cnt, 0.0))
    lo, hi = np.nanpercentile(b_gamma, [2.5, 97.5], axis=0)

    var = float(np.var(df["residual"].to_numpy(dtype=float)))
    table = pd.DataFrame(
        {
            "direction": direction,
            "lag": lags,
            "n_pairs": n_pairs.astype(int),
            "gamma": gamma,
            "gamma_lo": np.where(use, lo, np.nan),
            "gamma_hi": np.where(use, hi, np.nan),
            "gamma_over_var": gamma / var,
        }
    )
    fit = {
        "xi": float(xi[0]),
        "xi_lo": float(np.nanpercentile(b_xi, 2.5)),
        "xi_hi": float(np.nanpercentile(b_xi, 97.5)),
        "sill": float(sill[0]),
        "sill_over_var": float(sill[0]) / var,
        "xi_at_bound": bool(np.isclose(xi[0], XI_GRID[0]) or np.isclose(xi[0], XI_GRID[-1])),
        "variance": var,
    }
    return table, fit


def lag_autocorrelation(
    df: pd.DataFrame, direction: str, lag: int, *, n_boot: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Pearson correlation of same-chain residual pairs at `lag`, chain-block bootstrap CI."""
    p = lag_pairs(df, direction, lag)
    if len(p) < 4:
        return {"r": float("nan"), "r_lo": float("nan"), "r_hi": float("nan"), "n_pairs": len(p)}
    x, y = p["r1"].to_numpy(), p["r2"].to_numpy()
    _, idx = np.unique(p["chain"].to_numpy(), return_inverse=True)
    k = idx.max() + 1
    # Per-chain sufficient statistics: n, Sx, Sy, Sxx, Syy, Sxy
    stats = np.zeros((k, 6))
    np.add.at(stats, idx, np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y]))

    def pearson(s: np.ndarray) -> np.ndarray:
        n, sx, sy, sxx, syy, sxy = np.moveaxis(s, -1, 0)
        den = np.sqrt(np.maximum((n * sxx - sx**2) * (n * syy - sy**2), 1e-300))
        return (n * sxy - sx * sy) / den

    draw = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    boot = pearson(stats[draw].sum(axis=1))
    return {
        "r": float(pearson(stats.sum(axis=0))),
        "r_lo": float(np.percentile(boot, 2.5)),
        "r_hi": float(np.percentile(boot, 97.5)),
        "n_pairs": int(len(p)),
    }


def fisher_z_difference(r1: float, n1: int, r2: float, n2: int) -> tuple[float, float]:
    """Fisher-z test for r1 != r2, treating pairs as independent (optimistic here)."""
    if min(n1, n2) < 4:
        return float("nan"), float("nan")
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
    return float(z), float(2.0 * norm.sf(abs(z)))


def parity_structure(df: pd.DataFrame) -> dict[str, float]:
    """Parity-class mean residuals and residual odd-even staggering along N and Z.

    Staggering is the three-point difference (-1)^x * [r(x) - (r(x-1) + r(x+1))/2]:
    a smooth trend cancels, so a nonzero mean is mis-modelled pairing.
    """
    out: dict[str, float] = {}
    for lab in PARITY_LABELS:
        out[f"mean_{lab}"] = float(df.loc[df["parity"] == lab, "residual"].mean())
    res = {(z, n): r for z, n, r in zip(df["Z"], df["N"], df["residual"])}
    for direction in ("N", "Z"):
        dz, dn = (0, 1) if direction == "N" else (1, 0)
        d3 = []
        for (z, n), r in res.items():
            a, b = res.get((z - dz, n - dn)), res.get((z + dz, n + dn))
            if a is not None and b is not None:
                x = n if direction == "N" else z
                d3.append((1.0 if x % 2 == 0 else -1.0) * (r - 0.5 * (a + b)))
        d3 = np.asarray(d3, dtype=float)
        out[f"oes_{direction}_mean"] = float(d3.mean()) if len(d3) else float("nan")
        out[f"oes_{direction}_rms"] = float(np.sqrt(np.mean(d3**2))) if len(d3) else float("nan")
        out[f"oes_{direction}_n"] = int(len(d3))
    return out


def variance_partition(df: pd.DataFrame, *, min_drift_len: int = 5) -> dict[str, float]:
    """Law-of-total-variance split: between-element, within-chain linear drift, fluctuation.

    Chains shorter than `min_drift_len` get no slope; all their within-chain variance is
    counted as fluctuation. The three components sum exactly to the total variance.
    `parity_frac_of_fluct` is the share of fluctuation explained by the four parity means.
    """
    r = df["residual"].to_numpy(dtype=float)
    n_tot = len(r)
    ss_between = ss_drift = 0.0
    fluct = np.zeros(n_tot)
    n_sig = n_fit = 0
    for _, idx in df.reset_index(drop=True).groupby("Z").groups.items():
        idx = np.asarray(idx)
        rc = r[idx]
        dev = rc - rc.mean()
        ss_between += len(idx) * (rc.mean() - r.mean()) ** 2
        x = df["N"].to_numpy(dtype=float)[idx]
        x = x - x.mean()
        if len(idx) >= min_drift_len:
            slope = float(x @ dev) / float(x @ x)
            ss_drift += slope**2 * float(x @ x)
            dev = dev - slope * x
            se = np.sqrt(float(dev @ dev) / (len(idx) - 2) / float(x @ x))
            n_fit += 1
            n_sig += int(abs(slope) > 2.0 * se)
        fluct[idx] = dev
    total = float(np.var(r))
    v_fluct = float(np.mean(fluct**2))
    par = df["parity"].to_numpy()
    v_par = sum(np.sum(par == p) * fluct[par == p].mean() ** 2 for p in np.unique(par)) / n_tot
    return {
        "n": n_tot,
        "var_total": total,
        "var_between": ss_between / n_tot,
        "var_drift": ss_drift / n_tot,
        "var_fluct": v_fluct,
        "frac_between": ss_between / n_tot / total,
        "frac_drift": ss_drift / n_tot / total,
        "frac_fluct": v_fluct / total,
        "parity_frac_of_fluct": float(v_par / v_fluct),
        "frac_chains_sig_drift": n_sig / n_fit if n_fit else float("nan"),
    }


def size_roughness(
    df: pd.DataFrame, bins: dict[str, tuple[float, float]], *, n_boot: int = 1000, seed: int = 42
) -> pd.DataFrame:
    """Residual spread and rms step roughness (Delta N = 1, 2) per mass-number bin.

    A pair counts only when both nuclei fall in the bin. CIs resample isotopic chains.
    """
    rows = []
    rng = np.random.default_rng(seed)
    for name, (lo, hi) in bins.items():
        sub = df[(df["A"] >= lo) & (df["A"] < hi)]
        r = sub["residual"].to_numpy(dtype=float)
        row = {
            "size_bin": name,
            "n": len(sub),
            "std": float(np.std(r)),
            "rms": float(np.sqrt(np.mean(r**2))),
            "rms_exp_unc": float(np.sqrt(np.mean(sub["B_exp_unc"].to_numpy(dtype=float) ** 2))),
        }
        for step in (1, 2):
            p = lag_pairs(sub, "N", step)
            d2 = (p["r2"] - p["r1"]).to_numpy() ** 2
            _, idx = np.unique(p["chain"].to_numpy(), return_inverse=True)
            k = idx.max() + 1
            ss, cnt = np.bincount(idx, d2, k), np.bincount(idx, minlength=k)
            draw = rng.integers(0, k, size=(n_boot, k))
            boot = np.sqrt(ss[draw].sum(axis=1) / cnt[draw].sum(axis=1))
            row[f"rough_dN{step}"] = float(np.sqrt(d2.mean()))
            row[f"rough_dN{step}_lo"] = float(np.percentile(boot, 2.5))
            row[f"rough_dN{step}_hi"] = float(np.percentile(boot, 97.5))
            row[f"n_pairs_dN{step}"] = len(p)
        rows.append(row)
    return pd.DataFrame(rows)


def roughness_power_law(
    df: pd.DataFrame, *, step: int = 2, n_boot: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Exponent b in E[(Delta r)^2] ~ (A/100)^(2b), fitted pairwise (Gaussian quasi-likelihood).

    Comparable in spirit to the `alpha_amp` exponent learned by the exp03 GPs, but
    obtained without a GP. The CI resamples isotopic chains.
    """
    p = lag_pairs(df, "N", step)
    d2 = (p["r2"] - p["r1"]).to_numpy() ** 2
    x = np.log(p["A_mid"].to_numpy() / 100.0)
    grid = np.linspace(-3.0, 3.0, 601)
    _, idx = np.unique(p["chain"].to_numpy(), return_inverse=True)
    k = idx.max() + 1
    cnt = np.bincount(idx, minlength=k).astype(float)
    sx = np.bincount(idx, x, k)
    scaled = np.stack([np.bincount(idx, d2 * np.exp(-2.0 * b * x), k) for b in grid], axis=1)

    def best(c, s, sc):
        # Profile NLL: n/2 log(mean scaled d2) + b * sum(x)
        nll = 0.5 * c[:, None] * np.log(sc / c[:, None]) + grid[None, :] * s[:, None]
        return grid[np.argmin(nll, axis=1)]

    draw = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    boot = best(cnt[draw].sum(axis=1), sx[draw].sum(axis=1), scaled[draw].sum(axis=1))
    point = best(cnt.sum(keepdims=True), sx.sum(keepdims=True), scaled.sum(axis=0, keepdims=True))
    return {
        "exponent": float(point[0]),
        "exponent_lo": float(np.percentile(boot, 2.5)),
        "exponent_hi": float(np.percentile(boot, 97.5)),
        "n_pairs": len(p),
    }


def chain_roughness_vs_deformation(
    df: pd.DataFrame, *, step: int = 1, min_steps: int = 4, beta_col: str = "beta2"
) -> pd.DataFrame:
    """Per isotopic chain: rms residual step, mean |d beta2/dN|, mean |beta2|, mean A."""
    d = df.dropna(subset=[beta_col])
    p = lag_pairs(d, "N", step, extra=(beta_col,))
    if p.empty:
        return pd.DataFrame(columns=["Z", "n_steps", "roughness", "dbeta_dN", "abs_beta2", "mean_A"])
    b1, b2 = p[f"{beta_col}_1"].to_numpy(), p[f"{beta_col}_2"].to_numpy()
    p = p.assign(
        d2=(p["r2"] - p["r1"]) ** 2,
        db=np.abs(b2 - b1) / step,
        ab=0.5 * (np.abs(b1) + np.abs(b2)),
    )
    g = p.groupby("chain")
    out = pd.DataFrame(
        {
            "n_steps": g.size(),
            "roughness": np.sqrt(g["d2"].mean()),
            "dbeta_dN": g["db"].mean(),
            "abs_beta2": g["ab"].mean(),
            "mean_A": g["A_mid"].mean(),
        }
    )
    return out[out["n_steps"] >= min_steps].rename_axis("Z").reset_index()


def spearman_with_partial(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> dict[str, float]:
    """Spearman rho(x, y), and the partial rho after removing the rank trend with `control`."""
    n = len(x)
    if n < 6:
        nan = float("nan")
        return {"n_chains": n, "rho": nan, "p": nan, "rho_partial": nan, "p_partial": nan}
    rho, p = spearmanr(x, y)
    rx, ry, rc = (rankdata(v) for v in (x, y, control))
    rxy, rxc, ryc = np.corrcoef(rx, ry)[0, 1], np.corrcoef(rx, rc)[0, 1], np.corrcoef(ry, rc)[0, 1]
    pr = (rxy - rxc * ryc) / np.sqrt(max((1 - rxc**2) * (1 - ryc**2), 1e-300))
    tval = pr * np.sqrt((n - 3) / max(1 - pr**2, 1e-300))
    return {
        "n_chains": n,
        "rho": float(rho),
        "p": float(p),
        "rho_partial": float(pr),
        "p_partial": float(2.0 * student_t.sf(abs(tval), n - 3)),
    }


def cross_model_correlation(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Pearson matrices on common nuclei: raw residuals, and per-element-mean-removed residuals."""
    wide = None
    for name, df in tables.items():
        col = df[["Z", "N", "residual"]].rename(columns={"residual": name})
        wide = col if wide is None else wide.merge(col, on=["Z", "N"], how="inner")
    names = list(tables)
    raw = wide[names].corr()
    within = (wide[names] - wide.groupby("Z")[names].transform("mean")).corr()
    return raw, within, len(wide)
