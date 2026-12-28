"""Propagation of a fitted mass GP to unmeasured nuclei: S2n, p_ex and the 2n drip line.

Everything is done one isotopic chain at a time, so the full predictive covariance of the
chain is available for every S2n without ever building a global matrix.

    S2n(Z, N) = B(Z, N) - B(Z, N-2),   p_ex = P(S2n > 0) = Phi(S2n_hat / sigma_S2n)

If (Z, N-2) is a training nucleus its measured B is used and Var = Sigma_ii + sigma_exp^2,
otherwise Var = Sigma_ii + Sigma_jj - 2 Sigma_ij.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.data.loaders import parity_label


def extend_theory_chain(chain: pd.DataFrame, n_extra: int, *, n_fit: int = 6, max_slope: float = -0.1) -> pd.DataFrame:
    """Append `n_extra` isotopes by continuing S2n_th linearly, separately for even and odd N.

    Several published tables stop close to the drip line, which would truncate the sampled
    drip-line distribution from above. The slope (MeV per two neutrons) is the mean of the last
    `n_fit` same-parity steps, and at most `max_slope`, so every extended chain becomes unbound.
    """
    chain = chain.sort_values("N")
    b = dict(zip(chain["N"].astype(int), chain["B_th"].astype(float)))
    n_end = max(b)
    z = int(chain["Z"].iloc[0])
    new = {}
    for last in (n_end, n_end - 1):
        s = []
        n = last
        while n in b and n - 2 in b and len(s) < n_fit + 1:
            s.append(b[n] - b[n - 2])
            n -= 2
        if len(s) < 2:
            continue
        slope = min((s[0] - s[-1]) / (len(s) - 1), max_slope)
        value, s2n = b[last], s[0]
        for n in range(last + 2, n_end + n_extra + 1, 2):
            s2n += slope
            value += s2n
            new[n] = value
    ext = pd.DataFrame({"Z": z, "N": list(new), "B_th": list(new.values())})
    out = pd.concat([chain.assign(extended=False), ext.assign(extended=True, beta2=np.nan)], ignore_index=True)
    out[["Z", "N"]] = out[["Z", "N"]].astype(int)
    out["A"] = out["Z"] + out["N"]
    return out.sort_values("N").reset_index(drop=True)


def propagate_chain(
    gp, chain: pd.DataFrame, train_chain: pd.DataFrame, *, n_draws: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Predict B and S2n for every non-training isotope of one chain.

    `chain` has Z, N, A, B_th, beta2, extended; `train_chain` has N, B_exp, B_exp_unc.
    Returns (table, S2n draws of shape (n_draws, n_rows), N of each row).
    """
    known = {int(n): (float(b), float(u)) for n, b, u in zip(train_chain["N"], train_chain["B_exp"], train_chain["B_exp_unc"])}
    df = chain[~chain["N"].isin(known)].sort_values("N").reset_index(drop=True)
    if df.empty:
        return df, np.empty((n_draws, 0)), np.empty(0, dtype=int)
    pred = gp.predict(df[["Z", "N"]].to_numpy(dtype=float), return_cov=True)
    cov = pred.cov
    b_hat = df["B_th"].to_numpy() + pred.mean
    n_arr = df["N"].to_numpy(dtype=int)
    pos = {n: i for i, n in enumerate(n_arr)}

    vals, vecs = np.linalg.eigh(cov)
    root = vecs * np.sqrt(np.maximum(vals, 0.0))
    b_draw = b_hat + rng.standard_normal((n_draws, len(df))) @ root.T

    size = len(df)
    s2n, var, var_naive, case = np.full(size, np.nan), np.full(size, np.nan), np.full(size, np.nan), np.full(size, "", dtype=object)
    s_draw = np.full((n_draws, size), np.nan)
    for i, n in enumerate(n_arr):
        if n - 2 in known:
            b_j, u_j = known[n - 2]
            s2n[i], var[i], case[i] = b_hat[i] - b_j, cov[i, i] + u_j**2, "B"
            var_naive[i] = var[i]
            s_draw[:, i] = b_draw[:, i] - (b_j + u_j * rng.standard_normal(n_draws))
        elif n - 2 in pos:
            j = pos[n - 2]
            s2n[i], case[i] = b_hat[i] - b_hat[j], "A"
            var[i] = cov[i, i] + cov[j, j] - 2.0 * cov[i, j]
            var_naive[i] = cov[i, i] + cov[j, j]
            s_draw[:, i] = b_draw[:, i] - b_draw[:, j]

    df = df.assign(
        parity=parity_label(df["Z"], df["N"]),
        B_pred=b_hat,
        sigma_B=pred.std,
        S2n_pred=s2n,
        sigma_S2n=np.sqrt(np.maximum(var, 1e-18)),
        sigma_S2n_naive=np.sqrt(np.maximum(var_naive, 1e-18)),
        case=case,
    )
    df["p_ex"] = norm.cdf(df["S2n_pred"] / df["sigma_S2n"])
    return df, s_draw, n_arr


def sample_dripline(
    s_draw: np.ndarray, n_arr: np.ndarray, *, n_start: int, n_table_end: int
) -> dict[str, np.ndarray]:
    """Two-neutron drip line (even N) for every draw.

    `n_start` is the heaviest even-N isotope known to be 2n-bound; candidates lie beyond it.
      last_bound     : largest even N with S2n > 0 (nothing bound beyond it)
      first_crossing : last even N before S2n first drops to <= 0
      table_only     : `last_bound`, ignoring everything past the published table
    """
    keep = (n_arr % 2 == 0) & (n_arr > n_start) & np.isfinite(s_draw).all(axis=0)
    n_even, bound = n_arr[keep], s_draw[:, keep] > 0
    n_draws = len(s_draw)
    if n_even.size == 0:
        flat = np.full(n_draws, n_start)
        return {"last_bound": flat, "first_crossing": flat, "table_only": flat}

    def last(b: np.ndarray, n: np.ndarray) -> np.ndarray:
        return np.where(b, n, n_start).max(axis=1) if n.size else np.full(n_draws, n_start)

    run = np.cumprod(bound, axis=1).astype(bool)
    in_table = n_even <= n_table_end
    return {
        "last_bound": last(bound, n_even),
        "first_crossing": last(run, n_even),
        "table_only": last(bound[:, in_table], n_even[in_table]),
    }
