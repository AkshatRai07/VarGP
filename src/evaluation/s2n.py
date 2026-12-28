"""Exact off-diagonal GP covariance propagation into two-neutron separation energies S2n.

Convention (positive binding energies in MeV):
    S2n(Z, N) = B(Z, N) - B(Z, N - 2)
    B_pred(x) = B_th(x) + r_pred(x)

When both x1 = (Z, N) and x2 = (Z, N - 2) are predicted test nuclei, the
GP predictive covariance matrix Sigma propagates directly into S2n:
    Var_GP[S2n(Z, N)] = Sigma(x1, x1) + Sigma(x2, x2) - 2 * Sigma(x1, x2).

When x2 = (Z, N - 2) is already measured in the training set, B_exp(x2) cancels
between S2n_true and S2n_pred, so:
    S2n_pred(Z, N) = B_pred(Z, N) - B_exp(Z, N - 2),
    Var_GP[S2n(Z, N)] = Sigma(x1, x1),
    target_exp_unc = B_exp_unc(Z, N).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def propagate_s2n(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pred_mean: np.ndarray,
    pred_cov: np.ndarray,
) -> pd.DataFrame:
    """Compute correlated S2n predictions and uncertainties for all valid test nuclei.

    Returns a DataFrame with columns:
      Z, N, A, parity, steps_beyond, partner_in_train,
      S2n_true, S2n_pred, S2n_th, S2n_gp_std, S2n_uncorr_std, S2n_exp_unc
    """
    pred_mean = np.asarray(pred_mean, dtype=float)
    pred_cov = np.asarray(pred_cov, dtype=float)

    train_map = {
        (int(z), int(n)): (float(b_exp), float(b_unc), float(b_th))
        for z, n, b_exp, b_unc, b_th in zip(
            train_df["Z"],
            train_df["N"],
            train_df["B_exp"],
            train_df["B_exp_unc"],
            train_df["B_th"],
        )
    }

    test_idx_map = {
        (int(z), int(n)): i
        for i, (z, n) in enumerate(zip(test_df["Z"], test_df["N"]))
    }

    rows = []
    for i, row in test_df.iterrows():
        z = int(row["Z"])
        n = int(row["N"])
        a = int(row["A"])
        partner = (z, n - 2)

        b_exp_i = float(row["B_exp"])
        b_unc_i = float(row["B_exp_unc"])
        b_th_i = float(row["B_th"])
        b_pred_i = b_th_i + float(pred_mean[i])

        if partner in train_map:
            b_exp_j, _, b_th_j = train_map[partner]
            s2n_true = b_exp_i - b_exp_j
            s2n_pred = b_pred_i - b_exp_j
            s2n_th = b_th_i - b_th_j
            var_corr = float(max(pred_cov[i, i], 1e-18))
            var_uncorr = var_corr
            # B_exp(j) cancels identically in (s2n_true - s2n_pred) = B_exp(i) - B_pred(i)
            exp_unc = b_unc_i
            partner_in_train = True
        elif partner in test_idx_map:
            j = test_idx_map[partner]
            row_j = test_df.iloc[j]
            b_exp_j = float(row_j["B_exp"])
            b_unc_j = float(row_j["B_exp_unc"])
            b_th_j = float(row_j["B_th"])
            b_pred_j = b_th_j + float(pred_mean[j])

            s2n_true = b_exp_i - b_exp_j
            s2n_pred = b_pred_i - b_pred_j
            s2n_th = b_th_i - b_th_j
            var_corr = float(max(pred_cov[i, i] + pred_cov[j, j] - 2.0 * pred_cov[i, j], 1e-18))
            var_uncorr = float(max(pred_cov[i, i] + pred_cov[j, j], 1e-18))
            exp_unc = float(np.hypot(b_unc_i, b_unc_j))
            partner_in_train = False
        else:
            continue

        rows.append(
            {
                "Z": z,
                "N": n,
                "A": a,
                "parity": row["parity"],
                "steps_beyond": int(row["steps_beyond"]) if "steps_beyond" in test_df.columns else 0,
                "partner_in_train": partner_in_train,
                "S2n_true": s2n_true,
                "S2n_pred": s2n_pred,
                "S2n_th": s2n_th,
                "S2n_gp_std": float(np.sqrt(var_corr)),
                "S2n_uncorr_std": float(np.sqrt(var_uncorr)),
                "S2n_exp_unc": exp_unc,
            }
        )

    return pd.DataFrame(rows)
