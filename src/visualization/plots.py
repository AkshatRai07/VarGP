"""Reusable publication-style plotting helpers for nuclear mass GP studies."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.splits import MAGIC_NUMBERS
from src.evaluation.metrics import calibration_curve, total_predictive_std

ISO_COLOR = "#3B75AF"
ANISO_COLOR = "#D95F02"
REF_COLOR = "#444444"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)


def plot_iso_vs_aniso_summary(
    summary_df: pd.DataFrame,
    *,
    split_name: str,
    parity_mode: str,
    out_path: Path,
) -> None:
    """4-panel comparison across mass models: length scales, RMSE, NLPD, and 68%/95% coverage."""
    sub = summary_df[
        (summary_df["split"] == split_name) & (summary_df["parity_mode"] == parity_mode)
    ].copy()
    if sub.empty:
        return

    models = list(dict.fromkeys(sub["mass_model"]))
    iso = sub[~sub["anisotropic"]].set_index("mass_model").reindex(models)
    aniso = sub[sub["anisotropic"]].set_index("mass_model").reindex(models)

    x = np.arange(len(models))
    w = 0.34

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    fig.suptitle(
        f"Isotropic vs. Anisotropic GP ({split_name} split | parity: {parity_mode})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Learned length scales
    ax = axes[0, 0]
    w3 = 0.25
    ax.bar(x - w3, iso["ell_Z"], width=w3, color=ISO_COLOR, alpha=0.85, label=r"Iso $\ell$")
    ax.bar(x, aniso["ell_Z"], width=w3, color="#E69F00", label=r"Aniso $\ell_Z$ (proton)")
    ax.bar(x + w3, aniso["ell_N"], width=w3, color=ANISO_COLOR, label=r"Aniso $\ell_N$ (neutron)")
    ax.set_ylabel("Length scale (nucleons)")
    ax.set_title("Learned Correlation Length Scales")
    ax.set_xticks(x, [m.upper() for m in models], rotation=20)
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)

    # Panel B: Test RMSE (keV)
    ax = axes[0, 1]
    ax.bar(x - w / 2, iso["rmse_kev"], width=w, color=ISO_COLOR, label="Isotropic GP")
    ax.bar(x + w / 2, aniso["rmse_kev"], width=w, color=ANISO_COLOR, label="Anisotropic GP")
    ax.set_ylabel("Test RMSE (keV)")
    ax.set_title("Out-of-Sample Point Accuracy (lower is better)")
    ax.set_xticks(x, [m.upper() for m in models], rotation=20)
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)

    # Panel C: Test NLPD
    ax = axes[1, 0]
    ax.bar(x - w / 2, iso["nlpd"], width=w, color=ISO_COLOR, label="Isotropic GP")
    ax.bar(x + w / 2, aniso["nlpd"], width=w, color=ANISO_COLOR, label="Anisotropic GP")
    ax.set_ylabel("Mean NLPD (nats)")
    ax.set_title("Uncertainty Scoring: NLPD (lower is better)")
    ax.set_xticks(x, [m.upper() for m in models], rotation=20)
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)

    # Panel D: Empirical 68% and 95% coverage
    ax = axes[1, 1]
    ax.bar(x - w / 2, iso["cov_68"] * 100.0, width=w, color=ISO_COLOR, alpha=0.9, label="Iso 1σ (68%)")
    ax.bar(x + w / 2, aniso["cov_68"] * 100.0, width=w, color=ANISO_COLOR, alpha=0.9, label="Aniso 1σ (68%)")
    ax.scatter(x - w / 2, iso["cov_95"] * 100.0, color="#1B3B6F", marker="o", s=38, zorder=5, label="Iso 2σ (95%)")
    ax.scatter(x + w / 2, aniso["cov_95"] * 100.0, color="#7F2704", marker="s", s=38, zorder=5, label="Aniso 2σ (95%)")
    ax.axhline(68.27, color=REF_COLOR, linestyle="--", linewidth=1.1, label="Nominal 68.3%")
    ax.axhline(95.00, color=REF_COLOR, linestyle=":", linewidth=1.1, label="Nominal 95.0%")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("Interval Calibration (closer to dashed/dotted lines is better)")
    ax.set_xticks(x, [m.upper() for m in models], rotation=20)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    _style_ax(ax)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_grid(
    predictions_by_model: dict[str, dict[str, pd.DataFrame]],
    *,
    split_name: str,
    parity_mode: str,
    out_path: Path,
) -> None:
    """Grid of reliability curves (nominal vs. observed coverage) for all models."""
    models = list(predictions_by_model.keys())
    ncols = 4
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.6 * nrows), dpi=200, squeeze=False)
    fig.suptitle(
        f"Uncertainty Calibration Curves ({split_name} split | parity: {parity_mode})",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    for idx, model in enumerate(models):
        ax = axes[idx // ncols, idx % ncols]
        df_iso = predictions_by_model[model]["iso"]
        df_aniso = predictions_by_model[model]["aniso"]

        lvl, obs_iso = calibration_curve(
            df_iso["residual"], df_iso["pred_mean"], df_iso["pred_std"], df_iso["B_exp_unc"]
        )
        _, obs_aniso = calibration_curve(
            df_aniso["residual"], df_aniso["pred_mean"], df_aniso["pred_std"], df_aniso["B_exp_unc"]
        )

        ax.plot([0, 1], [0, 1], color=REF_COLOR, linestyle="--", linewidth=1.0, label="Ideal")
        ax.plot(lvl, obs_iso, marker="o", markersize=4, color=ISO_COLOR, linewidth=1.8, label="Isotropic")
        ax.plot(lvl, obs_aniso, marker="s", markersize=4, color=ANISO_COLOR, linewidth=1.8, label="Anisotropic")
        ax.set_title(model.upper(), fontsize=11, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Nominal confidence level")
        if idx % ncols == 0:
            ax.set_ylabel("Empirical coverage")
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        _style_ax(ax)

    for idx in range(len(models), nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_nuclear_chart_uq(
    train_df: pd.DataFrame,
    df_iso: pd.DataFrame,
    df_aniso: pd.DataFrame,
    *,
    model_name: str,
    split_name: str,
    out_path: Path,
) -> None:
    """2x2 (Z, N) chart comparing predictive std and standardized z-scores (iso vs aniso)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=200, sharex=True, sharey=True)
    fig.suptitle(
        f"{model_name.upper()} Nuclear Chart UQ ({split_name} split)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    std_iso = total_predictive_std(df_iso["pred_std"], df_iso["B_exp_unc"]) * 1000.0
    std_aniso = total_predictive_std(df_aniso["pred_std"], df_aniso["B_exp_unc"]) * 1000.0
    z_iso = (df_iso["residual"] - df_iso["pred_mean"]) / total_predictive_std(
        df_iso["pred_std"], df_iso["B_exp_unc"]
    )
    z_aniso = (df_aniso["residual"] - df_aniso["pred_mean"]) / total_predictive_std(
        df_aniso["pred_std"], df_aniso["B_exp_unc"]
    )

    vmax_std = float(np.percentile(np.concatenate([std_iso, std_aniso]), 98))
    panels = [
        (axes[0, 0], df_iso, std_iso, "Isotropic: Predictive σ (keV)", "viridis", 0.0, vmax_std),
        (axes[0, 1], df_aniso, std_aniso, "Anisotropic: Predictive σ (keV)", "viridis", 0.0, vmax_std),
        (axes[1, 0], df_iso, z_iso, "Isotropic: Standardized Residual z", "coolwarm", -3.5, 3.5),
        (axes[1, 1], df_aniso, z_aniso, "Anisotropic: Standardized Residual z", "coolwarm", -3.5, 3.5),
    ]

    for ax, df, vals, title, cmap, vmin, vmax in panels:
        ax.scatter(train_df["N"], train_df["Z"], s=4, color="#DDDDDD", marker="s", zorder=1)
        sc = ax.scatter(df["N"], df["Z"], c=vals, s=22, marker="s", cmap=cmap, vmin=vmin, vmax=vmax, zorder=3)
        for m in MAGIC_NUMBERS:
            ax.axvline(m, color="#666666", linestyle=":", linewidth=0.8, alpha=0.7, zorder=2)
            if m <= 100:
                ax.axhline(m, color="#666666", linestyle=":", linewidth=0.8, alpha=0.7, zorder=2)
        ax.set_title(title, fontsize=11)
        fig.colorbar(sc, ax=ax, shrink=0.85)
        _style_ax(ax)

    axes[1, 0].set_xlabel("Neutron number N")
    axes[1, 1].set_xlabel("Neutron number N")
    axes[0, 0].set_ylabel("Proton number Z")
    axes[1, 0].set_ylabel("Proton number Z")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_isotopic_chains(
    train_df: pd.DataFrame,
    df_iso: pd.DataFrame,
    df_aniso: pd.DataFrame,
    iso_model,
    aniso_model,
    *,
    model_name: str,
    split_name: str,
    z_chains: tuple[int, ...] = (20, 50, 82),
    out_path: Path,
) -> None:
    """Plot residual curves with 1σ/2σ GP bands along key isotopic chains (Ca, Sn, Pb)."""
    z_names = {20: "Ca (Z=20)", 28: "Ni (Z=28)", 50: "Sn (Z=50)", 82: "Pb (Z=82)"}
    fig, axes = plt.subplots(len(z_chains), 1, figsize=(11.5, 3.6 * len(z_chains)), dpi=200)
    if len(z_chains) == 1:
        axes = [axes]
    fig.suptitle(
        f"{model_name.upper()} Isotopic Chains: Isotropic vs. Anisotropic GP ({split_name} split)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    for ax, z_val in zip(axes, z_chains):
        tr = train_df[train_df["Z"] == z_val].sort_values("N")
        te = df_iso[df_iso["Z"] == z_val].sort_values("N")
        if tr.empty and te.empty:
            ax.axis("off")
            continue

        n_min = int(min(tr["N"].min() if len(tr) else 999, te["N"].min() if len(te) else 999)) - 2
        n_max = int(max(tr["N"].max() if len(tr) else 0, te["N"].max() if len(te) else 0)) + 4
        n_grid = np.linspace(n_min, n_max, 250)
        x_grid = np.column_stack([np.full_like(n_grid, float(z_val)), n_grid])

        p_iso = iso_model.predict(x_grid)
        p_aniso = aniso_model.predict(x_grid)

        ax.fill_between(
            n_grid, p_iso.mean - 1.96 * p_iso.std, p_iso.mean + 1.96 * p_iso.std,
            color=ISO_COLOR, alpha=0.14, label="Iso 95% CI",
        )
        ax.fill_between(
            n_grid, p_aniso.mean - 1.96 * p_aniso.std, p_aniso.mean + 1.96 * p_aniso.std,
            color=ANISO_COLOR, alpha=0.18, label="Aniso 95% CI",
        )
        ax.plot(n_grid, p_iso.mean, color=ISO_COLOR, linewidth=1.7, label="Iso mean")
        ax.plot(n_grid, p_aniso.mean, color=ANISO_COLOR, linewidth=1.7, linestyle="--", label="Aniso mean")

        ax.scatter(tr["N"], tr["residual"], color="#222222", s=20, zorder=4, label="Train (AME)")
        if len(te):
            ax.scatter(
                te["N"], te["residual"], color="#D62728", edgecolor="white",
                s=52, marker="D", zorder=5, label="Test (held-out)",
            )

        for m in MAGIC_NUMBERS:
            if n_min <= m <= n_max:
                ax.axvline(m, color="#555555", linestyle=":", linewidth=1.0)
                ax.text(m + 0.3, ax.get_ylim()[1], f"N={m}", va="top", fontsize=8.5, color="#444444")

        ax.axhline(0.0, color="#888888", linewidth=0.7, alpha=0.6)
        ax.set_ylabel("Residual B_exp - B_th (MeV)")
        ax.set_title(z_names.get(z_val, f"Z={z_val}"), fontsize=11, loc="left")
        if z_val == z_chains[0]:
            ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
        _style_ax(ax)

    axes[-1].set_xlabel("Neutron number N")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


SIZE_COLORS = {"light": "#D95F02", "medium": "#E69F00", "heavy": "#3B75AF"}
SIZE_LABELS = {"light": "A < 60", "medium": "60 ≤ A < 120", "heavy": "A ≥ 120"}


def _model_grid(n_models: int, title: str, *, height: float = 3.7) -> tuple[plt.Figure, np.ndarray]:
    ncol = min(4, max(n_models, 1))
    nrow = int(np.ceil(n_models / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, height * nrow + 0.6), dpi=200, squeeze=False)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax in axes.ravel()[n_models:]:
        ax.axis("off")
    return fig, axes.ravel()


def _save(fig: plt.Figure, out_path: Path) -> None:
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_directional_semivariograms(
    vario_df: pd.DataFrame, fit_df: pd.DataFrame, *, observable: str, title: str, out_path: Path
) -> None:
    """Per-theory gamma_N(h) and gamma_Z(h), scaled by total variance, with exponential fits."""
    vario = vario_df[vario_df["observable"] == observable]
    fits = fit_df[fit_df["observable"] == observable].set_index(["mass_model", "direction"])
    models = list(dict.fromkeys(vario["mass_model"]))
    fig, axes = _model_grid(len(models), title)
    for ax, model in zip(axes, models):
        for direction, color, marker in (("N", ISO_COLOR, "o"), ("Z", ANISO_COLOR, "s")):
            v = vario[(vario["mass_model"] == model) & (vario["direction"] == direction)].dropna(subset=["gamma"])
            f = fits.loc[(model, direction)]
            var = f["variance"]
            xi_label = "unresolved" if f["xi_at_bound"] else f"= {f['xi']:.1f}"
            ax.errorbar(
                v["lag"], v["gamma"] / var,
                yerr=[np.maximum(v["gamma"] - v["gamma_lo"], 0) / var, np.maximum(v["gamma_hi"] - v["gamma"], 0) / var],
                fmt=marker, color=color, ms=4.5, lw=0.9, label=f"along {direction} (ξ {xi_label})",
            )
            h = np.linspace(0, v["lag"].max(), 200)
            ax.plot(h, f["sill"] / var * (1 - np.exp(-h / f["xi"])), color=color, lw=1.4, alpha=0.8)
        ax.axhline(1.0, color=REF_COLOR, linestyle=":", linewidth=1.0)
        ax.set_title(model.upper(), fontsize=11)
        ax.set_xlabel("Lag h (nucleons)")
        ax.set_ylabel("γ(h) / σ²")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        _style_ax(ax)
    _save(fig, out_path)


def plot_size_semivariograms(vario_df: pd.DataFrame, *, title: str, out_path: Path) -> None:
    """Per-theory isotopic semivariogram in light / medium / heavy bins (absolute units)."""
    models = list(dict.fromkeys(vario_df["mass_model"]))
    fig, axes = _model_grid(len(models), title)
    for ax, model in zip(axes, models):
        for name, color in SIZE_COLORS.items():
            v = vario_df[(vario_df["mass_model"] == model) & (vario_df["size_bin"] == name)].dropna(subset=["gamma"])
            ax.plot(v["lag"], v["gamma"], "o-", ms=4, lw=1.3, color=color, label=SIZE_LABELS[name])
            ax.fill_between(v["lag"], v["gamma_lo"], v["gamma_hi"], color=color, alpha=0.15, lw=0)
        ax.set_yscale("log")
        ax.set_title(model.upper(), fontsize=11)
        ax.set_xlabel("Neutron lag h")
        ax.set_ylabel("γ_N(h) (MeV²)")
        _style_ax(ax)
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, out_path)


def plot_size_roughness(size_df: pd.DataFrame, *, title: str, out_path: Path) -> None:
    """Residual standard deviation and Delta N = 2 rms step by size bin for every theory."""
    models = list(dict.fromkeys(size_df["mass_model"]))
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for i, (name, color) in enumerate(SIZE_COLORS.items()):
        s = size_df[size_df["size_bin"] == name].set_index("mass_model").reindex(models)
        off = (i - 1) * 0.26
        axes[0].bar(x + off, s["std"] * 1e3, 0.25, color=color, label=SIZE_LABELS[name])
        y = s["rough_dN2"] * 1e3
        err = [np.maximum(y - s["rough_dN2_lo"] * 1e3, 0), np.maximum(s["rough_dN2_hi"] * 1e3 - y, 0)]
        axes[1].bar(x + off, y, 0.25, color=color, yerr=err, error_kw={"lw": 0.9, "ecolor": REF_COLOR})
    axes[0].set_ylabel("Residual standard deviation (keV)")
    axes[1].set_ylabel("rms ΔN = 2 residual step (keV)")
    for ax in axes:
        ax.set_xticks(x, [m.upper() for m in models], rotation=20)
        _style_ax(ax)
    axes[0].legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    _save(fig, out_path)


def plot_roughness_vs_deformation(chain_df: pd.DataFrame, corr_df: pd.DataFrame, *, title: str, out_path: Path) -> None:
    """Chain roughness vs. |d beta2/dN|, colored by mean mass number (the main confounder)."""
    models = list(dict.fromkeys(chain_df["mass_model"]))
    fig, axes = _model_grid(len(models), title)
    fits = corr_df.set_index("mass_model")
    for ax, model in zip(axes, models):
        c = chain_df[chain_df["mass_model"] == model]
        sc = ax.scatter(c["dbeta_dN"], c["roughness"] * 1e3, c=c["mean_A"], cmap="viridis", s=24, vmin=20, vmax=260)
        r = fits.loc[model]
        ax.set_title(f"{model.upper()}   ρ = {r['rho']:+.2f},  ρ|A = {r['rho_partial']:+.2f}", fontsize=10)
        ax.set_xlabel("mean |Δβ₂/ΔN|")
        ax.set_ylabel("rms residual step (keV)")
        ax.set_yscale("log")
        fig.colorbar(sc, ax=ax, shrink=0.85, label="mean A")
        _style_ax(ax)
    _save(fig, out_path)


def plot_cross_model_correlation(raw: pd.DataFrame, within: pd.DataFrame, *, title: str, out_path: Path) -> None:
    """Heatmaps of cross-theory residual correlation, raw and with element means removed."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), dpi=200)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, mat, sub in ((axes[0], raw, "Raw residuals"), (axes[1], within, "Per-element mean removed")):
        im = ax.imshow(mat.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
        labels = [m.upper() for m in mat.columns]
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = mat.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.65 else "black")
        ax.set_title(sub, fontsize=11)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    _save(fig, out_path)


def plot_variance_partition(part_df: pd.DataFrame, *, title: str, out_path: Path) -> None:
    """Stacked between-element / drift / fluctuation variance shares per theory."""
    x = np.arange(len(part_df))
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=200)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    bottom = np.zeros(len(part_df))
    for col, color, label in (
        ("frac_between", ISO_COLOR, "Between elements"),
        ("frac_drift", "#E69F00", "Within-chain drift in N"),
        ("frac_fluct", ANISO_COLOR, "Within-chain fluctuation"),
    ):
        y = part_df[col].to_numpy() * 100.0
        ax.bar(x, y, 0.62, bottom=bottom, color=color, label=label)
        for xi, yi, b in zip(x, y, bottom):
            if yi > 5:
                ax.text(xi, b + yi / 2, f"{yi:.0f}%", ha="center", va="center", fontsize=9, color="white")
        bottom += y
    ax.set_xticks(x, [m.upper() for m in part_df["mass_model"]], rotation=20)
    ax.set_ylabel("Share of residual variance (%)")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    _style_ax(ax)
    _save(fig, out_path)


def _magic_lines(ax: plt.Axes) -> None:
    for m in (28, 50, 82, 126, 184):
        ax.axvline(m, color=REF_COLOR, linestyle=":", linewidth=0.7, alpha=0.6)
    for m in (28, 50, 82):
        ax.axhline(m, color=REF_COLOR, linestyle=":", linewidth=0.7, alpha=0.6)


def plot_pex_charts(
    panels: list[tuple[str, pd.DataFrame]], measured: pd.DataFrame, *, title: str, out_path: Path
) -> None:
    """(Z, N) charts of p_ex for neutron-rich nuclei, one per panel, measured nuclei in grey."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 5.2 * len(panels)), dpi=200, squeeze=False)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, (name, df) in zip(axes.ravel(), panels):
        ax.scatter(measured["N"], measured["Z"], marker="s", s=3.2, color="#C8C8C8", lw=0)
        sc = ax.scatter(df["N"], df["Z"], c=df["p_ex"], marker="s", s=3.2, lw=0, cmap="viridis", vmin=0, vmax=1)
        _magic_lines(ax)
        ax.set_xlim(0, 270)
        ax.set_ylim(5, 113)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Neutron number N")
        ax.set_ylabel("Proton number Z")
        fig.colorbar(sc, ax=ax, shrink=0.85, label="p_ex = P(S2n > 0)")
        ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out_path)


def plot_dripline_width(drip_df: pd.DataFrame, *, title: str, out_path: Path, window: int = 7) -> None:
    """95% drip-line width vs. Z: theory mean smoothed over Z, individual theories as thin lines."""
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=200)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for preset, color in (("S_aniso", ISO_COLOR), ("A_both", ANISO_COLOR)):
        wide = drip_df[drip_df["preset"] == preset].pivot(index="Z", columns="mass_model", values="last_bound_width95")
        smooth = wide.rolling(window, center=True, min_periods=3).mean()
        ax.plot(smooth.index, smooth, color=color, lw=0.7, alpha=0.35)
        ax.plot(smooth.index, smooth.mean(axis=1), color=color, lw=2.6, label=f"{preset} (theory mean)")
    ax.set_xlabel("Proton number Z")
    ax.set_ylabel("95% drip-line width (neutrons)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=10)
    _style_ax(ax)
    _save(fig, out_path)


def plot_waiting_points(
    s2n_df: pd.DataFrame, measured_s2n: pd.DataFrame, panels: list[tuple[int, int]], *, title: str, out_path: Path
) -> None:
    """S2n across a shell closure per chain: theory-mean curve with mean within-GP 68%/95% bands."""
    fig, axes = _model_grid(len(panels), title, height=3.9)
    for ax, (z, magic) in zip(axes, panels):
        lo, hi = magic - 8, magic + 10
        for preset, color in (("S_aniso", ISO_COLOR), ("A_both", ANISO_COLOR)):
            d = s2n_df[(s2n_df["preset"] == preset) & (s2n_df["Z"] == z) & (s2n_df["N"] % 2 == 0) & s2n_df["N"].between(lo, hi)]
            d = d.sort_values("N")
            for k, a in ((1.96, 0.16), (1.0, 0.22)):
                ax.fill_between(d["N"], d["S2n_pred"] - k * d["sigma_within"], d["S2n_pred"] + k * d["sigma_within"], color=color, alpha=a, lw=0)
            ax.plot(d["N"], d["S2n_pred"], color=color, lw=1.6, label=preset)
        m = measured_s2n[(measured_s2n["Z"] == z) & (measured_s2n["N"] % 2 == 0) & measured_s2n["N"].between(lo, hi)]
        ax.plot(m["N"], m["S2n_exp"], "o", color=REF_COLOR, ms=4, label="AME2020")
        ax.axvline(magic, color=REF_COLOR, linestyle=":", linewidth=1.0)
        ax.set_xlim(lo - 0.5, hi + 0.5)
        ax.set_title(f"Z = {z}, across N = {magic}", fontsize=10.5)
        ax.set_xlabel("Neutron number N")
        ax.set_ylabel("S2n (MeV)")
        _style_ax(ax)
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, out_path)


def plot_catalogue_map(
    cat_df: pd.DataFrame, targets: pd.DataFrame, measured: pd.DataFrame, *, title: str, out_path: Path
) -> None:
    """Prospective catalogue colored by sigma_95(S2n), with the priority targets starred."""
    fig, ax = plt.subplots(figsize=(12.5, 7.4), dpi=200)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    ax.scatter(measured["N"], measured["Z"], marker="s", s=7, color="#D0D0D0", lw=0, label="Measured (AME2020)")
    c = cat_df.dropna(subset=["sigma_S2n_95"])
    norm = plt.matplotlib.colors.LogNorm(vmin=c["sigma_S2n_95"].min(), vmax=c["sigma_S2n_95"].quantile(0.99))
    sc = ax.scatter(c["N"], c["Z"], c=c["sigma_S2n_95"], marker="s", s=7, lw=0, cmap="viridis", norm=norm)
    ax.scatter(targets["N"], targets["Z"], marker="*", s=95, color="#FFC20A", edgecolor="black", lw=0.6, label="Top targets")
    _magic_lines(ax)
    ax.set_xlabel("Neutron number N")
    ax.set_ylabel("Proton number Z")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.colorbar(sc, ax=ax, shrink=0.85, label="σ95(S2n) (MeV)")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out_path)
