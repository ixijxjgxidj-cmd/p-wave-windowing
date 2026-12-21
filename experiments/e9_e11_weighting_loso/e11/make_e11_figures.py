"""Generate publication-grade vector PDF figures (and 180-DPI PNG previews) for Experiment E11."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Publication typography & vector PDF settings
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "grid.color": "#D9D9D6",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.75,
})

# Validated 5-slot ALL-PASS colorblind-safe categorical palette + distinct neutral reference tones
PALETTE = {
    "C40": "#1B5E9E",
    "CZ40": "#C64324",
    "Z40": "#00876A",
    "PhaseNet_static": "#7A4396",
    "PhaseNet_dynamic": "#A66E00",
    "E1": "#3A4654",
    "ITTB": "#4B3F35",
    "ITTB_ACCENT": "#C64324",
    "QC_EXCL": "#495867",
    "NEUTRAL": "#5A5A58",
    "LIGHT_BG": "#F6F5F0",
    "ITTB_BG": "#EFECE6",
}

MARKERS = {
    "C40": "o",
    "CZ40": "s",
    "Z40": "^",
    "PhaseNet_static": "D",
    "PhaseNet_dynamic": "v",
}

LABELS = {
    "C40": "C40 (TCN-C, 40 ep)",
    "CZ40": "CZ40 (TCN-CZ, 40 ep)",
    "Z40": "Z40 (TCN-Z, 40 ep)",
    "PhaseNet_static": "PhaseNet (static)",
    "PhaseNet_dynamic": "PhaseNet (dynamic)",
}

PRI_MODELS_5 = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"]
PRI_MODELS_DENSE = ["C40", "CZ40", "Z40", "PhaseNet_dynamic"]

OUT_DIR = Path("<ESIN_ROOT>/outputs/esin_e9_e11_20261220/11_station_robustness")
PREVIEW_DIR = Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/previews")
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path.name} and preview {png_path.name}")


def make_fig_e11a(inv: pd.DataFrame, lf: pd.DataFrame, ld: pd.DataFrame, lp: pd.DataFrame) -> None:
    """Fig_E11a: 3-panel LOSO stability plot across the 13 excluded stations."""
    surv = inv[inv["in_analysis_panel"]].sort_values("fixed_weight_share", ascending=True).reset_index(drop=True)
    stations = surv["station_id"].tolist()
    wshares = surv.set_index("station_id")["fixed_weight_share"].to_dict()
    y_pos = np.arange(len(stations), dtype=float)
    ittb_idx = stations.index("BR.ITTB")

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 6.9), sharey=True)
    fig.subplots_adjust(wspace=0.10, top=0.83, bottom=0.11)

    panel_specs = [
        (
            axes[0], lf, PRI_MODELS_5,
            "Delta_MAE_s", "boot_Delta_MAE_ci_low_s", "boot_Delta_MAE_ci_high_s",
            "(a) BR Fixed-Grid (11,640 windows)",
            r"$\Delta_{\mathrm{MAE}} = \mathrm{MAE}_B - \mathrm{MAE}_A$ (s)",
            (-0.15, 4.30),
        ),
        (
            axes[1], ld, PRI_MODELS_DENSE,
            "Delta_MAE_s", "boot_Delta_MAE_ci_low_s", "boot_Delta_MAE_ci_high_s",
            "(b) BR Dense-Shift (37,715 windows)",
            r"$\Delta_{\mathrm{MAE}} = \mathrm{MAE}_B - \mathrm{MAE}_A$ (s)",
            (-0.22, 2.38),
        ),
        (
            axes[2], lp, PRI_MODELS_5,
            "Delta_drift_s", "boot_Delta_drift_ci_low_s", "boot_Delta_drift_ci_high_s",
            "(c) BR Overlapping Pairs (5,792 pairs)",
            r"$\Delta_{\mathrm{drift}} = \mathrm{Drift}_B - \mathrm{Drift}_A$ (s)",
            (-0.25, 2.75),
        ),
    ]

    for ax, df, models, d_col, lo_col, hi_col, title, xlabel, xlim in panel_specs:
        ax.axvspan(0.0, xlim[1], color="#EEF4FA", alpha=0.35, zorder=0)
        ax.axhspan(ittb_idx - 0.45, ittb_idx + 0.45, color=PALETTE["ITTB_BG"], alpha=0.95, zorder=1)
        ax.axvline(0.0, color="#333333", linestyle="-", linewidth=0.9, zorder=2)

        full_sub = df[df["subset_type"] == "full"].set_index("model")
        loso_sub = df[df["weighting_mode"] == "recomputed"]
        n_m = len(models)
        offsets = np.linspace(-0.31, 0.31, n_m) if n_m == 5 else np.linspace(-0.27, 0.27, n_m)

        for m, dy in zip(models, offsets):
            col = PALETTE[m]
            f_val = float(full_sub.loc[m, d_col])
            ax.axvline(f_val, color=col, linestyle="--", linewidth=0.85, alpha=0.55, zorder=2)

            msub = loso_sub[loso_sub["model"] == m].set_index("excluded_station").loc[stations]
            x = msub[d_col].to_numpy(float)
            lo = msub[lo_col].to_numpy(float)
            hi = msub[hi_col].to_numpy(float)
            ax.errorbar(
                x, y_pos + dy, xerr=[x - lo, hi - x],
                fmt=MARKERS[m], color=col, markersize=4.1,
                elinewidth=0.92, capsize=1.7, capthick=0.78,
                markeredgecolor="white", markeredgewidth=0.45,
                zorder=4,
            )

        ax.set_title(title, pad=8)
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.65, len(stations) + 0.45)
        ax.grid(axis="x", linestyle=":", zorder=0)
        ax.text(
            0.98, 0.985,
            "Strategy A favored (> 0) | 0/13 sign reversals",
            transform=ax.transAxes,
            ha="right", va="top", fontsize=7.8, color="#1B5E9E",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C5D6E8", alpha=0.95),
            zorder=8,
        )

    # Y-tick labels on left axis
    ylabels = [f"{st} ({wshares[st]*100:.1f}%)" for st in stations]
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ylabels)
    axes[0].set_ylabel("Excluded RSBR Station (full fixed weight share)")
    # Highlight BR.ITTB y-tick label
    axes[0].get_yticklabels()[ittb_idx].set_color(PALETTE["ITTB"])
    axes[0].get_yticklabels()[ittb_idx].set_fontweight("bold")
    axes[0].annotate(
        "BR.ITTB\n(QC anomaly)", xy=(0.08, ittb_idx), xytext=(0.12, ittb_idx),
        va="center", ha="left", fontsize=7.7, fontweight="bold", color=PALETTE["ITTB"],
    )

    model_handles = [
        Line2D([0], [0], marker=MARKERS[m], color=PALETTE[m], linestyle="-", linewidth=1.0,
               markersize=5.4, markeredgecolor="white", markeredgewidth=0.5, label=LABELS[m])
        for m in PRI_MODELS_5
    ]
    ref_handles = [
        Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.0, label="Full-sample point estimate"),
        Patch(facecolor=PALETTE["ITTB_BG"], edgecolor=PALETTE["ITTB"], linewidth=0.7, label="BR.ITTB row"),
    ]
    fig.legend(handles=model_handles, loc="upper center", bbox_to_anchor=(0.5, 0.952), ncol=5, frameon=False)
    fig.legend(handles=ref_handles, loc="upper center", bbox_to_anchor=(0.5, 0.912), ncol=2, frameon=False)
    fig.suptitle(
        "Leave-One-Station-Out (LOSO) Robustness Across Brazil RSBR Panels (Exploratory 95% Crossed Bootstrap CIs)",
        y=0.992, fontsize=11.5, fontweight="bold",
    )
    save_fig(fig, "Fig_E11a_loso_stability_summary")


def make_fig_e11b(inv: pd.DataFrame, ind: pd.DataFrame, lf: pd.DataFrame) -> None:
    """Fig_E11b: 2-panel individual-station descriptive heterogeneity & E1 baseline comparison."""
    surv = inv[inv["in_analysis_panel"]].sort_values("snr_z_db_median", ascending=True).reset_index(drop=True)
    stations = surv["station_id"].tolist()
    snr_map = surv.set_index("station_id")["snr_z_db_median"].to_dict()
    w_map = surv.set_index("station_id")["fixed_weight_share"].to_dict()
    y_pos = np.arange(len(stations), dtype=float)
    ittb_idx = stations.index("BR.ITTB")

    ind_fix = ind[ind["panel"] == "BR_fixed"]
    full_fix = lf[lf["subset_type"] == "full"].set_index("model")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 7.4), sharey=True)
    fig.subplots_adjust(wspace=0.09, top=0.82, bottom=0.13)

    models = PRI_MODELS_5
    offsets = np.linspace(-0.31, 0.31, len(models))

    # Panel (a): Individual-station Delta_MAE with within-station event-level 95% bootstrap CIs
    ax1.axvspan(0.0, 5.15, color="#EEF4FA", alpha=0.35, zorder=0)
    ax1.axhspan(ittb_idx - 0.45, ittb_idx + 0.45, color=PALETTE["ITTB_BG"], alpha=0.95, zorder=1)
    ax1.axvline(0.0, color="#333333", linestyle="-", linewidth=0.9, zorder=2)

    for m, dy in zip(models, offsets):
        col = PALETTE[m]
        ax1.axvline(float(full_fix.loc[m, "Delta_MAE_s"]), color=col, linestyle="--", linewidth=0.8, alpha=0.5, zorder=2)
        sub = ind_fix[ind_fix["model"] == m].set_index("station_id").loc[stations]
        x = sub["Delta_s"].to_numpy(float)
        lo = sub["boot_ci_low_s"].to_numpy(float)
        hi = sub["boot_ci_high_s"].to_numpy(float)
        ax1.errorbar(
            x, y_pos + dy, xerr=[x - lo, hi - x],
            fmt=MARKERS[m], color=col, markersize=4.2,
            elinewidth=0.95, capsize=1.7, capthick=0.78,
            markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        )

    ax1.set_title("(a) Single-Station Fixed-Grid Advantage (B - A)", pad=8)
    ax1.set_xlabel(r"Within-station $\Delta_{\mathrm{MAE}} = \mathrm{MAE}_B - \mathrm{MAE}_A$ (s)")
    ax1.set_xlim(-0.25, 5.15)
    ax1.set_ylim(-0.65, len(stations) - 0.15)
    ax1.grid(axis="x", linestyle=":", zorder=0)
    ax1.text(
        5.00, len(stations) - 0.48,
        "13/13 stations > 0\nfor all 5 priority models",
        ha="right", va="top", fontsize=8.1, color="#1B5E9E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#C5D6E8", alpha=0.94),
    )

    # Panel (b): Individual-station MAE_A (filled) & MAE_B (open) vs E1_fixed_center_15s
    ax2.axhspan(ittb_idx - 0.45, ittb_idx + 0.45, color=PALETTE["ITTB_BG"], alpha=0.95, zorder=1)
    e1_sub = ind_fix[ind_fix["model"] == "E1_fixed_center_15s"].set_index("station_id").loc[stations]
    e1_vals = e1_sub["A_s"].to_numpy(float)
    ax2.axvline(float(full_fix.loc["E1_fixed_center_15s", "MAE_A_s"]), color=PALETTE["E1"],
                linestyle="--", linewidth=1.35, zorder=2, label="E1 fixed center (15.0 s)")
    ax2.scatter(e1_vals, y_pos, marker="|", s=145, linewidths=1.8, color=PALETTE["E1"], zorder=3)

    for m, dy in zip(models, offsets):
        col = PALETTE[m]
        sub = ind_fix[ind_fix["model"] == m].set_index("station_id").loc[stations]
        xa = sub["A_s"].to_numpy(float)
        xb = sub["B_s"].to_numpy(float)
        for yi, a_v, b_v in zip(y_pos + dy, xa, xb):
            ax2.plot([a_v, b_v], [yi, yi], color=col, linewidth=1.0, alpha=0.75, zorder=3)
        ax2.scatter(xa, y_pos + dy, marker=MARKERS[m], s=25, color=col, edgecolor="white", linewidth=0.4, zorder=5)
        ax2.scatter(xb, y_pos + dy, marker=MARKERS[m], s=25, facecolor="white", edgecolor=col, linewidth=1.0, zorder=5)

    ax2.set_title("(b) Single-Station MAE: Strategy A vs B & E1 Baseline", pad=8)
    ax2.set_xlabel("Within-station weighted MAE (s)")
    ax2.set_xlim(3.4, 13.0)
    ax2.grid(axis="x", linestyle=":", zorder=0)
    ax2.annotate(
        "E1 fixed 15 s (~7.43 s)", xy=(7.434, len(stations) - 0.35), xytext=(8.85, len(stations) - 0.40),
        va="center", ha="left", fontsize=8.0, fontweight="bold", color=PALETTE["E1"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["E1"], lw=0.95),
    )

    # Y-axis labels sorted by SNR (low at bottom -> high at top)
    ylabels = [f"{st}  ({w_map[st]*100:.1f}%, {snr_map[st]:.1f} dB)" for st in stations]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels)
    ax1.set_ylabel("RSBR Station sorted by median Z-SNR (weight share, SNR)")
    ax1.get_yticklabels()[ittb_idx].set_color(PALETTE["ITTB"])
    ax1.get_yticklabels()[ittb_idx].set_fontweight("bold")

    model_handles = [
        Line2D([0], [0], marker=MARKERS[m], color=PALETTE[m], linestyle="-", linewidth=1.1,
               markersize=5.4, markeredgecolor="white", markeredgewidth=0.4, label=LABELS[m])
        for m in models
    ]
    ref_handles = [
        Line2D([0], [0], marker="o", color="#333333", linestyle="None", markersize=5.4, label="Filled = Strategy A"),
        Line2D([0], [0], marker="o", markerfacecolor="white", markeredgecolor="#333333", linestyle="None", markersize=5.4, label="Open = Strategy B"),
        Line2D([0], [0], color=PALETTE["E1"], linestyle="--", linewidth=1.35, label="E1 constant 15.0 s baseline"),
    ]
    fig.legend(handles=model_handles, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=5, frameon=False)
    fig.legend(handles=ref_handles, loc="upper center", bbox_to_anchor=(0.5, 0.908), ncol=3, frameon=False)
    fig.suptitle(
        "Individual-Station Descriptive Performance & Heterogeneity (Within-Station Event-Equal Weights)",
        y=0.990, fontsize=11.5, fontweight="bold",
    )
    fig.text(
        0.5, 0.015,
        "Error bars in (a) show exploratory 95% descriptive within-station event-level bootstrap CIs (10,000 draws; BR fixed-grid panel). Vertical ticks (|) in (b) show per-station E1 constant-15.0 s MAE.",
        ha="center", va="bottom", fontsize=8.1, color=PALETTE["NEUTRAL"],
    )
    save_fig(fig, "Fig_E11b_individual_station_heterogeneity")


def make_fig_e11c(inf: pd.DataFrame, lf: pd.DataFrame, ld: pd.DataFrame) -> None:
    """Fig_E11c: 2-panel station Influence_s lollipop chart & LOSO p* vs W_T stability."""
    inf_fix = inf[(inf["panel"] == "BR_fixed") & (inf["model"].isin(PRI_MODELS_5))]
    st_order = (
        inf_fix.groupby("excluded_station")["Influence_recomputed_s"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    y_pos = np.arange(len(st_order), dtype=float)
    ittb_idx = st_order.index("BR.ITTB")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.9), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(wspace=0.32, top=0.82, bottom=0.14)

    # Panel (a): Lollipop chart of Influence_s = Delta_full - Delta^(-s) on BR_fixed
    ax1.axhspan(ittb_idx - 0.44, ittb_idx + 0.44, color=PALETTE["ITTB_BG"], alpha=0.95, zorder=1)
    ax1.axvline(0.0, color="#333333", linestyle="-", linewidth=0.9, zorder=2)

    models = PRI_MODELS_5
    offsets = np.linspace(-0.30, 0.30, len(models))

    for m, dy in zip(models, offsets):
        col = PALETTE[m]
        sub = inf_fix[inf_fix["model"] == m].set_index("excluded_station").loc[st_order]
        vals = sub["Influence_recomputed_s"].to_numpy(float)
        for yi, v in zip(y_pos + dy, vals):
            ax1.plot([0.0, v], [yi, yi], color=col, linewidth=1.05, alpha=0.8, zorder=3)
        ax1.scatter(vals, y_pos + dy, marker=MARKERS[m], s=25, color=col, edgecolor="white", linewidth=0.45, zorder=4)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(st_order)
    ax1.get_yticklabels()[ittb_idx].set_color(PALETTE["ITTB"])
    ax1.get_yticklabels()[ittb_idx].set_fontweight("bold")
    ax1.set_xlim(-0.35, 0.24)
    ax1.set_ylim(-0.65, len(st_order) - 0.35)
    ax1.set_xlabel(r"Station influence $\Delta_{\mathrm{full}} - \Delta^{(-s)}$ (s)")
    ax1.set_ylabel("Excluded RSBR Station (sorted by mean influence)")
    ax1.set_title("(a) BR Fixed-Grid Station Influence Ranking", pad=8)
    ax1.grid(axis="x", linestyle=":", zorder=0)
    ax1.text(-0.335, 11.75, "← Removing station\nincreases Δ\n(station damps A-adv.)", fontsize=7.9, color="#444444", va="top", ha="left")
    ax1.text(0.225, 0.55, "Removing station →\nreduces Δ\n(station amplifies A-adv.)", fontsize=7.9, color="#444444", va="bottom", ha="right")

    # Panel (b): LOSO stability of unified p* vs empirical W_T^(-s) across BR_fixed & BR_dense
    groups = [
        ("BR_fixed", "C40", lf, "Fixed: C40"),
        ("BR_fixed", "CZ40", lf, "Fixed: CZ40"),
        ("BR_fixed", "Z40", lf, "Fixed: Z40"),
        ("BR_fixed", "PhaseNet_static", lf, "Fixed: PhaseNet (stat)"),
        ("BR_fixed", "PhaseNet_dynamic", lf, "Fixed: PhaseNet (dyn)"),
        ("BR_dense", "C40", ld, "Dense: C40"),
        ("BR_dense", "CZ40", ld, "Dense: CZ40"),
        ("BR_dense", "Z40", ld, "Dense: Z40"),
        ("BR_dense", "PhaseNet_dynamic", ld, "Dense: PhaseNet (dyn)"),
    ]
    y_g = np.arange(len(groups))[::-1].astype(float)

    # Shaded empirical W_T bands for Fixed (~0.0978) and Dense (~0.3156)
    # y ranges [-0.6, 8.6] (span 9.2); separator at y = 3.5 -> axis fraction (3.5 - (-0.6)) / 9.2 = 0.4457
    wt_fix_vals = lf[lf["weighting_mode"] == "recomputed"]["W_T"].dropna().unique()
    wt_den_vals = ld[ld["weighting_mode"] == "recomputed"]["W_T"].dropna().unique()
    ax2.axvspan(wt_fix_vals.min(), wt_fix_vals.max(), ymin=0.465, ymax=0.98, color=PALETTE["E1"], alpha=0.22, zorder=1)
    ax2.axvline(float(lf[lf["subset_type"] == "full"]["W_T"].iloc[0]), ymin=0.465, ymax=0.98,
                color=PALETTE["E1"], linestyle="-", linewidth=1.6, zorder=2)
    ax2.axvspan(wt_den_vals.min(), wt_den_vals.max(), ymin=0.02, ymax=0.425, color=PALETTE["E1"], alpha=0.22, zorder=1)
    ax2.axvline(float(ld[ld["subset_type"] == "full"]["W_T"].iloc[0]), ymin=0.02, ymax=0.425,
                color=PALETTE["E1"], linestyle="-", linewidth=1.6, zorder=2)
    ax2.axhline(3.5, color="#BBBBBB", linestyle="--", linewidth=0.8, zorder=1)

    for yi, (pnl, m, df, lbl) in zip(y_g, groups):
        col = PALETTE[m]
        full_r = df[(df["subset_type"] == "full") & (df["model"] == m)].iloc[0]
        sub = df[(df["weighting_mode"] == "recomputed") & (df["model"] == m)]
        p_vals = sub["p_star"].to_numpy(float)
        ittb_p = float(sub.loc[sub["excluded_station"] == "BR.ITTB", "p_star"].iloc[0])

        # Crossed bootstrap 95% CI on full p*
        f_p = float(full_r["p_star"])
        lo_p = float(full_r["boot_p_star_ci_low"])
        hi_p = float(full_r["boot_p_star_ci_high"])
        ax2.plot([lo_p, hi_p], [yi, yi], color=col, linewidth=2.0, alpha=0.35, zorder=2)

        # LOSO min-max bracket + individual 13 LOSO dots
        ax2.plot([p_vals.min(), p_vals.max()], [yi, yi], color=col, linewidth=1.8, zorder=3)
        rng_y = yi + np.linspace(-0.14, 0.14, len(p_vals))
        ax2.scatter(np.sort(p_vals), rng_y, s=15, color=col, alpha=0.75, zorder=4)
        ax2.scatter([f_p], [yi], marker=MARKERS[m], s=50, facecolor="white", edgecolor=col, linewidth=1.4, zorder=6)
        ax2.scatter([ittb_p], [yi], marker="*", s=68, color="#2E3440", edgecolor="white", linewidth=0.45, zorder=7)

    ax2.set_yticks(y_g)
    ax2.set_yticklabels([g[3] for g in groups])
    ax2.set_xlim(0.05, 0.71)
    ax2.set_ylim(-0.6, len(groups) - 0.4)
    ax2.set_xlabel(r"Trailing-segment weight share ($W_T^{(-s)}$ vs transition threshold $p^{*(-s)}$)")
    ax2.set_title("(b) LOSO Stability of Transition Threshold $p^*$ vs Empirical $W_T$", pad=8)
    ax2.grid(axis="x", linestyle=":", zorder=0)

    ax2.text(
        0.112, 8.25,
        f"Fixed empirical $W_T$\n({wt_fix_vals.min():.4f}–{wt_fix_vals.max():.4f})",
        fontsize=8.0, color=PALETTE["E1"], fontweight="bold", va="top",
    )
    ax2.text(
        0.302, 0.15,
        f"Dense empirical $W_T$\n({wt_den_vals.min():.4f}–{wt_den_vals.max():.4f})",
        fontsize=8.0, color=PALETTE["E1"], fontweight="bold", ha="right", va="bottom",
    )

    model_handles = [
        Line2D([0], [0], marker=MARKERS[m], color=PALETTE[m], linestyle="-", linewidth=1.1,
               markersize=5.4, markeredgecolor="white", markeredgewidth=0.4, label=LABELS[m])
        for m in models
    ]
    ref_handles = [
        Line2D([0], [0], marker="o", markerfacecolor="white", markeredgecolor="#333333", linestyle="None", markersize=5.8, label="Full-sample $p^*$"),
        Line2D([0], [0], color="#666666", linewidth=2.4, alpha=0.38, label="Exploratory 95% crossed boot CI"),
        Line2D([0], [0], marker="*", color="#2E3440", markeredgecolor="white", linestyle="None", markersize=8.2, label="Omit BR.ITTB"),
        Line2D([0], [0], color=PALETTE["E1"], linewidth=1.8, label="Empirical $W_T^{(-s)}$"),
    ]
    fig.legend(handles=model_handles, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=5, frameon=False)
    fig.legend(handles=ref_handles, loc="upper center", bbox_to_anchor=(0.5, 0.908), ncol=4, frameon=False)
    fig.suptitle(
        "Station Influence Decomposition & Ranking-Transition Threshold Stability Across 13 LOSO Subsets",
        y=0.990, fontsize=11.5, fontweight="bold",
    )
    fig.text(
        0.5, 0.015,
        "Shaded bands in (b) show exploratory 95% descriptive crossed event-by-station bootstrap CIs on full-sample transition threshold p*; solid brackets and dots span all 13 recomputed LOSO subsets.",
        ha="center", va="bottom", fontsize=8.1, color=PALETTE["NEUTRAL"],
    )
    save_fig(fig, "Fig_E11c_station_influence_and_transition")


def make_fig_e11d(inv: pd.DataFrame, ittb_diag: pd.DataFrame) -> None:
    """Fig_E11d: 3-panel dedicated BR.ITTB diagnostic figure."""
    surv = inv[inv["in_analysis_panel"]].copy()
    surv_sorted = surv.sort_values(["elig_exclusion_rate", "record_qc_fail_rate"], ascending=True).reset_index(drop=True)
    stations = surv_sorted["station_id"].tolist()
    y_pos = np.arange(len(stations), dtype=float)
    ittb_idx = stations.index("BR.ITTB")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.4, 6.0), gridspec_kw={"width_ratios": [1.02, 1.08, 1.12]})
    fig.subplots_adjust(wspace=0.36, top=0.83, bottom=0.13)

    # Panel (a): Record QC fail rate & Fixed window exclusion rate across 13 surviving stations
    h = 0.36
    rec_fail_pct = surv_sorted["record_qc_fail_rate"].to_numpy(float) * 100.0
    win_excl_pct = surv_sorted["elig_exclusion_rate"].to_numpy(float) * 100.0
    ax1.axhspan(ittb_idx - 0.46, ittb_idx + 0.46, color=PALETTE["ITTB_BG"], alpha=0.95, zorder=1)
    ax1.barh(y_pos + h / 2, rec_fail_pct, height=h, color=PALETTE["ITTB_ACCENT"], alpha=0.88, label="Record QC fail (%)", zorder=3)
    ax1.barh(y_pos - h / 2, win_excl_pct, height=h, color=PALETTE["QC_EXCL"], alpha=0.92, label="Fixed-window excluded (%)", zorder=3)

    ax1.text(rec_fail_pct[ittb_idx] + 1.2, ittb_idx + h / 2, "38.5% (84/218; zero-var)", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["ITTB_ACCENT"])
    ax1.text(win_excl_pct[ittb_idx] + 1.2, ittb_idx - h / 2, "37.7% (101/268; others 0%)", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["QC_EXCL"])

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stations)
    ax1.get_yticklabels()[ittb_idx].set_color(PALETTE["ITTB"])
    ax1.get_yticklabels()[ittb_idx].set_fontweight("bold")
    ax1.set_xlim(0, 98)
    ax1.set_xlabel("Exclusion rate (%)")
    ax1.set_title("(a) QC & Eligibility Exclusion Rates", pad=8)
    ax1.grid(axis="x", linestyle=":", zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.9)
    ax1.text(
        95, 2.05,
        "Note: BR.SGC2 failed 100%\n(227/227 raw records;\n0 surviving windows)",
        ha="right", va="bottom", fontsize=7.6, color="#555555",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7F7F5", edgecolor="#CCCCCC"),
    )

    # Panel (b): Physical profile — Distance (km) vs Vertical SNR (dB), median +/- half-IQR across 13 stations
    oth = surv[surv["station_id"] != "BR.ITTB"]
    ittb_r = surv[surv["station_id"] == "BR.ITTB"].iloc[0]

    ax2.errorbar(
        oth["distance_km_median"], oth["snr_z_db_median"],
        xerr=oth["distance_km_iqr"] / 2.0, yerr=oth["snr_z_db_iqr"] / 2.0,
        fmt="o", color="#1B5E9E", ecolor="#9AB6D3", elinewidth=0.9, capsize=2.0,
        markersize=5.5, markeredgecolor="white", markeredgewidth=0.5,
        label="Other 12 stations (median ± IQR/2)", zorder=3,
    )
    ax2.errorbar(
        [ittb_r["distance_km_median"]], [ittb_r["snr_z_db_median"]],
        xerr=[ittb_r["distance_km_iqr"] / 2.0], yerr=[ittb_r["snr_z_db_iqr"] / 2.0],
        fmt="*", color=PALETTE["ITTB_ACCENT"], ecolor=PALETTE["ITTB_ACCENT"], elinewidth=1.4, capsize=3.0,
        markersize=12.0, markeredgecolor="#222222", markeredgewidth=0.6,
        label="BR.ITTB retained (n=167)", zorder=6,
    )

    # Selective non-overlapping direct labels placed in verified open pockets with subtle white halo
    annot_specs = {
        "BR.SNDB": ((10, 10), "left", "bottom"),
        "BR.MAL2": ((12, 8), "left", "bottom"),
        "BR.GUAJ": ((-10, -14), "right", "top"),
        "BR.SMTB": ((14, 6), "left", "bottom"),
        "BR.ARAG": ((-12, -16), "right", "top"),
        "BR.CZSB": ((-12, 8), "right", "bottom"),
    }
    for _, r in oth.iterrows():
        st = r["station_id"]
        if st in annot_specs:
            (dx, dy), ha, va = annot_specs[st]
            ax2.annotate(
                st.replace("BR.", ""),
                xy=(r["distance_km_median"], r["snr_z_db_median"]),
                xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=7.8, color="#1F3B5C", fontweight="normal",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
                zorder=7,
            )
    ax2.annotate(
        f"BR.ITTB\nSNR={ittb_r['snr_z_db_median']:.2f} dB (lowest)\nCentroid={ittb_r['spectral_centroid_hz_median']:.1f} Hz",
        xy=(ittb_r["distance_km_median"], ittb_r["snr_z_db_median"]),
        xytext=(2190, -3.35),
        ha="left", va="bottom",
        fontsize=7.7, fontweight="bold", color="#8F2A14",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDF1EE", edgecolor=PALETTE["ITTB_ACCENT"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["ITTB_ACCENT"], lw=1.0, connectionstyle="arc3,rad=0.22"),
        zorder=8,
    )

    ax2.set_xlabel("Epicentral distance (km, median ± IQR/2)")
    ax2.set_ylabel("Vertical Z-component SNR (dB, median ± IQR/2)")
    ax2.set_title("(b) Physical SNR & Distance Profile", pad=8)
    ax2.set_xlim(950, 3250)
    ax2.set_ylim(-3.6, 11.2)
    ax2.grid(True, linestyle=":", zorder=0)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.9)

    # Panel (c): Impact of dropping remaining BR.ITTB windows across fixed/dense/pairs & p*
    drop = ittb_diag[ittb_diag["diagnostic_section"] == "drop_ittb_impact"]
    items = [
        ("BR_fixed", "C40", "Delta_MAE_s", "Fixed Δ: C40", PALETTE["C40"]),
        ("BR_fixed", "CZ40", "Delta_MAE_s", "Fixed Δ: CZ40", PALETTE["CZ40"]),
        ("BR_fixed", "Z40", "Delta_MAE_s", "Fixed Δ: Z40", PALETTE["Z40"]),
        ("BR_fixed", "PhaseNet_static", "Delta_MAE_s", "Fixed Δ: PhaseNet (stat)", PALETTE["PhaseNet_static"]),
        ("BR_fixed", "PhaseNet_dynamic", "Delta_MAE_s", "Fixed Δ: PhaseNet (dyn)", PALETTE["PhaseNet_dynamic"]),
        ("BR_dense", "C40", "Delta_MAE_s", "Dense Δ: C40", PALETTE["C40"]),
        ("BR_dense", "CZ40", "Delta_MAE_s", "Dense Δ: CZ40", PALETTE["CZ40"]),
        ("BR_dense", "Z40", "Delta_MAE_s", "Dense Δ: Z40", PALETTE["Z40"]),
        ("BR_dense", "PhaseNet_dynamic", "Delta_MAE_s", "Dense Δ: PhaseNet (dyn)", PALETTE["PhaseNet_dynamic"]),
        ("BR_pairs", "C40", "Delta_drift_s", "Pairs Δ: C40", PALETTE["C40"]),
        ("BR_pairs", "CZ40", "Delta_drift_s", "Pairs Δ: CZ40", PALETTE["CZ40"]),
        ("BR_pairs", "Z40", "Delta_drift_s", "Pairs Δ: Z40", PALETTE["Z40"]),
        ("BR_pairs", "PhaseNet_static", "Delta_drift_s", "Pairs Δ: PhaseNet (stat)", PALETTE["PhaseNet_static"]),
        ("BR_pairs", "PhaseNet_dynamic", "Delta_drift_s", "Pairs Δ: PhaseNet (dyn)", PALETTE["PhaseNet_dynamic"]),
    ]
    y3 = np.arange(len(items))[::-1].astype(float)
    deltas = []
    colors3 = []
    labels3 = []
    for pnl, mdl, mname, lbl, col in items:
        r = drop[(drop["panel"] == pnl) & (drop["model"] == mdl) & (drop["metric_name"] == mname)].iloc[0]
        deltas.append(float(r["delta_value"]) * 1000.0)  # ms for crisp readability!
        colors3.append(col)
        labels3.append(lbl)

    ax3.axvline(0.0, color="#333333", linestyle="-", linewidth=0.9, zorder=2)
    ax3.barh(y3, deltas, height=0.64, color=colors3, alpha=0.88, zorder=3)
    for yi, dv in zip(y3, deltas):
        if dv < 0:
            ax3.text(dv - 1.5, yi, f"{dv:+.1f}", va="center", ha="right", fontsize=7.4, color="#222222")
        else:
            ax3.text(dv + 1.5, yi, f"{dv:+.1f}", va="center", ha="left", fontsize=7.4, color="#222222")

    ax3.axhline(8.5, color="#CCCCCC", linestyle="--", linewidth=0.7)
    ax3.axhline(4.5, color="#CCCCCC", linestyle="--", linewidth=0.7)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(labels3, fontsize=8.2)
    ax3.set_xlim(-67, 24)
    ax3.set_xlabel(r"Shift $\Delta^{(-\mathrm{ITTB})} - \Delta_{\mathrm{full}}$ (ms)")
    ax3.set_title("(c) Impact of Dropping BR.ITTB (1.01% Weight)", pad=8)
    ax3.grid(axis="x", linestyle=":", zorder=0)
    drop_pri = drop[drop["model"].isin(PRI_MODELS_5)]
    max_fix_ms = drop_pri[(drop_pri["panel"] == "BR_fixed") & (drop_pri["metric_name"] == "Delta_MAE_s")]["delta_value"].abs().max() * 1000.0
    max_den_ms = drop_pri[(drop_pri["panel"] == "BR_dense") & (drop_pri["metric_name"] == "Delta_MAE_s")]["delta_value"].abs().max() * 1000.0
    max_prs_ms = drop_pri[(drop_pri["panel"] == "BR_pairs") & (drop_pri["metric_name"] == "Delta_drift_s")]["delta_value"].abs().max() * 1000.0
    max_pstar = drop[drop["metric_name"] == "p_star"]["delta_value"].abs().max()
    ax3.text(
        -64.5, 9.0,
        f"Max |shift| (5 priority):\n• Fixed Δ: {max_fix_ms:.1f} ms\n• Dense Δ: {max_den_ms:.1f} ms\n• Pairs Δ: {max_prs_ms:.1f} ms\n• All p*: {max_pstar:.5f}",
        ha="left", va="bottom", fontsize=7.4, color="#333333",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F7F7F5", edgecolor="#CCCCCC"),
    )

    fig.suptitle(
        "Dedicated BR.ITTB Station Diagnostic: Zero-Variance QC Anomaly, Physical Profile, and Negligible Global Impact",
        y=0.965, fontsize=11.5, fontweight="bold",
    )
    save_fig(fig, "Fig_E11d_ittb_diagnostic")


def main() -> None:
    inv = pd.read_csv(OUT_DIR / "E11_br_station_inventory.csv")
    lf = pd.read_csv(OUT_DIR / "E11_loso_fixed_grid.csv")
    ld = pd.read_csv(OUT_DIR / "E11_loso_dense_shift.csv")
    lp = pd.read_csv(OUT_DIR / "E11_loso_overlapping_pairs.csv")
    ind = pd.read_csv(OUT_DIR / "E11_individual_station_performance.csv")
    inf = pd.read_csv(OUT_DIR / "E11_station_influence_ranking.csv")
    ittb_diag = pd.read_csv(OUT_DIR / "E11_ittb_diagnostic.csv")

    make_fig_e11a(inv, lf, ld, lp)
    make_fig_e11b(inv, ind, lf)
    make_fig_e11c(inf, lf, ld)
    make_fig_e11d(inv, ittb_diag)


if __name__ == "__main__":
    main()
