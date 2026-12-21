"""Publication-grade figure generator for Experiment E10 (Matched Interior-Window Evaluation).

Reads the computed CSV deliverables in <ESIN_ROOT>/outputs/esin_e9_e11_20261220/10_matched_interior_evaluation/
and saves:
  - Vector PDFs (pdf.fonttype=42) in the output directory
  - 180-DPI PNG previews in <ESIN_ROOT>/work/esin_e9_e11_20261220/previews/

Follows dataviz skill rules: validated colorblind-safe palette, no dual y-axes,
neutral dark ink text, crisp thin marks, despined top/right axes, clean legends,
selective non-overlapping direct labels.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter

OUT_DIR = Path("<ESIN_ROOT>/outputs/esin_e9_e11_20261220/10_matched_interior_evaluation")
PREVIEW_DIR = Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/previews")
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

PRIORITY_MODELS = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"]
DISPLAY_NAMES = {
    "C40": "C40 (TCN)",
    "CZ40": "CZ40 (TCN)",
    "Z40": "Z40 (TCN)",
    "PhaseNet_static": "PhaseNet (static)",
    "PhaseNet_dynamic": "PhaseNet (dynamic)",
}
SHORT_Y_NAMES = {
    "C40": "C40\n(TCN)",
    "CZ40": "CZ40\n(TCN)",
    "Z40": "Z40\n(TCN)",
    "PhaseNet_static": "PhaseNet\n(static)",
    "PhaseNet_dynamic": "PhaseNet\n(dynamic)",
}
COLORS = {
    "C40": "#1B5E9E",
    "CZ40": "#C64324",
    "Z40": "#00876A",
    "PhaseNet_static": "#7A4396",
    "PhaseNet_dynamic": "#A66E00",
    "Highlight": "#A66E00",
}
MARKERS = {
    "C40": "o",
    "CZ40": "s",
    "Z40": "^",
    "PhaseNet_static": "D",
    "PhaseNet_dynamic": "v",
}

INK_PRIMARY = "#1C1D20"
INK_SECONDARY = "#4A4E57"
INK_MUTED = "#6E737D"
GRID_COLOR = "#E4E6EA"
ZERO_COLOR = "#3A3D45"
BAND_COLOR = "#F7F8FA"
LINZONE_COLOR = "#EEF3F8"

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#B8BDC7",
    "axes.linewidth": 0.8,
    "xtick.color": INK_PRIMARY,
    "ytick.color": INK_PRIMARY,
    "text.color": INK_PRIMARY,
    "legend.frameon": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


def style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8BDC7")
    ax.spines["bottom"].set_color("#B8BDC7")
    ax.tick_params(length=3.5, width=0.8, color="#8A909B")
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.7, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def save_both(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(png_path, format="png", dpi=180, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def make_fig_e10a(df_sum: pd.DataFrame) -> None:
    """Fig E10a: (a) Delta_MAE across subsets/rules; (b) rule-contrast I_rule across subsets + standardization.

    Uses a clearly annotated symlog x-axis (linear within +-0.2 s, log beyond) so both small
    interior contrasts (+0.03 to +0.08 s) and large edge contrasts (-0.5 to -5.5 s) are
    simultaneously legible without compression.
    """
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14.0, 7.1),
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.36},
    )

    linthresh = 0.20
    linscale = 1.35

    panel_a_specs = [
        ("R-all\n(N=7,979)", "all", "R"),
        ("E-all\n(N=7,979)", "all", "E"),
        ("R-matched\n(N=6,451)", "interior", "R"),
        ("E-interior\n(N=6,451)", "interior", "E"),
        ("R-edge-matched\n(N=1,528)", "edge", "R"),
        ("E-edge\n(N=1,528)", "edge", "E"),
        ("E-leading\n(N=735)", "leading", "E"),
        ("E-trailing\n(N=793)", "trailing", "E"),
    ]
    n_a = len(panel_a_specs)
    y_a = np.arange(n_a)[::-1].astype(float)
    offsets = np.linspace(0.28, -0.28, len(PRIORITY_MODELS))

    ax_a.axvspan(-linthresh, linthresh, color=LINZONE_COLOR, alpha=0.55, zorder=0)
    for i in range(n_a):
        if i % 2 == 1:
            ax_a.axhspan(y_a[i] - 0.45, y_a[i] + 0.45, color=BAND_COLOR, alpha=0.65, zorder=0)
    for sep_y in [5.5, 3.5, 1.5]:
        ax_a.axhline(sep_y, color="#D4D8E0", linewidth=0.75, linestyle=":", zorder=1)
    ax_a.axvline(0.0, color=ZERO_COLOR, linewidth=1.05, linestyle="--", zorder=2)

    for m_idx, m in enumerate(PRIORITY_MODELS):
        xs, xlo, xhi, ys = [], [], [], []
        for r_idx, (_, layer_key, rule) in enumerate(panel_a_specs):
            row = df_sum[(df_sum["model"] == m) & (df_sum["layer_subset"] == layer_key)].iloc[0]
            val = float(row[f"Delta_{rule}_s"])
            lo = float(row[f"Delta_{rule}_ci_low_s"])
            hi = float(row[f"Delta_{rule}_ci_high_s"])
            xs.append(val)
            xlo.append(val - lo)
            xhi.append(hi - val)
            ys.append(y_a[r_idx] + offsets[m_idx])
        ax_a.errorbar(
            xs, ys, xerr=[xlo, xhi],
            fmt=MARKERS[m], color=COLORS[m], ecolor=COLORS[m],
            markersize=5.0, markeredgecolor="#FFFFFF", markeredgewidth=0.65,
            elinewidth=1.18, capsize=2.0, capthick=0.95, zorder=3 + m_idx,
            label=DISPLAY_NAMES[m],
        )

    ax_a.set_xscale("symlog", linthresh=linthresh, linscale=linscale, base=10)
    ticks_a = [-6.0, -3.0, -1.0, -0.2, -0.1, 0.0, 0.1, 0.2, 0.5]
    ax_a.xaxis.set_major_locator(FixedLocator(ticks_a))
    ax_a.xaxis.set_major_formatter(FixedFormatter(["-6", "-3", "-1", "-0.2", "-0.1", "0", "+0.1", "+0.2", "+0.5"]))
    ax_a.xaxis.set_minor_locator(FixedLocator([]))
    ax_a.set_xlim(-7.2, 0.65)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([s[0] for s in panel_a_specs], fontsize=8.8)
    ax_a.set_ylim(-0.65, n_a + 0.08)
    ax_a.set_xlabel(r"$\Delta_{\mathrm{MAE}} = \mathrm{MAE}_B - \mathrm{MAE}_A$ (s; linear within $\pm 0.2$ s)", labelpad=6)
    ax_a.set_title("(a) Strategy B minus A across matched subsets & rules", loc="left", pad=12)
    style_axis(ax_a, grid_axis="x")

    ax_a.text(0.02, 0.975, "← Favors Strategy B", transform=ax_a.transAxes, ha="left", va="top", fontsize=8.0, color=INK_SECONDARY)
    ax_a.text(0.98, 0.975, "Favors Strategy A →", transform=ax_a.transAxes, ha="right", va="top", fontsize=8.0, color=INK_SECONDARY)

    # Panel (b): 6 contrasts I_rule = Delta_E - Delta_R
    panel_b_specs = [
        ("All records\n(N=7,979)", "all"),
        ("Interior raw\n(N=6,451)", "interior"),
        ("Std. Uniform\n(12 bins)", "standardized_uniform_12bin"),
        ("Std. Avg Emp.\n(12 bins)", "standardized_avg_12bin"),
        ("Leading edge\n(N=735)", "leading"),
        ("Trailing edge\n(N=793)", "trailing"),
    ]
    n_b = len(panel_b_specs)
    y_b = np.arange(n_b)[::-1].astype(float)

    ax_b.axvspan(-linthresh, linthresh, color=LINZONE_COLOR, alpha=0.55, zorder=0)
    for i in range(n_b):
        if i % 2 == 1:
            ax_b.axhspan(y_b[i] - 0.45, y_b[i] + 0.45, color=BAND_COLOR, alpha=0.65, zorder=0)
    for sep_y in [4.5, 1.5]:
        ax_b.axhline(sep_y, color="#D4D8E0", linewidth=0.75, linestyle=":", zorder=1)
    ax_b.axvline(0.0, color=ZERO_COLOR, linewidth=1.05, linestyle="--", zorder=2)

    for m_idx, m in enumerate(PRIORITY_MODELS):
        xs, xlo, xhi, ys = [], [], [], []
        for r_idx, (_, layer_key) in enumerate(panel_b_specs):
            row = df_sum[(df_sum["model"] == m) & (df_sum["layer_subset"] == layer_key)].iloc[0]
            val = float(row["I_rule_s"])
            lo = float(row["I_rule_ci_low_s"])
            hi = float(row["I_rule_ci_high_s"])
            xs.append(val)
            xlo.append(val - lo)
            xhi.append(hi - val)
            ys.append(y_b[r_idx] + offsets[m_idx])
        ax_b.errorbar(
            xs, ys, xerr=[xlo, xhi],
            fmt=MARKERS[m], color=COLORS[m], ecolor=COLORS[m],
            markersize=5.0, markeredgecolor="#FFFFFF", markeredgewidth=0.65,
            elinewidth=1.18, capsize=2.0, capthick=0.95, zorder=3 + m_idx,
        )

    ax_b.set_xscale("symlog", linthresh=linthresh, linscale=linscale, base=10)
    ticks_b = [-6.0, -3.0, -1.0, -0.2, -0.1, 0.0, 0.1, 0.2]
    ax_b.xaxis.set_major_locator(FixedLocator(ticks_b))
    ax_b.xaxis.set_major_formatter(FixedFormatter(["-6", "-3", "-1", "-0.2", "-0.1", "0", "+0.1", "+0.2"]))
    ax_b.xaxis.set_minor_locator(FixedLocator([]))
    ax_b.set_xlim(-7.2, 0.26)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([s[0] for s in panel_b_specs], fontsize=8.8)
    ax_b.set_ylim(-0.65, n_b + 0.02)
    ax_b.set_xlabel(r"Evaluation-rule contrast $I_{\mathrm{rule}} = \Delta_E - \Delta_R$ (s; linear within $\pm 0.2$ s)", labelpad=6)
    ax_b.set_title("(b) Rule contrast (Expanded minus Restricted)", loc="left", pad=12)
    style_axis(ax_b, grid_axis="x")

    ax_b.text(0.02, 0.975, "← Expanded shifts toward B", transform=ax_b.transAxes, ha="left", va="top", fontsize=8.0, color=INK_SECONDARY)
    ax_b.text(0.98, 0.975, "Toward A →", transform=ax_b.transAxes, ha="right", va="top", fontsize=8.0, color=INK_SECONDARY)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015),
        ncol=5, frameon=False, fontsize=9.0, handletextpad=0.45, columnspacing=1.35,
    )
    fig.text(
        0.5, -0.025,
        "Shaded band marks the linear zoom zone [-0.2, +0.2] s (symlog beyond). Error bars show exploratory 95% descriptive crossed event-by-station bootstrap intervals (10,000 shared EXP-115 CRLBD draws; pooled 3 seeds).",
        ha="center", va="top", fontsize=8.1, color=INK_MUTED,
    )
    save_both(fig, "Fig_E10a_matched_interior_vs_edge")


def make_fig_e10b(df_bins: pd.DataFrame, df_sum: pd.DataFrame) -> None:
    """Fig E10b: (a) 12-bin p_rel weight distribution; (b) CZ40 bin-wise Delta_k + (c) raw vs standardized I_interior."""
    fig = plt.figure(figsize=(14.4, 5.8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.15, 1.02], wspace=0.36)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[0, 2])

    # Panel (a): 12-bin weight distribution
    b_cz = df_bins[df_bins["model"] == "CZ40"].sort_values("bin_idx").reset_index(drop=True)
    x = np.arange(12)
    width = 0.36
    wR_pct = b_cz["W_R_k"].to_numpy() * 100.0
    wE_pct = b_cz["W_E_k"].to_numpy() * 100.0
    unif_pct = 100.0 / 12.0

    ax_a.bar(x - width / 2 - 0.02, wR_pct, width=width, color=COLORS["C40"], edgecolor="#FFFFFF", linewidth=0.8, label="R-matched (Restricted)", zorder=3)
    ax_a.bar(x + width / 2 + 0.02, wE_pct, width=width, color=COLORS["CZ40"], edgecolor="#FFFFFF", linewidth=0.8, label="E-interior (Expanded)", zorder=3)
    ax_a.axhline(unif_pct, color=ZERO_COLOR, linewidth=1.1, linestyle="--", label=f"Uniform 1/12 ({unif_pct:.2f}%)", zorder=4)

    # Selective non-overlapping direct labels ONLY on global peaks (cleanly above bars)
    max_e_idx = int(np.argmax(wE_pct))
    max_r_idx = int(np.argmax(wR_pct))
    ax_a.text(max_e_idx + width / 2 + 0.02, wE_pct[max_e_idx] + 0.25, f"{wE_pct[max_e_idx]:.1f}%",
              ha="center", va="bottom", fontsize=7.9, color=INK_PRIMARY, fontweight="bold")
    ax_a.text(max_r_idx - width / 2 - 0.02, wR_pct[max_r_idx] + 0.25, f"{wR_pct[max_r_idx]:.1f}%",
              ha="center", va="bottom", fontsize=7.9, color=INK_PRIMARY, fontweight="bold")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(b_cz["bin_label"].tolist(), rotation=45, ha="right", fontsize=8.0)
    ax_a.set_ylabel("Within-interior weight share (%)")
    ax_a.set_xlabel(r"Relative P-arrival position $p_{\mathrm{rel}}$ bin (s)")
    ax_a.set_ylim(0, 12.4)
    ax_a.set_title("(a) Interior 12-bin position weights", loc="left", pad=10)
    ax_a.legend(loc="upper left", fontsize=8.0, frameon=False, ncol=1)
    ax_a.text(0.98, 0.96, "Range: 7.6%–9.4%\nMax mult.: 1.09×", transform=ax_a.transAxes,
              ha="right", va="top", fontsize=7.8, color=INK_SECONDARY)
    style_axis(ax_a, grid_axis="y")

    # Panel (b1): Bin-wise Delta_k for CZ40 (R-matched vs E-interior)
    dR_k = b_cz["Delta_R_k_s"].to_numpy()
    dE_k = b_cz["Delta_E_k_s"].to_numpy()
    ax_b1.axhline(0.0, color=ZERO_COLOR, linewidth=1.0, linestyle="--", zorder=1)
    ax_b1.plot(x, dR_k, color=COLORS["C40"], marker="o", markersize=5.2, markeredgecolor="#FFFFFF", markeredgewidth=0.7,
               linewidth=1.7, label="R-matched (CZ40)", zorder=4)
    ax_b1.plot(x, dE_k, color=COLORS["CZ40"], marker="s", markersize=5.2, markeredgecolor="#FFFFFF", markeredgewidth=0.7,
               linewidth=1.7, linestyle="-", label="E-interior (CZ40)", zorder=5)
    ax_b1.fill_between(x, dR_k, dE_k, color="#D9DDE6", alpha=0.35, zorder=2)

    ax_b1.set_xticks(x)
    ax_b1.set_xticklabels(b_cz["bin_label"].tolist(), rotation=45, ha="right", fontsize=8.0)
    ax_b1.set_xlim(-0.5, 11.6)
    ax_b1.set_ylabel(r"Bin-wise $\Delta_k = \mathrm{MAE}_{B,k} - \mathrm{MAE}_{A,k}$ (s)")
    ax_b1.set_xlabel(r"Relative P-arrival position $p_{\mathrm{rel}}$ bin (s)")
    ymin_b1 = min(dR_k.min(), dE_k.min(), 0.0)
    ymax_b1 = max(dR_k.max(), dE_k.max(), 0.0)
    span_b1 = ymax_b1 - ymin_b1
    ax_b1.set_ylim(ymin_b1 - 0.14 * span_b1, ymax_b1 + 0.24 * span_b1)
    ax_b1.set_title("(b) CZ40 bin-wise contrast (R vs E)", loc="left", pad=10)
    ax_b1.legend(loc="upper right", fontsize=8.0, frameon=False)
    style_axis(ax_b1, grid_axis="y")

    # Panel (b2): Raw I_interior vs Standardized Uniform vs Standardized Avg across all 5 priority models
    y_m = np.arange(len(PRIORITY_MODELS))[::-1].astype(float)
    scheme_specs = [
        ("Raw interior", "interior", "o", 0.22, "#1C1D20"),
        ("Std. Uniform", "standardized_uniform_12bin", "s", 0.0, COLORS["C40"]),
        ("Std. Avg Emp.", "standardized_avg_12bin", "^", -0.22, COLORS["Highlight"]),
    ]
    for i in range(len(PRIORITY_MODELS)):
        if i % 2 == 1:
            ax_b2.axhspan(y_m[i] - 0.45, y_m[i] + 0.45, color=BAND_COLOR, zorder=0)
    # Zero-line stops cleanly below the top legend box (above top model C40 at y=4.22)
    ax_b2.axvline(0.0, ymin=0.0, ymax=0.82, color=ZERO_COLOR, linewidth=1.0, linestyle="--", zorder=1)

    for lbl, layer_key, mk, dy, col in scheme_specs:
        xs, xlo, xhi, ys = [], [], [], []
        for m_idx, m in enumerate(PRIORITY_MODELS):
            row = df_sum[(df_sum["model"] == m) & (df_sum["layer_subset"] == layer_key)].iloc[0]
            val = float(row["I_rule_s"])
            lo = float(row["I_rule_ci_low_s"])
            hi = float(row["I_rule_ci_high_s"])
            xs.append(val)
            xlo.append(val - lo)
            xhi.append(hi - val)
            ys.append(y_m[m_idx] + dy)
        ax_b2.errorbar(
            xs, ys, xerr=[xlo, xhi],
            fmt=mk, color=col, ecolor=col,
            markersize=5.1, markeredgecolor="#FFFFFF", markeredgewidth=0.65,
            elinewidth=1.2, capsize=2.1, capthick=0.95, zorder=4, label=lbl,
        )

    ax_b2.set_yticks(y_m)
    ax_b2.set_yticklabels([SHORT_Y_NAMES[m] for m in PRIORITY_MODELS], fontsize=8.4)
    ax_b2.set_ylim(-0.6, len(PRIORITY_MODELS) + 0.58)
    ax_b2.set_xlabel(r"Interior contrast $I$ (s)")
    ax_b2.set_title("(c) Raw vs standardized $I_{\\mathrm{interior}}$", loc="left", pad=10)
    ax_b2.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=7.6,
        frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.95,
        columnspacing=0.9, handletextpad=0.35,
    )
    style_axis(ax_b2, grid_axis="x")

    xlim_b2 = ax_b2.get_xlim()
    pad_b2 = 0.14 * (xlim_b2[1] - xlim_b2[0])
    ax_b2.set_xlim(xlim_b2[0] - pad_b2, xlim_b2[1] + pad_b2)

    fig.text(
        0.5, -0.055,
        "Matched interior records (N=6,451; 696 events, 76 stations). Error bars in (c) show exploratory 95% descriptive CIs propagating in-draw 12-bin weight renormalization across 10,000 crossed bootstrap draws.",
        ha="center", va="top", fontsize=8.1, color=INK_MUTED,
    )
    save_both(fig, "Fig_E10b_interior_position_standardization")


def make_fig_e10c(df_decomp: pd.DataFrame) -> None:
    """Fig E10c: 5-panel (3+2 centered) exact additive decomposition waterfall Delta_R -> +H_I -> +H_L -> +H_T -> Delta_E."""
    fig = plt.figure(figsize=(15.4, 7.8))
    gs = GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.58)
    axes_flat = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:4]),
        fig.add_subplot(gs[0, 4:6]),
        fig.add_subplot(gs[1, 1:3]),
        fig.add_subplot(gs[1, 3:5]),
    ]

    COL_ANCHOR_POS = "#1B5E9E"
    COL_ANCHOR_NEG = "#7A4396"
    COL_SHIFT_POS = "#00876A"
    COL_SHIFT_NEG = "#C64324"
    COL_LEAD = "#A66E00"

    x_labels = [
        r"$\Delta_R$" + "\n(all)",
        r"$+H_I$" + "\n(interior)",
        r"$+H_L$" + "\n(leading)",
        r"$+H_T$" + "\n(trailing)",
        r"$\Delta_E$" + "\n(all)",
    ]
    x = np.arange(5)
    bar_w = 0.56

    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    for idx, m in enumerate(PRIORITY_MODELS):
        ax = axes_flat[idx]
        row = df_decomp[(df_decomp["model"] == m) & (df_decomp["seed"] == "pooled")].iloc[0]
        dR = float(row["Delta_R_all_s"])
        hI = float(row["H_I_s"])
        hL = float(row["H_L_s"])
        hT = float(row["H_T_s"])
        dE = float(row["Delta_E_all_s"])
        I_all = float(row["I_all_s"])
        shI = float(row["share_I"]) * 100.0
        shL = float(row["share_L"]) * 100.0
        shT = float(row["share_T"]) * 100.0

        c0 = dR
        c1 = c0 + hI
        c2 = c1 + hL
        c3 = c2 + hT

        bottoms = [0.0, c0, c1, c2, 0.0]
        heights = [dR, hI, hL, hT, dE]
        bar_colors = [
            COL_ANCHOR_POS if dR >= 0 else COL_ANCHOR_NEG,
            COL_SHIFT_POS if hI >= 0 else COL_SHIFT_NEG,
            COL_LEAD,
            COL_SHIFT_POS if hT >= 0 else COL_SHIFT_NEG,
            COL_ANCHOR_POS if dE >= 0 else COL_ANCHOR_NEG,
        ]

        ax.axhline(0.0, color=ZERO_COLOR, linewidth=0.95, linestyle="--", zorder=1)

        for j in range(5):
            b0 = bottoms[j]
            h = heights[j]
            y_lo = min(b0, b0 + h)
            y_h = abs(h)
            ax.bar(x[j], y_h, bottom=y_lo, width=bar_w, color=bar_colors[j],
                   edgecolor="#FFFFFF", linewidth=0.9, zorder=3)
            if y_h < 0.012:
                ax.plot([x[j] - bar_w / 2, x[j] + bar_w / 2], [b0 + h / 2, b0 + h / 2],
                        color=bar_colors[j], linewidth=2.6, solid_capstyle="butt", zorder=4)

        conn_levels = [c0, c1, c2, c3]
        for j in range(4):
            ax.plot(
                [x[j] + bar_w / 2, x[j + 1] - bar_w / 2],
                [conn_levels[j], conn_levels[j]],
                color="#7E8490", linewidth=0.85, linestyle=":", zorder=2,
            )

        key_levels = [0.0, dR, c1, c2, dE]
        y_min = min(key_levels)
        y_max = max(key_levels)
        span = max(y_max - y_min, 0.05)
        ax.set_ylim(y_min - 0.30 * span, y_max + 0.34 * span)

        label_texts = [
            f"{dR:+.4f} s",
            f"{hI:+.4f} s\n({shI:+.1f}%)",
            f"{hL:+.4f} s\n({shL:+.1f}%)",
            f"{hT:+.4f} s\n({shT:+.1f}%)",
            f"{dE:+.4f} s",
        ]
        pad_y = 0.045 * span
        for j in range(5):
            b0 = bottoms[j]
            h = heights[j]
            top_y = max(b0, b0 + h)
            bot_y = min(b0, b0 + h)
            if j in (0, 4):
                if h >= 0:
                    ax.text(x[j], top_y + pad_y, label_texts[j], ha="center", va="bottom", fontsize=7.8, color=INK_PRIMARY, fontweight="bold")
                else:
                    ax.text(x[j], bot_y - pad_y, label_texts[j], ha="center", va="top", fontsize=7.8, color=INK_PRIMARY, fontweight="bold")
            elif j == 1:
                ax.text(x[j], top_y + pad_y, label_texts[j], ha="center", va="bottom", fontsize=7.6, color=INK_PRIMARY)
            else:
                if h < 0:
                    ax.text(x[j], bot_y - pad_y, label_texts[j], ha="center", va="top", fontsize=7.6, color=INK_PRIMARY)
                else:
                    ax.text(x[j], top_y + pad_y, label_texts[j], ha="center", va="bottom", fontsize=7.6, color=INK_PRIMARY)

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.3)
        if idx in (0, 3):
            ax.set_ylabel(r"$\Delta_{\mathrm{MAE}}$ / contribution (s)")
        ax.set_title(f"{panel_tags[idx]} {DISPLAY_NAMES[m]}   ($I_{{\\mathrm{{all}}}} = {I_all:+.4f}$ s)", loc="left", pad=8, fontsize=10.0)
        style_axis(ax, grid_axis="y")

    legend_handles = [
        Patch(facecolor=COL_ANCHOR_POS, edgecolor="#FFFFFF", label=r"Rule total $\Delta > 0$ (A-favored)"),
        Patch(facecolor=COL_ANCHOR_NEG, edgecolor="#FFFFFF", label=r"Rule total $\Delta < 0$ (B-favored)"),
        Patch(facecolor=COL_SHIFT_POS, edgecolor="#FFFFFF", label=r"Positive shift $H_g > 0$ (toward A)"),
        Patch(facecolor=COL_SHIFT_NEG, edgecolor="#FFFFFF", label=r"Negative shift $H_g < 0$ (toward B)"),
        Patch(facecolor=COL_LEAD, edgecolor="#FFFFFF", label=r"Leading contribution $H_L$"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.992),
        ncol=3, frameon=False, fontsize=8.6, columnspacing=1.5, handlelength=1.4,
    )
    fig.text(
        0.5, 0.008,
        r"Exact full-sample identity on all $N=7,979$ paired CRLBD records (residual $< 10^{-12}$ s): $\Delta_E - \Delta_R = I_{\mathrm{all}} = H_I + H_L + H_T$. Percentages show exact share $H_g / I_{\mathrm{all}}$.",
        ha="center", va="bottom", fontsize=8.1, color=INK_MUTED,
    )
    save_both(fig, "Fig_E10c_additive_decomposition_waterfall")


def main() -> None:
    df_sum = pd.read_csv(OUT_DIR / "E10_all_subsets_summary.csv")
    df_bins = pd.read_csv(OUT_DIR / "E10_interior_bin_distributions.csv")
    df_decomp = pd.read_csv(OUT_DIR / "E10_full_record_additive_decomposition.csv")

    make_fig_e10a(df_sum)
    make_fig_e10b(df_bins, df_sum)
    make_fig_e10c(df_decomp)


if __name__ == "__main__":
    main()
