"""Generate publication-grade vector PDF figures for Experiment E9.

Produces:
  1. Fig_E9a_ternary_phase_diagrams.pdf
  2. Fig_E9b_trailing_weight_transition_curves.pdf
  3. Fig_E9c_predefined_scenarios_comparison.pdf

Also saves 180-DPI PNG previews in <ESIN_ROOT>/work/esin_e9_e11_20261220/previews/
for mandatory visual inspection.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

# Publication typography & vector PDF settings
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.8,
    "text.color": "#1F242B",
    "axes.labelcolor": "#1F242B",
    "xtick.color": "#374151",
    "ytick.color": "#374151",
})

OUT_DIR = Path("<ESIN_ROOT>/outputs/esin_e9_e11_20261220/09_evaluation_weight_sensitivity")
PREV_DIR = Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/previews")
PREV_DIR.mkdir(parents=True, exist_ok=True)

# Validated 5-slot ALL-PASS colorblind-safe categorical palette
COLORS = {
    "C40": "#1B5E9E",
    "CZ40": "#C64324",
    "Z40": "#00876A",
    "PhaseNet_static": "#7A4396",
    "PhaseNet_dynamic": "#A66E00",
    "empirical_star": "#FACC15",
    "empirical_line": "#374151",
}

MARKERS = {
    "C40": "o",
    "CZ40": "s",
    "Z40": "^",
    "PhaseNet_static": "D",
    "PhaseNet_dynamic": "v",
}

LINESTYLES = {
    "C40": "--",
    "CZ40": "-",
    "Z40": ":",
    "PhaseNet_static": "-.",
    "PhaseNet_dynamic": (0, (4.2, 1.4, 1.1, 1.4, 1.1, 1.4)),
}

DISPLAY_NAMES = {
    "CRLBD_B": "CRLBD expanded",
    "CEED": "CEED",
    "PNSN": "PNSN",
    "BR": "BR fixed-grid",
    "BR_dense": "BR dense-shift",
}

MODEL_ORDER = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"]

MODEL_LABELS = {
    "C40": "C40 (40 ep)",
    "CZ40": "CZ40 (40 ep)",
    "Z40": "Z40 (40 ep)",
    "PhaseNet_static": "PhaseNet (static)",
    "PhaseNet_dynamic": "PhaseNet (dynamic)",
}

PANELS = ["CRLBD_B", "CEED", "PNSN", "BR", "BR_dense"]
PANEL_TAGS = ["(a)", "(b)", "(c)", "(d)", "(e)"]

# Diverging colormap: negative (B-favored) vermilion -> neutral gray 0 -> positive (A-favored) blue
DIV_CMAP = LinearSegmentedColormap.from_list(
    "esin_div",
    [(0.0, "#C64324"), (0.5, "#F2F2F0"), (1.0, "#1B5E9E")],
    N=256,
)

SQRT3_2 = math.sqrt(3.0) / 2.0


def ternary_to_xy(q_L: np.ndarray | float, q_I: np.ndarray | float, q_T: np.ndarray | float):
    """Map simplex weights (q_L, q_I, q_T) to 2D triangle coordinates.
    Vertices: Leading=(0,0), Interior=(0.5, sqrt(3)/2), Trailing=(1,0).
    """
    x = 0.5 * np.asarray(q_I) + np.asarray(q_T)
    y = SQRT3_2 * np.asarray(q_I)
    return x, y


def parse_endpoints(ep_str: str) -> list[tuple[float, float, float]]:
    if not isinstance(ep_str, str) or not ep_str.strip():
        return []
    pts = []
    for part in ep_str.split(";"):
        part = part.strip().strip("()")
        if not part:
            continue
        vals = [float(v.strip()) for v in part.split(",")]
        if len(vals) == 3:
            pts.append((vals[0], vals[1], vals[2]))
    return pts


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_path, format="png", dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


# ---------------------------------------------------------------------------
# Figure E9a: 5-panel Ternary Simplex Phase Diagrams
# ---------------------------------------------------------------------------
def plot_fig_e9a(tern_df: pd.DataFrame, trans_df: pd.DataFrame, sum_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.4), gridspec_kw={"wspace": 0.22, "hspace": 0.26})
    ax_list = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    ax_leg = axes[1, 2]

    vmax = 5.5
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    levels = np.linspace(-vmax, vmax, 45)
    q_unif = (2.93 / 29.86, 24.00 / 29.86, 2.93 / 29.86)
    ux, uy = ternary_to_xy(*q_unif)

    # Pre-build triangulation once from first panel/model
    ref_grid = tern_df[(tern_df["dataset"] == "BR") & (tern_df["model"] == "CZ40")]
    gx, gy = ternary_to_xy(ref_grid["q_L"].to_numpy(), ref_grid["q_I"].to_numpy(), ref_grid["q_T"].to_numpy())
    triang = mtri.Triangulation(gx, gy)

    last_cf = None
    for idx, (panel, tag, ax) in enumerate(zip(PANELS, PANEL_TAGS, ax_list)):
        sub_cz = tern_df[(tern_df["dataset"] == panel) & (tern_df["model"] == "CZ40")]
        z = np.clip(sub_cz["Delta_s"].to_numpy(dtype=np.float64), -vmax, vmax)
        last_cf = ax.tricontourf(triang, z, levels=levels, cmap=DIV_CMAP, norm=norm, extend="both")

        # Subtle ternary gridlines at 0.2, 0.4, 0.6, 0.8
        for g in (0.2, 0.4, 0.6, 0.8):
            # Constant q_I = g
            x0, y0 = ternary_to_xy(1 - g, g, 0)
            x1, y1 = ternary_to_xy(0, g, 1 - g)
            ax.plot([x0, x1], [y0, y1], color="#1F242B", alpha=0.14, lw=0.5, zorder=2)
            # Constant q_T = g
            x0, y0 = ternary_to_xy(1 - g, 0, g)
            x1, y1 = ternary_to_xy(0, 1 - g, g)
            ax.plot([x0, x1], [y0, y1], color="#1F242B", alpha=0.14, lw=0.5, zorder=2)
            # Constant q_L = g
            x0, y0 = ternary_to_xy(g, 1 - g, 0)
            x1, y1 = ternary_to_xy(g, 0, 1 - g)
            ax.plot([x0, x1], [y0, y1], color="#1F242B", alpha=0.14, lw=0.5, zorder=2)

        # Outer triangle boundary
        ax.plot([0.0, 0.5, 1.0, 0.0], [0.0, SQRT3_2, 0.0, 0.0], color="#1F242B", lw=1.15, zorder=6)

        # Overlay analytical Delta=0 boundaries for C40, Z40, PhaseNet_static, PhaseNet_dynamic, and CZ40 (topmost)
        t_panel = trans_df[(trans_df["dataset"] == panel) & (trans_df["scope"] == "pooled_3seed")]
        overlay_specs = [
            ("PhaseNet_static", COLORS["PhaseNet_static"], "-.", 1.5, 7),
            ("PhaseNet_dynamic", COLORS["PhaseNet_dynamic"], LINESTYLES["PhaseNet_dynamic"], 1.75, 7.5),
            ("C40", COLORS["C40"], "--", 1.6, 8),
            ("Z40", COLORS["Z40"], ":", 1.9, 9),
            ("CZ40", "#111111", "-", 2.1, 10),
        ]
        for mname, col, ls, lw, zord in overlay_specs:
            mrow = t_panel[t_panel["model"] == mname]
            if len(mrow) == 0:
                continue
            pts = parse_endpoints(mrow.iloc[0]["ternary_boundary_endpoints"])
            if len(pts) >= 2:
                bx, by = ternary_to_xy([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], [pts[0][2], pts[1][2]])
                # Thin white halo for legibility across color transitions
                ax.plot(bx, by, color="#FFFFFF", lw=lw + 1.2, ls="-", alpha=0.85, zorder=zord - 0.2, solid_capstyle="butt")
                ax.plot(bx, by, color=col, lw=lw, ls=ls, zorder=zord)

        # Empirical (W_L, W_I, W_T) star marker & Uniform-in-time diamond marker
        s_cz = sum_df[(sum_df["dataset"] == panel) & (sum_df["model"] == "CZ40")].iloc[0]
        ex, ey = ternary_to_xy(s_cz["W_L"], s_cz["W_I"], s_cz["W_T"])

        # Uniform-in-time diamond first, then empirical star
        ax.scatter([ux], [uy], marker="D", s=44, facecolor="#FFFFFF", edgecolor="#1F242B", linewidth=1.1, zorder=12)
        ax.scatter([ex], [ey], marker="*", s=160, facecolor=COLORS["empirical_star"], edgecolor="#111111", linewidth=0.9, zorder=13)

        # Vertex labels with comfortable offsets
        ax.text(0.50, SQRT3_2 + 0.045, "Interior ($q_I=1$)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1F242B")
        ax.text(-0.02, -0.045, "Leading\n($q_L=1$)", ha="center", va="top", fontsize=8.3, color="#374151")
        ax.text(1.02, -0.045, "Trailing\n($q_T=1$)", ha="center", va="top", fontsize=8.3, color="#374151")

        # Tick marks along bottom edge (q_T from 0.2 to 0.8) for scale orientation
        for g in (0.2, 0.4, 0.6, 0.8):
            ax.text(g, -0.022, f"{int(g*100)}%", ha="center", va="top", fontsize=7.0, color="#6B7280")
        ax.text(0.50, -0.075, "Trailing share $q_T$ (at $q_I=0$)", ha="center", va="top", fontsize=7.4, color="#6B7280")

        # Panel title & compact metric subtitle (fits cleanly within triangle width)
        d_orig = s_cz["Delta_original_s"]
        wt_pct = s_cz["W_T"] * 100.0
        l2_d = s_cz["min_L2_dist_to_boundary"]
        p_st = s_cz["p_star"]
        p_txt = f"$p^*={p_st*100:.1f}\\%$" if np.isfinite(p_st) else "no 1D $p^*$"
        ax.set_title(
            f"{tag} {DISPLAY_NAMES[panel]}\n"
            f"CZ40: $\\Delta={d_orig:+.2f}$ s, $W_T={wt_pct:.1f}\\%$, {p_txt} ($d_{{L2}}={l2_d:.2f}$)",
            fontsize=8.3,
            pad=10,
            color="#1F242B",
        )

        ax.set_xlim(-0.14, 1.14)
        ax.set_ylim(-0.14, SQRT3_2 + 0.13)
        ax.set_aspect("equal")
        ax.axis("off")

    # Panel (2, 3): Dedicated Colorbar + Legend + Notes
    ax_leg.axis("off")
    # Horizontal colorbar in top portion of ax_leg
    cax = ax_leg.inset_axes([0.08, 0.83, 0.84, 0.062])
    cb = fig.colorbar(last_cf, cax=cax, orientation="horizontal", ticks=[-5, -2.5, 0, 2.5, 5])
    cb.ax.tick_params(labelsize=8.2, color="#374151")
    cb.set_label("CZ40 heatmap: $\\Delta(q) = \\mathrm{MAE}_B - \\mathrm{MAE}_A$ (s)", fontsize=8.6, labelpad=3, color="#1F242B")
    cax.text(0.0, 1.42, "B favored ($\\Delta < 0$)", transform=cax.transAxes, ha="left", va="bottom", fontsize=7.9, fontweight="bold", color="#9A3412")
    cax.text(1.0, 1.42, "A favored ($\\Delta > 0$)", transform=cax.transAxes, ha="right", va="bottom", fontsize=7.9, fontweight="bold", color="#1E40AF")

    legend_handles = [
        Line2D([0], [0], color="#111111", lw=2.1, ls="-", label="CZ40 $\\Delta(q)=0$ boundary"),
        Line2D([0], [0], color=COLORS["C40"], lw=1.7, ls="--", label="C40 $\\Delta(q)=0$ boundary"),
        Line2D([0], [0], color=COLORS["Z40"], lw=1.9, ls=":", label="Z40 $\\Delta(q)=0$ boundary"),
        Line2D([0], [0], color=COLORS["PhaseNet_static"], lw=1.6, ls="-.", label="PhaseNet (static) $\\Delta=0$ (excl. BR dense)"),
        Line2D([0], [0], color=COLORS["PhaseNet_dynamic"], lw=1.8, ls=LINESTYLES["PhaseNet_dynamic"], label="PhaseNet (dynamic) $\\Delta=0$ (all 5 panels)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=COLORS["empirical_star"], markeredgecolor="#111111", markersize=11, label="Empirical protocol $(W_L, W_I, W_T)$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#FFFFFF", markeredgecolor="#1F242B", markersize=6.5, label="Uniform-in-time $(0.098, 0.804, 0.098)$"),
    ]
    ax_leg.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(0.50, 0.44),
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#D1D5DB",
        framealpha=0.95,
        fontsize=8.0,
        handlelength=2.4,
        labelspacing=0.46,
    )
    ax_leg.text(
        0.50,
        0.02,
        "Note: Simplex spans 5,151 points (step 0.01).\n"
        "CRLBD restricted ($W_I=1$, no edge support)\n"
        "is excluded (zero edge extrapolation).",
        transform=ax_leg.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.7,
        color="#4B5563",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F3F4F6", edgecolor="#E5E7EB", lw=0.7),
    )

    fig.suptitle(
        "Evaluation-Weight Phase Diagrams: Strategy B vs. Strategy A MAE Difference Across the Segment Simplex",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
        color="#1F242B",
    )
    save_fig(fig, "Fig_E9a_ternary_phase_diagrams")


# ---------------------------------------------------------------------------
# Figure E9b: 1D Trailing-Weight Transition Curves
# ---------------------------------------------------------------------------
def plot_fig_e9b(curve_df: pd.DataFrame, trans_df: pd.DataFrame, sum_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.2), gridspec_kw={"wspace": 0.25, "hspace": 0.32})
    ax_list = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    ax_leg = axes[1, 2]

    c_fix = curve_df[(curve_df["r_mode"] == "fixed_empirical") & (curve_df["tier"] == "priority")]
    t_pool = trans_df[(trans_df["scope"] == "pooled_3seed") & (trans_df["tier"] == "priority")]
    qT_unif = 2.93 / 29.86

    short_map = {
        "C40": "C40",
        "CZ40": "CZ40",
        "Z40": "Z40",
        "PhaseNet_static": "PN-s",
        "PhaseNet_dynamic": "PN-d",
    }

    for panel, tag, ax in zip(PANELS, PANEL_TAGS, ax_list):
        sub_p = c_fix[c_fix["dataset"] == panel]
        t_p = t_pool[t_pool["dataset"] == panel]
        models_here = [m for m in MODEL_ORDER if m in set(sub_p["model"])]

        # Horizontal zero reference
        ax.axhline(0.0, color="#1F242B", lw=1.0, zorder=2)

        # Empirical W_T vertical line & Uniform-in-time vertical line
        wt_val = float(sum_df[(sum_df["dataset"] == panel) & (sum_df["model"] == "CZ40")].iloc[0]["W_T"])
        ax.axvline(qT_unif * 100.0, color="#9CA3AF", lw=1.0, ls=":", zorder=2)
        ax.axvline(wt_val * 100.0, color=COLORS["empirical_line"], lw=1.35, ls="--", zorder=3)

        # Plot each model's curve and 95% descriptive bootstrap CI ribbon
        pstar_lines: list[str] = []
        for mname in models_here:
            sm = sub_p[sub_p["model"] == mname].sort_values("p")
            px = sm["p"].to_numpy() * 100.0
            dy = sm["Delta_s"].to_numpy()
            lo = sm["ci_low"].to_numpy()
            hi = sm["ci_high"].to_numpy()
            col = COLORS[mname]
            ax.fill_between(px, lo, hi, color=col, alpha=0.13, lw=0, zorder=3)
            ax.plot(px, dy, color=col, lw=1.9, ls=LINESTYLES[mname], label=MODEL_LABELS[mname], zorder=4)

            # Transition marker p*
            tr_m = t_p[t_p["model"] == mname].iloc[0]
            short_m = short_map[mname]
            if bool(tr_m["has_valid_transition_1d"]) and np.isfinite(tr_m["p_star"]):
                ps = float(tr_m["p_star"]) * 100.0
                ps_lo = float(tr_m["p_star_boot_ci_low"]) * 100.0
                ps_hi = float(tr_m["p_star_boot_ci_high"]) * 100.0
                ax.scatter([ps], [0.0], marker=MARKERS[mname], s=54, facecolor=col, edgecolor="#FFFFFF", linewidth=1.1, zorder=6)
                if ps < 1.0:
                    pstar_lines.append(f"{short_m}: {ps:.2f}% [{ps_lo:.2f}, {ps_hi:.1f}]")
                else:
                    pstar_lines.append(f"{short_m}: {ps:.1f}% [{ps_lo:.1f}, {ps_hi:.1f}]")
            else:
                pstar_lines.append(f"{short_m}: none (B all $p$)")

        # Clean axis limits per regime (with full room for PhaseNet_dynamic CI on BR / BR_dense)
        if panel in ("BR", "BR_dense"):
            ax.set_ylim(-6.6, 5.5)
            wt_y = 5.15
            box_loc = (0.025, 0.035)
            box_va = "bottom"
            box_ha = "left"
        else:
            ax.set_ylim(-6.4, 1.05)
            wt_y = 0.85
            box_loc = (0.025, 0.035)
            box_va = "bottom"
            box_ha = "left"

        # Label empirical W_T cleanly at top
        wt_x_off = wt_val * 100.0 + 2.2
        ax.text(
            wt_x_off,
            wt_y,
            f"$W_T={wt_val*100:.1f}\\%$",
            fontsize=7.9,
            fontweight="bold",
            color="#1F242B",
            ha="left",
            va="top",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F3F4F6", edgecolor="#9CA3AF", lw=0.65),
            zorder=7,
        )

        # Compact transition summary box in lower-left (clear of descending curves)
        ax.text(
            box_loc[0],
            box_loc[1],
            "$p^*$ [95% boot CI]:\n" + "\n".join(pstar_lines),
            transform=ax.transAxes,
            ha=box_ha,
            va=box_va,
            fontsize=6.9,
            color="#1F242B",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#D1D5DB", alpha=0.94, lw=0.7),
            zorder=8,
        )

        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Trailing-edge weight $p$ (%)")
        ax.set_ylabel("$\\Delta(p) = \\mathrm{MAE}_B - \\mathrm{MAE}_A$ (s)")
        ax.set_title(f"{tag} {DISPLAY_NAMES[panel]}", fontsize=10.2, fontweight="bold", pad=7)
        ax.grid(True, color="#E5E7EB", lw=0.6, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel (2, 3): Shared Legend & Protocol Key
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], color=COLORS["C40"], lw=2.0, ls=LINESTYLES["C40"], marker=MARKERS["C40"], markersize=5.8, label="C40 (40 ep) + 95% CI"),
        Line2D([0], [0], color=COLORS["CZ40"], lw=2.0, ls=LINESTYLES["CZ40"], marker=MARKERS["CZ40"], markersize=5.8, label="CZ40 (40 ep) + 95% CI"),
        Line2D([0], [0], color=COLORS["Z40"], lw=2.0, ls=LINESTYLES["Z40"], marker=MARKERS["Z40"], markersize=5.8, label="Z40 (40 ep) + 95% CI"),
        Line2D([0], [0], color=COLORS["PhaseNet_static"], lw=2.0, ls=LINESTYLES["PhaseNet_static"], marker=MARKERS["PhaseNet_static"], markersize=5.8, label="PhaseNet static (PN-s; excl. BR dense)"),
        Line2D([0], [0], color=COLORS["PhaseNet_dynamic"], lw=2.0, ls=LINESTYLES["PhaseNet_dynamic"], marker=MARKERS["PhaseNet_dynamic"], markersize=5.8, label="PhaseNet dynamic (PN-d; all 5 panels)"),
        Line2D([0], [0], color=COLORS["empirical_line"], lw=1.45, ls="--", label="Empirical trailing weight $W_T$"),
        Line2D([0], [0], color="#9CA3AF", lw=1.2, ls=":", label="Uniform-in-time $q_T = 9.81\\%$"),
        Line2D([0], [0], color="#1F242B", lw=1.0, ls="-", label="$\\Delta(p) = 0$ ranking flip threshold"),
    ]
    ax_leg.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.00),
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#D1D5DB",
        fontsize=7.7,
        handlelength=2.4,
        labelspacing=0.40,
    )
    ax_leg.text(
        0.50,
        0.01,
        "Shaded bands: 10,000-draw crossed event$\\times$station\n"
        "bootstrap exploratory descriptive 95% CIs (fixed\n"
        "empirical $r_L, r_I$). Positive $\\Delta$: Strategy A wins;\n"
        "negative $\\Delta$: Strategy B wins. Markers on $\\Delta=0$\n"
        "denote exact analytical transition $p^*$.",
        transform=ax_leg.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#4B5563",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F3F4F6", edgecolor="#E5E7EB", lw=0.7),
    )

    fig.suptitle(
        "1D Trailing-Edge Weight Curves $\\Delta(p)$ and Analytical Ranking-Transition Boundaries $p^*$",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
        color="#1F242B",
    )
    save_fig(fig, "Fig_E9b_trailing_weight_transition_curves")


# ---------------------------------------------------------------------------
# Figure E9c: Predefined Weighting Scenarios Comparison
# ---------------------------------------------------------------------------
def plot_fig_e9c(scen_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 9.0), gridspec_kw={"wspace": 0.14, "hspace": 0.28})
    ax_list = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    ax_leg = axes[1, 2]

    scen_specs = [
        ("S1_Original_protocol", "S1: Original protocol"),
        ("S2_Interior_only", "S2: Interior only (0%)"),
        ("S4_Uniform_in_time_real_support", "S4: Uniform-time (9.8%)"),
        ("S4b_Uniform_in_time_fine_bins_sensitivity", "S4b: Fine-bin unif. (9.8%)"),
        ("S5a_Trailing_25pct", "S5a: Trailing 25%"),
        ("S3_Equal_segment", "S3: Equal-seg (33.3%)"),
        ("S5b_Trailing_50pct", "S5b: Trailing 50%"),
        ("S5c_Trailing_75pct", "S5c: Trailing 75%"),
        ("S6_Trailing_only", "S6: Trailing only (100%)"),
    ]
    n_sc = len(scen_specs)
    y_base = np.arange(n_sc)[::-1].astype(float)

    sub_pri = scen_df[(scen_df["tier"] == "priority") & (scen_df["status"] == "supported")]

    for panel, tag, ax in zip(PANELS, PANEL_TAGS, ax_list):
        sp = sub_pri[sub_pri["dataset"] == panel]
        models_here = [m for m in MODEL_ORDER if m in set(sp["model"])]
        n_m = len(models_here)
        offsets = np.linspace(0.28, -0.28, n_m)

        # Subtle neutral highlight band for S1 Original protocol (high contrast for amber PhaseNet_dynamic)
        ax.axhspan(y_base[0] - 0.44, y_base[0] + 0.44, color="#EFF6FF", alpha=0.85, zorder=0)
        # Subtle horizontal divider below S1
        ax.axhline(y_base[0] - 0.50, color="#CBD5E1", lw=0.85, ls="-", zorder=1)
        # Vertical zero line
        ax.axvline(0.0, color="#1F242B", lw=1.05, zorder=2)

        for m_i, mname in enumerate(models_here):
            sm = sp[sp["model"] == mname].set_index("scenario")
            col = COLORS[mname]
            mk = MARKERS[mname]
            for s_i, (sc_key, _) in enumerate(scen_specs):
                row = sm.loc[sc_key]
                yv = y_base[s_i] + offsets[m_i]
                dv = float(row["Delta_MAE_s"])
                lo = float(row["ci_low"])
                hi = float(row["ci_high"])
                ax.plot([lo, hi], [yv, yv], color=col, lw=1.25, alpha=0.88, zorder=3)
                ax.scatter([dv], [yv], marker=mk, s=25, facecolor=col, edgecolor="#FFFFFF", linewidth=0.45, zorder=4)

        ax.set_yticks(y_base)
        if panel in ("CRLBD_B", "BR"):
            ax.set_yticklabels([lbl for _, lbl in scen_specs], fontsize=8.3)
        else:
            ax.set_yticklabels([])
        ax.set_ylim(-0.65, n_sc - 0.35)
        if panel in ("BR", "BR_dense"):
            ax.set_xlim(-6.5, 5.1)
        else:
            ax.set_xlim(-6.5, 1.0)
        ax.set_xlabel("$\\Delta_{\\mathrm{MAE}} = \\mathrm{MAE}_B - \\mathrm{MAE}_A$ (s)")
        ax.set_title(f"{tag} {DISPLAY_NAMES[panel]}", fontsize=10.2, fontweight="bold", pad=7)
        ax.grid(True, axis="x", color="#E5E7EB", lw=0.6, alpha=0.85)
        ax.grid(True, axis="y", color="#F3F4F6", lw=0.6, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel (2, 3): Shared Legend & Key Takeaways
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], color=COLORS["C40"], lw=1.6, marker=MARKERS["C40"], markersize=6.0, label="C40 (40 ep)"),
        Line2D([0], [0], color=COLORS["CZ40"], lw=1.6, marker=MARKERS["CZ40"], markersize=6.0, label="CZ40 (40 ep)"),
        Line2D([0], [0], color=COLORS["Z40"], lw=1.6, marker=MARKERS["Z40"], markersize=6.0, label="Z40 (40 ep)"),
        Line2D([0], [0], color=COLORS["PhaseNet_static"], lw=1.6, marker=MARKERS["PhaseNet_static"], markersize=6.0, label="PhaseNet (static; excl. BR dense)"),
        Line2D([0], [0], color=COLORS["PhaseNet_dynamic"], lw=1.6, marker=MARKERS["PhaseNet_dynamic"], markersize=6.0, label="PhaseNet (dynamic; all 5 panels)"),
        Patch(facecolor="#EFF6FF", edgecolor="#CBD5E1", label="S1: Original empirical protocol"),
        Line2D([0], [0], color="#1F242B", lw=1.1, label="$\\Delta_{\\mathrm{MAE}} = 0$ (A favored right, B left)"),
    ]
    ax_leg.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.98),
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#D1D5DB",
        fontsize=8.1,
        handlelength=2.2,
        labelspacing=0.52,
    )
    ax_leg.text(
        0.50,
        0.03,
        "Whiskers: 10,000-draw crossed bootstrap\n"
        "exploratory descriptive 95% CIs.\n"
        "S4b uses 15 2-s bins (CRLBD_B, CEED, PNSN,\n"
        "BR) or 19 midpoint bins (BR dense-shift).\n"
        "CRLBD restricted has only S1 = S2 (all A\n"
        "favored, $+0.033$ to $+0.077$ s; no edge support).",
        transform=ax_leg.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#4B5563",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F3F4F6", edgecolor="#E5E7EB", lw=0.7),
    )

    fig.suptitle(
        "Predefined Weighting Scenario Comparison: Paired MAE Differences Across Five Full-Segment Datasets",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
        color="#1F242B",
    )
    save_fig(fig, "Fig_E9c_predefined_scenarios_comparison")


def main() -> None:
    tern_df = pd.read_csv(OUT_DIR / "E9_ternary_grid_results.csv")
    curve_df = pd.read_csv(OUT_DIR / "E9_1d_trailing_weight_curve.csv")
    trans_df = pd.read_csv(OUT_DIR / "E9_ranking_transition_boundaries.csv")
    scen_df = pd.read_csv(OUT_DIR / "E9_predefined_weighting_scenarios.csv")
    sum_df = pd.read_csv(OUT_DIR / "E9_protocol_sensitivity_summary.csv")

    plot_fig_e9a(tern_df, trans_df, sum_df)
    plot_fig_e9b(curve_df, trans_df, sum_df)
    plot_fig_e9c(scen_df)


if __name__ == "__main__":
    main()
