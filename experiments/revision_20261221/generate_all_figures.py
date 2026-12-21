#!/usr/bin/env python3
"""
Generate all 6 harmonized ESIN Main Figures (Fig1-Fig6) and 4 Supplementary
Figures (FigS1-FigS4) directly from verified source CSVs.
Read-only access to baseline/experiment outputs; writes exclusively inside
<ESIN_ROOT>\\outputs\\manuscripts\\esin_v4_integrated_20261220\\figures\\
"""
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# Paths (strictly isolated output directory)
BASE_OUT = r"<ESIN_ROOT>\outputs\manuscripts\esin_v4_integrated_20261220"
FIG_DIR = os.path.join(BASE_OUT, "figures")
SI_FIG_DIR = os.path.join(BASE_OUT, "deliverables", "SI", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(SI_FIG_DIR, exist_ok=True)

BASELINE_MEDIA = os.path.join(BASE_OUT, "baseline_readonly_extract", "media")
V2 = r"<ESIN_ROOT>\outputs\esin_v2_20261220"
E9_11 = r"<ESIN_ROOT>\outputs\esin_e9_e11_20261220"

# ESIN Visual Language (harmonized with baseline Figs 1-2: crisp white, Prussian blue + charcoal)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#2A2F36",
    "xtick.color": "#2A2F36",
    "ytick.color": "#2A2F36",
    "text.color": "#1A1E24",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
    "axes.unicode_minus": True,
})

BLUE_B = "#1F5A8A"
CHARCOAL_A = "#1F2429"
MUTED_GREY = "#7B828A"
GRID_GREY = "#E5E8EC"
ACCENT_RED = "#C24D2C"
ACCENT_TEAL = "#0E7C6B"
ACCENT_PLUM = "#7B4B94"
WARM_OCHRE = "#C89B54"

MODEL_STYLE = {
    "C40":              {"label": "TCN (C)",            "color": "#2B3440", "marker": "o", "ls": "-"},
    "CZ40":             {"label": "TCN (CZ)",           "color": "#1F5A8A", "marker": "s", "ls": "-"},
    "Z40":              {"label": "TCN (Z)",            "color": "#0E7C6B", "marker": "^", "ls": "--"},
    "PhaseNet_static":  {"label": "PhaseNet (static)",  "color": "#C24D2C", "marker": "D", "ls": "-"},
    "PhaseNet_dynamic": {"label": "PhaseNet (dynamic)", "color": "#7B4B94", "marker": "P", "ls": "-."},
}
PRIORITY_MODELS = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"]


def fmt_signed(v, dp=3):
    s = f"{v:+.{dp}f}"
    return s.replace("-", "\u2212")


def add_panel_label(ax, letter, x=-0.10, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="bottom", ha="left", color="#111418")


def copy_baseline_methods_figures():
    import build_fig1_fig2
    build_fig1_fig2.build_fig1()
    build_fig1_fig2.build_fig2()


# =============================================================================
# FIG 3: Cross-Model & Cross-Network Strategy Comparison (Priority Class 1)
# =============================================================================
def build_fig3():
    e9 = pd.read_csv(os.path.join(E9_11, "09_evaluation_weight_sensitivity", "E9_predefined_weighting_scenarios.csv"))
    s1 = e9[(e9["scenario"] == "S1_Original_protocol") & (e9["tier"] == "priority")].copy()
    e8 = pd.read_csv(os.path.join(V2, "E8", "E8_same_platform_ablation.csv"))
    e8_b = pd.read_csv(os.path.join(V2, "E8", "E8_ablation_bootstrap.csv"))

    fig = plt.figure(figsize=(12.2, 5.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.38], wspace=0.38)

    # Panel a: Held-out CRLBD Restricted vs Expanded MAE
    ax1 = fig.add_subplot(gs[0])
    models = PRIORITY_MODELS
    y_exp = np.arange(len(models))[::-1] + 5.6
    y_res = np.arange(len(models))[::-1]

    for idx, m in enumerate(models):
        r_e = s1[(s1["dataset"] == "CRLBD_B") & (s1["model"] == m)].iloc[0]
        ye = y_exp[idx]
        ax1.plot([r_e["MAE_B_s"], r_e["MAE_A_s"]], [ye, ye], color=MUTED_GREY, lw=1.6, zorder=2)
        ax1.scatter(r_e["MAE_A_s"], ye, s=56, facecolor="white", edgecolor=CHARCOAL_A, lw=1.6, zorder=4)
        ax1.scatter(r_e["MAE_B_s"], ye, s=54, marker="s", facecolor=BLUE_B, edgecolor=BLUE_B, zorder=4)
        ax1.text(r_e["MAE_A_s"] + 0.04, ye, f"{fmt_signed(r_e['Delta_MAE_s'])} s", va="center", ha="left",
                 fontsize=8.1, color=BLUE_B, fontweight="bold")

        r_r = s1[(s1["dataset"] == "CRLBD_A") & (s1["model"] == m)].iloc[0]
        yr = y_res[idx]
        ax1.plot([r_r["MAE_A_s"], r_r["MAE_B_s"]], [yr, yr], color=MUTED_GREY, lw=1.6, zorder=2)
        ax1.scatter(r_r["MAE_A_s"], yr, s=56, facecolor="white", edgecolor=CHARCOAL_A, lw=1.6, zorder=4)
        ax1.scatter(r_r["MAE_B_s"], yr, s=54, marker="s", facecolor=BLUE_B, edgecolor=BLUE_B, zorder=4)
        ax1.text(r_r["MAE_B_s"] + 0.04, yr, f"{fmt_signed(r_r['Delta_MAE_s'])} s", va="center", ha="left",
                 fontsize=8.1, color=CHARCOAL_A)

    ax1.axhline(4.8, color="#CBD2D9", lw=0.9, ls="-")
    yticks = list(y_exp) + list(y_res)
    ylabels = [MODEL_STYLE[m]["label"] for m in models] * 2
    ax1.set_yticks(yticks)
    ax1.set_yticklabels(ylabels, fontsize=8.4)
    ax1.set_xlim(0.0, 1.72)
    ax1.set_xticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax1.set_xlabel("Event-equal MAE on held-out CRLBD (s)")
    ax1.grid(axis="x", color=GRID_GREY, lw=0.7)
    ax1.set_axisbelow(True)
    # Place rule labels cleanly in open whitespace
    ax1.text(1.68, 5.55, "Expanded rule\n[0.07, 29.93] s", ha="right", va="bottom", fontsize=8.5,
             fontweight="bold", color=BLUE_B)
    ax1.text(1.68, 4.30, "Restricted rule\n[3, 27) s", ha="right", va="top", fontsize=8.5,
             fontweight="bold", color=CHARCOAL_A)

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=CHARCOAL_A,
               markeredgewidth=1.6, markersize=6.8, label="Strategy A: [3, 27) s"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=BLUE_B, markeredgecolor=BLUE_B,
               markersize=6.8, label="Strategy B: [0.07, 29.93] s"),
    ]
    ax1.legend(handles=leg_handles, loc="lower right", frameon=True, facecolor="white",
               edgecolor="#D8DDE3", fontsize=7.9)
    add_panel_label(ax1, "a", x=-0.30, y=1.03)

    # Panel b: External fixed-grid Delta (CEED, PNSN, BR)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], wspace=0.16, width_ratios=[1, 1, 1.22])
    row_specs = [
        ("C40", "TCN (C)"),
        ("CZ40", "TCN (CZ)"),
        ("Z40", "TCN (Z)"),
        ("PhaseNet_static", "PhaseNet (static)"),
        ("PhaseNet_dynamic", "PhaseNet (dynamic)"),
        ("paired_full_C", "Matched C (full)"),
        ("paired_no_time_C", "Matched C (no time)"),
    ]
    y_pos = np.arange(len(row_specs))[::-1]

    def get_paired_ablation(panel_name, col_est, metric_key):
        sub = e8[(e8["panel"] == panel_name) & (e8["scope"] == "all")].iloc[0]
        est = sub[col_est]
        bsub = e8_b[(e8_b["panel"] == panel_name) & (e8_b["scope"] == "all") & (e8_b["metric"] == metric_key)]
        lo, hi = (bsub.iloc[0]["lower"], bsub.iloc[0]["upper"]) if len(bsub) else (est, est)
        return est, lo, hi

    ext_panels = [
        ("CEED", "California (CEED)", (-1.15, 0.88), [-1.0, -0.5, 0.0, 0.5]),
        ("PNSN", "Pacific NW (PNSN)", (-1.05, 0.35), [-1.0, -0.5, 0.0]),
        ("BR",   "Brazil (BR fixed)", (-0.45, 4.35), [0.0, 1.5, 3.0]),
    ]

    for pi, (ds, title, xlim, xticks) in enumerate(ext_panels):
        ax = fig.add_subplot(gs_b[pi])
        ax.axvline(0.0, color="#4A525A", lw=1.0, ls="--", zorder=1)
        ax.axhline(1.5, color="#CBD2D9", lw=0.8, ls=":")
        for ri, (key, _) in enumerate(row_specs):
            y = y_pos[ri]
            if key in MODEL_STYLE:
                row = s1[(s1["dataset"] == ds) & (s1["model"] == key)].iloc[0]
                est, lo, hi = row["Delta_MAE_s"], row["ci_low"], row["ci_high"]
                col = BLUE_B if est < 0 else CHARCOAL_A
                mkr = "D" if est < 0 else "o"
                fc = BLUE_B if est < 0 else "white"
            elif key == "paired_full_C":
                est, lo, hi = get_paired_ablation(ds, "delta_full_T4_s", "delta_full_T4_s")
                col = BLUE_B if est < 0 else CHARCOAL_A
                mkr = "^"
                fc = BLUE_B if est < 0 else "white"
            else:
                est, lo, hi = get_paired_ablation(ds, "delta_no_time_T4_s", "delta_no_time_T4_s")
                col = BLUE_B if est < 0 else ACCENT_RED
                mkr = "v"
                fc = ACCENT_RED if est > 0 else BLUE_B

            ax.errorbar(est, y, xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                        fmt=mkr, color=col, markerfacecolor=fc, markeredgecolor=col,
                        markeredgewidth=1.4, markersize=6.0, elinewidth=1.3, capsize=2.8, zorder=4)

        ax.set_title(title, fontsize=9.5, pad=8)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(-0.6, len(row_specs) - 0.4)
        ax.grid(axis="x", color=GRID_GREY, lw=0.7)
        ax.set_axisbelow(True)
        ax.set_yticks(y_pos)
        if pi == 0:
            ax.set_yticklabels([r[1] for r in row_specs], fontsize=8.3)
            add_panel_label(ax, "b", x=-0.58, y=1.05)
        else:
            ax.set_yticklabels([])
        if pi == 1:
            ax.set_xlabel("Strategy MAE contrast, $\\Delta = B - A$ (s)")

    fig.text(0.74, 0.015, "\u2190 Favors Strategy B (expanded)     |     Favors Strategy A (restricted) \u2192",
             ha="center", va="bottom", fontsize=8.2, color="#4A525A")

    fig.subplots_adjust(left=0.135, right=0.985, top=0.89, bottom=0.145)
    out = os.path.join(FIG_DIR, "Fig3.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# FIG 4: Matched Interior vs Edge Decomposition & External K_g (Priority Class 2)
# =============================================================================
def build_fig4():
    e10_sub = pd.read_csv(os.path.join(E9_11, "10_matched_interior_evaluation", "E10_all_subsets_summary.csv"))
    e10_dec = pd.read_csv(os.path.join(E9_11, "10_matched_interior_evaluation", "E10_full_record_additive_decomposition.csv"))
    e9_seg = pd.read_csv(os.path.join(E9_11, "09_evaluation_weight_sensitivity", "E9_segment_weights_and_contributions.csv"))

    fig = plt.figure(figsize=(12.2, 5.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.12, 1.12], wspace=0.40)

    # Panel a: Matched CRLBD interaction I across subsets
    ax1 = fig.add_subplot(gs[0])
    subsets = [
        ("all", "All records\n(N = 7,979)"),
        ("interior", "Matched interior\n(N = 6,451)"),
        ("standardized_uniform_12bin", "Interior 12-bin\nstandardized"),
        ("edge", "Matched edge\n(N = 1,528)"),
    ]
    y_base = np.arange(len(subsets))[::-1]
    offsets = np.linspace(0.24, -0.24, len(PRIORITY_MODELS))

    ax1.axvline(0.0, color="#4A525A", lw=1.0, ls="--", zorder=1)
    for si, (sub_key, _) in enumerate(subsets):
        if si > 0:
            ax1.axhline(y_base[si] + 0.5, color="#E2E6EB", lw=0.7)
        for mi, m in enumerate(PRIORITY_MODELS):
            row = e10_sub[(e10_sub["model"] == m) & (e10_sub["layer_subset"] == sub_key)].iloc[0]
            est, lo, hi = row["I_rule_s"], row["I_rule_ci_low_s"], row["I_rule_ci_high_s"]
            st = MODEL_STYLE[m]
            y = y_base[si] + offsets[mi]
            ax1.errorbar(est, y, xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                         fmt=st["marker"], color=st["color"], markersize=5.2,
                         elinewidth=1.2, capsize=2.2, label=st["label"] if si == 0 else None, zorder=4)

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([s[1] for s in subsets], fontsize=8.4)
    ax1.set_xlim(-4.35, 0.55)
    ax1.set_xlabel("Window-swap interaction, $I = \\Delta_E - \\Delta_R$ (s)")
    ax1.set_title("Matched CRLBD subsets", fontsize=9.8, pad=10)
    ax1.grid(axis="x", color=GRID_GREY, lw=0.7)
    ax1.set_axisbelow(True)
    # Place legend in completely empty upper-left/mid-left region
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.62), frameon=True,
               facecolor="white", edgecolor="#D8DDE3", fontsize=7.6)
    add_panel_label(ax1, "a", x=-0.34, y=1.05)

    # Panel b: Full-record additive decomposition shares (H_L, H_T, H_I) across all 8 models
    ax2 = fig.add_subplot(gs[1])
    dec_p = e10_dec[e10_dec["seed"] == "pooled"].copy()
    order8 = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic", "C20", "CZ20", "Z20"]
    labels8 = ["TCN (C, 40 ep)", "TCN (CZ, 40 ep)", "TCN (Z, 40 ep)", "PhaseNet (static)",
               "PhaseNet (dynamic)", "TCN (C, 20 ep)", "TCN (CZ, 20 ep)", "TCN (Z, 20 ep)"]
    dec_p = dec_p.set_index("model").loc[order8]
    y8 = np.arange(len(order8))[::-1]

    sL = dec_p["share_L"].values * 100.0
    sT = dec_p["share_T"].values * 100.0
    sI = dec_p["share_I"].values * 100.0
    sEdge = dec_p["share_edge"].values * 100.0

    ax2.barh(y8, sL, height=0.58, color="#4A89B8", edgecolor="white", lw=0.6, label="Leading ($H_L$)")
    ax2.barh(y8, sT, left=sL, height=0.58, color=BLUE_B, edgecolor="white", lw=0.6, label="Trailing ($H_T$)")
    for idx in range(len(order8)):
        col_i = ACCENT_RED if sI[idx] < 0 else "#9AA5B1"
        left_i = 0.0 if sI[idx] < 0 else (sL[idx] + sT[idx])
        ax2.barh(y8[idx], sI[idx], left=left_i, height=0.58, color=col_i, edgecolor="white", lw=0.5,
                 label="Interior ($H_I$)" if idx == 0 else None)
        ax2.text(max(sEdge[idx], 100.0) + 2.5, y8[idx], f"{sEdge[idx]:.1f}%", va="center", ha="left",
                 fontsize=7.9, fontweight="bold", color="#1A1E24")

    ax2.axvline(100.0, color="#4A525A", lw=0.9, ls="--")
    ax2.axvline(0.0, color="#2A2F36", lw=0.8)
    ax2.set_yticks(y8)
    ax2.set_yticklabels(labels8, fontsize=8.2)
    ax2.set_xlim(-12, 130)
    ax2.set_xlabel("Share of full-record shift $I_{\\mathrm{all}}$ (%)")
    ax2.set_title("Edge share (96.3%\u2013102.9%)", fontsize=9.8, pad=24)
    ax2.grid(axis="x", color=GRID_GREY, lw=0.7)
    ax2.set_axisbelow(True)
    # Place legend cleanly ABOVE panel b so zero bar or text is covered
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=3, frameon=False,
               fontsize=7.6, handlelength=1.2, columnspacing=0.9)
    add_panel_label(ax2, "b", x=-0.38, y=1.05)

    # Panel c: External full-sample contributions K_g (CEED, PNSN, BR)
    ax3 = fig.add_subplot(gs[2])
    datasets_ext = [("CEED", "California\n(CEED)"), ("PNSN", "Pacific NW\n(PNSN)"), ("BR", "Brazil\n(BR fixed)")]
    segs = [("leading", "Leading ($K_L$)", "#5A9BD4"), ("interior", "Interior ($K_I$)", CHARCOAL_A),
            ("trailing", "Trailing ($K_T$)", BLUE_B)]

    x_centers = np.arange(len(datasets_ext)) * 1.35
    bar_w = 0.16
    for di, (ds, _) in enumerate(datasets_ext):
        for si, (seg_key, seg_lbl, seg_col) in enumerate(segs):
            row_cz = e9_seg[(e9_seg["dataset"] == ds) & (e9_seg["model"] == "CZ40") & (e9_seg["segment"] == seg_key)].iloc[0]
            row_pn = e9_seg[(e9_seg["dataset"] == ds) & (e9_seg["model"] == "PhaseNet_static") & (e9_seg["segment"] == seg_key)].iloc[0]
            x0 = x_centers[di] + (si - 1) * 0.36
            ax3.bar(x0 - bar_w / 2 - 0.01, row_cz["K_g_s"], width=bar_w, color=seg_col, edgecolor="white", lw=0.5,
                    label=seg_lbl if di == 0 else None, zorder=3)
            ax3.bar(x0 + bar_w / 2 + 0.01, row_pn["K_g_s"], width=bar_w, color=seg_col, edgecolor="white",
                    hatch="///", alpha=0.80, lw=0.5, zorder=3)

    ax3.axhline(0.0, color="#2A2F36", lw=0.9)
    ax3.set_xticks(x_centers)
    ax3.set_xticklabels([d[1] for d in datasets_ext], fontsize=8.4)
    ax3.set_ylabel("Additive contribution to $\\Delta$, $K_g$ (s)")
    ax3.set_title("External position contributions", fontsize=9.8, pad=10)
    ax3.set_ylim(-1.15, 3.10)
    ax3.grid(axis="y", color=GRID_GREY, lw=0.7)
    ax3.set_axisbelow(True)

    h_seg = [mpatches.Patch(facecolor=c, label=l) for _, l, c in segs]
    h_mod = [
        mpatches.Patch(facecolor="#88929B", label="Solid: TCN (CZ)"),
        mpatches.Patch(facecolor="#88929B", hatch="///", edgecolor="white", label="Hatched: PhaseNet (static)"),
    ]
    ax3.legend(handles=h_seg + h_mod, loc="upper left", frameon=True, facecolor="white",
               edgecolor="#D8DDE3", fontsize=7.4, ncol=1)
    add_panel_label(ax3, "c", x=-0.20, y=1.05)

    fig.subplots_adjust(left=0.105, right=0.985, top=0.85, bottom=0.14)
    out = os.path.join(FIG_DIR, "Fig4.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# FIG 5: Evaluation-Weight Sensitivity, Transition Boundaries & BR LOSO (Priority Class 3)
# =============================================================================
def build_fig5():
    e9_1d = pd.read_csv(os.path.join(E9_11, "09_evaluation_weight_sensitivity", "E9_1d_trailing_weight_curve.csv"))
    e9_b = pd.read_csv(os.path.join(E9_11, "09_evaluation_weight_sensitivity", "E9_ranking_transition_boundaries.csv"))
    e9_s = pd.read_csv(os.path.join(E9_11, "09_evaluation_weight_sensitivity", "E9_predefined_weighting_scenarios.csv"))
    e11_loso = pd.read_csv(os.path.join(E9_11, "11_station_robustness", "E11_loso_fixed_grid.csv"))
    e11_ind = pd.read_csv(os.path.join(E9_11, "11_station_robustness", "E11_individual_station_performance.csv"))

    fig = plt.figure(figsize=(12.6, 5.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.05, 1.15], wspace=0.44)

    # Panel a: 1D trailing-edge weight curves Delta(p)
    ax1 = fig.add_subplot(gs[0])
    ax1.axhline(0.0, color="#2A2F36", lw=0.95, ls="--", zorder=2)

    ax1.axvline(9.78, color="#6B7280", lw=1.0, ls=":", zorder=1)
    ax1.axvline(31.56, color="#9A6B2F", lw=1.0, ls=":", zorder=1)
    ax1.text(10.8, 3.68, "BR fixed\n$W_T = 9.8\\%$", fontsize=7.6, color="#4B5563", va="top")
    ax1.text(32.6, 3.68, "BR dense\n$W_T = 31.6\\%$", fontsize=7.6, color="#8A5A1E", va="top")

    for m in PRIORITY_MODELS:
        sub = e9_1d[(e9_1d["dataset"] == "BR") & (e9_1d["model"] == m) & (e9_1d["r_mode"] == "fixed_empirical")].sort_values("p")
        st = MODEL_STYLE[m]
        ax1.plot(sub["p"].values * 100.0, sub["Delta_s"].values, color=st["color"], ls=st["ls"],
                 lw=1.8, label=st["label"], zorder=4)
        brow = e9_b[(e9_b["dataset"] == "BR") & (e9_b["model"] == m) & (e9_b["scope"] == "pooled_3seed")].iloc[0]
        if pd.notna(brow["p_star"]):
            ax1.scatter(brow["p_star"] * 100.0, 0.0, s=46, marker=st["marker"],
                        facecolor=st["color"], edgecolor="white", lw=0.8, zorder=6)

    sub_c = e9_1d[(e9_1d["dataset"] == "CEED") & (e9_1d["model"] == "C40") & (e9_1d["r_mode"] == "fixed_empirical")].sort_values("p")
    ax1.plot(sub_c["p"].values * 100.0, sub_c["Delta_s"].values, color="#6B7280", ls=":", lw=1.4,
             label="CEED TCN (C): $p^* = 11.0\\%$", zorder=3)

    ax1.set_xlim(0, 75)
    ax1.set_ylim(-2.6, 3.95)
    ax1.set_xlabel("Trailing-edge evaluation weight, $p$ (%)")
    ax1.set_ylabel("Reweighted MAE contrast, $\\Delta(p)$ (s)")
    ax1.set_title("Trailing-edge transition ($p^*$)", fontsize=9.8, pad=10)
    ax1.grid(color=GRID_GREY, lw=0.65)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D8DDE3", fontsize=7.3)
    add_panel_label(ax1, "a", x=-0.18, y=1.05)

    # Panel b: BR fixed vs BR dense standardization (all 5 primary models including Static PhaseNet)
    ax2 = fig.add_subplot(gs[1])
    import json as _json
    gap_json = os.path.join(BASE_OUT, "tables", "phasenet_gap_closures.json")
    st_dense = _json.load(open(gap_json, encoding="utf-8"))["static_phasenet_br_dense"]

    models_b = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"]
    x_pos = np.arange(len(models_b))
    w = 0.25

    vals_fix_s1, vals_den_s1, vals_den_s4 = [], [], []
    for m in models_b:
        v1 = e9_s[(e9_s["dataset"] == "BR") & (e9_s["model"] == m) & (e9_s["scenario"] == "S1_Original_protocol")].iloc[0]["Delta_MAE_s"]
        if m == "PhaseNet_static":
            v2 = st_dense["S1_Delta_s"]
            v3 = st_dense["S4_Uniform_Delta_s"]
        else:
            v2 = e9_s[(e9_s["dataset"] == "BR_dense") & (e9_s["model"] == m) & (e9_s["scenario"] == "S1_Original_protocol")].iloc[0]["Delta_MAE_s"]
            v3 = e9_s[(e9_s["dataset"] == "BR_dense") & (e9_s["model"] == m) & (e9_s["scenario"] == "S4_Uniform_in_time_real_support")].iloc[0]["Delta_MAE_s"]
        vals_fix_s1.append(v1)
        vals_den_s1.append(v2)
        vals_den_s4.append(v3)

    ax2.bar(x_pos - w, vals_fix_s1, width=w, color=CHARCOAL_A, edgecolor="white", lw=0.6, label="BR fixed ($W_T = 9.8\\%$)")
    ax2.bar(x_pos,     vals_den_s1, width=w, color=WARM_OCHRE, edgecolor="white", lw=0.6, label="BR dense raw ($W_T = 31.6\\%$)")
    ax2.bar(x_pos + w, vals_den_s4, width=w, color=BLUE_B, edgecolor="white", lw=0.6, label="BR dense $\\rightarrow$ uniform-in-time")

    ax2.axhline(0.0, color="#2A2F36", lw=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["TCN\n(C)", "TCN\n(CZ)", "TCN\n(Z)", "PhaseNet\n(static)", "PhaseNet\n(dynamic)"], fontsize=7.9)
    ax2.set_ylabel("MAE contrast, $\\Delta = B - A$ (s)")
    ax2.set_ylim(-0.15, 4.05)
    ax2.set_title("BR dense-shift reweighting", fontsize=9.8, pad=10)
    ax2.grid(axis="y", color=GRID_GREY, lw=0.65)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8DDE3", fontsize=7.3)
    add_panel_label(ax2, "b", x=-0.20, y=1.05)

    # Panel c: 13-Station BR LOSO stability + Individual stations
    ax3 = fig.add_subplot(gs[2])
    y_m = np.arange(len(PRIORITY_MODELS))[::-1]
    ax3.axvline(0.0, color="#4A525A", lw=0.95, ls="--", zorder=1)

    for mi, m in enumerate(PRIORITY_MODELS):
        sub_l = e11_loso[(e11_loso["model"] == m) & (e11_loso["subset_type"] == "loso")]
        sub_f = e11_loso[(e11_loso["model"] == m) & (e11_loso["subset_type"] == "full")].iloc[0]
        sub_i = e11_ind[(e11_ind["panel"] == "BR_fixed") & (e11_ind["model"] == m)]

        y = y_m[mi]
        ax3.scatter(sub_i["Delta_s"].values, np.full(len(sub_i), y - 0.18), s=18,
                    color="#AEB8C4", alpha=0.88, zorder=2, label="Single stations (13/13 > 0)" if mi == 0 else None)
        ittb_i = sub_i[sub_i["station_id"] == "BR.ITTB"].iloc[0]
        ax3.scatter(ittb_i["Delta_s"], y - 0.18, s=36, marker="^", facecolor=ACCENT_RED,
                    edgecolor="#7A220F", lw=0.7, zorder=4, label="BR.ITTB alone" if mi == 0 else None)

        lo, hi = sub_l["Delta_MAE_s"].min(), sub_l["Delta_MAE_s"].max()
        ax3.plot([lo, hi], [y + 0.12, y + 0.12], color=CHARCOAL_A, lw=3.8, solid_capstyle="round",
                 zorder=4, label="13-station LOSO range" if mi == 0 else None)
        ax3.scatter(sub_f["Delta_MAE_s"], y + 0.12, s=44, marker="D", facecolor="white",
                    edgecolor=CHARCOAL_A, lw=1.4, zorder=5, label="Full 13-station $\\Delta$" if mi == 0 else None)
        ittb_l = sub_l[sub_l["excluded_station"] == "BR.ITTB"].iloc[0]
        ax3.scatter(ittb_l["Delta_MAE_s"], y + 0.12, s=26, marker="x", color=ACCENT_RED, lw=1.4, zorder=6)

    ax3.set_yticks(y_m)
    ax3.set_yticklabels(["TCN (C)", "TCN (CZ)", "TCN (Z)", "PhaseNet\n(static)", "PhaseNet\n(dynamic)"], fontsize=8.2)
    ax3.set_xlim(-0.25, 5.15)
    ax3.set_ylim(-0.55, 4.65)
    ax3.set_xlabel("BR fixed-grid $\\Delta = B - A$ (s)")
    ax3.set_title("13-station BR LOSO robustness", fontsize=9.8, pad=36)
    ax3.grid(axis="x", color=GRID_GREY, lw=0.65)
    ax3.set_axisbelow(True)
    # Place legend cleanly ABOVE panel c in 2 rows so zero data points are covered!
    ax3.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
               fontsize=7.2, handletextpad=0.4, columnspacing=0.8)
    add_panel_label(ax3, "c", x=-0.30, y=1.10)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.14)
    out = os.path.join(FIG_DIR, "Fig5.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# FIG 6: Marginal L1 Geometry & 14-Threshold PhaseNet Trade-Off (Priority Class 4)
# =============================================================================
def build_fig6():
    e1 = pd.read_csv(os.path.join(V2, "E1", "E1_AB_decomposition.csv"))
    e1_m = e1[e1["seed"] == "mean3"].copy()
    e3_b = pd.read_csv(os.path.join(V2, "E3", "E3_multithreshold_bootstrap.csv"))

    fig = plt.figure(figsize=(12.0, 5.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.35], wspace=0.28)

    # Panel a: Exact Delta_M = Delta_S - Delta_G across panels
    ax1 = fig.add_subplot(gs[0])
    cases = [
        ("BR", "CZ", "BR fixed\nTCN (CZ)"),
        ("BR", "PhaseNet_restricted", "BR fixed\nPhaseNet"),
        ("CRLBD_B", "CZ", "CRLBD exp.\nTCN (CZ)"),
        ("CEED", "CZ", "California\nTCN (CZ)"),
        ("PNSN", "CZ", "Pacific NW\nTCN (CZ)"),
    ]
    y_c = np.arange(len(cases))[::-1]
    h = 0.23

    ax1.axvline(0.0, color="#2A2F36", lw=0.9)
    for ci, (pan, mod, _) in enumerate(cases):
        row = e1_m[(e1_m["panel"] == pan) & (e1_m["model"] == mod)].iloc[0]
        dM = row["Delta_B_minus_A_s"]
        dS = row["geometric_gap_s"]
        neg_dG = -row["gain_gap_s"]
        y = y_c[ci]
        ax1.barh(y + h, dS, height=h, color=WARM_OCHRE, edgecolor="white", lw=0.5,
                 label="Marginal geometry ($\\Delta S$)" if ci == 0 else None, zorder=3)
        ax1.barh(y, neg_dG, height=h, color=BLUE_B, edgecolor="white", lw=0.5,
                 label="Pairing-gain term ($-\\Delta G$)" if ci == 0 else None, zorder=3)
        ax1.barh(y - h, dM, height=h, color=CHARCOAL_A, edgecolor="white", lw=0.5,
                 label="Observed contrast ($\\Delta M = \\Delta S - \\Delta G$)" if ci == 0 else None, zorder=3)

        if pan == "BR":
            pct = 100.0 * dS / dM
            ax1.text(max(dS, dM) + 0.08, y + h, f"{pct:.1f}%", va="center", ha="left",
                     fontsize=8.0, fontweight="bold", color="#8A5A1E")

    ax1.set_yticks(y_c)
    ax1.set_yticklabels([c[2] for c in cases], fontsize=8.4)
    ax1.set_xlim(-1.65, 3.30)
    ax1.set_xlabel("MAE contrast component (s)")
    ax1.set_title("Exact L1 decomposition: $\\Delta M = \\Delta S - \\Delta G$", fontsize=9.8, pad=8)
    ax1.grid(axis="x", color=GRID_GREY, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D8DDE3", fontsize=7.5)
    add_panel_label(ax1, "a", x=-0.24, y=1.04)

    # Panel b: 2x2 sub-grid of BR 14-threshold PhaseNet four-way trade-off
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1], hspace=0.36, wspace=0.28)
    br_b = e3_b[(e3_b["panel"] == "BR") & (e3_b["scope"] == "all") & (e3_b["seed"] == "mean3")].copy()

    sub_specs = [
        ("detection_rate",        "Detection rate (%)",         100.0, "B > A (0.05\u20130.70)"),
        ("success_500ms",         "Uncond. \u2264 0.5 s (%)",   100.0, "B > A (0.05\u20130.70)"),
        ("conditional_hit_500ms", "Cond. \u2264 0.5 s hit (%)", 100.0, "A > B (0.05\u20130.70)"),
        ("conditional_MAE_s",     "Conditional MAE (s)",          1.0, "A < B (0.05\u20130.70)"),
    ]

    for si, (met, ylab, scale, note) in enumerate(sub_specs):
        ax = fig.add_subplot(gs_b[si // 2, si % 2])
        sub = br_b[br_b["metric"] == met].sort_values("tau")
        tau = sub["tau"].values
        a_v = sub["A"].values * scale
        b_v = sub["B"].values * scale

        ax.axvspan(0.75, 0.94, color="#EFECE6", alpha=0.85, zorder=0)

        mask_a = np.isfinite(a_v)
        mask_b = np.isfinite(b_v)
        ax.plot(tau[mask_a], a_v[mask_a], color=CHARCOAL_A, lw=1.6, marker="o", markersize=4.3,
                markerfacecolor="white", markeredgecolor=CHARCOAL_A, markeredgewidth=1.3,
                label="Strategy A" if si == 0 else None, zorder=4)
        ax.plot(tau[mask_b], b_v[mask_b], color=BLUE_B, lw=1.6, marker="s", markersize=4.1,
                markerfacecolor=BLUE_B, markeredgecolor=BLUE_B,
                label="Strategy B" if si == 0 else None, zorder=4)

        ax.set_xlim(0.02, 0.94)
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        ax.set_ylabel(ylab, fontsize=8.5)
        if si >= 2:
            ax.set_xlabel("Probability threshold, $\\tau$", fontsize=8.5)
        ax.set_title(note, fontsize=8.7, fontweight="bold", color="#2A2F36", pad=5)
        ax.grid(color=GRID_GREY, lw=0.6)
        ax.set_axisbelow(True)
        if si == 0:
            ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8DDE3", fontsize=7.5)
            add_panel_label(ax, "b", x=-0.24, y=1.15)
        if si == 3:
            ax.text(0.845, 3.6, "Sparse\ntail", ha="center", va="center",
                    fontsize=7.3, color="#6B5E4C")

    fig.subplots_adjust(left=0.10, right=0.985, top=0.88, bottom=0.13)
    out = os.path.join(FIG_DIR, "Fig6.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


def build_si_figures():
    shutil.copy2(os.path.join(BASELINE_MEDIA, "image5.png"), os.path.join(SI_FIG_DIR, "FigS1.png"))
    shutil.copy2(os.path.join(BASELINE_MEDIA, "image6.png"), os.path.join(SI_FIG_DIR, "FigS2.png"))

    e8 = pd.read_csv(os.path.join(V2, "E8", "E8_same_platform_ablation.csv"))
    e5 = pd.read_csv(os.path.join(V2, "E5", "E5_static_dynamic_interactions.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    regs = [("all", "Overall"), ("leading", "Leading"), ("interior", "Interior"), ("trailing", "Trailing")]
    x = np.arange(len(regs))
    w = 0.34
    ceed_h = [e8[(e8["panel"] == "CEED") & (e8["scope"] == r)].iloc[0]["K_H_s"] if r != "all"
              else e8[(e8["panel"] == "CEED") & (e8["scope"] == "all")].iloc[0]["H_s"] for r, _ in regs]
    br_h = [e8[(e8["panel"] == "BR") & (e8["scope"] == r)].iloc[0]["K_H_s"] if r != "all"
            else e8[(e8["panel"] == "BR") & (e8["scope"] == "all")].iloc[0]["H_s"] for r, _ in regs]
    ax1.bar(x - w/2, ceed_h, width=w, color=BLUE_B, label="California (CEED)")
    ax1.bar(x + w/2, br_h, width=w, color=CHARCOAL_A, label="Brazil (BR fixed)")
    ax1.axhline(0.0, color="#2A2F36", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[1] for r in regs])
    ax1.set_ylabel("Explicit-time ablation shift, $H$ (s)")
    ax1.set_title("Matched-session explicit-time shift", fontsize=9.8, pad=8)
    ax1.grid(axis="y", color=GRID_GREY, lw=0.65)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#D8DDE3")
    add_panel_label(ax1, "a", x=-0.16, y=1.04)

    panels5 = [("CRLBD_A", "CRLBD\nrest."), ("CRLBD_B", "CRLBD\nexp."), ("CEED", "CEED"), ("PNSN", "PNSN"), ("BR", "BR\nfixed")]
    x5 = np.arange(len(panels5))
    w5 = 0.25
    st_r, dy_r, dy_e = [], [], []
    for p, _ in panels5:
        r1 = e5[(e5["panel"] == p) & (e5["selection"] == "restricted_A") & (e5["region"] == "all") &
                (e5["decoder"] == "restricted") & (e5["metric"] == "MAE_s")].iloc[0]
        st_r.append(r1["Delta_static"])
        dy_r.append(r1["Delta_dynamic"])
        r2 = e5[(e5["panel"] == p) & (e5["selection"] == "expanded_B") & (e5["region"] == "all") &
                (e5["decoder"] == "restricted") & (e5["metric"] == "MAE_s")]
        dy_e.append(r2.iloc[0]["Delta_dynamic"] if len(r2) else np.nan)
    ax2.bar(x5 - w5, st_r, width=w5, color=ACCENT_RED, label="Static (restricted-A sel.)")
    ax2.bar(x5,      dy_r, width=w5, color=ACCENT_PLUM, label="Dynamic (restricted-A sel.)")
    # Only plot expanded-B bars where evaluated (CRLBD_A, CRLBD_B, BR)
    for i, v in enumerate(dy_e):
        if np.isfinite(v):
            ax2.bar(x5[i] + w5, v, width=w5, color="#B896CC", hatch="//", edgecolor="white",
                    label="Dynamic (expanded-B sel.)" if i == 0 else None)
    ax2.axhline(0.0, color="#2A2F36", lw=0.8)
    ax2.set_xticks(x5)
    ax2.set_xticklabels([p[1] for p in panels5])
    ax2.set_ylabel("PhaseNet MAE contrast, $\\Delta = B - A$ (s)")
    ax2.set_title("Static vs. dynamic cropping & selection", fontsize=9.8, pad=8)
    ax2.grid(axis="y", color=GRID_GREY, lw=0.65)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8DDE3", fontsize=7.6)
    add_panel_label(ax2, "b", x=-0.16, y=1.04)

    fig.tight_layout()
    fig.savefig(os.path.join(SI_FIG_DIR, "FigS3.png"), dpi=300)
    plt.close(fig)

    e3_b = pd.read_csv(os.path.join(V2, "E3", "E3_multithreshold_bootstrap.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.2), sharex=True)
    specs = [
        ("CEED", "detection_rate", "CEED detection (%)", 100.0),
        ("PNSN", "detection_rate", "PNSN detection (%)", 100.0),
        ("CEED", "conditional_MAE_s", "CEED conditional MAE (s)", 1.0),
        ("PNSN", "conditional_MAE_s", "PNSN conditional MAE (s)", 1.0),
    ]
    for idx, (pan, met, title, scale) in enumerate(specs):
        ax = axes[idx // 2, idx % 2]
        sub = e3_b[(e3_b["panel"] == pan) & (e3_b["scope"] == "all") & (e3_b["seed"] == "mean3") &
                   (e3_b["metric"] == met)].sort_values("tau")
        tau = sub["tau"].values
        ax.plot(tau, sub["A"].values * scale, color=CHARCOAL_A, lw=1.6, marker="o", markersize=4.5,
                markerfacecolor="white", markeredgecolor=CHARCOAL_A, label="Strategy A")
        ax.plot(tau, sub["B"].values * scale, color=BLUE_B, lw=1.6, marker="s", markersize=4.3,
                markerfacecolor=BLUE_B, label="Strategy B")
        ax.set_title(title, fontsize=9.6, pad=6)
        ax.grid(color=GRID_GREY, lw=0.6)
        ax.set_axisbelow(True)
        if idx >= 2:
            ax.set_xlabel("Probability threshold, $\\tau$")
        if idx == 0:
            ax.legend(frameon=True, facecolor="white", edgecolor="#D8DDE3")
        add_panel_label(ax, "abcd"[idx], x=-0.12, y=1.05)

    fig.tight_layout()
    fig.savefig(os.path.join(SI_FIG_DIR, "FigS4.png"), dpi=300)
    plt.close(fig)
    print("Saved SI figures FigS1.png - FigS4.png.")


if __name__ == "__main__":
    copy_baseline_methods_figures()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    build_si_figures()
    print("ALL FIGURES POLISHED AND SAVED.")
