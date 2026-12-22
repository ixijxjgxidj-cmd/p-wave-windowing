#!/usr/bin/env python3
"""Synchronize Online Resources 1-5 inside <ESIN_ROOT>\\outputs\\manuscripts\\esin_revised_final_20261223_v2\\Online_Resources\\
onto the single unified standard:
  - Canonical 10,000-draw crossed Poisson(1) bootstrap (95%, fixed Eq. (1) base weights)
  - Unified pooled 3-seed weighted quantiles (w_i / 3 forced; equal-seed w_i / (3 D_k) conditional)
  - Re-rendered FigS2.png with 10,000-draw intervals across Panels a and c
  - Clean ESM_1 (no HTTP 404 wording; synced title & official-test note)
  - Rebuilt Online_Resources_1_to_5.{md,docx,pdf}

Never modifies upstream zip, v1 directory, or frozen baselines.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"<ESIN_ROOT>")
V2_DIR = ROOT / r"outputs\manuscripts\esin_revised_final_20261223_v2"
OR_DIR = V2_DIR / "Online_Resources"
SI_10K = V2_DIR / "si_unification_10k"
BR_10K = ROOT / r"work\esin_effects_20261221\br_10k_unification"
HPC_14T = ROOT / r"work\esin_effects_20261221\hpc_rev\results\br_14threshold_10k_crossed.csv"
SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
RENDER_SCRIPT = ROOT / r"work\esin_effects_20261221\render.py"
BASE_ENGINE = ROOT / r"outputs\manuscripts\esin_v4_integrated_20261220\scripts\build_docx_deliverables.py"
SI_TEMPLATE_DOCX = ROOT / r"outputs\manuscripts\esin_v4_integrated_20261220\deliverables\SI\Online_Resources_1_to_5.docx"


def fmt(val: float, dp: int = 3, plus: bool = False) -> str:
    s = f"{val:{'+' if plus else ''}.{dp}f}"
    return s.replace("-", "−")


def fmt_ci(lo: float, hi: float, dp: int = 3, plus: bool = True) -> str:
    return f"[{fmt(lo, dp, plus)}, {fmt(hi, dp, plus)}]"


# -----------------------------------------------------------------------------
# 1. Re-render FigS2.png with unified 10,000-draw bars (Panels a, b, c)
# -----------------------------------------------------------------------------
def render_figs2_10k():
    pos10 = pd.read_csv(BR_10K / "br_dense_19positions_10k.csv", float_precision="round_trip")
    cz = pos10[pos10["model"] == "CZ40"].sort_values("position_s", ignore_index=True)
    assert len(cz) == 19 and int(cz["records"].sum()) == 37715

    br_ov = pd.read_csv(BR_10K / "br_overlapping_pairs_10k.csv", float_precision="round_trip")
    br_cz = br_ov[(br_ov["panel"] == "BR_overlap") & (br_ov["model"] == "CZ40")].iloc[0]

    arch_ov = pd.read_csv(OR_DIR / "Tables/OR4/overlapping_pairs.csv", float_precision="round_trip")
    ca_cz = arch_ov[(arch_ov["dataset"] == "California") & (arch_ov["input"] == "CZ")].iloc[0]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#222222",
        "text.color": "#1A1A1A",
        "axes.labelcolor": "#1A1A1A",
        "xtick.color": "#1A1A1A",
        "ytick.color": "#1A1A1A",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.unicode_minus": True,
    })

    BLUE = "#1E5680"
    CHARCOAL = "#222222"
    GREY = "#555555"
    GRID = "#E5E5E5"
    RULE = "#C8C8C8"

    fig = plt.figure(figsize=(7.2, 7.25), dpi=300)
    # Panels: a (top), b (middle), c (bottom) matching original FigS2 layout
    ax_a = fig.add_axes([0.115, 0.675, 0.855, 0.240])
    ax_b = fig.add_axes([0.115, 0.382, 0.855, 0.230])
    ax_c = fig.add_axes([0.115, 0.082, 0.855, 0.145])

    positions = cz["position_s"].to_numpy()
    x = np.arange(len(positions))
    leading_end, interior_end = np.searchsorted(positions, [3.0, 27.0])

    # Top strategy legend
    handles = [
        Line2D([], [], color=CHARCOAL, marker="o", mfc="white", mec=CHARCOAL, mew=1.25, ms=5.5, ls="none", label="A   Restricted training"),
        Line2D([], [], color=BLUE, marker="s", mfc=BLUE, mec=BLUE, mew=0.8, ms=5.5, ls="none", label="B   Expanded training"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.988), ncol=2, frameon=False, fontsize=8.8, handletextpad=0.35, columnspacing=1.5)

    # Panel a: MAE at 19 target positions (10,000-draw 95% CIs)
    ax_a.text(-0.115, 1.15, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", ha="left", va="baseline")
    ax_a.text(-0.082, 1.15, "Picks vs reference P arrivals in BR", transform=ax_a.transAxes, fontsize=9.8, fontweight="bold", ha="left", va="baseline")
    for border in (leading_end, interior_end):
        ax_a.axvline(border - 0.5, color="#666666", lw=0.65, ls=(0, (3, 3)), ymax=1.08, clip_on=False)
    for name, first, stop in [("Leading", 0, leading_end), ("Interior", leading_end, interior_end), ("Trailing", interior_end, len(positions))]:
        ax_a.text((first + stop - 1) / 2.0, 23.6, name, ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#4A4A4A")

    for arm, off, col, mkr, mfc in [("A", -0.17, CHARCOAL, "o", "white"), ("B", +0.17, BLUE, "s", BLUE)]:
        mean = cz[f"{arm}_s"].to_numpy()
        yerr = [mean - cz[f"{arm}_ci_low_s"].to_numpy(), cz[f"{arm}_ci_high_s"].to_numpy() - mean]
        ax_a.errorbar(x + off, mean, yerr=yerr, fmt=mkr, color=col, ecolor="#4A4A4A" if arm == "A" else BLUE,
                      mfc=mfc, mec=col, mew=1.15 if arm == "A" else 0.7, ms=4.5, elinewidth=1.0, capsize=2.4, zorder=4)
    ax_a.set_xlim(-0.65, 18.65)
    ax_a.set_ylim(0, 23)
    ax_a.set_yticks([0, 5, 10, 15, 20])
    ax_a.set_xticks([])
    ax_a.set_ylabel("Mean absolute error (s)", fontsize=8.8, labelpad=6)
    ax_a.grid(axis="y", color=GRID, lw=0.55)
    ax_a.set_axisbelow(True)
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)

    # Panel b: Mean signed timing error in BR
    ax_b.text(-0.115, 1.10, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", ha="left", va="baseline")
    ax_b.text(-0.082, 1.10, "Mean signed timing error in BR", transform=ax_b.transAxes, fontsize=9.8, fontweight="bold", ha="left", va="baseline")
    ax_b.text(1.0, 1.10, "Point means only (predicted \u2212 reference P)", transform=ax_b.transAxes, fontsize=8.5, color=GREY, ha="right", va="baseline")
    ax_b.axhline(0.0, color="#666666", lw=0.8, ls="--", zorder=2)
    for border in (leading_end, interior_end):
        ax_b.axvline(border - 0.5, color="#666666", lw=0.65, ls=(0, (3, 3)), zorder=1)
    ax_b.scatter(x - 0.17, cz["signed_A_s"].to_numpy(), s=22, marker="o", facecolor="white", edgecolor=CHARCOAL, lw=1.15, zorder=4)
    ax_b.scatter(x + 0.17, cz["signed_B_s"].to_numpy(), s=22, marker="s", facecolor=BLUE, edgecolor=BLUE, lw=0.7, zorder=4)
    ax_b.text(2.1, -8.5, "Early picks", fontsize=8.6, color="#4A4A4A", ha="left", va="center")
    ax_b.text(18.5, 13.0, "Late picks", fontsize=8.6, color="#4A4A4A", ha="right", va="center")
    ax_b.set_xlim(-0.65, 18.65)
    ax_b.set_ylim(-12.5, 21.5)
    ax_b.set_yticks([-10, -5, 0, 5, 10, 15, 20])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{v:g}" for v in positions], fontsize=8.2)
    ax_b.set_ylabel("Mean signed error (s)", fontsize=8.8, labelpad=6)
    ax_b.set_xlabel("Target P arrival time from window start (s, uneven intervals shown at equal spacing)", fontsize=8.8, labelpad=26)
    ax_b.grid(axis="y", color=GRID, lw=0.55)
    ax_b.set_axisbelow(True)
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)

    # Record count brackets below Panel b x-axis
    tr = ax_b.get_xaxis_transform()
    ax_b.text(-0.85, -0.205, "Records", fontsize=8.1, fontweight="bold", color="#4A4A4A", ha="right", va="center", transform=tr, clip_on=False)
    for _, sub in cz.groupby(cz["records"].diff().ne(0).cumsum()):
        f_i, l_i = int(sub.index[0]), int(sub.index[-1])
        ax_b.plot([f_i - 0.42, l_i + 0.42], [-0.145, -0.145], color="#666666", lw=0.75, transform=tr, clip_on=False)
        ax_b.text((f_i + l_i) / 2.0, -0.205, f"{int(sub['records'].iloc[0]):,}", fontsize=8.1, fontweight="bold", color="#4A4A4A", ha="center", va="center", transform=tr, clip_on=False)

    # Panel c: Overlapping fixed-grid pairs (California 10k, BR 10k)
    ax_c.text(-0.115, 1.18, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", ha="left", va="baseline")
    ax_c.text(-0.082, 1.18, "Repeated picks of the same arrival", transform=ax_c.transAxes, fontsize=9.8, fontweight="bold", ha="left", va="baseline")
    ax_c.text(1.0, 1.18, "Overlapping fixed-grid windows starting 15 s apart", transform=ax_c.transAxes, fontsize=8.5, color=GREY, ha="right", va="baseline")
    ax_c.set_xlim(0, 15)
    ax_c.set_xticks([0, 3, 6, 9, 12, 15])
    ax_c.set_ylim(-0.52, 1.52)
    ax_c.set_yticks([1, 0])
    ax_c.set_yticklabels(["California", "BR network"], fontsize=8.8)
    ax_c.set_xlabel("Mean absolute difference between repeated picks (s)", fontsize=8.8, labelpad=6)
    ax_c.grid(axis="x", color=GRID, lw=0.55)
    ax_c.set_axisbelow(True)
    ax_c.axhline(0.5, color=RULE, lw=0.65)
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0, pad=6)

    ov_items = [
        ("California", 1, "A", +0.18, float(ca_cz["A_s"]), float(ca_cz["A_lower_s"]), float(ca_cz["A_upper_s"]), "right"),
        ("California", 1, "B", -0.18, float(ca_cz["B_s"]), float(ca_cz["B_lower_s"]), float(ca_cz["B_upper_s"]), "right"),
        ("BR",         0, "A", +0.18, float(br_cz["A_s"]), float(br_cz["A_ci_low_s"]), float(br_cz["A_ci_high_s"]), "left"),
        ("BR",         0, "B", -0.18, float(br_cz["B_s"]), float(br_cz["B_ci_low_s"]), float(br_cz["B_ci_high_s"]), "left"),
    ]
    for _, lvl, arm, dy, ctr, lo, hi, side in ov_items:
        col = CHARCOAL if arm == "A" else BLUE
        mkr = "o" if arm == "A" else "s"
        mfc = "white" if arm == "A" else BLUE
        y = lvl + dy
        ax_c.errorbar(ctr, y, xerr=[[ctr - lo], [hi - ctr]], fmt=mkr, color=col, mfc=mfc, mec=col,
                      mew=1.2 if arm == "A" else 0.7, ms=5.2, elinewidth=1.1, capsize=3.0, zorder=4)
        if side == "right":
            ax_c.text(hi + 0.24, y, f"{ctr:.3f}", fontsize=8.6, fontweight="bold", color=col, ha="left", va="center")
        else:
            ax_c.text(lo - 0.24, y, f"{ctr:.3f}", fontsize=8.6, fontweight="bold", color=col, ha="right", va="center")

    out_png = OR_DIR / "figures/FigS2.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[FigS2] Re-rendered 10,000-draw {out_png} ({out_png.stat().st_size:,} B)")


# -----------------------------------------------------------------------------
# 2. Sync CSV tables inside v2/Online_Resources/Tables/
# -----------------------------------------------------------------------------
def sync_csv_tables():
    t_or3 = OR_DIR / "Tables/OR3"
    t_or4 = OR_DIR / "Tables/OR4"
    t_or5 = OR_DIR / "Tables/OR5"

    # Copy newly unified canonical 10,000-draw CSVs cleanly into OR3/OR4/OR5
    shutil.copy2(SI_10K / "e7_us_static_phasenet_pooled_quantiles.csv", t_or3 / "e7_us_static_phasenet_pooled_quantiles.csv")
    shutil.copy2(SI_10K / "br_6bin_positions_unified_10k.csv", t_or3 / "br_6bin_positions_unified_10k.csv")

    shutil.copy2(BR_10K / "br_overlapping_pairs_10k.csv", t_or4 / "br_overlapping_pairs_10k.csv")
    shutil.copy2(BR_10K / "br_dense_19positions_10k.csv", t_or4 / "br_dense_19positions_10k.csv")
    shutil.copy2(BR_10K / "br_dense_groups_10k.csv", t_or4 / "br_dense_groups_10k.csv")

    shutil.copy2(BR_10K / "br_marginal_geometry_10k.csv", t_or5 / "br_marginal_geometry_10k.csv")
    shutil.copy2(SI_10K / "table_s5_3_unified_10k.csv", t_or5 / "table_s5_3_unified_10k.csv")
    shutil.copy2(SI_10K / "e3_14threshold_nonbr_unified_10k.csv", t_or5 / "e3_14threshold_nonbr_unified_10k.csv")
    shutil.copy2(SI_10K / "cz_match_br_interior_unified_10k.csv", t_or5 / "cz_match_br_interior_unified_10k.csv")
    shutil.copy2(HPC_14T, t_or5 / "br_14threshold_10k_crossed.csv")

    # Also update active OR4 CSVs (BR_dense_positions.csv, BR_dense_groups.csv, overlapping_pairs.csv) to 10,000-draw CIs
    pos10 = pd.read_csv(BR_10K / "br_dense_19positions_10k.csv", float_precision="round_trip").set_index(["model", "position_s"])
    dp = pd.read_csv(t_or4 / "BR_dense_positions.csv", float_precision="round_trip")
    for idx, r in dp.iterrows():
        mkey = f"{r['input']}40"
        if (mkey, r["position_s"]) in pos10.index:
            nw = pos10.loc[(mkey, r["position_s"])]
            dp.loc[idx, ["A_lower_s", "A_upper_s", "B_lower_s", "B_upper_s", "B_minus_A_lower_s", "B_minus_A_upper_s"]] = [
                nw["A_ci_low_s"], nw["A_ci_high_s"], nw["B_ci_low_s"], nw["B_ci_high_s"], nw["Delta_ci_low_s"], nw["Delta_ci_high_s"]
            ]
            if "replicates" in dp.columns:
                dp.loc[idx, "replicates"] = 10000
    dp.to_csv(t_or4 / "BR_dense_positions.csv", index=False, float_format="%.17g", lineterminator="\n")

    grp10 = pd.read_csv(BR_10K / "br_dense_groups_10k.csv", float_precision="round_trip").set_index(["model", "regime"])
    dg = pd.read_csv(t_or4 / "BR_dense_groups.csv", float_precision="round_trip")
    for idx, r in dg.iterrows():
        mkey = f"{r['input']}40"
        if (mkey, r["regime"]) in grp10.index:
            nw = grp10.loc[(mkey, r["regime"])]
            dg.loc[idx, ["A_lower_s", "A_upper_s", "B_lower_s", "B_upper_s", "B_minus_A_lower_s", "B_minus_A_upper_s"]] = [
                nw["A_ci_low_s"], nw["A_ci_high_s"], nw["B_ci_low_s"], nw["B_ci_high_s"], nw["Delta_ci_low_s"], nw["Delta_ci_high_s"]
            ]
            if "replicates" in dg.columns:
                dg.loc[idx, "replicates"] = 10000
    dg.to_csv(t_or4 / "BR_dense_groups.csv", index=False, float_format="%.17g", lineterminator="\n")

    ov10 = pd.read_csv(BR_10K / "br_overlapping_pairs_10k.csv", float_precision="round_trip").set_index(["panel", "model"])
    ov = pd.read_csv(t_or4 / "overlapping_pairs.csv", float_precision="round_trip")
    for idx, r in ov.iterrows():
        if r["dataset"] == "BR" and r["input"] in ("C", "CZ"):
            nw = ov10.loc[("BR_overlap", f"{r['input']}40")]
            ov.loc[idx, ["A_lower_s", "A_upper_s", "B_lower_s", "B_upper_s", "B_minus_A_lower_s", "B_minus_A_upper_s"]] = [
                nw["A_ci_low_s"], nw["A_ci_high_s"], nw["B_ci_low_s"], nw["B_ci_high_s"], nw["Delta_ci_low_s"], nw["Delta_ci_high_s"]
            ]
            if "replicates" in ov.columns:
                ov.loc[idx, "replicates"] = 10000
    ov.to_csv(t_or4 / "overlapping_pairs.csv", index=False, float_format="%.17g", lineterminator="\n")

    # Update OR3 position_results.csv BR rows to canonical 10,000 draws
    pos6 = pd.read_csv(SI_10K / "br_6bin_positions_unified_10k.csv", float_precision="round_trip").set_index(["input", "bin_id"])
    pr = pd.read_csv(t_or3 / "position_results.csv", float_precision="round_trip")
    for idx, r in pr.iterrows():
        if r["dataset"] == "BR" and (r["input"], int(r["bin_id"])) in pos6.index:
            nw = pos6.loc[(r["input"], int(r["bin_id"]))]
            pr.loc[idx, ["lower_s", "upper_s", "replicates", "interval_source"]] = [
                nw["lower_s"], nw["upper_s"], 10000, "Unified 10,000-draw crossed Poisson(1) fixed-base-weight bootstrap (seed 2026121702)"
            ]
    pr.to_csv(t_or3 / "position_results.csv", index=False, float_format="%.17g", lineterminator="\n")

    print("[CSVs] Synced and updated all unified 10,000-draw & pooled-quantile CSVs in v2/Online_Resources/Tables/.")


# -----------------------------------------------------------------------------
# 3. Update ESM_1, ESM_3, ESM_4, ESM_5 guides + rebuild combined Online Resources
# -----------------------------------------------------------------------------
def replace_checked(text: str, old: str, new: str, label: str) -> str:
    assert old in text, f"Missing target [{label}]: {old[:100]}"
    return text.replace(old, new, 1)


def update_guides_and_build_si():
    # Always start from clean original guides inside OR zip so script is 100% idempotent
    import zipfile
    or_zip = ROOT / r"outputs\esin_public_release_20261222\zenodo_data\esin-online-resources-1-to-5-v1.0.0.zip"
    with zipfile.ZipFile(or_zip) as _z:
        for _fn in ("ESM_1_Guide.md", "ESM_2_Guide.md", "ESM_3_Guide.md", "ESM_4_Guide.md", "ESM_5_Guide.md"):
            (OR_DIR / _fn).write_bytes(_z.read(f"Online_Resources/{_fn}"))

    # Load verified unified tables for programmatic substitution
    b1 = pd.read_csv(SI_10K / "e7_us_static_phasenet_pooled_quantiles.csv", float_precision="round_trip")
    b2 = pd.read_csv(SI_10K / "table_s5_3_unified_10k.csv", float_precision="round_trip").set_index(["panel", "model"])
    b4 = pd.read_csv(SI_10K / "cz_match_br_interior_unified_10k.csv", float_precision="round_trip").set_index("estimand")
    s43 = pd.read_csv(BR_10K / "br_overlapping_pairs_10k.csv", float_precision="round_trip").set_index(["panel", "model"])
    s52 = pd.read_csv(BR_10K / "br_marginal_geometry_10k.csv", float_precision="round_trip").query("seed == 'mean3'").set_index(["panel", "model"])
    dg10 = pd.read_csv(BR_10K / "br_dense_groups_10k.csv", float_precision="round_trip").set_index(["model", "regime"])

    # --- ESM_1_Guide.md ---
    g1_path = OR_DIR / "ESM_1_Guide.md"
    g1 = g1_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    g1 = replace_checked(
        g1,
        "All 67,727 official test records remained untouched.",
        "All 67,727 official test records were excluded from training, validation, and model design and evaluated once without retraining or adjustment using the 30 fixed primary checkpoints (Table 3b).",
        "ESM1 official test",
    )
    g1 = replace_checked(
        g1,
        "The upstream Hugging Face archive changed after download, and its historical revision endpoint returned HTTP 404 when queried. Provenance therefore relies on the two regional archives and saved event metadata.",
        "The 2025 subset was downloaded from Hugging Face (`AI4EPS/CEED`), and provenance records both the Hugging Face dataset release and the two contributing regional earthquake data centers.",
        "ESM1 remove HTTP 404",
    )
    g1_path.write_text(g1, encoding="utf-8")

    # --- ESM_3_Guide.md ---
    g3_path = OR_DIR / "ESM_3_Guide.md"
    g3 = g3_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    g3 = replace_checked(
        g3,
        "**Historical within-earthquake normalization (archived for provenance).** Earlier US transfer scripts (`E7_phasenet_external_bootstrap.csv`, `E8_ablation_bootstrap.csv`, `E3_multithreshold_bootstrap.csv`) counted each represented record once weighted by its station multiplier, assigning window mass $u_e v_s/(D_e W_{er})$ where $D_e$ sums those counts within earthquake $e$. All primary tables and figures in this revision (Table 4, all seven rows of Fig. 3b, Tables S3.2–S3.3, and Table S5.7) have been recomputed from saved window-level predictions onto the unified 10,000-draw fixed-base-weight schedule so that every network and row shares one consistent rule.",
        "**Unified schedule across all main and supplementary tables.** All reported intervals in the main manuscript and Online Resources 3–5 (Tables 3–5, Figs. 3–6, Tables S3.1–S3.3, Table S4.3, Tables S5.2–S5.3, Tables S5.5–S5.7, BR 19-position curves and overlapping pairs in Fig. S2, BR 6-bin position summaries, and the matched-session CZ BR conditional interior check) use the unified 10,000-draw fixed-base-weight crossed schedule so that every network, model, and sensitivity table shares one consistent resampling rule.",
        "ESM3 unified schedule intro",
    )
    g3 = replace_checked(
        g3,
        "- **Unified 10,000 crossed draws with fixed base weights.** The 126 tests, CRLBD contrasts in Sections 4.1–4.2 and Tables S3.1–S3.2, all rows of Table 4, all seven rows of Fig. 3b, Fig. 4a, Tables S3.2, S3.3 and S5.7, BR distance–SNR groups, reweighting (including unconditional $p^*$ intervals), station omissions, and the BR matched-detection-rate curves and discrete pairs (Fig. 6c; Table S5.5c). The canonical PCG64 seeds are 2026121701 (CRLBD), 2026121702 (BR), 2026121703 (CEED) and 2026121704 (PNSN). Each within-station interval uses earthquake counts alone.\n"
        "- **Retained legacy series.** The BR marginal-geometry intervals (Table S5.2), 14-threshold fixed-$\\tau$ Table S5.5a–b bootstrap (`BR_threshold_intervals.csv`), overlapping-pair BR intervals (Table S4.3) and Fig. S2 retain the original 2,000 crossed draws with fixed base weights (`br_14threshold_10k_crossed.csv` additionally provides the 10,000-draw fixed-$\\tau$ series on BR). The six BR C position intervals use PCG64 seeds 2026121306–2026121311.\n"
        "- **Earlier CRLBD series.** `old_vs_crossed_intervals.csv` pairs the historical and current limits. `older_E5_event_paired_intervals.csv` and `older_E8_event_paired_intervals.csv` retain 5,000-draw earthquake-only results at 95% and 97.5%. The historical geometry and threshold summaries in Online Resource 5 identify their original levels. The 10,000-draw CRLBD comparisons use the same earthquake and station counts for the two evaluation windows.",
        "- **Unified 10,000 crossed draws with fixed base weights.** All active main-text and supplementary interval tables use canonical PCG64 seeds 2026121701 (CRLBD), 2026121702 (BR), 2026121703 (CEED), and 2026121704 (PNSN), covering the 126-test Holm family, CRLBD development and official-test contrasts (Tables 3a–b, S3.1–S3.2), external contrasts (Table 4, Fig. 3b, Tables S3.2–S3.3, S5.7), BR distance–SNR groups (Fig. S1), reweighting and unconditional $p^*$ intervals (Table 5), station omissions (Fig. 5c), BR 19-position curves and overlapping pairs (Table S4.3, Fig. S2), BR 6-bin position summaries (`br_6bin_positions_unified_10k.csv`), marginal-geometry decompositions (Tables S5.2–S5.3), 14-threshold and matched-detection PhaseNet curves across all five panels (Tables S5.5–S5.6), and the matched-session CZ BR conditional interior check (`cz_match_br_interior_unified_10k.csv`). Each within-station interval uses 10,000 earthquake-only Poisson draws. The 10,000-draw CRLBD comparisons share identical earthquake and station counts across paired evaluation windows.\n"
        "- **Archived provenance files.** Historical comparison files (`old_vs_crossed_intervals.csv`, `older_E5_event_paired_intervals.csv`, `older_E8_event_paired_intervals.csv`) remain in the table directory for provenance only alongside the unified 10,000-draw outputs.",
        "ESM3 schedules bullets",
    )

    # Update U.S. static PhaseNet pooled w_i/3 quantiles in ESM_3 Section 5 + Table S3.4
    q_ceed_all = b1[(b1["panel"] == "CEED") & (b1["scope"] == "all") & (b1["decoder"] == "restricted")].iloc[0]
    q_pnsn_all = b1[(b1["panel"] == "PNSN") & (b1["scope"] == "all") & (b1["decoder"] == "restricted")].iloc[0]
    q_ceed_lead = b1[(b1["panel"] == "CEED") & (b1["scope"] == "leading") & (b1["decoder"] == "restricted")].iloc[0]
    q_pnsn_lead = b1[(b1["panel"] == "PNSN") & (b1["scope"] == "leading") & (b1["decoder"] == "restricted")].iloc[0]
    q_ceed_t30 = b1[(b1["panel"] == "CEED") & (b1["scope"] == "all") & (b1["decoder"] == "threshold")].iloc[0]
    q_pnsn_t30 = b1[(b1["panel"] == "PNSN") & (b1["scope"] == "all") & (b1["decoder"] == "threshold")].iloc[0]

    g3 = replace_checked(
        g3,
        "In CEED, Q95 fell from 10.340 to 5.898 s and the forced 0.5 s hit rate rose from 78.29% to 88.94%. Errors over 5 s fell from 8.95% to 5.44%.\n\n"
        "In PNSN, Q95 fell from 8.500 to 5.023 s and the hit rate rose from 78.30% to 86.99%. Errors over 5 s fell from 8.91% to 4.98%. The US static PhaseNet series averages the three seed-specific quantiles. The reweighted distributions in Online Resource 4 pool errors with weight $w'_i/3$ before taking quantiles.",
        f"In CEED, pooled $w_i/3$ Q95 fell from {q_ceed_all['pooled_A_Q95_s']:.3f} to {q_ceed_all['pooled_B_Q95_s']:.3f} s and the forced 0.5 s hit rate rose from 78.29% to 88.94%. Errors over 5 s fell from 8.95% to 5.44%.\n\n"
        f"In PNSN, pooled $w_i/3$ Q95 fell from {q_pnsn_all['pooled_A_Q95_s']:.3f} to {q_pnsn_all['pooled_B_Q95_s']:.3f} s and the hit rate rose from 78.30% to 86.99%. Errors over 5 s fell from 8.91% to 4.98%. All forced-pick quantiles across Online Resources 3 and 4 pool three-seed errors at weight $w_i/3$ (or reweighted $w'_i/3$), and thresholded conditional quantiles pool detected-window errors at equal-seed normalized weights $w_i/(3 D_k)$ (`e7_us_static_phasenet_pooled_quantiles.csv`).",
        "ESM3 US static PhaseNet pooled Q95",
    )
    g3 = replace_checked(
        g3,
        "At the leading edge, Q95 rose from 23.41 to 27.21 s in CEED and from 21.76 to 27.84 s in PNSN.",
        f"At the leading edge, pooled $w_i/3$ Q95 rose from {q_ceed_lead['pooled_A_Q95_s']:.2f} to {q_ceed_lead['pooled_B_Q95_s']:.2f} s in CEED and from {q_pnsn_lead['pooled_A_Q95_s']:.2f} to {q_pnsn_lead['pooled_B_Q95_s']:.2f} s in PNSN.",
        "ESM3 leading edge Q95",
    )
    g3 = replace_checked(
        g3,
        "| CEED (141,842) | Conditional MAE / MedAE / Q95 (s) | 0.479 / 0.040 / 1.382 | 0.441 / 0.034 / 0.629 | −0.038 / −0.006 / −0.753 |",
        f"| CEED (141,842) | Conditional MAE / MedAE / Q95 (s) | 0.479 / {q_ceed_t30['pooled_A_MedAE_s']:.3f} / {q_ceed_t30['pooled_A_Q95_s']:.3f} | 0.441 / {q_ceed_t30['pooled_B_MedAE_s']:.3f} / {q_ceed_t30['pooled_B_Q95_s']:.3f} | −0.038 / {fmt(q_ceed_t30['delta_pooled_MedAE_s'], 3, True)} / {fmt(q_ceed_t30['delta_pooled_Q95_s'], 3, True)} |",
        "ESM3 Table S3.4 CEED",
    )
    g3 = replace_checked(
        g3,
        "| PNSN (71,508) | Conditional MAE / MedAE / Q95 (s) | 0.433 / 0.050 / 1.203 | 0.429 / 0.043 / 0.927 | −0.004 / −0.007 / −0.277 |",
        f"| PNSN (71,508) | Conditional MAE / MedAE / Q95 (s) | 0.433 / {q_pnsn_t30['pooled_A_MedAE_s']:.3f} / {q_pnsn_t30['pooled_A_Q95_s']:.3f} | 0.429 / {q_pnsn_t30['pooled_B_MedAE_s']:.3f} / {q_pnsn_t30['pooled_B_Q95_s']:.3f} | −0.004 / {fmt(q_pnsn_t30['delta_pooled_MedAE_s'], 3, True)} / {fmt(q_pnsn_t30['delta_pooled_Q95_s'], 3, True)} |",
        "ESM3 Table S3.4 PNSN",
    )
    g3 = replace_checked(
        g3,
        "- `E10_all_subsets_summary.csv` and `E10_full_record_additive_decomposition.csv`: matched comparisons and shares. `E7_phasenet_external_summary.csv` and `E7_phasenet_external_bootstrap.csv` retain the historical within-earthquake-normalized external static PhaseNet series. Online Resource 5 contains the joint static and dynamic estimates.",
        "- `E10_all_subsets_summary.csv` and `E10_full_record_additive_decomposition.csv`: matched comparisons and shares. `e7_us_static_phasenet_pooled_quantiles.csv` and `br_6bin_positions_unified_10k.csv` provide unified pooled-$w_i/3$ U.S. static PhaseNet quantiles and canonical 10,000-draw BR 6-bin position intervals. Online Resource 5 contains the joint static and dynamic estimates.",
        "ESM3 CSV directory",
    )
    g3_path.write_text(g3, encoding="utf-8")

    # --- ESM_4_Guide.md ---
    g4_path = OR_DIR / "ESM_4_Guide.md"
    g4 = g4_path.read_text(encoding="utf-8").replace("\r\n", "\n")

    g_lead = dg10.loc[("CZ40", "dense_19offset_leading_edge_[1,2]")]
    g_int = dg10.loc[("CZ40", "dense_19offset_interior_[3,27)")]
    g_tail = dg10.loc[("CZ40", "dense_19offset_tail_[27,29.5]")]
    g4 = replace_checked(
        g4,
        "We recropped 1,986 BR records at 19 targets (37,715 windows, 961 earthquakes). For CZ, at 1 and 2 s the MAE rose from 13.997 to 18.207 s, a conditional difference of +4.210 s [+1.539, +6.612]. At interior targets (3–26.5 s) it rose from 6.844 to 9.239 s, a difference of +2.395 s [+1.692, +3.134]. At trailing targets (27–29.5 s) it fell from 8.051 to 4.386 s, a difference of −3.665 s [−5.283, −1.585]. Intervals use the original 2,000 crossed draws.",
        f"We recropped 1,986 BR records at 19 targets (37,715 windows, 961 earthquakes). For CZ, at 1 and 2 s the MAE rose from 13.997 to 18.207 s, a conditional difference of +4.210 s {fmt_ci(g_lead['Delta_ci_low_s'], g_lead['Delta_ci_high_s'])}. At interior targets (3–26.5 s) it rose from 6.844 to 9.239 s, a difference of +2.395 s {fmt_ci(g_int['Delta_ci_low_s'], g_int['Delta_ci_high_s'])}. At trailing targets (27–29.5 s) it fell from 8.051 to 4.386 s, a difference of −3.665 s {fmt_ci(g_tail['Delta_ci_low_s'], g_tail['Delta_ci_high_s'])}. Intervals use the unified 10,000 crossed draws (`br_dense_groups_10k.csv`).",
        "ESM4 BR dense groups 10k",
    )

    # Update Table S4.3 BR rows to 10,000 draws
    s43_map = [
        ("| BR 15 s (5,792 / 1,292) | CZ (40 epochs) | 11.448 | 12.920 | +1.472 [+0.775, +2.123] |", ("BR_overlap", "CZ40")),
        ("| BR 15 s (5,792 / 1,292) | C (40 epochs) | 10.038 | 11.812 | +1.774 [+1.217, +2.375] |", ("BR_overlap", "C40")),
        ("| BR 15 s (5,792 / 1,292) | Static PhaseNet | 12.716 | 13.056 | +0.340 [−0.040, +0.746] |", ("BR_overlap", "Static_PhaseNet_restricted")),
        ("| BR 15 s (5,792 / 1,292) | Dynamic PhaseNet | 12.827 | 13.797 | +0.971 [+0.417, +1.599] |", ("BR_overlap", "Dynamic_PhaseNet_restricted")),
        ("| BR dense (35,729 / 961) | Static PhaseNet | 9.436 | 9.578 | +0.142 [−0.209, +0.501] |", ("BR_dense_overlap", "Static_PhaseNet_restricted")),
        ("| BR dense (35,729 / 961) | Dynamic PhaseNet | 9.186 | 10.004 | +0.818 [+0.549, +1.119] |", ("BR_dense_overlap", "Dynamic_PhaseNet_restricted")),
    ]
    for old_line, (pan, mod) in s43_map:
        r = s43.loc[(pan, mod)]
        prefix = old_line.rsplit("|", 2)[0]
        new_line = f"{prefix}| {fmt(r['Delta_s'], 3, True)} {fmt_ci(r['Delta_ci_low_s'], r['Delta_ci_high_s'])} |"
        g4 = replace_checked(g4, old_line, new_line, f"Table S4.3 {pan} {mod}")

    g4 = replace_checked(
        g4,
        "*Note.* Limits are pointwise 95% crossed intervals (10,000 draws for CEED; 2,000 for BR).",
        "*Note.* Limits are pointwise 95% crossed intervals (10,000 draws across all panels; `br_overlapping_pairs_10k.csv`).",
        "ESM4 Table S4.3 note",
    )
    g4 = replace_checked(
        g4,
        "- **Fig. S2** shows 40-epoch CZ timing and drift. Panel a uses 2,000 BR draws. Panel b gives signed means. Panel c compares the 15 s pairs in CEED and BR. Table S4.3 adds PhaseNet.",
        "- **Fig. S2** shows 40-epoch CZ timing and drift. Panel a uses 10,000 BR draws. Panel b gives signed means. Panel c compares the 15 s pairs in CEED and BR (10,000 draws each). Table S4.3 adds PhaseNet.",
        "ESM4 Fig S2 bullet",
    )
    g4 = replace_checked(
        g4,
        "**Fig. S2** Repeated picks for 40-epoch CZ. **(a)** MAE on 37,715 BR windows at 19 target positions. Bars show 95% pointwise crossed intervals (2,000 draws). **(b)** Mean signed error, pick minus reference, at each position. Targets are equally spaced on the plot. **(c)** Mean absolute drift for pairs 15 s apart in CEED (70,562 pairs, 10,000 draws) and BR (5,792 pairs, 2,000 draws). Bars show 95% pointwise crossed intervals.",
        "**Fig. S2** Repeated picks for 40-epoch CZ. **(a)** MAE on 37,715 BR windows at 19 target positions. Bars show 95% pointwise crossed intervals (10,000 draws). **(b)** Mean signed error, pick minus reference, at each position. Targets are equally spaced on the plot. **(c)** Mean absolute drift for pairs 15 s apart in CEED (70,562 pairs, 10,000 draws) and BR (5,792 pairs, 10,000 draws). Bars show 95% pointwise crossed intervals.",
        "ESM4 Fig S2 caption",
    )
    g4_path.write_text(g4, encoding="utf-8")

    # --- ESM_5_Guide.md ---
    g5_path = OR_DIR / "ESM_5_Guide.md"
    g5 = g5_path.read_text(encoding="utf-8").replace("\r\n", "\n")

    g5 = replace_checked(
        g5,
        "For `CZ`, the distance-from-center gap equals `+2.435 s` (`[+1.873, +3.044] s`) and the interior share gap equals `-42.71 pp` (`[-51.26, -35.11] pp`).",
        "For `CZ`, the distance-from-center gap equals `+2.435 s` (`[+1.864, +3.037] s`) and the interior share gap equals `-42.71 pp` (`[-51.20, -34.93] pp`).",
        "ESM5 L34 position CIs 10k",
    )

    # Rebuild Table S5.2 rows directly from verified 10,000-draw br_marginal_geometry_10k.csv
    s52_specs = [
        ("BR_fixed", "CZ", "`BR_fixed` `CZ` (`CZ40`)"),
        ("BR_fixed", "C", "`BR_fixed` `C` (`C40`)"),
        ("BR_fixed", "Z", "`BR_fixed` `Z` (`Z40`)"),
        ("BR_fixed", "CZ_static", "`BR_fixed` `CZ_static`"),
        ("BR_fixed", "CZ_match", "`BR_fixed` `CZ_match`"),
        ("BR_fixed", "C_no_time", "`BR_fixed` `C_no_time`"),
        ("BR_fixed", "CZ_no_time", "`BR_fixed` `CZ_no_time`"),
        ("BR_fixed", "PhaseNet_full", "`BR_fixed` `PhaseNet_full`"),
        ("BR_fixed", "PhaseNet_restricted", "`BR_fixed` `PhaseNet_restricted`"),
        ("BR_fixed", "PhaseNet_250", "`BR_fixed` `PhaseNet_250`"),
        ("BR_fixed", "Dynamic_PhaseNet_restricted", "`BR_fixed` Dynamic PhaseNet (`restricted`)"),
        ("BR_dense", "CZ", "`BR_dense` `CZ` (`CZ40`)"),
        ("BR_dense", "C", "`BR_dense` `C` (`C40`)"),
        ("BR_dense", "Z", "`BR_dense` `Z` (`Z40`)"),
        ("BR_dense", "Dynamic_PhaseNet_restricted", "`BR_dense` Dynamic PhaseNet (`restricted`)"),
    ]
    new_s52_lines = [
        "| Panel and model | $\\Delta M$ [95% CI] | $\\Delta S$ [95% CI] | $\\Delta S_{\\text{rad}}$ [95% CI] | $\\Delta S_{\\text{dir}}$ [95% CI] | $\\Delta G$ [95% CI] | $\\Delta S / \\Delta M$ |",
        "|---|---|---|---|---|---|---:|",
    ]
    for pan, mod, label in s52_specs:
        r = s52.loc[(pan, mod)]
        new_s52_lines.append(
            f"| {label} | {fmt(r['dM_s'], 3, True)} {fmt_ci(r['dM_ci_low_s'], r['dM_ci_high_s'])} "
            f"| {fmt(r['dS_s'], 3, True)} {fmt_ci(r['dS_ci_low_s'], r['dS_ci_high_s'])} "
            f"| {fmt(r['dS_rad_s'], 3, True)} {fmt_ci(r['dS_rad_ci_low_s'], r['dS_rad_ci_high_s'])} "
            f"| {fmt(r['dS_dir_s'], 3, True)} {fmt_ci(r['dS_dir_ci_low_s'], r['dS_dir_ci_high_s'])} "
            f"| {fmt(r['dG_s'], 3, True)} {fmt_ci(r['dG_ci_low_s'], r['dG_ci_high_s'])} "
            f"| {r['dS_over_dM_pct']:.1f}% |"
        )
    s52_block_pat = re.compile(
        r"\| Panel and model \| \$\\Delta M\$ \[95% CI\].*?(?=\n\n\*Note\.\* The intervals use 2,000 crossed draws)",
        re.S,
    )
    assert s52_block_pat.search(g5), "Table S5.2 block not found"
    g5 = s52_block_pat.sub(lambda _m: "\n".join(new_s52_lines), g5, count=1)

    g5 = replace_checked(
        g5,
        "*Note.* The intervals use 2,000 crossed draws with fixed base weights. For each draw the marginal risk uses that draw’s weights for picks and references. The dense geometry and decoder series use separate multiplier schedules, giving the same point estimate with slightly different endpoints.",
        "*Note.* All intervals use the unified 10,000-draw fixed-base-weight crossed schedule (canonical BR seed 2026121702; `br_marginal_geometry_10k.csv`). For each draw, the marginal risk uses that draw's weights for picks and references.",
        "ESM5 Table S5.2 note",
    )

    # Update Table S5.3 rows with unified 10,000-draw fixed-base crossed 95% CIs
    def b2_ci(pan: str, mod: str, dp: int = 3) -> str:
        r = b2.loc[(pan, mod)]
        return f"{fmt(r['dM_s'], dp, True)} {fmt_ci(r['dM_ci_low_s'], r['dM_ci_high_s'])}"

    s53_reps = [
        (
            "| `CRLBD_B` | `CZ` / `C` / `Z` | −0.540 [−0.632, −0.456] / −0.630 [−0.719, −0.543] / −0.493 [−0.579, −0.408] | +0.261 / +0.381 / +0.276 | +0.800 / +1.011 / +0.769 |",
            f"| `CRLBD_B` | `CZ` / `C` / `Z` | {b2_ci('CRLBD_B','CZ')} / {b2_ci('CRLBD_B','C')} / {b2_ci('CRLBD_B','Z')} | +0.261 / +0.381 / +0.276 | +0.800 / +1.011 / +0.769 |",
        ),
        (
            "| `CRLBD_B` | `CZ_static` / `CZ_match` | −0.562 [−0.652, −0.479] / −0.575 [−0.670, −0.488] | +0.262 / +0.268 | +0.824 / +0.843 |",
            f"| `CRLBD_B` | `CZ_static` / `CZ_match` | {b2_ci('CRLBD_B','CZ_static')} / {b2_ci('CRLBD_B','CZ_match')} | +0.262 / +0.268 | +0.824 / +0.843 |",
        ),
        (
            "| `CRLBD_B` | `C_no_time` / `CZ_no_time` | −0.617 [−0.711, −0.528] / −0.408 [−0.485, −0.334] | +0.397 / +0.246 | +1.014 / +0.653 |",
            f"| `CRLBD_B` | `C_no_time` / `CZ_no_time` | {b2_ci('CRLBD_B','C_no_time')} / {b2_ci('CRLBD_B','CZ_no_time')} | +0.397 / +0.246 | +1.014 / +0.653 |",
        ),
        (
            "| `CRLBD_B` | `PhaseNet_full` / `PhaseNet_restricted` / `PhaseNet_250` | −0.498 [−0.571, −0.426] / −0.499 [−0.572, −0.428] / −0.501 [−0.572, −0.429] | +0.319 / +0.320 / +0.322 | +0.817 / +0.819 / +0.823 |",
            f"| `CRLBD_B` | `PhaseNet_full` / `PhaseNet_restricted` / `PhaseNet_250` | {b2_ci('CRLBD_B','PhaseNet_full')} / {b2_ci('CRLBD_B','PhaseNet_restricted')} / {b2_ci('CRLBD_B','PhaseNet_250')} | +0.319 / +0.320 / +0.322 | +0.817 / +0.819 / +0.823 |",
        ),
        (
            "| `CRLBD_B` | Dynamic PhaseNet (restricted) | −0.506 | +0.317 | +0.823 |",
            f"| `CRLBD_B` | Dynamic PhaseNet (restricted) | {b2_ci('CRLBD_B','Dynamic_PhaseNet_restricted')} | +0.317 | +0.823 |",
        ),
        (
            "| `CEED` | `CZ` / `C` / `Z` | −0.837 [−0.934, −0.781] / −0.138 [−0.209, −0.091] / −0.728 [−0.807, −0.676] | +0.316 / +0.382 / +0.287 | +1.153 / +0.520 / +1.015 |",
            f"| `CEED` | `CZ` / `C` / `Z` | {b2_ci('CEED','CZ')} / {b2_ci('CEED','C')} / {b2_ci('CEED','Z')} | +0.316 / +0.382 / +0.287 | +1.153 / +0.520 / +1.015 |",
        ),
        (
            "| `CEED` | Earlier `C_no_time` / Dynamic PhaseNet | +0.4545 [+0.382, +0.512] / −0.395 | +0.457 / +0.403 | +0.002 / +0.798 |",
            f"| `CEED` | Earlier `C_no_time` / Dynamic PhaseNet | {b2_ci('CEED','C_no_time', 4)} / {b2_ci('CEED','Dynamic_PhaseNet_restricted')} | +0.457 / +0.403 | +0.002 / +0.798 |",
        ),
        (
            "| `PNSN` | `CZ` / `C` / `Z` | −0.621 [−0.707, −0.545] / −0.367 [−0.459, −0.285] / −0.535 [−0.618, −0.459] | +0.096 / +0.350 / +0.196 | +0.717 / +0.717 / +0.731 |",
            f"| `PNSN` | `CZ` / `C` / `Z` | {b2_ci('PNSN','CZ')} / {b2_ci('PNSN','C')} / {b2_ci('PNSN','Z')} | +0.096 / +0.350 / +0.196 | +0.717 / +0.717 / +0.731 |",
        ),
    ]
    for old_l, new_l in s53_reps:
        g5 = replace_checked(g5, old_l, new_l, f"Table S5.3 {old_l[:40]}")

    g5 = replace_checked(
        g5,
        "*Note.* Intervals in this table concern the MAE differences in the original marginal-risk series. CRLBD used 5,000 paired draws of earthquakes (97.5%); CEED and PNSN used 10,000 crossed draws (95%). The earlier conventional fit without time differs from the one in the matched C session in Table S5.7. The 95% crossed contrasts for both PhaseNet decoders and the matched-session analyses are in `crossed_results.csv` (Online Resource 3). Archived keys `CZ_static` and `CZ_match` denote Full CZ (matched session) and CZ, interior-augmented B (halved edge weight), respectively.",
        "*Note.* All 95% intervals use the unified 10,000-draw fixed-base-weight crossed schedule (canonical PCG64 seeds 2026121701 for CRLBD, 2026121703 for CEED, and 2026121704 for PNSN; `table_s5_3_unified_10k.csv`). The earlier conventional fit without time differs from the matched C session in Table S5.7. Complete CRLBD contrasts for both PhaseNet decoders and the matched-session analyses appear in `crossed_results.csv` (Online Resource 3). Archived keys `CZ_static` and `CZ_match` denote Full CZ (matched session) and CZ, interior-augmented B (halved edge weight), respectively.",
        "ESM5 Table S5.3 note",
    )

    # Update Section 3 thresholded prose & Table S5.5 / S5.6 notes to unified 10,000 draws
    g5 = replace_checked(
        g5,
        "We used the same definition for conditional medians and Q95, averaging the three seed-specific quantiles.",
        "Conditional medians and Q95 pool detected-window errors across seeds at equal-seed normalized weights $w_i / (3 D_k)$ (Table S3.4).",
        "ESM5 L103 conditional quantiles",
    )
    g5 = replace_checked(
        g5,
        "Detection intervals were positive through 0.70 and success intervals through 0.60. The latter interval at 0.60 was [+0.13, +0.83] percentage points. At 0.30 the conditional hit difference was −5.42 [−14.08, +0.03] points. Its intervals at 0.15 and 0.45 were [−10.48, −0.11] and [−23.25, −0.33] points. The conditional MAE intervals included zero at 0.45 [−0.200, +2.894] and 0.70 [−0.263, +10.360] s.\n\n"
        "For dynamic PhaseNet the four directions coincided at 0.10, 0.15 and 0.70. At 0.30, B minus A was +0.84 [−1.17, +2.71] percentage points for detection, −0.21 [−1.03, +0.46] for unconditional success and −6.71 [−16.38, −0.84] for conditional hit rate. The conditional MAE difference was +2.429 s [+1.446, +3.730].",
        "Under the unified 10,000-draw fixed-base crossed schedule (`br_14threshold_10k_crossed.csv`), detection intervals were positive through 0.70 and unconditional success intervals through 0.60, where the success interval was [+0.13, +0.86] percentage points. At 0.30, the conditional hit difference was −5.42 [−13.97, +0.09] percentage points. Its interval at 0.15 lay below zero ([−10.53, −0.04] percentage points), whereas the interval at 0.45 spanned zero ([−23.92, +0.08] percentage points). Conditional MAE intervals included zero at 0.40 ([−0.018, +2.586] s), 0.45 ([−0.254, +2.882] s), and 0.70 ([−0.271, +10.304] s).\n\n"
        "For dynamic PhaseNet the four directions coincided at 0.10, 0.15, and 0.70. At 0.30, B minus A was +0.84 [−1.40, +2.63] percentage points for detection, −0.21 [−1.00, +0.42] for unconditional success, and −6.71 [−16.19, −0.34] for conditional hit rate. The conditional MAE difference was +2.429 s [+1.430, +3.694].",
        "ESM5 L105-107 fixed-tau 10k prose",
    )
    g5 = replace_checked(
        g5,
        "Of 2,000 draws, 1,220 gave a paired conditional hit rate and 348 gave a paired conditional MAE.",
        "Of 10,000 draws, 6,263 gave a paired conditional hit rate and 1,828 gave a paired conditional MAE.",
        "ESM5 L115 valid draws 10k",
    )
    g5 = replace_checked(
        g5,
        "`BR_threshold_intervals.csv` gives the 2,000-draw limits (PCG64 seed 2026121606) for parts (a)–(b), and `br_14threshold_10k_crossed.csv` provides the corresponding unified 10,000-draw series. Part (c) summarizes discrete matched-detection threshold pairs (`br_matched_detection_pairs_10k.csv`) and exact quantile-matched operating levels (`br_matched_detection_continuous_10k.csv`) using the unified 10,000-draw fixed-base crossed schedule (PCG64 seed 2026121702); $\\Delta$ denotes B minus A (pp = percentage points). A draw enters a contrast only when both arms supply all required denominators. At 0.70, 1,854 static and 1,821 dynamic draws of 2,000 supplied both conditional MAEs.",
        "`br_14threshold_10k_crossed.csv` provides the unified 10,000-draw fixed-base crossed limits (PCG64 seed 2026121702) for parts (a)–(b). Part (c) summarizes discrete matched-detection threshold pairs (`br_matched_detection_pairs_10k.csv`) and exact quantile-matched operating levels (`br_matched_detection_continuous_10k.csv`) on the same 10,000-draw schedule; $\\Delta$ denotes B minus A (pp = percentage points). A draw enters a contrast only when both arms supply all required denominators. At 0.70, 9,315 static and 9,172 dynamic draws of 10,000 supplied both conditional MAEs.",
        "ESM5 Table S5.5 note 10k",
    )
    g5 = replace_checked(
        g5,
        "The original threshold files use 10,000 crossed draws in CEED and PNSN (95%) and 5,000 paired earthquake draws in CRLBD (97.5%).",
        "All five panels use the unified 10,000-draw fixed-base-weight crossed schedule (95% pointwise intervals; `e3_14threshold_nonbr_unified_10k.csv` and `br_14threshold_10k_crossed.csv`).",
        "ESM5 Table S5.6 note 10k",
    )

    sh_row = b4.loc["Shift_match_minus_static"]
    g5 = replace_checked(
        g5,
        "In BR the conditional interior difference moved from +2.606 to +2.566 s (−0.040 s [−0.248, +0.192]; 2,000 crossed draws).",
        f"In BR the conditional interior difference moved from +2.606 to +2.566 s (−0.040 s {fmt_ci(sh_row['ci_low_s'], sh_row['ci_high_s'])}; 10,000 crossed draws, `cz_match_br_interior_unified_10k.csv`).",
        "ESM5 L220 CZ_match BR interior 10k",
    )
    g5 = replace_checked(
        g5,
        "- `E1_oracle_constant_reference.csv`, `E1_AB_decomposition.csv`, `E1_position_distribution.csv`, `E1_position_prior_bootstrap.csv` and `phasenet_gap_closures.json`: constants, positions and pairing gains.\n"
        "- `BR_static_dynamic_14threshold_main.csv`, `BR_static_dynamic_14threshold_per_seed.csv`, `BR_static_dynamic_14threshold_summary.csv`, `BR_threshold_intervals.csv` and `br_14threshold_10k_crossed.csv`: whole-grid estimates, per-seed estimates, segment estimates, paired 2,000-draw and unified 10,000-draw limits and valid counts.",
        "- `E1_oracle_constant_reference.csv`, `E1_AB_decomposition.csv`, `E1_position_distribution.csv`, `br_marginal_geometry_10k.csv`, `table_s5_3_unified_10k.csv`, and `phasenet_gap_closures.json`: constants, positions, pairing gains, and unified 10,000-draw marginal-geometry intervals (Tables S5.2–S5.3).\n"
        "- `BR_static_dynamic_14threshold_main.csv`, `BR_static_dynamic_14threshold_per_seed.csv`, `BR_static_dynamic_14threshold_summary.csv`, `br_14threshold_10k_crossed.csv`, and `e3_14threshold_nonbr_unified_10k.csv`: whole-grid, per-seed, and segment estimates with unified 10,000-draw fixed-base crossed limits across all five panels.",
        "ESM5 CSV directory",
    )
    g5 = replace_checked(
        g5,
        "- `unified_e8_ablation_10k.csv`, `E8_same_platform_ablation.csv`, `E8_ablation_bootstrap.csv`, `session_contrasts.csv`,",
        "- `unified_e8_ablation_10k.csv`, `cz_match_br_interior_unified_10k.csv`, `E8_same_platform_ablation.csv`, `session_contrasts.csv`,",
        "ESM5 CSV directory CZ_match",
    )
    g5_path.write_text(g5, encoding="utf-8")

    # --- Reassemble Online_Resources_1_to_5.md cleanly ---
    g2 = (OR_DIR / "ESM_2_Guide.md").read_text(encoding="utf-8").replace("\r\n", "\n")

    # Strip inline figure blocks at the ends of ESM_4 and ESM_5 when building combined doc (placed in unified Supplementary Figures section at end)
    def strip_tail_figs(txt: str) -> str:
        m = re.search(r"\n!\[Fig\. S\d+\]\(figures/FigS\d+\.png\)", txt)
        return txt[:m.start()].rstrip() if m else txt.rstrip()

    fig_s1_cap = "**Fig. S1** Conditional MAE differences (B minus A) for 40-epoch CZ on 9,305 BR interior windows. The nine groups combine epicentral distance and broadband vertical SNR. Bars show pointwise 95% crossed intervals (10,000 draws). The columns give counts of earthquakes, stations, records and windows."
    fig_s2_cap = "**Fig. S2** Repeated picks for 40-epoch CZ. **(a)** MAE on 37,715 BR windows at 19 target positions. Bars show 95% pointwise crossed intervals (10,000 draws). **(b)** Mean signed error, pick minus reference, at each position. Targets are equally spaced on the plot. **(c)** Mean absolute drift for pairs 15 s apart in CEED (70,562 pairs, 10,000 draws) and BR (5,792 pairs, 10,000 draws). Bars show 95% pointwise crossed intervals."
    fig_s3_cap = "**Fig. S3** Training comparisons. **(a)** Change in the C contrast after removing time coordinates, $\\delta_{\\text{time}} = \\Delta_{\\text{no-time}} - \\Delta_{\\text{full}}$. Bars give the total and the three additive terms for CEED and BR. **(b)** Static and dynamic PhaseNet with restricted validation. Hatched bars give dynamic PhaseNet with expanded validation on restricted CRLBD, expanded CRLBD and BR fixed windows."
    fig_s4_cap = "**Fig. S4** Static PhaseNet at 14 thresholds. **(a, b)** Detection in CEED (141,842 windows) and PNSN (71,508 windows). **(c, d)** Conditional MAE on the same grids. Table S5.6 summarizes the directions. `E3_multithreshold_summary.csv` gives the individual rates."

    header = """# Supplementary Information (Online Resources 1–5)

**Manuscript:** *Effects of evaluation-window placement on MAE rankings of training strategies for P-wave picking*
**Journal:** *Earth Science Informatics* (Springer Nature)

The five resources follow the analyses in the article. The folders `Tables/OR1` through `Tables/OR5` contain the estimates and interval endpoints. We calculated differences before rounding.

## Contents

- **Online Resource 1:** Datasets, quality screening, window construction, and BR station diagnostics (Tables S1.1–S1.3)
- **Online Resource 2:** Features, models, training and checkpoint selection (Tables S2.1–S2.2)
- **Online Resource 3:** Paired comparisons, interval methods, the 126-test analysis and matched CRLBD records (Tables S3.1–S3.4)
- **Online Resource 4:** External benchmarks, position weights, pick drift and station omissions (Tables S4.1–S4.5; Figs. S1 and S2)
- **Online Resource 5:** Constant picks, marginal risk, threshold comparisons and training design (Tables S5.1–S5.8; Figs. S3 and S4)
- **Supplementary Figures:** High-resolution figures `Fig. S1` through `Fig. S4`

---
"""

    combined = (
        header
        + "\n\n" + g1.strip()
        + "\n\n---\n\n\n" + g2.strip()
        + "\n\n---\n\n\n" + g3.strip()
        + "\n\n---\n\n\n" + strip_tail_figs(g4)
        + "\n\n---\n\n\n" + strip_tail_figs(g5)
        + "\n\n---\n\n\n# Supplementary Figures (Figs. S1–S4)\n\n"
        + f"![Fig. S1](figures/FigS1.png)\n\n{fig_s1_cap}\n\n"
        + f"![Fig. S2](figures/FigS2.png)\n\n{fig_s2_cap}\n\n"
        + f"![Fig. S3](figures/FigS3.png)\n\n{fig_s3_cap}\n\n"
        + f"![Fig. S4](figures/FigS4.png)\n\n{fig_s4_cap}\n"
    )
    comb_md = OR_DIR / "Online_Resources_1_to_5.md"
    comb_md.write_text(combined, encoding="utf-8")

    # Audit combined SI for zero unwanted legacy strings
    bad_hits = []
    for i, line in enumerate(combined.splitlines(), 1):
        if re.search(r"HTTP 404|14ff42cd|2,000 crossed draws|2,000 BR draws|2,000 for BR|2,000 draws\)|seed-specific quantiles|Retained legacy series|2026121306|5,000 paired draws of earthquakes|5,000 paired earthquake draws", line, re.I):
            bad_hits.append(f"L{i}: {line[:120]}")
    assert not bad_hits, f"Unexpected legacy hits remaining in Online_Resources_1_to_5.md:\n" + "\n".join(bad_hits)
    print(f"[Guides] Updated ESM_1/3/4/5 and assembled {comb_md} ({len(combined.splitlines())} lines) — ZERO active legacy exceptions!")

    # --- Rebuild Online_Resources_1_to_5.docx & Online_Resources_1_to_5.pdf ---
    import docx
    from docx.oxml.ns import qn
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    spec_l = importlib.util.spec_from_file_location("layout_esin", BASE_ENGINE)
    layout = importlib.util.module_from_spec(spec_l)
    spec_l.loader.exec_module(layout)

    spec_r = importlib.util.spec_from_file_location("render_esin", RENDER_SCRIPT)
    rend = importlib.util.module_from_spec(spec_r)
    spec_r.loader.exec_module(rend)

    layout.SI_FIG_DIR = str(OR_DIR / "figures")
    orig_inline = layout.clean_inline_math
    def safe_inline(text):
        text = text.replace("^{*(-s)}", "^{\ue001(−s)}").replace("^*}", "\ue001}")
        text = text.replace(r"\infty", "∞").replace(r"\notin", " ∉ ")
        text = text.replace(r"\leq", "≤").replace(r"\geq", "≥").replace(r"\neq", "≠")
        text = text.replace(r"\Delta =", "Δ =")
        out = orig_inline(text).replace("Σ_", "∑_").replace("Δ=", "Δ =")
        return out.replace("-∞", "−∞")

    ref_doc = docx.Document
    def copy_template():
        tpl = ref_doc(SI_TEMPLATE_DOCX)
        body = tpl._element.body
        for node in list(body):
            if node.tag != qn("w:sectPr"):
                body.remove(node)
        for key, rel in list(tpl.part.rels.items()):
            if rel.reltype in [RT.IMAGE, RT.HYPERLINK]:
                tpl.part.drop_rel(key)
        return tpl

    staged_md = SI_10K / "Online_Resources_1_to_5_noimg.md"
    staged_docx = SI_10K / "Online_Resources_1_to_5_staged.docx"
    out_docx = OR_DIR / "Online_Resources_1_to_5.docx"
    staged_md.write_text(
        re.sub(r"(?m)^!\[Fig\. S?\d+\]\(figures/FigS?\d+\.png\)\n\n", "", combined),
        encoding="utf-8",
    )

    layout.clean_inline_math = safe_inline
    layout.set_doc_page_a4 = lambda d: None
    layout.docx.Document = copy_template
    try:
        layout.build_final_docx(str(staged_md), str(staged_docx), fig_dir=str(V2_DIR / "figures"), is_si=True)
    finally:
        layout.docx.Document = ref_doc

    doc = ref_doc(staged_docx)
    rend.tailor(doc, is_si=True)
    doc.save(out_docx)
    doc = ref_doc(out_docx)
    assert len(doc.inline_shapes) == 4, f"Expected 4 SI figures, got {len(doc.inline_shapes)}"
    print(f"[SI DOCX] Built {out_docx} ({len(doc.paragraphs)} paras, {len(doc.tables)} tables, {len(doc.inline_shapes)} figs)")

    # Convert SI DOCX -> PDF via LibreOffice
    res = subprocess.run(
        [SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", str(OR_DIR), str(out_docx)],
        capture_output=True, text=True, check=True,
    )
    out_pdf = OR_DIR / "Online_Resources_1_to_5.pdf"
    assert out_pdf.exists() and out_pdf.stat().st_size > 50_000
    print(f"[SI PDF] Built {out_pdf} ({out_pdf.stat().st_size:,} B)")


if __name__ == "__main__":
    render_figs2_10k()
    sync_csv_tables()
    update_guides_and_build_si()
