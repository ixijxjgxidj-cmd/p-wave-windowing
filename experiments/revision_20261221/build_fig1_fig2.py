#!/usr/bin/env python3
"""
Regenerate Fig1.png and Fig2.png cleanly for ESIN V4.0 Integrated Manuscript.
Reads read-only source CSVs/JSON from publication_v4/source_data and writes
exclusively inside <ESIN_ROOT>\\outputs\\manuscripts\\esin_v4_integrated_20261220\\.
"""
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

# Read-only source data (never modified)
SRC_DATA = Path(r"<ESIN_ROOT>\outputs\manuscripts\esin_rewrite_v4_20261213\publication_v4\source_data")

# Isolated output directories
BASE_OUT = Path(r"<ESIN_ROOT>\outputs\manuscripts\esin_v4_integrated_20261220")
FIG_DIR = BASE_OUT / "figures"
DELIV_FIG_DIR = BASE_OUT / "deliverables" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DELIV_FIG_DIR.mkdir(parents=True, exist_ok=True)

WIDTH_MM = 174.0
WIDTH_PT = WIDTH_MM / 25.4 * 72.0

# Exact minimalist editorial palette harmonized with Figs. 1–6
INK = "#1A1A1A"
SUBINK = "#4A4A4A"
MUTED = "#666666"
SPINE = "#222222"
GRID = "#E5E5E5"
RULE = "#C8C8C8"
BAND_EDGE = "#F2F2F2"
WHITE = "#FFFFFF"
BLUE = "#222222"
BLUE_TINT = "#E4E6E8"
VERMILION = "#1E5680"
TRACE_INK = "#1A1A1A"
P_MARK = "#8F2433"

STYLES = {
    "A": {"color": BLUE, "marker": "o", "mfc": WHITE, "ls": "--"},
    "B": {"color": VERMILION, "marker": "s", "mfc": VERMILION, "ls": "-"},
}


def _apply_rc():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "font.size": 8.4,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.pad": 3.5,
        "ytick.major.pad": 4.0,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.facecolor": WHITE,
        "figure.facecolor": WHITE,
        "lines.solid_capstyle": "butt",
    })


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(SRC_DATA / f"{name}.csv", float_precision="round_trip")


def fmt_int(value) -> str:
    return f"{int(round(float(value))):,}"


def make_canvas(height_pt: float):
    return plt.figure(figsize=(WIDTH_PT / 72.0, height_pt / 72.0), dpi=300)


def add_panel(figure, name, left_pt, top_pt, width_pt, height_pt, blank=False):
    total_pt = figure.get_figheight() * 72.0
    axis = figure.add_axes(
        [left_pt / WIDTH_PT, 1.0 - (top_pt + height_pt) / total_pt, width_pt / WIDTH_PT, height_pt / total_pt],
        label=name,
    )
    if blank:
        axis.set(xlim=(0.0, width_pt), ylim=(height_pt, 0.0))
        axis.set_axis_off()
    return axis


def panel_tag(axis, tag, dx_pt=-28.0, dy_pt=8.0, size=10.0):
    transform = axis.transAxes + mpl.transforms.ScaledTranslation(
        dx_pt / 72.0, dy_pt / 72.0, axis.figure.dpi_scale_trans
    )
    return axis.text(
        0.0, 1.0, tag, transform=transform, ha="left", va="baseline",
        fontsize=size, fontweight="bold", color=INK, clip_on=False,
    )


def place_text(axis, xpos, ypos, text, size=8.2, color=INK, bold=False, ha="center", va="center", **kwargs):
    return axis.text(
        xpos, ypos, text, ha=ha, va=va, color=color, fontsize=size,
        fontweight="bold" if bold else "normal", clip_on=False, **kwargs,
    )


def draw_rule(axis, start, finish, color=RULE, lw=0.7, **kwargs):
    return axis.plot([start[0], finish[0]], [start[1], finish[1]], color=color, lw=lw, clip_on=False, **kwargs)[0]


def draw_arrow(axis, start, finish, color=SPINE, lw=0.8, scale=7.0):
    axis.annotate(
        "", xy=finish, xytext=start, annotation_clip=False,
        arrowprops={
            "arrowstyle": "-|>",
            "mutation_scale": scale,
            "lw": lw,
            "color": color,
            "shrinkA": 0.0,
            "shrinkB": 0.5,
        },
    )


def draw_marker(axis, xpos, ypos, strategy, ms=4.5, zorder=5):
    spec = STYLES[strategy]
    axis.plot(
        xpos, ypos, ls="none", marker=spec["marker"], ms=ms,
        mfc=spec["mfc"], mec=spec["color"], mew=1.25 if strategy == "A" else 0.7, zorder=zorder,
    )


def draw_node(axis, name, left, top, width, height, title, lines, edge="#707070", lw=0.65, double_rule=False, spacing=11.0):
    rect = Rectangle((left, top), width, height, facecolor=WHITE, edgecolor=edge, lw=lw, clip_on=False)
    axis.add_patch(rect)
    if double_rule:
        draw_rule(axis, (left, top), (left + width, top), color=INK, lw=1.15)
        draw_rule(axis, (left, top + height), (left + width, top + height), color=INK, lw=1.15)

    all_lines = [(title, 8.3, INK, True)] + [(text, 7.9, SUBINK, False) for text in lines]
    center_y = top + height / 2.0
    renderer = axis.figure.canvas.get_renderer()
    for idx, (text, size, color, bold) in enumerate(all_lines):
        ypos = center_y + (idx - (len(all_lines) - 1) / 2.0) * spacing
        artist = place_text(axis, left + width / 2.0, ypos, text, size=size, color=color, bold=bold)
        measured_pt = artist.get_window_extent(renderer).width * 72.0 / axis.figure.dpi
        if measured_pt > width - 6.0:
            raise ValueError(f'Text overflow in {name}: "{text}" ({measured_pt:.1f} pt > {width - 6.0:.1f} pt)')


def build_fig1():
    _apply_rc()
    samples = read_csv("Fig1_samples").set_index(["dataset", "stage"])
    rec = lambda ds, st, col="records": fmt_int(samples.loc[(ds, st), col])

    fig = make_canvas(344.0)
    ax = add_panel(fig, "schematic", 6.0, 6.0, 481.2, 332.0, blank=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    left_x, left_w = 2.0, 204.0
    left_mid = left_x + left_w / 2.0
    ext_x, ext_w = 226.0, 252.0

    place_text(ax, left_x, 8.0, "Corinth Rift (CRLBD): development & test", size=8.3, color=INK, bold=True, ha="left")
    draw_rule(ax, (left_x, 15.0), (left_x + left_w, 15.0), color=INK, lw=0.85)

    place_text(ax, ext_x, 8.0, "External cross-regional transfer (zero retraining)", size=8.3, color=INK, bold=True, ha="left")
    draw_rule(ax, (ext_x, 15.0), (ext_x + ext_w, 15.0), color=INK, lw=0.85)

    # Row 1: y=22..72 (mid=47.0)
    train_rect = Rectangle((left_x, 22.0), left_w, 50.0, facecolor=WHITE, edgecolor="#707070", lw=0.65, clip_on=False)
    ax.add_patch(train_rect)
    place_text(ax, left_mid, 32.5, "CRLBD training (30 s windows)", size=8.3, color=INK, bold=True)
    place_text(
        ax, left_mid, 45.0,
        f'{rec("CRLBD", "training")} records · {rec("CRLBD", "training", "events")} earthquakes · {rec("CRLBD", "training", "stations")} stations',
        size=7.9, color=SUBINK,
    )
    draw_marker(ax, left_mid - 78.0, 59.8, "A", ms=4.4)
    place_text(ax, left_mid - 71.5, 59.8, "A: [3, 27) s", size=8.0, color=INK, ha="left")
    draw_marker(ax, left_mid + 3.0, 59.8, "B", ms=4.1)
    place_text(ax, left_mid + 9.5, 59.8, "B: [0.07, 29.93] s", size=8.0, color=INK, ha="left")

    draw_arrow(ax, (left_mid, 72.0), (left_mid, 82.0))

    # Row 2: y=82..124 (mid=103.0)
    draw_node(
        ax, "crlbd-val", left_x, 82.0, left_w, 42.0,
        "Shared restricted validation",
        [
            f'{rec("CRLBD", "validation")} records · {rec("CRLBD", "validation", "events")} earthquakes · {rec("CRLBD", "validation", "stations")} stations',
            "Primary selection rule: [3, 27) s",
        ],
    )
    draw_arrow(ax, (left_mid, 124.0), (left_mid, 134.0))

    # Row 3: y=134..176 (height=42.0, mid=155.0) — updated to cover all model families!
    draw_node(
        ax, "frozen", left_x, 134.0, left_w, 42.0,
        "Frozen checkpoints",
        [
            "3 seeds × 40 epochs · TCN (C, Z, CZ)",
            "& static / dynamic PhaseNet",
        ],
        edge=SPINE, lw=0.7, double_rule=True, spacing=10.6,
    )
    draw_arrow(ax, (left_mid, 176.0), (left_mid, 194.0))

    # Row 4: y=194..248 (height=54.0)
    draw_node(
        ax, "crlbd-eval", left_x, 194.0, left_w, 54.0,
        "Held-out paired evaluation",
        [
            f'{rec("CRLBD", "held_out")} records · {rec("CRLBD", "held_out", "events")} earthquakes · {rec("CRLBD", "held_out", "stations")} stations',
            "Restricted vs. Expanded · 1 window per rule",
        ],
    )

    # Orthogonal transfer bus from Frozen checkpoints midpoint (y=155.0) to CEED/PNSN/BR
    bus_x = 216.0
    frozen_y = 155.0
    draw_rule(ax, (left_x + left_w, frozen_y), (bus_x, frozen_y), color=SPINE, lw=0.8)
    draw_rule(ax, (bus_x, 47.0), (bus_x, frozen_y), color=SPINE, lw=0.8)
    for target_y in (47.0, 103.0, frozen_y):
        draw_arrow(ax, (bus_x, target_y), (ext_x, target_y))

    # Right column
    draw_node(
        ax, "ceed", ext_x, 22.0, ext_w, 50.0,
        "California (CEED) · record-relative 15 s grid",
        [
            f'{rec("CEED", "fixed")} records · {rec("CEED", "fixed", "events")} earthquakes · {rec("CEED", "fixed", "stations")} stations',
            f'{rec("CEED", "fixed", "windows")} windows (30 s) · {rec("CEED", "overlap", "pairs")} pairs (15 s)',
        ],
    )
    draw_node(
        ax, "pnsn", ext_x, 82.0, ext_w, 42.0,
        "Pacific Northwest (PNSN) · origin-relative 30 s grid",
        [
            f'{rec("PNSN", "fixed")} records · {rec("PNSN", "fixed", "events")} earthquakes · {rec("PNSN", "fixed", "stations")} stations',
            f'{rec("PNSN", "fixed", "windows")} windows (30 s) · no overlapping pairs',
        ],
    )
    draw_node(
        ax, "br-pool", ext_x, 134.0, ext_w, 42.0,
        "Brazil (BR network) · screened continuous pool",
        [f'{rec("BR", "continuous")} records · {rec("BR", "continuous", "events")} earthquakes · {rec("BR", "continuous", "stations")} stations'],
    )

    br_mid = ext_x + ext_w / 2.0
    child_w = 122.5
    br_left_x = ext_x
    br_right_x = ext_x + ext_w - child_w
    br_left_mid = br_left_x + child_w / 2.0
    br_right_mid = br_right_x + child_w / 2.0

    draw_rule(ax, (br_mid, 176.0), (br_mid, 185.0), color=SPINE, lw=0.8)
    draw_rule(ax, (br_left_mid, 185.0), (br_right_mid, 185.0), color=SPINE, lw=0.8)
    draw_arrow(ax, (br_left_mid, 185.0), (br_left_mid, 194.0))
    draw_arrow(ax, (br_right_mid, 185.0), (br_right_mid, 194.0))

    draw_node(
        ax, "br-fixed", br_left_x, 194.0, child_w, 54.0,
        "Fixed 15 s UTC grid",
        [
            f'{rec("BR", "fixed")} records · {rec("BR", "fixed", "windows")} windows',
            f'{rec("BR", "fixed", "events")} earthquakes · {rec("BR", "fixed", "stations")} stations',
            f'{rec("BR", "overlap", "pairs")} pairs (15 s)',
        ],
    )
    draw_node(
        ax, "br-recrop", br_right_x, 194.0, child_w, 54.0,
        "19-position recrop",
        [
            f'{rec("BR", "draw")} sampled → {rec("BR", "recropped")} records',
            f'{rec("BR", "recropped", "windows")} windows (30 s)',
            f'{rec("BR", "recropped", "events")} earthquakes · {rec("BR", "recropped", "stations")} stations',
        ],
    )

    # Clean Springer booktabs footer synchronized with post-swap Tables 3-5 & Figs. 3-6 / Fig. S2
    footer_rule_y = 264.0
    right_end = ext_x + ext_w
    draw_rule(ax, (left_x, footer_rule_y), (right_end, footer_rule_y), color=INK, lw=0.9)
    place_text(ax, left_x, 276.0, "Evaluation analyses (all 30 s windows)", size=8.3, color=INK, bold=True, ha="left")

    analyses = [
        (left_x, 165.0, "Timing accuracy", "CRLBD paired (Table 3, Fig. 3a)", "External grids (Table 4, Figs. 3b, 4c)"),
        (175.0, 152.0, "Edges & weighting", "Matched CRLBD edges (Table 5, Fig. 4a–b)", "Weighting, shifts & LOSO (Fig. 5, Fig. S2)"),
        (336.0, 142.0, "Geometry & thresholds", "L1 geometry vs. gain (Table 5, Fig. 6a)", "Thresholds & 15 s pairs (Fig. 6b, Fig. S2)"),
    ]
    for idx, (col_x, col_w, heading, line1, line2) in enumerate(analyses):
        if idx > 0:
            draw_rule(ax, (col_x - 6.0, 287.0), (col_x - 6.0, 318.0), color="#888888", lw=0.6)
        place_text(ax, col_x, 290.5, heading, size=8.0, color=INK, bold=True, ha="left")
        for line_i, txt in enumerate((line1, line2)):
            t_artist = place_text(ax, col_x, 303.0 + line_i * 11.5, txt, size=7.55, color=SUBINK, ha="left")
            w_pt = t_artist.get_window_extent(renderer).width * 72.0 / fig.dpi
            if w_pt > col_w:
                raise ValueError(f'Footer overflow col {idx}: "{txt}" ({w_pt:.1f} pt > {col_w:.1f} pt)')

    for target in (FIG_DIR / "Fig1.png", DELIV_FIG_DIR / "Fig1.png"):
        fig.savefig(target, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print("Saved updated Fig1.png")


def build_fig2():
    _apply_rc()
    windows = read_csv("Fig2_windows").set_index("rule")
    wave = read_csv("Fig2a_waveform_CL_PYRG_EHZ")
    samples = read_csv("Fig1_samples").set_index(["dataset", "stage"])
    prov = json.loads((SRC_DATA / "Fig2a_waveform_provenance.json").read_text(encoding="utf-8"))

    val_rec = fmt_int(samples.loc[("CRLBD", "validation"), "records"])
    ho_rec = fmt_int(samples.loc[("CRLBD", "held_out"), "records"])
    ho_evt = fmt_int(samples.loc[("CRLBD", "held_out"), "events"])

    wave_label = (
        f'{prov["event"]} · {prov["station"]} '
        f'({prov["channel"]}, {int(round(float(prov["sampling_rate_hz"])))} Hz)'
    )

    p_time = float(windows.loc["Restricted", "P_s"])
    res_start = float(windows.loc["Restricted", "start_s"])
    res_end = float(windows.loc["Restricted", "end_s"])
    res_pre = float(windows.loc["Restricted", "P_in_window_s"])
    res_post = res_end - p_time

    exp_start = float(windows.loc["Expanded", "start_s"])
    exp_end = float(windows.loc["Expanded", "end_s"])
    exp_pre = float(windows.loc["Expanded", "P_in_window_s"])
    exp_post = exp_end - p_time

    fig = make_canvas(344.0)

    # Panel a top: Real vertical-component seismogram (CL.PYRG.00.EHZ)
    ax_wave = add_panel(fig, "a_wave", 80.0, 26.0, 400.0, 84.0)
    panel_tag(ax_wave, "a", dx_pt=-72.0, dy_pt=10.0)

    times = wave["time_s"].to_numpy()
    counts = wave["counts_demeaned"].to_numpy()
    norm_amp = counts / np.max(np.abs(counts))

    ax_wave.axvspan(exp_end, res_end, facecolor=BAND_EDGE, zorder=0)
    ax_wave.axvline(res_end, color=MUTED, lw=0.65, ls=":", zorder=1)
    ax_wave.axhline(0.0, color=GRID, lw=0.5, zorder=1)
    ax_wave.plot(times, norm_amp, color=TRACE_INK, lw=0.58, zorder=3)
    ax_wave.plot(p_time, 1.44, marker="v", ms=5.0, color=P_MARK, clip_on=False, zorder=6)

    ax_wave.text(p_time - 0.9, 1.24, f"Reference P ({p_time:.2f} s)", ha="right", va="center", fontsize=8.1, fontweight="bold", color=INK)
    ax_wave.text(exp_end + 0.8, 1.24, f"Expanded end ({exp_end:.2f} s)", ha="left", va="center", fontsize=8.0, color=SUBINK)
    ax_wave.text(35.8, -1.25, wave_label, ha="left", va="center", fontsize=8.0, color=SUBINK)
    ax_wave.text((exp_end + res_end) / 2.0, -1.25, "Post-P waveform excluded", ha="center", va="center", fontsize=8.0, color=SUBINK)

    ax_wave.set_xlim(35.0, 85.0)
    ax_wave.set_ylim(-1.46, 1.44)
    ax_wave.set_yticks([-1.0, 0.0, 1.0])
    ax_wave.set_yticklabels(["−1", "0", "1"])
    ax_wave.set_ylabel("Norm. counts", labelpad=4.0)
    ax_wave.set_xticks([35, 45, 55, 65, 75, 85])
    ax_wave.set_xticklabels([])
    ax_wave.tick_params(axis="x", length=0)

    # Panel a bottom: Synchronized 30 s window tracks
    ax_win = add_panel(fig, "a_win", 80.0, 114.0, 400.0, 56.0)
    ax_win.set_xlim(35.0, 85.0)
    ax_win.set_ylim(-0.56, 1.56)

    fig.canvas.draw()
    inv_fig = fig.transFigure.inverted()
    for x_val, col, lw, ls, zord in (
        (p_time, P_MARK, 1.05, "-", 5),
        (exp_end, VERMILION, 0.8, "--", 2),
    ):
        x_fig, y_top = inv_fig.transform(ax_wave.transData.transform((x_val, 1.44)))
        _, y_bot = inv_fig.transform(ax_win.transData.transform((x_val, -0.56)))
        fig.add_artist(Line2D([x_fig, x_fig], [y_bot, y_top], transform=fig.transFigure, color=col, lw=lw, ls=ls, zorder=zord))

    bar_h = 0.56
    ax_win.add_patch(Rectangle((res_start, 1.0 - bar_h / 2.0), res_pre, bar_h, facecolor=WHITE, edgecolor=SPINE, lw=0.85, zorder=3))
    ax_win.add_patch(Rectangle((p_time, 1.0 - bar_h / 2.0), res_post, bar_h, facecolor=BLUE_TINT, edgecolor=BLUE, lw=1.25, zorder=4))
    ax_win.text((res_start + p_time) / 2.0, 1.0, f"{res_pre:.2f} s pre-P", ha="center", va="center", fontsize=8.0, color=INK, zorder=6)
    ax_win.text((p_time + res_end) / 2.0, 1.0, f"{res_post:.2f} s post-P", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=6)

    ax_win.add_patch(Rectangle((exp_start, -bar_h / 2.0), exp_pre, bar_h, facecolor=WHITE, edgecolor=SPINE, lw=0.85, zorder=3))
    ax_win.add_patch(Rectangle((p_time, -bar_h / 2.0), exp_post, bar_h, facecolor=VERMILION, edgecolor=VERMILION, lw=0.85, zorder=4))
    ax_win.text((exp_start + p_time) / 2.0, 0.0, f"{exp_pre:.2f} s pre-P", ha="center", va="center", fontsize=8.0, color=INK, zorder=6)
    ax_win.text(exp_end + 1.05, 0.0, f"{exp_post:.2f} s post-P", ha="left", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=6)

    ax_win.set_yticks([1.0, 0.0])
    ax_win.set_yticklabels([
        f"Restricted\n[{res_start:.2f}, {res_end:.2f}] s",
        f"Expanded\n[{exp_start:.2f}, {exp_end:.2f}] s",
    ])
    ax_win.tick_params(axis="y", length=0, pad=6.0)
    ax_win.spines["left"].set_visible(False)
    ax_win.set_xticks([35, 45, 55, 65, 75, 85])
    ax_win.set_xlabel("Time from record start (s)", labelpad=5.5)

    # Panel b: Editorial protocol strip (updated Freeze checkpoints to include all model families) + 2x2 matrix
    ax_mat = add_panel(fig, "b_matrix", 16.0, 214.0, 464.0, 124.0, blank=True)
    panel_tag(ax_mat, "b", dx_pt=-8.0, dy_pt=6.0)

    place_text(ax_mat, 60.0, 7.0, "Shared restricted validation", size=8.2, color=INK, bold=True)
    place_text(ax_mat, 60.0, 18.0, f"{val_rec} records · [3, 27) s", size=7.9, color=SUBINK)

    place_text(ax_mat, 232.0, 7.0, "Freeze checkpoints", size=8.2, color=INK, bold=True)
    place_text(ax_mat, 232.0, 17.5, "3 seeds × 40 epochs · TCN (C, Z, CZ)", size=7.8, color=SUBINK)
    place_text(ax_mat, 232.0, 27.5, "& static / dynamic PhaseNet", size=7.8, color=SUBINK)

    place_text(ax_mat, 408.0, 7.0, "2 × 2 paired scoring", size=8.2, color=INK, bold=True)
    place_text(ax_mat, 408.0, 18.0, f"{ho_rec} held-out records", size=7.9, color=SUBINK)

    draw_arrow(ax_mat, (128.0, 13.5), (144.0, 13.5), color=SPINE, lw=0.8)
    draw_arrow(ax_mat, (320.0, 13.5), (336.0, 13.5), color=SPINE, lw=0.8)

    t_top = 40.0
    col1_x, col2_x, col3_x, right_x = 0.0, 174.0, 320.0, 464.0
    draw_rule(ax_mat, (col1_x, t_top), (right_x, t_top), color=INK, lw=1.0)
    place_text(ax_mat, col1_x + 4.0, t_top + 12.0, "Training strategy", size=8.2, color=INK, bold=True, ha="left")
    place_text(ax_mat, (col2_x + col3_x) / 2.0, t_top + 7.5, "Restricted evaluation windows", size=8.2, color=INK, bold=True)
    place_text(ax_mat, (col2_x + col3_x) / 2.0, t_top + 18.0, "12 × 2 s interior bins, [3, 27) s", size=8.0, color=SUBINK)
    place_text(ax_mat, (col3_x + right_x) / 2.0, t_top + 7.5, "Expanded evaluation windows", size=8.2, color=INK, bold=True)
    place_text(ax_mat, (col3_x + right_x) / 2.0, t_top + 18.0, "Uniform full span, [0.07, 29.93] s", size=8.0, color=SUBINK)
    draw_rule(ax_mat, (col1_x, t_top + 25.0), (right_x, t_top + 25.0), color=SPINE, lw=0.6)

    row_a = t_top + 36.0
    draw_marker(ax_mat, col1_x + 7.5, row_a, "A", ms=4.4)
    place_text(ax_mat, col1_x + 15.0, row_a, "Strategy A:", size=8.1, color=INK, bold=True, ha="left")
    place_text(ax_mat, col1_x + 62.0, row_a, "[3, 27) s", size=8.0, color=SUBINK, ha="left")
    place_text(ax_mat, (col2_x + col3_x) / 2.0, row_a, "In-range (matched span)", size=8.0, color=INK)
    place_text(ax_mat, (col3_x + right_x) / 2.0, row_a, "Includes unseen edges", size=8.0, color=INK)

    draw_rule(ax_mat, (col1_x, t_top + 46.0), (right_x, t_top + 46.0), color=RULE, lw=0.55)

    row_b = t_top + 56.5
    draw_marker(ax_mat, col1_x + 7.5, row_b, "B", ms=4.1)
    place_text(ax_mat, col1_x + 15.0, row_b, "Strategy B:", size=8.1, color=INK, bold=True, ha="left")
    place_text(ax_mat, col1_x + 62.0, row_b, "[0.07, 29.93] s", size=8.0, color=SUBINK, ha="left")
    place_text(ax_mat, (col2_x + col3_x) / 2.0, row_b, "In-range (interior subset)", size=8.0, color=INK)
    place_text(ax_mat, (col3_x + right_x) / 2.0, row_b, "In-range (matched span)", size=8.0, color=INK)

    draw_rule(ax_mat, (col1_x, t_top + 66.5), (right_x, t_top + 66.5), color=INK, lw=1.0)

    place_text(
        ax_mat, col1_x + 2.0, t_top + 79.5,
        f"Within each column, frozen A and B checkpoints score identical held-out windows ({ho_rec} records, {ho_evt} earthquakes).",
        size=8.0, color=SUBINK, ha="left",
    )

    for target in (FIG_DIR / "Fig2.png", DELIV_FIG_DIR / "Fig2.png"):
        fig.savefig(target, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print("Saved updated Fig2.png")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
