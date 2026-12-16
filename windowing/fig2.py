import json

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from .figures import (
    BAND_EDGE, BLUE, BLUE_TINT, DATA, GRID, INK, MUTED, P_MARK, RULE, SPINE, SUBINK,
    TRACE_INK, VERMILION, WHITE,
    add_panel, draw_arrow, draw_marker, draw_rule, export_figure,
    make_canvas, panel_tag, place_text, read_csv,
)


def fmt_int(value):
    return f'{int(round(float(value))):,}'


def build():
    windows = read_csv('Fig2_windows').set_index('rule')
    wave = read_csv('Fig2a_waveform_CL_PYRG_EHZ')
    samples = read_csv('Fig1_samples').set_index(['dataset', 'stage'])
    prov = json.loads((DATA / 'Fig2a_waveform_provenance.json').read_text(encoding='utf-8'))

    val_rec = fmt_int(samples.loc[('CRLBD', 'validation'), 'records'])
    ho_rec = fmt_int(samples.loc[('CRLBD', 'held_out'), 'records'])
    ho_evt = fmt_int(samples.loc[('CRLBD', 'held_out'), 'events'])

    wave_label = (
        f'{prov["event"]} · {prov["station"]} '
        f'({prov["channel"]}, {int(round(float(prov["sampling_rate_hz"])))} Hz)'
    )

    p_time = float(windows.loc['Restricted', 'P_s'])
    res_start = float(windows.loc['Restricted', 'start_s'])
    res_end = float(windows.loc['Restricted', 'end_s'])
    res_pre = float(windows.loc['Restricted', 'P_in_window_s'])
    res_post = res_end - p_time

    exp_start = float(windows.loc['Expanded', 'start_s'])
    exp_end = float(windows.loc['Expanded', 'end_s'])
    exp_pre = float(windows.loc['Expanded', 'P_in_window_s'])
    exp_post = exp_end - p_time

    fig = make_canvas(336.0)


    ax_wave = add_panel(fig, 'a_wave', 80.0, 26.0, 400.0, 84.0)
    panel_tag(ax_wave, 'a', dx_pt=-72.0, dy_pt=10.0)

    times = wave['time_s'].to_numpy()
    counts = wave['counts_demeaned'].to_numpy()
    norm_amp = counts / np.max(np.abs(counts))


    ax_wave.axvspan(exp_end, res_end, facecolor=BAND_EDGE, zorder=0)
    ax_wave.axvline(res_end, color=MUTED, lw=0.65, ls=':', zorder=1)
    ax_wave.axhline(0.0, color=GRID, lw=0.5, zorder=1)
    ax_wave.plot(times, norm_amp, color=TRACE_INK, lw=0.58, zorder=3)

    ax_wave.plot(p_time, 1.44, marker='v', ms=5.0, color=P_MARK, clip_on=False, zorder=6)

    ax_wave.text(
        p_time - 0.9, 1.24, f'Reference P ({p_time:.2f} s)',
        ha='right', va='center', fontsize=8.1, fontweight='bold', color=INK,
    )
    ax_wave.text(
        exp_end + 0.8, 1.24, f'Expanded end ({exp_end:.2f} s)',
        ha='left', va='center', fontsize=8.0, color=SUBINK,
    )
    ax_wave.text(
        35.8, -1.25, wave_label,
        ha='left', va='center', fontsize=8.0, color=SUBINK,
    )
    ax_wave.text(
        (exp_end + res_end) / 2.0, -1.25, 'Post-P waveform excluded',
        ha='center', va='center', fontsize=8.0, color=SUBINK,
    )

    ax_wave.set_xlim(35.0, 85.0)
    ax_wave.set_ylim(-1.46, 1.44)
    ax_wave.set_yticks([-1.0, 0.0, 1.0])
    ax_wave.set_yticklabels(['−1', '0', '1'])
    ax_wave.set_ylabel('Norm. counts', labelpad=4.0)
    ax_wave.set_xticks([35, 45, 55, 65, 75, 85])
    ax_wave.set_xticklabels([])
    ax_wave.tick_params(axis='x', length=0)


    ax_win = add_panel(fig, 'a_win', 80.0, 114.0, 400.0, 56.0)
    ax_win.set_xlim(35.0, 85.0)
    ax_win.set_ylim(-0.56, 1.56)

    fig.canvas.draw()
    inv_fig = fig.transFigure.inverted()
    for x_val, col, lw, ls, zord in (
        (p_time, P_MARK, 1.05, '-', 5),
        (exp_end, VERMILION, 0.8, '--', 2),
    ):
        x_fig, y_top = inv_fig.transform(ax_wave.transData.transform((x_val, 1.44)))
        _, y_bot = inv_fig.transform(ax_win.transData.transform((x_val, -0.56)))
        fig.add_artist(Line2D(
            [x_fig, x_fig], [y_bot, y_top], transform=fig.transFigure,
            color=col, lw=lw, ls=ls, zorder=zord,
        ))

    bar_h = 0.56

    ax_win.add_patch(Rectangle(
        (res_start, 1.0 - bar_h / 2.0), res_pre, bar_h,
        facecolor=WHITE, edgecolor=SPINE, lw=0.85, zorder=3,
    ))
    ax_win.add_patch(Rectangle(
        (p_time, 1.0 - bar_h / 2.0), res_post, bar_h,
        facecolor=BLUE_TINT, edgecolor=BLUE, lw=1.25, zorder=4,
    ))
    ax_win.text(
        (res_start + p_time) / 2.0, 1.0, f'{res_pre:.2f} s pre-P',
        ha='center', va='center', fontsize=8.0, color=INK, zorder=6,
    )
    ax_win.text(
        (p_time + res_end) / 2.0, 1.0, f'{res_post:.2f} s post-P',
        ha='center', va='center', fontsize=8.0, fontweight='bold', color=INK, zorder=6,
    )


    ax_win.add_patch(Rectangle(
        (exp_start, -bar_h / 2.0), exp_pre, bar_h,
        facecolor=WHITE, edgecolor=SPINE, lw=0.85, zorder=3,
    ))
    ax_win.add_patch(Rectangle(
        (p_time, -bar_h / 2.0), exp_post, bar_h,
        facecolor=VERMILION, edgecolor=VERMILION, lw=0.85, zorder=4,
    ))
    ax_win.text(
        (exp_start + p_time) / 2.0, 0.0, f'{exp_pre:.2f} s pre-P',
        ha='center', va='center', fontsize=8.0, color=INK, zorder=6,
    )
    ax_win.text(
        exp_end + 1.05, 0.0, f'{exp_post:.2f} s post-P',
        ha='left', va='center', fontsize=8.0, fontweight='bold', color=INK, zorder=6,
    )

    ax_win.set_yticks([1.0, 0.0])
    ax_win.set_yticklabels([
        f'Restricted\n[{res_start:.2f}, {res_end:.2f}] s',
        f'Expanded\n[{exp_start:.2f}, {exp_end:.2f}] s',
    ])
    ax_win.tick_params(axis='y', length=0, pad=6.0)
    ax_win.spines['left'].set_visible(False)
    ax_win.set_xticks([35, 45, 55, 65, 75, 85])
    ax_win.set_xlabel('Time from record start (s)', labelpad=5.5)


    ax_mat = add_panel(fig, 'b_matrix', 16.0, 218.0, 464.0, 112.0, blank=True)
    panel_tag(ax_mat, 'b', dx_pt=-8.0, dy_pt=6.0)

    steps = [
        (60.0, 'Shared restricted validation', f'{val_rec} records · [3, 27) s'),
        (232.0, 'Freeze checkpoints', '3 seeds × 40 epochs · conventional C & fused CZ'),
        (408.0, '2 × 2 paired scoring', f'{ho_rec} held-out records'),
    ]
    for cx, head, sub in steps:
        place_text(ax_mat, cx, 7.0, head, size=8.2, color=INK, bold=True)
        place_text(ax_mat, cx, 18.0, sub, size=8.0, color=SUBINK)

    draw_arrow(ax_mat, (124.0, 11.5), (138.0, 11.5), color=SPINE, lw=0.8)
    draw_arrow(ax_mat, (326.0, 11.5), (340.0, 11.5), color=SPINE, lw=0.8)

    t_top = 31.0
    col1_x, col2_x, col3_x, right_x = 0.0, 174.0, 320.0, 464.0
    draw_rule(ax_mat, (col1_x, t_top), (right_x, t_top), color=INK, lw=1.0)
    place_text(ax_mat, col1_x + 4.0, t_top + 12.0, 'Training strategy', size=8.2, color=INK, bold=True, ha='left')
    place_text(ax_mat, (col2_x + col3_x) / 2.0, t_top + 7.5, 'Restricted evaluation windows', size=8.2, color=INK, bold=True)
    place_text(ax_mat, (col2_x + col3_x) / 2.0, t_top + 18.0, '12 × 2 s interior bins, [3, 27) s', size=8.0, color=SUBINK)
    place_text(ax_mat, (col3_x + right_x) / 2.0, t_top + 7.5, 'Expanded evaluation windows', size=8.2, color=INK, bold=True)
    place_text(ax_mat, (col3_x + right_x) / 2.0, t_top + 18.0, 'Uniform full span, [0.07, 29.93] s', size=8.0, color=SUBINK)
    draw_rule(ax_mat, (col1_x, t_top + 25.0), (right_x, t_top + 25.0), color=SPINE, lw=0.6)

    row_a = t_top + 36.0
    draw_marker(ax_mat, col1_x + 7.5, row_a, 'A', ms=4.4)
    place_text(ax_mat, col1_x + 15.0, row_a, 'Strategy A:', size=8.1, color=INK, bold=True, ha='left')
    place_text(ax_mat, col1_x + 62.0, row_a, '[3, 27) s', size=8.0, color=SUBINK, ha='left')
    place_text(ax_mat, (col2_x + col3_x) / 2.0, row_a, 'In-range (matched span)', size=8.0, color=INK)
    place_text(ax_mat, (col3_x + right_x) / 2.0, row_a, 'Includes unseen edges', size=8.0, color=INK)

    draw_rule(ax_mat, (col1_x, t_top + 46.0), (right_x, t_top + 46.0), color=RULE, lw=0.55)

    row_b = t_top + 56.5
    draw_marker(ax_mat, col1_x + 7.5, row_b, 'B', ms=4.1)
    place_text(ax_mat, col1_x + 15.0, row_b, 'Strategy B:', size=8.1, color=INK, bold=True, ha='left')
    place_text(ax_mat, col1_x + 62.0, row_b, '[0.07, 29.93] s', size=8.0, color=SUBINK, ha='left')
    place_text(ax_mat, (col2_x + col3_x) / 2.0, row_b, 'In-range (interior subset)', size=8.0, color=INK)
    place_text(ax_mat, (col3_x + right_x) / 2.0, row_b, 'In-range (matched span)', size=8.0, color=INK)

    draw_rule(ax_mat, (col1_x, t_top + 66.5), (right_x, t_top + 66.5), color=INK, lw=1.0)

    place_text(
        ax_mat, col1_x + 2.0, t_top + 79.5,
        f'Within each column, frozen A and B checkpoints score identical held-out windows ({ho_rec} records, {ho_evt} earthquakes).',
        size=8.0, color=SUBINK, ha='left',
    )

    export_figure(fig, 2, column_groups=[['a_wave', 'a_win']])
