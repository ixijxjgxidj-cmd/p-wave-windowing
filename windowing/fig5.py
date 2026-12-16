import numpy as np

from .figures import (
    BAND_EDGE, BLUE, BLUE_MID, GRID, INK, MUTED, RULE, SPINE, SUBINK,
    VERMILION, WHITE,
    add_panel, add_strategy_legend, draw_marker, export_figure, fmt_minus,
    make_canvas, panel_tag, read_csv,
)


def fmt_int(value):
    return f'{int(round(float(value))):,}'


def build():
    shift = read_csv('Fig5a_positions')
    shift_cz = shift[shift['input'] == 'CZ'].sort_values('position_s').copy()

    pairs = read_csv('Fig5b_pairs')
    pairs_cz = pairs[pairs['input'] == 'CZ'].set_index('dataset')

    main_df = shift_cz[shift_cz['position_s'] <= 20.5].copy()
    zoom_df = shift_cz[shift_cz['position_s'] >= 23.5].copy()


    n_1_15 = fmt_int(main_df[main_df['position_s'] <= 15.5]['records'].iloc[0])
    n_20 = fmt_int(main_df[main_df['position_s'] > 15.5]['records'].iloc[0])
    n_zoom = fmt_int(zoom_df['records'].iloc[0])
    ca_pairs = fmt_int(pairs_cz.loc['California', 'pairs'])
    br_pairs = fmt_int(pairs_cz.loc['BR', 'pairs'])

    fig = make_canvas(344.0)
    add_strategy_legend(
        fig, anchor=(0.53, 0.992), ncol=2,
        subtitle='Fused CZ (40-epoch frozen checkpoints)',
        subtitle_y=0.946,
        show_lines=True,
    )

    ax_main = add_panel(fig, 'a_main', 52.0, 74.0, 190.0, 122.0)
    ax_zoom = add_panel(fig, 'a_zoom', 256.0, 74.0, 222.0, 122.0)
    panel_tag(ax_main, 'a', dx_pt=-44.0, dy_pt=24.0)

    fig.text(
        52.0 / (174.0 / 25.4 * 72.0),
        1.0 - 50.0 / 344.0,
        'Brazil (BR network) · 19-position within-record recrop',
        ha='left', va='baseline', fontsize=8.3, fontweight='bold', color=INK,
    )


    ax_main.axvspan(0.0, 3.0, facecolor=BAND_EDGE, zorder=0)
    ax_main.axvline(3.0, color=MUTED, lw=0.75, ls='--', zorder=1)
    ax_main.text(3.4, 22.0, '← Leading edge (< 3 s)', ha='left', va='top', fontsize=8.0, color=SUBINK)

    ax_zoom.axvspan(27.0, 29.93, facecolor=BAND_EDGE, zorder=0)
    ax_zoom.axvline(27.0, color=MUTED, lw=0.75, ls='--', zorder=1)
    ax_zoom.text(27.14, 22.0, 'Trailing edge (≥ 27 s)', ha='left', va='top', fontsize=8.0, color=SUBINK)


    for axis, df_part, cap_dx in ((ax_main, main_df, 0.22), (ax_zoom, zoom_df, 0.065)):
        pos = df_part['position_s'].to_numpy()
        for strat, col, ci_col, ls, mkr, mfc, mew, ms, lw_ci, z_line, z_mkr in (
            ('B', VERMILION, VERMILION, '-', 's', VERMILION, 0.65, 4.2, 0.95, 4, 5),
            ('A', BLUE, BLUE_MID, '--', 'o', WHITE, 1.2, 3.7, 0.95, 4, 6),
        ):
            mean_v = df_part[f'{strat}_s'].to_numpy()
            low_v = df_part[f'{strat}_lower_s'].to_numpy()
            high_v = df_part[f'{strat}_upper_s'].to_numpy()
            axis.vlines(pos, low_v, high_v, color=ci_col, lw=lw_ci, zorder=2)
            axis.hlines(low_v, pos - cap_dx, pos + cap_dx, color=ci_col, lw=0.8, zorder=2)
            axis.hlines(high_v, pos - cap_dx, pos + cap_dx, color=ci_col, lw=0.8, zorder=2)
            axis.plot(pos, mean_v, color=col, lw=1.25, ls=ls, zorder=z_line)
            axis.plot(pos, mean_v, ls='none', marker=mkr, ms=ms, mfc=mfc, mec=col, mew=mew, zorder=z_mkr)

        axis.set_ylim(0.0, 23.0)
        axis.set_yticks([0, 5, 10, 15, 20])
        axis.grid(axis='y', color=GRID, lw=0.5)

    ax_main.set_xlim(0.0, 21.3)
    ax_main.set_xticks([1, 3, 5, 10, 15, 20])
    ax_main.set_ylabel('Event-equal MAE (s)', labelpad=5.0)
    ax_main.text(
        0.0, 1.03, rf'$\mathit{{n}} = {n_1_15.replace(",", "{,}")}$ (1–15 s), ${n_20.replace(",", "{,}")}$ (20 s)',
        transform=ax_main.transAxes, ha='left', va='bottom', fontsize=8.0, color=SUBINK, clip_on=False,
    )

    ax_zoom.set_xlim(23.4, 29.93)
    ax_zoom.set_xticks([24, 26, 27, 28, 29, 29.5])
    ax_zoom.set_xticklabels(['24', '26', '27', '28', '29', '29.5'])
    ax_zoom.set_yticklabels([])
    ax_zoom.tick_params(axis='y', length=0)
    ax_zoom.spines['left'].set_visible(False)
    ax_zoom.text(
        1.0, 1.03, rf'Late-window zoom ($\mathit{{n}} = {n_zoom.replace(",", "{,}")}$/position)',
        transform=ax_zoom.transAxes, ha='right', va='bottom', fontsize=8.0, color=SUBINK, clip_on=False,
    )

    d_y = 0.025
    ax_main.plot([1.0 - 0.015, 1.0 + 0.015], [-d_y, d_y], transform=ax_main.transAxes,
                 color=SPINE, lw=0.85, clip_on=False)
    ax_zoom.plot([-0.013, 0.013], [-d_y, d_y], transform=ax_zoom.transAxes,
                 color=SPINE, lw=0.85, clip_on=False)

    fig.text(
        (52.0 + 478.0) / 2.0 / (174.0 / 25.4 * 72.0),
        1.0 - 222.0 / 344.0,
        'Target P arrival position in 30 s window (s)',
        ha='center', va='center', fontsize=8.5, color=INK,
    )

    ax_ov = add_panel(fig, 'b_overlap', 106.0, 252.0, 224.0, 56.0)
    panel_tag(ax_ov, 'b', dx_pt=-98.0, dy_pt=10.0)

    right_col_x = 15.2 + (478.0 - 330.0) / 224.0 * 15.2
    ax_ov.text(right_col_x, 1.66, 'B − A (95% descriptive interval, s)', ha='right', va='bottom',
               fontsize=8.0, fontweight='bold', color=INK, clip_on=False)
    ax_ov.axhline(0.5, color=RULE, lw=0.6, zorder=1)

    rows = [
        ('California', f'California (CEED)\n{ca_pairs} pairs', 1.0),
        ('BR', f'Brazil (BR network)\n{br_pairs} pairs', 0.0),
    ]
    for ds_key, _, yval in rows:
        row = pairs_cz.loc[ds_key]
        a_val, a_lo, a_hi = float(row['A_s']), float(row['A_lower_s']), float(row['A_upper_s'])
        b_val, b_lo, b_hi = float(row['B_s']), float(row['B_lower_s']), float(row['B_upper_s'])
        diff = float(row['B_minus_A_s'])
        d_lo = float(row['B_minus_A_lower_s'])
        d_hi = float(row['B_minus_A_upper_s'])

        ax_ov.plot([a_lo, a_hi], [yval + 0.16, yval + 0.16], color=BLUE, lw=1.2, zorder=4)
        ax_ov.plot([a_lo, a_lo], [yval + 0.10, yval + 0.22], color=BLUE, lw=0.85, zorder=4)
        ax_ov.plot([a_hi, a_hi], [yval + 0.10, yval + 0.22], color=BLUE, lw=0.85, zorder=4)

        ax_ov.plot([b_lo, b_hi], [yval - 0.16, yval - 0.16], color=VERMILION, lw=1.2, zorder=4)
        ax_ov.plot([b_lo, b_lo], [yval - 0.22, yval - 0.10], color=VERMILION, lw=0.85, zorder=4)
        ax_ov.plot([b_hi, b_hi], [yval - 0.22, yval - 0.10], color=VERMILION, lw=0.85, zorder=4)

        draw_marker(ax_ov, a_val, yval + 0.16, 'A', ms=4.4, zorder=6)
        draw_marker(ax_ov, b_val, yval - 0.16, 'B', ms=4.1, zorder=6)

        ax_ov.text(
            right_col_x, yval,
            f'{fmt_minus(diff, 3, plus=True)} [{fmt_minus(d_lo, 3, plus=True)}, {fmt_minus(d_hi, 3, plus=True)}]',
            ha='right', va='center', fontsize=8.0, color=INK, clip_on=False,
        )

    ax_ov.set_xlim(0.0, 15.2)
    ax_ov.set_ylim(-0.55, 1.55)
    ax_ov.set_xticks([0, 3, 6, 9, 12, 15])
    ax_ov.set_yticks([1.0, 0.0])
    ax_ov.set_yticklabels([lbl for _, lbl, _ in rows])
    ax_ov.tick_params(axis='y', length=0, pad=6.0)
    ax_ov.spines['left'].set_visible(False)
    ax_ov.grid(axis='x', color=GRID, lw=0.5)
    ax_ov.set_xlabel('Event-equal mean absolute pick difference on 15 s pairs (s)', labelpad=5.5)

    export_figure(fig, 5, row_groups=[['a_main', 'a_zoom']])
