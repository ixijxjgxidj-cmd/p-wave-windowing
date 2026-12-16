from matplotlib.patches import Patch
import numpy as np

from .figures import (
    BLUE, CONNECTOR, GRID, INK, MUTED, RULE, SLATE_BAR, SUBINK, VERMILION, WHITE,
    add_panel, add_strategy_legend, draw_marker, export_figure, fmt_minus,
    make_canvas, minus_tick_formatter, panel_tag, read_csv,
)


def build():
    bins_df = read_csv('Fig4a_positions')
    bins_cz = bins_df[(bins_df['input'] == 'CZ') & (bins_df['epoch_budget'] == 40)].copy()

    seg_df = read_csv('Fig4b_segments')
    seg_cz = seg_df[seg_df['input'] == 'CZ'].set_index('segment')


    pooled_df = read_csv('ESM3_pooled_results')
    br_overall = pooled_df[
        (pooled_df['dataset'] == 'BR')
        & (pooled_df['input'] == 'CZ')
        & (pooled_df['epoch_budget'] == 40)
        & (pooled_df['evaluation'] == 'fixed')
        & (pooled_df['position_s'] == 'all')
    ].iloc[0]
    overall_lo = float(br_overall['lower_s'])
    overall_hi = float(br_overall['upper_s'])

    fig = make_canvas(408.0)
    add_strategy_legend(
        fig, anchor=(0.54, 0.992), ncol=2,
        subtitle='Fused CZ (40-epoch frozen checkpoints)',
        subtitle_y=0.952,
    )


    facets = [
        ('a_ca', 'California (CEED)', 'California', (0.0, 7.0), [0, 2, 4, 6], 86.0),
        ('a_pnw', 'Pacific Northwest (PNSN)', 'Pacific Northwest', (0.0, 7.0), [0, 2, 4, 6], 222.0),
        ('a_br', 'Brazil (BR; 0–20 s scale)', 'BR', (0.0, 20.0), [0, 5, 10, 15, 20], 358.0),
    ]
    bin_labels = ['[0.07, 3)', '[3, 4)', '[4, 8)', '[8, 12)', '[12, 27)', '[27, 29.93]']
    y_positions = np.arange(len(bin_labels))[::-1]
    dy_pair = 0.205

    for idx, (ax_name, title, ds_key, xlim, xticks, left_pt) in enumerate(facets):
        ax = add_panel(fig, ax_name, left_pt, 62.0, 118.0, 134.0)
        if idx == 0:
            panel_tag(ax, 'a', dx_pt=-78.0, dy_pt=16.0)

        sub = bins_cz[bins_cz['dataset'] == ds_key].sort_values('bin_id')
        trailing_diff = float(sub[sub['bin_id'] == 6]['B_minus_A_s'].iloc[0])


        ax.axhline(4.5, color=RULE, lw=0.6, ls='--', zorder=1)
        ax.axhline(0.5, color=RULE, lw=0.6, ls='--', zorder=1)

        if ds_key == 'BR':
            ax.axvline(7.0, color=MUTED, lw=0.75, ls='--', zorder=1)
            ax.text(7.45, 5.0, '7 s', ha='left', va='center', fontsize=8.0, color=SUBINK)

        for yval, (_, row) in zip(y_positions, sub.iterrows()):
            a_v, b_v = float(row['A_s']), float(row['B_s'])
            y_a = yval + dy_pair
            y_b = yval - dy_pair
            ax.plot([a_v, b_v], [y_a, y_b], color=CONNECTOR, lw=1.05, zorder=3)
            draw_marker(ax, b_v, y_b, 'B', ms=4.1, zorder=5)
            draw_marker(ax, a_v, y_a, 'A', ms=4.4, zorder=6)

        ax.set_xlim(*xlim)
        ax.set_ylim(-0.62, 5.62)
        ax.set_xticks(xticks)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(bin_labels if idx == 0 else [])
        ax.tick_params(axis='y', length=0, pad=5.0)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', color=GRID, lw=0.5)
        ax.set_title(title, fontsize=8.3, fontweight='bold', color=INK, pad=18.0)

        ax.text(
            0.5, 1.04, f'Trailing B − A = {fmt_minus(trailing_diff, 3)} s',
            transform=ax.transAxes, ha='center', va='bottom', fontsize=8.0, color=SUBINK, clip_on=False,
        )
        if idx == 1:
            ax.set_xlabel('Conditional event-equal MAE (s)', labelpad=5.5)
        if idx == 0:
            ax.set_ylabel('P arrival in 30 s window (s)', labelpad=6.0)


    ax_wt = add_panel(fig, 'b_wt', 86.0, 268.0, 118.0, 108.0)
    ax_val = add_panel(fig, 'b_val', 222.0, 268.0, 254.0, 108.0)
    panel_tag(ax_wt, 'b', dx_pt=-78.0, dy_pt=16.0)

    seg_rows = [
        ('Leading', 'Leading\n[0.07, 3) s', 3.4),
        ('Interior', 'Interior\n[3, 27) s', 2.1),
        ('Trailing', 'Trailing\n[27, 29.93] s', 0.8),
    ]
    total_y = -0.45
    divider_y = 0.12

    for axis in (ax_wt, ax_val):
        axis.axhline(2.75, color=GRID, lw=0.55, zorder=1)
        axis.axhline(1.45, color=GRID, lw=0.55, zorder=1)
        axis.axhline(divider_y, color=INK, lw=0.7, zorder=1)
        axis.set_ylim(-0.95, 4.15)
        axis.spines['left'].set_visible(False)


    ax_wt.set_xlim(0.0, 100.0)
    ax_wt.set_xticks([0, 25, 50, 75, 100])
    ax_wt.set_xlabel('Weight share (%)', labelpad=5.0)
    ax_wt.text(50.0, 4.30, 'BR weight share', ha='center', va='bottom',
               fontsize=8.1, fontweight='bold', color=INK, clip_on=False)

    for seg_key, _, yval in seg_rows:
        wt_pct = float(seg_cz.loc[seg_key, 'weight_share']) * 100.0
        ax_wt.barh(yval, wt_pct, height=0.46, color=SLATE_BAR, edgecolor='none', zorder=3)
        if wt_pct > 45.0:
            ax_wt.text(wt_pct - 4.0, yval, f'{wt_pct:.2f}%', ha='right', va='center',
                       fontsize=8.0, fontweight='bold', color=WHITE, zorder=5)
        else:
            ax_wt.text(wt_pct + 3.5, yval, f'{wt_pct:.2f}%', ha='left', va='center',
                       fontsize=8.0, color=INK, zorder=5)

    wt_sum = float(seg_cz['weight_share'].sum()) * 100.0
    ax_wt.text(2.0, total_y, f'Sum = {wt_sum:.2f}%', ha='left', va='center', fontsize=8.0, color=SUBINK)
    ax_wt.set_yticks([y for _, _, y in seg_rows] + [total_y])
    ax_wt.set_yticklabels([lbl for _, lbl, _ in seg_rows] + ['Overall\n' + r'($\sum \mathit{K}_{\mathit{g}}$)'])
    ax_wt.tick_params(axis='y', length=0, pad=5.0)


    ax_val.axvline(0.0, color=INK, lw=1.0, zorder=2)

    bar_h = 0.28
    offset = 0.24
    k_sum = 0.0
    for seg_key, _, yval in seg_rows:
        row = seg_cz.loc[seg_key]
        cond = float(row['B_minus_A_s'])
        cond_lo = float(row['B_minus_A_lower_s'])
        cond_hi = float(row['B_minus_A_upper_s'])
        k_val = float(row['K_s'])
        k_sum += k_val

        col = VERMILION if cond < 0.0 else BLUE

        ax_val.barh(yval + offset, cond, height=bar_h, facecolor=WHITE, edgecolor=col, lw=1.25, zorder=3)
        ax_val.plot([cond_lo, cond_hi], [yval + offset, yval + offset], color=INK, lw=0.95, zorder=4)
        ax_val.plot([cond_lo, cond_lo], [yval + offset - 0.07, yval + offset + 0.07], color=INK, lw=0.85, zorder=4)
        ax_val.plot([cond_hi, cond_hi], [yval + offset - 0.07, yval + offset + 0.07], color=INK, lw=0.85, zorder=4)

        if cond >= 0.0:
            ax_val.text(cond_hi + 0.28, yval + offset, fmt_minus(cond, 3, plus=True),
                        ha='left', va='center', fontsize=8.0, color=INK)
        else:
            ax_val.text(cond_lo - 0.24, yval + offset, fmt_minus(cond, 3),
                        ha='right', va='center', fontsize=8.0, color=INK)

        ax_val.barh(yval - offset, k_val, height=bar_h, facecolor=col, edgecolor='none', zorder=3)
        if k_val >= 0.0:
            ax_val.text(k_val + 0.28, yval - offset, fmt_minus(k_val, 3, plus=True),
                        ha='left', va='center', fontsize=8.0, color=INK)
        else:
            ax_val.text(k_val - 0.28, yval - offset, fmt_minus(k_val, 3),
                        ha='right', va='center', fontsize=8.0, color=INK)


    ax_val.barh(total_y, k_sum, height=0.34, facecolor=BLUE, edgecolor='none', zorder=3)
    ax_val.plot([overall_lo, overall_hi], [total_y, total_y], color=WHITE, lw=2.3, zorder=4)
    ax_val.plot([overall_lo, overall_lo], [total_y - 0.09, total_y + 0.09], color=WHITE, lw=2.1, zorder=4)
    ax_val.plot([overall_hi, overall_hi], [total_y - 0.09, total_y + 0.09], color=WHITE, lw=2.1, zorder=4)
    ax_val.plot([overall_lo, overall_hi], [total_y, total_y], color=INK, lw=0.95, zorder=5)
    ax_val.plot([overall_lo, overall_lo], [total_y - 0.08, total_y + 0.08], color=INK, lw=0.85, zorder=5)
    ax_val.plot([overall_hi, overall_hi], [total_y - 0.08, total_y + 0.08], color=INK, lw=0.85, zorder=5)
    ax_val.text(overall_hi + 0.30, total_y, fmt_minus(k_sum, 3, plus=True),
                ha='left', va='center', fontsize=8.1, fontweight='bold', color=INK)

    ax_val.set_xlim(-8.8, 9.8)
    ax_val.set_xticks([-8, -6, -4, -2, 0, 2, 4, 6, 8])
    ax_val.xaxis.set_major_formatter(minus_tick_formatter())
    ax_val.set_xlabel('Paired MAE difference or global contribution, B − A (s)', labelpad=5.0)
    ax_val.set_yticks([y for _, _, y in seg_rows] + [total_y])
    ax_val.set_yticklabels([])
    ax_val.tick_params(axis='y', length=0)

    ax_val.text(-0.35, 4.30, '← Favors B', ha='right', va='bottom', fontsize=8.0, color=SUBINK, clip_on=False)
    ax_val.text(0.35, 4.30, 'Favors A →', ha='left', va='bottom', fontsize=8.0, color=SUBINK, clip_on=False)


    bar_handles = [
        Patch(facecolor=WHITE, edgecolor=INK, lw=1.15, label='Conditional B − A (95% descriptive interval)'),
        Patch(facecolor=BLUE, edgecolor='none', label=r'Global contribution $\mathit{K}_{\mathit{g}}$ (Overall: 95% desc. int.)'),
    ]
    ax_val.legend(
        handles=bar_handles, ncol=2, loc='upper center', bbox_to_anchor=(0.32, 1.30),
        handlelength=1.0, handletextpad=0.35, columnspacing=0.85, fontsize=8.0, labelcolor=INK,
    )

    export_figure(
        fig, 4,
        has_subscript=True,
        row_groups=[['a_ca', 'a_pnw', 'a_br'], ['b_wt', 'b_val']],
        column_groups=[['a_ca', 'b_wt']],
    )
