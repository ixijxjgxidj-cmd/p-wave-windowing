from matplotlib.lines import Line2D

from .figures import (
    BLUE, BLUE_MID, CONNECTOR, GRID, INK, RULE, SUBINK, VERMILION, VERMILION_MID, WHITE,
    add_panel, draw_marker, export_figure, fmt_minus, make_canvas,
    minus_tick_formatter, panel_tag, read_csv,
)


def seed_y_offsets(vals, threshold, step=0.068):
    """Deterministic vertical separation for tightly clustered seeds (n = 3) with zero x-distortion."""
    order_idx = sorted(range(len(vals)), key=lambda k: vals[k])
    offsets = [0.0] * len(vals)
    d01 = abs(vals[order_idx[1]] - vals[order_idx[0]])
    d12 = abs(vals[order_idx[2]] - vals[order_idx[1]])
    if d01 < threshold and d12 < threshold:
        offsets[order_idx[0]] = -step
        offsets[order_idx[1]] = 0.0
        offsets[order_idx[2]] = +step
    elif d01 < threshold:
        offsets[order_idx[0]] = -step * 0.85
        offsets[order_idx[1]] = +step * 0.85
    elif d12 < threshold:
        offsets[order_idx[1]] = -step * 0.85
        offsets[order_idx[2]] = +step * 0.85
    return offsets


def build():
    paired = read_csv('Fig3_paired')
    seeds = read_csv('ESM3_seed_results')
    seeds = seeds[
        (seeds['epoch_budget'] == 40)
        & (seeds['dataset'].isin(['CRLBD_expanded', 'CRLBD_restricted']))
        & (seeds['input'].isin(['C', 'CZ']))
    ].copy()

    order = [
        ('Expanded', 'C', 3.0),
        ('Expanded', 'CZ', 1.90),
        ('Restricted', 'C', 0.50),
        ('Restricted', 'CZ', -0.60),
    ]
    divider_y = 1.20

    fig = make_canvas(234.0)

    row1_handles = [
        Line2D([], [], color=BLUE, marker='o', mfc=WHITE, mec=BLUE, mew=1.25, ms=4.6, ls='none',
               label='Strategy A: restricted [3, 27) s'),
        Line2D([], [], color=VERMILION, marker='s', mfc=VERMILION, mec=VERMILION, mew=0.7, ms=4.3, ls='none',
               label='Strategy B: expanded [0.07, 29.93] s'),
    ]
    row2_handles = [
        Line2D([], [], color=BLUE_MID, marker='o', mfc=WHITE, mec=BLUE_MID, mew=0.8, ms=2.8, ls='none',
               label=r'Seeds ($\mathit{n} = 3$; A open, B solid)'),
        Line2D([], [], color=VERMILION, marker='D', mfc=VERMILION, mec=VERMILION, mew=0.6, ms=3.5, ls='none',
               label='Paired B − A < 0 (favors B)'),
        Line2D([], [], color=BLUE, marker='D', mfc=WHITE, mec=BLUE, mew=1.1, ms=3.5, ls='none',
               label='Paired B − A > 0 (favors A)'),
    ]
    fig.legend(
        handles=row1_handles, ncol=2, loc='upper center', bbox_to_anchor=(0.51, 0.990),
        handlelength=1.0, handletextpad=0.45, borderaxespad=0.0, borderpad=0.04,
        fontsize=8.1, columnspacing=1.5, labelcolor=INK,
    )
    fig.legend(
        handles=row2_handles, ncol=3, loc='upper center', bbox_to_anchor=(0.51, 0.922),
        handlelength=1.0, handletextpad=0.38, borderaxespad=0.0, borderpad=0.04,
        fontsize=8.0, columnspacing=1.0, labelcolor=SUBINK,
    )
    fig.text(
        0.51, 0.848, 'Corinth Rift (CRLBD) held-out · 40-epoch frozen checkpoints',
        ha='center', va='top', fontsize=8.0, color=SUBINK,
    )


    ax_abs = add_panel(fig, 'a_abs', 72.0, 66.0, 104.0, 130.0)
    ax_dif = add_panel(fig, 'b_diff', 192.0, 66.0, 140.0, 130.0)

    panel_tag(ax_abs, 'a', dx_pt=-64.0, dy_pt=12.0)
    panel_tag(ax_dif, 'b', dx_pt=-14.0, dy_pt=12.0)

    ax_dif.axvline(0.0, color=INK, lw=0.9, zorder=2)

    ax_dif.text(-0.03, 3.68, '← Favors B', ha='right', va='bottom', fontsize=8.0, color=SUBINK, clip_on=False)
    ax_dif.text(0.025, 3.68, 'Favors A →', ha='left', va='bottom', fontsize=8.0, color=SUBINK, clip_on=False)


    summary_x = 0.37
    ax_dif.text(summary_x, 3.68, 'B − A (97.5% descriptive interval, s)', ha='left', va='bottom',
                fontsize=8.0, fontweight='bold', color=INK, clip_on=False)

    ax_abs.axhline(divider_y, color=RULE, lw=0.65, zorder=1)
    ax_dif.axhline(divider_y, color=RULE, lw=0.65, zorder=1)

    for eval_rule, inp, yval in order:
        row = paired[(paired['evaluation_rule'] == eval_rule) & (paired['input'] == inp)].iloc[0]
        ds_name = f'CRLBD_{eval_rule.lower()}'
        srows = seeds[(seeds['dataset'] == ds_name) & (seeds['input'] == inp)].sort_values('seed')


        dy_a = 0.13
        dy_b = -0.13
        ax_abs.plot([row['A_s'], row['B_s']], [yval + dy_a, yval + dy_b], color=CONNECTOR, lw=1.05, zorder=3)

        a_seed_vals = srows['A_s'].to_numpy()
        b_seed_vals = srows['B_s'].to_numpy()
        d_seed_vals = srows['B_minus_A_s'].to_numpy()


        a_yoff = seed_y_offsets(a_seed_vals, threshold=0.055, step=0.072)
        b_yoff = seed_y_offsets(b_seed_vals, threshold=0.055, step=0.072)

        for s_idx, a_sv in enumerate(a_seed_vals):
            ax_abs.plot(
                a_sv, yval + dy_a + 0.25 + a_yoff[s_idx], marker='o', ms=2.4,
                mfc=WHITE, mec=BLUE_MID, mew=0.75, zorder=4,
            )
        for s_idx, b_sv in enumerate(b_seed_vals):
            ax_abs.plot(
                b_sv, yval + dy_b - 0.25 + b_yoff[s_idx], marker='s', ms=2.3,
                mfc=VERMILION_MID, mec=WHITE, mew=0.35, zorder=4,
            )

        draw_marker(ax_abs, row['A_s'], yval + dy_a, 'A', ms=4.3, zorder=6)
        draw_marker(ax_abs, row['B_s'], yval + dy_b, 'B', ms=4.0, zorder=6)


        diff = float(row['B_minus_A_s'])
        low = float(row['lower_s'])
        high = float(row['upper_s'])
        favors_b = diff < 0.0
        col = VERMILION if favors_b else BLUE
        seed_col = VERMILION_MID if favors_b else BLUE_MID

        d_yoff = seed_y_offsets(d_seed_vals, threshold=0.025, step=0.068)
        for s_idx, d_sv in enumerate(d_seed_vals):
            ax_dif.plot(
                d_sv, yval - 0.30 + d_yoff[s_idx], marker='o', ms=2.3,
                mfc=seed_col if favors_b else WHITE, mec=seed_col, mew=0.75, zorder=4,
            )

        ax_dif.plot([low, high], [yval, yval], color=col, lw=1.15, zorder=4)
        ax_dif.plot([low, low], [yval - 0.09, yval + 0.09], color=col, lw=0.9, zorder=4)
        ax_dif.plot([high, high], [yval - 0.09, yval + 0.09], color=col, lw=0.9, zorder=4)
        ax_dif.plot(
            diff, yval, marker='D', ms=2.8,
            mfc=VERMILION if favors_b else WHITE,
            mec=VERMILION if favors_b else BLUE,
            mew=0.55 if favors_b else 0.90,
            zorder=6,
        )

        ci_text = f'{fmt_minus(diff, 3, plus=True)} [{fmt_minus(low, 3, plus=True)}, {fmt_minus(high, 3, plus=True)}]'
        ax_dif.text(summary_x, yval, ci_text, ha='left', va='center', fontsize=8.0, color=INK, clip_on=False)

    for axis in (ax_abs, ax_dif):
        axis.set_ylim(-1.22, 3.62)
        axis.grid(axis='x', color=GRID, lw=0.5)
        axis.spines['left'].set_visible(False)

    ax_abs.set_xlim(0.0, 1.45)
    ax_abs.set_xticks([0.0, 0.4, 0.8, 1.2])
    ax_abs.xaxis.set_major_formatter(minus_tick_formatter(1))
    ax_abs.set_xlabel('Event-equal MAE (s)', labelpad=5.5)
    ax_abs.set_yticks([y for _, _, y in order])
    ax_abs.set_yticklabels([inp for _, inp, _ in order])
    ax_abs.tick_params(axis='y', length=0, pad=6.0)

    ax_abs.text(-0.24, 2.45, 'Expanded\nwindows', transform=ax_abs.get_yaxis_transform(),
                ha='right', va='center', fontsize=8.1, fontweight='bold', color=INK, clip_on=False)
    ax_abs.text(-0.24, -0.05, 'Restricted\nwindows', transform=ax_abs.get_yaxis_transform(),
                ha='right', va='center', fontsize=8.1, fontweight='bold', color=INK, clip_on=False)
    ax_abs.text(-0.04, 3.68, 'Input', transform=ax_abs.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=8.0, color=SUBINK, clip_on=False)

    ax_dif.set_xlim(-0.78, 0.24)
    ax_dif.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2])
    ax_dif.xaxis.set_major_formatter(minus_tick_formatter(1))
    ax_dif.set_xlabel('Paired difference, B − A (s)', labelpad=5.5)
    ax_dif.set_yticks([y for _, _, y in order])
    ax_dif.set_yticklabels([])
    ax_dif.tick_params(axis='y', length=0)

    export_figure(fig, 3, row_groups=[['a_abs', 'b_diff']])
