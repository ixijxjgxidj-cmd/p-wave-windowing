import matplotlib as mpl
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from .figures import (
    export_figure, minus_tick_formatter, read_csv,
)

TEXT_INK = '#111111'
COLOR_A = '#222222'
COLOR_B = '#1E5680'
COLOR_LINK = '#8C8C8C'
COLOR_DIVIDER = '#D8D8D8'
SEED_A = '#A7A7A7'
SEED_B = '#A5BBCC'


def build():
    paired = read_csv('Fig3_paired')
    seeds = read_csv('ESM3_seed_results')
    seeds = seeds[
        (seeds['epoch_budget'] == 40)
        & (seeds['evaluation'] == 'held_out')
        & (seeds['dataset'].isin(['CRLBD_expanded', 'CRLBD_restricted']))
        & (seeds['input'].isin(['C', 'CZ']))
    ].copy()

    order = [
        ('Expanded', 'C', 76),
        ('Expanded', 'CZ', 28),
        ('Restricted', 'C', -28),
        ('Restricted', 'CZ', -76),
    ]
    divider_y = 0
    arm_offset = 4.5
    seed_offsets = (10, 14.25, 18.5)
    plot_height = 202
    height = plot_height + 54

    fig_w_in, fig_h_in = 5.5, height / 72
    rc_override = {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'text.color': TEXT_INK,
        'axes.labelcolor': TEXT_INK,
        'axes.edgecolor': TEXT_INK,
        'axes.linewidth': 0.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': True,
        'axes.spines.bottom': True,
        'axes.grid': False,
        'axes.labelsize': 8.0,
        'xtick.labelsize': 8.0,
        'ytick.labelsize': 8.0,
        'xtick.color': TEXT_INK,
        'ytick.color': TEXT_INK,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    }

    with mpl.rc_context(rc_override):
        fig, (ax_abs, ax_dif) = plt.subplots(
            1, 2,
            figsize=(fig_w_in, fig_h_in),
            dpi=300,
            sharey=True,
            gridspec_kw={'width_ratios': [1.05, 1.0], 'wspace': 0.12},
        )
        ax_abs.set_label('a_abs')
        ax_dif.set_label('b_diff')

        fig.subplots_adjust(left=0.175, right=0.975, top=1 - 20 / height, bottom=34 / height, wspace=0.12)

        tag_dy = 7.0 / 72.0
        tag_dx_a = -22.0 / 72.0
        tag_dx_b = -12.0 / 72.0
        ax_abs.text(
            0.0, 1.0, 'a',
            transform=ax_abs.transAxes + mpl.transforms.ScaledTranslation(tag_dx_a, tag_dy, fig.dpi_scale_trans),
            ha='left', va='baseline', fontsize=9.0, fontweight='bold', color=TEXT_INK, clip_on=False,
        )
        ax_dif.text(
            0.0, 1.0, 'b',
            transform=ax_dif.transAxes + mpl.transforms.ScaledTranslation(tag_dx_b, tag_dy, fig.dpi_scale_trans),
            ha='left', va='baseline', fontsize=9.0, fontweight='bold', color=TEXT_INK, clip_on=False,
        )

        ax_abs.axhline(divider_y, color=COLOR_DIVIDER, lw=0.6, zorder=0)
        ax_dif.axhline(divider_y, color=COLOR_DIVIDER, lw=0.6, zorder=0)

        ax_dif.axvline(0.0, color=TEXT_INK, ls='--', lw=0.7, dashes=(4, 3), zorder=1)

        for eval_rule, inp, yval in order:
            row = paired[(paired['evaluation_rule'] == eval_rule) & (paired['input'] == inp)].iloc[0]
            ds_name = f'CRLBD_{eval_rule.lower()}'
            srows = seeds[(seeds['dataset'] == ds_name) & (seeds['input'] == inp)].sort_values('seed')
            if len(srows) != len(seed_offsets) or not srows.seed.is_unique:
                raise ValueError(f'Expected three fixed seeds for {eval_rule} {inp}')

            a_val = float(row['A_s'])
            b_val = float(row['B_s'])
            a_seeds = srows['A_s'].to_numpy()
            b_seeds = srows['B_s'].to_numpy()
            d_seeds = srows['B_minus_A_s'].to_numpy()

            a_level, b_level = yval + arm_offset, yval - arm_offset
            ax_abs.plot([a_val, b_val], [a_level, b_level], color=COLOR_LINK, lw=.8, zorder=1)

            ax_abs.scatter(
                a_seeds, [yval + step for step in reversed(seed_offsets)],
                marker='o', s=8, facecolors='white', edgecolors=SEED_A,
                linewidths=0.65, zorder=2,
            )
            ax_abs.scatter(
                b_seeds, [yval - step for step in seed_offsets],
                marker='s', s=8, facecolors=SEED_B, edgecolors=SEED_B,
                linewidths=0.4, zorder=2,
            )

            ax_abs.scatter(
                [b_val], [b_level],
                marker='s', s=24, facecolors=COLOR_B, edgecolors=COLOR_B,
                linewidths=0.6, zorder=3,
            )
            ax_abs.scatter(
                [a_val], [a_level],
                marker='o', s=26, facecolors='white', edgecolors=COLOR_A,
                linewidths=1.1, zorder=3.2,
            )

            diff = float(row['B_minus_A_s'])
            low = float(row['lower_s'])
            high = float(row['upper_s'])
            favors_b = diff < 0.0
            col = COLOR_B if favors_b else COLOR_A

            ax_dif.scatter(
                d_seeds, [yval - step + 3 for step in seed_offsets],
                marker='o', s=8,
                facecolors=SEED_B if favors_b else 'white',
                edgecolors=SEED_B if favors_b else SEED_A,
                linewidths=0.65 if not favors_b else 0.4,
                zorder=2,
            )

            ax_dif.errorbar(
                diff, yval,
                xerr=[[diff - low], [high - diff]],
                fmt='D',
                markersize=4.2 if favors_b else 3.15,
                markerfacecolor=COLOR_B if favors_b else 'white',
                markeredgecolor=col,
                markeredgewidth=0.6 if favors_b else .8,
                color=col,
                ecolor=col,
                elinewidth=0.95,
                capsize=2.2,
                capthick=0.85,
                zorder=3,
            )

        ax_abs.set_ylim(-plot_height / 2, plot_height / 2)
        ax_abs.set_yticks([level for _, _, level in order])
        ax_abs.set_yticklabels([inp for _, inp, _ in order], fontsize=8, color=TEXT_INK)

        for axis in (ax_abs, ax_dif):
            axis.grid(False)
            axis.minorticks_off()
            axis.spines['top'].set_visible(False)
            axis.spines['right'].set_visible(False)
            axis.spines['left'].set_visible(True)
            axis.spines['bottom'].set_visible(True)
            axis.spines['left'].set_linewidth(0.6)
            axis.spines['bottom'].set_linewidth(0.6)
            axis.spines['left'].set_color(TEXT_INK)
            axis.spines['bottom'].set_color(TEXT_INK)
            axis.tick_params(
                axis='both', which='major', direction='out',
                length=3.0, width=0.6, colors=TEXT_INK, labelsize=8,
            )

        ax_dif.tick_params(axis='y', labelleft=False)

        group_offset = mpl.transforms.ScaledTranslation(-25.0 / 72.0, 0.0, fig.dpi_scale_trans)
        group_transform = ax_abs.get_yaxis_transform() + group_offset
        ax_abs.text(
            0.0, 52, 'Expanded', transform=group_transform,
            ha='right', va='center', fontsize=8, fontweight='normal', color=TEXT_INK, clip_on=False,
        )
        ax_abs.text(
            0.0, -52, 'Restricted', transform=group_transform,
            ha='right', va='center', fontsize=8, fontweight='normal', color=TEXT_INK, clip_on=False,
        )

        ax_abs.set_xlim(0.0, 1.44)
        ax_abs.set_xticks([0.0, 0.4, 0.8, 1.2])
        ax_abs.xaxis.set_major_formatter(minus_tick_formatter(1))
        ax_abs.set_xlabel('Event-equal MAE (s)', fontsize=8.0, color=TEXT_INK, labelpad=4.5)

        legend_handles = [
            Line2D(
                [], [], ls='none', marker='o', markersize=4.8,
                markerfacecolor='white', markeredgecolor=COLOR_A, markeredgewidth=1.1,
                label='Strategy A: [3, 27) s',
            ),
            Line2D(
                [], [], ls='none', marker='s', markersize=4.5,
                markerfacecolor=COLOR_B, markeredgecolor=COLOR_B, markeredgewidth=0.6,
                label='Strategy B: [0.07, 29.93] s',
            ),
        ]
        legend = ax_abs.legend(
            handles=legend_handles,
            loc='center right',
            bbox_to_anchor=(0.99, -72),
            bbox_transform=ax_abs.get_yaxis_transform(),
            frameon=False,
            fontsize=8,
            labelcolor=TEXT_INK,
            handlelength=1,
            handletextpad=0.35,
            labelspacing=0.35,
            borderpad=0.1,
            borderaxespad=0.0,
        )

        ax_dif.set_xlim(-0.78, 0.25)
        ax_dif.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2])
        ax_dif.xaxis.set_major_formatter(minus_tick_formatter(1))
        ax_dif.set_xlabel('Paired difference, B − A (s)', fontsize=8.0, color=TEXT_INK, labelpad=4.5)

        fig.canvas.draw()
        legend_area = legend.get_window_extent(fig.canvas.get_renderer()).padded(8 * fig.dpi / 72)
        for collection in ax_abs.collections:
            centers = collection.get_offset_transform().transform(collection.get_offsets())
            if any(legend_area.contains(*point) for point in centers):
                raise ValueError('Legend too close to a plotted point')

        export_figure(
            fig,
            3,
            expected_width_mm=fig_w_in * 25.4,
            min_font_pt=8,
            png_dpi=300,
            row_groups=[['a_abs', 'b_diff']],
        )
