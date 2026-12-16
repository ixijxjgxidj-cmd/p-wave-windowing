from .results_style import (
    CHARCOAL, CONNECTOR, GREY, GUIDE, INK, PRUSSIAN, WHITE, WIDTH, canvas, chart,
    configure, dot, key, label, letter, np, output, read,
)


def signed(amount):
    return f'{amount:+.3f}'.replace('-', '−')


def difference_color(amount):
    return PRUSSIAN if amount < 0 else CHARCOAL


def position():
    configure()
    points = read('Fig4a_positions').query('input == "CZ" and epoch_budget == 40')
    segments = read('Fig4b_segments').query('input == "CZ"').set_index('segment').loc[
        ['Leading', 'Interior', 'Trailing']
    ]
    height = 404
    figure = canvas(height)

    def text(left, top, value, size=9, color=INK, bold=False, align='center'):
        figure.text(left / WIDTH, 1 - top / height, value, ha=align, va='center',
                    size=size, color=color, weight='bold' if bold else 'normal')

    text(24, 10, 'Conditional MAE (s)', 10, bold=True, align='left')
    key(figure, (.735, 1 - 4 / height))
    text(66, 31, 'P position (s)', 8.5, GREY, align='right')
    text(66, 187, 'Trailing-edge', 8.5, INK, True, 'right')
    text(66, 198, 'ΔMAE (B − A)', 8.5, INK, True, 'right')
    regions = [('California', 7), ('Pacific Northwest', 7), ('BR', 20)]
    bins = points.loc[points.dataset == 'California'].sort_values('bin_id').position_s.tolist()
    for index, (region, limit) in enumerate(regions):
        data = points.loc[points.dataset == region].sort_values('bin_id')
        assert data.bin_id.tolist() == list(range(1, 7)) and data.position_s.tolist() == bins
        np.testing.assert_allclose(data.B_s - data.A_s, data.B_minus_A_s, atol=1e-12, rtol=0)
        left = 74 + 142 * index
        axis = chart(figure, f'a{index + 1}', left, 42, 127, 117)
        if index == 0:
            letter(axis, 'a', -68, 32)
        title = 'BR network' if region == 'BR' else region
        text(left + 63.5, 31, f'{title}   (0–{limit} s)', 9, bold=True)
        axis.set(xlim=(0, limit), ylim=(5.55, -.55))
        axis.set_xticks([0, 2, 4, 6, 7] if limit == 7 else [0, 5, 10, 15, 20])
        axis.set_yticks(range(6), bins if index == 0 else [''] * 6)
        axis.tick_params(axis='y', pad=8)
        axis.grid(axis='x', color=GUIDE, lw=.45)
        for level, row in enumerate(data.itertuples()):
            axis.plot([row.A_s, row.B_s], [level - .18, level + .18], color=CONNECTOR, lw=.8)
            dot(axis, row.A_s, level - .18, 'A', 4.25)
            dot(axis, row.B_s, level + .18, 'B', 4.25)
        trailing = data.B_minus_A_s.iloc[-1]
        text(left + 63.5, 192.5, signed(trailing) + ' s', 10, difference_color(trailing), True)

    contributions = points.loc[points.dataset == 'BR'].sort_values('bin_id').K_s.to_numpy()
    np.testing.assert_allclose(segments.K_s, [contributions[0], contributions[1:5].sum(),
                                             contributions[5]], rtol=0, atol=1e-12)
    bottom = chart(figure, 'b', 74, 243, 411, 108)
    letter(bottom, 'b', -68, 20)
    text(24, 223, 'BR network (s)', 10, bold=True, align='left')
    bottom.set(xlim=(-5.7, 5.7), ylim=(2.55, -.55), xticks=range(-5, 6))
    bottom.set_yticks(range(3), ['Leading edge', 'Interior', 'Trailing edge'])
    bottom.tick_params(axis='y', pad=8)
    bottom.axvline(0, lw=.95, color=INK, zorder=3)
    for field, offset, description in [
        ('B_minus_A_s', -.17, 'Conditional ΔMAE (B − A)'),
        ('K_s', .17, 'Contribution to overall ΔMAE'),
    ]:
        filled = field == 'K_s'
        levels = np.arange(3) + offset
        colors = [difference_color(amount) for amount in segments[field]]
        bottom.barh(levels, segments[field], height=.23, color=colors if filled else WHITE,
                    edgecolor=colors, lw=.95, label=description)
        for level, amount, color in zip(levels, segments[field], colors):
            label(bottom, amount + np.sign(amount) * .14, level, signed(amount), 8.5,
                  color, filled, 'left' if amount > 0 else 'right')
    bottom.legend(loc='center', bbox_to_anchor=(.56, 1 + 20 / 108), ncol=2,
                  handlelength=1.6, columnspacing=2.4)
    total = segments.K_s.sum()
    text(279.5, 385, f'Sum of contributions (solid bars) = {signed(total)} s',
         9.5, difference_color(total), True)
    output(figure, 4, row_groups=[['a1', 'a2', 'a3']])
