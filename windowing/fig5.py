from .results_style import (
    BLUE_MID, GREY, GUIDE, MUTED, RULE, STYLES, canvas, chart, configure,
    key, label, letter, line, np, output, read,
)


def consistency():
    configure()
    dense = read('Fig5a_positions').query('input == "CZ"').sort_values('position_s', ignore_index=True)
    pairs = read('Fig5b_pairs').query('input == "CZ"').set_index('dataset')
    if not pairs.index.is_unique or set(pairs.index) != {'California', 'BR'}:
        raise ValueError('Expected one pair summary per fixed grid')
    positions = dense.position_s
    if len(positions) != 19 or not positions.is_unique or dense.records.sum() != 37715:
        raise ValueError('Unexpected BR recrop coverage')

    figure = canvas(400)
    above = chart(figure, 'a', 59, 43, 421, 151)
    below = chart(figure, 'b', 59, 281, 421, 80)
    key(figure, (.75, .989))
    letter(above, 'a', -51, 32)
    label(above, -.084, 1 + 32/151, 'Picks vs reference P arrivals in BR', 9.5,
          bold=True, align='left', transform=above.transAxes)
    above.set(xlim=(-.65, 18.65), ylim=(0, 23), yticks=range(0, 21, 5))
    above.set_ylabel('Mean absolute error (s)', labelpad=7)
    above.set_xticks(dense.index, [f'{value:g}' for value in positions])
    above.set_xlabel('Target P arrival time from window start (s, uneven intervals shown at equal spacing)', labelpad=24)
    above.grid(axis='y', lw=.45, color=GUIDE)

    leading_end, interior_end = positions.searchsorted([3, 27])
    for border in (leading_end, interior_end):
        above.axvline(border - .5, color=MUTED, lw=.6, linestyle=(0, (3, 3)), ymax=1.09, clip_on=False)
    for name, first, stop in [('Leading', 0, leading_end), ('Interior', leading_end, interior_end),
                              ('Trailing', interior_end, len(positions))]:
        label(above, (first + stop - 1)/2, 24.4, name, 8.5, GREY, True)

    tick_transform = above.get_xaxis_transform()
    label(above, -.95, -.18, 'Records', 8, GREY, True, 'right', transform=tick_transform)
    for _, subset in dense.groupby(dense.records.diff().ne(0).cumsum()):
        first, last = subset.index[0], subset.index[-1]
        line(above, (first - .43, -.125), (last + .43, -.125), MUTED, .8, transform=tick_transform)
        label(above, (first + last)/2, -.18, f'{subset.records.iloc[0]:,}', 8, GREY, True,
              transform=tick_transform)

    letter(below, 'b', -51, 16)
    label(below, -.084, 1.2, 'Repeated picks of the same arrival', 9.5,
          bold=True, align='left', transform=below.transAxes)
    label(below, 1, 1.2, 'Overlapping fixed-grid windows starting 15 s apart', 8.5,
          GREY, align='right', transform=below.transAxes)
    below.set(xlim=(0, 15), xticks=range(0, 16, 3), ylim=(-.52, 1.52))
    below.set_xlabel('Mean absolute difference between repeated picks (s)', labelpad=6)
    below.set_yticks([1, 0], ['California', 'BR network'])
    below.tick_params(axis='y', pad=7)
    below.grid(axis='x', lw=.45, color=GUIDE)
    below.axhline(.5, color=RULE, lw=.55)

    for strategy, offset in [('A', -.18), ('B', .18)]:
        color, marker, face = STYLES[strategy]
        mean = dense[strategy + '_s']
        errors = [mean - dense[strategy + '_lower_s'], dense[strategy + '_upper_s'] - mean]
        above.errorbar(np.arange(len(mean)) + offset, mean, yerr=errors, color=color, marker=marker,
                       ecolor=BLUE_MID if strategy == 'A' else color,
                       ls='none', ms=4.35, mfc=face, mew=.96, elinewidth=.95, capsize=2.2)
        for dataset, level in [('California', 1), ('BR', 0)]:
            row = pairs.loc[dataset]
            center = row[strategy + '_s']
            left, right = row[strategy + '_lower_s'], row[strategy + '_upper_s']
            below.errorbar(center, level - offset, xerr=[[center - left], [right - center]],
                           color=color, marker=marker, ls='none', ms=5, mfc=face, mew=1.1,
                           elinewidth=1.05, capsize=3)
            label(below, right + .24 if level else left - .24, level - offset,
                  f'{center:.3f}', 8.5, color, True, 'left' if level else 'right')
    output(figure, 5, column_groups=[['a', 'b']], require_panel_labels=True)
