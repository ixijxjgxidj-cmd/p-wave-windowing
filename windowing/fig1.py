from matplotlib.patches import Rectangle

from .figures import (
    INK, MUTED, SPINE, SUBINK, WHITE,
    add_panel, draw_arrow, draw_marker, draw_rule, export_figure,
    make_canvas, place_text, read_csv,
)


def fmt_int(value):
    return f'{int(round(float(value))):,}'


def draw_node(
    axis, name, left, top, width, height, title, lines,
    edge='#707070', lw=0.65, double_rule=False,
):

    rect = Rectangle((left, top), width, height, facecolor=WHITE, edgecolor=edge, lw=lw, clip_on=False)
    rect.set_gid(f'box-{name}')
    axis.add_patch(rect)
    if double_rule:
        draw_rule(axis, (left, top), (left + width, top), color=INK, lw=1.15)
        draw_rule(axis, (left, top + height), (left + width, top + height), color=INK, lw=1.15)

    all_lines = [(title, 8.3, INK, True)] + [(text, 8.0, SUBINK, False) for text in lines]
    spacing = 11.2
    center_y = top + height / 2.0
    renderer = axis.figure.canvas.get_renderer()
    for idx, (text, size, color, bold) in enumerate(all_lines):
        ypos = center_y + (idx - (len(all_lines) - 1) / 2.0) * spacing
        artist = place_text(axis, left + width / 2.0, ypos, text, size=size, color=color, bold=bold)
        artist.set_gid(f'{name}-line-{idx + 1}')
        measured_pt = artist.get_window_extent(renderer).width * 72.0 / axis.figure.dpi
        if measured_pt > width - 6.0:
            raise ValueError(f'Text overflow in {name}: "{text}" ({measured_pt:.1f} pt > {width - 6.0:.1f} pt)')


def build():
    samples = read_csv('Fig1_samples').set_index(['dataset', 'stage'])
    rec = lambda ds, st, col='records': fmt_int(samples.loc[(ds, st), col])

    fig = make_canvas(334.0)
    ax = add_panel(fig, 'schematic', 6.0, 6.0, 481.2, 322.0, blank=True)
    fig.canvas.draw()


    left_x, left_w = 2.0, 204.0
    left_mid = left_x + left_w / 2.0
    ext_x, ext_w = 226.0, 252.0

    place_text(ax, left_x, 8.0, 'Corinth Rift (CRLBD): development & test',
               size=8.3, color=INK, bold=True, ha='left')
    draw_rule(ax, (left_x, 15.0), (left_x + left_w, 15.0), color=INK, lw=0.85)

    place_text(ax, ext_x, 8.0, 'External cross-regional transfer (zero retraining)',
               size=8.3, color=INK, bold=True, ha='left')
    draw_rule(ax, (ext_x, 15.0), (ext_x + ext_w, 15.0), color=INK, lw=0.85)


    train_rect = Rectangle((left_x, 22.0), left_w, 50.0, facecolor=WHITE, edgecolor='#707070', lw=0.65, clip_on=False)
    train_rect.set_gid('box-crlbd-train')
    ax.add_patch(train_rect)
    place_text(ax, left_mid, 32.5, 'CRLBD training (30 s windows)', size=8.3, color=INK, bold=True)
    place_text(
        ax, left_mid, 45.0,
        f'{rec("CRLBD", "training")} records · {rec("CRLBD", "training", "events")} earthquakes · {rec("CRLBD", "training", "stations")} stations',
        size=8.0, color=SUBINK,
    )
    draw_marker(ax, left_mid - 78.0, 59.8, 'A', ms=4.4)
    place_text(ax, left_mid - 71.5, 59.8, 'A: [3, 27) s', size=8.0, color=INK, ha='left')
    draw_marker(ax, left_mid + 3.0, 59.8, 'B', ms=4.1)
    place_text(ax, left_mid + 9.5, 59.8, 'B: [0.07, 29.93] s', size=8.0, color=INK, ha='left')

    draw_arrow(ax, (left_mid, 72.0), (left_mid, 82.0))

    draw_node(
        ax, 'crlbd-val', left_x, 82.0, left_w, 42.0,
        'Shared restricted validation',
        [
            f'{rec("CRLBD", "validation")} records · {rec("CRLBD", "validation", "events")} earthquakes · {rec("CRLBD", "validation", "stations")} stations',
            'Selection window rule: [3, 27) s',
        ],
    )
    draw_arrow(ax, (left_mid, 124.0), (left_mid, 134.0))


    draw_node(
        ax, 'frozen', left_x, 134.0, left_w, 36.0,
        'Frozen checkpoints',
        ['3 seeds × 40 epochs · conventional C & fused CZ'],
        edge=SPINE, lw=0.7, double_rule=True,
    )
    draw_arrow(ax, (left_mid, 170.0), (left_mid, 188.0))

    draw_node(
        ax, 'crlbd-eval', left_x, 188.0, left_w, 54.0,
        'Held-out paired evaluation',
        [
            f'{rec("CRLBD", "held_out")} records · {rec("CRLBD", "held_out", "events")} earthquakes · {rec("CRLBD", "held_out", "stations")} stations',
            'Restricted vs. Expanded · 1 window per rule',
        ],
    )


    bus_x = 216.0
    frozen_y = 152.0
    draw_rule(ax, (left_x + left_w, frozen_y), (bus_x, frozen_y), color=SPINE, lw=0.8)
    draw_rule(ax, (bus_x, 47.0), (bus_x, 152.0), color=SPINE, lw=0.8)
    for target_y in (47.0, 103.0, 152.0):
        draw_arrow(ax, (bus_x, target_y), (ext_x, target_y))


    draw_node(
        ax, 'ceed', ext_x, 22.0, ext_w, 50.0,
        'California (CEED) · record-relative 15 s grid',
        [
            f'{rec("CEED", "fixed")} records · {rec("CEED", "fixed", "events")} earthquakes · {rec("CEED", "fixed", "stations")} stations',
            f'{rec("CEED", "fixed", "windows")} windows (30 s) · {rec("CEED", "overlap", "pairs")} pairs (15 s)',
        ],
    )
    draw_node(
        ax, 'pnsn', ext_x, 82.0, ext_w, 42.0,
        'Pacific Northwest (PNSN) · origin-relative 30 s grid',
        [
            f'{rec("PNSN", "fixed")} records · {rec("PNSN", "fixed", "events")} earthquakes · {rec("PNSN", "fixed", "stations")} stations',
            f'{rec("PNSN", "fixed", "windows")} windows (30 s) · no overlapping pairs',
        ],
    )
    draw_node(
        ax, 'br-pool', ext_x, 134.0, ext_w, 36.0,
        'Brazil (BR network) · screened continuous pool',
        [f'{rec("BR", "continuous")} records · {rec("BR", "continuous", "events")} earthquakes · {rec("BR", "continuous", "stations")} stations'],
    )


    br_mid = ext_x + ext_w / 2.0
    child_w = 122.5
    br_left_x = ext_x
    br_right_x = ext_x + ext_w - child_w
    br_left_mid = br_left_x + child_w / 2.0
    br_right_mid = br_right_x + child_w / 2.0

    draw_rule(ax, (br_mid, 170.0), (br_mid, 179.0), color=SPINE, lw=0.8)
    draw_rule(ax, (br_left_mid, 179.0), (br_right_mid, 179.0), color=SPINE, lw=0.8)
    draw_arrow(ax, (br_left_mid, 179.0), (br_left_mid, 188.0))
    draw_arrow(ax, (br_right_mid, 179.0), (br_right_mid, 188.0))

    draw_node(
        ax, 'br-fixed', br_left_x, 188.0, child_w, 54.0,
        'Fixed 15 s UTC grid',
        [
            f'{rec("BR", "fixed")} records · {rec("BR", "fixed", "windows")} windows',
            f'{rec("BR", "fixed", "events")} earthquakes · {rec("BR", "fixed", "stations")} stations',
            f'{rec("BR", "overlap", "pairs")} pairs (15 s)',
        ],
    )
    draw_node(
        ax, 'br-recrop', br_right_x, 188.0, child_w, 54.0,
        '19-position recrop',
        [
            f'{rec("BR", "draw")} sampled → {rec("BR", "recropped")} records',
            f'{rec("BR", "recropped", "windows")} windows (30 s)',
            f'{rec("BR", "recropped", "events")} earthquakes · {rec("BR", "recropped", "stations")} stations',
        ],
    )


    footer_rule_y = 258.0
    right_end = ext_x + ext_w
    draw_rule(ax, (left_x, footer_rule_y), (right_end, footer_rule_y), color=INK, lw=0.9)
    place_text(ax, left_x, 270.0, 'Evaluation analyses (all 30 s windows)', size=8.3, color=INK, bold=True, ha='left')


    analyses = [
        (left_x, 'Timing accuracy', 'CRLBD paired (Fig. 3)', 'External overall & 6-bin MAE (Table 3, Fig. 4a)'),
        (186.0, 'Position mechanisms', r'BR segment contributions $\mathit{K}_{\mathit{g}}$ (Fig. 4b)', 'Within-record 19-position curve (Fig. 5a)'),
        (352.0, 'Cross-window consistency', '15 s overlapping pairs (Fig. 5b)',
         f'California ({rec("CEED", "overlap", "pairs")}) & Brazil ({rec("BR", "overlap", "pairs")})'),
    ]
    for idx, (col_x, heading, line1, line2) in enumerate(analyses):
        if idx > 0:
            draw_rule(ax, (col_x - 8.0, 281.0), (col_x - 8.0, 311.0), color='#888888', lw=0.6)
        place_text(ax, col_x, 284.5, heading, size=8.1, color=INK, bold=True, ha='left')
        place_text(ax, col_x, 297.0, line1, size=8.0, color=SUBINK, ha='left')
        place_text(ax, col_x, 308.5, line2, size=8.0, color=SUBINK, ha='left')

    export_figure(fig, 1, has_subscript=True)
