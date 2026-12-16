from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'source_data'
ART = Path('results/figures')
FORMATS = ('pdf', 'png')

WIDTH_MM = 174.0
WIDTH_PT = WIDTH_MM / 25.4 * 72.0


INK = '#1A1A1A'
SUBINK = '#4A4A4A'
MUTED = '#666666'
SPINE = '#222222'
GRID = '#E5E5E5'
RULE = '#C8C8C8'
BAND_EDGE = '#F2F2F2'
CONNECTOR = '#999999'
WHITE = '#FFFFFF'

BLUE = '#222222'
BLUE_TINT = '#E4E6E8'
BLUE_MID = '#4A4A4A'

VERMILION = '#1E5680'
VERMILION_TINT = '#D6E4EE'
VERMILION_MID = '#2E6B98'


SLATE_BAR = '#666666'
TRACE_INK = '#1A1A1A'
P_MARK = '#8F2433'

STYLES = {
    'A': {'color': BLUE, 'marker': 'o', 'mfc': WHITE, 'ls': '--', 'label': 'Strategy A: restricted [3, 27) s'},
    'B': {'color': VERMILION, 'marker': 's', 'mfc': VERMILION, 'ls': '-', 'label': 'Strategy B: expanded [0.07, 29.93] s'},
}

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'mathtext.default': 'regular',
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.hashsalt': 'ESIN-windowing-v3',
    'text.color': INK,
    'axes.labelcolor': INK,
    'axes.edgecolor': SPINE,
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': True,
    'axes.spines.bottom': True,
    'font.size': 8.4,
    'axes.labelsize': 8.5,
    'axes.titlesize': 8.6,
    'xtick.labelsize': 8.0,
    'ytick.labelsize': 8.0,
    'xtick.color': INK,
    'ytick.color': INK,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.width': 0.65,
    'ytick.major.width': 0.65,
    'xtick.major.size': 3.0,
    'ytick.major.size': 3.0,
    'xtick.major.pad': 3.5,
    'ytick.major.pad': 4.0,
    'axes.axisbelow': True,
    'legend.frameon': False,
    'savefig.facecolor': WHITE,
    'figure.facecolor': WHITE,
    'lines.solid_capstyle': 'butt',
    'pdf.use14corefonts': False,
    'ps.useafm': False,
    'path.simplify': False,
})


def read_csv(filename):
    path = DATA / f'{filename}.csv'
    if filename.startswith('ESM3_'):
        path = DATA.parent / 'resources' / 'ESM_3' / f'{filename[5:]}.csv'
    return pd.read_csv(path, float_precision='round_trip')


def fmt_minus(value, digits=3, plus=False):
    fmt = f'{{:{ "+" if plus else "" }.{digits}f}}'
    return fmt.format(value).replace('-', '−')


def minus_tick_formatter(decimals=None):
    if decimals is None:
        return FuncFormatter(lambda val, pos: f'{val:g}'.replace('-', '−'))
    return FuncFormatter(lambda val, pos: f'{val:.{decimals}f}'.replace('-', '−'))


def make_canvas(height_pt):
    return plt.figure(figsize=(WIDTH_PT / 72.0, height_pt / 72.0), dpi=600)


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
        0.0, 1.0, tag, transform=transform, ha='left', va='baseline',
        fontsize=size, fontweight='bold', color=INK, clip_on=False,
    )


def place_text(axis, xpos, ypos, text, size=8.2, color=INK, bold=False, ha='center', va='center', **kwargs):
    return axis.text(
        xpos, ypos, text, ha=ha, va=va, color=color, fontsize=size,
        fontweight='bold' if bold else 'normal', clip_on=False, **kwargs,
    )


def draw_rule(axis, start, finish, color=RULE, lw=0.7, **kwargs):
    return axis.plot([start[0], finish[0]], [start[1], finish[1]], color=color, lw=lw, clip_on=False, **kwargs)[0]


def draw_arrow(axis, start, finish, color=SPINE, lw=0.8, scale=7.0):
    axis.annotate(
        '', xy=finish, xytext=start, annotation_clip=False,
        arrowprops={
            'arrowstyle': '-|>',
            'mutation_scale': scale,
            'lw': lw,
            'color': color,
            'shrinkA': 0.0,
            'shrinkB': 0.5,
        },
    )


def draw_marker(axis, xpos, ypos, strategy, ms=4.5, zorder=5):
    spec = STYLES[strategy]
    axis.plot(
        xpos, ypos, ls='none', marker=spec['marker'], ms=ms,
        mfc=spec['mfc'], mec=spec['color'], mew=1.25 if strategy == 'A' else 0.7, zorder=zorder,
    )


def add_strategy_legend(figure, anchor=(0.5, 0.988), ncol=2, subtitle=None, subtitle_y=None, show_lines=False):
    handles = [
        Line2D(
            [], [], color=STYLES[key]['color'], marker=STYLES[key]['marker'],
            mfc=STYLES[key]['mfc'], mec=STYLES[key]['color'],
            mew=1.25 if key == 'A' else 0.7, ms=4.6,
            ls=STYLES[key]['ls'] if show_lines else 'none',
            lw=1.25 if show_lines else 0.0,
            label=STYLES[key]['label'],
        )
        for key in ('A', 'B')
    ]
    legend = figure.legend(
        handles=handles, ncol=ncol, loc='upper center', bbox_to_anchor=anchor,
        handlelength=1.8 if show_lines else 1.0, handletextpad=0.45,
        borderaxespad=0.0, borderpad=0.08,
        fontsize=8.1, columnspacing=1.5, labelcolor=INK,
    )
    if subtitle:
        y_pos = subtitle_y if subtitle_y is not None else anchor[1] - 0.045
        figure.text(anchor[0], y_pos, subtitle, ha='center', va='top', fontsize=8.0, color=SUBINK)
    return legend


def export_figure(figure, number, **groups):
    figure.canvas.draw()
    for extension in FORMATS:
        settings = {}
        if extension == 'pdf':
            settings['metadata'] = {'Creator': 'Matplotlib', 'CreationDate': None}
        elif extension == 'svg':
            settings['metadata'] = {'Date': None}
        elif extension == 'png':
            settings['dpi'] = groups.get('png_dpi', 180)
        elif extension == 'tiff':
            settings.update(dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
        figure.savefig(ART / f'Fig{number}.{extension}', **settings)
    plt.close(figure)


def render(destination, formats=('pdf', 'png')):
    from . import fig1, fig2, fig3, fig4, fig5

    global ART, FORMATS
    ART, FORMATS = Path(destination), formats
    ART.mkdir(parents=True, exist_ok=True)
    for module in (fig1, fig2, fig3):
        module.build()
    with mpl.rc_context():
        fig4.position()
        fig5.consistency()
