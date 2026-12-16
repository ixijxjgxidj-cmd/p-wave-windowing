from matplotlib.lines import Line2D

from .figures import (
    BLUE as CHARCOAL, BLUE_MID, GRID as GUIDE, INK, MUTED, RULE, SPINE,
    SUBINK as GREY, VERMILION as PRUSSIAN, WHITE, WIDTH_PT as WIDTH,
    add_panel as chart, draw_rule as line, export_figure, make_canvas as canvas,
    mpl, np, place_text, read_csv as read,
)

CONNECTOR = '#8C8C8C'
PREVIEW_PIXELS_PER_POINT = 2.35
STYLES = {'A': (CHARCOAL, 'o', WHITE), 'B': (PRUSSIAN, 's', PRUSSIAN)}


def configure():
    mpl.rcdefaults()
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.hashsalt': 'ESIN-windowing',
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': SPINE, 'axes.linewidth': .65,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
        'font.size': 8.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8.5,
        'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.major.size': 3, 'ytick.major.size': 0, 'axes.axisbelow': True, 'legend.frameon': False,
        'savefig.facecolor': WHITE, 'figure.facecolor': WHITE, 'lines.solid_capstyle': 'round',
        'pdf.use14corefonts': False, 'ps.useafm': False, 'path.simplify': False,
    })


def label(axis, left, top, text, size=8.5, color=INK, bold=False, align='center', **kwargs):
    return place_text(axis, left, top, text, size, color, bold, ha=align, **kwargs)


def letter(axis, value, dx, dy):
    transform = axis.transAxes + mpl.transforms.ScaledTranslation(dx / 72, dy / 72, axis.figure.dpi_scale_trans)
    axis.text(0, 1, value, transform=transform, ha='left', va='center', weight='bold', size=11.5, clip_on=False)


def dot(axis, horizontal, vertical, strategy, size):
    color, marker, face = STYLES[strategy]
    axis.plot(horizontal, vertical, ls='none', marker=marker, ms=size, mfc=face, mec=color, mew=1.15, zorder=5)


def key(figure, anchor):
    marks = [Line2D([], [], color=color, marker=marker, mfc=face, mec=color, mew=1.15, ms=5.2, ls='none', label=text)
             for (color, marker, face), text in zip(STYLES.values(), ['A   Restricted training', 'B   Expanded training'])]
    figure.legend(handles=marks, ncol=2, loc='upper center', bbox_to_anchor=anchor, handlelength=1,
                  handletextpad=.42, borderaxespad=0, borderpad=.15, fontsize=8.5, columnspacing=2.2)


def output(figure, number, **groups):
    export_figure(figure, number, png_dpi=PREVIEW_PIXELS_PER_POINT * 72, **groups)
