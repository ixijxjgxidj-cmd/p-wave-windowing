from e1 import OUT, PANELS, PRETRAINED, np, load_csv
import string
import sys
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pymupdf

SKILL = Path.home() / 'tools/nature-figure/scripts'
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

BLUE = '#176397'
RUST = '#BC4C21'
INK = '#172F43'
GREEN = '#087B6B'
GRAY = '#606F7B'
GRID = '#DDE4E9'
PANEL_NAMES = dict(zip(PANELS, ['BR fixed grid', 'BR dense shifts', 'CRLBD restricted', 'CRLBD expanded', 'CEED', 'PNSN']))
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 8,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .65, 'axes.edgecolor': GRAY, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.labelsize': 8, 'legend.fontsize': 8,
                     'axes.titleweight': 'bold', 'axes.titlesize': 9, 'legend.frameon': False, 'path.simplify': False})


def heading(axis, index, title, detail=None):
    axis.set_title(title, loc='left', pad=7)
    axis.annotate(string.ascii_lowercase[index], xy=(0, 1), xycoords='axes fraction', xytext=(-12, 7),
                  textcoords='offset points', ha='right', va='baseline', weight='bold', fontsize=10)
    if detail:
        axis.set_title(detail, loc='right', weight='normal', fontsize=7.5, color=GRAY, pad=7)
    axis.set_axisbelow(True)


def export(fig, stem):
    path = OUT / ('Fig_E1_' + stem)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=path.with_suffix('.alignment.json'), tolerance_pt=1.5,
                                       gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(path.with_suffix('.pdf'), format='pdf', facecolor='white', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(path.with_suffix('.svg'), format='svg', facecolor='white', metadata={'Date': None})
    fig.savefig(path.with_suffix('.tiff'), format='tiff', dpi=600, facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    with pymupdf.open(path.with_suffix('.pdf')) as document:
        assert len(document) == 1 and not document[0].get_images()
        assert len(document[0].get_text()) > 120 and document[0].get_drawings()
        document[0].get_pixmap(dpi=300).save(path.with_suffix('.png'))
    print(path.name, flush=True)


def item(label, color, marker=None, style='-', width=1.5):
    return Line2D([], [], color=color, marker=marker, markersize=4.6, linestyle=style, linewidth=width, label=label)


def legend(fig, handles, height=.99):
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, height), ncol=len(handles),
               handlelength=2.2, handletextpad=.65, columnspacing=2., borderaxespad=0.)


def risk_figure():
    data = load_csv('constant_position_risk_curve')
    reference = load_csv('oracle_constant_reference').set_index('panel')
    fig, axes = plt.subplots(3, 2, figsize=(183 / 25.4, 159 / 25.4))
    fig.subplots_adjust(left=.094, right=.969, top=.89, bottom=.099, wspace=.25, hspace=.58)
    for index, (axis, panel) in enumerate(zip(axes.flat, PANELS)):
        subset = data[data.panel == panel]
        optimum = reference.loc[panel]
        heading(axis, index, PANEL_NAMES[panel], f'Median {optimum.oracle_s:.2f} s')
        axis.grid(axis='y', color=GRID, linewidth=.55)
        axis.axvline(15, color=GRAY, dashes=(3, 2), linewidth=.9)
        axis.plot(subset.c_s, subset.MAE_s, lw=1.55, color=BLUE)
        axis.scatter(optimum.oracle_s, optimum.oracle_MAE_s, marker='D', s=22, color=RUST,
                     edgecolors='white', linewidths=.65, zorder=4)
        axis.set(xlim=(0, 30), ylim=(2, 22), xticks=np.arange(0, 31, 5), yticks=[5, 10, 15, 20])
        if index % 2 == 0:
            axis.set_ylabel('Constant MAE (s)')
        if index >= 4:
            axis.set_xlabel('Constant pick, c (s)')
    legend(fig, [item('Weighted L1 risk', BLUE), item('Window center (15 s)', GRAY, style='--', width=.9),
                 item('Oracle constant', RUST, 'D', 'none')])
    export(fig, 'L1_geometric_risk')


def interval(axis, row, ordinate, color, marker):
    axis.errorbar(row.estimate, ordinate, xerr=[[row.estimate - row.lower], [row.upper - row.estimate]],
                  fmt=marker, ms=4.6, color=color, mec='white', mew=.52, elinewidth=1.15, capsize=0)


def compare_figure():
    intervals = load_csv('position_prior_bootstrap')
    intervals = intervals[(intervals.level_pct == 95) & intervals.seed.isin(['mean3', 'single'])]
    lookup = intervals.set_index(['panel', 'model', 'arm', 'metric'])
    common = [('Z', 'TCN Z'), ('C', 'TCN C'), ('CZ', 'TCN CZ'), ('PhaseNet_original_250', 'Original 250'),
              ('PhaseNet_original_dense', 'Original 100 Hz'), ('PhaseNet_instance_250', 'INSTANCE 250'),
              ('PhaseNet_instance_dense', 'INSTANCE 100 Hz')]
    extras = [('C_no_time', 'C no time'), ('CZ_no_time', 'CZ no time'), ('CZ_match', 'CZ matched'), ('CZ_static', 'CZ static'),
              ('PhaseNet_restricted', 'Scratch restricted'), ('PhaseNet_full', 'Scratch full'), ('PhaseNet_250', 'Scratch 250')]
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 156 / 25.4))
    fig.subplots_adjust(left=.165, right=.97, top=.887, bottom=.104, wspace=.55, hspace=.51)
    for index, axis in enumerate(axes.flat):
        panel = 'BR_dense' if index == 1 else 'BR'
        models = common if index < 2 else extras if index == 2 else common[:3] + extras
        heading(axis, index, ['BR fixed grid', 'BR dense shifts', 'BR fixed: additional models', 'BR fixed: pairing diagnostic'][index])
        axis.axvline(0, color=GRAY, lw=.9, dashes=(3, 2))
        axis.grid(axis='x', color=GRID, linewidth=.5)
        axis.spines['left'].set_visible(False)
        axis.tick_params(axis='y', length=0, pad=4)
        for rank, (model, _) in enumerate(models):
            if index == 3:
                for offset, metric, color, marker in [(-.16, 'Delta_B_minus_A_s', INK, 'o'), (.16, 'geometric_gap_s', GREEN, 's')]:
                    interval(axis, lookup.loc[panel, model, 'B-A', metric], rank + offset, color, marker)
            elif model in PRETRAINED:
                interval(axis, lookup.loc[panel, model, 'pretrained', 'MAE_minus_center_s'], rank, GRAY, 'D')
            else:
                for offset, arm, color, marker in [(-.16, 'A', BLUE, 'o'), (.16, 'B', RUST, '^')]:
                    interval(axis, lookup.loc[panel, model, arm, 'MAE_minus_center_s'], rank + offset, color, marker)
        axis.set_yticks(range(len(models)), [label for _, label in models])
        axis.set_ylim(len(models) - .5, -.5)
        if index == 3:
            axis.set(xlim=(-.15, 3.75), xticks=[0, 1, 2, 3], xlabel='B minus A MAE (s)')
        else:
            axis.set(xlim=(-6, 1) if index == 1 else (-3, 4), xticks=([-6, -4, -2, 0] if index == 1 else [-2, 0, 2, 4]),
                     xlabel='MAE minus 15 s baseline (s)')
    legend(fig, [item('A', BLUE, 'o'), item('B', RUST, '^'), item('Pretrained', GRAY, 'D'),
                 item('Paired gap', INK, 'o'), item('Independent gap', GREEN, 's')])
    fig.text(.5, .015, 'Points: estimates     Lines: paired 95% intervals from 2,000 event × station draws',
             ha='center', color=GRAY, fontsize=7.5)
    export(fig, 'model_baseline_comparison')


def density_figure():
    histogram = load_csv('density_histogram')
    lookup = histogram[histogram.seed.isin(['mean3', 'single'])].set_index(['panel', 'model', 'arm']).sort_index()
    fig, axes = plt.subplots(3, 2, figsize=(183 / 25.4, 165 / 25.4))
    fig.subplots_adjust(left=.106, right=.973, top=.89, bottom=.103, wspace=.285, hspace=.59)
    panels = [('BR', 'CZ', 'TCN CZ · fixed'), ('BR_dense', 'CZ', 'TCN CZ · dense'),
              ('BR', 'C', 'TCN C · fixed'), ('BR', 'Z', 'TCN Z · fixed'),
              ('BR', 'PhaseNet_full', 'PhaseNet from scratch · fixed'), ('BR', 'pretrained', 'Pretrained PhaseNet · fixed')]
    for index, (axis, (panel, model, title)) in enumerate(zip(axes.flat, panels)):
        heading(axis, index, title)
        axis.axvspan(0, 3, color='#EFF2F5', lw=0)
        axis.axvspan(27, 30, color='#EFF2F5', lw=0)
        axis.axvline(15, color='#83909A', lw=.7, dashes=(3, 2))
        axis.grid(axis='y', color=GRID, linewidth=.55)
        pairs = [(model, 'A'), (model, 'B')] if model != 'pretrained' else [('PhaseNet_original_dense', 'pretrained'), ('PhaseNet_instance_dense', 'pretrained')]
        for (method, arm), color, style in zip([*pairs, ('Truth', 'observed')], [BLUE, RUST, INK], ['-', '-', '--']):
            subset = lookup.loc[panel, method, arm].sort_values('left_s')
            histogram_mass = subset.mass.to_numpy().reshape(30, 2).sum(axis=1)
            assert abs(histogram_mass.sum() - 1) < 1e-10 and histogram_mass.max() < .47
            axis.stairs(histogram_mass, np.arange(31), color=color, lw=1.18 if method != 'Truth' else .95,
                        linestyle=style, baseline=None, zorder=4)
        axis.set(xlim=(0, 30), ylim=(0, .47 if index >= 4 else .345), xticks=[0, 5, 10, 15, 20, 25, 30],
                 yticks=np.arange(0, .45 if index >= 4 else .35, .1))
        if index % 2 == 0:
            axis.set_ylabel('Density (1/s)')
        if index >= 4:
            axis.set_xlabel('Window position (s)')
    legend(fig, [item('A / Original', BLUE), item('B / INSTANCE', RUST), item('True P position', INK, style='--', width=1.)])
    fig.text(.5, .016, 'One-second bins. Shading marks the outer 3 s. Original and INSTANCE refer only to panel f.',
             ha='center', color=GRAY, fontsize=7.5)
    export(fig, 'prediction_position_density')


if __name__ == '__main__':
    risk_figure()
    compare_figure()
    density_figure()
