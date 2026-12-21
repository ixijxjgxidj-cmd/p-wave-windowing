from e1 import (DATA, FROZEN, GRID, IDENTITY, INPUTS, NS, OLD, ORACLE, OUT,
                PANELS, PRETRAINED, RELEASE, ROOT, SAMPLE, SEEDS, TIER, constants, load_csv, load_panel, np,
                pd, read_json, save_csv, save_json, sha, streams, track, training)
from collections import defaultdict
import platform
import scipy


class Checks:
    def __init__(self):
        self.rows = []
        self.worst = defaultdict(float)
        self.counts = defaultdict(int)

    def test(self, test, observed, expected, tolerance=1e-9):
        diffs = np.abs(np.asarray(observed, dtype=float) - np.asarray(expected, dtype=float))
        error = float(np.max(diffs))
        assert error < tolerance, (test, error, observed, expected)
        self.worst[test] = max(error, self.worst[test])
        self.counts[test] += diffs.size

    def published(self, source, panel, scope, model, arm, seed, metric, observed, expected):
        self.test('published_' + metric, observed, expected, 1e-6)
        self.rows.append(dict(source=source.relative_to(ROOT).as_posix(), panel=panel, scope=scope, model=model,
                              arm=arm, seed=seed, metric=metric, E1=observed, published=expected, abs_diff=abs(observed - expected)))


def independent(checks, panel, metrics, mismatch, curves, medians):
    frame, picks = load_panel(panel)
    truth = frame.reference_P_ns.to_numpy() - frame.core_start_ns.to_numpy()
    mass = frame.weight.to_numpy()
    cstar = int(np.quantile(truth, .5, method='inverted_cdf', weights=mass))
    bases = constants(truth, mass, medians)
    assert cstar == bases[ORACLE]
    event, _ = pd.factorize(frame.event_id)
    record, _ = pd.factorize(frame.record_id)
    event_for_record = event[~frame.record_id.duplicated()]
    win_per_record, rec_per_event = np.bincount(record), np.bincount(event_for_record)
    checks.test('weights', mass, 1 / (len(rec_per_event) * rec_per_event[event] * win_per_record[record]), 1e-14)
    curve = curves[curves.panel == panel].set_index('c_ns')
    np.testing.assert_array_equal(curve.index[curve.tcn_grid250], GRID)
    points = np.union1d(list(bases.values()), np.r_[GRID[::17], GRID[-1]])
    for center in points:
        errors = np.abs(truth - center)
        row = curve.loc[center]
        checks.test('curve_direct_MAE', row.MAE_s, np.average(errors, weights=mass) / NS)
        checks.test('curve_weighted_quantiles', [row.MedAE_s, row.Q95_s, row.Q99_s],
                    np.quantile(errors, [.5, .95, .99], method='inverted_cdf', weights=mass) / NS)
    actual_positions = np.unique(truth)
    nodes = np.union1d(actual_positions, np.arange(3001, dtype=np.int64) * SAMPLE)
    true_cdf = np.cumsum(np.bincount(np.searchsorted(nodes, truth), weights=mass, minlength=len(nodes)))[:-1]
    widths = np.diff(nodes) / NS
    for key, values in streams(picks, bases, len(frame)):
        result = metrics.loc[(panel, *key)]
        errors = np.abs(values / NS - frame.p_rel_s.to_numpy())
        per_record = np.bincount(record, weights=errors) / win_per_record
        by_event = np.bincount(event_for_record, weights=per_record) / rec_per_event
        checks.test('independent_nested_MAE', result.MAE_s, by_event.mean(), 1e-10)
        exact = np.abs(truth - values)
        checks.test('independent_weighted_percentiles', [result.MedAE_s, result.Q95_s, result.Q99_s],
                    np.quantile(exact, [.5, .95, .99], method='inverted_cdf', weights=mass) / NS)
        for column, threshold in [('hit_0p1', .1), ('hit_0p5', .5), ('hit_1', 1), ('gross_gt2', 2), ('gross_gt5', 5), ('gross_gt10', 10)]:
            matched = mass[exact <= round(NS * threshold)].sum()
            checks.test('threshold_rates', result[column], matched if column.startswith('hit') else 1 - matched)
        if key[0] in bases:
            checks.test('constant_risk', result.MAE_s, curve.at[bases[key[0]], 'MAE_s'])
            continue
        pred_cdf = np.cumsum(np.bincount(np.searchsorted(nodes, values), weights=mass, minlength=len(nodes)))[:-1]
        independent_risk = widths @ (true_cdf + pred_cdf - 2 * true_cdf * pred_cdf)
        checks.test('independent_CDF_integral_shuffle', independent_risk, mismatch.loc[(panel, *key), 'shuffled_MAE_s'])
    return dict(windows=len(frame), events=frame.event_id.nunique(), stations=frame.station_id.nunique(),
                records=frame.record_id.nunique(), prediction_streams=len(picks), weight_sum=mass.sum(),
                weight_max_error=0, alignment='time, bin, weights and stream support checked' + ('; all shared BR columns exact' if panel.startswith('BR') else ''),
                tcn_grid_points=int(curve.tcn_grid250.sum()), risk_points=len(curve))


def compare_sources(checks, metrics, regions, positions, boot):
    def compare(source, panel, model, arm, seed, scope, expected, axis='actual'):
        if scope == 'all':
            value = metrics.loc[(panel, model, arm, seed), 'MAE_s']
        elif scope.startswith('[') or scope in ['interior', 'trailing', 'leading']:
            value = regions.loc[(panel, model, arm, seed, axis, scope), 'within_MAE_s']
        else:
            value = positions.loc[(panel, model, arm, seed, float(scope)), 'within_MAE_s']
        checks.published(source, panel, scope, model, arm, seed, 'MAE_s', value, expected)

    def endpoints(source, panel, model, row):
        bound = boot.loc[(panel, model, 'B-A', 'mean3', 'Delta_B_minus_A_s', row.level_pct)]
        for side in ['lower', 'upper']:
            checks.published(source, panel, 'all', model, 'B-A', 'mean3', side + '_s', bound[side], getattr(row, side + '_s'))

    source = track(RELEASE / 'resources/ESM_3/pooled_results.csv')
    for row in pd.read_csv(source).query("epoch_budget == 40 and position_s == 'all'").itertuples():
        panel = {'CRLBD_restricted': 'CRLBD_A', 'CRLBD_expanded': 'CRLBD_B'}.get(row.dataset, row.dataset)
        for arm in 'AB':
            compare(source, panel, row.input, arm, 'mean3', 'all', getattr(row, arm + '_s'))
    for file in ['BR_metrics', 'BR_by_seed', 'BR_six_bins', 'BR_dense_six_bins', 'BR_dense_six_bins_by_seed', 'BR_19_positions']:
        source = track(FROZEN / f'{file}.csv')
        for row in pd.read_csv(source, dtype={'scope': str}).query("budget==40 and panel!='pair' and scope!='all_edges'").itertuples():
            panel = 'BR' if row.panel == 'fixed' else 'BR_dense'
            seed = str(getattr(row, 'seed', 'mean3'))
            for arm in 'AB':
                compare(source, panel, row.model, arm, seed, row.scope, getattr(row, arm + '_s'), 'actual' if panel == 'BR' else 'nominal')
            if file == 'BR_metrics' and panel == 'BR' and row.scope == 'all':
                endpoints(source, panel, row.model, row)
    for path, decoder in [('tcn01', None), ('phase01', 'PhaseNet_restricted'), ('phasefull01', 'PhaseNet_full')]:
        source = track(TIER / f'audit/{path}/estimates.csv')
        for row in pd.read_csv(source).itertuples():
            model = decoder or row.variant.removeprefix('original_')
            for arm in 'AB':
                compare(source, row.dataset, model, arm, 'mean3', row.scope, getattr(row, arm + '_s'))
            if row.scope == 'all':
                endpoints(source, row.dataset, model, row)
        source = track(TIER / f'metrics/{path}/position_by_seed.csv')
        for row in pd.read_csv(source).query('windows>0').itertuples():
            model = decoder or row.variant.removeprefix('original_')
            for arm in 'AB':
                compare(source, row.dataset, model, arm, str(row.seed), row.position_s, getattr(row, arm + '_s'))
    source = track(TIER / 'phase_check01/pooled.csv')
    for row in pd.read_csv(source).query("decoder!='threshold' and scope=='all'").itertuples():
        model = 'PhaseNet_' + row.decoder
        compare(source, row.dataset, model, row.arm, 'mean3', 'all', row.MAE_s)
        for metric, original in [('hit_0p1', 'success_100ms'), ('hit_0p5', 'success_500ms'), ('hit_1', 'success_1000ms')]:
            value = metrics.loc[(row.dataset, model, row.arm, 'mean3'), metric]
            checks.published(source, row.dataset, 'all', model, row.arm, 'mean3', metric, value, getattr(row, original))
    source = track(DATA / 'phasenet.csv')
    for row in pd.read_csv(source).itertuples(index=False, name=None):
        if row[1] == 'all':
            panel = {'加州': 'CEED', '太平洋西北': 'PNSN', '巴西 BR': 'BR'}[row[0]]
            name = f'PhaseNet_{row[2]}_' + ('250' if row[3].startswith('250') else 'dense')
            compare(source, panel, name, 'pretrained', 'single', 'all', row[4])
    source = track(OLD / 'DENSE_OFFSET_RESULTS.tsv')
    for row in pd.read_csv(source, sep='\t').itertuples():
        if row.model_family in PRETRAINED:
            compare(source, 'BR_dense', row.model_family, 'pretrained', 'single', str(row.target_offset_s), row.mae_s)
    source = track(OLD / 'RECIPE_AB_RESULTS.tsv')
    for row in pd.read_csv(source, sep='\t').query("regime=='overall' and metric=='mae_s' and entry_type=='arm_level'").itertuples():
        arm, model = row.contrast_or_arm.split('_', 1)
        if arm in ['A', 'B']:
            compare(source, 'BR', model, arm, 'mean3', 'all', row.value)
        else:
            assert arm == 'Original'


def verify():
    checks = Checks()
    metrics = load_csv('model_vs_prior_baselines').set_index(IDENTITY).sort_index()
    mismatch = load_csv('waveform_mismatch_diagnostic').set_index(IDENTITY).sort_index()
    assert metrics.index.is_unique and metrics.index.equals(mismatch.index)
    curves = load_csv('constant_position_risk_curve')
    regions = load_csv('region_bin_breakdown').set_index(IDENTITY + ['axis', 'interval']).sort_index()
    positions = load_csv('19_position_vs_baselines').set_index(IDENTITY + ['target_offset_s']).sort_index()
    bootstrap = load_csv('position_prior_bootstrap')
    boot = bootstrap.set_index(IDENTITY + ['metric', 'level_pct']).sort_index()
    assert boot.index.is_unique and (bootstrap.lower <= bootstrap.upper).all()
    _, medians, _ = training()
    summary = {}
    for panel in PANELS:
        summary[panel] = independent(checks, panel, metrics, mismatch, curves, medians)
        print(panel, summary[panel], flush=True)
    for name in ['model_vs_prior_baselines', 'position_distribution', 'density_histogram', 'region_bin_breakdown', '19_position_vs_baselines', 'fixed_nearest19_sensitivity']:
        table = load_csv(name)
        keys = table.columns[:table.columns.get_loc('seed')].tolist()
        per_seed = table[table.seed.isin(SEEDS)].groupby(keys).mean(numeric_only=True).sort_index()
        avg = table[table.seed == 'mean3'].set_index(keys).sort_index()
        assert per_seed.index.equals(avg.index)
        checks.test('three_seed_means', per_seed, avg[per_seed.columns])
    for name in ['region_bin_breakdown', '19_position_vs_baselines', 'fixed_nearest19_sensitivity', 'region_bin_K']:
        data = load_csv(name)
        is_gap = name == 'region_bin_K'
        keys = ['panel', 'model', 'seed'] if is_gap else IDENTITY
        value = 'K_s' if is_gap else 'global_contribution_s'
        target = load_csv('AB_decomposition').set_index(keys).Delta_B_minus_A_s if is_gap else metrics.MAE_s
        for _, group in data.groupby(['axis', 'grouping']):
            total = group.groupby(keys)[value].sum()
            checks.test('K_or_contribution_closure', total, target.loc[total.index])
    for metric in ['MAE_s', 'MAE_minus_center_s', 'MAE_minus_oracle_s', 'Skill_center', 'Skill_oracle']:
        draws = boot.xs((metric, 95.), level=['metric', 'level_pct']).sort_index()
        assert draws.index.equals(metrics.index)
        checks.test('bootstrap_point_' + metric, draws.estimate, metrics[metric])
    gaps = load_csv('AB_decomposition').set_index(['panel', 'model', 'seed']).sort_index()
    for metric in ['Delta_B_minus_A_s', 'geometric_gap_s', 'gain_gap_s', 'interior_fraction_gap', 'abs_from_center_gap_s', 'central10_fraction_gap']:
        draws = boot.xs(('B-A', metric, 95.), level=['arm', 'metric', 'level_pct']).sort_index()
        checks.test('bootstrap_point_' + metric, draws.estimate, gaps.loc[draws.index, metric])
    checks.test('decomposition_identity', gaps.Delta_B_minus_A_s, gaps.geometric_gap_s - gaps.gain_gap_s)
    radial = load_csv('center_contraction').set_index(['panel', 'model', 'seed'])
    checks.test('radial_closure', radial.radial_gap_s + radial.directional_gap_s, gaps.loc[radial.index, 'geometric_gap_s'])
    for panel in ['BR', 'BR_dense']:
        frame, picks = load_panel(panel)
        subset = curves[curves.panel == panel].set_index('c_ns').MAE_s
        for center in np.setdiff1d(np.arange(3001, dtype=np.int64) * SAMPLE, subset.index):
            subset.loc[center] = np.average(np.abs(frame.p_rel_ns - center), weights=frame.weight) / NS
        for model, seed in radial.loc[panel].index:
            if seed == 'mean3':
                continue
            actual = 0.
            for arm, sign in [('A', -1), ('B', 1)]:
                pred = picks[model, arm, seed].astype(np.int64) * SAMPLE
                symmetric = (subset.loc[pred].to_numpy() + subset.loc[30 * NS - pred].to_numpy()) / 2
                actual += sign * (frame.weight.to_numpy() @ symmetric)
            checks.test('radial_grid_replay', actual, radial.loc[(panel, model, seed), 'radial_gap_s'])
    checks.test('density_unit_mass', load_csv('density_histogram').groupby(IDENTITY).mass.sum(), 1.)
    compare_sources(checks, metrics, regions, positions, boot)
    track(RELEASE / 'resources/ESM_1/br_positions.csv')
    original = pd.read_csv(FROZEN / 'BR_19_positions.csv').query('budget==40').set_index(['scope', 'model'])
    position_ci = load_csv('19_position_bootstrap')
    assert position_ci.checked_frozen_CI.sum() == 171
    for row in position_ci[position_ci.checked_frozen_CI].itertuples():
        prefix = '' if row.arm == 'B-A' else row.arm + '_'
        anchor = original.loc[(row.target_offset_s, row.model)]
        checks.test('published_position_CI', [row.lower, row.upper], [anchor[prefix + 'lower_s'], anchor[prefix + 'upper_s']], 1e-10)
    save_csv('published_reproduction', checks.rows)
    for name in ['score', 'bootstrap']:
        for path, digest in read_json(OUT / f'E1_{name}_inputs.json').items():
            track(ROOT / path, digest)
    for file in [ROOT / 'work/esin_frozen_20261217/shared/frozen.py', ROOT / 'work/esin_tier3_20261217/train.py',
                 OLD / 'scripts/phase5_8_main_stats_and_bootstrap.py', RELEASE / 'windowing/analysis.py', TIER / 'REPORT.md']:
        track(file)
    coverage = {}
    for path in OUT.glob('E1_*.csv'):
        frame = pd.read_csv(path)
        assert not frame.isna().any().any() and np.isfinite(frame.select_dtypes(include='number').to_numpy()).all(), path.name
        coverage[path.name] = len(frame)
    shuffled = mismatch[mismatch.shuffle_repeats > 0]
    errors = pd.DataFrame(checks.rows)
    mae = errors[errors.metric == 'MAE_s']
    assert set(mae.panel) == set(PANELS)
    result = dict(status='PASS', panels=summary, checks_max_abs=dict(checks.worst), checks_count=dict(checks.counts),
                  published_MAE_max_s_by_panel=mae.groupby('panel').abs_diff.max().to_dict(), csv_rows=coverage,
                  csv_nan_count=0, csv_nonfinite_count=0, predictions_missing=0, decoder_files_checked=18,
                  maximum_shuffle_MC_SE_units=float((shuffled.MC_minus_exact_s.abs() / shuffled.MC_SE_s).max()),
                  bootstraps=bootstrap.groupby('panel').valid_draws.first().to_dict(),
                  versions=dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__, scipy=scipy.__version__),
                  input_sha256={key: val for key, val in INPUTS.items() if not key.startswith(OUT.relative_to(ROOT).as_posix())})
    save_json('E1_numeric_checks.json', result)
    print('Published MAE', len(mae), checks.worst['published_MAE_s'], 'all comparisons', len(checks.rows), 'largest difference', errors.abs_diff.max())


if __name__ == '__main__':
    verify()
