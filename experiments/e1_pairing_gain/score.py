from e1 import (BIN_LABELS, BIN_NAMES, CENTER, FROZEN, GRID, IDENTITY, INPUTS, NS, ORACLE, PANELS, PRETRAINED,
                SAMPLE, SCRATCH, SEEDS, TCNS, EXTRA, constants, load_panel, np, pd, pooled, quantiles, save_csv,
                save_json, streams, track, training, weights)
from scipy.stats import wasserstein_distance
from time import perf_counter


def compress(values, mass):
    support, inverse = np.unique(values, return_inverse=True)
    return support, np.bincount(inverse, weights=mass)


def metrics(error, mass):
    median, upper, extreme = quantiles(error, mass, [.5, .95, .99]) / NS
    return dict(MAE_s=mass @ error / NS, MedAE_s=median, Q95_s=upper, Q99_s=extreme,
                hit_0p1=min(mass @ (error <= NS // 10), 1.), hit_0p5=min(mass @ (error <= NS // 2), 1.), hit_1=min(mass @ (error <= NS), 1.),
                gross_gt2=min(mass @ (error > 2 * NS), 1.), gross_gt5=min(mass @ (error > 5 * NS), 1.), gross_gt10=min(mass @ (error > 10 * NS), 1.))


class MarginalRisk:
    def __init__(self, truth, mass):
        self.support, self.mass = compress(truth, mass)
        self.cdf = np.r_[0, np.cumsum(self.mass)]
        self.moments = np.r_[0, np.cumsum(self.support / NS * self.mass)]

    def __call__(self, predictions):
        rank = np.searchsorted(self.support, predictions, side='right')
        return (2 * self.cdf[rank] - self.cdf[-1]) * (predictions / NS) + self.moments[-1] - 2 * self.moments[rank]


def curve(panel, truth, mass, bases, risk):
    candidates = np.union1d(np.arange(GRID[0], GRID[-1] + 1, SAMPLE), list(bases.values()))
    grid = set(GRID)
    records = []
    for value in candidates:
        scores = metrics(np.abs(risk.support - value), risk.mass)
        records.append(dict(panel=panel, c_ns=int(value), c_s=value / NS, tcn_grid250=value in grid,
                            regular_0p01=value % SAMPLE == 0, is_oracle=value == bases[ORACLE],
                            is_center=value == bases[CENTER], **scores))
    frame = pd.DataFrame(records)
    np.testing.assert_allclose(frame.MAE_s, risk(candidates), rtol=0, atol=1e-10)
    continuous = frame.set_index('c_ns').MAE_s
    oracle = bases[ORACLE]
    exact = continuous.at[oracle]
    assert abs(exact - continuous.min()) < 1e-12 and (frame.tcn_grid250.sum(), frame.regular_0p01.sum()) == (250, 2987)
    assert mass[truth < oracle].sum() <= .5 and mass[truth > oracle].sum() <= .5
    snapped = bases[ORACLE + '_grid250']
    best = int(continuous.loc[GRID].idxmin())
    reference = dict(panel=panel, label='oracle reference only; fitted on evaluation labels', windows=len(truth),
                     oracle_ns=oracle, oracle_s=oracle / NS, oracle_MAE_s=exact, below_mass=mass[truth < oracle].sum(),
                     through_mass=mass[truth <= oracle].sum(), center_MAE_s=continuous.at[15 * NS],
                     snapped_oracle_s=snapped / NS, snapped_MAE_s=continuous.at[snapped],
                     best_grid_s=best / NS, best_grid_MAE_s=continuous.at[best])
    grid_rows = []
    for name, value in bases.items():
        if name.endswith('_grid250'):
            continue
        snap = bases[name + '_grid250']
        shift = (snap - value) / NS
        change = continuous.at[snap] - continuous.at[value]
        assert abs(change) <= abs(shift) + 1e-12 and abs(shift) <= .06
        grid_rows.append(dict(panel=panel, model=name, c_s=value / NS, snapped_s=snap / NS, shift_s=shift,
                              MAE_s=continuous.at[value], snapped_MAE_s=continuous.at[snap], MAE_change_s=change))
    return records, reference, grid_rows


def distribution(values, mass, references):
    support, probs = compress(values, mass)
    seconds = support / NS
    mean = probs @ seconds
    lower, median, upper = quantiles(support, probs, [.25, .5, .75]) / NS
    result = dict(mean_s=mean, std_s=np.sqrt(probs @ (seconds - mean) ** 2), Q25_s=lower, median_s=median, Q75_s=upper,
                  IQR_s=upper - lower, mean_abs_from_center_s=probs @ np.abs(seconds - 15),
                  interior=probs @ ((seconds >= 3) & (seconds < 27)), central10=probs @ ((seconds >= 10) & (seconds < 20)),
                  leading=probs @ (seconds < 3), trailing=probs @ (seconds >= 27))
    for name, (ref, ref_mass) in references.items():
        result[f'W1_to_{name}_s'] = wasserstein_distance(seconds, ref / NS, probs, ref_mass)
    edges = np.arange(61) * NS // 2
    density = np.histogram(support, bins=edges, weights=probs)[0]
    assert abs(density.sum() - 1) < 1e-10 and np.min(density) >= -1e-14
    return result, density


def axes(panel, frame):
    scopes, support = [], []
    def add(axis, grouping, label, mask):
        selected = frame.loc[mask]
        info = dict(panel=panel, axis=axis, grouping=grouping, scope=label, windows=len(selected),
                    records=selected.record_id.nunique(), events=selected.event_id.nunique(),
                    stations=selected.station_id.nunique(), weight_share=selected.weight.sum())
        support.append(info)
        if len(selected):
            scopes.append((info, np.flatnonzero(mask), weights(selected)))
    for axis in (['actual', 'nominal'] if panel == 'BR_dense' else ['actual']):
        positions = frame.p_rel_ns.to_numpy() if axis == 'actual' else np.rint(frame.target_offset_s.to_numpy() * NS).astype(np.int64)
        bins = np.searchsorted(np.array([3, 4, 8, 12, 27]) * NS, positions, side='right')
        for index, label in enumerate(BIN_NAMES):
            add(axis, 'bin', label, bins == index)
        for label, mask in [('leading', bins == 0), ('interior', (bins > 0) & (bins < 5)), ('trailing', bins == 5)]:
            add(axis, 'region', label, mask)
        if axis == 'nominal':
            targets = pd.read_csv(track(FROZEN / 'BR_19_positions.csv')).scope.unique()
            np.testing.assert_array_equal(sorted(targets), np.unique(frame.target_offset_s))
            assert len(targets) == 19
            for target in sorted(targets):
                add(axis, 'position', f'{target:g}', positions == round(target * NS))
    if panel == 'BR':
        targets = np.unique(pd.read_csv(track(FROZEN / 'BR_19_positions.csv')).scope)
        boundaries = np.rint((targets[1:] + targets[:-1]) * NS / 2).astype(np.int64)
        for index, target in enumerate(targets):
            add('actual_nearest_target', 'fixed_proxy', f'{target:g}', np.searchsorted(boundaries, positions, side='left') == index)
    return scopes, support


def shuffles(panel, frame, truth, mass, picks, bases):
    generator = np.random.default_rng(2026122001 + list(PANELS).index(panel))
    size, repeats = (11640 if panel == 'BR' else 8192), 200
    ordered = np.arange(size)
    cdf = np.cumsum(mass)
    cdf[-1] = 1.
    left = np.empty((repeats, size), dtype=np.int32)
    right = np.empty_like(left)
    for repeat in range(repeats):
        left[repeat] = np.searchsorted(cdf, (ordered + generator.random(size)) / size)
        right[repeat] = generator.permutation(np.searchsorted(cdf, (ordered + generator.random(size)) / size))
    shuffled_truth = truth[right]
    results = {}
    for key, values in streams(picks, bases, len(frame)):
        if key[0] in bases:
            results[key] = np.full(repeats, mass @ np.abs(values - truth) / NS)
        else:
            results[key] = np.abs(values[left] - shuffled_truth).mean(axis=1) / NS
    for model, arm in sorted({key[:2] for key in results if key[2] in SEEDS}):
        results[model, arm, 'mean3'] = np.mean([results[model, arm, seed] for seed in SEEDS], axis=0)
    return results, size


def score(panel, frame, picks, priors, medians, tables):
    truth = frame.p_rel_ns.to_numpy()
    mass = frame.weight.to_numpy()
    bases = constants(truth, mass, medians)
    risk = MarginalRisk(truth, mass)
    references = {'true': (risk.support, risk.mass), **{'train_' + arm: compress(*data) for arm, data in priors.items()}}
    records, oracle, snapped = curve(panel, truth, mass, bases, risk)
    tables['constant_position_risk_curve'].extend(records)
    tables['oracle_constant_reference'].append(oracle)
    tables['grid_sensitivity'].extend(snapped)
    scores, distributions, mismatch, breakdown, histograms = [], [], [], [], []
    scopes, support = axes(panel, frame)
    tables['scope_support'].extend(support)
    permutations, size = shuffles(panel, frame, truth, mass, picks, bases)
    streams_with_truth = [(('Truth', 'observed', 'single'), truth)]
    streams_with_truth.extend(streams(picks, bases, len(frame)))
    for (model, arm, seed), values in streams_with_truth:
        key = dict(panel=panel, model=model, arm=arm, seed=seed)
        dist, hist = distribution(values, mass, references)
        distributions.append({**key, **dist})
        for index, fraction in enumerate(hist):
            histograms.append(dict(left_s=index / 2, right_s=(index + 1) / 2, **key, mass=fraction, density_per_s=2 * fraction))
        if model == 'Truth':
            continue
        error = np.abs(values - truth)
        stats = metrics(error, mass)
        actual = stats['MAE_s']
        scores.append(dict(**key, **stats, Skill_center=1 - actual / oracle['center_MAE_s'], Skill_oracle=1 - actual / oracle['oracle_MAE_s'],
                           MAE_minus_center_s=actual - oracle['center_MAE_s'], MAE_minus_oracle_s=actual - oracle['oracle_MAE_s']))
        marginal = mass @ risk(values)
        if model in bases:
            assert abs(actual - marginal) < 1e-10
            marginal = actual
        assert marginal >= oracle['oracle_MAE_s'] - 1e-10
        mismatch.append(dict(**key, actual_MAE_s=actual, shuffled_MAE_s=marginal, waveform_gain_s=marginal - actual,
                             excess_marginal_vs_oracle_s=marginal - oracle['oracle_MAE_s']))
        for info, indices, local in scopes:
            absolute = error[indices] / NS
            breakdown.append(dict(axis=info['axis'], grouping=info['grouping'], scope=info['scope'], **key,
                                  within_MAE_s=local @ absolute, global_contribution_s=mass[indices] @ absolute))
    scores, distributions, mismatch, breakdown, histograms = [pooled(pd.DataFrame(rows)) for rows in
                                                               [scores, distributions, mismatch, breakdown, histograms]]
    for row in mismatch.to_dict('records'):
        diagnostic = permutations[row['model'], row['arm'], row['seed']]
        row.update(shuffle_repeats=0 if row['model'] in bases else len(diagnostic), pairs_per_shuffle=0 if row['model'] in bases else size,
                   MC_mean_s=diagnostic.mean(), MC_SE_s=diagnostic.std(ddof=1) / np.sqrt(len(diagnostic)),
                   MC_minus_exact_s=diagnostic.mean() - row['shuffled_MAE_s'])
        assert abs(row['MC_minus_exact_s']) < 6 * row['MC_SE_s'] + 1e-9, row
        tables['waveform_mismatch_diagnostic'].append(row)
    tables['model_vs_prior_baselines'].extend(scores.to_dict('records'))
    tables['position_distribution'].extend(distributions.to_dict('records'))
    tables['density_histogram'].extend(histograms.to_dict('records'))
    keys = ['panel', 'axis', 'grouping', 'scope']
    breakdown = breakdown.merge(pd.DataFrame(support), on=keys, validate='many_to_one')
    for model, label in [(CENTER, 'center'), (ORACLE, 'oracle')]:
        reference = breakdown[breakdown.model == model][keys + ['within_MAE_s']].rename(columns={'within_MAE_s': label + '_MAE_s'})
        breakdown = breakdown.merge(reference, on=keys, validate='many_to_one')
        breakdown[f'minus_{label}_s'] = breakdown.within_MAE_s - breakdown[label + '_MAE_s']
    breakdown['interval'] = breakdown.scope.replace(dict(zip(BIN_NAMES, BIN_LABELS)))
    positions = breakdown[breakdown.grouping == 'position'].copy()
    if len(positions):
        positions['target_offset_s'] = positions.scope.astype(float)
        tables['19_position_vs_baselines'].extend(positions.to_dict('records'))
    proxy = breakdown[breakdown.grouping == 'fixed_proxy'].copy()
    if len(proxy):
        targets = np.sort(proxy.scope.astype(float).unique())
        boundaries = np.r_[.07, (targets[1:] + targets[:-1]) / 2, 29.93]
        proxy['nearest_target_s'] = proxy.scope.astype(float)
        indices = np.searchsorted(targets, proxy.nearest_target_s)
        proxy['bin_left_s'] = boundaries[indices]
        proxy['bin_right_s'] = boundaries[indices + 1]
        tables['fixed_nearest19_sensitivity'].extend(proxy.to_dict('records'))
    tables['region_bin_breakdown'].extend(breakdown[breakdown.grouping.isin(['bin', 'region'])].to_dict('records'))
    paired = breakdown[breakdown.arm.isin(['A', 'B'])].pivot(index=keys + ['model', 'seed'], columns='arm', values=['within_MAE_s', 'global_contribution_s'])
    changes = paired.xs('B', level=1, axis=1) - paired.xs('A', level=1, axis=1)
    changes = changes.rename(columns={'within_MAE_s': 'within_B_minus_A_s', 'global_contribution_s': 'K_s'}).reset_index()
    tables['region_bin_K'].extend(changes.merge(pd.DataFrame(support), on=keys, validate='many_to_one').to_dict('records'))
    pair_keys = ['panel', 'model', 'arm', 'seed']
    combined = mismatch.merge(distributions, on=pair_keys, validate='one_to_one')
    for (model, seed), group in combined[combined.arm.isin(['A', 'B'])].groupby(['model', 'seed']):
        arms = group.set_index('arm')
        numeric = arms.select_dtypes(include='number')
        delta = numeric.loc['B'] - numeric.loc['A']
        actual, geometric, gain = delta.actual_MAE_s, delta.shuffled_MAE_s, delta.waveform_gain_s
        assert abs(actual - geometric + gain) < 1e-10 and abs(actual) > 1e-10
        tables['AB_decomposition'].append(dict(panel=panel, model=model, seed=seed, Delta_B_minus_A_s=actual,
                                              geometric_gap_s=geometric, gain_gap_s=gain, geometric_to_actual_ratio=geometric / actual,
                                              abs_from_center_gap_s=delta.mean_abs_from_center_s, std_gap_s=delta.std_s,
                                              interior_fraction_gap=delta.interior, central10_fraction_gap=delta.central10))
    for model in TCNS + EXTRA + SCRATCH + PRETRAINED:
        count = sum(key[0] == model for key in picks)
        reason = 'complete' if count else ('EXP-113 did not score this panel' if model in EXTRA + SCRATCH else 'no matched pretrained stream')
        tables['availability'].append(dict(panel=panel, model=model, windows_each=len(frame) if count else 0,
                                           streams=count, status=reason))


if __name__ == '__main__':
    start = perf_counter()
    training_priors, training_medians, summary = training()
    save_csv('training_priors', summary)
    tables = {key: [] for key in ['constant_position_risk_curve', 'oracle_constant_reference', 'grid_sensitivity',
                                  'model_vs_prior_baselines', 'position_distribution', 'waveform_mismatch_diagnostic',
                                  'region_bin_breakdown', 'scope_support', 'region_bin_K', '19_position_vs_baselines',
                                  'AB_decomposition', 'density_histogram', 'availability', 'fixed_nearest19_sensitivity']}
    for name in PANELS:
        windows, predictions = load_panel(name)
        score(name, windows, predictions, training_priors, training_medians, tables)
        print(name, tables['oracle_constant_reference'][-1], round(perf_counter() - start, 2), flush=True)
        del windows, predictions
    for label, rows in tables.items():
        save_csv(label, rows)
    save_json('E1_score_inputs.json', INPUTS)
