"""Recompute paper estimates using integer nanoseconds and the archived window predictions."""

import numpy as np
import pandas as pd

from . import BINS, REGIONS, SEEDS, require
from .tables import KEYS, SCORES, SOURCES, read, same
from .windows import brazil_dense_draw, crlbd_crops

SAMPLE_NS = 10_000_000
WINDOW_FILES = {'CRLBD_restricted': 'CRLBD_windows_A', 'CRLBD_expanded': 'CRLBD_windows_B'}


def hierarchical_weights(frame):
    event_sizes = frame.groupby('event_id').record_id.transform('nunique')
    record_sizes = frame.groupby(['event_id', 'record_id']).window_id.transform('size')
    weights = 1 / (frame.event_id.nunique() * event_sizes.to_numpy() * record_sizes.to_numpy())
    same(weights.sum(), 1, 1e-12)
    return weights


def subset(frame, scope, dense=False):
    axis = frame.target_offset_s if dense else frame.p_rel_s
    if scope == 'all':
        return frame
    if scope in BINS:
        lower, upper = map(float, scope[1:-1].split(','))
        keep = axis.between(lower, upper, inclusive='both' if scope.endswith(']') else 'left')
    elif scope == 'interior':
        keep = axis.between(3, 27, inclusive='left')
    elif scope == 'leading':
        keep = axis < 3
    elif scope == 'trailing':
        keep = axis >= 27
    else:
        require(dense, 'Numeric target positions require the dense sample')
        keep = axis == float(scope)
    return frame.loc[keep]


def panel(data, code, evaluation, scope):
    if evaluation == 'pair':
        frame = data.get(code + '_pairs')
        if code == 'CEED':
            mass = data.get('CEED_windows').groupby('record_id').weight.sum().loc[frame.record_id].to_numpy()
            weights = mass / mass.sum()
        else:
            weights = hierarchical_weights(frame)
        same(weights, frame.weight, 1e-14)
        return frame, weights
    dense = evaluation == 'dense'
    filename = WINDOW_FILES.get(code, code + ('_dense_windows' if dense else '_windows'))
    frame = subset(data.get(filename), scope, dense)
    return frame, hierarchical_weights(frame)


def losses(frame, features, budget, paired=False):
    columns = [f'{arm}_{features}_b{budget}_s{seed}' for arm in ('A', 'B') for seed in SEEDS]
    picks = frame[columns].to_numpy(dtype=np.int64)
    if not paired:
        picks = picks * SAMPLE_NS - frame.p_rel_ns.to_numpy(dtype=np.int64)[:, None]
    return np.abs(picks.reshape(len(frame), 2, len(SEEDS))) / 1e9


def check_samples(data):
    sample = pd.read_csv(SOURCES / 'Fig1_samples.csv').set_index(['dataset', 'stage'])
    records = crlbd_crops(data.get('CRLBD_records'))
    example = pd.read_csv(SOURCES / 'Fig2_windows.csv')
    matched = records.loc[records.record_id == example.record_key.iloc[0]].iloc[0]
    require(matched.role == 'dev_audit' and example.record_key.nunique() == 1, 'Wrong illustrated record')
    same(example.start_s, [matched.A_start / 100, matched.B_start / 100])
    same(example.P_s - example.start_s, example.P_in_window_s)
    same(example.end_s - example.start_s, [30, 30])
    parents = data.get('BR_records')
    continuous = parents.loc[parents.qc_status == 'PASS']
    selected = continuous.loc[continuous.dense_selected]
    require(brazil_dense_draw(continuous) == set(selected.record_id), 'BR dense draw differs from the record ledger')
    for stage, group in [('continuous', continuous), ('draw', selected)]:
        same([group.event_id.nunique(), group.station_id.nunique(), len(group)],
             sample.loc[('BR', stage), ['events', 'stations', 'records']])
    require(data.get('BR_dense_windows').record_id.isin(selected.record_id).all(), 'Unexpected dense recrop parent')
    require(data.get('BR_windows').window_id.isin(data.get('BR_fixed_eligibility').window_id).all(),
            'BR window missing from the eligibility ledger')
    for code in ('CEED', 'PNSN'):
        require(data.get(code + '_windows').record_id.isin(data.get(code + '_records').record_id).all(),
                f'Unmatched parent in {code}')
    for stage, role in [('training', 'train'), ('validation', 'dev_select'), ('held_out', 'dev_audit')]:
        group = records.loc[records.role == role]
        same([group.event_id.nunique(), group.station_id.nunique(), len(group)],
             sample.loc[('CRLBD', stage), ['events', 'stations', 'records']])
    total = 0
    for code, stage, filename in [('CRLBD', 'restricted', 'CRLBD_windows_A'), ('CRLBD', 'expanded', 'CRLBD_windows_B'),
                                  ('CEED', 'fixed', 'CEED_windows'), ('PNSN', 'fixed', 'PNSN_windows'),
                                  ('BR', 'fixed', 'BR_windows'), ('BR', 'recropped', 'BR_dense_windows')]:
        frame = data.get(filename)
        total += len(frame)
        require(frame.window_id.is_unique and frame.p_rel_ns.between(70_000_000, 29_930_000_000).all(), filename)
        np.testing.assert_array_equal(frame.reference_P_ns - frame.core_start_ns, frame.p_rel_ns)
        same(frame.p_rel_ns / 1e9, frame.p_rel_s, 1e-12)
        same(hierarchical_weights(frame), frame.weight, 1e-14)
        same([frame.event_id.nunique(), frame.station_id.nunique(), frame.record_id.nunique(), len(frame)],
             sample.loc[(code, stage), ['events', 'stations', 'records', 'windows']])
        if code == 'CRLBD':
            held = records.loc[records.role == 'dev_audit'].set_index('record_id').loc[frame.record_id]
            np.testing.assert_array_equal(held[filename[-1] + '_p_sample'].to_numpy(dtype=np.int64) * SAMPLE_NS,
                                          frame.p_rel_ns)
    for code in ('CEED', 'BR'):
        pairs = data.get(code + '_pairs')
        fixed = data.get(code + '_windows').set_index('window_id')
        first = fixed.loc[pairs.window_id]
        second = fixed.loc[pairs.second_window_id]
        require(pairs.record_id.is_unique and len(pairs) == sample.loc[(code, 'overlap'), 'pairs'], 'Pair support')
        np.testing.assert_array_equal(first.record_id, pairs.record_id)
        np.testing.assert_array_equal(second.record_id, pairs.record_id)
        stride = second.core_start_ns.to_numpy() - first.core_start_ns.to_numpy()
        require((stride == 15_000_000_000).all(), 'Incorrect overlap stride')
        names = [name for name in pairs if name.startswith(('A_', 'B_'))]
        offsets = second[names].to_numpy(dtype=np.int64) - first[names].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(offsets * SAMPLE_NS + stride[:, None], pairs[names].to_numpy(dtype=np.int64))
    return total


def phase_references(data):
    comparison = read(4, 'PhaseNet')
    verified = []
    for row in comparison.itertuples():
        if row.dataset == 'California':
            continue
        code = 'BR' if row.dataset == 'BR' else 'PNSN'
        frame = subset(data.get(code + '_windows'), row.position_s)
        suffix = 'dense' if row.grid == '100 Hz' else '250'
        column = f'PhaseNet_{row.weights.lower()}_{suffix}'
        residual = frame[column].to_numpy(dtype=np.int64) * SAMPLE_NS - frame.p_rel_ns.to_numpy()
        score = np.sum(hierarchical_weights(frame) * (np.abs(residual) / 1e9))
        same([len(frame), score], [row.windows, row.PhaseNet_s])
        verified.append({'dataset': code, 'position_s': row.position_s, 'weights': row.weights,
                         'grid': row.grid, 'windows': len(frame), 'PhaseNet_s': score})
    return pd.DataFrame(verified)


def replay(data, records, seeds, output):
    data.load_all()
    total = check_samples(data)
    pooled_rows, seed_rows = [], []
    for (code, evaluation, scope), group in records.groupby(level=['dataset', 'evaluation', 'position_s']):
        frame, weights = panel(data, code, evaluation, scope)
        counts = [frame.event_id.nunique(), frame.station_id.nunique(), frame.record_id.nunique(), len(frame)]
        for key, original in group.iterrows():
            _, features, budget, _, _ = key
            same(counts, original[['events', 'stations', 'records', 'windows_or_pairs']])
            errors = losses(frame, features, budget, evaluation == 'pair')
            by_seed = np.einsum('n,nas->sa', weights, errors)
            scores = np.column_stack([by_seed, by_seed[:, 1] - by_seed[:, 0]])
            same(scores, seeds.loc[key, SCORES], 1e-11)
            average = scores.mean(axis=0)
            same(average, original[SCORES], 1e-11)
            label = dict(zip(KEYS, key, strict=True))
            for seed, values in zip(SEEDS, scores, strict=True):
                seed_rows.append(dict(**label, seed=seed, **dict(zip(SCORES, values, strict=True))))
            row = dict(**label, windows_or_pairs=len(frame), **dict(zip(SCORES, average, strict=True)))
            if pd.notna(original.K_s):
                mass = frame.weight.to_numpy()
                global_scores = mass @ errors.mean(axis=2)
                contribution = global_scores[1] - global_scores[0]
                same([mass.sum(), *global_scores, contribution], original[['weight_share', 'global_A_s', 'global_B_s', 'K_s']])
                row.update(weight_share=mass.sum(), K_s=contribution)
            pooled_rows.append(row)
    references = phase_references(data)
    for name, result in [('pooled', pd.DataFrame(pooled_rows)), ('by_seed', pd.DataFrame(seed_rows)),
                         ('phasenet', references)]:
        result.to_csv(output / f'recomputed_{name}.csv', index=False, lineterminator='\n')
    return {'windows': total, 'pair_rows': sum(len(data.get(code + '_pairs')) for code in ('CEED', 'BR')),
            'recomputed_comparisons': len(pooled_rows), 'seed_pairs': len(seed_rows),
            'phasenet_points_from_windows': len(references), 'california_phasenet': 'summary only'}
