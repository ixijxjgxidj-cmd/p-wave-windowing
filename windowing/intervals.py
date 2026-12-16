"""Replay the paired C and CZ resampling schedules used in the main paper."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from . import BINS, ROOT, require
from .analysis import losses, panel
from .tables import read, same


def event_draws(frame, values):
    events = pd.DataFrame(values).groupby(frame.event_id.to_numpy(), sort=True).mean().to_numpy()
    generator = np.random.default_rng(2026120601)
    for start in range(0, 5000, 64):
        draws = generator.integers(0, len(events), size=(min(64, 5000 - start), len(events)), dtype=np.int64)
        yield events[draws].mean(axis=1)


def br_seed(evaluation, scope):
    base = 2026121206
    if scope in BINS:
        return base + 100 + BINS.index(scope)
    if evaluation == 'pair':
        return base + 300
    if evaluation == 'fixed':
        return base + 400 + ('all', 'interior', 'trailing', 'leading').index(scope)
    if scope in ('leading', 'interior', 'trailing'):
        return base + 500 + ('interior', 'trailing', 'leading').index(scope)
    return base + 200 + read(1, 'br_positions').target_offset_s.tolist().index(float(scope))


def brazil_draws(frame, weights, values, seed):
    event, events = pd.factorize(frame.event_id, sort=True)
    site, sites = pd.factorize(frame.station_id, sort=True)
    generator = np.random.default_rng(seed)
    event_mass = generator.poisson(1.0, (2000, len(events))).astype(float)
    site_mass = generator.poisson(1.0, (2000, len(sites))).astype(float)

    def totals(column):
        cells = np.zeros((len(events), len(sites)))
        np.add.at(cells, (event, site), weights * column)
        return ((event_mass @ cells) * site_mass).sum(axis=1)

    mass = totals(1.0)
    valid = mass > 0
    require(valid.sum() >= 1980, 'Too few positive-mass BR replicates')
    yield np.column_stack([totals(column)[valid] / mass[valid] for column in values.T])


def california_multipliers(event_ids, stations, scope):
    label = dict(zip(BINS, ['<3', '3-<4', '4-<8', '8-<12', '12-<27', '>=27'], strict=True))
    label.update({'all': 'all', 'pair_15s': 'drift:paired_all'})
    seed_fields = [20261209, 'POST_HOC_RECIPE_AB_AND_ZONLY_CI_20261209', 'CA', 'tcn', 40,
                   label[scope], 'crossed_poisson']
    binary = hashlib.sha256(json.dumps(seed_fields, separators=(',', ':')).encode()).digest()
    generator = np.random.default_rng(int.from_bytes(binary[:16], 'little'))
    meta = ROOT / 'metadata'
    size = json.loads((meta / 'ceed_frame.json').read_text(encoding='utf-8'))
    components = pd.read_csv(meta / 'ceed_component.csv', index_col='event_id').draw_id.loc[event_ids].to_numpy()
    site_ids = pd.read_csv(meta / 'ceed_station.csv', index_col='station_id').draw_id.loc[stations].to_numpy()
    for start in range(0, 10000, 32):
        count = min(32, 10000 - start)
        events = generator.poisson(1, (count, size['full_components']))
        sites = generator.poisson(1, (count, size['full_stations']))
        yield events[:, components].T, sites[:, site_ids].T


def northwest_multipliers(events, sites, scope):
    sequence = [2026121005, 0, 0] if scope == 'all' else [20261210105, 0, BINS.index(scope), 0]
    for rank in range(256):
        size = 10000 * (rank + 1) // 256 - 10000 * rank // 256
        generator = np.random.default_rng(np.random.SeedSequence([*sequence, rank]))
        for start in range(0, size, 20):
            count = min(20, size - start)
            yield generator.poisson(1, (len(events), count)), generator.poisson(1, (len(sites), count))


def crossed_draws(data, code, frame, values, scope):
    grouped = pd.DataFrame(values, index=frame.record_id).groupby(level=0, sort=False).mean()
    population = data.get('CEED_windows') if scope == 'pair_15s' else frame
    base = population.drop_duplicates('record_id').set_index('record_id')
    event, events = pd.factorize(base.event_id, sort=True)
    site, sites = pd.factorize(base.station_id, sort=True)
    selected = base.index.get_indexer(grouped.index)
    require((selected >= 0).all(), 'Missing source record for resampling')
    shape = (len(events), len(sites))
    counts = csr_matrix((np.ones(len(base)), (event, site)), shape=shape)
    keys = event[selected], site[selected]
    support = csr_matrix((np.ones(len(selected)), keys), shape=shape)
    scores = [csr_matrix((column, keys), shape=shape) for column in grouped.to_numpy().T]
    generate = california_multipliers if code == 'CEED' else northwest_multipliers
    for event_mass, site_mass in generate(events, sites, scope):
        denominator = counts @ site_mass
        weighted = np.divide(event_mass, denominator, out=np.zeros_like(denominator), where=denominator > 0)
        mass = (weighted * (support @ site_mass)).sum(axis=0)
        require((mass > 0).all(), 'Empty draw in crossed resampling')
        yield np.column_stack([(weighted * (value @ site_mass)).sum(axis=0) / mass for value in scores])


def schedule(data, mode):
    for code in ('CRLBD_restricted', 'CRLBD_expanded'):
        yield code, 'held_out', 'all'
    for code in ('CEED', 'PNSN', 'BR'):
        yield code, 'fixed', 'all'
    if mode == 'figures':
        for code in ('CEED', 'PNSN', 'BR'):
            for scope in BINS:
                yield code, 'fixed', scope
        for code in ('CEED', 'BR'):
            yield code, 'pair', 'pair_15s'
        for scope in ('leading', 'interior', 'trailing'):
            yield 'BR', 'fixed', scope
        for target in sorted(data.get('BR_dense_windows').target_offset_s.unique()):
            yield 'BR', 'dense', f'{target:g}'


def check_arm_endpoints(code, evaluation, scope, features, limits):
    if evaluation == 'pair':
        table = read(4, 'overlapping_pairs')
        subset = table.loc[table.dataset == ('BR' if code == 'BR' else 'California')]
    elif evaluation == 'dense':
        table = read(4, 'BR_dense_positions')
        subset = table.loc[table.position_s == float(scope)]
    elif code == 'BR' and scope in ('leading', 'interior', 'trailing'):
        table = read(4, 'BR_segments')
        subset = table.loc[table.segment == scope.capitalize()]
    elif code == 'BR' and scope in BINS:
        table = read(4, 'BR_arm_intervals')
        rows = table.loc[(table.position_s == scope) & (table.input == features)].sort_values('strategy')
        same(limits, rows[['lower_s', 'upper_s']].to_numpy().T, 6e-11)
        return True
    else:
        return False
    row = subset.loc[subset.input == features].iloc[0]
    same(limits, [[row.A_lower_s, row.B_lower_s], [row.A_upper_s, row.B_upper_s]])
    return True


def replay_intervals(data, records, mode, output):
    rows = []
    for code, evaluation, scope in schedule(data, mode):
        frame, weights = panel(data, code, evaluation, scope)
        values = np.column_stack([losses(frame, features, 40, evaluation == 'pair').mean(axis=2)
                                  for features in ('C', 'CZ')])
        if evaluation == 'held_out':
            batches = event_draws(frame, values)
            quantiles = [.0125, .9875]
        else:
            quantiles = [.025, .975]
            if code == 'BR':
                batches = brazil_draws(frame, weights, values, br_seed(evaluation, scope))
            else:
                batches = crossed_draws(data, code, frame, values, scope)
        estimates = np.concatenate(list(batches), axis=0)
        for column, features in [(0, 'C'), (2, 'CZ')]:
            pair = estimates[:, column:column + 2]
            lower, upper = np.quantile(pair[:, 1] - pair[:, 0], quantiles, method='linear')
            expected = records.loc[(code, features, 40, evaluation, scope)]
            tolerance = 6e-11 if code == 'BR' else 1e-11
            same([lower, upper], expected[['lower_s', 'upper_s']], tolerance)
            arms = np.quantile(pair, quantiles, axis=0, method='linear')
            checked = check_arm_endpoints(code, evaluation, scope, features, arms)
            rows.append(dict(dataset=code, input=features, evaluation=evaluation, position_s=scope,
                             valid_draws=len(pair), level_pct=expected.level_pct, lower_s=lower, upper_s=upper,
                             individual_intervals_checked=checked))
        print(f'Intervals verified for {code} {evaluation} {scope}', flush=True)
    pd.DataFrame(rows).to_csv(output / 'recomputed_intervals.csv', index=False, lineterminator='\n')
    return {'scope': mode, 'paired_intervals': len(rows), 'individual_intervals':
            2 * sum(row['individual_intervals_checked'] for row in rows)}
