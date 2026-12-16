"""Construct main tables and check the consistency of the archived summaries."""

import numpy as np
import pandas as pd

from . import BINS, REGIONS, ROOT, SEEDS, require


KEYS = ['dataset', 'input', 'epoch_budget', 'evaluation', 'position_s']
SCORES = ['A_s', 'B_s', 'B_minus_A_s']
SOURCES = ROOT / 'source_data'
REGION_CODES = {value: key for key, value in REGIONS.items()}


def read(resource, name):
    return pd.read_csv(ROOT / 'resources' / f'ESM_{resource}' / f'{name}.csv', float_precision='round_trip')


def same(actual, expected, tolerance=1e-10):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                               atol=tolerance, rtol=0, equal_nan=False)


def targets():
    pooled = read(3, 'pooled_results')
    bins = read(3, 'position_results').rename(columns={'windows': 'windows_or_pairs'})
    bins['dataset'] = bins.dataset.replace(REGION_CODES)
    bins['evaluation'] = 'fixed'
    bins['method'] = 'crossed_poisson'
    extras = read(3, 'BR_C_position_seeds').rename(columns={'windows': 'windows_or_pairs'})
    extras['evaluation'] = 'fixed'
    seeds = pd.concat([read(3, 'seed_results'), extras], ignore_index=True)
    records = pd.concat([pooled, bins], ignore_index=True).set_index(KEYS, verify_integrity=True).sort_index()
    expected = seeds.set_index(KEYS + ['seed'], verify_integrity=True).sort_index()
    grouped = seeds.groupby(KEYS)
    means = grouped[SCORES].mean()
    require(len(records) == 168 and len(expected) == 504 and set(seeds.seed) == set(SEEDS), 'Seed inventory changed')
    require(means.index.equals(records.index) and grouped.size().eq(3).all(), 'Missing strategy comparisons')
    same(means, records[SCORES])
    same(seeds.B_s - seeds.A_s, seeds.B_minus_A_s)
    missing = records.loc[records.lower_s.isna()]
    require(missing.index.tolist() == [('CEED', 'Z', 20, 'fixed', BINS[-1])] and
            missing.interval_status.item() == 'lower_unverified', 'Check the unverified secondary endpoint')
    for (code, features), group in bins.groupby(['dataset', 'input']):
        overall = records.loc[(code, features, 40, 'fixed', 'all')]
        require(set(group.position_s) == set(BINS), 'Incomplete position partition')
        same([group.weight_share.sum(), group.K_s.sum(), group.windows_or_pairs.sum()],
             [1, overall.B_minus_A_s, overall.windows_or_pairs])
    return records, expected


def verify_figures(records):
    for name, resource, source in [('Fig4a_positions', 3, 'position_results'), ('Fig4b_segments', 4, 'BR_segments'),
                                   ('Fig5a_positions', 4, 'BR_dense_positions'), ('Fig5b_pairs', 4, 'overlapping_pairs')]:
        require((SOURCES / f'{name}.csv').read_bytes() == (ROOT / f'resources/ESM_{resource}/{source}.csv').read_bytes(),
                f'Source mismatch for {name}')
    for row in pd.read_csv(SOURCES / 'Fig3_paired.csv').itertuples():
        original = records.loc[(f'CRLBD_{row.evaluation_rule.lower()}', row.input, 40, 'held_out', 'all')]
        fields = SCORES + ['lower_s', 'upper_s', 'events', 'records', 'replicates', 'level_pct']
        same([getattr(row, key) for key in fields], original[fields])
    for row in read(4, 'BR_dense_positions').itertuples():
        original = records.loc[('BR', row.input, 40, 'dense', f'{row.position_s:g}')]
        same([row.A_s, row.B_s, row.B_minus_A_s, row.B_minus_A_lower_s, row.B_minus_A_upper_s, row.records],
             original[SCORES + ['lower_s', 'upper_s', 'records']])
    for row in read(4, 'overlapping_pairs').itertuples():
        original = records.loc[(REGION_CODES[row.dataset], row.input, 40, 'pair', 'pair_15s')]
        same([row.A_s, row.B_s, row.B_minus_A_s, row.pairs], original[SCORES + ['windows_or_pairs']])
    for row in read(4, 'BR_segments').itertuples():
        original = records.loc[('BR', row.input, 40, 'fixed', row.segment.lower())]
        same([row.A_s, row.B_s, row.B_minus_A_s], original[SCORES])
        positions = records.xs(('BR', row.input, 40, 'fixed'))
        selected = {'Leading': BINS[:1], 'Interior': BINS[1:5], 'Trailing': BINS[5:]}[row.segment]
        part = positions.loc[list(selected)]
        same([row.K_s, row.weight_share], [part.K_s.sum(), part.weight_share.sum()])
    require(len(read(2, 'selection')) == 36 and len(read(2, 'features')) == 46, 'Unexpected model inventory')
    same(read(2, 'grid').sample_centre, np.r_[7 + 12 * np.arange(249), 2993])


def seconds(value):
    return f'{value:+.3f}'.replace('-', '−')


def table_rows():
    sample = pd.read_csv(SOURCES / 'Fig1_samples.csv').set_index(['dataset', 'stage'])
    stages = [('CRLBD', 'training', 'Greece, CRLBD training'),
              ('CRLBD', 'validation', 'Greece, CRLBD validation (checkpoint selection)'),
              ('CRLBD', 'held_out', 'Greece, CRLBD held-out evaluation'),
              ('CEED', 'fixed', 'California, CEED fixed grid'),
              ('PNSN', 'fixed', 'Pacific Northwest, PNSN fixed grid'),
              ('BR', 'fixed', 'Brazil, BR fixed grid')]
    rows = ['| Dataset and use | Earthquakes | Stations | Records | Evaluation windows |', '|---|---:|---:|---:|---:|']
    for code, stage, label in stages:
        count = sample.loc[(code, stage)]
        total = '—' if pd.isna(count.windows) else f'{count.windows:,.0f}'
        if stage == 'held_out':
            total = f'{count.records:,.0f} per rule'
        rows.append(f'| {label} | {count.events:,.0f} | {count.stations:,.0f} | {count.records:,.0f} | {total} |')
    return rows


def write_tables(output, records):
    benchmark = read(4, 'PhaseNet')
    native = benchmark[(benchmark.position_s == 'all') & (benchmark.grid == '100 Hz')]
    reference = native.pivot(index='dataset', columns='weights', values='PhaseNet_s')
    frozen = ['| Dataset | Strategy A MAE (s) | Strategy B MAE (s) | B − A (95% descriptive interval, s) |',
              '|---|---:|---:|---|']
    phasenet = ['| Dataset | PhaseNet original MAE (s) | PhaseNet INSTANCE MAE (s) |', '|---|---:|---:|']
    for code, label in zip(REGIONS, ('California, CEED', 'Pacific Northwest, PNSN', 'Brazil, BR'), strict=True):
        row = records.loc[(code, 'CZ', 40, 'fixed', 'all')]
        limits = f'{seconds(row.B_minus_A_s)} [{seconds(row.lower_s)}, {seconds(row.upper_s)}]'
        frozen.append(f'| {label} | {row.A_s:.3f} | {row.B_s:.3f} | {limits} |')
        baseline = reference.loc[REGIONS[code]]
        phasenet.append(f'| {label} | {baseline.original:.3f} | {baseline.INSTANCE:.3f} |')
    blocks = ['\n'.join(lines) for lines in (table_rows(), frozen, phasenet)]
    expected = (SOURCES / 'Table2-3_expected.md').read_text(encoding='utf-8')
    require('\n\n'.join(blocks) + '\n' == expected, 'Tables 2 and 3 differ from the manuscript')
    first = (SOURCES / 'Table1.md').read_text(encoding='utf-8').strip()
    sections = [f'## {title}\n\n{body}' for title, body in zip(
        ['Table 1. Data sources', 'Table 2. Retained samples', 'Table 3a. Frozen CZ models', 'Table 3b. PhaseNet'],
        [first, *blocks], strict=True)]
    sections.append('See Online Resource 1 for dataset definitions and provider credits. All errors are in seconds.')
    (output / 'Tables.md').write_text('\n\n'.join(sections) + '\n', encoding='utf-8', newline='\n')
