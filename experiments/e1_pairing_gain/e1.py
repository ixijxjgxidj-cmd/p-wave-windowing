import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[variable] = '1'

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]
BASE = ROOT / 'outputs'
OUT = BASE / 'esin_v2_20261220/E1'
OUT.mkdir(exist_ok=True, parents=True)
DATA = BASE / 'esin_data_20261214'
FROZEN = BASE / 'esin_frozen_20261217'
TIER = BASE / 'esin_tier3_20261217'
RELEASE = BASE / 'esin_release_20261216/esin-windowing'
OLD = BASE / 'autonomous_research/d03_ssl/exp110_unseen_network_transfer_20261212'
sys.path.insert(0, str(RELEASE))
from windowing import intervals

NS = 1_000_000_000
SAMPLE = NS // 100
GRID = np.r_[7 + 12 * np.arange(249, dtype=np.int64), 2993] * SAMPLE
PANELS = {'BR': ('BR_windows', 11640), 'BR_dense': ('BR_dense_windows', 37715),
          'CRLBD_A': ('CRLBD_windows_A', 7979), 'CRLBD_B': ('CRLBD_windows_B', 7979),
          'CEED': ('CEED_windows', 141842), 'PNSN': ('PNSN_windows', 71508)}
SEEDS = ['20261106', '20261107', '20261108']
TCNS = ['Z', 'C', 'CZ']
EXTRA = ['C_no_time', 'CZ_no_time', 'CZ_match', 'CZ_static']
SCRATCH = ['PhaseNet_restricted', 'PhaseNet_full', 'PhaseNet_250']
PRETRAINED = ['PhaseNet_' + source + '_' + mode for source in ['original', 'instance'] for mode in ['250', 'dense']]
BIN_NAMES = ['<3', '3-<4', '4-<8', '8-<12', '12-<27', '>=27']
BIN_LABELS = ['[0.07,3)', '[3,4)', '[4,8)', '[8,12)', '[12,27)', '[27,29.93]']
IDENTITY = ['panel', 'model', 'arm', 'seed']
CENTER = 'Fixed_center'
ORACLE = 'Oracle_constant'
INPUTS = {}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def track(path, expected=None):
    key = path.relative_to(ROOT).as_posix()
    if key not in INPUTS:
        INPUTS[key] = sha(path)
    if expected is not None:
        assert INPUTS[key] == expected, key
    return path


def read_json(path):
    return json.loads(track(path).read_bytes())


def save_json(filename, values):
    (OUT / filename).write_text(json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def save_csv(name, rows):
    table = pd.DataFrame(rows)
    assert len(table) and not table.isna().any().any(), name
    assert np.isfinite(table.select_dtypes(include='number').to_numpy()).all(), name
    table.to_csv(OUT / ('E1_' + name + '.csv'), index=False, lineterminator='\n')


def load_csv(name):
    return pd.read_csv(OUT / ('E1_' + name + '.csv'), float_precision='round_trip', dtype={'seed': str})


def detail_path(stem):
    name = 'detail/' + stem + '.parquet'
    manifest = read_json(DATA / 'analysis_manifest.json')
    return track(DATA / name, next(row['sha256'] for row in manifest['files'] if row['path'] == name))


def weights(frame):
    events = frame.event_id.nunique()
    records = frame.groupby('event_id', sort=False).record_id.transform('nunique').to_numpy()
    windows = frame.groupby(['event_id', 'record_id'], sort=False).window_id.transform('size').to_numpy()
    result = 1.0 / (events * records * windows)
    assert abs(result.sum() - 1) < 1e-12 and np.min(result) > 0
    return result


def quantiles(values, mass, levels):
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(mass[order])
    return values[order[np.searchsorted(cumulative, np.asarray(levels) * cumulative[-1], side='left')]]


def training():
    cols = ['record_id', 'event_id', 'role', 'A_p_sample', 'B_p_sample', 'A_start', 'B_start', 'p_record_sample']
    train = pd.read_parquet(detail_path('CRLBD_records'), columns=cols, filters=[('role', '=', 'train')])
    assert len(train) == train.record_id.nunique() == 95921 and train.event_id.nunique() == 8350
    master = pd.read_csv(track(TIER / 'frame.csv.gz', read_json(TIER / 'protocol.json')['file_hashes']['frame.csv.gz']))
    master = master.loc[master.role == 'train'].set_index('record_id').loc[train.record_id]
    np.testing.assert_array_equal(master.event_id, train.event_id)
    sizes = train.groupby('event_id').record_id.transform('size').to_numpy()
    priors, medians, summary = {}, {}, []
    for arm in 'AB':
        samples = train[arm + '_p_sample'].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(master[arm + '_p_sample'], samples)
        np.testing.assert_array_equal(samples + train[arm + '_start'].to_numpy(dtype=np.int64), train.p_record_sample)
        values = samples * SAMPLE
        for method, mass in [('event', 1 / (8350 * sizes)), ('unweighted', np.full(len(train), 1 / len(train)))]:
            median = int(quantiles(values, mass, .5))
            assert median == np.quantile(values, .5, weights=mass, method='inverted_cdf')
            assert mass[values < median].sum() < .5 < mass[values <= median].sum()
            if method == 'event':
                priors[arm] = (values, mass)
            else:
                assert median == np.median(values)
            medians[f'Train_{arm}_{method}'] = median
            summary.append(dict(arm=arm, weighting=method, records=len(train), events=8350, sample_rate_hz=100,
                                min_sample=int(samples.min()), max_sample=int(samples.max()), median_sample=median // SAMPLE,
                                median_s=median / NS, mass_below=mass[values < median].sum(), mass_through=mass[values <= median].sum()))
    return priors, medians, summary


def constants(truth, mass, medians):
    oracle = int(np.clip(quantiles(truth, mass, .5), GRID[0], GRID[-1]))
    bases = {CENTER: 15 * NS, **medians, ORACLE: oracle}
    return {**bases, **{name + '_grid250': int(GRID[np.abs(GRID - value).argmin()]) for name, value in bases.items()}}


def add_pretrained(panel, frame):
    if panel == 'BR_dense':
        path = OLD / 'DENSE_OFFSET_PICKS.parquet'
        sources = pd.read_csv(track(DATA / 'source_files.csv'))
        expected = sources.loc[sources.iloc[:, 2] == path.name].iloc[0, 4]
        cols = ['stream_id', 'window_id', 'parent_id', 'event_id', 'station', 'window_start_utc_ns', 'p_pick_utc_ns',
                'target_offset_s', 'pred_sample_idx', 't_pred_utc_ns']
        picks = pd.read_parquet(track(path, expected), columns=cols, filters=[('stream_id', 'in', PRETRAINED)])
        assert len(picks) == 4 * len(frame)
        for name, group in picks.groupby('stream_id'):
            assert group.window_id.is_unique
            aligned = group.set_index('window_id').loc[frame.window_id]
            for source, target in [('parent_id', 'record_id'), ('window_start_utc_ns', 'core_start_ns'), ('p_pick_utc_ns', 'reference_P_ns'),
                                   ('event_id', 'event_id'), ('target_offset_s', 'target_offset_s')]:
                np.testing.assert_array_equal(aligned[source], frame[target])
            np.testing.assert_array_equal('BR.' + aligned.station, frame.station_id)
            np.testing.assert_array_equal(aligned.t_pred_utc_ns - aligned.window_start_utc_ns, aligned.pred_sample_idx.astype('int64') * SAMPLE)
            frame[name] = aligned.pred_sample_idx.to_numpy()
    if panel == 'CEED':
        seal = read_json(OLD.parent / 'esin_recipe_b_phasenet_paired_20261212/primary/actual01/CA/PRIMARY_SEAL.json')
        joined = pd.read_parquet(track(WORK / 'CEED_EXP111_JOIN.parquet', seal['JOIN.parquet']['sha256']))
        assert len(joined) == len(frame) and joined.window_id.is_unique
        for column in frame.columns.intersection(joined.columns):
            np.testing.assert_array_equal(frame[column], joined[column])
        np.testing.assert_array_equal(frame.p_rel_ns, joined.relative_ns)
        for field, stem, target in [('event_id', 'component', 'full_component'), ('station_id', 'station', 'full_station')]:
            mapping = pd.read_csv(track(RELEASE / f'metadata/ceed_{stem}.csv'), index_col=field).draw_id
            np.testing.assert_array_equal(mapping.loc[frame[field]], joined[target])
        for name in PRETRAINED:
            frame[name] = joined[name.removeprefix('PhaseNet_').replace('_250', '_grid250')].to_numpy()


def load_panel(panel):
    stem, rows = PANELS[panel]
    path = detail_path(stem)
    frame = pd.read_parquet(path)
    if panel.startswith('BR'):
        file = 'fixed' if panel == 'BR' else 'dense'
        frozen = pd.read_parquet(track(FROZEN / f'{file}_predictions.parquet'))
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), frozen[frame.columns].reset_index(drop=True), check_exact=True, check_dtype=False)
        frame = frozen
    assert len(frame) == rows and frame.window_id.is_unique
    assert not frame[['record_id', 'window_id', 'event_id', 'station_id', 'weight', 'p_rel_ns']].isna().any().any()
    assert frame.drop_duplicates(['record_id', 'event_id', 'station_id']).record_id.is_unique
    truth = frame.p_rel_ns.to_numpy(dtype=np.int64)
    assert truth.min() >= GRID[0] and truth.max() <= GRID[-1]
    np.testing.assert_array_equal(frame.reference_P_ns - frame.core_start_ns, truth)
    np.testing.assert_allclose(frame.p_rel_s, truth / NS, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(frame.weight, weights(frame))
    np.testing.assert_array_equal(frame.bin, np.array(BIN_NAMES)[np.searchsorted(np.array([3, 4, 8, 12, 27]) * NS, truth, side='right')])
    add_pretrained(panel, frame)
    picks = {}
    for model in TCNS:
        for arm in 'AB':
            for seed in SEEDS:
                picks[model, arm, seed] = frame[f'{arm}_{model}_b40_s{seed}'].to_numpy()
    for name in PRETRAINED:
        if name in frame:
            picks[name, 'pretrained', 'single'] = frame[name].to_numpy()
    if panel != 'BR_dense':
        audit = read_json(TIER / 'metrics/tcn01/verification.json')
        order = hashlib.sha256(json.dumps(frame.window_id.tolist(), separators=(',', ':')).encode()).hexdigest()
        binding = audit['detail_bindings'][panel]
        track(path, binding['sha256'])
        assert binding['ordered_window_ids_sha256'] == order
        for item in audit['prediction_bindings']:
            model, arm, seed = item['variant'], item['strategy'], str(item['seed'])
            file = TIER / f'predictions/{model}_{arm}_{seed}.npz'
            with np.load(track(file, item['sha256']), allow_pickle=False) as package:
                picks[model, arm, seed] = package[panel]
        assert len(audit['prediction_bindings']) == 24
    if panel in ['BR', 'CRLBD_A', 'CRLBD_B']:
        audit = read_json(TIER / 'phase_check01/verification.json')
        assert audit['bindings'][panel]['ordered_window_ids_sha256'] == order
        for arm in 'AB':
            for seed in SEEDS:
                receipt = read_json(TIER / f'phase_run/hpc/receipts/eval/{arm}_{seed}/inference.json')
                filename = f'{panel}_decoders.parquet'
                digest = next(item['sha256'] for item in receipt['outputs'] if item['path'].endswith('/' + filename))
                decoded = pd.read_parquet(track(WORK / f'{arm}_{seed}_{filename}', digest))
                for column in ['window_id', 'record_id', 'event_id']:
                    np.testing.assert_array_equal(decoded[column], frame[column])
                picks['PhaseNet_250', arm, seed] = decoded.P_argmax_250.to_numpy()
                for mode in ['restricted', 'full']:
                    filename = f'PhaseNet_{arm}_{seed}.npz'
                    digest = audit['inputs'][filename if mode == 'restricted' else filename.replace('PhaseNet_', 'PhaseNet_full_')]
                    with np.load(track(TIER / 'phase_check01' / mode / filename, digest), allow_pickle=False) as package:
                        assert set(package.files) == {'CRLBD_A', 'CRLBD_B', 'BR'}
                        picks['PhaseNet_' + mode, arm, seed] = package[panel]
                        np.testing.assert_array_equal(decoded['P_argmax_' + mode], picks['PhaseNet_' + mode, arm, seed])
                full = picks['PhaseNet_full', arm, seed]
                assert ((full < 7) | (full > 2993) | (full == picks['PhaseNet_restricted', arm, seed])).all()
    for (model, arm, seed), values in picks.items():
        assert values.shape == (rows,) and values.dtype.kind in 'iu', (panel, model)
        assert values.min() >= 0 and values.max() <= 3000
        if model in TCNS + EXTRA or model.endswith('_250'):
            assert np.isin(values, GRID // SAMPLE).all(), (panel, model)
        if model == 'PhaseNet_restricted':
            assert values.min() >= 7 and values.max() <= 2993
        if model == 'CZ_match' and arm == 'A':
            np.testing.assert_array_equal(values, picks['CZ_static', arm, seed])
    return frame, picks


def streams(picks, bases, rows):
    for model, value in bases.items():
        yield (model, 'reference', 'single'), np.full(rows, value, dtype=np.int64)
    for key, samples in picks.items():
        yield key, samples.astype(np.int64) * SAMPLE


def pooled(frame):
    seeded = frame[frame.seed.isin(SEEDS)]
    keys = list(seeded.columns[:seeded.columns.get_loc('seed')])
    groups = seeded.drop(columns='seed').groupby(keys, sort=False, as_index=False)
    assert (groups.size()['size'] == 3).all()
    avg = groups.mean(numeric_only=True).assign(seed='mean3')
    assert set(avg) == set(frame)
    return pd.concat([frame, avg[frame.columns]], ignore_index=True)


if __name__ == '__main__':
    print(training()[2], flush=True)
    for panel_name in PANELS:
        windows, predictions = load_panel(panel_name)
        print(panel_name, len(windows), len(predictions), flush=True)
