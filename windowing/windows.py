"""Rebuild the CRLBD partitions and crop draws from record-level metadata."""

import hashlib
import json

import numpy as np
import pandas as pd

from . import ROOT, require


def hex_digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def draw_hash(domain, *fields):
    return int(hex_digest(domain + '|' + json.dumps(fields, separators=(',', ':'))), 16)


def crlbd_crops(records):
    require(records.record_id.is_unique, 'Duplicate CRLBD record')
    held = {station: int(hex_digest('D3|station|' + station)[:16], 16) % 5 == 0
            for station in records.station_id.unique()}
    excluded = records.station_id.map(held)
    np.testing.assert_array_equal(records.station_heldout, excluded)
    eligible = records.loc[~excluded & records.split.isin(['train', 'dev'])]
    dev = eligible.loc[eligible.split == 'dev']
    events = sorted(dev.event_id.unique(), key=lambda event: hex_digest('D3-C4-select|' + event))
    require(len(events) == 1392, 'Unexpected number of development events')
    frame = pd.concat([eligible.loc[eligible.split == 'train'], dev], ignore_index=True)
    frame['feature_row'] = np.arange(len(frame))
    roles = np.where(frame.split == 'train', 'train', np.where(frame.event_id.isin(events[:696]), 'dev_select', 'dev_audit'))
    np.testing.assert_array_equal(roles, frame.role)
    require(frame.role.value_counts().to_dict() == {'train': 95921, 'dev_select': 8306, 'dev_audit': 7979},
            'Unexpected partition sizes')
    require(frame.groupby('event_id').role.nunique().max() == 1, 'Overlapping event partitions')
    offset = 0
    for shard in json.loads((ROOT / 'metadata/crlbd_order.json').read_text(encoding='utf-8')):
        stop = offset + shard['records']
        identifiers = frame.record_id.iloc[offset:stop].tolist()
        require(hex_digest(json.dumps(identifiers, separators=(',', ':'))) == shard['ordered_record_ids_sha256'],
                f"Changed row order in {shard['shard']}")
        offset = stop
    require(offset == len(frame), 'Incomplete shard ledger')
    restricted = np.empty(len(frame), dtype=np.int64)
    for split, subset in frame.groupby('split'):
        rows = list(subset[['event_id', 'record_id']].itertuples(name=None))
        rows.sort(key=lambda row: draw_hash('D3|position-order', 20261105, split, False, row[1], row[2]))
        for rank, (index, event, record) in enumerate(rows):
            position_bin = rank % 12
            value = draw_hash('D3|p-within-bin', 20261105, split, event, record, position_bin)
            restricted[index] = 300 + 200 * position_bin + value % 200
    expanded = np.empty(len(frame), dtype=np.int64)
    generator = np.random.Generator(np.random.PCG64(2026120601))
    expanded[frame.record_id.argsort().to_numpy()] = generator.integers(7, 2994, size=len(frame), dtype=np.int64)
    for arm, target in [('A', restricted), ('B', expanded)]:
        used = np.ones(len(frame), dtype=bool) if arm == 'A' else roles != 'dev_select'
        starts = frame.p_record_sample.to_numpy(dtype=np.int64) - target
        np.testing.assert_array_equal(target[used], frame.loc[used, arm + '_p_sample'].to_numpy(dtype=np.int64))
        np.testing.assert_array_equal(starts[used], frame.loc[used, arm + '_start'].to_numpy(dtype=np.int64))
        require((starts >= 0).all() and (starts + 3001 <= frame.record_npts).all(), 'Crop needs padding')
    return frame


def crop_panel(frame, arm):
    require(arm in ('A', 'B'), 'Unknown strategy')
    panel = frame[['record_id', 'event_id', 'feature_row', 'role', 'p_record_sample', 'record_npts']].copy()
    panel['official_split'] = frame.split
    for name, key in [('window_start', 'start'), ('p_sample', 'p_sample')]:
        panel[name] = frame[f'{arm}_{key}'].where(frame.role != 'dev_select', frame[f'A_{key}']).astype('int64')
    return panel


def candidate_starts(dataset, origin_ns, reference_ns):
    """Return eligible start times on the fixed grids, before waveform quality checks."""
    second = 1_000_000_000
    if dataset == 'CEED':
        starts = [origin_ns + sample * 10_000_000 for sample in (0, 1500, 3000, 4500, 6000, 7500, 9287)]
    elif dataset == 'PNSN':
        starts = [origin_ns + offset * second for offset in (-50, -20, 10, 40, 70)]
    elif dataset == 'BR':
        stride = 15 * second
        anchor = reference_ns // stride * stride
        starts = [anchor - stride, anchor]
    else:
        raise ValueError('Expected CEED, PNSN or BR')
    return [start for start in starts if 70_000_000 <= reference_ns - start <= 29_930_000_000]


def brazil_dense_draw(continuous):
    frame = continuous.sort_values(['shard_file', 'shard_index']).copy()
    require(len(frame) == 5897 and frame.distance_deg.between(0, 30).all(), 'Unexpected BR sampling frame')
    frame['stratum'] = np.select([frame.distance_deg <= 10, frame.distance_deg <= 20],
                                 ['<=10', '(10,20]'], default='(20,30]')
    cells = {key: group.record_id.to_numpy() for key, group in frame.groupby(['station', 'stratum'], sort=True)}
    quotas = {key: len(group) * 2000 / len(frame) for key, group in cells.items()}
    assigned = {key: max(1, int(quota)) for key, quota in quotas.items()}
    for key in sorted(cells, key=lambda item: quotas[item] - assigned[item], reverse=True):
        if sum(assigned.values()) >= 2000:
            break
        if assigned[key] < len(cells[key]):
            assigned[key] += 1
    generator = np.random.default_rng(20261212)
    selected = []
    for key, members in cells.items():
        positions = generator.choice(len(members), size=assigned[key], replace=False)
        selected.extend(members[positions])
    require(len(set(selected)) == 2000, 'BR selection changed')
    return set(selected)
