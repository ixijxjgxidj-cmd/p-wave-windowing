"""Exercise signal processing, checkpoint selection and optional inference exports offline."""

import argparse
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np
import pandas as pd
import torch

from train import train_one
from windowing import ROOT, SEEDS, core, require
from windowing.models import Extractor, Heads, load_head
from windowing.resampling import frozen50_taps, resample_then_zne_fp32, RATES
from windowing.upsample50 import native_50_to_100_window


def check_reader(generator, destination):
    metadata = destination / 'metadata.csv'
    path = destination / 'waveforms.hdf5'
    parent = generator.normal(size=(3, 12000)).astype('float32')
    name = 'bucket0$0,:3,:12000'
    pd.DataFrame([dict(trace_name=name, source_id='synthetic', split='train', trace_P_arrival_sample=6000,
                       trace_npts=12000, trace_component_order='ZNE', trace_sampling_rate_hz=100)]).to_csv(metadata, index=False)
    with h5py.File(path, 'w') as handle:
        handle.create_dataset('data/bucket0', data=parent[None])
        handle.create_dataset('data_format/component_order', data=b'ZNE')
    reader = core.HDFWindowReader(metadata, path, core.sha256(metadata))
    try:
        row = dict(record_id=name, event_id='synthetic', role='train', official_split='train',
                   p_record_sample=6000, record_npts=12000, window_start=4500, p_sample=1500)
        np.testing.assert_array_equal(reader.read(row), core.crop_raw(parent, 6000, 1500))
    finally:
        reader.close()


def check_resampling(generator):
    taps = frozen50_taps(ROOT / 'metadata/taps50.json')
    for rate in RATES:
        native = generator.normal(size=(3, rate * 34))
        orientation = dict(azimuths=[0, 0, 90], dips=[-90, 0, 0], response_structure_sha256=[],
                           component_rates=[rate] * 3, input_units=['m/s'] * 3, output_units=['counts'] * 3)
        samples, support, _ = resample_then_zne_fp32(
            native, native_rate=rate, first_output_index=200, taps50=taps, orientation=orientation,
            observed=np.ones(native.shape, dtype=bool), old50_adapter=native_50_to_100_window)
        require(support.input_support_status == 'SUPPORTED_UNDER_SUPPLIED_ACQUISITION_MASK', 'Missing FIR support')
        require(samples.shape == (3, 3001) and np.isfinite(samples).all(), 'Invalid window after resampling')
        if rate == 100:
            np.testing.assert_array_equal(samples, native[:, 200:3201].astype('float32'))


def check_training(generator, destination):
    samples = generator.normal(size=(6, 3, 3001)).astype('float32')
    features = Extractor(['C'])(samples)
    require(features['c'].shape == (6, 250, 46), 'Feature extraction failed')
    mean, std = core.fit_scaler(features['c'], np.arange(4))
    metadata = pd.DataFrame({'role': ['train'] * 4 + ['dev_select'] * 2,
                             'event_id': ['first', 'first', 'second', 'third', 'fourth', 'fourth'],
                             'p_sample': [422, 1199, 1480, 2578, 788, 946]})
    train_one('A', 'C', SEEDS[0], metadata, {'A': features}, {'c_mean': mean, 'c_std': std}, destination, 'cpu')
    history = json.loads((destination / f'A_C_s{SEEDS[0]}.json').read_text(encoding='utf-8'))
    for budget in (20, 40):
        best = min(history[:budget], key=lambda row: row['validation_mae_s'])
        require(best['epoch'] == history[budget - 1]['selected_epoch'], 'Unexpected selection')
        head = load_head(destination / f'A_C_b{budget}_s{SEEDS[0]}.npz', 'C', 'cpu')
        validation = (features['c'][4:].astype('float32') - mean) / std
        picks = core.pick_samples(head(torch.from_numpy(validation)).squeeze(-1))
        score = core.event_mae(metadata, np.array([4, 5]), picks)
        require(score == best['validation_mae_s'], 'Saved parameter readback failed')
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heads', type=Path, help='Check the companion inference parameters too')
    options = parser.parse_args()
    core.configure()
    generator = np.random.default_rng(42)
    check_resampling(generator)
    with tempfile.TemporaryDirectory() as scratch:
        check_reader(generator, Path(scratch))
        features = check_training(generator, Path(scratch))
    print('Synthetic checks passed for HDF5, six native rates, C extraction, training and selection.')
    if options.heads:
        heads = Heads(options.heads, ['C', 'CZ', 'Z'], [20, 40])
        features['z'] = generator.normal(size=(6, 250, 240)).astype('float16')
        picks = heads.predict(features)
        require(all(np.isin(values, core.CENTRES).all() for values in picks.values()), 'Off-grid pick')
        print(f'Loaded {len(picks)} archived heads and checked their output on synthetic features.')


if __name__ == '__main__':
    main()
