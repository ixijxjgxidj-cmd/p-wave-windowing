"""Prepare CRLBD features and train the paired readouts on an independent machine."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from verify import WindowData, digest
from windowing import SEEDS, core, require
from windowing.models import Extractor, model_input
from windowing.windows import crlbd_crops, crop_panel


def save_json(target, value):
    target.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def prepare(options, frame):
    extractor = Extractor(['CZ'], options.seislm, options.device)
    options.cache.mkdir(parents=True, exist_ok=False)
    manifest = {'metadata_sha256': digest(options.metadata), 'waveforms_sha256': digest(options.waveforms), 'files': {}}
    reader = core.HDFWindowReader(options.metadata, options.waveforms, manifest['metadata_sha256'])
    try:
        for arm in ('A', 'B'):
            rows = crop_panel(frame, arm)
            selected = rows.role == 'train'
            if arm == 'A':
                selected |= rows.role == 'dev_select'
            rows = rows.loc[selected].reset_index(drop=True)
            arrays = {channel: np.lib.format.open_memmap(options.cache / f'{arm}_{channel}.npy', mode='w+',
                                                       dtype='<f2', shape=(len(rows), 250, width))
                      for channel, width in [('c', 46), ('z', 240)]}
            for start in range(0, len(rows), 16):
                batch = rows.iloc[start:start + 16].to_dict('records')
                raw = np.stack([reader.read(row) for row in batch])
                for channel, values in extractor(raw).items():
                    arrays[channel][start:start + len(batch)] = values
            for channel, values in arrays.items():
                values.flush()
                name = f'{arm}_{channel}.npy'
                manifest['files'][name] = digest(options.cache / name)
            print(f'{arm} feature rows written: {len(rows)}', flush=True)
    finally:
        reader.close()
    save_json(options.cache / 'manifest.json', manifest)


def training_arrays(cache):
    manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    arrays = {}
    for arm, count in [('A', 104227), ('B', 95921)]:
        arrays[arm] = {}
        for channel, width in [('c', 46), ('z', 240)]:
            filename = f'{arm}_{channel}.npy'
            path = cache / filename
            require(digest(path) == manifest['files'][filename], f'Feature file differs: {filename}')
            values = np.load(path, mmap_mode='r', allow_pickle=False)
            require(values.dtype == np.float16 and values.shape == (count, 250, width), 'Wrong cache format')
            arrays[arm][channel] = values
    return arrays


def inputs(arrays, indices, scaler, recipe, device):
    return model_input({key: arrays[key][indices] for key in recipe.lower()}, scaler, recipe, device)


@torch.inference_mode()
def validate(head, arrays, frame, indices, scaler, recipe, device):
    head.eval()
    picks = np.empty(len(indices), dtype=np.int64)
    for start in range(0, len(indices), 64):
        batch = indices[start:start + 64]
        features = inputs(arrays, batch, scaler, recipe, device)
        picks[start:start + len(batch)] = core.pick_samples(head(features).squeeze(-1))
    return core.event_mae(frame, indices, picks)


def train_one(arm, recipe, seed, frame, arrays, scaler, destination, device):
    generator = core.seed_state(seed)
    head = core.TemporalReadout(core.DIMS[recipe]).to(device).float()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, betas=(.9, .999), eps=1e-8,
                                  weight_decay=.0001, foreach=False, fused=False, capturable=False)
    train = np.flatnonzero(frame.role.eq('train').to_numpy())
    validation = np.flatnonzero(frame.role.eq('dev_select').to_numpy())
    weights = core.event_weights(frame.iloc[train].event_id.tolist())
    samples = frame.p_sample.to_numpy()
    require(np.array_equal(train, np.arange(len(train))), 'Training order differs from the CRLBD cache')
    run = f'{arm}_{recipe}_s{seed}'
    best, best_epoch, best_state = float('inf'), None, None
    history = []
    for epoch in range(1, 41):
        head.train()
        order = generator.permutation(train)
        for start in range(0, len(order), 64):
            batch = order[start:start + 64]
            features = inputs(arrays[arm], batch, scaler, recipe, device)
            targets = core.soft_targets(samples[batch]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = core.weighted_ce(head(features).squeeze(-1), targets, torch.from_numpy(weights[batch]).to(device))
            require(torch.isfinite(loss).item(), 'Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        score = validate(head, arrays['A'], frame, validation, scaler, recipe, device)
        require(np.isfinite(score), 'Nonfinite selection score')
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        history.append(dict(epoch=epoch, validation_mae_s=score, selected_epoch=best_epoch, best_mae_s=best))
        if epoch in (20, 40):
            filename = f'{arm}_{recipe}_b{epoch}_s{seed}.npz'
            np.savez_compressed(destination / filename, **{key: value.numpy() for key, value in best_state.items()})
            print(f'{filename} selected epoch {best_epoch}, validation MAE {best:.9f} s', flush=True)
        save_json(destination / f'{run}.json', history)


def fit(options, frame):
    arrays = training_arrays(options.cache)
    options.out.mkdir(parents=True, exist_ok=False)
    train = np.arange(core.COUNTS['train'])
    scaler = {}
    for key, values in arrays['A'].items():
        scaler[key + '_mean'], scaler[key + '_std'] = core.fit_scaler(values, train)
    np.savez_compressed(options.out / 'scaler.npz', **scaler)
    for arm in ('A', 'B'):
        rows = crop_panel(frame, arm)
        rows = rows.loc[rows.role.isin(['train', 'dev_select'])].reset_index(drop=True)
        for recipe in ('C', 'CZ', 'Z'):
            for seed in SEEDS:
                train_one(arm, recipe, seed, rows, arrays, scaler, options.out, options.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument('--data', type=Path, required=True)
    shared.add_argument('--cache', type=Path, required=True)
    shared.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    actions = parser.add_subparsers(dest='action', required=True)
    extract = actions.add_parser('prepare', parents=[shared])
    extract.add_argument('--metadata', type=Path, required=True)
    extract.add_argument('--waveforms', type=Path, required=True)
    extract.add_argument('--seislm', type=Path, required=True)
    train = actions.add_parser('fit', parents=[shared])
    train.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    core.configure(options.device)
    frame = crlbd_crops(WindowData(options.data).get('CRLBD_records'))
    if options.action == 'prepare':
        prepare(options, frame)
    else:
        fit(options, frame)


if __name__ == '__main__':
    main()
