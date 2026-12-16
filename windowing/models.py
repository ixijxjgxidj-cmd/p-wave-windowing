"""Study-specific feature extraction and inference on observed 100 Hz ZNE windows."""

import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from . import ROOT, SEEDS, require
from . import core
from .dkpn_signal.signal_classes import PreProc, training_std_without_crop


GRID = core.centres()[0]
DEFAULTS = json.loads((Path(__file__).parent / 'dkpn_signal/official_signal_defaults.json').read_text(encoding='utf-8'))
INDEX_SHA = 'ddc2c83d9f02501ae4b17ca4f1bcba4364c819f944af00fd686df26f3f778b10'
SCALER_SHA = 'a0c4391369e2f5bb63136cbc0218aef00b12e20d28014c269daa8727eef142b2'


def check_windows(raw):
    waveforms = np.asarray(raw, dtype=np.float32)
    require(waveforms.ndim == 3 and waveforms.shape[1:] == (3, 3001) and len(waveforms),
            'Expected nonempty windows with shape (N, 3, 3001) in ZNE order')
    require(np.isfinite(waveforms).all() and (np.ptp(waveforms, axis=2) > 0).all(),
            'Nonfinite or constant component')
    return waveforms


def conventional(waveform, processor):
    ordinary = core.enhanced_covariates(waveform, GRID)
    signals = training_std_without_crop(processor.__matrix_cfs__(waveform.copy()))
    require(signals.shape == (5, 3001) and not np.any(signals[:3, :400]), 'Unexpected DKPN output')
    pooled = core.pool_three(signals[:, GRID.astype(np.int64)].T)
    return np.concatenate([core.pool_three(ordinary), pooled], axis=-1)


def load_encoder(folder, device):
    from seisLM import load_pretrained

    folder = Path(folder).resolve(strict=True)
    require(core.sha256(folder / 'model.safetensors') == core.MODEL_SHA, 'Unexpected SeisLM-base weights')
    require(core.sha256(folder / 'config.json') == 'ddebdc2bdc5483b4c3f927fece90ed5b9984c8754a90c0d5aff181a37ac4820a',
            'Unexpected SeisLM-base configuration')
    encoder = load_pretrained(folder, device=device, local_files_only=True).float().eval().requires_grad_(False)
    require(encoder.config.hidden_size == 240 and list(encoder.config.conv_kernel) == [3, 3]
            and list(encoder.config.conv_stride) == [2, 2], 'Unexpected encoder shape')
    return encoder


class Extractor:
    def __init__(self, recipes, encoder_path=None, device='cpu'):
        require(set(recipes) <= set(core.DIMS) and recipes, 'Specify C, Z or CZ')
        self.device = device
        self.processor = PreProc(**DEFAULTS) if any('C' in item for item in recipes) else None
        self.encoder = None
        if any('Z' in item for item in recipes):
            require(encoder_path is not None, 'Z and CZ require a local SeisLM-base directory')
            self.encoder = load_encoder(encoder_path, device)

    @torch.inference_mode()
    def __call__(self, raw):
        waveforms = check_windows(raw)
        result = {}
        if self.processor is not None:
            values = np.stack([conventional(item, self.processor) for item in waveforms])
            result['c'] = core.float16_with_error(values)[0]
        if self.encoder is not None:
            from seisLM import encode

            normalized = np.stack([core.normalize_window(item) for item in waveforms])
            encoded = encode(self.encoder, torch.from_numpy(normalized).to(self.device))
            require(encoded.dtype == torch.float32 and tuple(encoded.shape) == (len(raw), 749, 240),
                    'Expected 749 FP32 encoder tokens of width 240')
            result['z'] = core.float16_with_error(core.pool_three(encoded.cpu().numpy()))[0]
        return result


def model_input(features, scaler, recipe, device):
    parts = []
    for channel in recipe.lower():
        source = features[channel].astype(np.float32)
        parts.append((source - scaler[channel + '_mean']) / scaler[channel + '_std'])
    batch = np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
    require(np.isfinite(batch).all(), 'Nonfinite standardized features')
    return torch.from_numpy(np.ascontiguousarray(batch)).to(device)


def load_head(path, recipe, device):
    model = core.TemporalReadout(core.DIMS[recipe])
    with np.load(path, allow_pickle=False) as state:
        model.load_state_dict({key: torch.from_numpy(state[key]) for key in state.files}, strict=True)
    require(sum(item.numel() for item in model.parameters()) == core.PARAMS[recipe], 'Wrong parameter count')
    return model.to(device).eval().requires_grad_(False)


class Heads:
    def __init__(self, source, recipes, budgets, device='cpu'):
        self.source = Path(source).resolve(strict=True)
        self.device = device
        self.scaler = core.read_scaler(io.BytesIO(self.read('scaler.npz', SCALER_SHA)))
        rows = csv.DictReader(io.StringIO(self.read('index.csv', INDEX_SHA).decode('utf-8')))
        self.models = {}
        for row in rows:
            recipe = row['input']
            if recipe not in recipes or int(row['budget_epochs']) not in budgets:
                continue
            content = self.read(row['filename'], row['export_sha256'])
            self.models[Path(row['filename']).stem] = (recipe, load_head(io.BytesIO(content), recipe, device))
        require(len(self.models) == 2 * len(SEEDS) * len(recipes) * len(budgets), 'Unexpected set of TCN heads')

    def read(self, name, expected):
        if self.source.is_dir():
            content = (self.source / name).read_bytes()
        else:
            with zipfile.ZipFile(self.source) as archive:
                content = archive.read('esin-tcn-heads/' + name)
        require(hashlib.sha256(content).hexdigest() == expected, f'Parameter mismatch for {name}')
        return content

    @classmethod
    def from_training(cls, folder, recipes, budgets, device='cpu'):
        result = cls.__new__(cls)
        result.source = Path(folder).resolve(strict=True)
        result.device = device
        result.scaler = core.read_scaler(result.source / 'scaler.npz')
        result.models = {}
        for recipe in recipes:
            for arm in ('A', 'B'):
                for budget in budgets:
                    for seed in SEEDS:
                        name = f'{arm}_{recipe}_b{budget}_s{seed}'
                        model = load_head(result.source / (name + '.npz'), recipe, device)
                        result.models[name] = (recipe, model)
        return result

    @torch.inference_mode()
    def predict(self, features):
        inputs = {recipe: model_input(features, self.scaler, recipe, self.device)
                  for recipe in {entry[0] for entry in self.models.values()}}
        return {name: core.pick_samples(head(inputs[recipe]).squeeze(-1))
                for name, (recipe, head) in self.models.items()}


def load_references(folder, device):
    from seisbench.models import PhaseNet

    folder = Path(folder)
    fingerprints = json.loads((ROOT / 'metadata/phasenet_sha256.json').read_text(encoding='utf-8'))
    for name, expected in fingerprints.items():
        require(core.sha256(folder / name) == expected, f'Incorrect file for PhaseNet v2: {name}')
    models = {}
    for variant in ('original', 'instance'):
        metadata = json.loads((folder / f'{variant}.json.v2').read_text(encoding='utf-8'))
        model = PhaseNet(**metadata['model_args'])
        model._weights_metadata = metadata
        model._parse_metadata()
        state = torch.load(folder / f'{variant}.pt.v2', map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        models[variant] = model.to(device).eval().requires_grad_(False)
    return models


@torch.inference_mode()
def phase_picks(waveforms, references, device):
    raw = torch.from_numpy(check_windows(waveforms)).to(device)
    result = {}
    for variant, model in references.items():
        order = ['ZNE'.index(channel) for channel in model.component_order]
        prepared = model.annotate_batch_pre(raw[:, order], {})
        if isinstance(prepared, tuple):
            prepared = prepared[0]
        scores = model(prepared)[:, list(model.labels).index('P')].cpu().numpy()
        require(scores.shape == (len(raw), 3001) and np.isfinite(scores).all(), 'Invalid PhaseNet output')
        result[f'PhaseNet_{variant}_dense'] = 7 + scores[:, 7:2994].argmax(axis=1)
        result[f'PhaseNet_{variant}_250'] = core.CENTRES[scores[:, core.CENTRES].argmax(axis=1)]
    return result
