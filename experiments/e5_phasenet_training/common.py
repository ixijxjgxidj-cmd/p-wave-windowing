import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import phasenet_experiment as frozen

ROOT = Path(__file__).resolve().parent
PHASE = Path(frozen.__file__).parent
CACHE = PHASE / 'cache/cache.json'
PACK = ROOT / 'parent_cache'
SEEDS = frozen.SEEDS
NTRAIN = frozen.COUNTS['train']
JOB = os.environ['SLURM_JOB_ID']
THREADS = int(os.environ['SLURM_CPUS_PER_TASK'])
load = lambda path: json.loads(path.read_bytes())
save = frozen.write_json
spec = frozen.spec
verify = frozen.verify
sha = frozen.sha
STATIC = load(PHASE / 'train/selections.json')
assert STATIC['protocol'] == frozen.PROTOCOL and len(STATIC['selections']) == 6
assert all(item['context']['source_sha256'] == sha(frozen.__file__) and item['context']['cache_sha256'] == sha(CACHE) for item in STATIC['selections'])


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def checkpoint(folder, epoch):
    path = folder / f'epoch-{epoch:03d}.pt'
    seal = load(path.with_suffix('.pt.seal.json'))
    assert verify(seal) == path
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['epoch'] == epoch and state['context']['protocol'] == frozen.PROTOCOL
    return state


def state_hash(state):
    result = hashlib.sha256()
    for name, tensor in state.items():
        result.update(name.encode())
        result.update(tensor.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def trainpath(regime, arm, seed):
    return (PHASE if regime == 'Static' else ROOT) / 'train' / arm / f'seed{seed}'
