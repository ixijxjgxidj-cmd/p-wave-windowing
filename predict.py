"""Run the frozen readouts and optional PhaseNet references on 30-second windows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from windowing import core, require
from windowing.models import Extractor, Heads, load_references, phase_picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('windows', type=Path, help='NumPy .npy file in (N, 3, 3001) or (3, 3001) ZNE order')
    parameters = parser.add_mutually_exclusive_group(required=True)
    parameters.add_argument('--heads', type=Path, help='esin-tcn-heads.zip or the unzipped directory')
    parameters.add_argument('--trained', type=Path, help='Output directory from a new train.py fit run')
    parser.add_argument('--inputs', choices=['C', 'Z', 'CZ'], nargs='+', default=['C'])
    parser.add_argument('--budgets', choices=[20, 40], type=int, nargs='+', default=[40])
    parser.add_argument('--seislm', type=Path, help='Local directory for the pinned encoder')
    parser.add_argument('--phasenet', type=Path, help='Local directory containing both v2 references')
    parser.add_argument('--out', type=Path, default=Path('results/predictions.csv'))
    options = parser.parse_args()
    core.configure()
    windows = np.load(options.windows, mmap_mode='r', allow_pickle=False)
    if windows.ndim == 2:
        windows = windows[None, ...]
    require(len(windows) > 0, 'No windows supplied')
    extractor = Extractor(options.inputs, options.seislm)
    if options.trained:
        heads = Heads.from_training(options.trained, options.inputs, options.budgets)
    else:
        heads = Heads(options.heads, options.inputs, options.budgets)
    references = load_references(options.phasenet, 'cpu') if options.phasenet else {}
    rows = []
    for start in range(0, len(windows), 16):
        batch = np.array(windows[start:start + 16], dtype=np.float32, copy=True)
        result = heads.predict(extractor(batch))
        if references:
            result.update(phase_picks(batch, references, 'cpu'))
        rows.append(pd.DataFrame(result))
    options.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(options.out, index_label='window_index', lineterminator='\n')
    print(f'Saved sample indices for {len(windows)} windows to {options.out}')


if __name__ == '__main__':
    main()
