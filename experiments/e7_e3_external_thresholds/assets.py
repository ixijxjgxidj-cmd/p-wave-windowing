import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HOME = Path('<HPC_PROJECTS_ROOT>')
OLD = HOME / 'JEPA_ESIN_T3_20261217'
PHASE = OLD / 'phase_run'
JOINT = HOME / 'JEPA_esin_joint_20261217/inputs'
ROOT = HOME / 'JEPA_ESIN_V2_20261220'
E7, E3 = ROOT / 'E7', ROOT / 'E3'
SEEDS = (20261106, 20261107, 20261108)
MODELS = [f'{arm}_{seed}' for arm in 'AB' for seed in SEEDS]
DETAILS = {'CRLBD_A': PHASE/'detail/CRLBD_windows_A.parquet', 'CRLBD_B': PHASE/'detail/CRLBD_windows_B.parquet',
           'CEED': OLD/'ceed_compute/CEED_windows.parquet', 'PNSN': JOINT/'PNSN_windows.parquet', 'BR': PHASE/'detail/BR_windows.parquet'}
COUNTS = dict(CRLBD_A=7979, CRLBD_B=7979, CEED=141842, PNSN=71508, BR=11640)
sys.path[:0] = [str(PHASE), str(PHASE/'vendor'), str(OLD/'src'), str(OLD/'ceed_compute')]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path = Path(path)
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def detail(panel):
    frame = pd.read_parquet(DETAILS[panel])
    assert len(frame) == COUNTS[panel] and frame.window_id.is_unique
    assert frame[['window_id','event_id','record_id','station_id']].notna().all().all()
    assert frame.p_rel_ns.dtype.kind in 'iu' and frame.p_rel_ns.between(70000000,29930000000).all()
    np.testing.assert_array_equal(frame.reference_P_ns-frame.core_start_ns, frame.p_rel_ns)
    np.testing.assert_allclose(frame.p_rel_s, frame.p_rel_ns/1e9, atol=1e-12, rtol=0)
    return frame


def order(frame):
    return hashlib.sha256(('\n'.join(frame.window_id.astype(str))+'\n').encode()).hexdigest()


def prob_path(panel, model):
    return E7 / 'probs' / f'{panel}_{model}_P_prob.npy'
