from concurrent.futures import ProcessPoolExecutor
import hashlib
import os

import numpy as np
from assets import OLD, E7, DETAILS, detail, read, save, sha, order
import prepare_external as external


def ceed_member(name):
    import remote_extract_ca_v2 as original
    original.RAW = OLD / 'tcn/cpu/ceed/members'
    spec = config['waveforms']['members'][name]
    path = original.RAW/name
    if name.startswith('metadata/'):
        external.verify(path, spec)
        return dict(member=name, windows=0, parents=0, sha256=spec['sha256'])
    reader = original.CAReader({str(path):spec})
    subset = frame.loc[members == name].sort_values(['record_id','window_start'])
    assert len(subset)
    store = np.load(target, mmap_mode='r+')
    try:
        for row in subset.itertuples():
            store[row.Index] = reader.read(dict(parent_record_id=row.record_id,window_start=row.window_start))
        assert reader.verified == {name} and reader.window_reads == len(subset)
        assert reader.parent_reads == subset.record_id.nunique()
        result = dict(member=name, windows=len(subset), parents=reader.parent_reads, sha256=spec['sha256'], parity=reader.parity)
        print(result, flush=True)
        return result
    finally:
        if reader.pf is not None:
            reader.pf.close()
        store._mmap.close()


def pnsn(store):
    reader = external.PNSNReader(config['waveforms'], frame)
    np.testing.assert_array_equal(frame.pm_row_idx, reader.metadata.pm_row_idx)
    assert frame.pm_row_idx.is_unique and len(reader.shards) == 4
    checks = []
    low = 0
    for path in sorted((OLD/'external_run/PNSN').glob('shard_*/receipt.json')):
        ref = read(path)
        assert ref['status'] == 'PASS' and ref['start'] == low and ref['component_order'] == 'ZNE'
        assert ref['detail']['sha256'] == sha(DETAILS['PNSN']) and ref['source_code']['sha256'] == sha(external.__file__)
        high = ref['end']
        raw = reader.read(low, high)
        digest = hashlib.sha256(raw.tobytes()).hexdigest()
        assert digest == ref['ordered_raw_fp32_sha256']
        store[low:high] = raw
        checks.append(dict(start=low,end=high,raw_sha256=digest))
        low = high
    assert len(checks) == 24 and low == len(frame)
    return checks


if __name__ == '__main__':
    panel = ['CEED','PNSN'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
    config = read(OLD/('ceed_recovery/CEED_config.json' if panel == 'CEED' else 'src/PNSN_config.json'))
    external.verify(DETAILS[panel], config['detail'])
    frame = detail(panel).reset_index(drop=True)
    target = E7/f'{panel}_raw.partial.npy'
    store = np.lib.format.open_memmap(target, mode='w+', dtype='<f4', shape=(len(frame),3,3001))
    if panel == 'CEED':
        assert frame.window_start.dtype.kind in 'iu' and frame.window_start.between(0, 12288-3001).all()
        np.testing.assert_array_equal(frame.parent_start_ns+frame.window_start*10000000,frame.core_start_ns)
        members = frame.record_id.str.split('|',regex=False).str[3]
        assert len(config['waveforms']['members']) == 17
        with ProcessPoolExecutor(15) as pool:
            checks = list(pool.map(ceed_member, config['waveforms']['members']))
        assert sum(row['windows'] for row in checks) == len(frame)
        assert sum(row['parents'] for row in checks) == frame.record_id.nunique() == 71280
    else:
        assert frame.record_id.nunique() == 71508
        checks = pnsn(store)
    for start in range(0,len(store),1024):
        raw = store[start:start+1024]
        assert np.isfinite(raw).all() and (np.ptp(raw, axis=-1)>0).all()
    store.flush()
    store._mmap.close()
    path = E7/f'{panel}_raw.npy'
    target.replace(path)
    receipt = dict(panel=panel,status='PASS',windows=len(frame),records=frame.record_id.nunique(),detail=sha(DETAILS[panel]),
                   ordered_ids=order(frame),raw_sha256=sha(path),checks=checks,layout='ZNE fp32 3x3001 100 Hz',job=os.environ['SLURM_JOB_ID'])
    save(E7/f'{panel}_input.json',receipt)
    print(panel,receipt['raw_sha256'],flush=True)
