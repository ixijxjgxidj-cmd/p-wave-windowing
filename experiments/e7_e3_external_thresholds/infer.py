from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

from assets import E7, PHASE, MODELS, COUNTS, detail, order, read, save, sha, prob_path
import phasenet_experiment as frozen
import torch

LEDGER = PHASE/'train/selections.json'
PACKAGE = read(LEDGER)
assert PACKAGE['status'] == 'ALL_SIX_SELECTIONS_SEALED' and PACKAGE['protocol'] == frozen.PROTOCOL
ENTRIES = {f"{row['arm']}_{row['seed']}":row for row in PACKAGE['selections']}
assert sorted(ENTRIES) == MODELS and len(PACKAGE['selections']) == 6
CORES = sorted(os.sched_getaffinity(0))
JOB = os.environ['SLURM_JOB_ID']


def load(model_id):
    entry = ENTRIES[model_id]
    asset = frozen.verify(entry['checkpoint'])
    assert asset == PHASE/'train'/entry['arm']/f"seed{entry['seed']}"/f"epoch-{entry['best_epoch']:03d}.pt"
    checkpoint = torch.load(asset, map_location='cpu', weights_only=True)
    assert checkpoint['context'] == entry['context'] and checkpoint['epoch'] == entry['best_epoch']
    model = frozen.new_model().to('cpu').eval()
    model.load_state_dict(checkpoint['model'],strict=True)
    return model


@torch.inference_mode()
def forward(model, waves):
    raw = torch.from_numpy(np.array(waves, dtype=np.float32, copy=True))
    probability = model(model.annotate_batch_pre(raw, {})).cpu().numpy()
    assert probability.shape == (len(raw),3,3001) and probability.dtype == np.float32
    assert np.isfinite(probability).all() and (probability>=0).all() and (probability<=1).all()
    np.testing.assert_allclose(probability.sum(1), 1, rtol=1e-5, atol=1e-5)
    return probability


def bind(rank):
    bound = CORES[rank*threads:(rank+1)*threads]
    assert len(bound) == threads
    os.sched_setaffinity(0,bound)
    frozen.configure('cpu',threads)
    assert torch.backends.cpu.get_cpu_capability() == 'AVX2'


def reference_data():
    cache = PHASE/'cache/cache.json'
    assert all(entry['context']['cache_sha256'] == sha(cache) for entry in ENTRIES.values())
    meta = read(cache)['artifacts']['A']
    rows = pd.read_parquet(frozen.verify(meta['rows']))
    assert frozen.order_sha(rows) == meta['order_sha256']
    cal = frozen.aligned_rows(PHASE/'detail','CRLBD_A',rows)
    br = frozen.aligned_rows(PHASE/'detail','BR')
    brpin = read(PHASE/'br/BR.json')
    assert brpin['channel_order']=='ZNE' and frozen.order_sha(br)==brpin['order_sha256']
    inputs = {}
    for panel, frame, path in [('CRLBD_A',cal,meta['waves']),('BR',br,brpin['waves'])]:
        starts = np.linspace(0,len(frame)//64-1,4,dtype=int)*64
        indices = np.concatenate([np.arange(start,start+64) for start in starts])
        slots = frame.cache_row.to_numpy()[indices] if panel=='CRLBD_A' else indices
        raw = np.load(frozen.verify(path),mmap_mode='r')
        inputs[panel] = (indices,raw[slots].copy(),frame.iloc[indices].window_id.to_numpy())
        raw._mmap.close()
    return inputs


def bridge(rank):
    bind(rank)
    model_id = MODELS[rank % 6]
    model = load(model_id)
    directory = PHASE/'eval'/model_id
    forward(model,inputs['BR'][1][:64])
    barrier.wait(timeout=300)
    start = time.monotonic()
    outputs = {panel:np.concatenate([forward(model,waves[low:low+64]) for low in range(0,256,64)])
               for panel, (_,waves,_) in inputs.items()}
    elapsed = time.monotonic()-start
    checks = []
    for panel,actual in outputs.items():
        indices,_,ids = inputs[panel]
        saved = np.load(directory/f'{panel}_probabilities.npy',mmap_mode='r')
        assert saved.shape == (COUNTS[panel],3,3001) and saved.dtype == np.float32
        diff = float(np.max(np.abs(actual-saved[indices])))
        table = pd.read_parquet(directory/f'{panel}_decoders.parquet').iloc[indices]
        np.testing.assert_array_equal(table.window_id,ids)
        decoded = frozen.decode(actual)
        mismatches = {key:int(np.count_nonzero(table[key].to_numpy()!=values)) for key,values in decoded.items()
                      if 'argmax' in key or key.endswith('_threshold')}
        checks.append(dict(panel=panel,model=model_id,n=256,batch_starts=indices[::64].tolist(),
                           max_abs_diff=diff,pick_mismatches=mismatches,passed=diff<1e-6 and not any(mismatches.values())))
    return dict(rank=rank,seconds=elapsed,checks=checks)


def benchmark():
    global threads, inputs, barrier
    inputs = reference_data()
    results = []
    for count,threads in [(1,32),(6,8),(12,4)]:
        barrier = mp.Barrier(count)
        with ProcessPoolExecutor(count,mp_context=mp.get_context('fork')) as pool:
            rows = list(pool.map(bridge,range(count)))
        passed = all(check['passed'] for row in rows for check in row['checks'])
        result = dict(workers=count,threads=threads,passed=passed,windows_per_second=512*count/max(row['seconds'] for row in rows),workers_detail=rows)
        print(result['windows_per_second'],count,threads,passed,flush=True)
        results.append(result)
        save(E7/f'benchmark_{JOB}.json',results)
    best = max((row for row in results if row['passed']), key=lambda row:row['windows_per_second'])
    if best['workers']==1:
        threads = 32
        barrier = mp.Barrier(1)
        with ProcessPoolExecutor(1,mp_context=mp.get_context('fork')) as pool:
            rows = list(pool.map(bridge_single,range(6)))
    else:
        rows = best['workers_detail'][:6]
    checks = [check for row in rows for check in row['checks']]
    assert all(row['passed'] for row in checks) and {row['model'] for row in checks}==set(MODELS)
    receipt = dict(status='PASS',job=JOB,ledger_sha256=sha(LEDGER),source=sha(__file__),original_source=sha(frozen.__file__),
                   selections={key:dict(best_epoch=entry['best_epoch'],checkpoint=entry['checkpoint']) for key,entry in ENTRIES.items()},
                   benchmark=[{key:val for key,val in row.items() if key!='workers_detail'} for row in results],
                   threads=best['threads'],workers=best['workers'],reference_checks=checks,
                   max_abs_diff=max(row['max_abs_diff'] for row in checks),pick_mismatches=0)
    save(E7/'out/E7_reference_consistency_check.json',receipt)
    print('PASS',receipt['max_abs_diff'],best['workers'],best['threads'])


def bridge_single(index):
    global MODELS
    MODELS = sorted(ENTRIES)[index:]+sorted(ENTRIES)[:index]
    return bridge(0)


def predict(rank):
    bind(rank)
    model = load(model_id)
    result = []
    for panel in ['CEED','PNSN']:
        values = np.load(E7/f'{panel}_raw.npy',mmap_mode='r')
        dest = np.load(prob_path(panel,model_id).with_suffix('.partial.npy'),mmap_mode='r+')
        batches = (len(values)+63)//64
        low = 64*(batches*rank//workers)
        high = min(len(values),64*(batches*(rank+1)//workers))
        start = time.monotonic()
        for offset in range(low,high,64):
            dest[offset:offset+64] = forward(model,values[offset:offset+64])[:,1,:]
            if rank==0 and (offset-low)%2048==0:
                print(model_id,panel,offset,high,round(time.monotonic()-start,2),flush=True)
        dest._mmap.close()
        values._mmap.close()
        result.append(dict(panel=panel,low=low,high=high,seconds=time.monotonic()-start))
    return result


def production():
    global model_id,threads,workers
    model_id = MODELS[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    ref = read(E7/'out/E7_reference_consistency_check.json')
    assert ref['status']=='PASS' and ref['ledger_sha256']==sha(LEDGER) and ref['source']==sha(__file__)
    threads,workers = ref['threads'],ref['workers']
    assert workers*threads<=len(CORES)
    files = {}
    for panel in ['CEED','PNSN']:
        source = read(E7/f'{panel}_input.json')
        assert source['status']=='PASS' and source['ordered_ids']==order(detail(panel))
        assert source['raw_sha256']==sha(E7/f'{panel}_raw.npy')
        path = prob_path(panel,model_id)
        assert not path.exists()
        data = np.lib.format.open_memmap(path.with_suffix('.partial.npy'),mode='w+',dtype='<f4',shape=(COUNTS[panel],3001))
        data._mmap.close()
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        parts = list(pool.map(predict,range(workers)))
    for number,panel in enumerate(['CEED','PNSN']):
        path = prob_path(panel,model_id)
        low = 0
        for part in parts:
            assert part[number]['low']==low and part[number]['panel']==panel
            low = part[number]['high']
        assert low == COUNTS[panel]
        path.with_suffix('.partial.npy').replace(path)
        files[panel] = dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),rows=low)
    save(E7/f'{model_id}.json',dict(job=JOB,model=model_id,status='PASS',files=files,parts=parts,source=sha(__file__)))
    print('PASS',model_id,flush=True)


if __name__ == '__main__':
    if sys.argv[1]=='benchmark':
        benchmark()
    else:
        production()
