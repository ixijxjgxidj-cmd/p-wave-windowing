from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
GPU = sys.argv[1] == 'gpu'
TRIAL = sys.argv[1] == 'replay'
OLD = ROOT.parents[1] / 'JEPA_ESIN_T3_20261217'
LIVE = ROOT if GPU else OLD / 'tcn/live'
CPU = OLD / 'tcn/cpu'
INPUT = json.loads(Path('input_manifest.json').read_bytes())
DETAIL = OLD / 'tcn/jobs/uncertainty/detail'
BRIDGE = ['CRLBD_A','CRLBD_B','BR']
COUNTS = dict(CRLBD_A=7979,CRLBD_B=7979,BR=11640,CEED=141842,PNSN=71508)
SIZES = {'C':46,'C_no_time':41}
if GPU:
    from gpu import initialize
    engine, frame = initialize()
    from train import frozen, torch, np, pd
    OUTPUT = ROOT / 'gpu_predictions'
else:
    sys.path.insert(0,str(OLD/'domain_cpu'))
    import domain as engine
    from domain import frozen, torch, np, pd
    engine.configure()
    engine.SIZES['C'] = 46
    frame = pd.read_csv(LIVE/'frame.csv.gz')
    OUTPUT = ROOT / ('replay' if TRIAL else 'cpu_results') / os.environ['SLURM_JOB_ID']


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False))


def verify(path, expected):
    assert frozen.sha256(path)==expected, path


def order(data):
    return hashlib.sha256(json.dumps(data.window_id.tolist(),separators=(',',':'),ensure_ascii=True).encode()).hexdigest()


def load_models():
    models = {}
    for variant in (['C_no_time'] if TRIAL else SIZES):
        width = SIZES[variant]
        mean, std = engine.scaling(variant) if GPU else engine.scale(variant, LIVE/'scaler.npz')
        for arm in 'AB':
            for seed in frozen.SEEDS:
                name = f'{variant}_{arm}_{seed}'
                folder = (LIVE if TRIAL else ROOT)/'science'/name
                selection = read(folder/'selection.json')
                scores = [row['select_event_equal_mae_s'] for row in read(folder/'history.json')]
                assert len(scores)==40 and selection['best_epoch']==int(np.argmin(scores))+1 and min(scores)==selection['best']
                assert selection['context']['selection']=='restricted_dev_select'
                export = folder/'selected.npz'
                verify(export,selection['export']['sha256'])
                path = folder / f"epoch-{selection['best_epoch']:03d}.pt"
                verify(path,selection['checkpoint']['sha256'])
                model = engine.Readout(width)
                with np.load(export,allow_pickle=False) as weights:
                    model.load_state_dict({key:torch.from_numpy(weights[key]) for key in weights.files}, strict=True)
                if GPU:
                    payload = frozen.load_checkpoint(path)
                    engine.compare_state(payload['head_state_dict'],model.state_dict())
                    model.cuda()
                assert sum(param.numel() for param in model.parameters())==26369+(width-46)*32
                models[name] = model.eval().requires_grad_(False),variant,mean,std,selection['export']['sha256']
    return models


def audit(panel):
    arm = panel[-1]
    records = frame.loc[frame.role.eq('dev_audit')]
    if not GPU:
        detail = pd.read_parquet(DETAIL/f'CRLBD_windows_{arm}.parquet')
        for field in ('record_id','event_id'):
            np.testing.assert_array_equal(detail[field],records[field])
        np.testing.assert_array_equal(detail.p_rel_ns,records[arm+'_p_sample']*10000000)
    indices = records.feature_row.to_numpy()
    assert len(indices)==7979 and records.event_id.nunique()==696
    values = np.empty((len(indices),250,46),dtype='<f2')
    filled = np.zeros(len(indices),dtype=bool)
    for number in range(110):
        folder = f'cache/{number:03d}'
        seal = read(LIVE/folder/'AB.json')
        mask = (indices>=seal['start']) & (indices<seal['end'])
        if mask.any():
            filename = arm+'_C.npy'
            path = (ROOT if GPU else CPU)/folder/filename
            verify(path,seal['files'][filename])
            values[mask] = np.load(path,allow_pickle=False)[indices[mask]-seal['start']]
            assert not filled[mask].any()
            filled[mask]=True
    assert filled.all()
    return values


def external(panel):
    if GPU:
        assert panel=='BR'
        verify(ROOT/'BR.npy',INPUT['BR']['files']['BR.npy'])
        return np.load(ROOT/'BR.npy',mmap_mode='r',allow_pickle=False)
    detail, arrays, _ = engine.cache(panel,hash_arrays=False)
    folder = OLD / 'external_run' / panel / 'full'
    digest = read(folder/'receipt.json')['features']['C']['sha256']
    verify(folder/'C.npy',digest)
    if panel == 'BR':
        assert digest==INPUT['BR']['files']['BR.npy']
    assert order(detail)==bindings[panel]['ordered_ids']
    return arrays[0]


def ceed():
    base = CPU/'ceed/features'
    complete = read(base/'complete.json')
    assert complete['C_exact_T4_shards']==139 and complete['actual_exit']==0
    assert complete['ordered_window_ids_sha256']==bindings['CEED']['ordered_ids']
    data = pd.read_parquet(DETAIL/'CEED_windows.parquet')
    start = 0
    for number, entry in enumerate(complete['shards']):
        folder = base/'shards'/f'{number:03d}'
        verify(folder/'seal.json',entry['seal']['sha256'])
        meta = read(folder/'seal.json')
        original = read(LIVE/'ceed_cache'/f'{number:03d}'/'seal.json')
        end = meta['high']
        assert start==meta['low']==original['low'] and end==original['high']
        assert order(data.iloc[start:end])==original['order']==meta['order']
        assert meta['features']['C']['sha256']==original['sha256']['C']
        verify(folder/'C.npy',original['sha256']['C'])
        yield start,np.load(folder/'C.npy',allow_pickle=False)
        start = end
    assert start==141842


@torch.inference_mode()
def predict(item, raw, witness):
    model,variant,mean,std,_ = item
    keep = raw if variant=='C' else raw[:,:,engine.KEEP]
    device = 'cuda' if GPU else 'cpu'
    mean = torch.from_numpy(mean).to(device)
    std = torch.from_numpy(std).to(device)
    logits = []
    for low in range(0,len(keep),64):
        batch = torch.from_numpy(np.array(keep[low:low+64],order='C',copy=True)).to(device).float()
        logits.append(model((batch-mean)/std).squeeze(-1))
    values = torch.cat(logits)
    picks = frozen.pick_samples(values).astype('<i2')
    return picks,values.cpu().numpy() if witness else None


def panel_score(panel, models, workers, arrays):
    count = COUNTS[panel]
    result = {name:np.full(count,-1,dtype='<i2') for name in models}
    loop = ceed() if panel=='CEED' else [(0,arrays)]
    indices = np.linspace(0,count-1,512,dtype=np.int64)
    checked = {}
    if panel in BRIDGE:
        checked['input_sha256'] = frozen.array_sha(arrays[indices])
        for name,model in models.items():
            picks, logits = predict(model,arrays[indices],True)
            if GPU:
                np.save(OUTPUT/f'{panel}_{name}.npy',logits,allow_pickle=False)
            elif not TRIAL:
                ref = np.load(ROOT/'gpu_predictions'/f'{panel}_{name}.npy',allow_pickle=False)
                assert ref.shape==logits.shape==(512,250) and np.isfinite(ref).all()
                diff = float(np.max(np.abs(logits-ref)))
                flips = int(np.count_nonzero(logits.argmax(1)!=ref.argmax(1)))
                checked[name] = dict(max_abs_logit_diff=diff,pick_flips=flips,pass_gate=flips==0 or diff<1e-4)
                assert checked[name]['pass_gate'],(name,panel,checked[name])
    cursor = 0
    for start, raw in loop:
        assert raw.dtype == np.float16 and raw.shape[1:]==(250,46) and start==cursor
        for low in range(0,len(raw),1024):
            batch = raw[low:low+1024]
            futures = {name:workers.submit(predict,item,batch,False) for name,item in models.items()}
            for name, future in futures.items():
                result[name][cursor:cursor+len(batch)] = future.result()[0]
            cursor += len(batch)
    assert cursor==count
    for name, picks in result.items():
        assert np.isin(picks,frozen.CENTRES).all()
        if panel in BRIDGE and not GPU and not TRIAL:
            with np.load(ROOT/'gpu_predictions'/f'{panel}.npz',allow_pickle=False) as saved:
                ref = saved[name]
            assert ref.shape == picks.shape and np.isin(ref,frozen.CENTRES).all()
            checked[name]['all_window_flips'] = int(np.count_nonzero(picks!=ref))
            checked[name]['flipped_indices'] = np.flatnonzero(picks!=ref).tolist()
        if TRIAL:
            with np.load(OLD/'tcn/jobs/uncertainty/predictions'/(name+'.npz'),allow_pickle=False) as saved:
                checked[name] = dict(replay_flips=int(np.count_nonzero(picks!=saved[panel])))
    np.savez_compressed(OUTPUT/f'{panel}.npz',**result)
    return checked


def main():
    global bindings
    bindings = read(ROOT/'bindings.json')
    OUTPUT.mkdir(parents=True,exist_ok=False)
    verify(LIVE/'frame.csv.gz',INPUT['base']['files']['frame.csv.gz'])
    verify(LIVE/'scaler.npz',INPUT['base']['files']['scaler.npz'])
    models = load_models()
    panels = BRIDGE if GPU else list(COUNTS)
    report = dict(device='T4' if GPU else 'hpc',runtime=frozen.runtime(),batch=64,trial=TRIAL,
                  job=os.environ.get('SLURM_JOB_ID'),exports={name:item[-1] for name,item in models.items()},
                  script=frozen.sha256(__file__),panels={})
    if not GPU and not TRIAL:
        reference = read(ROOT/'gpu_predictions/receipt.json')
        assert reference['exports']==report['exports'] and reference['script']==report['script']
    with ThreadPoolExecutor(1 if GPU else min(len(models),int(os.environ['SLURM_CPUS_PER_TASK']))) as workers:
        for panel in panels:
            start = time.monotonic()
            if not GPU:
                path = DETAIL/bindings[panel]['filename']
                verify(path,bindings[panel]['detail'])
                assert order(pd.read_parquet(path,columns=['window_id'])) == bindings[panel]['ordered_ids']
            arrays = audit(panel) if panel.startswith('CRLBD') else None if panel=='CEED' else external(panel)
            checks = panel_score(panel,models,workers,arrays)
            if panel in BRIDGE and not GPU and not TRIAL:
                assert checks['input_sha256']==reference['panels'][panel]['checks']['input_sha256']
            report['panels'][panel] = dict(checks=checks,windows=COUNTS[panel],binding=bindings[panel],
                   seconds=time.monotonic()-start,sha256=frozen.sha256(OUTPUT/f'{panel}.npz'))
            print(panel,COUNTS[panel],round(time.monotonic()-start,1),flush=True)
            save(OUTPUT/'progress.json',report)
            del arrays
    report['status']='COMPLETE'
    save(OUTPUT/'receipt.json',report)


if __name__=='__main__':
    main()
