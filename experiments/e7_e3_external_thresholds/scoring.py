import ctypes
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from assets import E7, E3, JOINT, OLD, DETAILS, MODELS, SEEDS, read, save, sha, detail, order
from windowing import analysis, intervals, BINS

GRID = np.array([5,10,15,20,25,30,35,40,45,50,60,70,80,90])/100
REGIONS = ('leading','interior','trailing')
SCOPES = ('all',)+REGIONS
RESULTS = OLD/'src/results'
THREADS = int(os.environ['SLURM_CPUS_PER_TASK'])
KERNEL = ctypes.CDLL(str(E7/'statistics_kernel.so')).evaluate
KERNEL.argtypes = [ctypes.c_int]*5+[ctypes.c_void_p]*6
KERNEL.restype = None
BLOCK = 192


def draw_batches(panel, frame, scope, weights):
    event, events = pd.factorize(frame.event_id,sort=True)
    site, sites = pd.factorize(frame.station_id,sort=True)
    if panel.startswith('CRLBD'):
        assert frame.record_id.is_unique
        rng = np.random.default_rng(2026120601)
        for start in range(0,5000,BLOCK):
            selected = rng.integers(0,len(events),size=(min(BLOCK,5000-start),len(events)),dtype=np.int64)
            counts = np.stack([np.bincount(row,minlength=len(events)) for row in selected])
            yield counts[:,event]*weights
        return
    if panel=='BR':
        rng = np.random.default_rng(intervals.br_seed('fixed',scope))
        event_mass = rng.poisson(1.,(2000,len(events)))
        site_mass = rng.poisson(1.,(2000,len(sites)))
        for start in range(0,2000,BLOCK):
            selected = slice(start,start+BLOCK)
            mass = weights*event_mass[selected,event]*site_mass[selected,site]
            yield mass[mass.sum(axis=1)>0]
        return
    retained = ~frame.record_id.duplicated().to_numpy()
    assert (frame.groupby('record_id',sort=False)[['event_id','station_id']].nunique()==1).all().all()
    cells = csr_matrix((np.ones(retained.sum()),(event[retained],site[retained])),shape=(len(events),len(sites)))
    multiplicity = frame.groupby('record_id',sort=False).window_id.transform('size').to_numpy()
    if panel=='CEED':
        intervals.ROOT=E7
        for name in ('ceed_component.csv','ceed_station.csv','ceed_frame.json'):
            assert sha(E7/'metadata'/name)==sha(JOINT/name)
        generator = intervals.california_multipliers
    else:
        generator = intervals.northwest_multipliers
    schedule = {'leading':BINS[0],'interior':'all','trailing':BINS[-1]}.get(scope,scope)
    pieces = []
    for event_mass,site_mass in generator(events,sites,schedule):
        denominator = cells @ site_mass
        scaled = np.divide(event_mass,denominator,out=np.zeros_like(denominator),where=denominator>0)
        mass = scaled[event]*site_mass[site]/multiplicity[:,None]
        pieces.append(mass.T.copy())
        if sum(map(len,pieces))>=BLOCK:
            yield np.concatenate(pieces)
            pieces.clear()
    if pieces:
        yield np.concatenate(pieces)


def arrays(table,mode):
    suffix = '7_2993' if mode=='restricted' else '0_3000'
    picks = np.stack([table[f'{model}_pred_sample_{suffix}'].to_numpy(np.int64) for model in MODELS])
    errors = np.abs(picks*10000000-table.p_rel_ns.to_numpy(np.int64))
    ranks = np.zeros_like(errors,dtype=np.int32)
    if mode=='threshold':
        peaks = np.stack([table[f'{model}_peak_prob_{suffix}'].to_numpy(np.float32) for model in MODELS])
        ranks[:] = np.searchsorted(GRID.astype(np.float32),peaks,side='right')-1
    indices = np.argsort(errors,axis=1,kind='stable').astype(np.int32)
    regions = np.searchsorted([3000000000,27000000000],table.p_rel_ns,side='right').astype(np.int32)
    return (errors,ranks,indices,regions)


def evaluate(weights,inputs,levels):
    result = np.empty((len(weights),6,levels,12),dtype='float64')
    data = [weights,*inputs,result]
    assert all(item.flags.c_contiguous for item in data)
    assert [item.dtype for item in data]==[np.float64,np.int64,np.int32,np.int32,np.int32,np.float64]
    KERNEL(THREADS,len(weights),weights.shape[1],6,levels,*[item.ctypes.data for item in data])
    return result


def ratio(num,den):
    return np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0)


def fields(raw,mode,scope):
    if mode=='threshold':
        detection = raw[...,0]
        return dict(detection_rate=detection,success_100ms=raw[...,1],success_500ms=raw[...,2],success_1000ms=raw[...,3],
                    conditional_hit_500ms=ratio(raw[...,2],detection),conditional_MAE_s=ratio(raw[...,4],detection),
                    conditional_MedAE_s=raw[...,9],conditional_Q95_s=raw[...,10])
    values = dict(MAE_s=raw[...,4],MedAE_s=raw[...,9],Q95_s=raw[...,10],Q99_s=raw[...,11],
                  hit_500ms=raw[...,2],gross_gt5s=raw[...,5])
    if scope=='all':
        for index,region in enumerate(REGIONS):
            values[f'K_{region}_s']=raw[...,6+index]
        np.testing.assert_allclose(raw[...,6:9].sum(axis=-1),raw[...,4],rtol=0,atol=2e-11)
    return values


def summarize(raw,mode,scope,panel,table,do_boot):
    metrics = fields(raw,mode,scope)
    pooled = {key:values.reshape(len(raw),2,3,-1).mean(axis=2) for key,values in metrics.items()}
    if mode=='threshold':
        pooled['conditional_hit_500ms_seed_mean'] = pooled['conditional_hit_500ms']
        pooled['conditional_hit_500ms'] = ratio(pooled['success_500ms'],pooled['detection_rate'])
        pooled['conditional_MAE_pooled_s'] = ratio(raw[...,4].reshape(len(raw),2,3,-1).mean(axis=2),pooled['detection_rate'])
    width = 97.5 if panel.startswith('CRLBD') else 95.
    probs = [(100-width)/200,1-(100-width)/200]
    rows,means,interval_rows = [],[],[]
    thresholds = GRID if mode=='threshold' else [None]
    for level,tau in enumerate(thresholds):
        common = dict(panel=panel,scope=scope,decoder=mode,tau=tau,windows=len(table))
        for index,model in enumerate(MODELS):
            record = dict(common,seed=SEEDS[index%3],arm=model[0])
            if mode=='threshold':
                record['detected_windows']=int((table[f'{model}_peak_prob_0_3000']>=np.float32(tau)).sum())
            rows.append(dict(record,**{key:values[0,index,level] for key,values in metrics.items()}))
        for seed in range(3):
            rows.append(dict(common,seed=SEEDS[seed],arm='B-A',**{key:values[0,seed+3,level]-values[0,seed,level] for key,values in metrics.items()}))
        mean = dict(common)
        for key,values in pooled.items():
            arm_a,arm_b = values[:,:,level].T
            diff = arm_b-arm_a
            mean.update({f'A_{key}':arm_a[0],f'B_{key}':arm_b[0],f'delta_{key}':diff[0]})
            if not do_boot:
                continue
            for seed,first,second in [('mean3',arm_a,arm_b)]+([(str(seed),metrics[key][:,idx,level],metrics[key][:,idx+3,level])
                    for idx,seed in enumerate(SEEDS)] if key in metrics else []):
                delta = second-first
                valid = np.isfinite(delta[1:])
                samples = np.stack((first[1:],second[1:],delta[1:]),axis=1)[valid]
                limits = np.quantile(samples,probs,axis=0,method='linear') if len(samples) else np.full((2,3),np.nan)
                interval_rows.append(dict(common,seed=seed,metric=key,A=first[0],B=second[0],delta=delta[0],
                    A_lower=limits[0,0],A_upper=limits[1,0],B_lower=limits[0,1],B_upper=limits[1,1],
                    lower=limits[0,2],upper=limits[1,2],level_pct=width,draws=len(delta)-1,valid_draws=len(samples)))
        means.append(mean)
    return rows,means,interval_rows


def score_scope(panel,scope,frame,table,modes,bootstrap):
    subset = analysis.subset(frame,scope)
    selected = table.loc[subset.index]
    weights = analysis.hierarchical_weights(subset)
    inputs = {mode:arrays(selected,mode) for mode in modes}
    blocks = {mode:[] for mode in modes}
    original = analysis.losses(subset,'C',40).mean(axis=2) if scope=='all' and panel in ('PNSN','CEED') else None
    baseline = []
    def run(mass):
        mass = np.ascontiguousarray(mass,dtype=np.float64)
        assert (mass.sum(axis=1)>0).all()
        mass /= mass.sum(axis=1,keepdims=True)
        for mode in modes:
            blocks[mode].append(evaluate(mass,inputs[mode],len(GRID) if mode=='threshold' else 1))
        if original is not None:
            baseline.append(mass @ original)
    run(weights[None,:].copy())
    if bootstrap:
        for index,batch in enumerate(draw_batches(panel,subset,scope,weights)):
            run(batch)
            if index%10==0:
                print(panel,scope,index,round(time.monotonic()-started,1),flush=True)
    if baseline and bootstrap:
        ref = pd.read_csv(RESULTS/f'intervals/tcn01/{panel}.csv').query('variant=="original_C" and scope=="all"').iloc[0]
        values = np.concatenate(baseline)
        np.testing.assert_allclose(values[0],[ref.A_s,ref.B_s],atol=1e-11,rtol=0)
        np.testing.assert_allclose(np.quantile(values[1:,1]-values[1:,0],[.025,.975]),[ref.lower_s,ref.upper_s],atol=1e-11,rtol=0)
    output = [[],[],[]]
    for mode,parts in blocks.items():
        result = np.concatenate(parts)
        if bootstrap:
            assert len(result)-1=={'CEED':10000,'PNSN':10000,'BR':2000}.get(panel,5000)
        for target,rows in zip(output,summarize(result,mode,scope,panel,selected,bootstrap),strict=True):
            target.extend(rows)
    return output


def run_panel(panel):
    global started
    started = time.monotonic()
    replay = read(E7/f'{panel}_replay.json')
    assert replay['status']=='PASS' and replay['prediction_sha256']==sha(replay['prediction_path'])
    table = pd.read_parquet(replay['prediction_path']).reset_index(drop=True)
    frame = detail(panel).reset_index(drop=True)
    assert replay['order']==order(table)==order(frame)
    external = panel in ('PNSN','CEED')
    destination = E7 if stage=='E7' else E3
    scopes = list(SCOPES) if (external and stage=='E7') or panel in ('CRLBD_B','BR') else ['all']
    if external and stage=='E7':
        scopes += list(BINS[1:-1])
    output = [[],[],[]]
    for scope in scopes:
        modes = ['threshold'] if stage=='E3' else ['restricted','full']
        rows = score_scope(panel,scope,frame,table,modes,True)
        for target,piece in zip(output,rows,strict=True):
            target.extend(piece)
    for name,records in zip(['per_seed','summary','bootstrap'],output,strict=True):
        values = pd.DataFrame(records)
        if external and stage=='E7':
            values = pd.concat([values,values[values.scope=='leading'].assign(scope=BINS[0]),values[values.scope=='trailing'].assign(scope=BINS[-1])],ignore_index=True)
        values.to_csv(destination/f'{panel}_{name}.csv',index=False)
    print('PASS',panel,stage,round(time.monotonic()-started,2),flush=True)


if __name__=='__main__':
    import sys
    stage = sys.argv[1]
    assert stage in ('E7','E3')
    job_part = int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ['SLURM_ARRAY_TASK_ID'])
    for panel in [['CRLBD_A','CRLBD_B','BR'],['CEED'],['PNSN'],['CEED','PNSN']][job_part]:
        if stage=='E7' and not (E7/f'{panel}_replay.json').exists():
            from replay import decode
            decode(panel)
        run_panel(panel)
