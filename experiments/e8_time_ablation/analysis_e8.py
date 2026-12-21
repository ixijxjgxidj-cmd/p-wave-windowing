import os
for setting in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[setting]='1'
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
OUT = PROJECT/'outputs/esin_v2_20261220/E8'
OLD = PROJECT/'outputs/esin_tier3_20261217'
DETAIL = PROJECT/'outputs/esin_data_20261214/detail'
sys.path.insert(0,str(PROJECT/'outputs/esin_release_20261216/esin-windowing'))
from windowing import intervals, analysis

SEEDS = (20261106,20261107,20261108)
PANELS = ['CRLBD_A','CRLBD_B','CEED','PNSN','BR']
COUNTS = [7979,7979,141842,71508,11640]
MODELS = ['full_orig','no_time_113','full_T4','no_time_T4']
REGIONS = ['leading','interior','trailing']


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check_close(left,right):
    np.testing.assert_allclose(left,right,atol=1e-11,rtol=0)


def dataset(panel, historical):
    binding = read(OUT/'bindings.json')[panel]
    authority = read(OLD/'intervals/tcn01'/f'{panel}.json')
    path = DETAIL/binding['filename']
    assert sha(path)==binding['detail']==authority['bindings']['detail']
    assert sha(Path(intervals.__file__))==authority['release']
    frame = pd.read_parquet(path)
    assert frame.window_id.is_unique and len(frame)==COUNTS[PANELS.index(panel)]
    assert hashlib.sha256(json.dumps(frame.window_id.tolist(),separators=(',',':'),ensure_ascii=True).encode()).hexdigest()==binding['ordered_ids']
    labels = frame.p_rel_ns.to_numpy(dtype=np.int64)
    np.testing.assert_array_equal(labels,frame.reference_P_ns-frame.core_start_ns)
    np.testing.assert_allclose(analysis.hierarchical_weights(frame),frame.weight,rtol=0,atol=1e-14)
    losses = [analysis.losses(frame,'C',40)]
    for model,folder in [('C_no_time',OLD),('C',OUT),('C_no_time',OUT)]:
        if historical and folder==OUT:
            continue
        values = np.empty((len(frame),2,3))
        for column,arm in enumerate('AB'):
            for index,seed in enumerate(SEEDS):
                name = f'{model}_{arm}_{seed}'
                archive = folder/'predictions'/(name+'.npz')
                expected = authority['bindings']['inputs'][name] if folder==OLD else read(OUT/'prediction_manifest.json')['models'][name]
                assert sha(archive)==expected
                with np.load(archive,allow_pickle=False) as saved:
                    assert set(saved.files)==set(PANELS)
                    picks = saved[panel]
                    assert picks.shape==(len(frame),) and picks.dtype.kind in 'iu' and np.all((picks>=0)&(picks<=3000))
                    values[:,column,index] = np.abs(picks.astype(np.int64)*10000000-labels)/1e9
        losses.append(values)
    return frame,np.stack(losses,axis=1)


def contrasts(values):
    result = {}
    for index,model in enumerate(MODELS[:values.shape[-2]]):
        for arm,column in zip('AB',range(2)):
            result[arm+'_'+model+'_s']=values[...,index,column] if values.ndim>2 else float(values[index,column])
        result['delta_'+model+'_s']=values[...,index,1]-values[...,index,0]
    result['legacy_shift_s']=result['delta_no_time_113_s']-result['delta_full_orig_s']
    if values.shape[-2]==4:
        for arm in ('delta','A','B'):
            result['drift_'+arm+'_s']=result[arm+'_full_T4_s']-result[arm+'_full_orig_s']
            result['repeat_'+arm+'_s']=result[arm+'_no_time_T4_s']-result[arm+'_no_time_113_s']
        result['H_s']=result['delta_no_time_T4_s']-result['delta_full_T4_s']
        result['H_113_s']=result['delta_no_time_113_s']-result['delta_full_T4_s']
        check_close(result['legacy_shift_s'],result['H_s']+result['drift_delta_s']-result['repeat_delta_s'])
    return result


def draws(panel,frame,weights,values,scope='all'):
    if panel.startswith('CRLBD'):
        source=intervals.event_draws(frame,values)
    elif panel=='BR':
        source=intervals.brazil_draws(frame,weights,values,intervals.br_seed('fixed',scope))
    else:
        source=intervals.crossed_draws(None,panel,frame,values,scope)
    samples=np.vstack(list(source))
    assert len(samples)==(5000 if panel.startswith('CRLBD') else 2000 if panel=='BR' else 10000)
    assert np.isfinite(samples).all()
    return samples


def bounds(panel,scope,point,replicates):
    method='event-paired' if panel.startswith('CRLBD') else 'crossed Poisson, component x station' if panel=='CEED' else 'crossed Poisson, event x station'
    for level in ([97.5,95.] if panel.startswith('CRLBD') else [95.]):
        tails = [(100-level)/200,1-(100-level)/200]
        for metric,estimate in point.items():
            samples = replicates[metric]
            valid = bool(np.isfinite(samples).all())
            if metric.startswith('reduction'):
                reference = replicates['K_full_T4_s'] if 'legacy' not in metric else replicates['K_full_orig_s']
                lower,upper = np.quantile(reference,tails)
                valid = valid and (lower>0 or upper<0)
            low,high = np.quantile(samples,tails) if valid else (np.nan,np.nan)
            yield dict(panel=panel,scope=scope,metric=metric,estimate=estimate,level_pct=level,lower=low,upper=high,draws=len(samples),method=method,interval_identified=bool(valid),unit='%' if metric.endswith('_pct') else 's')


def contributions(scores,edges):
    result={'K_'+name+'_s':scores[...,index] for index,name in enumerate(MODELS[:scores.shape[-1]])}
    result['K_legacy_change_s']=scores[...,1]-scores[...,0]
    if scores.shape[-1]==4:
        result.update(K_H_s=scores[...,3]-scores[...,2],K_H_113_s=scores[...,1]-scores[...,2],K_drift_s=scores[...,2]-scores[...,0])
    if edges:
        def reduction(new,ref):
            return 100*(1-np.divide(new,ref,out=np.full_like(ref,np.nan),where=ref!=0))
        result['reduction_legacy_pct']=reduction(scores[...,1],scores[...,0])
        if scores.shape[-1]==4:
            result['reduction_pct']=reduction(scores[...,3],scores[...,2])
            result['reduction_113_pct']=reduction(scores[...,1],scores[...,2])
    return result


def evaluate(panel,historical):
    start=time.monotonic()
    frame,errors=dataset(panel,historical)
    weights=frame.weight.to_numpy()
    timestamps=frame.p_rel_ns.to_numpy()
    masks=np.stack([timestamps<3e9,(timestamps>=3e9)&(timestamps<27e9),timestamps>=27e9],axis=1)
    assert np.all(masks.sum(axis=1)==1)
    models=errors.shape[1]
    mean=errors.mean(axis=-1)
    differences=errors[:,:,1,:]-errors[:,:,0,:]
    basis=differences.mean(axis=-1)[:,:,None]*masks[:,None,:]
    joined=np.column_stack([mean.reshape(len(frame),-1),basis.reshape(len(frame),-1)])
    samples=draws(panel,frame,weights,joined)
    global_draws=samples[:,:2*models].reshape(-1,models,2)
    regional_draws=samples[:,2*models:].reshape(-1,models,3)
    check_close(regional_draws.sum(axis=-1),global_draws[:,:,1]-global_draws[:,:,0])
    intervals_out=[]
    rows=[]
    for scope,columns in [('all',[0,1,2]),('leading',[0]),('interior',[1]),('trailing',[2]),('both_edges',[0,2])]:
        mask=masks[:,columns].any(axis=1)
        subset=frame.loc[mask]
        within=analysis.hierarchical_weights(subset) if mask.any() else np.empty(0)
        by_seed=np.einsum('n,nmas->sma',within,errors[mask]) if mask.any() else np.full((3,models,2),np.nan)
        global_k=np.einsum('n,nms->sm',weights[mask],differences[mask])
        meta=dict(panel=panel,scope=scope,events=subset.event_id.nunique(),stations=subset.station_id.nunique(),records=subset.record_id.nunique(),windows=len(subset),weight_share=weights[mask].sum())
        for index,seed in enumerate([*SEEDS,'mean']):
            point=by_seed[index] if index<3 else by_seed.mean(axis=0)
            scores=global_k[index] if index<3 else global_k.mean(axis=0)
            row=dict(**meta,seed=seed,**contrasts(point),**contributions(scores,scope=='both_edges'))
            if scope=='all':
                check_close(scores,point[:,1]-point[:,0])
            rows.append(row)
        if scope=='all' or (panel in ('BR','CRLBD_B','CEED','PNSN') and scope in REGIONS):
            schedule_scope='all' if panel in ('CEED','PNSN') else scope
            replicates=global_draws if scope=='all' else draws(panel,subset,within,mean[mask].reshape(len(subset),-1),schedule_scope).reshape(-1,models,2)
            intervals_out.extend(bounds(panel,scope,contrasts(point),contrasts(replicates)))
        intervals_out.extend(bounds(panel,scope,contributions(scores,scope=='both_edges'),contributions(regional_draws[:,:,columns].sum(axis=2),scope=='both_edges')))
    print(panel,len(frame),len(samples),'draws',round(time.monotonic()-start,1),'s',flush=True)
    return rows,intervals_out,global_draws if panel.startswith('CRLBD') else None


def check_history(summary,ci):
    original=pd.read_csv(OLD/'audit/tcn01/estimates.csv')
    differences=[]
    for row in original.loc[original.variant.isin(['original_C','C_no_time'])].itertuples():
        model={'original_C':'full_orig','C_no_time':'no_time_113'}[row.variant]
        current=summary.loc[(row.dataset,row.scope)]
        for arm,reference in [('A',row.A_s),('B',row.B_s),('delta',row.B_minus_A_s)]:
            differences.append(abs(current[arm+'_'+model+'_s']-reference))
        interval=ci.loc[(row.dataset,row.scope,'delta_'+model+'_s',row.level_pct)]
        differences.extend([abs(interval.lower-row.lower_s),abs(interval.upper-row.upper_s)])
    for row in pd.read_csv(OLD/'audit/tcn01/contributions.csv').itertuples():
        if row.variant not in ('original_C','C_no_time'):
            continue
        metric='K_'+('full_orig' if row.variant=='original_C' else 'no_time_113')+'_s'
        interval=ci.loc[(row.dataset,row.scope,metric,row.level_pct)]
        differences.extend([abs(interval.estimate-row.K_s),abs(interval.lower-row.K_lower_s),abs(interval.upper-row.K_upper_s)])
    assert np.isfinite(differences).all() and max(differences)<1e-11, max(differences)
    return dict(checks=len(differences),max_abs_diff_s=max(differences))


def main(historical):
    dest=OUT/'historical_replay' if historical else OUT
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as executor:
        results=list(executor.map(evaluate,PANELS,[historical]*5))
    rows=[row for group in results for row in group[0]]
    cis=[row for group in results for row in group[1]]
    table=pd.DataFrame(rows)
    mean=table.loc[table.seed=='mean'].drop(columns='seed').set_index(['panel','scope'])
    seeds=table.loc[table.seed!='mean'].copy()
    orig,expanded=[pd.read_parquet(DETAIL/f'CRLBD_windows_{arm}.parquet') for arm in 'AB']
    for field in ['event_id','record_id','reference_P_ns','weight']:
        np.testing.assert_array_equal(orig[field],expanded[field])
    swap=contrasts(results[1][2]-results[0][2])
    metrics=[name for name in swap if name.startswith('delta_') or name in ('H_s','H_113_s','drift_delta_s','legacy_shift_s')]
    interaction={name:mean.loc[('CRLBD_B','all'),name]-mean.loc[('CRLBD_A','all'),name] for name in metrics}
    cis.extend(bounds('CRLBD_swap','expanded_minus_restricted',interaction,swap))
    all_ci=pd.DataFrame(cis).set_index(['panel','scope','metric','level_pct'])
    assert all_ci.index.is_unique
    proof=check_history(mean,all_ci)
    print('historical checks',proof,flush=True)
    proof.update(source=sha(Path(__file__)),intervals=sha(Path(intervals.__file__)),historical_only=historical)
    if not historical:
        swaps=[]
        for seed in SEEDS:
            group=seeds[(seeds.seed==seed)&(seeds.scope=='all')].set_index('panel')
            swaps.append(dict(panel='CRLBD_swap',scope='expanded_minus_restricted',seed=seed,**{name:group.loc['CRLBD_B',name]-group.loc['CRLBD_A',name] for name in metrics}))
        seeds=pd.concat([seeds,pd.DataFrame(swaps)],ignore_index=True)
        swap_names={**{'delta_'+model+'_s':'I_'+model+'_s' for model in MODELS},'H_s':'I_no_time_T4_minus_I_full_T4_s','H_113_s':'I_no_time_113_minus_I_full_T4_s'}
        for field,alias in swap_names.items():
            seeds.loc[seeds.panel.eq('CRLBD_swap'),alias]=seeds.loc[seeds.panel.eq('CRLBD_swap'),field]
        for metric in metrics:
            signs=seeds.groupby(['panel','scope'])[metric].transform(lambda scores:sum(scores>0) if scores.notna().all() else np.nan)
            seeds[metric+'_positive_seeds']=signs
            seeds[metric+'_negative_seeds']=seeds.groupby(['panel','scope'])[metric].transform(lambda scores:sum(scores<0) if scores.notna().all() else np.nan)
        seeds.to_csv(dest/'E8_per_seed_interactions.csv',index=False)
        for panel in PANELS:
            for field in ('reduction_pct','reduction_113_pct','reduction_legacy_pct'):
                mean.loc[(panel,'all'),'both_edges_'+field]=mean.loc[(panel,'both_edges'),field]
                identified=all_ci.loc[(panel,'both_edges',field,97.5 if panel.startswith('CRLBD') else 95.),'interval_identified']
                mean.loc[(panel,'all'),'both_edges_'+field+'_status']='identified' if identified else 'undefined' if panel=='CRLBD_A' else 'unstable denominator'
            for model in MODELS:
                mean.loc[(panel,'all'),'both_edges_K_'+model+'_s']=mean.loc[(panel,'both_edges'),'K_'+model+'_s']
        mean.loc[('CRLBD_swap','expanded_minus_restricted'),metrics]=list(interaction.values())
        for field,alias in swap_names.items():
            mean.loc[('CRLBD_swap','expanded_minus_restricted'),alias]=interaction[field]
        for field in ('H_s','delta_full_T4_s','delta_no_time_T4_s'):
            for sign in ('positive','negative'):
                column=field+'_'+sign+'_seeds'
                mean[column]=seeds.groupby(['panel','scope'])[column].first()
        mean.to_csv(dest/'E8_same_platform_ablation.csv')
        insert=[]
        for label,model in [('Full C, same T4','full_T4'),('C without time, same T4','no_time_T4')]:
            insert.append([label]+[f"{mean.loc[(panel,'all'),'delta_'+model+'_s']:+.3f}" for panel in PANELS])
        pd.DataFrame(insert,columns=['Comparison','CRLBD restricted','CRLBD expanded','CEED','PNSN','BR fixed']).to_csv(dest/'E8_Table4_new_rows.csv',index=False)
    else:
        mean.to_csv(dest/'historical_estimates.csv')
    all_ci.to_csv(dest/('historical_intervals.csv' if historical else 'E8_ablation_bootstrap.csv'))
    (dest/'statistics_checks.json').write_text(json.dumps(proof,indent=2))


if __name__=='__main__':
    main('--historical' in sys.argv)
