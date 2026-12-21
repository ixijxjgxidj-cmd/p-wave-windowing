import json
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[3]
OUT=PROJECT/'outputs/esin_v2_20261220/E8'
OLD=PROJECT/'outputs/esin_tier3_20261217'
DETAIL=PROJECT/'outputs/esin_data_20261214/detail'
SEEDS=[20261106,20261107,20261108]
NAMES=['full_orig','no_time_113','full_T4','no_time_T4']


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def independent(panel,historical):
    binding=read(OUT/'bindings.json')[panel]
    frame=pd.read_parquet(DETAIL/binding['filename'])
    times=frame.p_rel_ns.to_numpy()
    layers={}
    for name in NAMES[:2] if historical else NAMES:
        for arm in 'AB':
            for seed in SEEDS:
                if name=='full_orig':
                    values=frame[f'{arm}_C_b40_s{seed}'].to_numpy(dtype=np.int64)
                else:
                    folder=OLD if name=='no_time_113' else OUT
                    variant='C' if name=='full_T4' else 'C_no_time'
                    with np.load(folder/'predictions'/f'{variant}_{arm}_{seed}.npz',allow_pickle=False) as archive:
                        values=archive[panel].astype(np.int64)
                layers[f'{arm}_{name}_{seed}']=np.abs(values*10000000-times)/1000000000
    table=pd.DataFrame(layers)
    leading=times<3000000000
    late=times>=27000000000
    for scope,mask in [('all',np.ones(len(frame),dtype=bool)),('leading',leading),('interior',~(leading|late)),('trailing',late),('both_edges',leading|late)]:
        for global_weight in [False,True]:
            if not global_weight and not mask.any():
                continue
            raw=table.mul(mask,axis=0) if global_weight else table.loc[mask]
            levels=raw.groupby([frame.event_id,frame.record_id]).mean().groupby(level=0).mean().mean()
            for seed in SEEDS:
                values={}
                for name in NAMES[:2] if historical else NAMES:
                    first,second=[levels[f'{arm}_{name}_{seed}'] for arm in 'AB']
                    if global_weight:
                        values['K_'+name+'_s']=second-first
                    else:
                        values.update({'A_'+name+'_s':first,'B_'+name+'_s':second,'delta_'+name+'_s':second-first})
                if not historical and not global_weight:
                    values.update(H_s=values['delta_no_time_T4_s']-values['delta_full_T4_s'],H_113_s=values['delta_no_time_113_s']-values['delta_full_T4_s'],
                                  drift_A_s=values['A_full_T4_s']-values['A_full_orig_s'],drift_B_s=values['B_full_T4_s']-values['B_full_orig_s'])
                yield scope,seed,values


def audit(historical):
    dest=OUT/'historical_replay' if historical else OUT
    table=pd.read_csv(dest/('historical_estimates.csv' if historical else 'E8_same_platform_ablation.csv')).set_index(['panel','scope'])
    cis=pd.read_csv(dest/('historical_intervals.csv' if historical else 'E8_ablation_bootstrap.csv'))
    if not historical:
        seeds=pd.read_csv(dest/'E8_per_seed_interactions.csv').set_index(['panel','scope','seed'])
        assert len(seeds)==78 and seeds.index.is_unique
    checks=[]
    for panel in ('CRLBD_A','CRLBD_B','CEED','PNSN','BR'):
        grouped={}
        for scope,seed,values in independent(panel,historical):
            for field,value in values.items():
                if not historical:
                    checks.append(abs(seeds.loc[(panel,scope,seed),field]-value))
                grouped.setdefault((scope,field),[]).append(value)
        for (scope,field),values in grouped.items():
            checks.append(abs(table.loc[(panel,scope),field]-np.mean(values)))
        if not historical:
            whole=table.loc[(panel,'all')]
            checks.append(abs(whole.legacy_shift_s-whole.drift_delta_s-whole.H_s+whole.repeat_delta_s))
            edge=table.loc[(panel,'both_edges')]
            if edge.K_full_T4_s:
                assert abs(edge.reduction_pct-100*(1-edge.K_no_time_T4_s/edge.K_full_T4_s))<1e-9
            else:
                assert np.isnan(edge.reduction_pct)
    for row in cis.itertuples():
        assert row.draws==(5000 if row.panel.startswith('CRLBD') else 2000 if row.panel=='BR' else 10000)
        if row.interval_identified:
            assert np.isfinite([row.lower,row.upper]).all() and row.lower<=row.upper
        else:
            assert row.metric.startswith('reduction') and np.isnan(row.lower) and np.isnan(row.upper)
        if row.panel=='CRLBD_swap':
            expected=table.loc[('CRLBD_B','all'),row.metric]-table.loc[('CRLBD_A','all'),row.metric]
        else:
            expected=table.loc[(row.panel,row.scope),row.metric]
        if np.isnan(expected):
            assert np.isnan(row.estimate) and row.metric.startswith('reduction')
        else:
            checks.append(abs(row.estimate-expected))
    assert np.isfinite(checks).all() and max(checks)<1e-11
    result=dict(status='PASS',historical=historical,comparisons=len(checks),max_absolute_error=float(max(checks)),interval_rows=len(cis),script=digest(Path(__file__)))
    (dest/'independent_checks.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    audit('--historical' in sys.argv)
