import os
from pathlib import Path
import numpy as np
import pandas as pd

from assets import E7,E3,DETAILS,SEEDS,MODELS,OLD,JOINT,read,save,sha

FROZEN = OLD/'src/results'
EXTERNAL = ['CEED','PNSN']
KEYS = ('per_seed','summary','bootstrap')
METRICS = {'weighted_detection_rate':'detection_rate','success_100ms':'success_100ms',
           'success_500ms':'success_500ms','success_1000ms':'success_1000ms','detected_only_MAE_s':'conditional_MAE_s'}
LABELS = {'CRLBD_A':'CRLBD_restricted','CRLBD_B':'CRLBD_expanded','CEED':'CEED','PNSN':'PNSN','BR':'BR'}
TOL = 1e-10


def tables(base):
    return [pd.concat([pd.read_csv(base/f'{panel}_{key}.csv',float_precision='round_trip') for panel in DETAILS],ignore_index=True) for key in KEYS]


def close(actual,original):
    np.testing.assert_allclose(actual,original,atol=TOL,rtol=0)
    return float(np.abs(np.array(actual)-np.array(original)).max())


def compare(points,summary,boot,threshold):
    raw = pd.read_csv(FROZEN/'phase_check01/by_seed.csv')
    pooled = pd.read_csv(FROZEN/'phase_check01/pooled.csv')
    errors = []
    for original,actual,mode in [(raw,points,'seed'),(pooled,summary,'mean3')]:
        for row in original.itertuples():
            if (row.decoder=='threshold')!=threshold or (row.dataset=='CRLBD_A' and row.scope!='all'):
                continue
            match = actual[(actual.panel==row.dataset)&(actual.scope==row.scope)&(actual.decoder==row.decoder)]
            prefix = row.arm+'_'
            if mode=='seed':
                match = match[(match.seed==row.seed)&(match.arm==row.arm)]
                prefix = ''
            assert len(match)==1
            match = match.iloc[0]
            pairs = METRICS if threshold else {'MAE_s':'MAE_s','success_500ms':'hit_500ms'}
            for old,new in pairs.items():
                errors.append(close(match[prefix+new],getattr(row,old)))
            if mode=='seed' and threshold:
                assert row.detected==match.detected_windows
    intervals = []
    if threshold:
        for row in pd.read_csv(FROZEN/'intervals/threshold01/threshold_intervals.csv').itertuples():
            record = boot[(boot.panel==row.dataset)&(boot.scope==row.scope)&(boot.metric==METRICS[row.metric])&(boot.seed=='mean3')]
            assert len(record)==1 and record.iloc[0].draws==row.draws
            intervals.append(close(record.iloc[0][['lower','upper']].to_numpy(float)*100,[row.lower_pp,row.upper_pp]))
        assert len(intervals)==36
    else:
        for folder,mode in [('phase01','restricted'),('phasefull01','full')]:
            for panel in ['CRLBD_A','CRLBD_B','BR']:
                old = pd.read_csv(FROZEN/f'intervals/{folder}/{panel}.csv')
                for row in old[old.variant=='PhaseNet'].itertuples():
                    match = boot[(boot.panel==panel)&(boot.scope==row.scope)&(boot.decoder==mode)&(boot.metric=='MAE_s')&(boot.seed=='mean3')]
                    assert len(match)==1 and match.iloc[0].draws==row.draws
                    intervals.append(close(match.iloc[0][['lower','upper']].to_numpy(float),[row.lower_s,row.upper_s]))
        assert len(intervals)==18
    return dict(numeric_checks=len(errors),max_abs_diff=max(errors),interval_pairs=len(intervals),max_abs_endpoint_diff=max(intervals))


def check_bootstrap(summary,boot):
    assert (boot.valid_draws<=boot.draws).all() and (boot.valid_draws>=0).all()
    assert (boot.draws==boot.panel.map(dict(CRLBD_A=5000,CRLBD_B=5000,CEED=10000,PNSN=10000,BR=2000))).all()
    assert (boot.level_pct==np.where(boot.panel.str.startswith('CRLBD'),97.5,95)).all()
    ids = ['panel','scope','decoder','tau']
    assert not summary.duplicated(ids).any() and not boot.duplicated(ids+['seed','metric']).any()
    for metric,group in boot[boot.seed=='mean3'].groupby('metric'):
        merged = group.merge(summary,on=ids,validate='1:1')
        assert len(merged)==len(group)
        for field in ['A','B','delta']:
            np.testing.assert_allclose(merged[field],merged[f'{field}_{metric}'],atol=1e-12,rtol=0,equal_nan=True)
    assert (boot.loc[boot.valid_draws>0,'lower']<=boot.loc[boot.valid_draws>0,'upper']).all()


def main():
    forced = tables(E7)
    curves = tables(E3)
    for batch in (forced,curves):
        check_bootstrap(batch[1],batch[2])
    assert [len(data) for data in curves]==[1386,154,5236]
    threshold = [data[data.tau==.30].copy() for data in curves]
    checks = dict(status='PASS',job=os.environ['SLURM_JOB_ID'],forced_exp113=compare(*forced,False),
                  tau030_exp113=compare(*threshold,True),tolerance=TOL)
    for key,batch in zip(KEYS,curves,strict=True):
        batch.to_csv(E3/'out'/f'E3_multithreshold_{key}.csv',index=False)
    for key,batch,det in zip(KEYS,forced,threshold,strict=True):
        combined = pd.concat([batch[batch.panel.isin(EXTERNAL)],det[det.panel.isin(EXTERNAL)]],ignore_index=True)
        combined.to_csv(E7/'out'/f'E7_phasenet_external_{key}.csv',index=False)
    main = curves[1][curves[1].scope=='all'].copy()
    assert len(main)==70 and main.groupby('panel').tau.nunique().eq(14).all()
    for _,group in curves[0][curves[0].arm!='B-A'].groupby(['panel','scope','arm','seed']):
        assert len(group)==14
        for field in list(METRICS.values())[:4]:
            assert (np.diff(group.sort_values('tau')[field])<=1e-12).all()
        assert (group.success_100ms<=group.success_500ms+1e-12).all()
        assert (group.success_500ms<=group.success_1000ms+1e-12).all()
        assert (group.success_1000ms<=group.detection_rate+1e-12).all()
    br = main[main.panel=='BR'].copy()
    br['B_detects_more'] = br.delta_detection_rate>0
    br['B_more_success_500ms'] = br.delta_success_500ms>0
    br['A_higher_conditional_hit'] = br.delta_conditional_hit_500ms.astype('Float64')<0
    br['A_lower_conditional_MAE'] = br.delta_conditional_MAE_s.astype('Float64')>0
    br['all_four_directions'] = br.B_detects_more & br.B_more_success_500ms & br.A_higher_conditional_hit & br.A_lower_conditional_MAE
    for arm in 'AB':
        counts = curves[0].query('panel=="BR" and scope=="all" and arm==@arm').groupby('tau').detected_windows
        br[arm+'_detections_across_seeds'] = br.tau.map(counts.sum()).astype(int)
        br[arm+'_seeds_with_detections'] = br.tau.map(counts.apply(lambda values:int((values>0).sum())))
    for metric in ['detection_rate','success_500ms','conditional_hit_500ms','conditional_MAE_s']:
        band = curves[2].query('panel=="BR" and scope=="all" and seed=="mean3" and metric==@metric')
        br = br.merge(band[['tau','lower','upper']].rename(columns={'lower':metric+'_lower','upper':metric+'_upper'}),on='tau',validate='1:1')
    br.to_csv(E3/'out/E3_BR_tradeoff_analysis.csv',index=False)
    matched = br[br.tau==.30].iloc[0]
    assert [round(matched[key]*100,2) for key in ['A_detection_rate','B_detection_rate','A_success_500ms','B_success_500ms','A_conditional_hit_500ms','B_conditional_hit_500ms']]==[8.53,13.43,4.11,5.74,48.15,42.73]
    assert [round(matched[key],3) for key in ['A_conditional_MAE_s','B_conditional_MAE_s']]==[2.530,3.751]
    rows=[]
    for mode in ['restricted','full']:
        row = dict(model='PhaseNet',decoder=mode,samples='7-2993' if mode=='restricted' else '0-3000',estimand='three-seed mean B-A MAE (s)')
        for panel,label in LABELS.items():
            score = forced[2].query('decoder==@mode and panel==@panel and metric=="MAE_s" and seed=="mean3" and scope=="all"').iloc[0]
            row[label] = score.delta
            for field in ['A','B','lower','upper','level_pct','draws']:
                row[label+'_'+field] = score[field]
        rows.append(row)
    table = pd.DataFrame(rows)
    first = ['model','decoder','samples','estimand',*LABELS.values()]
    table[first+[key for key in table.columns if key not in first]].to_csv(E7/'out/E7_Table4_completed_row.csv',index=False)
    checks.update(thresholds=br.tau.tolist(),br_matched_rounded=True,panels={panel:read(E7/f'{panel}_replay.json') for panel in DETAILS},
                  schedules=dict(CRLBD='5000 paired event draws',BR='2000 crossed Poisson',CEED='10000 crossed component x station',PNSN='10000 crossed event x station'),
                  mapping_sha256={name:sha(JOINT/name) for name in ['ceed_frame.json','ceed_component.csv','ceed_station.csv']},
                  external_original_C_interval_bridge='PASS (both panels; original unrounded MAE and CI tolerance 1e-11)',
                  threshold_rows=dict(zip(KEYS,map(len,curves))),valid_draws_min_fraction=float((curves[2].valid_draws/curves[2].draws).min()),
                  point_estimates_without_detections=int((curves[0].detected_windows==0).sum()),
                  source_sha256={name:sha(E7/name) for name in ['prepare.py','infer.py','assets.py','statistics_kernel.cpp','replay.py','scoring.py','assemble.py','run.sh']})
    checks['delivery']={str(path.relative_to(E7.parent)):dict(bytes=path.stat().st_size,sha256=sha(path))
                        for directory in (E7,E3) for path in (directory/'out').glob('*') if path.suffix in ('.csv','.parquet') or path.name=='E7_reference_consistency_check.json'}
    save(E3/'out/E3_verification.json',checks)
    print('PASS',checks['forced_exp113'],checks['tau030_exp113'],flush=True)
    print(table[['decoder',*LABELS.values()]].to_string(index=False))


if __name__=='__main__':
    main()
