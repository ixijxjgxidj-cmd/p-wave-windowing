import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent
OUTPUT = WORK.parents[2]/'outputs'
ROOT = OUTPUT/'esin_v2_20261220'
E7,E3 = ROOT/'E7',ROOT/'E3'
SEEDS = [20261106,20261107,20261108]
GRID = [0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.60,0.70,0.80,0.90]
REGIONS = ['leading','interior','trailing']
SCOPES = ['all',*REGIONS,'[0.07,3)','[3,4)','[4,8)','[8,12)','[12,27)','[27,29.93]']
PANELS = ['CRLBD_A','CRLBD_B','CEED','PNSN','BR']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def close(left,right,tol=2e-11):
    np.testing.assert_allclose(left,right,atol=tol,rtol=0,equal_nan=True)


def masks(frame):
    axis = frame.p_rel_ns.to_numpy()
    indices = np.searchsorted(np.array([3,4,8,12,27],dtype=np.int64)*10**9,axis,side='right')
    labels = ['<3','3-<4','4-<8','8-<12','12-<27','>=27']
    np.testing.assert_array_equal(frame.bin,np.array(labels)[indices])
    return dict(zip(SCOPES,[axis>=0,indices==0,(indices>0)&(indices<5),indices==5,*[indices==idx for idx in range(6)]],strict=True))


def weights(frame):
    events = frame.event_id.nunique()
    records = frame.drop_duplicates('record_id').event_id.value_counts()
    windows = frame.record_id.value_counts()
    result = 1/(events*frame.event_id.map(records).to_numpy()*frame.record_id.map(windows).to_numpy())
    close(result.sum(),1)
    return result


def quantiles(errors,mass,levels):
    index = errors.argsort(kind='stable')
    cumulative = np.cumsum(mass[index])
    positions = np.searchsorted(cumulative,mass.sum()*np.asarray(levels))
    for number,level in enumerate(levels):
        target = level*mass.sum()
        nearby = np.flatnonzero(np.abs(cumulative-target)<1e-11*mass.sum())
        if len(nearby):
            edge = int(nearby[0])
            exact = math.fsum(mass[index[:edge+1]])
            positions[number] = edge if exact>=level*math.fsum(mass)-math.ulp(target)*2 else edge+1
    return errors[index[positions]]/1e9


def verify_external(panel):
    path = E7/f'E7_phasenet_{panel}_predictions.parquet'
    detail = OUTPUT/f'esin_data_20261214/detail/{panel}_windows.parquet'
    receipt = read(WORK/f'{panel}_replay.json')
    assert sha(path)==receipt['prediction_sha256'] and sha(detail)==receipt['detail']
    frame = pd.read_parquet(path)
    keys = ['window_id','record_id','event_id','station_id','p_rel_ns','p_rel_s','bin','weight']
    pd.testing.assert_frame_equal(frame[keys],pd.read_parquet(detail,columns=keys),check_exact=True,check_dtype=False)
    assert frame.shape==({'CEED':141842,'PNSN':71508}[panel],68)
    assert frame.window_id.is_unique and frame.record_id.nunique()=={'CEED':71280,'PNSN':71508}[panel]
    groups = masks(frame)
    mass = {key:weights(frame.loc[mask]) for key,mask in groups.items()}
    close(mass['all'],frame.weight,1e-14)
    reference = frame.p_rel_ns.to_numpy(np.int64)
    forced = pd.read_csv(E7/'E7_phasenet_external_per_seed.csv').set_index(['panel','scope','decoder','arm','seed'])
    curves = pd.read_csv(E3/'E3_multithreshold_per_seed.csv').set_index(['panel','scope','tau','arm','seed'])
    for arm in 'AB':
        for seed in SEEDS:
            prefix = f'{arm}_{seed}_'
            for suffix,low,high,decoder in [('7_2993',7,2993,'restricted'),('0_3000',0,3000,'full')]:
                picks = frame[prefix+'pred_sample_'+suffix].to_numpy(np.int64)
                peaks = frame[prefix+'peak_prob_'+suffix].to_numpy()
                assert ((picks>=low)&(picks<=high)).all() and ((peaks>=0)&(peaks<=1)).all()
                errors = np.abs(picks*10000000-reference)
                close(frame[prefix+'pred_s_'+suffix],picks/100,0)
                close(frame[prefix+'abs_err_'+suffix+'_s'],errors/1e9,0)
                for scope,mask in groups.items():
                    selected,wt = errors[mask],mass[scope]
                    row = forced.loc[(panel,scope,decoder,arm,seed)]
                    expected = [np.sum(wt*selected)/1e9,wt[selected<=500000000].sum(),wt[selected>5000000000].sum()]
                    close(row[['MAE_s','hit_500ms','gross_gt5s']].to_numpy(float),expected)
                    close(row[['MedAE_s','Q95_s','Q99_s']].to_numpy(float),quantiles(selected,wt,[.5,.95,.99]))
                    if scope=='all':
                        for region in REGIONS:
                            close(row[f'K_{region}_s'],np.sum(wt*selected*groups[region])/1e9)
            assert (peaks>=frame[prefix+'peak_prob_7_2993']).all()
            detected = peaks>=np.float32(.30)
            np.testing.assert_array_equal(frame[prefix+'detected_030'],detected)
            close(frame[prefix+'pred_s_thr030'],np.where(detected,picks/100,np.nan),0)
            for tau in GRID:
                detected = peaks>=np.float32(tau)
                wt,selected = mass['all'][detected],errors[detected]
                row = curves.loc[(panel,'all',tau,arm,seed)]
                assert row.detected_windows==detected.sum()
                success = [wt[selected<=limit].sum() for limit in [100000000,500000000,1000000000]]
                close(row[['detection_rate','success_100ms','success_500ms','success_1000ms']].to_numpy(float),[wt.sum(),*success])
                close(row[['conditional_hit_500ms','conditional_MAE_s']].to_numpy(float),[success[1]/wt.sum(),np.average(selected,weights=wt)/1e9])
                close(row[['conditional_MedAE_s','conditional_Q95_s']].to_numpy(float),quantiles(selected,wt,[.5,.95]))
    print('Verified',panel,len(frame),'x 6 models; all forced scopes and all thresholds')


def verify_summary():
    checks = read(E3/'E3_verification.json')
    assert checks['status']=='PASS'
    for label,pin in checks['delivery'].items():
        path = ROOT/label.replace('/out/','/')
        assert sha(path)==pin['sha256'] and path.stat().st_size==pin['bytes']
    for key,digest in checks['source_sha256'].items():
        assert sha(WORK/key)==digest,key
    for panel,proof in checks['panels'].items():
        assert proof==read(WORK/f'{panel}_replay.json')
    table = pd.read_csv(E7/'E7_Table4_completed_row.csv').set_index('decoder')
    for prefix in [E7/'E7_phasenet_external',E3/'E3_multithreshold']:
        raw,summary,ci = [pd.read_csv(str(prefix)+f'_{key}.csv') for key in ['per_seed','summary','bootstrap']]
        keys = ['panel','scope','decoder','tau']
        assert not raw.duplicated(keys+['seed','arm']).any() and len(raw)==len(summary)*9
        assert set(raw.seed)==set(SEEDS)
        assert (ci.valid_draws<=ci.draws).all() and (ci.loc[ci.valid_draws>0,'lower']<=ci.loc[ci.valid_draws>0,'upper']).all()
        for field in [name[2:] for name in summary if name.startswith('A_')]:
            selected = summary[summary['A_'+field].notna()]
            close(selected['delta_'+field],selected['B_'+field]-selected['A_'+field])
            for arm in 'AB':
                source = 'conditional_hit_500ms' if field=='conditional_hit_500ms_seed_mean' else field
                if field=='conditional_hit_500ms':
                    close(selected[arm+'_'+field],selected[arm+'_success_500ms']/selected[arm+'_detection_rate'])
                    continue
                if field=='conditional_MAE_pooled_s':
                    per_seed = raw[raw.arm==arm].copy()
                    per_seed['loss'] = per_seed.conditional_MAE_s*per_seed.detection_rate
                    sums = per_seed.groupby(keys,dropna=False)[['loss','detection_rate']].sum().reset_index()
                    merged = selected.merge(sums,on=keys,validate='1:1')
                    close(merged[arm+'_'+field],merged.loss/merged.detection_rate)
                    continue
                values = raw[raw.arm==arm].groupby(keys,dropna=False)[source].mean().reset_index()
                merged = selected.merge(values,on=keys,validate='1:1')
                assert len(merged)==len(selected)
                close(merged[arm+'_'+field],merged[source])
        if prefix.parent==E7:
            for panel in ['CEED','PNSN']:
                for decoder in ['restricted','full']:
                    row = ci.query('panel==@panel and decoder==@decoder and scope=="all" and seed=="mean3" and metric=="MAE_s"').iloc[0]
                    close(table.loc[decoder,panel],row.delta)
                    for key in ['lower','upper','A','B']:
                        close(table.loc[decoder,panel+'_'+key],row[key])
        else:
            assert set(summary.panel)==set(PANELS) and sorted(summary.tau.unique())==GRID
            assert len(summary)==154 and len(ci)==5236
    print('Verified source and transfer hashes, seed means, contrasts and Table 4')


if __name__=='__main__':
    verify_summary()
    for panel in ['CEED','PNSN']:
        verify_external(panel)
