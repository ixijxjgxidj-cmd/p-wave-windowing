from concurrent.futures import ThreadPoolExecutor
from itertools import product
import sys
from scipy.sparse import csr_matrix
from common import ROOT, PHASE, JOB, THREADS, SEEDS, load, verify, save, spec, sha, np, pd
from panels import JOINT, E7, DETAIL, detail, order
from evaluate import RULES, BASE, FIELDS, selection

sys.path.append(str(PHASE.parent/'src'))
from windowing import intervals as schedules
assert sha(schedules.__file__)=='e11664b3b6827bf975b10d56aee2d2a6bcaaa4d86d31702a73cfdac420fca1af'

REGIMES = ('Static','Dynamic')
GROUPS = list(product(REGIMES,'AB'))
DECODERS = ('restricted','full','threshold_0.30')
NAMES = ['Static_A','Static_B','Dynamic_A','Dynamic_B','Delta_static','Delta_dynamic','D','Dynamic_A_minus_Static_A','Dynamic_B_minus_Static_B']
TRANSFORM = np.vstack([np.eye(4),[-1,1,0,0],[0,0,-1,1],[1,-1,-1,1],[-1,0,1,0],[0,-1,0,1]])
METRICS = ('MAE_s','detection_rate','success_0.5s','hit_given_detection_0.5s','K_s')
OUT = ROOT/'analysis'/JOB
per_seed, interactions, intervals, choices, evidence = [], [], [], [], []
replay_diffs = []


def weights(frame):
    records = frame.groupby('event_id',sort=False).record_id.transform('nunique').to_numpy()
    windows = frame.groupby(['event_id','record_id'],sort=False).window_id.transform('size').to_numpy()
    values = 1.0/(frame.event_id.nunique()*records*windows)
    np.testing.assert_allclose(values.sum(),1,rtol=0,atol=1e-13)
    return values


def read_matrix(panel, rule, frame):
    predictions = []
    identity = order(frame)
    for regime,arm in GROUPS:
        for seed in SEEDS:
            run = ROOT/'eval'/f'{regime}_{arm}_{seed}'
            receipt = load(verify(load(run/'complete.json')))
            selected = selection(regime,arm,seed)
            assert receipt['selection']==selected
            item, = [record for record in receipt['records'] if record['panel']==panel and record['rule']==rule]
            assert item['epoch']==selected['choices'][rule]['epoch'] and item['windows']==len(frame)
            assert verify(item['detail'])==DETAIL[panel] and item['ordered_ids']==identity
            with np.load(verify(item['predictions'])) as source:
                restricted,full,threshold,maximum = [source[key] for key in FIELDS]
            assert np.isfinite(maximum).all() and maximum.min()>=0 and maximum.max()<=1
            assert restricted.min()>=7 and restricted.max()<=2993 and full.min()>=0 and full.max()<=3000
            np.testing.assert_array_equal(threshold,np.where(maximum>=.30,full,-1))
            inside = (full>=7)&(full<=2993)
            np.testing.assert_array_equal(full[inside],restricted[inside])
            predictions.append(np.stack([restricted,full,threshold],axis=1))
            evidence.append(dict(regime=regime,arm=arm,seed=seed,job=receipt['job'],**item))
    matrix = np.stack(predictions,axis=2)
    assert matrix.shape==(len(frame),3,12)
    return matrix


def resampling(panel,frame):
    domain = panel.split('_')[0]
    event,events = pd.factorize(frame.event_id,sort=True)
    station,stations = pd.factorize(frame.station_id,sort=True)
    if domain=='CRLBD':
        count = len(events)
        assert count==696
        generator = np.random.default_rng(2026120601)
        sampled = generator.integers(0,count,size=(5000,count),dtype=np.int64)
        matrix = np.stack([np.bincount(row,minlength=count) for row in sampled])
        return matrix,np.ones((5000,1),dtype=np.uint8),event,np.zeros(len(event),dtype=int),None
    if domain=='BR':
        seed = schedules.br_seed('pair' if panel.endswith('overlap') else 'fixed','all')
        generator = np.random.default_rng(seed)
        return generator.poisson(1,(2000,len(events))),generator.poisson(1,(2000,len(stations))),event,station,None
    if domain=='CEED':
        schedules.ROOT = E7
        for name in ('ceed_component.csv','ceed_frame.json','ceed_station.csv'):
            assert sha(E7/'metadata'/name)==sha(JOINT/'inputs'/name)
        generate = schedules.california_multipliers
    else:
        generate = schedules.northwest_multipliers
    samples = [np.empty((10000,width),dtype=np.uint8) for width in [len(events),len(stations)]]
    start = 0
    for masses in generate(events,stations,'pair_15s' if panel.endswith('overlap') else 'all'):
        stop = start + masses[0].shape[1]
        for dest,source in zip(samples,masses):
            assert 0<=source.min() and source.max()<256
            dest[start:stop]=source.T
        start = stop
    assert start==10000
    return *samples,event,station,frame.record_id.to_numpy()


def resample(coefficients,schedule,rows):
    events,stations,events_at,stations_at,records = schedule
    width = stations.shape[1]
    event,station = events_at[rows],stations_at[rows]
    keys,inverse = np.unique(event*width+station,return_inverse=True)
    grouped = np.zeros((len(keys),coefficients.shape[1]))
    np.add.at(grouped,inverse,coefficients)
    event_cells,station_cells = keys//width,keys%width
    result = np.empty((len(events)+1,coefficients.shape[1]))
    result[0] = coefficients.sum(axis=0,dtype=np.longdouble)
    def record_counts(record_ids,event_ids,site_ids):
        first = ~pd.Series(record_ids).duplicated().to_numpy()
        return csr_matrix((np.ones(first.sum()),(event_ids[first],site_ids[first])),shape=(events.shape[1],width))
    if records is not None:
        conditional = record_counts(records[rows],event,station)
        global_cells = record_counts(records,events_at,stations_at) if len(rows)!=len(records) else conditional
        conditional_totals = conditional.sum(axis=1).A1
        global_totals = global_cells.sum(axis=1).A1
    def multipliers(low,high,event_index,station_index):
        base = events[low:high,event_index].astype(float)*stations[low:high,station_index]
        if records is None:
            return base,base
        def adjust(cells,totals):
            denominator = (cells @ stations[low:high].T).T
            return base* np.divide(totals[None,:],denominator,out=np.zeros_like(denominator),where=denominator>0)[:,event_index]
        adjusted = adjust(conditional,conditional_totals)
        return adjusted,adjusted if conditional is global_cells else adjust(global_cells,global_totals)
    def calculate(low):
        high = min(low+32,len(events))
        multiplier,full = multipliers(low,high,event_cells,station_cells)
        result[low+1:high+1,:37] = multiplier @ grouped[:,:37]
        result[low+1:high+1,37:] = full @ grouped[:,37:]
    with ThreadPoolExecutor(min(12,THREADS)) as pool:
        list(pool.map(calculate,range(0,len(events),32)))
    for index in (0,1,len(events)//2,len(events)-1):
        weight,full = multipliers(index,index+1,event,station)
        direct = np.r_[weight[0] @ coefficients[:,:37],full[0] @ coefficients[:,37:]]
        diff = np.max(np.abs(direct-result[index+1]))
        assert diff<2e-12,diff
        replay_diffs.append(float(diff))
    return result


def ratio(top,bottom):
    return np.divide(top,bottom,out=np.full_like(top,np.nan,dtype=float),where=bottom>0)


def interval(prefix,estimand,values):
    sampled = values[1:]
    valid = sampled[np.isfinite(sampled)]
    assert np.isfinite(values[0]) and len(valid)>0
    levels = [95,97.5] if prefix['panel'].startswith('CRLBD') else [95]
    for level in levels:
        tail = (100-level)/200
        low,high = np.quantile(valid,[tail,1-tail])
        intervals.append(dict(**prefix,estimand=estimand,estimate=values[0],level_pct=level,
            ci_low=low,ci_high=high,draws=len(sampled),valid_draws=len(valid),
            bootstrap='paired_event' if len(sampled)==5000 else 'crossed_poisson'))


def publish(prefix,stat,values):
    transformed = values @ TRANSFORM.T
    interactions.append(dict(**prefix,metric=stat,**dict(zip(NAMES,transformed[0]))))
    for index,name in enumerate(NAMES):
        if stat=='K_s' and prefix['region']=='all':
            continue
        if prefix['decoder']!='threshold_0.30' and stat in ['detection_rate','hit_given_detection_0.5s']:
            continue
        interval(dict(**prefix,metric=stat),name,transformed[:,index])
    return transformed


def score(panel,rule,frame,errors,detected,overlap=False):
    assert errors.shape==detected.shape==(len(frame),3,12)
    errors = np.where(detected,errors,0)
    hits = detected & (errors<=0.5)
    whole = weights(frame)
    if not overlap:
        np.testing.assert_allclose(whole,frame.weight,atol=1e-14,rtol=0)
    masks = {'all':np.ones(len(frame),bool)}
    if not overlap:
        seconds = frame.target_offset_s if panel=='BR_dense' else frame.p_rel_ns/1e9
        masks.update(leading=seconds<3,interior=(seconds>=3)&(seconds<27),trailing=seconds>=27)
    schedule = resampling(panel,frame)
    results = {}
    accumulated = 0
    for region,mask in masks.items():
        rows = np.flatnonzero(mask)
        section = frame.iloc[rows]
        support = dict(panel=panel,selection=rule,region=region,windows=len(rows),records=section.record_id.nunique(),
                       events=section.event_id.nunique(),stations=section.station_id.nunique(),weight_share=whole[rows].sum())
        if not len(rows):
            assert panel=='CRLBD_A' and region in ['leading','trailing']
            for decoder in DECODERS:
                for metric in METRICS:
                    interactions.append(dict(**support,decoder=decoder,metric=metric,**{name:0. if metric=='K_s' else np.nan for name in NAMES}))
            continue
        mass = weights(section)
        raw = np.stack([errors[rows],detected[rows],hits[rows]],axis=2)
        by_seed = (mass[:,None]*raw.reshape(len(rows),-1)).sum(axis=0,dtype=np.longdouble).astype(float).reshape(3,3,4,3)
        global_seed = (whole[rows,None]*errors[rows].reshape(len(rows),-1)).sum(axis=0,dtype=np.longdouble).astype(float).reshape(3,4,3)
        if region=='all':
            full_detection = by_seed[:,1]
        for dec,decoder in enumerate(DECODERS):
            for group,(regime,arm) in enumerate(GROUPS):
                for index,seed in enumerate(SEEDS):
                    error,rate,success = by_seed[dec,:,group,index]
                    assert rate>0
                    per_seed.append(dict(**support,decoder=decoder,regime=regime,arm=arm,seed=seed,
                        n_detected=int(detected[rows,dec,group*3+index].sum()),MAE_s=error/rate,
                        detection_rate=rate,success_0_5s=success,hit_given_detection_0_5s=success/rate,
                        global_contribution_s=global_seed[dec,group,index]/full_detection[dec,group,index]))
        average = raw.reshape(len(rows),3,3,4,3).mean(axis=-1)
        global_errors = average[:,:,0,:].reshape(len(rows),12)*whole[rows,None]
        coeff = np.column_stack([mass,average.reshape(len(rows),-1)*mass[:,None],global_errors])
        draws = resample(coeff,schedule,rows)
        estimates = draws[:,1:37].reshape(-1,3,3,4)
        np.testing.assert_allclose(by_seed.mean(axis=-1),estimates[0],rtol=0,atol=2e-12)
        if region=='all':
            all_detection = estimates[:,:,1,:]
        global_part = ratio(draws[:,37:].reshape(-1,3,4),all_detection)
        if region!='all':
            accumulated += global_part
        else:
            expected = global_part
        for dec,decoder in enumerate(DECODERS):
            numerator,rate,success = [estimates[:,dec,index] for index in range(3)]
            stats = [ratio(numerator,rate),ratio(rate,draws[:,:1]),ratio(success,draws[:,:1]),ratio(success,rate),global_part[:,dec]]
            for metric,values in zip(METRICS,stats):
                point = publish(dict(**support,decoder=decoder),metric,values)
                if region=='all':
                    results[decoder,metric] = point
    if not overlap:
        np.testing.assert_allclose(expected,accumulated,atol=2e-12,rtol=0,equal_nan=True)
    print(panel,rule,results['restricted','MAE_s'][0],flush=True)
    return results


def overlap(panel,frame,matrix):
    if panel=='BR_dense':
        center = frame.loc[frame.target_offset_s.eq(15)].set_index('record_id')['window_id']
        selected = frame.loc[~frame.target_offset_s.eq(15)&frame.record_id.isin(center.index)].copy()
        selected['second_window_id'] = selected.record_id.map(center)
    else:
        selected = pd.read_parquet(JOINT/f'inputs/{panel}_pairs.parquet')
        assert len(selected)=={'BR':5792,'CEED':70562}[panel]
    lookup = pd.Index(frame.window_id)
    first,second = [lookup.get_indexer(selected[key]) for key in ['window_id','second_window_id']]
    assert min(first.min(),second.min())>=0
    for key in ['record_id','event_id','station_id','reference_P_ns']:
        np.testing.assert_array_equal(frame[key].to_numpy()[first],frame[key].to_numpy()[second])
    stride = frame.core_start_ns.to_numpy()[second]-frame.core_start_ns.to_numpy()[first]
    assert (np.abs(stride)<30_000_000_000).all()
    if panel!='BR_dense':
        assert (stride==15_000_000_000).all()
    drift = np.abs((matrix[first]-matrix[second])*10_000_000-stride[:,None,None])/1e9
    score(panel+'_overlap',RULES[0],selected,drift,(matrix[first]>=0)&(matrix[second]>=0),True)


def swap(restricted,expanded,rule):
    for key,reference in restricted.items():
        decoder,metric = key
        if metric=='K_s':
            continue
        diff = expanded[key]-reference
        values = dict(zip(['I_static','I_dynamic','J'],diff[0,4:7]))
        prefix = dict(panel='CRLBD_swap',selection=rule,region='all',metric=metric,decoder=decoder)
        interactions.append(dict(**prefix,**values))
        for index,name in enumerate(values,4):
            interval(prefix,name,diff[:,index])


def checkpoint_table():
    table = pd.DataFrame(per_seed)
    table = table[(table.region=='all') & (table.decoder=='restricted') & table.panel.isin(BASE)]
    scores = table.set_index(['regime','arm','seed','selection','panel']).MAE_s
    for regime,arm in GROUPS:
        for seed in SEEDS:
            selected = selection(regime,arm,seed)['choices']
            row = dict(regime=regime,arm=arm,seed=seed)
            for rule in RULES:
                row[rule+'_best_epoch'] = selected[rule]['epoch']
                row[rule+'_val_MAE_s'] = selected[rule]['val']
                for panel in BASE:
                    row[f'{rule}_{panel}_MAE_s'] = scores[regime,arm,seed,rule,panel]
                    row[f'{rule}_{panel}_Delta_s'] = scores[regime,'B',seed,rule,panel]-scores[regime,'A',seed,rule,panel]
            for panel in BASE:
                row[f'{panel}_MAE_change_s'] = row[f'expanded_B_{panel}_MAE_s']-row[f'restricted_A_{panel}_MAE_s']
                row[f'{panel}_Delta_change_s'] = row[f'expanded_B_{panel}_Delta_s']-row[f'restricted_A_{panel}_Delta_s']
            choices.append(row)


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    for rule in RULES:
        for panel in (DETAIL if rule==RULES[0] else BASE):
            frame = detail(panel)
            matrix = read_matrix(panel,rule,frame)
            residual = np.abs(matrix*10_000_000-frame.p_rel_ns.to_numpy()[:,None,None])/1e9
            result = score(panel,rule,frame,residual,matrix>=0)
            if panel=='CRLBD_A':
                restricted = result
                records = frame[['event_id','record_id']]
            if panel=='CRLBD_B':
                pd.testing.assert_frame_equal(records,frame[['event_id','record_id']])
                swap(restricted,result,rule)
            if rule==RULES[0] and panel in ('BR','BR_dense','CEED'):
                overlap(panel,frame,matrix)
    checkpoint_table()
    assert len(choices)==12 and len(evidence)==108
    for item in load(ROOT/'e4.json')['rows']:
        row, = [value for value in interactions if value['panel']==item['panel'] and value['selection']==item['rule'] and value['region']=='all' and value['decoder']=='restricted' and value['metric']=='MAE_s']
        for field in ['Static_A','Static_B','Delta_static']:
            assert abs(row[field]-item[field])<2e-12
    anchor = pd.read_csv(E7/'out/E7_Table4_completed_row.csv',float_precision='round_trip').set_index('decoder')
    agreement = []
    for item in intervals:
        if item['selection']!=RULES[0] or item['region']!='all' or item['metric']!='MAE_s' or item['estimand']!='Delta_static' or item['decoder'] not in anchor.index:
            continue
        column = {'CRLBD_A':'CRLBD_restricted','CRLBD_B':'CRLBD_expanded'}.get(item['panel'],item['panel'])
        if column not in anchor or anchor.loc[item['decoder'],column+'_level_pct']!=item['level_pct']:
            continue
        expected = anchor.loc[item['decoder'],[column,column+'_lower',column+'_upper']].to_numpy(float)
        actual = np.array([item['estimate'],item['ci_low'],item['ci_high']])
        agreement.append(float(np.max(np.abs(expected-actual))))
        print(column,item['decoder'],agreement[-1])
    assert len(agreement)==10 and max(agreement)<2e-12,agreement
    for name,records in [('per_seed_results',per_seed),('static_dynamic_interactions',interactions),('bootstrap_results',intervals),('checkpoint_selection',choices)]:
        pd.DataFrame(records).to_csv(OUT/f'E5_{name}.csv',index=False)
    save(OUT/'predictions.json',evidence)
    save(OUT/'stats.json',dict(job=JOB,replayed_draws=len(replay_diffs),max_draw_abs_diff=max(replay_diffs),
                              E7_checks=len(agreement),max_E7_delta_interval_diff=max(agreement),reference=spec(E7/'out/E7_Table4_completed_row.csv'),
                              files=[spec(path) for path in OUT.glob('*.csv')],predictions=spec(OUT/'predictions.json')))
    save(ROOT/'stats.json',spec(OUT/'stats.json'))


if __name__=='__main__':
    main()
