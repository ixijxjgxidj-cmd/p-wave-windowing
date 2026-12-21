from itertools import product
from common import ROOT, JOB, SEEDS, np, pd, load, verify, save
from panels import detail, DETAIL, JOINT
from evaluate import RULES, BASE


def nested_average(frame, values):
    table = pd.DataFrame(values)
    table['event'] = frame.event_id.to_numpy()
    table['record'] = frame.record_id.to_numpy()
    return table.groupby(['event','record']).mean().groupby(level=0).mean().mean().to_numpy()


def main():
    receipt = load(verify(load(ROOT/'stats.json')))
    tables = {verify(item).stem:pd.read_csv(item['path'],float_precision='round_trip') for item in receipt['files']}
    rows = tables['E5_per_seed_results'].set_index(['selection','panel','regime','arm','seed','decoder','region'])
    aggregates = tables['E5_static_dynamic_interactions'].set_index(['selection','panel','decoder','region','metric'])
    choices = tables['E5_checkpoint_selection'].set_index(['regime','arm','seed'])
    maximum,checks,windows = 0.,0,0
    models = list(product(['Static','Dynamic'],'AB',SEEDS))
    for rule in RULES:
        for panel in (DETAIL if rule==RULES[0] else BASE):
            frame = detail(panel)
            axis = frame.target_offset_s.to_numpy() if panel=='BR_dense' else frame.p_rel_s.to_numpy()
            regions = dict(all=np.ones(len(frame),bool),leading=axis<3,interior=(axis>=3)&(axis<27),trailing=axis>=27)
            references = frame.reference_P_ns.to_numpy(np.int64)
            predictions = []
            for regime,arm,seed in models:
                folder = ROOT/'eval'/f'{regime}_{arm}_{seed}'
                model = load(verify(load(folder/'complete.json')))
                item, = [row for row in model['records'] if row['rule']==rule and row['panel']==panel]
                with np.load(verify(item['predictions'])) as data:
                    picks = np.stack([data['P_argmax_restricted'],data['P_argmax_full'],np.where(data['P_max_probability']>=.30,data['P_argmax_full'],-1)],axis=1)
                    np.testing.assert_array_equal(picks[:,2],data['P_threshold'])
                predictions.append(picks)
            matrix = np.stack(predictions,axis=2)
            windows += len(matrix)*12
            times = frame.core_start_ns.to_numpy()[:,None,None]+matrix*10000000
            observed = matrix>=0
            error = np.abs(times-references[:,None,None])
            values = [(panel,frame,regions,error,observed)]
            if panel in ['BR','BR_dense','CEED'] and rule==RULES[0]:
                if panel=='BR_dense':
                    pairs = frame.loc[frame.target_offset_s.ne(15)].merge(frame.loc[frame.target_offset_s.eq(15),['record_id','window_id']].rename(columns={'window_id':'other'}),on='record_id',validate='many_to_one')
                else:
                    pairs = pd.read_parquet(JOINT/f'inputs/{panel}_pairs.parquet').rename(columns={'second_window_id':'other'})
                index = pd.Series(frame.index,index=frame.window_id)
                first,second = index.loc[pairs.window_id].values,index.loc[pairs.other].values
                values.append((panel+'_overlap',pairs,{'all':np.ones(len(pairs),bool)},np.abs(times[first]-times[second]),observed[first]&observed[second]))
            for name,table,groups,residual,valid in values:
                for region,mask in groups.items():
                    if not mask.any():
                        continue
                    data = np.stack([np.where(valid[mask],residual[mask]/1e9,0),valid[mask],valid[mask]&(residual[mask]<=500000000)],axis=1)
                    result = nested_average(table.loc[mask],data.reshape(len(data),-1)).reshape(3,3,12)
                    for number,decoder in enumerate(['restricted','full','threshold_0.30']):
                        loss,rate,hits = result[:,number]
                        actual = np.stack([loss/rate,rate,hits,hits/rate],axis=1)
                        recorded = []
                        for index,model in enumerate(models):
                            row = rows.loc[(rule,name,*model,decoder,region)]
                            recorded.append([row.MAE_s,row.detection_rate,row.success_0_5s,row.hit_given_detection_0_5s])
                            if region=='all' and name in BASE and number==0:
                                assert abs(choices.loc[model,f'{rule}_{name}_MAE_s']-actual[index,0])<2e-12
                        maximum = max(maximum,float(np.abs(actual-recorded).max()))
                        checks += actual.size
                        for column,metric in enumerate(['MAE_s','detection_rate','success_0.5s','hit_given_detection_0.5s']):
                            fields = aggregates.loc[(rule,name,decoder,region,metric)]
                            pooled = (actual[:,column].reshape(4,3)*rate.reshape(4,3)).sum(1)/rate.reshape(4,3).sum(1) if column in [0,3] else actual[:,column].reshape(4,3).mean(1)
                            formatted = np.r_[pooled,pooled[1]-pooled[0],pooled[3]-pooled[2],pooled[3]-pooled[2]-pooled[1]+pooled[0],pooled[2]-pooled[0],pooled[3]-pooled[1]]
                            observed_values = fields[['Static_A','Static_B','Dynamic_A','Dynamic_B','Delta_static','Delta_dynamic','D','Dynamic_A_minus_Static_A','Dynamic_B_minus_Static_B']].to_numpy(float)
                            maximum = max(maximum,float(np.abs(formatted-observed_values).max()))
                            checks += len(formatted)
                        assert maximum<2e-12, (maximum,name,region,decoder)
            print(rule,panel,maximum,checks)
    save(ROOT/'independent.json',dict(job=JOB,checks=checks,model_windows=windows,max_diff=maximum,method='absolute UTC integer picks; nested record and event means; pooled detection ratios; 2e-12 absolute tolerance'))


if __name__=='__main__':
    main()
