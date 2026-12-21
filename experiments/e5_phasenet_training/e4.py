from common import ROOT, JOB, SEEDS, load, verify, np, pd, save
from panels import detail, order
from evaluate import RULES, BASE, selection

results = []
for panel in BASE:
    frame = detail(panel)
    for rule in RULES:
        paired = []
        for seed in SEEDS:
            values = []
            for arm in 'AB':
                meta = load(verify(load(ROOT/f'eval/Static_{arm}_{seed}/complete.json')))
                assert meta['selection']==selection('Static',arm,seed)
                item, = [record for record in meta['records'] if record['rule']==rule and record['panel']==panel]
                assert item['ordered_ids']==order(frame)
                with np.load(verify(item['predictions'])) as data:
                    picks = data['P_argmax_restricted']
                residual = frame.core_start_ns+picks*10_000_000-frame.reference_P_ns
                record_loss = residual.abs().groupby([frame.event_id,frame.record_id]).mean()
                score = float(record_loss.groupby(level=0).mean().mean()/1e9)
                assert abs(score-np.sum(frame.weight*residual.abs()/1e9))<2e-12
                values.append(score)
            paired.append(values)
        first,second = np.mean(paired,axis=0)
        result = dict(panel=panel,rule=rule,Static_A=float(first),Static_B=float(second),Delta_static=float(second-first),per_seed=paired)
        results.append(result)
        print(panel,rule,first,second,second-first)
save(ROOT/'e4.json',dict(job=JOB,rows=results))
