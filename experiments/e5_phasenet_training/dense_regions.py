from common import ROOT, JOB, save, spec, pd, np, load, verify
from statistics_e5 import detail, read_matrix, score, interactions, intervals, per_seed, replay_diffs, RULES

folder = ROOT/'analysis'/JOB
folder.mkdir(exist_ok=False)
frame = detail('BR_dense')
matrix = read_matrix('BR_dense',RULES[0],frame)
residual = np.abs(matrix*10_000_000-frame.p_rel_ns.to_numpy()[:,None,None])/1e9
score('BR_dense_actual',RULES[0],frame,residual,matrix>=0)
receipt = load(verify(load(ROOT/'stats.json')))
for name,records in [('per_seed_results',per_seed),('static_dynamic_interactions',interactions),('bootstrap_results',intervals)]:
    previous, = [verify(item) for item in receipt['files'] if item['path'].endswith('E5_'+name+'.csv')]
    original = pd.read_csv(previous)
    table = pd.DataFrame(records)
    if name=='static_dynamic_interactions':
        for metric in ['MAE_s','K_s']:
            for decoder in ['restricted','full','threshold_0.30']:
                prior = original[(original.panel=='BR_dense') & (original.region=='all') & (original.metric==metric) & (original.decoder==decoder)]
                current = table[(table.region=='all') & (table.metric==metric) & (table.decoder==decoder)]
                np.testing.assert_allclose(prior.Delta_dynamic,current.Delta_dynamic,rtol=0,atol=2e-12)
    table = table.reindex(columns=original.columns)
    destination = folder/previous.name
    destination.write_bytes(previous.read_bytes()+table.to_csv(index=False,header=False).encode())
save(ROOT/'dense_regions.json',dict(job=JOB,max_draw_diff=max(replay_diffs),files=[spec(file) for file in folder.glob('*.csv')]))
