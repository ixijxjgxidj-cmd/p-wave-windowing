from statistics_e5 import detail, resampling, weights, score, replay_diffs, np, pd, JOINT, DETAIL
from common import ROOT, JOB, save, SEEDS, frozen, torch, trainpath, checkpoint, load, PACK, verify
from learning import loaders, validation

frozen.configure('cpu',int(__import__('os').environ['SLURM_CPUS_PER_TASK']))
_,panels = loaders(load(PACK/'proof.json'))
model = frozen.new_model()
state = checkpoint(trainpath('Static','A',SEEDS[0]),1)
model.load_state_dict(state['model'])
restricted,expanded = [validation(model,*panel) for panel in panels]
print('validation',restricted,expanded)
assert restricted == state['history'][0]['select_event_equal_mae_s']
checks = {}
for panel in DETAIL:
    frame = detail(panel)
    np.testing.assert_allclose(frame.weight,weights(frame),rtol=0,atol=1e-14)
    draws = resampling(panel,frame)
    checks[panel] = dict(events=frame.event_id.nunique(),stations=frame.station_id.nunique(),windows=len(frame),draws=len(draws[0]))
    print(panel,checks[panel])
    if panel in ['CEED','BR']:
        pairs = pd.read_parquet(JOINT/f'inputs/{panel}_pairs.parquet')
        print(panel,len(pairs),pairs.columns[:6].tolist())
        resampling(panel+'_overlap',pairs)
    if panel in ['CRLBD_A','CRLBD_B','BR']:
        ref = pd.read_parquet(trainpath('Static','A',SEEDS[0]).parents[2]/f'eval/A_{SEEDS[0]}/{panel}_decoders.parquet')
        picks = ref[['P_argmax_restricted','P_argmax_full','P_threshold']].to_numpy()
        residual = np.abs(picks*10000000-frame.p_rel_ns.to_numpy()[:,None])/1e9
        output = score(panel,'internal_qa',frame,np.repeat(residual[:,:,None],12,2),np.repeat((picks>=0)[:,:,None],12,2))
        values = output['restricted','MAE_s'][0]
        assert np.max(np.abs(values[4:]))<2e-12
        primary = load(trainpath('Static','A',SEEDS[0]).parents[2]/f'eval/A_{SEEDS[0]}/check.json')['panels'][panel]['MAE_s']
        assert abs(primary-values[0])<2e-12
save(ROOT/'qa.json',dict(job=JOB,panels=checks,max_diff=max(replay_diffs),static_1_restricted=restricted,static_1_expanded=expanded))
