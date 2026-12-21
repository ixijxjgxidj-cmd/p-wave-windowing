from statistics_e5 import BASE, E7, SEEDS, detail, order, weights, resampling, resample, np, pd, save, ROOT, JOB, load, sha

reference = pd.read_csv(E7/'out/E7_Table4_completed_row.csv',float_precision='round_trip').set_index('decoder')
checks = []
for panel in [*BASE,'PNSN','CEED']:
    column = {'CRLBD_A':'CRLBD_restricted','CRLBD_B':'CRLBD_expanded'}.get(panel,panel)
    frame = detail(panel)
    rows = load(E7/f'{panel}_replay.json')
    assert rows['status']=='PASS' and sha(rows['prediction_path'])==rows['prediction_sha256']
    predictions = pd.read_parquet(rows['prediction_path'])
    assert order(predictions)==order(frame)
    mass = weights(frame)
    schedule = resampling(panel,frame)
    coefficients = np.zeros((len(frame),49))
    coefficients[:,0] = mass
    for number,suffix in enumerate(['7_2993','0_3000']):
        names = [f'{arm}_{seed}_pred_sample_{suffix}' for arm in 'AB' for seed in SEEDS]
        losses = np.abs(predictions[names].to_numpy(np.int64)*10_000_000-frame.p_rel_ns.to_numpy()[:,None])/1e9
        coefficients[:,number+1] = (losses[:,3:].mean(1)-losses[:,:3].mean(1))*mass
    totals = resample(coefficients,schedule,np.arange(len(frame)))
    for index,decoder in enumerate(['restricted','full']):
        values = totals[:,index+1]/totals[:,0]
        levels = [.0125,.9875] if panel.startswith('CRLBD') else [.025,.975]
        actual = np.r_[values[0],np.quantile(values[1:],levels)]
        target = reference.loc[decoder,[column,column+'_lower',column+'_upper']].to_numpy(float)
        diff = float(np.max(np.abs(actual-target)))
        print(panel,decoder,actual,target,diff)
        assert diff<2e-12
        checks.append(dict(panel=panel,decoder=decoder,delta_and_limits=actual.tolist(),max_abs_diff=diff))
save(ROOT/'interval_checks.json',dict(job=JOB,checks=checks))
