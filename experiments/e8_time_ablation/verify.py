import hashlib
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from analysis_e8 import HERE, OUT, OLD, PANELS, SEEDS, COUNTS, read, sha, DETAIL

MODELS=[f'{variant}_{arm}_{seed}' for variant in ('C','C_no_time') for arm in 'AB' for seed in SEEDS]


def write(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')


def training(final=True):
    rows=[]
    checks={}
    expected=read(OUT/'input_manifest.json')['base']['files']
    for model in MODELS:
        variant,arm,seed=model.rsplit('_',2)
        group=OUT/'science'/model
        if not final and not (OUT/'transport'/(model+'.verified.json')).is_file():
            continue
        spec=read(group/'selection.json')
        history=read(group/'history.json')
        assert len(history)==40 and [row['epoch'] for row in history]==list(range(1,41))
        old_name=f'C_no_time_{arm}_{seed}'
        old=read(OLD/'evidence/witness'/f'C_no_time_{arm}.json')['selections'][seed]
        original=read(OLD/'evidence/science'/old_name/'history.json')
        context=spec['context']
        assert context['variant']==variant and context['arm']==arm and context['seed']==int(seed)
        for field in ('epochs','batch','input_sha256','protocol_sha256','source_sha256','selection'):
            assert context[field]==old['context'][field],(model,field)
        if variant=='C_no_time':
            assert context['ledger_sha256']==old['context']['ledger_sha256']
        assert expected['train.py']==context['source_sha256'] and expected['protocol.json']==context['protocol_sha256']
        if final:
            ledger=OUT/'science'/f'{variant}_{arm}.csv.gz'
            reference_ledger=OUT/'science'/f'C_no_time_{arm}.csv.gz'
            assert sha(ledger)==context['ledger_sha256'] and sha(reference_ledger)==old['context']['ledger_sha256']
            assert gzip.decompress(ledger.read_bytes())==gzip.decompress(reference_ledger.read_bytes())
            manifest=read(OUT/'bundles'/model/'receipt.json')
            assert len(manifest['members'])==80 and sha(OUT/'bundles'/model/'files.tar.gz')==manifest['sha256']
        for field in ('export','checkpoint'):
            path=group/Path(spec[field]['path']).name
            assert sha(path)==spec[field]['sha256'] and path.stat().st_size==spec[field]['bytes']
        assert min((row['select_event_equal_mae_s'],row['epoch']) for row in history)==(spec['best'],spec['best_epoch'])
        same_history=True
        rng=np.random.default_rng(int(seed))
        for record,baseline in zip(history,original,strict=True):
            assert record['total']==95921 and record['steps']==1499 and record['interior']==(95921 if arm=='A' else 77053)
            assert record['order_sha256']==hashlib.sha256(rng.permutation(95921).astype('<i8').tobytes()).hexdigest()
            assert all(record[field]==baseline[field] for field in ('order_sha256','feature_row_sha256','epoch','steps','total','interior'))
            same_history &= all(record[field]==baseline[field] for field in ('train_ce','select_event_equal_mae_s'))
            rows.append(dict(model=model,variant=variant,arm=arm,seed=int(seed),width=46 if variant=='C' else 41,
                             parameters=26369 if variant=='C' else 26209,**record,best_epoch=spec['best_epoch'],best_val_s=spec['best'],
                             selected=spec['best_epoch']==record['epoch'],selection='restricted_A_dev_select',
                             selected_checkpoint_sha256=spec['checkpoint']['sha256'],selected_export_sha256=spec['export']['sha256']))
        checks[model]=dict(best_epoch=spec['best_epoch'],best_val_s=spec['best'],order_all_epochs_exact=True,
                           ledger_content_matches_113=True if final or variant=='C_no_time' else None,export_sha256=spec['export']['sha256'])
        if variant=='C_no_time':
            checks[model].update(EXP113_best_epoch=old['best_epoch'],EXP113_best_val_s=old['best'],
                exact_epoch_and_value=(old['best_epoch'],old['best'])==(spec['best_epoch'],spec['best']),
                exact_all_epoch_losses_and_scores=same_history,exact_export_bytes=old['export']['sha256']==spec['export']['sha256'])
    if final:
        assert len(rows)==480 and sum(row['selected'] for row in rows)==12
        pd.DataFrame(rows).to_csv(OUT/'E8_T4_full_C_training_logs.csv',index=False)
        raw=[json.loads(line) for line in (OUT/'train.log').read_text().splitlines() if line.startswith('{"name":')]
        assert len(raw)==480
        index={(item['name'],item['epoch']):item for item in raw}
        for row in rows:
            item=index[row['model'],row['epoch']]
            for field in ('train_ce','select_event_equal_mae_s','order_sha256','seconds'):
                assert item[field]==row[field]
        write('selection_checks.json',checks)
    return checks


def assemble():
    job=read(OUT/'inference_job.json')['job']
    cpu=OUT/'cpu_results'/job
    gpu=OUT/'gpu_predictions'
    old=OUT/'replay_1432325'
    reports=[read(root/'receipt.json') for root in (cpu,gpu,old)]
    assert all(info['status']=='COMPLETE' and info['script']==sha(HERE/'infer.py') for info in reports)
    assert reports[0]['exports']==reports[1]['exports']=={name:read(OUT/'science'/name/'selection.json')['export']['sha256'] for name in MODELS}
    assert all(report['batch']==64 for report in reports)
    output=OUT/'predictions'
    output.mkdir(exist_ok=True)
    arrays={model:{} for model in MODELS}
    sensitivity=[]
    legacy_differences=[]
    checks=[]
    bindings=read(OUT/'bindings.json')
    for panel,count in zip(PANELS,COUNTS,strict=True):
        native=panel in ('CRLBD_A','CRLBD_B','BR')
        source=gpu if native else cpu
        for root,report in zip((cpu,gpu,old),reports,strict=True):
            if not native and root==gpu:
                continue
            proof=report['panels'][panel]
            assert proof['windows']==count and proof['binding']==bindings[panel]
            assert proof['sha256']==sha(root/f'{panel}.npz')
        frame=pd.read_parquet(DETAIL/bindings[panel]['filename'])
        weights=frame.weight.to_numpy()
        label=frame.p_rel_ns.to_numpy()
        with np.load(source/f'{panel}.npz') as saved,np.load(cpu/f'{panel}.npz') as replay,np.load(old/f'{panel}.npz') as old_picks:
            assert sorted(saved.files)==sorted(replay.files)==sorted(MODELS)
            for model in MODELS:
                values=saved[model]
                assert values.shape==(count,) and values.dtype.kind in 'iu' and np.all((values>=0)&(values<=3000))
                arrays[model][panel]=values
                if native:
                    evidence=reports[0]['panels'][panel]['checks'][model]
                    assert evidence['pass_gate'] and (evidence['pick_flips']==0 or evidence['max_abs_logit_diff']<1e-4)
                    flips=np.flatnonzero(replay[model]!=values)
                    assert flips.tolist()==evidence['flipped_indices']
                    checks.append(dict(panel=panel,model=model,representative=512,full_windows=count,**evidence))
                    err_cpu=np.abs(replay[model].astype('i8')*10000000-label)/1e9
                    err_gpu=np.abs(values.astype('i8')*10000000-label)/1e9
                    sensitivity.append(dict(panel=panel,model=model,pick_flips=len(flips),MAE_cpu_minus_gpu_s=float(weights@(err_cpu-err_gpu))))
                if model in old_picks.files:
                    with np.load(OLD/'predictions'/(model+'.npz')) as baseline:
                        original=baseline[panel]
                    for index in np.flatnonzero(old_picks[model]!=original):
                        legacy_differences.append(dict(panel=panel,model=model,index=int(index),old_sample=int(original[index]),replayed_sample=int(old_picks[model][index])))
    assert len(checks)==36
    hashes={}
    for model,panels in arrays.items():
        target=output/(model+'.npz')
        np.savez_compressed(target,**panels)
        hashes[model]=sha(target)
    bridge=dict(status='PASS',rule='For every model x representative panel: 0 flips OR max absolute logit difference < 1e-4.',
        representative='512 evenly spaced indices per panel in frozen order, batch 64',
        logits_compared=len(checks)*512*250,picks_compared=len(checks)*512,max_abs_logit_diff=max(item['max_abs_logit_diff'] for item in checks),
        representative_flips=sum(item['pick_flips'] for item in checks),all_picks_compared=sum(item['full_windows'] for item in checks),
        all_pick_flips=sum(item['all_window_flips'] for item in checks),details=checks,sensitivity=sensitivity,
        historical_checkpoint_replay=dict(job='1432325',picks=sum(COUNTS)*6,flips=legacy_differences),
        cpu_job=job,cpu_runtime=reports[0]['runtime'],cpu_receipt=sha(cpu/'receipt.json'),gpu_receipt=sha(gpu/'receipt.json'))
    write('E8_bridge_check.json',bridge)
    write('prediction_manifest.json',dict(models=hashes,order=bindings,sources={panel:'T4' if panel in ('CRLBD_A','CRLBD_B','BR') else 'hpc' for panel in PANELS}))
    return bridge


def environment(checks,bridge):
    current=read(OUT/'runtime.json')
    ref_dir=OLD/'runtime/inst_9e62c0c20b1fcdbf'
    previous=read(ref_dir/'science/pilot.json')['runtime']
    for arm in 'AB':
        assert previous==read(OLD/'evidence/witness'/f'C_no_time_{arm}.json')['runtime']
    previous.update(gpu='Tesla T4',CUBLAS_WORKSPACE_CONFIG=':4096:8',cudnn_benchmark=False,cudnn_deterministic=True,
        matmul_tf32=False,cudnn_tf32=False,train_sha256=read(ref_dir/'science/pilot.json')['source'],
        seeds=list(SEEDS),scaler_sha256=read(OUT/'input_manifest.json')['base']['files']['scaler.npz'])
    fields={name:dict(E8=value,EXP113=previous.get(name),comparison='not recorded' if name not in previous else 'match' if previous[name]==value else 'different') for name,value in current.items()}
    assert current['train_sha256']==previous['train_sha256'] and current['wrapper_sha256']==sha(HERE/'gpu.py')
    for name in ('CUBLAS_WORKSPACE_CONFIG','deterministic','AMP','TF32','cudnn_deterministic','cudnn_benchmark'):
        assert current[name]==previous[name]
    release=read(OUT/'release.json')
    assert release['verified_removed'] is True
    receipt_path=sorted((OUT/'transport').glob('release_*.json'))[-1]
    assert read(receipt_path)==release
    release['receipt_observed_utc']=pd.Timestamp(int(receipt_path.stem.split('_')[-1]),unit='ns',tz='UTC').isoformat()
    release['instance_id']='inst_2b752818db68fecc'
    release['agent']='esin-v2-e8-t4'
    heartbeats=[read(path) for path in sorted((OUT/'transport').glob('heartbeat_*.json'))]
    assert all(row['instance_id']=='inst_2b752818db68fecc' for row in heartbeats)
    for arm in 'AB':
        for number in range(5):
            name=arm+str(number)
            assert read(OUT/'transfer'/name/'verified.json')['files']==read(OUT/'input_manifest.json')[name]['files']
    pilot=read(OUT/'science/pilot.json')
    assert pilot['passed'] and all(row['exact'] and row['scale_exact'] and row['updates']==66 for row in pilot['variants'].values())
    write('E8_runtime_environment.json',dict(instance_id='inst_2b752818db68fecc',owner='esin-v2-e8-t4',tier='paid',account_id='acct_13d7261bcd5bf2fb',
        claimed_at='2026-12-19T18:27:43.505Z',ccu_reserve_floor=30,preflight_balance=306.15,hardware_type='t4',drive_fuse=False,
        original_instance='inst_9e62c0c20b1fcdbf',original_pilot_sha256=sha(ref_dir/'science/pilot.json'),
        sources='EXP-113 pilot + both witnesses; T4 model from experiment record; deterministic flags from pinned train.py and frozen.configure; missing historical values are unknown, not matches.',
        comparison=fields,runtime=current,pilot=pilot,runs=checks,automated_heartbeat_count=len(heartbeats),
        seed_check=dict(model='C_no_time_A_20261106',first_different_training_loss_epoch=2,first_different_validation_epoch=7,
                        decision='Retrain all 6 no-time runs on this instance; do not substitute historical results.'),
        inputs=dict(shards_per_arm=110,verified_C46_files=220,raw=read(OUT/'CRLBD_raw/exit.json'),manifest_sha256=sha(OUT/'input_manifest.json')),
        logs=dict(epochs=480,raw_sha256=sha(OUT/'train.log'),all_epoch_bundles_verified=True),
        bridge={field:value for field,value in bridge.items() if field not in ('details','sensitivity')},colab_release=release))


if __name__=='__main__':
    if '--progress' in sys.argv:
        print(json.dumps(training(False),indent=2))
    else:
        checked=training()
        result=assemble()
        environment(checked,result)
        print('PASS',len(checked),result['max_abs_logit_diff'],result['all_pick_flips'])
