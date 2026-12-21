from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from pool import OUT, HERE, HPC, INSTANCE, OWNER, call, execute, get, upload, heartbeat, log
from watch import MODELS, STATUS, preserve, mirror, sha


def read(path):
    return json.loads(path.read_bytes())


def collect(label):
    folder=OUT/'bundles'/label
    folder.mkdir(exist_ok=True,parents=True)
    marker=folder/'verified.json'
    if marker.is_file():
        assert sha(folder/'files.tar.gz')==read(marker)['sha256']
        return
    remote='bundles/'+label+'/'
    receipt=folder/'receipt.json'
    if not receipt.exists():
        message=execute(f'if test -f bundles/{label}/receipt.json; then echo BUNDLED {label}; else python -Bu bundle.py {label}; fi')
        assert 'BUNDLED '+label in message,message
        receipt.write_bytes(get(remote+'receipt.json'))
    meta=read(receipt)
    def part(name):
        for attempt in range(4):
            try:
                data=get(remote+name)
                assert hashlib.sha256(data).hexdigest()==meta['parts'][name]
                return data
            except Exception:
                if attempt==3:
                    raise
                time.sleep(5)
    with ThreadPoolExecutor(5) as pool:
        raw=b''.join(pool.map(part,sorted(meta['parts'])))
    assert len(raw)==meta['bytes'] and hashlib.sha256(raw).hexdigest()==meta['sha256']
    target=folder/'files.tar.gz'
    target.write_bytes(raw)
    paths=[target,receipt]
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        assert sorted(archive.getnames())==sorted(meta['members'])
        for item in archive:
            source=archive.extractfile(item).read()
            assert item.isfile() and hashlib.sha256(source).hexdigest()==meta['members'][item.name]
            path=OUT/item.name
            assert path.resolve().is_relative_to(OUT.resolve()) and '\\' not in item.name
            if path.exists():
                assert sha(path)==meta['members'][item.name],item.name
            if label=='evidence':
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(source)
                paths.append(path)
    if label!='evidence':
        assert len(meta['members'])==80
    hashes=mirror(paths)
    marker.write_text(json.dumps(dict(sha256=meta['sha256'],paths=hashes,count=len(meta['members'])),indent=2))
    print('saved',label,meta['bytes'],len(meta['members']),flush=True)


def ssh(command):
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','LogLevel=ERROR','hpc','cd '+HPC+' && '+command],check=True,capture_output=True,timeout=150)
    return result.stdout.decode().strip()


def train_finished():
    state=json.loads(execute(STATUS))
    assert set(state['done'])==set(MODELS) and sum(state['epochs'].values())==480 and state['BR']
    assert state['states']['launch']==0 and state['states']['train']==0 and state['states']['rebuild']==0
    return state


def run_gpu():
    train_finished()
    status=execute('''if test -e gpu.exit; then cat gpu.exit; elif test -e gpu.log; then echo running; else (nohup bash -c 'python -Bu infer.py gpu; echo $? > gpu.exit' > gpu.log 2>&1 < /dev/null & echo launched); fi''').strip()
    print('GPU inference',status,flush=True)
    for _ in range(40):
        if status=='0':
            break
        if status=='1':
            raise RuntimeError(execute('tail -12 gpu.log'))
        time.sleep(20)
        status=execute('if test -f gpu.exit; then cat gpu.exit; else echo running; fi').strip()
    assert status=='0'
    collect('evidence')


def run_cpu():
    path=OUT/'inference_job.json'
    if not path.exists():
        assert all((OUT/'transport'/(model+'.verified.json')).exists() for model in MODELS)
        assert (OUT/'bundles/evidence/verified.json').is_file()
        assert read(OUT/'gpu_predictions/receipt.json')['script']==sha(HERE/'infer.py')
        job=ssh('sbatch --parsable -p comp -n 1 -c 12 -t 00:35:00 -J E8infer -o %x_%j.log --wrap="bash comp.sh infer.py cpu"')
        assert job.isdigit()
        path.write_text(json.dumps(dict(job=job)))
    job=read(path)['job']
    for count in range(64):
        if count and count%26==0:
            heartbeat('E8 all 12 trained and safely mirrored; awaiting cross-device checks, job '+job)
        value=ssh(f'sacct -n -P -j {job} -X -o State,ExitCode,Elapsed; tail -3 E8infer_{job}.log 2>/dev/null || true')
        print('Slurm',job,value,flush=True)
        if 'COMPLETED|0:0' in value:
            break
        assert not any(word in value for word in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY']),value
        time.sleep(25)
    assert 'COMPLETED|0:0' in value
    receipt=OUT/'cpu_results'
    receipt.mkdir(exist_ok=True)
    subprocess.run(['scp','-q','-o','BatchMode=yes','-r',f'hpc:{HPC}/cpu_results/{job}',str(receipt)],check=True,timeout=180)
    result=read(receipt/job/'receipt.json')
    assert result['status']=='COMPLETE' and result['exports']==read(OUT/'gpu_predictions/receipt.json')['exports']
    for panel,meta in result['panels'].items():
        assert sha(receipt/job/(panel+'.npz'))==meta['sha256']
        if panel in ['BR','CRLBD_A','CRLBD_B']:
            assert all(meta['checks'][model]['pass_gate'] for model in MODELS)
    assert len(result['panels'])==5
    log('slurm',dict(job=job,result=value))


def release():
    for model in MODELS:
        for name,digest in read(OUT/'transport'/(model+'.verified.json')).items():
            assert sha(OUT/name)==digest
    for name in [*MODELS,'evidence']:
        marker=read(OUT/'bundles'/name/'verified.json')
        assert all(sha(OUT/relative)==digest for relative,digest in marker['paths'].items())
    receipt=OUT/'release.json'
    if receipt.exists():
        assert read(receipt)['verified_removed'] is True
        return
    for _ in range(3):
        result=call('colab_release',note='E8 T4 12/12, all 480 checkpoints, logs, selected exports and GPU checks verified on local and hpc. No FUSE.')
        allowed=('instance_id','state','verified_removed','released_at','ccu_balance','ccu_updated','estimated_ccu_used','hardware_type','owner_agent','last_heartbeat_at','claimed_at','account_id')
        safe={key:result[key] for key in allowed if key in result}
        log('release',safe)
        if safe.get('verified_removed') is True:
            receipt.write_text(json.dumps(safe,indent=2))
            print('released',safe,flush=True)
            return
    raise RuntimeError('Release unverified; check pool')


def follow():
    started=time.monotonic()
    upload('bundle.py',(HERE/'bundle.py').read_bytes())
    while time.monotonic()-started < 5*3600:
        for name in MODELS:
            if (OUT/'transport'/(name+'.verified.json')).exists():
                for attempt in range(4):
                    try:
                        collect(name)
                        break
                    except (RuntimeError,subprocess.SubprocessError) as error:
                        print('backup retry',name,attempt,type(error).__name__,flush=True)
                        if attempt==3:
                            raise
                        time.sleep(10+10*attempt)
        latest=sorted((OUT/'transport').glob('status_*.json'))[-1]
        state=read(latest)
        assert not any(state['states'].values()) and time.time()-latest.stat().st_mtime<420
        if state['states'].get('launch')==0:
            for name in MODELS:
                if not (OUT/'transport'/(name+'.verified.json')).exists():
                    time.sleep(90)
                if not (OUT/'transport'/(name+'.verified.json')).exists():
                    preserve(name)
                collect(name)
            heartbeat('E8 480 epochs safely mirrored; full T4 CRLBD and BR inference + CPU numerical bridge')
            run_gpu()
            run_cpu()
            release()
            return
        time.sleep(45)
    raise TimeoutError('E8 finish time bound reached')


if __name__=='__main__':
    if len(sys.argv)==1:
        follow()
    else:
        for arg in sys.argv[1:]:
            {'gpu':run_gpu,'cpu':run_cpu,'release':release}[arg]()
