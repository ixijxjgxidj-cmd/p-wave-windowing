import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2]/'outputs/esin_v2_20261220/E5'
REMOTE = '<HPC_PROJECTS_ROOT>/JEPA_ESIN_V2_20261220/E5'


def ssh(command):
    return subprocess.check_output(['ssh','-o','BatchMode=yes','-o','LogLevel=ERROR','hpc',f'cd {REMOTE} && {command}'],timeout=180)


def fetch(item,folder):
    path = item['path']
    name = Path(path).name
    assert path.startswith(REMOTE+'/') and '..' not in path and name.endswith(('.json','.csv'))
    assert item['bytes']<10_000_000
    target = folder/name
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest()!=item['sha256']:
        incoming = HERE/(name+'.partial')
        subprocess.run(['scp','-q','-o','BatchMode=yes','hpc:'+path,str(incoming)],check=True,timeout=180)
        assert incoming.stat().st_size==item['bytes'] and hashlib.sha256(incoming.read_bytes()).hexdigest()==item['sha256']
        incoming.replace(target)
    return target


def main():
    audit = json.loads(ssh('cat audited.json'))
    independent = json.loads(ssh('cat independent.json'))
    assert independent['max_diff']<2e-12
    stats = json.loads(fetch(json.loads(ssh('cat stats.json')),HERE).read_bytes())
    refs = json.loads(fetch(stats['predictions'],HERE).read_bytes())
    assert len(refs)==108 and stats['max_draw_abs_diff']<2e-12
    dense = json.loads(ssh('cat dense_regions.json'))
    assert dense['max_draw_diff']<2e-12 and len(dense['files'])==3
    files = audit['files']+dense['files']+[item for item in stats['files'] if item['path'].endswith('E5_checkpoint_selection.csv')]
    assert len(files)==9
    for item in files:
        assert Path(item['path']).name.startswith('E5_')
        print(fetch(item,OUT))
    jobs = ssh('ids=$(ls -1 V2E5_*.log | sed -E "s/^.*_([0-9]+).log$/\\1/"|paste -sd,); sacct -n -X -P -j "$ids" -o JobID,JobName,Partition,State,ExitCode,NodeList,Elapsed,AllocCPUS').decode().strip().splitlines()
    ledger = [dict(zip(['id','name','partition','state','exit','node','elapsed','cpus'],row.split('|'))) for row in jobs if row]
    assert all(job['name'].startswith('V2E5_') and job['partition']=='comp' for job in ledger)
    assert all(job['state'] not in ('PENDING','RUNNING','COMPLETING') for job in ledger)
    actual = {job['id'] for job in ledger if job['state']=='COMPLETED' and job['exit']=='0:0'}
    config = json.loads((OUT/'E5_static_dynamic_training_config.json').read_bytes())
    required = {row['job'] for row in refs+config['runs']} | {dense['job'],independent['job'],audit['job'],stats['job'],config['calibration']['job'],config['parent_proof']['job'],config['dense_proof']['job']}
    assert required<=actual, required-actual
    receipt = dict(remote=REMOTE,sha256_matched=files,slurm=ledger,stats=stats,audit_job=audit['job'],independent=independent,dense_actual=dense,
                   required_jobs_successful=sorted(required),prediction_records=len(refs),
                   reference_checks=sum(item['reference'] is not None for item in refs))
    (HERE/'transport.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
