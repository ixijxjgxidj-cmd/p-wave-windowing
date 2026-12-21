import json
from pathlib import Path
import subprocess

import pandas as pd
import pymupdf
from verify_local import E7,E3,ROOT,WORK,read,sha

JOBS = ['1427693','1428021','1428435','1428614','1429596','1429896','1430596','1432293','1432482']
query = f'sacct -X -j {",".join(JOBS)} -o JobID,JobName%24,State,ExitCode,AllocCPUS,Elapsed -P'
result = subprocess.run(['ssh','-o','BatchMode=yes','-o','LogLevel=ERROR','hpc',query],capture_output=True,check=True,text=True)
lines = result.stdout.strip().splitlines()
jobs = [dict(zip(lines[0].split('|'),line.split('|'),strict=True)) for line in lines[1:]]
assert {job['JobID'].split('_')[0] for job in jobs}==set(JOBS)
for job in jobs:
    if job['JobID'].startswith('1428614'):
        assert job['State'].startswith('CANCELLED') and job['AllocCPUS']=='0'
    else:
        assert job['State']=='COMPLETED' and job['ExitCode']=='0:0',job
assert len([job for job in jobs if job['JobName']=='V2E7_frozen'])==6
expected = {E7:['E7_phasenet_CEED_predictions.parquet','E7_phasenet_PNSN_predictions.parquet','E7_phasenet_external_per_seed.csv',
                'E7_phasenet_external_summary.csv','E7_phasenet_external_bootstrap.csv','E7_Table4_completed_row.csv',
                'E7_phasenet_external_report.md','E7_reference_consistency_check.json'],
            E3:['E3_multithreshold_per_seed.csv','E3_multithreshold_summary.csv','E3_multithreshold_bootstrap.csv','E3_BR_tradeoff_analysis.csv',
                'Fig_E3_multithreshold_curves.pdf','Fig_E3_BR_detection_precision_tradeoff.pdf','E3_multithreshold_report.md','E3_verification.json']}
verification = read(E3/'E3_verification.json')
assert verification['job']=='1432482' and verification['status']=='PASS'
verification['slurm_accounting']=jobs
verification['local_checks'] = dict(all_external_rows_in_manifest_order=True,external_forced_and_threshold_estimates_recomputed=True,
    equal_seed_and_delta_checks=True,strict_quantile_boundary='CEED leading B_20261108 restricted Q95: 28.162 s, exact rational cumulative mass 19/20',
    first_pass='Preserved under E7/initial_stats. E7/1432293 and E3/1432482 supersede first-pass scoring; inference unchanged.',
    scheduling='Earlier submission-limit rejections created no jobs. Pending duplicate 1428614 cancelled before allocation; decoding completed within 1429896.',
    local_scripts={path.name:sha(path) for path in WORK.glob('*.py')})
verified={}
for folder,files in expected.items():
    for name in files:
        path = folder/name
        assert path.is_file() and path.stat().st_size>0
        if name=='E3_verification.json':
            continue
        record = dict(bytes=path.stat().st_size,sha256=sha(path))
        if path.suffix=='.csv':
            frame = pd.read_csv(path)
            assert len(frame)>0
            record.update(rows=len(frame),columns=len(frame.columns))
        elif path.suffix=='.pdf':
            with pymupdf.open(path) as document:
                assert len(document)==1 and 'Training A' in document[0].get_text()
                record.update(pages=1,alignment_sha256=sha(WORK/(path.stem+'.alignment.json')))
        elif path.suffix=='.md':
            assert len(path.read_text(encoding='utf-8'))>2000
        elif path.suffix=='.json':
            assert read(path)['status']=='PASS'
        verified[path.relative_to(ROOT).as_posix()]=record
assert len(verified)==15
verification['local_deliverables_excluding_self']=verified
path=E3/'E3_verification.json'
path.write_text(json.dumps(verification,indent=2,allow_nan=False)+'\n',encoding='utf-8')
verified['E3/E3_verification.json']=dict(bytes=path.stat().st_size,sha256=sha(path))
(WORK/'inventory.json').write_text(json.dumps(verified,indent=2)+'\n',encoding='utf-8')
print('Verified',len(verified),'local artifacts;',len(jobs),'Slurm accounting entries')
