import os
import sys
import runpy
import time
import json
from pathlib import Path
from importlib.metadata import version

root = Path(__file__).resolve().parent
phase = root.parents[1] / 'JEPA_ESIN_T3_20261217/phase_run'
sys.path[:0] = [str(root), str(phase), str(phase / 'vendor')]
assert Path.cwd() == root and os.environ['SLURM_JOB_PARTITION'] == 'comp'
receipt = root / 'runtime' / os.environ['SLURM_JOB_ID'] / 'run.json'
info = dict(start=time.time(), argv=sys.argv, python=sys.executable, node=os.uname().nodename,
            cpu=next(line.split(':')[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
            env={key: os.getenv(key) for key in ['LD_LIBRARY_PATH','ATEN_CPU_CAPABILITY','ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA','MKL_ENABLE_INSTRUCTIONS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','SLURM_JOB_ID','SLURM_JOB_NAME','SLURM_JOB_PARTITION','SLURM_CPUS_PER_TASK']})
prior = json.loads((phase / 'preflight.json').read_text())
info['packages'] = {name: version(name) for name in prior['packages']}
receipt.write_text(json.dumps(info, indent=2))
print(info)
assert info['python'] == prior['python'] and info['packages'] == prior['packages']
sys.argv = sys.argv[1:]
runpy.run_path(str(root / sys.argv[0]), run_name='__main__')
info.update(end=time.time(), completed=True)
receipt.write_text(json.dumps(info, indent=2))
