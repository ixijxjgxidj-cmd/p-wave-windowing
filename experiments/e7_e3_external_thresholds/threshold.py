from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
for part in ['0','3']:
    subprocess.run([sys.executable,'-B','-u',str(root/'scoring.py'),'E3',part],check=True)
subprocess.run([sys.executable,'-B','-u',str(root/'assemble.py')],check=True)
print('Completed threshold job',os.environ['SLURM_JOB_ID'])
