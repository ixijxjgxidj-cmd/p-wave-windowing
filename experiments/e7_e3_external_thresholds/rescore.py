from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for part in ['0','3']:
    subprocess.run([sys.executable,'-B','-u',str(root/'scoring.py'),'E7',part],check=True)
