"""Rerun the stored-witness validation and matrix-level analyses, not the optimizer."""
from pathlib import Path
import subprocess,sys
p=Path(__file__).resolve().parent
for name in ('analyze_extension.py','correlation_ci.py'):
    subprocess.run([sys.executable,str(p/name)],cwd=p,check=True)
print('Extension witness and analysis audit completed.')
