from pathlib import Path
import subprocess
import sys
import os

root = Path(__file__).resolve().parent
os.chdir(root)
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[key] = '1'

### Paired estimates and error types
for name in ['estimates', 'attribution', 'opportunities', 'map_analysis', 'map_margins', 'glm']:
    print(name, flush=True)
    subprocess.run([sys.executable, '-B', 'analysis/' + name + '.py'], check=True)

### Human comparison
for name in ['record_check', 'paired', 'glm_answers', 'score_fields']:
    subprocess.run([sys.executable, '-B', 'analysis/' + name + '.py'], check=True)
subprocess.run([sys.executable, '-B', 'analysis/readers.py'], check=True)
subprocess.run([sys.executable, '-B', 'appendix/verify.py'], check=True)

### Two moves
for step in ['build', 'analyze', 'crossed', 'resolver', 'audit', 'cases', 'paired', 'overview']:
    subprocess.run([sys.executable, '-B', step + '.py'], cwd=root / 'analysis' / 'roles26', check=True)

### Visit and mention order
subprocess.run([sys.executable, '-B', 'reanalysis/order.py'], check=True)
for step in ['build', 'audit', 'verify', 'checks', 'contrast']:
    subprocess.run([sys.executable, '-B', step + '.py'], cwd=root / 'analysis' / 'chron26', check=True)

### Clause position and reference
for step in ['build', 'analyze', 'shared', 'verify']:
    subprocess.run([sys.executable, '-B', step + '.py'], cwd=root / 'analysis' / 'syntax26', check=True)
