"""Run the frozen inference blocks in sequence on a single Colab accelerator."""
import os,sys,time,subprocess,concurrent.futures
from pathlib import Path
from build import read,digest
os.environ.update(HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_DOWNLOAD_TIMEOUT='180',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
for f,h in read('lock.json').items():assert digest(f)==h
Path('out').mkdir(exist_ok=True)
def fetch(tag):
    if Path(tag+'.ok').exists():return True
    for attempt in range(3):
        print('fetch',tag,attempt,flush=True)
        if subprocess.call([sys.executable,'-u','install_models.py',tag])==0:return True
        time.sleep(5)
    return False
def run(t,*forms):
    print('start',t,*forms,flush=True)
    r=subprocess.call([sys.executable,'-u','score.py',t,*forms])
    if r:print('FAIL',t,r,flush=True)
with concurrent.futures.ThreadPoolExecutor(1) as pool:
    jobs={t:pool.submit(fetch,t) for t in ['q7','tulu','large']}
    for t in ['q7','tulu','large']:
        if jobs[t].result():run(t,'K','C','F')
print('JOB_END',flush=True)
