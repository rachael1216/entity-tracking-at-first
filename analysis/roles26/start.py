from pathlib import Path
import os,sys,time,subprocess,json,hashlib
os.environ.update(HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',HF_HUB_DOWNLOAD_TIMEOUT='130',TOKENIZERS_PARALLELISM='false')
def log(*x):print(time.strftime('%H:%M:%S'),*x,flush=True)
def check(n):
 for i in range(3):
  log('Fetching',n,i+1)
  if subprocess.call([sys.executable,'install_models.py',n])==0:return True
  time.sleep(8)
 return False
if __name__=='__main__':
 for n,d in json.loads(Path('manifest.json').read_text()).items():
  assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==d,n
 for name in sys.argv[1:] or ['large','q7','tulu']:
  if all(Path('out',name+'_'+a+'.json.gz').exists() for a in ['patch','rank','probe','free']):continue
  if not Path(name+'.ok').exists() and not check(name):
   log('FETCH_FAILED',name);continue
  log('Running',name)
  code=subprocess.call([sys.executable,'-u','infer.py',name])
  if code:log('RUN_FAILED',name,code)
 log('FINISHED')
