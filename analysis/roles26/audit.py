"""Independent keyed checks on the archived predictions and current data."""
from pathlib import Path
import csv, hashlib, re, gzip, json, sys
import numpy as np
from collections import Counter
def get(p):return json.loads(Path(p).read_bytes())
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
M=get('manifest.json')
for f,d in M.items(): assert digest(f)==d
D=get('stories.json')
S=get('split.json')
frames=[set(S[k]) for k in ['selected','train','hold']]
assert [len(a) for a in frames]==[21,75,32] and set.union(*frames)==set(range(128))
source=Path(__file__).resolve().parents[2]
if (source/'github').is_dir():source=source/'github'
archive={}
for line in (source/'data/records/large_order_A.jsonl').read_text().splitlines():
 d=json.loads(line)
 k='%03d'%d['i']+d['l'][1:3]+d['l'][0]+d['l'][3:]+str(d['k'])
 if k[:-1] in D:
  assert k not in archive
  archive[k]=int(np.argmax(d['scores']))
assert len(archive)==12288
O=sorted({k[:5] for k in D})
def fits(pred):
 a,b,c,h=[],[],[],[]
 for o in O:
  ok=[True]*4
  for order in ['xx','xy','yx']:
   for g in '01':
    k=o+'L'+order+g
    _,_,p,f,s,_,y=D[k]
    wanted=f if order[0]=='x' else s
    assert y==(f if order=='xy' else s)
    ok[0]&=pred[k+'0']==wanted
    ok[1]&=pred[k+'2']==wanted
    ok[2]&=pred[k+'1']==y
    ok[3]&=pred[k+'0']==pred[k+'2']==p
  for j,x in enumerate([a,b,c]):
   if all(ok[:j+1]):x.append(o)
  if ok[2] and ok[3]:h.append(o)
 return a,b,c,h
sets=fits(archive)
assert list(map(len,sets[:3]))==[77,47,39] and sets[2]==S['cases']
def win(z):return z.index(max(z))
def ties(z):return z.count(max(z))>1
def gen(x):
 u=[i for i,w in enumerate(S['rooms']) if w in re.findall('[a-z]+',x.lower())]
 return u[0] if len(u)==1 else -1
def check(t):
 stats=get(t+'_measures.json')
 def read(name):
  obj=json.loads(gzip.decompress(Path('out',t+'_'+name+'.json.gz').read_bytes()))
  assert obj['tag']==t and obj['mode']==name and obj['weights']==get('weights.json')[t]
  for k,f in [('plan','PLAN.md'),('split','split.json'),('stories','stories.json'),('code','infer.py')]:assert obj[k]==M[f]
  return obj['data']
 z=read('rank')
 assert set(z)==set(archive)|{k+'c' for k in D if k[6:]=='xx0'}
 assert np.isfinite(np.array(list(z.values()))).all()
 v={k:win(x) for k,x in z.items()}
 a,b,c,h=fits(v)
 selected=set(sets[2])
 for u,s in [('selected',selected),('all',set(O)),('control',set(S['control']))]:
  x=stats['rank'][u]
  assert [len(set(i)&s) for i in [a,c,h]]==[x[k] for k in ['initial112','follow','correct']]
 def no_tie(o):return not any(ties(z[k]) for k in keys[o])
 keys={o:[k for k in archive if k.startswith(o+'L')] for o in O}
 n=[len(set(c)&selected),len(set(c)-selected),len(selected-set(c))]
 ans=dict(archive_counts=list(map(len,sets)),counts=list(map(len,[a,b,c,h])),retained_new_lost=n,retained_strict=sum(no_tie(o) for o in selected&set(c)),strict=sum(map(no_tie,c)),ties=sum(ties(x) for x in z.values()),different_from_archive=sum(archive[k]!=v[k] for k in archive),lost_keys={o:[k for k in keys[o] if archive[k]!=v[k]] for o in sorted(selected-set(c))})
 if 'patch' in stats:
  ans['patch']={}
  for layer,pairs in read('patch').items():
   assert set(pairs)=={o+'Lxx'+n+q for o in S['cases']+S['control'] for n in '01' for q in '12'}
   assert all(set(x)=={'time','swap','self','local'} for x in pairs.values())
   ans['patch'][layer]={}
   for u,s in [('selected',selected),('control',set(S['control']))]:
    x=stats['patch'][layer+'_'+u]; checks=[];cnt=Counter()
    for k in sorted(pairs):
     if k[:5] not in s or k[-1]=='1':continue
     p,f,g,r=D[k[:-1]][2:6]
     i,j=pairs[k],pairs[k[:-1]+'1']
     def diff(d,a,b,l,h):return (d[a][l]-d[b][l])-(d[a][h]-d[b][h])
     checks.append((diff(i,'time','self',g,f),diff(j,'time','self',f,g),diff(i,'local','swap',p,r),diff(j,'local','swap',p,r)))
     cnt['exchange']+=tuple(map(win,[i['self'],j['self'],i['time'],j['time']]))==(f,g,g,f)
     cnt['content']+=tuple(map(win,[i['local'],i['swap'],j['local'],j['swap']]))==(p,r,g,g)
     cnt['mismatch']+=int(win(i['self'])!=v[k])+int(win(j['self'])!=v[k[:-1]+'1'])
     cnt['self_12']+=int((win(i['self']),win(j['self']))==(f,g))
     cnt['self_P2']+=int((win(i['self']),win(j['self']))==(p,g))
     cnt['self_P2_to_2P']+=int((win(i['self']),win(j['self']),win(i['time']),win(j['time']))==(p,g,g,p))
     cnt['local_P2']+=int((win(i['local']),win(j['local']))==(p,g))
     cnt['matched_gain']+=int(win(i['self'])!=p and win(i['local'])==p)
     cnt['matched_loss']+=int(win(i['self'])==p and win(i['local'])!=p)
    for name,value in zip(['before_time_effect','end_time_effect','before_content_effect','end_content_effect'],np.mean(checks,axis=0)):
     assert abs(value-x[name][0])<.000006
    assert cnt['exchange']==x['time_flip_pair_n'] and cnt['content']==x['joint_content_n']
    ans['patch'][layer][u]=dict(cnt)
 if 'readout' in stats:
  for site,obj in read('probe').items():
   assert set(obj['keys'])=={o+'Lxx'+n+q for o in O if int(o[:3]) not in frames[1] for n in '01' for q in '12'}
   assert np.shape(obj['permuted'])==(848,100,4)
   sc=dict(zip(obj['keys'],obj['scores']))
   for part,ids in [('selected',frames[0]),('control',frames[2])]:
    for q in '21':
     x=stats['readout'][site+'_'+part+'_'+q];correct=pos=0
     for i in ids:
      for n in '01':
       ks=['%03d'%i+o+'Lxx'+n+q for o in ['00','01','10','11']]
       p,r=D[ks[0][:-1]][2::3]
       correct+=sum(win(sc[k])==D[k[:-1]][2] for k in ks)
       d=[sc[k][p]-sc[k][r] for k in ks]
       pos+=int(d[0]+d[3]>d[1]+d[2]+1e-10)
     assert x['onset_n']==correct and x['cross_n']==pos,(site,q,x['cross_n'],pos)
 if 'route' in stats:
  free={k:gen(x) for k,x in read('free').items()}
  assert len(free)==2560
  for mode,r in [('rank',v),('free',free)]:
   obs=Counter()
   for o in O:
    for n in '01':
     k=o+'Lxx'+n; p=D[k][2]
     end=r[k+'1']==D[k][6]
     pre=r[k+'0']==p
     post=r[o+'Lxx0c']==p
     obs['joint']+=int(pre and end);obs['gain']+=int(post and not pre and end)
     obs['loss']+=int(pre and not post and end)
     obs['both']+=int(post and end)
     obs['invalid_end']+=int(r[k+'1']==-1)
     obs['first_pair']+=int(r[k+'0']==D[k][3] and end)
     obs['selected_first_pair']+=int(o in selected and r[k+'0']==D[k][3] and end)
     obs['repair_first_pair']+=int(post and r[k+'0']==D[k][3] and end)
    assert D[o+'Lxx0'][0].split(' Next,')[0]==D[o+'Lxx1'][0].split(' Next,')[0]
   x=stats['route'][mode+'_all']
   assert [obs[k] for k in ['joint','gain','loss','both']]==[x['joint'],x['cut']['gain'],x['cut']['loss'],x['cut']['joint']]
   ans[mode]=dict(obs)
 print(t,ans['counts'],ans['retained_new_lost'],ans['ties'])
 Path(t+'_audit.json').write_text(json.dumps(ans,indent=2)+'\n')
if __name__=='__main__':
 for tag in sys.argv[1:] or ['large','q7','tulu']:check(tag)
