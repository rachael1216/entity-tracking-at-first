"""Summarize all paired prompts. Run from this directory after inference."""
from functools import lru_cache
from pathlib import Path
import sys,gzip,json,hashlib,collections,itertools,csv,re
import numpy as np
def read(n):return json.loads(Path(n).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
S=read('split.json');stories=read('stories.json')
R=S['rooms']
J=sorted(k[:5] for k in stories if k[5:]=='Lxx0')
assert len(J)==512
C=S['cases'];U=S['control']
assert len(set(k[:3] for k in C))==21
ALL={'selected':C,'control':U,'all':J}
@lru_cache(maxsize=5)
def draws(n):return np.random.default_rng(26039).integers(n,size=(10000,n))
def boot(a,ids):
 z=np.array(a,dtype='float64')
 groups,idx=np.unique(ids,return_inverse=True)
 cnt=np.bincount(idx);tot=np.bincount(idx,weights=z)
 sample=draws(len(cnt))
 interval=np.quantile(tot[sample].sum(1)/cnt[sample].sum(1),[.025,.975])
 return np.round([z.mean(),*interval],5).tolist()
def table(f,rows):
 with open(f,'w') as g:
  o=csv.DictWriter(g,fieldnames=rows[0].keys());o.writeheader();o.writerows(rows)
def label(s):
 a={i for i,w in enumerate(R) if re.search(r'\b'+w+r'\b',s.lower())}
 return a.pop() if len(a)==1 else -1
def load(t,k):
 f=Path('out',t+'_'+k+'.json.gz')
 z=json.loads(gzip.decompress(f.read_bytes()))
 assert z['weights']==read('weights.json')[t]
 for field,name in [('stories','stories.json'),('plan','PLAN.md'),('split','split.json')]:
  assert z[field]==sha(name)
 return z['data']
def role(k,v):
 a=stories[k[:-1]]
 return 'P12B'[[a[2],a[3],a[4],a[5]].index(v)] if v!=-1 else 'X'
def sig(v,o,q):
 out=''
 for m in ['xx','xy','yx']:
  a=[role(k,v[k]) for k in [o+'L'+m+n+str(q) for n in '01']]
  out+=a[0] if len(set(a))==1 else '.'
 return out
def behavior(t):
 r=load(t,'rank')
 assert len(r)==13312
 v={k:int(np.argmax(x)) for k,x in r.items()}
 rows=[];stats={}
 for o in J:
  a,b,e=[sig(v,o,q) for q in [0,2,1]]
  rows.append(dict(opening=o,frame=int(o[:3]),selected=int(o in C),at_first=a,before=b,end=e,follow=int(a==b=='112' and e=='212'),correct=int(a==b=='PPP' and e=='212')))
 table(t+'_patterns.csv',rows)
 for group,opens in ALL.items():
  z=[q for q in rows if q['opening'] in opens]
  f=[u+'Lxx'+n for u in opens for n in '01']
  h=[u[:3] for u in f]
  def err(x,q):return role(x+str(q),v[x+str(q)])
  def m(x,q):
   a=r[x+str(q)];return a[stories[x][4]]-a[stories[x][3]]
  stats[group]=dict(n=len(z),frames=len(set(h)),follow=sum(q['follow'] for q in z),correct=sum(q['correct'] for q in z),initial112=sum(q['at_first']=='112' for q in z),before112=sum(q['before']=='112' for q in z),end212=sum(q['end']=='212' for q in z),nxx=len(f),xx={q:dict(collections.Counter(err(x,q) for x in f)) for q in '021'},xx_pair=dict(collections.Counter(err(x,2)+err(x,1) for x in f)),shift=boot([m(x,1)-m(x,2) for x in f],h),ties=sum(r[x+q].count(max(r[x+q]))>1 for x in f for q in '021'),rate=boot([q['follow'] for q in z],[q['frame'] for q in z]))
 return stats
def route(t):
 rank={k:int(np.argmax(x)) for k,x in load(t,'rank').items()}
 free={k:label(x) for k,x in load(t,'free').items()}
 out={};rows=[]
 for mode,v in [('rank',rank),('free',free)]:
  for group,opens in ALL.items():
   f=[u+'Lxx'+n for u in opens for n in '01'];h=[u[:3] for u in f]
   p=np.array([stories[u][2] for u in f])
   start=np.array([v[u+'0'] for u in f]);end=np.array([v[u+'1'] for u in f])
   cut=np.array([v[u[:8]+'0c'] for u in f])
   ok=end==np.array([stories[u][6] for u in f])
   s=start==p
   z={'n':len(f),'last':int(ok.sum()),'invalid':int((start==-1).sum()),'invalid_cut':int((cut==-1).sum()),'initial':int(s.sum()),'joint':int((s&ok).sum())}
   alternatives={'cut':cut}
   if mode=='rank':
    alternatives['local']=np.array([v[u[:5]+'C'+u[6:]+'0'] for u in f])
    alternatives['both']=np.array([v[u[:5]+'Cxx0c'] for u in f])
   for key,ans in alternatives.items():
    a=ans==p
    z[key]=dict(initial=int(a.sum()),joint=int((a&ok).sum()),gain=int((~s&a&ok).sum()),loss=int((s&~a&ok).sum()),change=boot(100*(a.astype(int)-s)*ok,h),initial_change=boot(100*(a.astype(int)-s),h))
   if group=='all':
    for x,i in enumerate(f):
     rows.append(dict(mode=mode,opening=i[:5],variant=i[8],p=p[x],final=stories[i][6],reported=start[x],end=end[x],cut=cut[x],local=alternatives['local'][x] if mode=='rank' else '',both=alternatives['both'][x] if mode=='rank' else ''))
   out[mode+'_'+group]=z
 table(t+'_route.csv',rows)
 return out
def mechanism(t):
 a=load(t,'patch');base=load(t,'rank')
 rows=[];report={}
 for l,batch in a.items():
  for group,opens in [('selected',C),('control',U)]:
   f=[u+'Lxx'+n for u in opens for n in '01']
   measures=collections.defaultdict(list)
   ans=collections.defaultdict(list)
   for u in f:
    s,_,p,g,last,b,_=stories[u]
    obs=dict(site=l,group=group,opening=u[:5],placement=u[8])
    def margin(z,x,y):return z[x]-z[y]
    for q,lab in [('2','before'),('1','end')]:
     k=u+q;payload=batch[k]
     for method,z in {**payload,'direct':base[k]}.items():
      obs[lab+'_'+method]=role(k,int(np.argmax(z)))
      ans[lab+'_'+method].append(obs[lab+'_'+method])
     bl,ti,lo,sw=(payload[key] for key in ['self','time','local','swap'])
     obs[lab+'_time_effect']=(1 if q=='2' else -1)*(margin(ti,last,g)-margin(bl,last,g))
     obs[lab+'_content_effect']=margin(lo,p,b)-margin(sw,p,b)
     obs[lab+'_selfdis']=int(obs[lab+'_self']!=obs[lab+'_direct'])
     obs[lab+'_swap_gain']=100*(int(obs[lab+'_local']=='P')-int(obs[lab+'_swap']=='P'))
     obs[lab+'_time_gain']=100*(int(obs[lab+'_time']=='2')-int(obs[lab+'_self']=='2'))*(1 if q=='2' else -1)
     obs[lab+'_repair']=100*(int(obs[lab+'_local']==('P' if q=='2' else '2'))-int(obs[lab+'_self']==('P' if q=='2' else '2')))
    obs['content_by_time']=obs['before_content_effect']-obs['end_content_effect']
    obs['time_transfer']=(obs['before_time_effect']+obs['end_time_effect'])/2
    obs['time_flip_pair']=int(obs['before_self']=='1' and obs['end_self']=='2' and obs['before_time']=='2' and obs['end_time']=='1')
    obs['content_pair']=int(obs['before_local']=='P' and obs['before_swap']=='B')
    obs['preserved_end']=int(obs['end_local']=='2' and obs['end_swap']=='2')
    obs['joint_content']=obs['preserved_end']*obs['content_pair']
    for name,value in obs.items():
     if not isinstance(value,str):measures[name].append(value)
    rows.append(obs)
   rep={'n':len(f),'choices':{k:dict(collections.Counter(v)) for k,v in ans.items()}}
   for k,x in measures.items():
    rep[k]=boot(x,[q[:3] for q in f])
    if max(x)<=1 and min(x)>=0 and set(x)<={0,1}:rep[k+'_n']=int(sum(x))
   report[l+'_'+group]=rep
 table(t+'_interchange.csv',rows)
 return report
def readout(t):
 h=load(t,'probe');r=load(t,'rank')
 answer={};rows=[]
 for site,data in h.items():
  keys=data['keys']
  prob={k:np.vstack([s,np.asarray(a)]) for k,s,a in zip(keys,data['scores'],data['permuted'])}
  for group,frames in [('selected',S['selected']),('control',S['hold'])]:
   for q in '21':
    a=[];acc=[];ref=[];every=[];ind=[];mask=[]
    for i,n in itertools.product(frames,'01'):
     ks=[f'{i:03d}'+o+'Lxx'+n+q for o in ['00','01','10','11']]
     p=[stories[k[:-1]][2] for k in ks]
     assert p[0]==p[3] and p[1]==p[2] and p[0]!=p[1]
     pair=[p[0],p[1],p[0],p[1]]
     assert sum(x==y for x,y in zip(pair,p))==2
     def orient(h):
      return sum(np.asarray(h[k])[...,p[j]]-np.asarray(h[k])[...,p[j^1]] for j,k in enumerate(ks))/4
     z=orient(prob)
     u=orient(r)
     a.append(z)
     acc.append(np.mean([np.argmax(prob[k],axis=1)==p[j] for j,k in enumerate(ks)],axis=0))
     every.append(int(all(np.argmax(prob[k][0])==p[j] for j,k in enumerate(ks))))
     ref.append(u);ind.append(i)
     for j,k in enumerate(ks):
      hit=int(np.argmax(prob[k][0])==p[j])
      if k[:5] in (C if group=='selected' else U):mask.append(hit)
      rows.append(dict(site=site,group=group,frame=i,opening=k[:5],order=n,question=q,actual=p[j],pred=int(np.argmax(prob[k][0])),model=int(np.argmax(r[k])),probe_margin=round(float(z[0]),6),model_margin=round(float(u),6)))
    a=np.array(a);acc=np.array(acc)
    answer[site+'_'+group+'_'+q]=dict(total=len(a),n_frames=len(frames),onset_acc=boot(acc[:,0],ind),onset_n=int(round(acc[:,0].sum()*4)),inside_n=sum(mask),inside_total=len(mask),all_four=sum(every),cross_n=int((a[:,0]>0).sum()),direction=boot(a[:,0]>0,ind),cross_model_n=int((np.array(ref)>0).sum()),mean=boot(a[:,0],ind),null_direction=np.round(np.quantile((a[:,1:]>0).mean(0),[.025,.5,.975]),5).tolist(),null_accuracy=np.round(np.quantile(acc[:,1:].mean(0),[.025,.5,.975]),5).tolist())
 table(t+'_probe.csv',rows)
 return answer
if __name__=='__main__':
 for t in sys.argv[1:] or ('large','q7','tulu'):
  res={}
  for key,m,fun in [('rank','rank',behavior),('patch','patch',mechanism),('readout','probe',readout),('route','free',route)]:
   if not Path('out',t+'_'+m+'.json.gz').exists():continue
   res[key]=fun(t)
   print(t,key,'OK',flush=True)
  if res:Path(t+'_measures.json').write_text(json.dumps(res,indent=2)+'\n')
