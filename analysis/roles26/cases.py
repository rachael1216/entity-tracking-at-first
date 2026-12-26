"""Join the 39 openings to two-goal tests and their earlier one-move counterparts."""
from analyze import *
from audit import source,archive
sys.path.insert(0,str(source/'analysis'))
from stim import stories as sequences,boxes
def index(k):
 a=[json.loads(s) for s in (source/'data/records'/('large_pair_'+k+'.jsonl')).read_text().splitlines()]
 return {(s['i'],s['l'],s['k']):int(np.argmax(s['scores'])) for s in a}
one=index('A')
comp=index('K')
def single():
 data={}
 for x in sequences():
  if x['kind']!='pair':continue
  i,m=x['i'],x['l']
  o=f'{i:03d}'+m[1:]
  p,t=x['first'],x['last']
  assert x['s'].rsplit('. ',1)[0]+'.'==stories[o+m[0]+'xx0'][0].split(' Next,')[0]
  preds=[one[i,m,j] for j in [0,1]]
  v=int([comp[i,m,j] for j in range(4)]==[x['old'],x['new'],p,t])
  r=data.setdefault(o,dict(opening=o))
  r[m[0]+'_probes']=v
  r[m[0]+'_both']=int(preds==[p,t])
  r[m[0]+'_repeat']=int(preds==[t,t])
 for o,r in data.items():
  r['eight']=r['L_probes']*r['C_probes']
  r['one_move_86']=r['eight']*r['C_both']*r['L_repeat']
 assert sum(r['eight'] for r in data.values())==294 and sum(r['one_move_86'] for r in data.values())==86
 print('Among the 39:',{k:sum(data[o][k] for o in C) for k in ['eight','one_move_86','L_probes','L_repeat']})
 return data
def main(tags):
 base=single()
 rows=[]
 for o in C:
  r=base[o].copy();r['frame']=int(o[:3])
  for n in '01':
   k=o+'Lxx'+n
   r['story_'+n]=stories[k][0]
   r['archive_'+n]=''.join(role(k+j,archive[k+j]) for j in '021')
  rows.append(r)
 for t in tags:
  rank=load(t,'rank');a=load(t,'patch');free=load(t,'free')
  solved={(u['opening'],u['order']):u for u in csv.DictReader(open(t+'_resolved.csv'))}
  h={u['opening']:u for u in csv.DictReader(open(t+'_patterns.csv'))}
  for r in rows:
   o=r['opening']
   r[t+'_full_fit']=h[o]['follow']
   for n in '01':
    k=o+'Lxx'+n
    def roles(d):return ''.join(role(k+j,int(np.argmax(d(k+j)))) for j in '21')
    root=t+'_'+n
    r[root+'_direct']=roles(lambda x:rank[x])
    for layer,trial in a.items():
     for donor in ['self','time','local','swap']:
      r[root+'_'+layer+'_'+donor]=roles(lambda x:trial[x][donor])
    r[root+'_free']=''.join(role(k+j,label(free[k+j])) for j in '01')
    s=solved[o,n]
    r[root+'_lookup']=''.join(role(k+'0',int(s[j])) for j in ('start','end'))
    r[root+'_cut_lookup']=''.join(role(k+'0',int(s[j])) for j in ('prefix','end'))
    assert r['archive_'+n]=='112'
  frames=read(source/'data/frames.json')
  for (o,n),line in solved.items():
   u=o+'Lxx'+n
   for suffix,k in [('start',u+'0'),('end',u+'1'),('prefix',o+'Lxx0c')]:
    z=free[k].strip().lower()
    x=(frames[int(o[:3])]['where'][boxes.index(z.split()[0])] if z in [v+' box' for v in boxes] else label(z))
    assert int(line[suffix])==x
 table('cases39.csv',rows)
if __name__=='__main__':main(sys.argv[1:] or ['large','q7','tulu'])
