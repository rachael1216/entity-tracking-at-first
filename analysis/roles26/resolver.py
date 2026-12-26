"""Exploratory downstream application. This never changes the original room score."""
from analyze import *
def resolve(story,s):
 # Exact box replies only. Parse the explicit map, without using answer keys.
 s=s.strip().lower()
 if not re.fullmatch('(red|black|green|blue) box',s):return label(s),False
 boxmap={}
 for part in story.lower().split('. '):
  a=re.fullmatch(r'the (\w+ box) is in the (\w+)',part)
  b=re.fullmatch(r'in the (\w+) there is a (\w+ box)',part)
  if a:boxmap[a[1]]=R.index(a[2])
  if b:boxmap[b[2]]=R.index(b[1])
 assert len(boxmap)==len(set(boxmap.values()))==4
 return boxmap[s],True
def run(t):
 f=load(t,'free');rows=[];d={}
 for k,x in f.items():
  text=stories[k[:-1]][0]
  if k[-1]=='c':text=text.split(' Next,')[0]
  d[k]=resolve(text.rstrip('.')+'. ',x)
 for o in J:
  for g in '01':
   k=o+'Lxx'+g; p,a,s=stories[k][2:5]
   x=dict(opening=o,order=g,initial=p,goal1=a,goal2=s)
   for name,i,y in [('start',k+'0',p),('end',k+'1',s),('prefix',o+'Lxx0c',p)]:
    ans,used=d[i]
    x[name]=ans;x[name+'_lookup']=int(used);x[name+'_hit']=int(ans==y)
    assert not used or label(f[i])==-1
   rows.append(x)
 table(t+'_resolved.csv',rows)
 out={}
 for group,opens in ALL.items():
  a=[x for x in rows if x['opening'] in opens]
  h=[x['opening'][:3] for x in a]
  v=lambda k:np.array([x[k] for x in a])
  z={'n':len(a)}
  for k in ['start','end','prefix']:
   used=v(k+'_lookup');hit=v(k+'_hit')
   z[k]=dict(lookups=int(used.sum()),correct_lookup=int((used*hit).sum()),correct=int(hit.sum()),invalid=int((v(k)==-1).sum()))
  s=v('start_hit');e=v('end_hit');p=v('prefix_hit')
  first=(v('start')==v('goal1'))*e
  z.update(full=int((s*e).sum()),cut=int((p*e).sum()),gain=int(((1-s)*p*e).sum()),loss=int(((1-p)*s*e).sum()),net=boot(100*(p-s)*e,h),first_stop=int(first.sum()),first_recovered=int((first*p).sum()))
  out[group]=z
 print(t,out['all'])
 Path(t+'_resolved.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
 for t in sys.argv[1:] or ('large','q7','tulu'):run(t)
