from analyze import *
def test(t):
 rank=load(t,'rank')
 def scores(o,n,q):
  k=o+'Lxx'+n;_,_,p,f,s,b,_=stories[k]
  x=rank[k+q]
  return (x[p]-x[b], max(x[p],x[b])-max(x[f],x[s]),x[s]-x[f],x[p]-max(x[f],x[s]))
 out={};lines=[]
 for i in range(128):
  for n in '01':
   x=np.array([[scores('%03d'%i+o,n,q) for o in ['00','01','10','11']] for q in '021'])
   r=dict(frame=i,placement=n,selected=int(i in S['selected']),comparison=int(i in S['hold']))
   for name,k in zip(('initial','before','end'),range(3)):
    r[name]=float(x[k,:,0].mean())
   r['contrast']=r['before']-r['end']
   lines.append(r)
 table(t+'_quartets.csv',lines)
 for name,frames in [('all',range(128)),('selected',S['selected']),('control',S['hold'])]:
  a=[r for r in lines if r['frame'] in frames]
  out[name]={}
  for k in ['initial','before','end','contrast']:
   v=np.array([r[k] for r in a])
   out[name][k]=dict(positive=int((v>0).sum()),zero=int((v==0).sum()),total=len(v),mean=boot(v,[r['frame'] for r in a]))
  pool=ALL[name]
  x=np.array([[scores(o,n,q) for q in '021'] for o in pool for n in '01'])
  tags=[o[:3] for o in pool for n in '01']
  for key,col in [('pair',0),('opening',1),('last',2),('truth',3)]:
   z=x[:,:,col]
   d=z[:,1]-z[:,2]
   out[name][key]=dict(positive=(z>0).sum(0).tolist(),before=boot(z[:,1],tags),end=boot(z[:,2],tags),diff=boot(d,tags),sign=int((d>0).sum()))
 print(t,*[out['all'][m] for m in ('before','end','contrast')])
 Path(t+'_crossed.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
 for t in sys.argv[1:] or ('large','q7','tulu'):test(t)
