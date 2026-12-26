"""Replay clock, connective and bridge contrasts from paired outputs."""
from pathlib import Path
from build import read,digest,build
import json,gzip,csv,sys
from collections import Counter
import numpy as np
home=Path(__file__).resolve().parent
lock=read(home/'lock.json')
for f,h in lock.items():assert digest(home/f)==h
items=read(home/'items.json')
assert build()==items
deck=items['data']
opens=sorted(k[:5] for k in deck if k.endswith('C00'))
sel=np.array([o in items['selected'] for o in opens])
frames=np.array([int(o[:3]) for o in opens])
assert len(opens)==512 and sum(sel)==39
def load(f):return json.loads(gzip.decompress(f.read_bytes()))
ranks=load(home.parent/'roles26/out/large_rank.json.gz')['data']
def get(f):
    rec=load(home/'out'/(f+'.json.gz'))
    assert rec['form']==f and rec['lock']==lock and rec['shams']==len(rec['scores'])
    assert rec['sha'] in ['a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e','93ba3c3c6f47be0010ed9f68481e6e3bed4db3e58c129b82989729077ac81147']
    assert set(rec['scores'])=={k+q for k in deck if k[5]==f for q in 'BIE'}
    return rec
def ci(v):
    x=np.array(v).reshape(512,-1).mean(1)
    z=x.reshape(128,4).mean(1)
    assert all(len(set(k))==1 for k in frames.reshape(-1,4))
    draws=np.random.default_rng(271203).integers(0,128,size=(10000,128))
    return [round(float(q),5) for q in (z.mean(),*np.quantile(z[draws].mean(1),[.025,.975]))]
def cnt(x):return int(np.sum(x))
def freq(x):return [cnt(x==i) for i in range(4)]
def a2(v):return dict(positive=cnt(v>0),zero=cnt(v==0),negative=cnt(v<0))
def tr(x,y):return [cnt(y&~x),cnt(x&~y)]
def ok(x):return (x[...,1]==1)&(x[...,2]==2)
def all3(x):return (x[...,0]==0)&ok(x)
def group(x,d,cs):
    n,h=x.shape[:2]
    assert h==2
    t=x[:,:,0]
    c=cs[:,:,0]
    m=2 if d else 1
    base=t[:,:,0]
    # q before / between / end, columns are unmasked, late1, late2, all1, all2
    assert base.shape==(n,2,3)
    out=dict(n=n*2,choices=[freq(base[:,:,i]) for i in range(3)],B_pair=[cnt(np.all(base[:,:,0]==r,axis=1)) for r in range(4)])
    cal=ok(base)
    out['IE']=cnt(cal)
    out['B_given_IE']=freq(base[:,:,0][cal])
    out['B_I_diff']=cnt((base[:,:,0]!=base[:,:,1])&(base[:,:,0]!=0))
    col=c[:,:,0]
    out['col_B']=freq(col[:,:,0])
    out['col_IE']=cnt(ok(col))
    tested=cal&ok(col)
    out['IE_both']=cnt(tested)
    out['Broom_M_colourP']=cnt(tested&(base[:,:,0]==m)&(col[:,:,0]==0))
    out['Broom_M_colourM']=cnt(tested&(base[:,:,0]==m)&(col[:,:,0]==m))
    eligible=cal&(base[:,:,0]==m)
    for k,j in [('late',1),('all',3)]:
        a,b=t[:,:,j],t[:,:,j+1]
        out[k]={}
        for label,alt in [('first',a),('second',b)]:
            out[k][label]=dict(B=tr(base[:,:,0]==0,alt[:,:,0]==0),IE=tr(cal,ok(alt)),B_change=cnt(base[:,:,0]!=alt[:,:,0]),Bcounts=freq(alt[:,:,0]),direct=cnt((base[:,:,0]==m)&(alt[:,:,0]==0)),rescue=cnt(eligible&all3(alt)),three=tr(all3(base),all3(alt)),I=tr(base[:,:,1]==1,alt[:,:,1]==1),E=tr(base[:,:,2]==2,alt[:,:,2]==2))
        out[k]['first_only']=cnt(eligible&all3(a)&~all3(b))
        out[k]['second_only']=cnt(eligible&all3(b)&~all3(a))
        if n==512:
            out[k]['B_net_ci']=ci(100*((a[:,:,0]==0)*1.-(b[:,:,0]==0)))
            out[k]['selective_ci']=ci(100*eligible*(1.*all3(a)-all3(b)))
    return out
def analyze(f,rec):
    ns=1 if f=='R' else 2
    data=rec['scores']
    grid=np.empty((512,ns,2,5,3,8))
    idx=np.empty((512,ns,2,4),dtype=int)
    for i,o in enumerate(opens):
        for d in range(ns):
            for e in range(2):
                k=o+f+str(e)+str(e^d)
                idx[i,d,e]=deck[k][3]
                grid[i,d,e]=np.array([data[k+q] for q in 'BIE']).transpose(1,0,2)
    assert np.isfinite(grid).all()
    def role(w):
        return (idx[:,:,:,None,None,:]==w.argmax(-1)[...,None]).argmax(-1)
    rooms=grid[...,:4];colors=grid[...,4:]
    x,c=role(rooms),role(colors)
    u=np.take_along_axis(rooms,idx[:,:,:,None,None,:],axis=-1)
    delta=u[...,1]-u[...,2]
    s=delta.mean(2)
    ans={'device':rec['hardware'],'shams':rec['shams'],'tied_B':cnt((rooms[:,:,:,0,0,:]==rooms[:,:,:,0,0,:].max(-1)[...,None]).sum(-1)>1)}
    if f=='R':
        t=np.array([[[ranks[o+'Lxx'+e+j] for j in '21'] for e in '01'] for o in opens]).argmax(-1)
        ans['replay']=[cnt(t==rooms[:,0,:,0,:,:].argmax(-1)[:,:,[0,2]]),t.size]
    for d in range(ns):
        label=['aligned','reversed'][d]
        z=ans[label]={}
        for name,sub in [('all',np.ones(512,dtype=bool)),('selected',sel)]:
            # keep one redundant axis for the shared per-question helper
            z[name]=group(x[sub,d,:,None],d,c[sub,d,:,None])
            z[name]['sign']=[a2(s[sub,d,0,l]) for l in range(3)]
        z['avg']=[ci(s[:,d,0,q]) for q in range(3)]
        for name,j in [('late',1),('all_layers',3)]:
            loss=(s[:,d,j+1]-s[:,d,j])*(1-2*d)
            z[name]=[ci(loss[:,q]) for q in range(3)]
            z[name+'_vs_I']=ci(loss[:,0]-loss[:,1])
    if ns==2:
        for l,q in enumerate('BIE'):
            y=x[:,:,:,0,l]
            z=ans[q]={}
            A,D=s[:,0,0,l],s[:,1,0,l]
            z['time']=ci((A+D)/2);z['mention']=ci((A-D)/2)
            for name,v in [('all',np.ones(512,dtype=bool)),('selected',sel)]:
                both=(y[v,0]==1).all(1)
                alt=(y[v,1]==2).all(1)
                alt1=(y[v,1]==1).all(1)
                z[name]=dict(plus_plus=cnt(v&(A>0)&(D>0)),plus_minus=cnt(v&(A>0)&(D<0)),aligned_first=cnt(both),follow_time=cnt(both&alt1),follow_text=cnt(both&alt),start=cnt((y[v]==0).all(axis=(1,2))),last=cnt((y[v]==2).all(axis=(1,2))))
    rows=[]
    for i,o in enumerate(opens):
        for d in range(ns):
            for e in range(2):
                k=o+f+str(e)+str(e^d)
                row=dict(id=k,opening=o,selected=int(sel[i]),form=f,event=e,mention=e^d,conflict=d,**dict(zip(['P','I','E','other'],[items['rooms'][r] for r in idx[i,d,e]])))
                for j,a in enumerate(['raw','late1','late2','full1','full2']):
                    for label,arr in [('rooms',x),('box',c)]:
                        row[a+'_'+label]=''.join('PIEH'[v] for v in arr[i,d,e,j])
                    for q,v in zip('BIE',delta[i,d,e,j]):row[a+'_'+q]=float(v)
                rows.append(row)
    return ans,rows
if __name__=='__main__':
    names=sys.argv[1:] or list('RCK')
    ans={};rows=[]
    for f in names:
        ans[f],rr=analyze(f,get(f));rows.extend(rr)
        for k in ['aligned','reversed']:
            if k in ans[f]:
                z=ans[f][k]['all']
                print(f,k,'BIE',z['choices'],'cal',z['B_given_IE'],'signs',z['sign'][0],'rescues',[[z[j][i]['rescue'] for i in ['first','second']] for j in ['late','all']])
    if names==list('RCK'):
        (home/'summary.json').write_text(json.dumps(ans,indent=2)+'\n')
        with (home/'trials.csv').open('w',newline='') as g:
            w=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
