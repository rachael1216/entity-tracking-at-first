"""Paired event, mention, connective and clause effects from the frozen four-room scores."""
from build import read,digest,home,build
import json,csv,gzip,sys
import numpy as np
from collections import Counter
lock=read(home/'lock.json')
for f,h in lock.items():assert digest(home/f)==h
doc=read(home/'items.json');assert build()==doc
opens=sorted(k[:5] for k in doc['data'] if k[5:]=='C00')
assert Counter(k[:3] for k in opens)=={f'{j:03d}':4 for j in range(128)}
selected=np.array([k in doc['selected'] for k in opens])
draws=np.random.default_rng(270126).integers(0,128,(10000,128))
boot=np.stack([np.bincount(a,minlength=128) for a in draws])/128
def ci(x):
    v=np.reshape(x,(128,-1)).mean(1)
    return [round(float(t),6) for t in [v.mean(),*np.quantile(boot@v,[.025,.975])]]
def n(v):return int(np.sum(v))
def delta(x,y):
    return dict(gain=n(x&~y),loss=n(y&~x),shared=n(x&y),pp=ci(100*x-100*y))
def load(f):return json.loads(gzip.decompress(f.read_bytes()))
def scores(tag,f):
    if tag=='large' and f in 'CK':
        old=load(home.parent/'chron26/out'/(f+'.json.gz'))
        orig={k:v[0][:4] for k,v in old['scores'].items()}
    else:orig={}
    rec=load(home/'out'/(tag+'_'+f+'.json.gz'))
    assert (rec['tag'],rec['block'],rec['lock'])==(tag,f,lock)
    assert rec['weights']==read(home/'weights.json')[tag]
    assert not (set(rec['scores'])&set(orig))
    orig.update(rec['scores'])
    assert set(orig)=={k+q for k in doc['data'] if k[5]==f for q in 'BIEP'}
    return orig,rec
def analyze(tag):
    result={'hardware':{},'forms':{},'paired':{},'contrast':{},'cells':{}}
    rows=[dict(model=tag,opening=k,original39=int(s)) for k,s in zip(opens,selected)]
    signs={};sums={};test={};raw={}
    for f in 'CKF':
        data,rec=scores(tag,f);raw.update(data)
        result['hardware'][f]={k:rec[k] for k in ['gpu','elapsed','mode','torch','transformers','ids']}
        test[f]=rec['audit']
        keys=[o+f+d for o in opens for d in ['00','11','01','10']]
        rooms=np.array([doc['data'][k][2] for k in keys]).reshape(512,2,2,1,4)
        logits=np.array([data[k+q] for k in keys for q in 'BIEP']).reshape(512,2,2,4,4)
        assert np.isfinite(logits).all()
        role=np.take_along_axis(logits,rooms,-1)
        win=(rooms==logits.argmax(-1)[...,None]).argmax(-1)
        unique=(logits==logits.max(-1,keepdims=True)).sum(-1)==1
        s=sums[f]=(role[...,1]-role[...,2]).mean(2)
        t=result['forms'][f]={}
        a=win[:,1];good=(a[:,:,1]==1)&(a[:,:,2]==2)
        t['joint_IE']=n(good)
        t['choices_reversed']={q:np.bincount(a[:,:,j].ravel(),minlength=4).tolist() for j,q in enumerate('BIEP')}
        t['unique_joint_IE']=n(good&unique[:,1,:,1]&unique[:,1,:,2])
        t['BIE']=n(good&(a[:,:,0]==0))
        t['IIE']=n(good&(a[:,:,0]==1))
        for j,q in enumerate('BIEP'):
            t[q+'_S']=[ci(b) for b in s[:,:,j].T]
            for row,(p,m),w in zip(rows,s[:,:,j],win[:,:,:,j]):
                row.update({f+q+'_fwd':p,f+q+'_rev':m,f+q+'_choices':''.join('BIEH'[k] for k in w.flat)})
        for j,q in [(0,'B'),(3,'P')]:
            b,i=s[:,1,j],s[:,1,1]
            flip=signs[f+q]=(b>0)&(i<0)
            strict=(win[...,j]==1).all((1,2))&(win[:,:,:,1]==np.array([[1],[2]])).all((1,2))
            sure=unique[...,[j,1]].all((1,2,3))
            t[q]=dict(positive=n(b>0),negative_I=n(i<0),flip=n(flip),converse=n((b<0)&(i>0)),zero=n((b==0)|(i==0)),flip39=n(flip&selected),both_time=n((b>0)&(i>0)),both_print=n((b<0)&(i<0)),gap=ci(b-i),percent=ci(100*flip),always=n(strict),unique=n(strict&sure),early_on_all4=n((win[...,j]==1).all((1,2))),correct_on_flip=n(flip&(a[:,:,j]==0).all(1)),either_correct_on_flip=n(flip&(a[:,:,j]==0).any(1)),split_reversed=n((a[:,:,j]==1)&(a[:,:,1]==2)),split_both=n(((a[:,:,j]==1)&(a[:,:,1]==2)).all(1)),both_reversed_joint=n(good.all(1)),both_gt_0125=n((b>.125)&(i<-.125)))
            t[q]['correct_rev']=n(a[:,:,j]==0)
            t[q]['unique_split_rev']=n((a[:,:,j]==1)&(a[:,:,1]==2)&unique[:,1,:,j]&unique[:,1,:,1])
            t[q]['both_winners_no_split']=n(flip & ~((a[:,:,j]==1)&(a[:,:,1]==2)).any(1))
            t[q]['correct_all_four']=n((win[...,j]==0).all((1,2)))
            t[q]['joint_good']=n(good & (a[:,:,j]==0))
            t[q]['strict_39']=n(strict & selected)
            for row,x,y in zip(rows,flip,strict):row[f+q+'_flip']=int(x);row[f+q+'_always']=int(y)
        for row in rows:
            row[f+'_IE']=sum(x+y=='IE' for x,y in zip(row[f+'I_choices'][2:],row[f+'E_choices'][2:]))
    assert len(raw)==24576
    for x,y in [('K','C'),('F','C'),('F','K')]:
        for q in 'BP':
            z=result['paired'][x+y+q]=delta(signs[x+q],signs[y+q])
            m=sums[x][:,1]-sums[y][:,1];z['gap']=ci(m[:,0 if q=='B' else 3]-m[:,1])
            z['early']=ci(m[:,0 if q=='B' else 3])
            z['interval']=ci(m[:,1])
            z['end']=ci(m[:,2])
    for f in 'CKF':result['paired'][f+'PB']=delta(signs[f+'P'],signs[f+'B'])
    result['paired']['KFBP']=n(signs['KB']&signs['FB']&signs['KP']&signs['FP'])
    W=np.concatenate([sums['K'],sums['F']],axis=1)*np.array([1,-1,1,-1])[None,:,None]
    for q,v in zip(['B','I','E','P','B-I','P-I','P-B'],[*np.moveaxis(W,2,0),W[:,:,0]-W[:,:,1],W[:,:,3]-W[:,:,1],W[:,:,3]-W[:,:,0]]):
        result['cells'][q]=[ci(x) for x in v.T]
        result['contrast'][q]={h:ci(v@np.array(w)/4) for h,w in zip(['first','before','main','earlier'],[[1,1,1,1],[1,-1,-1,1],[1,1,-1,-1],[1,-1,1,-1]])}
    for f in 'CKF':
        s=sums[f]
        result['forms'][f]['paraphrase_shift']=ci(s[:,1,3]-s[:,1,0])
    main=np.array([1,1,-1,-1])
    earlier=np.array([1,-1,1,-1])
    match=lambda a,b:(a*b>0).all(1)
    matrix=match(W[:,:,1],main)
    extra=result['descriptive']={'I_main4':n(matrix),'I_earlier4':n(match(W[:,:,1],earlier)), 'E_later4':n(match(W[:,:,2],-earlier))}
    for j,q in [(0,'B'),(3,'P')]:
        key=signs['K'+q]
        b=match(W[:,:,j],earlier)
        within=(sums['F'][:,1,j]>0)&(sums['F'][:,1,1]>0)
        r=extra[q]=dict(earlier4=n(b),both4=n(b&matrix),reversed_both=n(key&within),I_changes=n(key&(sums['F'][:,1,1]>0)))
        for role in ['B','I','E','P']:
            r[role+'_same_choice']=sum(t['K'+role+'_choices'][d]==t['F'+role+'_choices'][d] for t,k in zip(rows,key) if k for d in [2,3])
    for a,b in [('K','F'),('K','C')]:
        result['descriptive'][a+b]={}
        for role in 'BPIE':
            gold='B' if role=='P' else role
            def correct(x):return np.array([[t[x+role+'_choices'][d]==gold for d in [2,3]] for t in rows])
            result['descriptive'][a+b][role]=delta(correct(b),correct(a))
    result['audit']={}
    for f,u in test.items():
        if not u:continue
        x=np.array(u['plain']);y=np.array([raw[k] for k in u['sample']]) if tag=='large' else np.array(u['packed'])
        err=np.abs(x-y)
        a=result['audit'][f]=dict(n=len(x),exact=n(x.argmax(1)==y.argmax(1)),mae=float(err.mean()),max=float(err.max()))
        if tag!='large' and result['hardware'][f]['mode']=='packed':assert a['exact']/len(x)>=.99 and a['mae']<.04 and a['max']<.20
    return result,rows
if __name__=='__main__':
    allrows=[];res={}
    for tag in sys.argv[1:] or ['large','q7','tulu']:
        t,rows=analyze(tag);res[tag]=t;allrows.extend(rows)
        print(tag,[(f,t['forms'][f]['B']['flip'],t['forms'][f]['P']['flip'],t['forms'][f]['B']['always'],t['forms'][f]['BIE']) for f in 'CKF'])
    if len(sys.argv)==1:
        (home/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
        with open(home/'paired.csv','w',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=list(allrows[0]),lineterminator='\n')
            w.writeheader();w.writerows(allrows)
