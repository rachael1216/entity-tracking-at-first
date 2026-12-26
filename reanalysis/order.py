"""Secondary analysis of the released rankings. No model calls."""
import csv, gzip, hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
home=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else home.parent/'analysis'/'roles26'
def read(name):
    return json.loads((root/name).read_bytes())
def write(name,rows):
    with (home/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
manifest=read('manifest.json')
def fetch(t,k):
    obj=json.loads(gzip.decompress((root/'out'/f'{t}_{k}.json.gz').read_bytes()))
    assert obj['tag']==t and obj['mode']==k
    for field,path in [('plan','PLAN.md'),('code','infer.py'),('stories','stories.json'),('split','split.json')]:
        assert obj[field]==manifest[path]==hashlib.sha256((root/path).read_bytes()).hexdigest()
    return obj['data']
stories=read('stories.json')
S=read('split.json')
openings=sorted(k[:5] for k in stories if k[5:]=='Lxx0')
assert len(openings)==512 and all(len({f[:3] for f in openings[i:i+4]})==1 for i in range(0,512,4))
cases=S['cases'];comparison=S['control']
single={f'{i:03d}'+j for i,j in json.loads((root.parents[1]/'data/original86.json').read_text())}
assert len(single)==86 and len(single.intersection(cases))==5
with (root/'cases39.csv').open() as f:
    for row in csv.DictReader(f):
        assert int(row['one_move_86'])==int(row['opening'] in single)

tags=['large','q7','tulu']
ranks={t:fetch(t,'rank') for t in tags}
def top(v):return v.index(max(v))
def pair(o,k,q,get):
    u,v=[o+k+'xx'+i for i in '01']
    p,a,b,h,_=stories[u][2:]
    assert stories[v][2:]==[p,b,a,h,a]
    assert len({p,h,a,b})==4
    x,y=get(u+q),get(v+q)
    ab=x[a]-x[b]
    ba=y[a]-y[b]
    D=(ab-ba)/2
    R=(ab+ba)/2
    assert (D>abs(R))==(x[a]>x[b] and y[b]>y[a])
    assert (D>0)==(x[a]+y[b]>x[b]+y[a])
    ix,iy=top(x),top(y)
    sx,sy=[get(j+'1') for j in (u,v)]
    end=[top(sx),top(sy)]==[b,a]
    nt=all(z.count(max(z))==1 for z in [x,y])
    ne=all(z.count(max(z))==1 for z in [sx,sy])
    first=ix==a and iy==b
    margin=min(x[a]-max(x[p],x[h]),y[b]-max(y[p],y[h]))
    assert (first and nt)==(D>abs(R) and margin>0)
    return dict(d_ab=ab,d_ba=ba,S=D,M=R,opening_margin=margin,positive=int(D>0),
        negative=int(D<0),beats_last=int(D>abs(R)),last_ahead=int(D<-abs(R)),
        same_room=int(abs(D)<abs(R)),pair_tie=int(abs(D)==abs(R)),
        first=int(first),strict_first=int(first and nt),start=int(ix==iy==p),
        opening_both=int(ix in [p,h] and iy in [p,h]),end=int(end),both=int(end and first),
        strict_both=int(end and first and nt and ne),answers='P12B'[[p,a,b,h].index(ix)]+'P12B'[[p,b,a,h].index(iy)])
def rate(v):
    a=np.array(v).reshape(128,4).mean(1)*100
    frames=np.random.default_rng(26039).integers(128,size=(10000,128))
    return [round(float(x),4) for x in [a.mean(),*np.quantile(a[frames].mean(1),[.025,.975])]]
ans={};rows=[];sub=[];patchrows=[];rows10=[];metrics={}
for t,r in ranks.items():
    m=ans[t]={}
    for k in 'LC':
        for q in '201':
            d={o:pair(o,k,q,r.get) for o in openings}
            metrics[t,k,q]=d
            rows.extend(dict(model=t,opening=o,frame=o[:3],sample=int(o in cases),one_move_86=int(o in single),form=k,question=q,**v) for o,v in d.items())
            for group,subset in [('all',openings),('selected',cases)]:
                a={key:sum(d[o][key] for o in subset) for key in list(d[openings[0]])[5:-1]}
                a['n']=len(subset)
                a['min_S']=min(d[o]['S'] for o in subset)
                a['max_S']=max(d[o]['S'] for o in subset)
                m[k+q+'_'+group]=a
    cv=Counter()
    for o in cases:
        for i in '01':
            u=o+'Lxx'+i;v=o+'Lxx'+str(1-int(i))
            if [top(r[u+j]) for j in '21']!=stories[u][3:5]:continue
            px=stories[v]
            a,b=[top(r[v+j]) for j in '21']
            name=['start','first','same','partner'][px[2:6].index(a)]
            assert (name=='same')==(a==top(r[u+'2']))
            cv[name]+=1
            cv['still_joint']+=int(name=='first' and b==px[4])
            rows10.append(dict(model=t,opening=o,initial_order=i,old_before=S['rooms'][stories[u][3]],new_before=S['rooms'][a],new_end=S['rooms'][b],after_swap=name,end_correct=int(b==px[4])))
    m['reversal']=dict(cv)
    j=metrics[t,'L','2'];c=metrics[t,'C','2']
    both=[o for o in openings if j[o]['beats_last'] and c[o]['beats_last']]
    m['matched']=dict(n=len(both),list=sum(j[o]['first'] for o in both),local=sum(c[o]['first'] for o in both),gains=sum(j[o]['first'] and not c[o]['first'] for o in both),losses=sum(c[o]['first'] and not j[o]['first'] for o in both))
    m['rewrite']={}
    for key in ['beats_last','first','strict_first','start']:
        diff=[j[o][key]-c[o][key] for o in openings]
        m['rewrite'][key]=[diff.count(1),diff.count(-1),rate(diff)]
    patch=fetch(t,'patch')
    for layer,h in patch.items():
        for label,ids in [('selected',cases),('comparison',comparison)]:
            obs=[]
            for o in ids:
                a={lab:pair(o,'L',q,lambda k:h[k][w])['S'] for lab,q,w in [('B','2','self'),('E','1','self'),('B_from_E','2','time'),('E_from_B','1','time')]}
                a['opposed']=int(a['B']>0>a['E'])
                a['flip']=int(a['opposed'] and a['B_from_E']<0<a['E_from_B'])
                a['to_last']=int(a['B']>0>a['B_from_E'])
                a['to_first']=int(a['E']<0<a['E_from_B'])
                obs.append(a)
                patchrows.append(dict(model=t,block=layer,opening=o,group=label,**a))
            m[layer+'_'+label]={key:sum(v[key] for v in obs) for key in ['opposed','flip','to_first','to_last']}
    m['example']={}
    for n in '01':
        k='04811Lxx'+n
        m['example'][n]=[S['rooms'][top(r[k+q])] for q in '21']
    with (root/(t+'_patterns.csv')).open() as f:
        for row in csv.DictReader(f):
            assert int(row['before'][0]=='1')==j[row['opening']]['first']
    assert read('paired.json')[t]['all']['12']['both']==m['L2_all']['both']
two={o for o in openings if metrics['large','L','2'][o]['both']}
ans['overlap']=dict(original=len(single),two_moves=len(two),intersection=sorted(single & two),original_in_39=len(single.intersection(cases)))
shared=[o for o in openings if all(metrics[t,'L','2'][o]['end'] for t in tags)]
for t in tags:
    v=metrics[t,'L','2']
    ans[t]['common_end']=dict(total=len(shared),first=sum(v[o]['first'] for o in shared),beats_last=sum(v[o]['beats_last'] for o in shared))
for t in tags[1:]:
    ans['large_minus_'+t]={k:rate([metrics['large','L','2'][o][k]-metrics[t,'L','2'][o][k] for o in openings]) for k in ['beats_last','first','both']}
write('order_pairs.csv',rows)
write('on_reversal.csv',rows10)
write('donor_pairs.csv',patchrows)
(home/'order.json').write_text(json.dumps(ans,indent=2)+'\n')
for t in tags:
    print(t,ans[t]['L2_all'],ans[t]['matched'],ans[t]['reversal'],ans[t]['example'])
print(ans['large']['rewrite'],ans['large_minus_q7'],ans['large_minus_tulu'])
