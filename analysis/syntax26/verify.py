"""Second count from room IDs, without the vectorised contrasts."""
from build import home,read,digest
from validate import check,parse,doc
from collections import Counter,defaultdict
from statistics import mean
import csv,json,gzip
check()
data=read(home/'summary.json')
paired={(r['model'],r['opening']):r for r in csv.DictReader(open(home/'paired.csv'))}
assert len(paired)==1536
orig=read(home.parent/'chron26/contrast.json')
for model,res in data.items():
    terms=defaultdict(list)
    for f in 'CKF':
        z=json.load(gzip.open(home/'out'/(model+'_'+f+'.json.gz')))['scores']
        if model=='large' and f!='F':
            z.update({k:v[0][:4] for k,v in json.load(gzip.open(home.parent/'chron26/out'/(f+'.json.gz')))['scores'].items()})
        openings=sorted(set(k[:5] for k in z))
        assert len(openings)==512 and len(z)==8192
        c=Counter()
        for o in openings:
            row=paired[model,o]
            gaps=defaultdict(list);winners=defaultdict(str);ties=Counter()
            for order in ['00','11','01','10']:
                key=o+f+order
                s,qs,_=doc['data'][key]
                roles,rev=parse(s,qs)
                for q in 'BIEP':
                    l=z[key+q]
                    y='BIEH'[roles.index(l.index(max(l)))]
                    winners[q]+=y
                    ties[q]+=l.count(max(l))>1
                    m=l[roles[1]]-l[roles[2]]
                    gaps[q,rev].append(m)
                    if f!='C':
                        word='before' in s.lower()
                        h=-m if rev else m
                        for name,a in zip(['first','before','main','earlier'],[1,1 if word else -1,1 if f=='K' else -1,-1 if rev else 1]):
                            terms[q,name].append(a*h)
            for q in 'BIEP':
                assert winners[q]==row[f+q+'_choices']
                for r in [0,1]:assert mean(gaps[q,r])==float(row[f+q+('_rev' if r else '_fwd')])
            for q in 'BP':
                t=mean(gaps[q,True])>0>mean(gaps['I',True])
                assert int(t)==int(row[f+q+'_flip'])
                c[q,'flip']+=t
                u=winners[q]=='IIII' and winners['I']=='IIEE'
                c[q,'always']+=u
                c[q,'unique']+=u and ties[q]+ties['I']==0
            c['IE']+=sum(y+u=='IE' for y,u in zip(winners['I'][2:],winners['E'][2:]))
        result=res['forms'][f]
        assert c['IE']==result['joint_IE']
        for q in 'BP':
            for x in ['flip','always','unique']:assert c[q,x]==result[q][x]
        if model=='large' and f!='F':
            old=orig[f]['all']['raw']
            assert (old['B_event_I_text'],old['always'],old['strict_always'])==tuple(c['B',x] for x in ['flip','always','unique'])
    for (q,name),a in terms.items():
        assert len(a)==4096 and abs(mean(a)-res['contrast'][q][name][0])<.00000051
    print(model,'checked')

ref=read(home/'shared.json')
for f in 'CKF':
    for m,r in data.items():
        d=r['forms'][f];a=ref[f][m]
        assert (a['B'],a['I'],a['E'],a['given_B_IE'])==(d['choices_reversed']['B'][1],d['choices_reversed']['I'][1],d['choices_reversed']['E'][2],d['IIE'])
    for pair in ['large_q7','large_tulu','q7_tulu']:
        x,y=pair.split('_')
        subset=[(o,j) for m,o in paired if m==x for j in (2,3) if all(paired[t,o][f+'B_choices'][j]=='I' for t in (x,y))]
        a=ref[f][pair]
        assert len(subset)==a['shared_B']
        assert len({k[:3] for k,j in subset})==a['frames']
        for t in [x,y]:
            assert a[t]['I']==sum(paired[t,o][f+'I_choices'][j]=='I' for o,j in subset)
            assert a[t]['IE']==sum(paired[t,o][f+'I_choices'][j]+paired[t,o][f+'E_choices'][j]=='IE' for o,j in subset)
print('shared responses checked')
