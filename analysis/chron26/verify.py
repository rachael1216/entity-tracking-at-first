"""Reconstruct each chronological key directly from English sentences and saved logits."""
from pathlib import Path
import csv,json,gzip,re
from collections import Counter
from build import read,digest
base=Path(__file__).resolve().parent
items=read(base/'items.json')
rooms=items['rooms']
rows={t['id']:t for t in csv.DictReader(open(base/'trials.csv'))}
assert len(rows)==5120
summary=read(base/'summary.json')
for form in 'RCK':
    r=json.load(gzip.open(base/'out'/(form+'.json.gz'),'rt'))
    assert r['lock']==read(base/'lock.json')
    summary_f=summary[form]
    counts=Counter()
    for key,(story,Q,pts,roles,colors) in items['data'].items():
        if key[5]!=form:continue
        row=rows[key]
        clauses=re.findall(r'moved the (.*?) to the (\w+) box',story)
        assert len(clauses)==2 and clauses[0][0]==clauses[1][0]
        assert all(clauses[0][0] in q for q in Q)
        t=re.findall(r'At (\d+) a\.m\.,',story)
        if form=='C':assert sorted(map(int,t))==[8,9,11]
        conflict=(t[-1]=='9') if t else (' after ' in story)
        assert int(row['conflict'])==conflict
        goals=[rooms[colors.index(c)] for _,c in clauses]
        seq=goals[::-1] if conflict else goals
        assert seq==[row['I'],row['E']]
        text=story.split('respectively.')[0]
        k=text.split(' put the ')[1].split(' in the ')[0].split(' and the ').index(clauses[0][0])
        color=re.findall(r'(\w+) box',text)[k]
        assert rooms[colors.index(color)]==row['P']
        for j,label in enumerate(['raw','late1','late2','full1','full2']):
            for name,offset in [('rooms',0),('box',4)]:
                code=''
                for q in 'BIE':
                    vec=r['scores'][key+q][j][offset:offset+4]
                    pred=vec.index(max(vec))
                    code+='PIEH'[roles.index(pred)]
                    if not offset:
                        assert float(row[label+'_'+q])==vec[rooms.index(seq[0])]-vec[rooms.index(seq[1])]
                assert row[label+'_'+name]==code
        d='reversed' if conflict else 'aligned'
        a=row['raw_rooms']
        for j,ch in enumerate(a):counts[d,j,ch]+=1
        for n,lab in enumerate(['first','second']):
            for depth,prefix in [('late','late'),('all','full')]:
                if a[0]==('E' if conflict else 'I') and a[1:]=='IE' and row[prefix+str(n+1)+'_rooms']=='PIE':
                    counts[d,depth,lab]+=1
    for d in ['aligned','reversed'][:1 if form=='R' else 2]:
        ref=summary_f[d]['all']
        assert ref['choices']==[[counts[d,j,v] for v in 'PIEH'] for j in range(3)]
        for layer in ['late','all']:
            for lab in ['first','second']:
                assert ref[layer][lab]['rescue']==counts[d,layer,lab]
    print(form,len(r['scores']),'questions, verified',digest(base/'out'/(form+'.json.gz')))
