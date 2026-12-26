"""Descriptive comparison on identical passages, after inspecting the main results."""
from build import home
from analyze import ci,delta
from itertools import combinations
import numpy as np
import json,csv
rows=list(csv.DictReader(open(home/'paired.csv')))
def get(tag,q,f='K'):
    return np.array([list(r[f+q+'_choices'][2:]) for r in rows if r['model']==tag])
def n(x):return int(np.sum(x))
def summarize():
    result={}
    tags=['large','q7','tulu']
    for f in 'CKF':
        data=result[f]={}
        a={t:get(t,'B',f)=='I' for t in tags}
        i={t:get(t,'I',f)=='I' for t in tags}
        e={t:get(t,'E',f)=='E' for t in tags}
        for t in tags:
            data[t]=dict(B=n(a[t]),I=n(i[t]),E=n(e[t]),given_B_I=n(i[t]&a[t]),given_B_IE=n(a[t]&i[t]&e[t]),I_minus_B=delta(i[t],a[t]))
        for x,y in combinations(tags,2):
            k=a[x]&a[y]
            assert k.shape==(512,2)
            q=data[x+'_'+y]=dict(B_diff=delta(a[y],a[x]),I_diff=delta(i[y],i[x]),shared_B=n(k),frames=n(k.reshape(128,-1).any(1)))
            for t in [x,y]:
                q[t]=dict(I=n(i[t]&k),IE=n(i[t]&e[t]&k),late=n((get(t,'I',f)=='E')&k))
            q['shared_IE']=n(k&i[x]&i[y]&e[x]&e[y])
            q['diff_of_differences_pp']=ci(100*i[y]-100*i[x]-100*a[y]+100*a[x])
    return result
if __name__=='__main__':
    r=summarize()
    (home/'shared.json').write_text(json.dumps(r,indent=2)+'\n')
    print('postposed',r['K']['large_q7'])
