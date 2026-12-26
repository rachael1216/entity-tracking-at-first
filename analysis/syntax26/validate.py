"""Independently reconstruct the timeline and question referents from the text."""
import re
from build import home,read
from collections import Counter
doc=read(home/'items.json')
def parse(s,qq):
    rooms={c:doc['rooms'].index(r) for r,c in re.findall(r'In the (\w+) there is a (\w+) box',s)}
    rooms.update({c:doc['rooms'].index(r) for c,r in re.findall(r'The (\w+) box is in the (\w+)',s)})
    assert len(set(rooms.values()))==4
    a,b,c,d=re.search(r'put the (.*?) and the (.*?) in the (\w+) box and the (\w+) box, respectively',s).groups()
    (u,x),(v,y)=re.findall(r'moved the (.*?) to the (\w+) box',s)
    assert u==v and u in [a,b]
    if a!=u:c,d=d,c
    z=re.findall(r'At (\d+) a\.m\.',s)
    if z:
        assert z[0]=='8' and sorted(z[1:])==['11','9']
        rev=int(z[1])>int(z[2])
    else:
        w,=re.findall(r'\b([Bb]efore|[Aa]fter)\b',s)
        rev=(w in ['Before','after'])
        assert s.count(',')==1+int(w.istitle())
    assert qq==['Which room '+('is' if q=='at the end' else 'was')+' the '+u+' in '+q+'?' for q in ['before either move','between the two moves','at the end','prior to either move']]
    return [rooms[c],rooms[y if rev else x],rooms[x if rev else y],rooms[d]],bool(rev)
def check():
    got=Counter()
    for k,(s,q,r) in doc['data'].items():
        p,rev=parse(s,q)
        assert p==r and rev==(k[6]!=k[7]) and len(set(r))==4
        got[k[5],rev]+=1
    assert set(got.values())=={1024} and len(got)==6
    print('text and key',sum(got.values()))
if __name__=='__main__':check()
