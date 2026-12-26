"""Cross order of mention with event time in the frozen xx passages."""
import json,hashlib,re
from pathlib import Path
from collections import Counter
base=Path(__file__).resolve().parent
def digest(f):
    with open(f,'rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def source():
    old=base.parent/'roles26'
    manifest=read(old/'manifest.json')
    for f in ['stories.json','split.json']:
        assert digest(old/f)==manifest[f]
    return read(old/'stories.json'),read(old/'split.json')
def build():
    old,s=source()
    keys=sorted(k[:5] for k in old if k.endswith('Lxx0'))
    assert len(keys)==512 and len(s['cases'])==39
    rooms=s['rooms']
    cols=['red','blue','green','black']
    data={}
    for o in keys:
        raw,qs,p,a,b,h,_=old[o+'Lxx0']
        op,sent=raw.split(' Next, ')
        u,v=sent[:-1].split('. Later, ')
        assert u.split(' to the ')[0]==v.split(' to the ')[0]
        assert old[o+'Lxx1'][0]==op+' Next, '+v+'. Later, '+u+'.'
        mp={}
        for r in rooms:
            x=[t for t in op.split('. ') if r in t.strip('.').split()]
            assert len(x)==1
            mp[r]=next(y for y in cols if y in x[0].split())
        colors=[mp[r] for r in rooms]
        assert set(colors)==set(cols) and set([p,a,b,h])==set(range(4))
        assert [y.split()[-2] for y in (u,v)]==[colors[a],colors[b]]
        Q=[qs[2],qs[2].replace('before either move','between the two moves'),qs[1]]
        assert len(set(Q))==3
        for form in 'RCK':
            for event in range(2):
                for mention in range(2):
                    if form=='R' and event!=mention:continue
                    x,y=(u,v)[::(-1 if mention else 1)]
                    forward=event==mention
                    if form=='R':txt=old[o+'Lxx'+str(event)][0]
                    if form=='C':
                        early,late=('9','11') if forward else ('11','9')
                        txt='At 8 a.m., '+op+f' At {early} a.m., '+x+f'. At {late} a.m., '+y+'.'
                    if form=='K':
                        txt=op+' '+x+(' before ' if forward else ' after ')+y+'.'
                    g1,g2=(a,b)[::(-1 if event else 1)]
                    starts=[m.start(1) for m in re.finditer(r'moved the [^.,]+? to the (\w+) box',txt)]
                    assert len(starts)==2
                    assert txt[starts[int(not forward)]:].split()[0]==colors[g1]
                    assert txt[starts[int(forward)]:].split()[0]==colors[g2]
                    data[o+form+str(event)+str(mention)]=[txt,Q,starts,[p,g1,g2,h],colors]
        for form in 'CK':
            cells=[data[o+form+i] for i in ('00','01','10','11')]
            assert len(set(z[0] for z in cells))==4
            wordbags=[Counter(re.findall(r'\w+',z[0])) for z in cells]
            assert wordbags[0]==wordbags[3] and wordbags[1]==wordbags[2]
            if form=='C':assert wordbags[0]==wordbags[1]
    return dict(rooms=rooms,selected=s['cases'],data=data)
if __name__=='__main__':
    d=build()
    f=base/'items.json'
    v=(json.dumps(d,separators=(',',':'))+'\n').encode()
    if f.exists(): assert f.read_bytes()==v
    else:f.write_bytes(v)
    print(len(d['data']),digest(f))
    for k in ['04811C01','04811K10']:print(k,d['data'][k])
