"""Build a fronted counterpart to each stored time clause."""
import hashlib,json,re
from pathlib import Path
from collections import Counter
home=Path(__file__).resolve().parent
def digest(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def build():
    src=home.parent/'chron26/items.json'
    assert digest(src)=='ac8aa4733f6aee3f364d875bdf587fac09369b05607c57ac5e6c2e81655fddf3'
    doc=read(src);orig=doc['data']
    d={}
    for k,(s,q,_,roles,colors) in orig.items():
        if k[5]=='R':continue
        Q=q+[q[0].replace('before either move','prior to either move')]
        assert Q[-1]!=q[0]
        d[k]=[s,Q,roles]
        if k[5]=='K':
            b=re.fullmatch(r'(.+?\. )(\w+ moved the .*? box) (before|after) (\w+ moved the .*? box)\.',s)
            assert b,s
            op,x,con,y=b.groups()
            assert (con=='after')==(k[6]!=k[7])
            f=op+('Before ' if con=='after' else 'After ')+x+', '+y+'.'
            d[k[:5]+'F'+k[6:]]=[f,Q,roles]
    for k,(s,q,roles) in d.items():
        o,f,e,m=k[:5],k[5],int(k[6]),int(k[7])
        u=orig[o+'K00']
        p,a,b,h=u[3]
        assert roles==[p,*([a,b] if not e else [b,a]),h]
        g=re.findall(r'moved the [^.,]+? to the (\w+) box',s)
        assert g==[u[4][i] for i in ([a,b] if not m else [b,a])]
        if f=='F':
            assert (' Before ' in s)==(m!=e)
            assert (' After ' in s)==(m==e)
            ks=d[o+'K'+str(1-e)+str(m)][0]
            words=lambda v:Counter(re.findall(r'\w+',v.lower()))
            assert words(ks)==words(s)
        assert q==d[o+'K00'][1]
    assert len(d)==6144
    return dict(rooms=doc['rooms'],selected=doc['selected'],data=dict(sorted(d.items())))
if __name__=='__main__':
    contents=build()
    f=home/'items.json'
    blob=(json.dumps(contents,separators=(',',':'))+'\n').encode()
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
    print('verified',len(contents['data']),digest(f))
    for suf in ['K01','F01','K00','F00']:print(suf,contents['data']['04811'+suf][0].split('.')[-2])
