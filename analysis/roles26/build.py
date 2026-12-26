from pathlib import Path
import json,csv,sys,hashlib,itertools,collections
here=Path(__file__).resolve().parent
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def dump(f,v):Path(f).write_text(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n')
source=here.parents[1]/'github' if (here.parents[1]/'github').exists() else here.parents[1]
sys.path.insert(0,str(source/'analysis'))
from moves import manip
orig=list(csv.DictReader(open(source/'results/order_pairs.csv')))
d={(int(r['i']),r['form']+r['j'],r['question'],r['themes']):r for r in orig}
def ok(i,l):
 return all(int(d[i,l,q,t][a]) for q in ('initial','before','final') for t,a in zip(('xx','xy','yx'),(('first','first','second') if q!='final' else ('second','first','second'))))
orders=['00','01','10','11']
cases=[(i,j) for i in range(128) for j in orders if ok(i,'L'+j)]
selected=sorted(set(i for i,j in cases))
other=sorted(set(range(128))-set(selected),key=lambda i:sha('roles26|'+str(i)))
check=[(i,min(orders,key=lambda j:sha('order|%d|%s'%(i,j)))) for i in other[:32]]
assert [len(cases),len(selected),len(check),len(other[32:])]==[39,21,32,75]
def op(i,j):return f'{i:03d}{j}'
split=dict(cases=[op(i,j) for i,j in cases],selected=selected,control=[op(i,j) for i,j in check],hold=other[:32],train=other[32:],rooms=['study','hall','kitchen','bedroom'])
dump(here/'split.json',split)
rows={}
for s in manip():
 i=s['i']; f,j,t,n=s['l'][0],s['l'][1:3],s['l'][3:5],s['l'][5]
 if t=='yy' or (f=='C' and t!='xx'): continue
 u=op(i,j)+f+t+n
 a=s['prompts'][0].split(' Which room')[0]
 head=a.split(' Next,')[0]
 p=s['init'];first=s['g1'];last=s['g2']
 other_room,=set(range(4))-{p,first,last}
 body=[q[len(a)+1:].removesuffix(' Give the room. Answer:') for q in s['prompts']]
 assert all(a+' '+q+' Give the room. Answer:'==x for q,x in zip(body,s['prompts']))
 rows[u]=[a,body,p,first,last,other_room,s['final']]
assert len(rows)==4096
for u,(a,b,p,g,h,r,t) in rows.items():
 assert len({p,g,h,r})==4
 twin=rows[u[:4]+str(1-int(u[4]))+u[5:]]
 assert twin[2:]==[r,g,h,p,t] and twin[0].split(' Next,')[1]==a.split(' Next,')[1]
 if u[6:8]=='xx':assert rows[u[:5]+'C'+u[6:]][1:]==[b,p,g,h,r,t]
dump(here/'stories.json',rows)
print(len(rows),sha((here/'stories.json').read_text()),len(selected))
