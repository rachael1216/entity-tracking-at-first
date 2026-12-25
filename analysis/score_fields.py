"""Recompute all paired endpoints, preserving the original sample and frame clusters."""
from pathlib import Path
import json,sys,hashlib,re,csv,collections
import numpy as np
from conditions import specs,headers
base=Path(__file__).resolve().parent
public=base.name=='analysis'
d=base.parent/'data/fields' if public else base
dest=base.parent/'results' if public else base
def read(f):return json.loads((d/f).read_bytes())
def digest(f):return hashlib.sha256(((base if f=='conditions.py' else d)/f).read_bytes()).hexdigest()
data=read('stories.json')
orig=read('original.json')
manifest=read('manifest.json')
rooms=data['rooms'];boxes=data['boxes']
stories={v['id']:v for v in data['rows']}
assert len(stories)==90 and len(orig)==45
assert len(set(v['i'] for k,v in stories.items() if k in orig))==11
assert len(set(v['i'] for k,v in stories.items() if k not in orig))==45
assert min(v['i'] for k,v in stories.items() if k not in orig)>=32
assert all(s['first']!=s['last'] for s in stories.values())
def status(x,s):return 'P' if x==s['first'] else 'G' if x==s['last'] else 'I' if x is None else 'O'
def initial(i):return status(orig[i]['q7']['x'],stories[i]) if i in orig else '-'
assert sum(initial(i)=='G' for i in orig)==16
def parse(text,s,label,order):
 lines=text.strip().lower().splitlines()
 if not lines:lines=['']
 title=headers[label[0]].lower()
 names=['initial','final'] if label!='NN' else ['start','end']
 required=names if order=='IF' else names[::-1]
 def record(line,k):
  j=names.index(k)
  color=boxes[s['new' if j else 'old']]
  room=rooms[s['last' if j else 'first']]
  return bool(re.fullmatch(r'\s*'+k+r'\s*:\s*(?:the )?'+color+r' box\s*,\s*(?:the )?'+room+r'[. ]*',line))
 correct=len(lines)>=2 and all(record(line,k) for line,k in zip(lines,required))
 unordered=correct or (len(lines)>=2 and all(record(line,k) for line,k in zip(lines,required[::-1])))
 m=re.fullmatch(r'\s*(final answer|direct answer|answer)\s*:\s*(.*)',lines[-1])
 expected=bool(m and m[1]==title)
 last=m[2] if m else lines[-1]
 found=[j for j,r in enumerate(rooms) if re.search(r'\b'+r+r'\b',last)]
 x=found[0] if len(found)==1 else None
 strict=correct and len(lines)==3 and expected and bool(re.fullmatch(r'(?:the )?(?:'+'|'.join(rooms)+r')[. ]*',last))
 return dict(choice=x if expected else None,loose=x if m else None,strict=int(strict),ordered=int(correct),both=int(unordered),title=int(expected),caps=int(not m))

def backend(tag,mode):
 return tag+'_'+mode if (d/(tag+'_'+mode+'.json')).exists() else tag+'_apple_'+mode
def load(tag,mode):
 name=backend(tag,mode)
 receipt=read(name+'.json')
 assert digest(name+'.jsonl')==receipt['sha'] and receipt['weights']==data['weights'][tag]
 assert receipt['manifest']==digest('manifest.json') and receipt['precision']=='FP16' and receipt['gpu']==('Apple MLX' if '_apple_' in name else 'Tesla T4')
 seqs=list(specs(data['rows'],tag,mode))
 assert hashlib.sha256(json.dumps(seqs).encode()).hexdigest()==manifest[mode][tag]
 rows=[json.loads(l) for l in (d/(name+'.jsonl')).read_bytes().splitlines()]
 keys={v['key']:v for v in rows}
 assert len(keys)==len(rows)==receipt['n']==manifest[mode]['n'] and set(keys)=={r[0] for r in seqs}
 out=[]
 for key,v in sorted(keys.items()):
  i,lab,order,tense,k=key.split('/');s=stories[i]
  a=dict(tag=tag,mode=mode,item=i,frame=s['i'],design=s['kind'],opening=s['l'],old=initial(i),lab=lab,order=order,query=tense,time=int(k),P=rooms[s['first']],G=rooms[s['last']])
  if mode=='free':
   assert 0<len(v['tokens'])<=200 and not set(v['tokens'][:-1])&set(receipt['eos'])
   assert len(v['tokens'])==200 or v['tokens'][-1] in receipt['eos']
   z=parse(v['text'],s,lab,order)
   x=z.pop('choice');y=z.pop('loose')
   a.update(z,loose=status(y,s),winner=status(x,s),verbatim=int(v['text']==orig[i][tag]['texts'][int(k)]))
  else:
   scores=v['scores']
   assert len(scores)==4 and np.isfinite(scores).all()
   x=int(np.argmax(scores));vocab=receipt['tokens']
   winner=vocab.index(v['top']) if v['top'] in vocab else None
   a.update(winner=status(x,s),open_top=status(winner,s),margin=scores[s['last']]-scores[s['first']],tie=int(scores.count(max(scores))>1))
  out.append(a)
 exact=sum(keys[x['key']]==x for x in receipt['control'])
 match=sum((int(np.argmax(keys[x['key']]['scores']))==int(np.argmax(x['scores']))) if mode=='fixed' else keys[x['key']]['text']==x['text'] for x in receipt['control'])
 return out,dict(n=len(out),checks=len(receipt['control']),exact=exact,matched=match,hardware=receipt['gpu'],seconds=receipt.get('seconds'))

def counts(a):
 v=collections.Counter(k['winner'] for k in a)
 b=dict(n=len(a),**{x:v[x] for x in 'PGOI'})
 if a[0]['mode']=='fixed':
  b.update(gap=round(float(np.mean([r['margin'] for r in a])),6),ties=sum(x['tie'] for x in a),all_vocab=dict(collections.Counter(x['open_top'] for x in a)))
 else:
  b.update({k:sum(x[k] for x in a) for k in ('strict','both','ordered','title','verbatim')})
  b.update(strict_answers=dict(collections.Counter(x['winner'] for x in a if x['strict'])),any_heading=dict(collections.Counter(x['loose'] for x in a)))
 return b

def effects(group):
 keys=sorted({r['item'] for r in group})
 frames=sorted({stories[i]['i'] for i in keys})
 indices=np.array([frames.index(stories[i]['i']) for i in keys])
 w=np.random.default_rng(251245).multinomial(len(frames),[1/len(frames)]*len(frames),size=10000)[:,indices].astype(float)
 weight=w/w.sum(axis=1,keepdims=True)
 def ci(x):
  q=weight@x
  return [round(float(t),5) for t in (x.mean(),*np.quantile(q,[.025,.975]))]
 allcells={(r['item'],r['lab'],r['order'],r['time']):r for r in group}
 out=dict(stories=len(keys),frames=len(frames))
 for meas in (['goal','gap','start'] if group[0]['mode']=='fixed' else ['goal','start','valid','fields']):
  def measure(x):
   if meas=='gap':return x['margin']
   if meas=='valid':return 100*(x['winner']!='I')
   if meas=='fields':return 100*x['ordered']
   return 100*(x['winner']==('G' if meas=='goal' else 'P'))
  def cell(l,o,k=0):return np.array([measure(allcells[i,l,o,k]) for i in keys])
  a,b,c,d=(cell(l,o) for l in ['FF','AA'] for o in ['IF','FI'])
  contrasts=dict(label=(a+b-c-d)/2,order=(a+c-b-d)/2,interaction=(a-b)-(c-d),rename_IF=a-c,rename_FI=b-d,reverse_F=b*-1+a,reverse_A=c-d)
  for l in ['FF','AA']:
   for o in ['IF','FI']:contrasts['question_'+l+'_'+o]=cell(l,o,1)-cell(l,o,0)
  if meas=='gap':
   final_label=(cell('FF','IF',1)+cell('FF','FI',1)-cell('AA','IF',1)-cell('AA','FI',1))/2
   contrasts.update(label_final=final_label,heading_by_question=contrasts['label']-final_label)
  if (keys[0],'FA','IF',0) in allcells:
   contrasts['requested']=sum(cell('FF',o)+cell('FA',o)-cell('AF',o)-cell('AA',o) for o in ['IF','FI'])/4
   contrasts['supplied']=sum(cell('FF',o)+cell('AF',o)-cell('FA',o)-cell('AA',o) for o in ['IF','FI'])/4
  out[meas]={name:ci(x) for name,x in contrasts.items()}
 return out
def summarize(rows):
 groups=collections.defaultdict(list)
 for x in rows:groups['_'.join([x['tag'],x['mode'],x['item'][0],x['query']])].append(x)
 out={}
 for g,a in groups.items():
  cells=collections.defaultdict(list)
  for x in a:cells[x['lab']+'_'+x['order']].append(x)
  u=out[g]=dict(contrasts=effects(a),conditions={})
  for l,b in sorted(cells.items()):
   byid={(v['item'],v['time']):v for v in b}
   q0=[v for v in b if v['time']==0];q1=[v for v in b if v['time']==1]
   z=u['conditions'][l]=dict(first=counts(q0),final=counts(q1),flow=dict(collections.Counter(v['winner']+byid[v['item'],1]['winner'] for v in q0)))
   if q0[0]['old']!='-':
    for s in 'GP':z[s]=counts([v for v in q0 if v['old']==s])
  if g.endswith(('_s_original','_h_original')) and a[0]['mode']=='fixed':
   def dest(x):return int(x['winner']=='G')
   rows_by_key={(x['item'],x['lab'],x['order']):x for x in a if x['time']==0}
   indices=sorted({x['item'] for x in a})
   strata=sorted({stories[i]['i'] for i in indices})
   contributions={i:50*sum(dest(rows_by_key[i,'FF',o])-dest(rows_by_key[i,'AA',o]) for o in ('IF','FI')) for i in indices}
   effects_by_frame={str(j):[v for i,v in contributions.items() if stories[i]['i']==j] for j in strata}
   deleted={str(j):round(float(np.mean([v for i,v in contributions.items() if stories[i]['i']!=j])),5) for j in strata}
   u['sensitivity']=dict(positive=sum(sum(v)>0 for v in effects_by_frame.values()),zero=sum(sum(v)==0 for v in effects_by_frame.values()),negative=sum(sum(v)<0 for v in effects_by_frame.values()),frame_pp={j:round(float(np.mean(v)),5) for j,v in effects_by_frame.items()},omit_frame_pp=deleted)
   if g.endswith('_s_original'):
    u['without_final']={o:[dict(id=i,frame=stories[i]['i'],version=stories[i]['l'],original=initial(i),design=stories[i]['kind']) for i in indices if dest(rows_by_key[i,'NN',o])] for o in ('IF','FI')}
  def patterns(subset):
   data={(v['item'],v['lab'],v['order']):v['winner'] for v in a if v['time']==0 and v['lab'] in ['FF','AA']}
   return dict(collections.Counter(''.join(data[i,l,o] for l in ['FF','AA'] for o in ['IF','FI']) for i in subset))
  keys=sorted({x['item'] for x in a})
  u['patterns']={k:patterns([i for i in keys if k=='all' or initial(i)==k]) for k in ('all','G','P')}
 return out
def main():
 observations=[];quality={}
 for tag in ('q7','tulu'):
  for mode in ('free','fixed'):
   if not (d/(backend(tag,mode)+'.json')).exists():continue
   a,q=load(tag,mode);observations.extend(a);quality[tag+'_'+mode]=q
 results=dict(controls=quality,groups=summarize(observations))
 check=read('control.json')
 assert check['weights']==data['weights']['q7'] and check['data']==digest('stories.json')
 assert check['conditions']==digest('conditions.py')
 a={v['key']:v for v in map(json.loads,(d/(backend('q7','fixed')+'.jsonl')).read_bytes().splitlines())}
 ids=sorted(check['scores'])
 assert len(ids)==64 and set(ids)=={f'{i}/{l}/{o}/original/0' for i in orig if initial(i)=='G' for l in ['FF','AA'] for o in ['IF','FI']}
 pairs=[(np.array(check['scores'][k]),np.array(a[k]['scores'])) for k in ids]
 results['fp32_control']=dict(n=len(ids),top_same=sum(int(x.argmax()==y.argmax()) for x,y in pairs),max_abs=float(max(abs(x-y).max() for x,y in pairs)),changes=[k for k,(x,y) in zip(ids,pairs) if x.argmax()!=y.argmax()])
 end=read('end_control.json')
 assert end['weights']==check['weights'] and end['data']==check['data'] and end['conditions']==check['conditions'] and end['ids']==check['ids']
 assert set(end['scores'])=={k[:-1]+'1' for k in ids} and end['dtype']==check['dtype']=='FP32'
 results['fp32_control']['cells']={}
 results['fp32_control']['final_differences']=[k for k,x in sorted(end['scores'].items()) if np.argmax(x)!=np.argmax(a[k]['scores'])]
 for lab in ['FF','AA']:
  for order in ['IF','FI']:
   def status_pair(k):
    st=stories[k[:3]]
    return ''.join(status(int(np.argmax(s)),st) for s in [check['scores'][k],end['scores'][k[:-1]+'1']])
   sel=[k for k in ids if k.split('/')[1:3]==[lab,order]]
   assert len(sel)==16
   results['fp32_control']['cells'][lab+'_'+order]=dict(collections.Counter(status_pair(k) for k in sel))
 if (d/'rest_control.json').exists():
  rest=read('rest_control.json')
  assert rest['weights']==check['weights'] and rest['ids']==check['ids'] and rest['conditions']==check['conditions'] and rest['data']==check['data']
  assert rest['dtype']=='FP32' and rest['device']=='Colab CPU'
  scores={**check['scores'],**rest['scores']}
  assert len(rest['scores'])==116 and set(scores)=={f'{i}/{l}/{o}/original/0' for i in orig for l in ['FF','AA'] for o in ['IF','FI']}
  result=results['fp32_all']=dict(n=len(scores),different=[k for k in sorted(scores) if int(np.argmax(scores[k]))!=int(np.argmax(a[k]['scores']))])
  choices={k:status(int(np.argmax(v)),stories[k[:3]]) for k,v in scores.items()}
  result['patterns']={g:dict(collections.Counter(''.join(choices[f'{i}/{l}/{o}/original/0'] for l in ['FF','AA'] for o in ['IF','FI']) for i in orig if initial(i)==g)) for g in ['G','P']}
  group=[dict(x,winner=choices['/'.join([x['item'],x['lab'],x['order'],'original','0'])]) for x in observations if x['tag']=='q7' and x['mode']=='fixed' and x['item'] in orig and x['query']=='original' and x['lab'] in ['FF','AA'] and not x['time']]
  result['cells']={l+'_'+o:dict(collections.Counter(x['winner'] for x in group if x['lab']==l and x['order']==o)) for l in ['FF','AA'] for o in ['IF','FI']}
 cpu={**check['scores'],**end['scores']}
 if (d/'rest_control.json').exists():cpu.update(read('rest_control.json')['scores'])
 cpu_stats={}
 for label in ('FF','AA'):
  for order in ('IF','FI'):
   seen=[i for i in orig if initial(i)=='G']
   def val(i,t):
    s=stories[i];raw=cpu[f'{i}/{label}/{order}/original/{t}']
    return raw[s['last']]-raw[s['first']]
   pts=np.array([[val(i,t) for t in (0,1)] for i in seen])
   cpu_stats[label+'_'+order]=dict(mean_margin=pts.mean(axis=0).tolist(),n=len(pts),increase=int((pts[:,1]>pts[:,0]).sum()))
 results['fp32_control']['margins']=cpu_stats
 for row in observations:
  if row['tag']!='q7' or row['mode']!='fixed':continue
  key='/'.join([row['item'],row['lab'],row['order'],row['query'],str(row['time'])])
  if key not in cpu:continue
  v=cpu[key];s=stories[row['item']]
  row.update(fp32=status(int(np.argmax(v)),s),fp32_margin=v[s['last']]-v[s['first']])
 (dest/'field_results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
 with (dest/'field_cases.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,sorted(set().union(*(v.keys() for v in observations))),lineterminator='\n')
  writer.writeheader();writer.writerows(observations)
 print('Fields',len(observations),'control',results['fp32_control'])
if __name__=='__main__':main()
