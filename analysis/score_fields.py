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

def placement_roles(s,text,lab,answer):
 parts=s['s'].lower().split('.')
 listed=[z for z in re.findall(r'\b([a-z]+) box\b',parts[0]) if z in boxes]
 where={}
 for clause in parts[1:5]:
  box,=[z for z in boxes if z+' box' in clause]
  room,=[r for r in rooms if r in clause]
  where[box]=room
 rank=int(s['l'][1])
 assert listed[rank]==boxes[s['old']] and where[listed[rank]]==rooms[s['first']]
 assert parts[0].startswith(parts[0].split()[0]+' put the '+s['item'])==(rank==0)
 label='start' if lab=='NN' else 'initial'
 lines=[v for v in text.lower().splitlines() if v.partition(':')[0].strip()==label]
 match=re.fullmatch(r'\s*'+label+r'\s*:\s*(?:the )?(\w+) box\s*,\s*(?:the )?(\w+)[. ]*',lines[0]) if len(lines)==1 else None
 b,r=match.groups() if match and match[1] in boxes and match[2] in rooms else ('','')
 return dict(target_position=rank+1,first_box=listed[0],first_room=where[listed[0]],initial_box=b,initial_room=r,
             follows_initial=int(bool(r) and answer is not None and rooms[answer]==r),
             reports_first=int(rank>0 and (b,r)==(listed[0],where[listed[0]])))
def backend(tag,mode):
 return tag+'_apple_'+mode if mode=='fixed' and (d/(tag+'_apple_'+mode+'.json')).exists() else tag+'_'+mode
def load(tag,mode,source=None):
 name=source or backend(tag,mode)
 receipt=read(name+'.json')
 assert digest(name+'.jsonl')==receipt['sha'] and receipt['weights']==data['weights'][tag]
 assert receipt['manifest']==digest('manifest.json') and receipt['precision']=='FP16' and receipt['gpu']==('Apple MLX' if '_apple_' in name else 'Tesla T4')
 seqs=list(specs(data['rows'],tag,mode))
 assert hashlib.sha256(json.dumps(seqs).encode()).hexdigest()==manifest[mode][tag]
 rows=[json.loads(l) for l in (d/(name+'.jsonl')).read_bytes().splitlines()]
 keys={v['key']:v for v in rows}
 assert len(keys)==len(rows)==receipt['n']==manifest[mode]['n'] and set(keys)=={r[0] for r in seqs}
 out=[]
 if mode=='free':
  next_fields={tuple(key.split('/')):p for key,_,_,p in specs(data['rows'],tag,'fixed')}
 for key,v in sorted(keys.items()):
  i,lab,order,tense,k=key.split('/');s=stories[i]
  a=dict(tag=tag,mode=mode,item=i,frame=s['i'],design=s['kind'],opening=s['l'],old=initial(i),lab=lab,order=order,query=tense,time=int(k),P=rooms[s['first']],G=rooms[s['last']])
  if mode=='free':
   assert 0<len(v['tokens'])<=200 and not set(v['tokens'][:-1])&set(receipt['eos'])
   assert len(v['tokens'])==200 or v['tokens'][-1] in receipt['eos']
   z=parse(v['text'],s,lab,order)
   x=z.pop('choice');y=z.pop('loose')
   a.update(placement_roles(s,v['text'],lab,x))
   lines=v['text'].splitlines(keepends=True)
   first_two=''.join(lines[:2])
   prompt=next_fields[i,lab,order,tense,k]
   a.update(z,loose=status(y,s),winner=status(x,s),verbatim=int(v['text']==orig[i][tag]['texts'][int(k)]),
            records_match=int(first_two==prompt.rsplit("\n",1)[0]+"\n"),
            records_digest=hashlib.sha256(first_two.encode()).hexdigest())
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
  errors=[r for r in a if r['winner'] in 'GO']
  b.update(has_initial=sum(bool(r['initial_room']) for r in a),follows_initial=sum(r['follows_initial'] for r in a),
   nonfirst=sum(r['target_position']>1 for r in a),first_for_target=[r['item'] for r in errors if r['reports_first'] and r['follows_initial']])
  vc=collections.Counter()
  for r in a:
   if r['winner']=='I' or not r['initial_room']:vc['unresolved']+=1
   else:vc[str(int(r['initial_room']==r['P']))+str(r['follows_initial'])+str(int(r['winner']=='P'))]+=1
  b['truth_agreement_accuracy']=dict(vc)
  if not a[0]['time']:
   b['error_partition']=[vc[k] for k in ['100','010','000']]
   assert sum(b['error_partition'])==sum(r['winner'] in 'GO' and bool(r['initial_room']) for r in a)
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
   if g.endswith('_s_original') and (indices[0],'NN','IF') in rows_by_key:
    u['without_final']={o:[dict(id=i,frame=stories[i]['i'],version=stories[i]['l'],original=initial(i),design=stories[i]['kind']) for i in indices if dest(rows_by_key[i,'NN',o])] for o in ('IF','FI')}
  def patterns(subset):
   data={(v['item'],v['lab'],v['order']):v['winner'] for v in a if v['time']==0 and v['lab'] in ['FF','AA']}
   return dict(collections.Counter(''.join(data[i,l,o] for l in ['FF','AA'] for o in ['IF','FI']) for i in subset))
  keys=sorted({x['item'] for x in a})
  u['patterns']={k:patterns([i for i in keys if k=='all' or initial(i)==k]) for k in ('all','G','P')}
  if a[0]['mode']=='free':
   index={(v['item'],v['lab'],v['order'],v['time']):v for v in a}
   paired=u['paired_headings']={}
   for order in ('IF','FI'):
    for time in (0,1):
     fg={i:(index[i,'FF',order,time],index[i,'AA',order,time]) for i in keys}
     def stats(ids):
      pairs=[fg[i] for i in ids]
      def transitions(p):
       return dict(collections.Counter(f['winner']+a['winner'] for f,a in p))
      strict=[(f,a) for f,a in pairs if f['strict'] and a['strict']]
      same=[(f,a) for f,a in strict if f['records_digest']==a['records_digest']]
      return dict(n=len(pairs),all=transitions(pairs),strict=transitions(strict),identical_strict_records=transitions(same),
        exact_both=sum(f['records_match'] and a['records_match'] for f,a in pairs))
     paired[order+'_'+str(time)]={k:stats([i for i in keys if k=='all' or initial(i)==k]) for k in ('all','G','P')}
 return out
def record_labels(tag,primary):
 from lexical import cases,labels
 stem=tag+'_labels'
 rec=read(stem+'.json')
 assert rec['sha']==digest(stem+'.jsonl') and rec['weights']==data['weights'][tag]
 assert rec['manifest']==digest('labels_manifest.json') and rec['tokens']==read(tag+'_fixed.json')['tokens']
 manifest2=read('labels_manifest.json')
 assert hashlib.sha256(json.dumps(list(cases(data,tag))).encode()).hexdigest()==manifest2['prompts'][tag]
 raw=[json.loads(x) for x in (d/(stem+'.jsonl')).read_bytes().splitlines()]
 byid={v['key']:v for v in raw}
 assert len(byid)==len(raw)==rec['n']==1080 and set(byid)=={r[0] for r in cases(data,tag)}
 assert rec['precision']=='FP16' and rec['gpu'] in ('Tesla T4','NVIDIA L4')
 match=sum(np.argmax(byid[x['key']]['scores'])==np.argmax(x['scores']) for x in rec['control'])
 exact=sum(byid[x['key']]==x for x in rec['control'])
 rows=[];overlap=[];changed=[]
 for key,v in sorted(byid.items()):
  i,scheme,h,o,t=key.split('/')
  s=stories[i];z=v['scores']
  assert len(z)==4 and np.isfinite(z).all()
  choice=status(int(np.argmax(z)),s)
  ids=rec['tokens'];top=ids.index(v['top']) if v['top'] in ids else None
  if top is not None:assert z[top]==max(z)
  previous=h*2 if scheme=='IF' else 'NN' if scheme=='SE' and h=='A' else None
  if previous:
   overlap.append(key)
   if primary[tag,i,previous,o,'original',int(t)]['t4_winner']!=choice:changed.append(key)
  rows.append(dict(mode='labels',tag=tag,item=i,frame=s['i'],design=s['kind'],opening=s['l'],old=initial(i),
      lab=scheme+'_'+h,order=o,query='original',time=int(t),P=rooms[s['first']],G=rooms[s['last']],
      winner=choice,open_top=status(top,s),tie=int(z.count(max(z))>1),margin=z[s['last']]-z[s['first']],overlap=int(previous is not None)))
 assert len(overlap)==540
 summary=dict(n=len(rows),repeats=len(overlap),different=changed,gpu=rec['gpu'],seconds=rec['seconds'],checks=len(rec['control']),matched=int(match),exact=exact,groups={})
 for l in labels:
  subset=[dict(v,mode='fixed',lab=v['lab'][-1]*2) for v in rows if v['lab'][:2]==l]
  summary['groups'][l]=summarize(subset)[tag+'_fixed_s_original']
 idx={(v['item'],v['lab'],v['order'],v['time']):v for v in rows}
 items=sorted(orig);frames=sorted({stories[i]['i'] for i in items})
 indices=[frames.index(stories[i]['i']) for i in items]
 b=np.random.default_rng(251245).multinomial(len(frames),[1/len(frames)]*len(frames),size=10000)[:,indices].astype(float)
 b=b/b.sum(axis=1,keepdims=True)
 def ci(z):return [round(float(n),5) for n in (z.mean(),*np.quantile(b@z,[.025,.975]))]
 def delta(label,metric,t):
  def val(i,h,o):
   v=idx[i,label+'_'+h,o,t]
   return v['margin'] if metric=='gap' else 100*(v['winner']=='G')
  return np.array([sum(val(i,'F',o)-val(i,'A',o) for o in ('IF','FI'))/2 for i in items])
 for v in labels:
  g=summary['groups'][v]
  for m in ['goal','gap']:
   z=delta(v,m,0)
   assert ci(z)==g['contrasts'][m]['label']
   g['contrasts'][m]['relative_to_IF']=ci(z-delta('IF',m,0))
   g['contrasts'][m]['final']=ci(delta(v,m,1))
 return rows,summary

def case_index(rows):
 def text(tag):
  return {r['key']:r['text'] for r in map(json.loads,(d/(tag+'_free.jsonl')).read_bytes().splitlines())}
 raw=text('q7')
 indexed={(v['tag'],v['mode'],v['item'],v['lab'],v['order']):v for v in rows if v['query']=='original' and not v['time'] and v['item'] in orig}
 results=[]
 for i in sorted(orig):
  s=stories[i]
  def get(lab,order='IF',mode='free',tag='q7'):return indexed[tag,mode,i,lab,order]
  def room(x):return {'G':rooms[s['last']],'P':rooms[s['first']],'I':'invalid','O':'other'}[x]
  f,a=get('FF'),get('AA')
  old,new=[raw[i+'/'+lab+'/IF/original/0'] for lab in ('FF','AA')]
  oldlines,newlines=old.splitlines(),new.splitlines()
  assert len(oldlines)==len(newlines)==3 and f['verbatim']
  match=f['records_digest']==a['records_digest']
  outcome=('unchanged correct' if f['winner']=='P' else 'corrected with identical records' if match else 'corrected with changed records') if a['winner']=='P' else 'first object in place of target' if a['reports_first'] else 'other error'
  z=dict(id=i,frame=s['i'],design=s['kind'],version=s['l'],object=s['item'],target_position=a['target_position'],initial_room=f['P'],destination=f['G'],
      original_answer=oldlines[-1].split(':')[-1].strip().rstrip('.'),new_answer=newlines[-1].split(':')[-1].strip().rstrip('.'),
      same_records=int(match),outcome=outcome,original_initial=oldlines[0],original_final=oldlines[1],new_initial=newlines[0],new_final=newlines[1])
  for lab in ('FF','AA'):
   for order in ('IF','FI'):
    z['supplied_'+lab+'_'+order]=room(get(lab,order,'fixed')['t4_winner'])
  for scheme in ['IL','SE']:
   for heading in 'FA':
    z[scheme+'_'+heading+'_IF']=room(get(scheme+'_'+heading,'IF','labels')['winner'])
  for lab in ('FF','AA'):z['tulu_free_'+lab+'_IF']=room(get(lab,'IF','free','tulu')['winner'])
  z.update(passage=s['s'],question=s['q0'])
  results.append(z)
 with (dest/'cases45.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,results[0].keys(),lineterminator='\n')
  w.writeheader();w.writerows(results)

def main():
 observations=[];quality={}
 for tag in ('q7','tulu'):
  for mode in ('free','fixed'):
   if not (d/(backend(tag,mode)+'.json')).exists():continue
   a,q=load(tag,mode);observations.extend(a);quality[tag+'_'+mode]=q
 results=dict(controls=quality,groups=summarize(observations))
 paired={(r['tag'],r['item'],r['lab'],r['order'],r['query'],r['time']):r for r in observations if r['mode']=='fixed'}
 gpu=[]
 for t in ('q7','tulu'):
  if not (d/(t+'_fixed.json')).is_file() or quality[t+'_fixed']['hardware']!='Apple MLX':continue
  g,c=load(t,'fixed',t+'_fixed')
  different=[]
  for row in g:
   ref=paired[t,row['item'],row['lab'],row['order'],row['query'],row['time']]
   ref.update(t4_winner=row['winner'],t4_margin=row['margin'],t4_open_top=row['open_top'],t4_tie=row['tie'])
   if ref['winner']!=row['winner']:different.append('/'.join([row['item'],row['lab'],row['order'],row['query'],str(row['time'])]))
  results.setdefault('t4_receipts',{})[t]=dict(**c,same=len(g)-len(different),different=different)
  gpu.extend(g)
 if gpu:
  results['t4_fixed']=summarize(gpu)
  for tag in ('q7','tulu'):
   free=[r for r in observations if r['tag']==tag and r['mode']=='free']
   if not free or tag not in results['t4_receipts']:continue
   for row in free:
    ref=paired[tag,row['item'],row['lab'],row['order'],row['query'],row['time']]
    row['supplied_choice']=ref['t4_winner']
   exact=[r for r in free if r['records_match'] and r['strict']]
   results.setdefault('prefix_comparison',{})[tag]=dict(
    strict_exact=len(exact),agree=sum(v['winner']==v['supplied_choice'] for v in exact),
    discrepancies=['/'.join([v['item'],v['lab'],v['order'],v['query'],str(v['time'])]) for v in exact if v['winner']!=v['supplied_choice']])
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
 if gpu:
  chk=[r for r in observations if 'fp32' in r and 't4_winner' in r]
  results['fp32_t4']=dict(n=len(chk),same=sum(r['fp32']==r['t4_winner'] for r in chk),differences=['/'.join([r['item'],r['lab'],r['order'],r['query'],str(r['time'])]) for r in chk if r['fp32']!=r['t4_winner']])
 for tag in ('q7','tulu'):
  if (d/(tag+'_labels.json')).exists():
   additional,entry=record_labels(tag,paired)
   results.setdefault('record_labels',{})[tag]=entry
   observations.extend(additional)
 if len(results.get('record_labels',{}))==2:case_index(observations)
 results['readings']=dict(rows=len(observations),unique=len(observations)-sum(x.get('overlap',0) for x in observations),gpu_repeats=len(gpu),cpu=len(cpu))
 (dest/'field_results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
 with (dest/'field_cases.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,sorted(set().union(*(v.keys() for v in observations))),lineterminator='\n')
  writer.writeheader();writer.writerows(observations)
 print('Field study:',results['readings']['unique'],'distinct readings,',len(cpu),'CPU checks,',len(gpu),'T4 rankings.')
if __name__=='__main__':main()
