from pathlib import Path
import sys,os,time,hashlib,json,collections,gc
import numpy as np
import torch,transformers
from transformers import AutoTokenizer,T5ForConditionalGeneration
from safetensors.torch import load_file
import engine
os.environ['TOKENIZERS_PARALLELISM']='false'
torch.set_grad_enabled(False)
def read(n):return json.loads(Path(n).read_bytes())
def sha(n):return engine.digest(Path(n))
deck=read('stories.json')
S=read('split.json')
R=S['rooms']
expected=read('weights.json')
dev=os.getenv('TEST_DEVICE','cuda')
pilot=dev!='cuda'
device=torch.device(dev)
out=Path('out')
if pilot:out=Path('log')
def init(name):
 global tag,m,tok,ids,blocks,cut,dtype,weights,bs
 tag=name
 if tag=='large':
  loc=Path(os.getenv('T5_HOME','large')).absolute()
  f=loc/'model.safetensors'
  weights={'model.safetensors':sha(f)}
  if not pilot:assert weights==expected[tag],weights
  tok=AutoTokenizer.from_pretrained(str(loc),local_files_only=True)
  dtype=torch.bfloat16
  if pilot:
   cfg=transformers.T5Config.from_pretrained(loc)
   with torch.device('meta'):m=T5ForConditionalGeneration(cfg)
   missing,extra=m.load_state_dict(load_file(f),assign=True,strict=False)
   assert not extra and set(missing)<={'encoder.embed_tokens.weight','decoder.embed_tokens.weight','lm_head.weight'}
   m.tie_weights()
  else:
   m=T5ForConditionalGeneration.from_pretrained(str(loc),local_files_only=True,dtype=dtype)
  m=m.eval().to(device)
  blocks=m.decoder.block
  ss=[tok.encode(w,add_special_tokens=False) for w in R]
  bs=56 if not pilot else 4
 else:
  engine.load(tag)
  weights=engine.weights
  assert weights==expected[tag]
  m,tok=engine.model,engine.tok
  dtype=torch.float16
  blocks=m.model.layers
  ss=[engine.enc(' '+w) for w in R]
  if torch.cuda.get_device_properties(0).total_memory>20e9:
   m.lm_head.to(device)
  bs=48 if torch.cuda.mem_get_info()[0]>4e9 else 12
 assert all(len(x)==1 for x in ss)
 ids=[x[0] for x in ss]
 cut=[len(blocks)*i//4 for i in (1,2,3)]
 print('model',tag,cut,ids,bs)
def text(k,free=False):
 u,j=k[:-1],k[-1]
 s,qs,*_=deck[u]
 if j=='c':s=s.split(' Next,')[0];j='0'
 q=qs[int(j)]
 if free:
  instr='Answer with only the exact room name from the passage. Do not add explanations.'
  content='Passage: '+s+'\nQuestion: '+q
  if tag=='large':return instr+'\n'+content+'\nAnswer:'
  if tag=='q7':return '<|im_start|>system\n'+instr+'<|im_end|>\n<|im_start|>user\n'+content+'<|im_end|>\n<|im_start|>assistant\n'
  return tok.apply_chat_template([dict(role='user',content=instr+'\n'+content)],tokenize=False,add_generation_prompt=True)
 if tag=='large':return s+' '+q+' Give the room. Answer:'
 content=s+'\n'+q+' Give the room.'
 prefix='<|im_start|>user\n'+content+'<|im_end|>\n<|im_start|>assistant\n' if tag=='q7' else tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
 return prefix+'The answer is the'
def encode(k,free=False):return tok.encode(text(k,free),add_special_tokens=tag=='large')
def inp(data):
 n=max(map(len,data));v=[];a=[]
 for d in data:
  pad=[0]*(n-len(d));att=[1]*len(d)
  if tag=='large':v.append(d+pad);a.append(att+pad)
  else:v.append(pad+d);a.append(pad+att)
 x=torch.tensor(v);mask=torch.tensor(a,device=device)
 if tag=='large':
  return dict(input_ids=x.to(device),attention_mask=mask,decoder_input_ids=torch.zeros((len(v),1),device=device,dtype=torch.long))
 pos=mask.cumsum(-1)-1;pos.masked_fill_(mask==0,0)
 return dict(inputs_embeds=m.get_input_embeddings()(x).to(device),attention_mask=mask,position_ids=pos)
def infer(data,site=0,donor=None,record=False):
 hs={};hooks=[]
 def fn(i):
  def run(module,args,o):
   x=o[0] if isinstance(o,tuple) else o
   if record:hs[i]=x[:,-1,:].detach().clone()
   if i==site:
    v=x.clone();v[:,-1,:]=donor
    return (v,)+o[1:] if isinstance(o,tuple) else v
  return run
 for j in (cut if record else [site]):
  if j:hooks.append(blocks[j-1].register_forward_hook(fn(j)))
 try:
  if tag=='large':
   y=m(**inp(data),use_cache=False).logits[:,-1,ids]
  else:
   x=m.model(**inp(data),use_cache=False).last_hidden_state[:,-1,:]
   y=torch.nn.functional.linear(x,m.lm_head.weight[ids].to(device))
 finally:
  for h in hooks:h.remove()
 assert torch.isfinite(y).all()
 return y.float().cpu().numpy(),(torch.stack([hs[j] for j in cut]).cpu() if record else None)
def ranked():
 keys=[k+str(j) for k in deck for j in range(3)]+[k+'c' for k in deck if k.endswith('xx0')]
 assert len(set(keys))==13312
 if pilot:keys=[k for k in keys if k[:3]=='009' and 'xx' in k]
 vec={k:encode(k) for k in keys}
 keys=sorted(keys,key=lambda k:len(vec[k]))
 values={};storage={}
 for t in range(0,len(keys),bs):
  part=keys[t:t+bs]
  a,h=infer([vec[k] for k in part],record=True)
  values.update(zip(part,a.tolist()))
  for n,k in enumerate(part):
   if 'xx' in k and k[-1]!='c' :storage[k]=h[:,n].clone()
  if t%(bs*40)==0:print(tag,'rank',t,len(keys),round(time.time()-start,1))
 return vec,values,storage
def fit(H,Y,Z):
 mu=H.mean(0);H=H-mu;Z=Z-mu
 G=H@H.T
 lam=.01*np.trace(G)/len(G)
 A=np.linalg.solve(G+lam*np.eye(len(G)),H@Z.T).T
 return (A@(Y-Y.mean(0))+Y.mean(0))
def probe(h):
 if pilot:return {}
 tr=sorted(k for k in h if k[5]=='L' and int(k[:3]) in S['train'] and k[-1]=='0')
 te=sorted(k for k in h if k[5]=='L' and int(k[:3]) not in S['train'] and k[-1]!='0')
 assert len(tr)==600 and len(te)==848
 rng=np.random.default_rng(26039)
 y=np.array([deck[k[:-1]][2] for k in tr])
 z=np.array([np.argsort(rng.random((128,4)),axis=1)[[int(k[:3]) for k in tr],y] for j in range(100)])
 yy=np.eye(4)[np.vstack([y,z]).T].reshape(len(y),-1)
 results={}
 for l,n in enumerate(cut):
  get=lambda b:torch.stack([h[k][l] for k in b]).float().numpy().astype(np.float64)
  pred=fit(get(tr),yy,get(te)).reshape(len(te),101,4)
  results[n]=dict(keys=te,scores=pred[:,0,:].round(7).tolist(),permuted=pred[:,1:,:].round(6).tolist())
 return results
def patch(h,v,r):
 a=[k for k in h if k[:5] in patch_keys and k[5]=='L' and k[-1] in '12']
 assert len(a)==len(patch_keys)*4
 result={}
 for l,n in enumerate(cut):
  rows=[]
  for k in sorted(a):
   same=k[:5]+'C'+k[6:]
   rev=k[:4]+str(1-int(k[4]))+'C'+k[6:]
   opp=k[:-1]+str(3-int(k[-1]))
   for mode,donor in [('self',k),('time',opp),('local',same),('swap',rev)]:
    rows.append((k,mode,donor))
  rec={}
  for i in range(0,len(rows),bs):
   part=rows[i:i+bs]
   donors=torch.stack([h[d][l] for k,o,d in part]).to(device)
   a0,_=infer([v[k] for k,o,d in part],n,donors)
   for (k,o,d),b in zip(part,a0.tolist()):rec.setdefault(k,{})[o]=b
  result[n]=rec
  print(tag,'patch',n,len(rec),'self match',sum(np.argmax(s['self'])==np.argmax(r[k]) for k,s in rec.items()))
 return result
def free():
 keys=[k+q for k in deck if k[5:8]=='Lxx' for q in ('0','1','c') if q!='c' or k[8]=='0']
 if pilot:keys=keys[:4]
 rows=sorted([(k,None,0,encode(k,True)) for k in keys],key=lambda t:len(t[-1]))
 res={}
 for t in range(0,len(rows),bs):
  chunk=rows[t:t+bs]
  if tag=='large':
   z=inp([r[-1] for r in chunk]);z.pop('decoder_input_ids')
   y=m.generate(**z,max_new_tokens=16,do_sample=False,num_beams=1)
   texts=tok.batch_decode(y,skip_special_tokens=True)
  else:texts=[d['text'] for d in engine.dispatch(chunk,'C')]
  res.update(zip([c[0] for c in chunk],texts))
  if t%(bs*20)==0:print(tag,'free',t,round(time.time()-start,1))
 return res
def save(what,payload):
 import gzip
 f=out/f'{tag}_{what}.json.gz'
 data=dict(tag=tag,mode=what,weights=weights,stories=sha('stories.json'),plan=sha('PLAN.md'),split=sha('split.json'),code=sha('infer.py'),blocks=cut,room_ids=ids,device=torch.cuda.get_device_name() if not pilot else dev,dtype=str(dtype),torch=torch.__version__,transformers=transformers.__version__,elapsed=time.time()-start,data=payload)
 p=f.with_suffix('.part')
 with gzip.open(p,'wt',compresslevel=3) as g:json.dump(data,g,separators=(',',':'),allow_nan=False)
 p.replace(f)
 print('saved',f,sha(f),round(time.time()-start,2))
if __name__=='__main__':
 patch_keys=S['cases']+S['control'] if not pilot else ['00901']
 start=time.time()
 with torch.inference_mode():
  init(sys.argv[1])
  v,r,h=ranked()
  save('rank',r)
  save('patch',patch(h,v,r))
  save('probe',probe(h))
  save('free',free())
