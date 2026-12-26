"""Full, noninteger checkpoint inference for a 15 GiB T4. CPU input lookup; no weight compression."""
import sys,time,os,hashlib,math,json,gzip,gc,inspect,traceback,itertools,collections
from pathlib import Path
import torch,transformers
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
from safetensors import safe_open
os.environ['TOKENIZERS_PARALLELISM']='false'
torch.set_num_threads(2)
torch.set_grad_enabled(False)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
out=Path('out');out.mkdir(exist_ok=True)
def write(p,v):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def load(name):
 from accelerate import init_empty_weights
 from accelerate.utils import set_module_tensor_to_device
 global model,tok,device,tag,ends,weights,labels
 tag=name;d=Path(name);device='cuda:0'
 while not Path(name+'.ok').exists():time.sleep(3)
 print('loading',name,time.time(),torch.cuda.mem_get_info(),flush=True)
 cfg=AutoConfig.from_pretrained(str(d.absolute()),local_files_only=True)
 cfg._attn_implementation='sdpa'
 with init_empty_weights(include_buffers=False):model=AutoModelForCausalLM.from_config(cfg,dtype=torch.float16)
 expected=set(dict(model.named_parameters()))
 files=sorted(d.glob('model*.safetensors'));weights={}
 for p in files:
  print(p.name,time.time(),flush=True)
  with safe_open(str(p),framework='pt',device='cpu') as f:
   for k in f.keys():
    if k not in expected:raise RuntimeError('unexpected weight '+k)
    target='cpu' if k=='model.embed_tokens.weight' or (name=='tulu' and k=='lm_head.weight') else device
    tensor=f.get_tensor(k)
    set_module_tensor_to_device(model,k,target,value=tensor,dtype=torch.float16)
    expected.remove(k)
    del tensor
  weights[p.name]=digest(p)
 assert not expected,expected
 for mod in model.modules():
  for key,buf in list(mod.named_buffers(recurse=False)):setattr(mod,key,buf.to(device))
 for mod in model.modules():
  if hasattr(mod,'original_inv_freq') and isinstance(mod.original_inv_freq,torch.Tensor):mod.original_inv_freq=mod.original_inv_freq.to(device)
 model.eval()
 assert all(v.dtype==torch.float16 for v in model.parameters())
 tok=AutoTokenizer.from_pretrained(str(d.absolute()),local_files_only=True)
 ends=set([tok.eos_token_id]);q=model.generation_config.eos_token_id
 ends.update(q if isinstance(q,list) else [q])
 if name=='q7':ends.add(151643)
 labels={}
 print('loaded',name,torch.cuda.mem_get_info(),sum(p.numel() for p in model.parameters()),tok.__class__,ends)
def unload():
 global model,tok
 del model,tok;gc.collect();torch.cuda.empty_cache()
def enc(s):return tok.encode(s,add_special_tokens=False)
@torch.inference_mode()
def batch(part,b):
 n=len(part);m=max(len(v[3]) for v in part)
 v=torch.tensor([[0]*(m-len(x[3]))+x[3] for x in part])
 mask=torch.tensor([[0]*(m-len(x[3]))+[1]*len(x[3]) for x in part],device=device)
 h=model.get_input_embeddings()(v).to(device)
 pos=mask.cumsum(-1)-1;pos.masked_fill_(mask==0,0)
 if b in 'ABK':
  last=model.model(inputs_embeds=h,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state[:,-1,:].contiguous()
  assert torch.isfinite(last).all()
  ids=[labels[b,x[2]] for x in part]
  allids=sorted(set(sum(ids,[])))
  pred=torch.nn.functional.linear(last,model.lm_head.weight[allids].to(device)).float().tolist()
  return [dict(scores=[a[allids.index(k)] for k in u]) for a,u in zip(pred,ids)]
 finished=[False]*n;got=[[] for x in part];cache=None
 for step in range(200 if b=='D' else 16):
  out0=model.model(inputs_embeds=h,attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True)
  last=out0.last_hidden_state[:,-1,:].contiguous()
  if tag=='tulu':
   # Keep the CPU copy and score the full, unquantized vocabulary in FP16 tiles on CUDA.
   logits=torch.cat([torch.nn.functional.linear(last,w.to(device)) for w in model.lm_head.weight.split(16384,0)],dim=1)
  else:logits=model.lm_head(last)
  assert torch.isfinite(logits).all()
  top=logits.argmax(-1).cpu()
  if b=='X':
   return [dict(top=t,word=tok.decode([t]),logits=z) for t,z in zip(top.tolist(),logits.float().cpu().tolist())]
  for a,t in enumerate(top.tolist()):
   if not finished[a]:got[a].append(t);finished[a]=t in ends
  if all(finished):break
  cache=out0.past_key_values;del out0
  h=model.get_input_embeddings()(top[:,None]).to(device)
  mask=torch.cat([mask,torch.ones_like(mask[:,:1])],1)
  pos=pos[:,-1:]+1
 return [dict(text=tok.decode(a,skip_special_tokens=True),tokens=a) for a in got]
def dispatch(part,b):
 error=False
 try:return batch(part,b)
 except torch.cuda.OutOfMemoryError:
  if len(part)==1:raise
  error=True
 if error:
  gc.collect();torch.cuda.empty_cache()
  mid=len(part)//2
  return dispatch(part[:mid],b)+dispatch(part[mid:],b)
