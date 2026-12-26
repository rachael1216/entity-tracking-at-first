"""Four-way ranking. A token can see only its own causal ancestors."""
import os,time,json,sys,gzip,gc,traceback
from pathlib import Path
import torch,transformers,numpy as np
from build import read,digest
import engine
torch.set_grad_enabled(False)
start=time.time()
def log(*a):print(round(time.time()-start,1),*a,flush=True)
def graph(paths):
    tree={};pids=[];anc=[];leaves=[];ids=[]
    for seq in paths:
        parent=-1
        for depth,t in enumerate(seq):
            z=(parent,t)
            if z not in tree:
                j=len(ids);tree[z]=j
                ids.append(t);pids.append(depth)
                anc.append((anc[parent] if parent>=0 else [])+[j])
            parent=tree[z]
        leaves.append(parent)
        assert [ids[j] for j in anc[parent]]==seq
    return ids,pids,anc,leaves
def packed(data):
    b=len(data);width=max(len(v[0]) for v in data)
    ids=[];pos=[]
    mask=np.full((b,width,width),-65504,dtype=np.float16)
    for i,(tokens,positions,paths,leaves) in enumerate(data):
        pad=[0]*(width-len(tokens))
        ids.append(tokens+pad);pos.append(positions+pad)
        for j,ancestors in enumerate(paths):mask[i,j,ancestors]=0
        mask[i,len(tokens):,0]=0
    inputs=model.get_input_embeddings()(torch.tensor(ids)).to(dev)
    att=torch.from_numpy(mask).unsqueeze(1).to(dev)
    h=model.model(inputs_embeds=inputs,attention_mask=att,position_ids=torch.tensor(pos,device=dev),use_cache=False).last_hidden_state
    idx=torch.tensor([v[3] for v in data],device=dev)
    v=h[torch.arange(b,device=dev)[:,None],idx]
    a=torch.nn.functional.linear(v,head)
    assert torch.isfinite(a).all()
    return a.cpu().float().numpy()
def direct(rows):
    n=len(rows);width=max(map(len,rows))
    def left(row,add):return [0]*(width-len(row))+row if add else row+[0]*(width-len(row))
    x=torch.tensor([left(r,tag!='large') for r in rows])
    mask=torch.tensor([left([1]*len(r),tag!='large') for r in rows],device=dev)
    if tag=='large':
        a=model(input_ids=x.to(dev),attention_mask=mask,decoder_input_ids=torch.zeros((n,1),dtype=torch.long,device=dev),use_cache=False).logits[:,0,room_ids]
    else:
        pos=mask.cumsum(-1)-1;pos.masked_fill_(mask==0,0)
        z=model.model(inputs_embeds=model.get_input_embeddings()(x).to(dev),attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state[:,-1,:]
        a=torch.nn.functional.linear(z,head)
    assert torch.isfinite(a).all()
    return a.float().cpu().numpy()
def fit(fn,rows):
    try:return fn(rows)
    except torch.cuda.OutOfMemoryError:
        if len(rows)<2:raise
    gc.collect();torch.cuda.empty_cache()
    mid=len(rows)//2
    return np.concatenate([fit(fn,rows[:mid]),fit(fn,rows[mid:])])
def prompt(key):
    s,qq,_=deck[key[:-1]]
    q=qq['BIEP'.index(key[-1])]
    if tag=='large':return s+' '+q+' Give the room. Answer:'
    content=s+'\n'+q+' Give the room.'
    if tag=='q7':return '<|im_start|>user\n'+content+'<|im_end|>\n<|im_start|>assistant\nThe answer is the'
    return tok.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)+'The answer is the'
def groups(form):
    return [[o+form+e+m+q for e in '01' for m in '01' for q in ('P' if tag=='large' and form!='F' else 'BIEP')] for o in openings]
def prepare(keys):
    return dict(zip(keys,tok([prompt(k) for k in keys],add_special_tokens=tag=='large').input_ids))
def audit():
    keys=sum([groups(f)[:3] for f in 'CKF'],[])
    enc=prepare(sum(keys,[]))
    val=np.concatenate([fit(direct,[enc[k] for k in r]) for r in keys])
    packed_z=np.concatenate([fit(packed,[graph([enc[k] for k in r]) for r in keys[i:i+4]]) for i in range(0,len(keys),4)]).reshape(-1,4)
    diff=np.abs(val-packed_z)
    n=len(val)
    return dict(n=n,exact=int((val.argmax(1)==packed_z.argmax(1)).sum()),mae=float(diff.mean()),max=float(diff.max()),sample=sum(keys,[]),plain=val.tolist(),packed=packed_z.tolist())
def save(block,result):
    name=tag+'_'+block
    f=Path('out')/(name+'.json.gz')
    v=dict(tag=tag,block=block,scores=result,lock=lock,mode=mode,audit=test,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,transformers=transformers.__version__,elapsed=time.time()-start,weights=weights,ids=room_ids)
    t=f.with_suffix('.tmp');t.write_bytes(gzip.compress(json.dumps(v,separators=(',',':')).encode()));t.replace(f)
    log('SAVED',name,len(result),digest(f))
def run(form):
    g=groups(form)
    result={};paths=prepare(sum(g,[]))
    if mode=='packed':
        packs=[graph([paths[k] for k in keys]) for keys in g]
        order=sorted(range(len(packs)),key=lambda i:len(packs[i][0]))
        bs=8 if torch.cuda.mem_get_info()[0]>3.4e9 else 4
        log('sizes',form,bs,len(packs[order[0]][0]),len(packs[order[-1]][0]))
        for i in range(0,len(order),bs):
            idx=order[i:i+bs];out=fit(packed,[packs[k] for k in idx])
            for j,w in zip(idx,out):result.update(zip(g[j],w.tolist()))
            if i%64==0:log(tag,form,len(result),len(paths))
    else:
        names=sorted(paths,key=lambda k:len(paths[k]))
        bs=48 if tag=='large' else 24
        for i in range(0,len(names),bs):
            part=names[i:i+bs]
            out=fit(direct,[paths[k] for k in part])
            result.update(zip(part,out.tolist()))
            if i%(bs*32)==0:log(tag,form,len(result),len(paths))
    assert set(result)==set(paths)
    save(form,result)
if __name__=='__main__':
    tag=sys.argv[1];dev='cuda'
    lock=read('lock.json')
    for f,h in lock.items():assert digest(f)==h,f
    inp=read('items.json');deck=inp['data']
    openings=sorted(k[:5] for k in deck if k.endswith('C00'))
    assert len(openings)==512
    weights=read('weights.json')[tag]
    if tag=='large':
        loc=str(Path('large').resolve())
        assert weights=={'model.safetensors':digest('large/model.safetensors')}
        tok=transformers.AutoTokenizer.from_pretrained(loc,local_files_only=True)
        model=transformers.T5ForConditionalGeneration.from_pretrained(loc,local_files_only=True,dtype=torch.bfloat16).eval().to(dev)
        w=[tok.encode(x,add_special_tokens=False) for x in inp['rooms']]
    else:
        engine.load(tag);model=engine.model;tok=engine.tok
        assert engine.weights==weights
        w=[engine.enc(' '+x) for x in inp['rooms']]
    assert all(len(x)==1 for x in w)
    room_ids=[x[0] for x in w];log('model',tag,room_ids,torch.cuda.get_device_name(0),transformers.__version__)
    mode='direct';test={}
    if tag!='large':
        head=model.lm_head.weight[room_ids].to(dev)
        try:
            test=audit()
            log('check',test['n'],test['exact'],test['mae'],test['max'])
            if test['exact']/test['n']>=.99 and test['mae']<.04 and test['max']<.2:mode='packed'
        except Exception:
            traceback.print_exc();torch.cuda.empty_cache()
    else:
        keys=[o+f+e+q for f in 'CK' for o in openings[:4] for e in ['00','01','10','11'] for q in 'BIE']
        vec=prepare(keys)
        test=dict(sample=keys,plain=np.concatenate([direct([vec[k] for k in keys[j:j+48]]) for j in [0,48]]).tolist())
    log('mode',mode)
    for form in sys.argv[2:] or list('KCF'):
        if not Path('out',tag+'_'+form+'.json.gz').exists():run(form)
    log('COMPLETE',tag)
