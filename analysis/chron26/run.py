"""T5. Cache the encoder. Trace a late cross-attention mask by restoring block 18."""
import time,os,sys,json,hashlib,gzip
from pathlib import Path
os.environ.update(TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_DOWNLOAD_TIMEOUT='180')
import torch, transformers
from transformers import AutoTokenizer,T5ForConditionalGeneration
from huggingface_hub import snapshot_download
from build import read,digest
torch.set_grad_enabled(False)
torch.set_num_threads(2)
start=time.time()
def log(*a):print(round(time.time()-start,1),*a,flush=True)
def check():
    src=read('lock.json')
    for f,h in src.items():assert digest(f)==h,f
    return src
def getmodel():
    loc=Path(os.getenv('T5_HOME','large')).resolve()
    if not (loc/'model.safetensors').exists():
        for i in range(3):
            try:
                snapshot_download('google/flan-t5-large',local_dir=loc,allow_patterns=['model.safetensors','spiece.model','config.json','generation_config.json','tokenizer*','special_tokens_map.json'],max_workers=3)
                break
            except Exception as e:log('Retry',i,type(e).__name__);time.sleep(4)
    sha=digest(loc/'model.safetensors')
    assert sha in ['a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e','93ba3c3c6f47be0010ed9f68481e6e3bed4db3e58c129b82989729077ac81147']
    return loc,sha
def encode(tok,data):
    rooms=data['rooms']
    def unit(word):
        y=tok.encode(word,add_special_tokens=False)
        assert len(y)==1
        return y[0]
    ids={w:unit(w) for w in rooms+['red','blue','green','black']}
    prompts={}
    for k,(s,q,pos,roles,col) in data['data'].items():
        for i,l in enumerate('BIE'):
            prompts[k+l]=s+' '+q[i]+' Give the room. Answer:'
    batch=tok(list(prompts.values()),return_offsets_mapping=True)
    encoded={}
    for idx,(key,prompt) in enumerate(prompts.items()):
        s,q,pos,roles,col=data['data'][key[:-1]]
        tokens=batch.input_ids[idx]
        offsets=batch.offset_mapping[idx]
        jj=[next(j for j,(a,b) in enumerate(offsets) if a<=p<b) for p in pos]
        order=roles[1:3][::1 if key[6]==key[7] else -1]
        assert [tokens[j] for j in jj]==[ids[col[i]] for i in order]
        encoded[key]=(tokens,jj,[ids[w] for w in rooms+col])
    log('Token audit',len(encoded),max(len(v[0]) for v in encoded.values()),ids)
    assert len(encoded)==15360
    return encoded
def run():
    lock=check()
    loc,sha=getmodel()
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True,use_fast=True)
    data=read('items.json')
    enc=encode(tok,data)
    if '--verify-only' in sys.argv:return
    dev=os.getenv('DEVICE','cuda')
    if dev=='cuda':assert torch.cuda.is_available()
    model=T5ForConditionalGeneration.from_pretrained(str(loc),local_files_only=True,torch_dtype=torch.bfloat16).eval().to(dev)
    assert model.shared.weight.dtype==torch.bfloat16
    assert len(model.decoder.block)==24
    block=model.decoder.block[17]
    hardware=torch.cuda.get_device_name(0) if dev=='cuda' else dev
    out=Path('out');out.mkdir(exist_ok=True)
    log(hardware,torch.__version__,transformers.__version__,sha)
    def compute(keys):
        n=len(keys)
        width=max(len(enc[k][0]) for k in keys)
        ts=lambda a:torch.tensor(a,dtype=torch.long,device=dev)
        inputs=ts([enc[k][0]+[0]*(width-len(enc[k][0])) for k in keys])
        mask=ts([[1]*len(enc[k][0])+[0]*(width-len(enc[k][0])) for k in keys])
        pos=ts([enc[k][1] for k in keys])
        cand=ts([enc[k][2] for k in keys])
        hid=model.encoder(input_ids=inputs,attention_mask=mask,return_dict=True).last_hidden_state
        dec=inputs.new_zeros((n,1))
        saved=[]
        def hook(module,args,o):
            if not saved:
                saved.append((o[0] if isinstance(o,tuple) else o).clone())
                return
            if isinstance(o,tuple):return (saved[0],)+o[1:]
            return saved[0]
        def score(mx,restore):
            handle=block.register_forward_hook(hook) if restore else None
            try:
                y=model(encoder_outputs=(hid,),attention_mask=mx,decoder_input_ids=dec,use_cache=False,return_dict=True).logits[:,0]
            finally:
                if handle is not None:handle.remove()
            return y.gather(1,cand)
        z=score(mask,True)
        assert len(saved)==1
        sham=score(mask,True)
        assert torch.equal(z,sham)
        mats=[z]
        for late in (True,False):
            for i in (0,1):
                mod=mask.clone()
                mod.scatter_(1,pos[:,i:i+1],0)
                assert torch.equal(mod.sum(1),mask.sum(1)-1)
                mats.append(score(mod,late))
        scores=torch.stack(mats,dim=1).float().cpu()
        assert torch.isfinite(scores).all()
        return scores.tolist()
    bs=int(os.getenv('BS','48'))
    for form in 'RCK':
        keys=sorted([k for k in enc if k[5]==form],key=lambda k:len(enc[k][0]))
        f=out/(form+'.json.gz')
        if f.exists():
            assert json.loads(gzip.decompress(f.read_bytes()))['lock']==lock
            continue
        result={}
        for i in range(0,len(keys),bs):
            rows=keys[i:i+bs]
            result.update(zip(rows,compute(rows)))
            if i%(bs*20)==0:log(form,len(result),len(keys))
        assert set(result)==set(keys)
        rec=dict(form=form,hardware=hardware,elapsed=time.time()-start,torch=torch.__version__,transformers=transformers.__version__,sha=sha,dtype='bfloat16',batch=bs,lock=lock,shams=len(result),scores=result)
        temp=f.with_suffix('.tmp')
        temp.write_bytes(gzip.compress(json.dumps(rec,separators=(',',':')).encode()))
        temp.replace(f)
        log('saved',form,len(keys),digest(f))
    log('FINISHED')
if __name__=='__main__':run()
