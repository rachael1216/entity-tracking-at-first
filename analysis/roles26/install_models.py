"""Fetch the released floating-point checkpoint(s) in the current working directory."""
from pathlib import Path
from huggingface_hub import snapshot_download
import sys
models={'large':('google/flan-t5-large','main'),'q7':('Qwen/Qwen2.5-7B-Instruct','a09a35458c702b33eeacc393d103063234e8bc28'),
 'mis':('mistralai/Mistral-7B-Instruct-v0.3','c170c708c41dac9275d15a8fff4eca08d52bab71'),
 'tulu':('allenai/Llama-3.1-Tulu-3-8B','666943798adbde0b1aff34626007e26986a3c107')}
if __name__=='__main__':
 for tag in sys.argv[1:] or models:
  m,rev=models[tag]
  snapshot_download(m,revision=rev,local_dir=tag,allow_patterns=['spiece.model','model*.safetensors','model.safetensors.index.json','config.json','generation_config.json','tokenizer.json','tokenizer.model*','tokenizer_config.json','special_tokens_map.json','chat_template.jinja'],max_workers=3)
  Path(tag+'.ok').write_text(rev)
