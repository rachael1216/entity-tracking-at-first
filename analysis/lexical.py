"""Independent manipulation of the record labels and answer heading."""
from conditions import texts
labels=('IF','IL','SE')
def cases(deck,tag):
 for s in deck['rows']:
  if not s['id'].startswith('s'):continue
  for names in labels:
   for h in 'FA':
    for o in ['IF','FI']:
     for q in (0,1):
      inst,c,p=texts(s,tag,h,h,o,q)
      if names=='IL':
       inst=inst.replace('final','last').replace('Final:', 'Last:')
       p=p.replace('Final:','Last:')
      if names=='SE':
       inst=inst.replace('initial','start').replace('final','end').replace('Initial:', 'Start:').replace('Final:','End:')
       p=p.replace('Initial:','Start:').replace('Final:','End:')
      if names!='IF':assert (inst+c+p).lower().count('final')==2*(h=='F')
      assert p.splitlines()[-1]==('Final Answer:' if h=='F' else 'Answer:')
      yield f"{s['id']}/{names}/{h}/{o}/{q}",inst,c,p
