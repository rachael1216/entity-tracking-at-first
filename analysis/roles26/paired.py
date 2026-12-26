"""How many apparent replications follow the target when both goals exchange places?"""
from analyze import *
def run(tags):
 out={};flags={};rows=[]
 for t in tags:
  z=load(t,'rank')
  def answer(k):return role(k,int(np.argmax(z[k])))
  for o in J:
   u=[o+'Lxx'+n for n in '01']
   b=[''.join(answer(k+j) for j in '21') for k in u]
   tie=[any(z[k+j].count(max(z[k+j]))>1 for j in '21') for k in u]
   rows.append(dict(checkpoint=t,opening=o,selected=int(o in C),original=b[0],reversed=b[1],tied=int(any(tie))))
   flags[t,o]=b,tie
  out[t]={}
  for group,openings in ALL.items():
   w={}
   for goal in ['12','P2','22','B2']:
    b=[sum(k==goal for k in flags[t,o][0]) for o in openings]
    hits=[q==2 for q in b]
    w[goal]=dict(passages=sum(b),singles=b.count(1),both=sum(hits),strict_both=sum(q==2 and not any(flags[t,o][1]) for q,o in zip(b,openings)),pair_rate=boot(hits,[o[:3] for o in openings]))
    assert w[goal]['singles']+2*w[goal]['both']==w[goal]['passages']
   out[t][group]=w
  print(t,'both orders',[(k,out[t][k]['12']) for k in ['selected','all']])
 for t in tags[1:]:
  gain=[int(flags['large',o][0]==['12','12'])-int(flags[t,o][0]==['12','12']) for o in J]
  out['large_minus_'+t]=boot(100*np.array(gain),[o[:3] for o in J])
 table('paired.csv',rows)
 Path('paired.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1:] or ['large','q7','tulu'])
