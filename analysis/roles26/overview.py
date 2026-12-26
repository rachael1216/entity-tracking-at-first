"""Compact readout for the paper and public repository."""
from analyze import *
def report(t):
 x=read(t+'_measures.json');b=read(t+'_crossed.json');a=read(t+'_audit.json');c=read(t+'_resolved.json')
 d=x['rank']['all']
 model=dict(all_512=dict(follow=d['follow'],strict_follow=a['strict'],correct=d['correct'],fit_rate=d['rate']),replication_39=x['rank']['selected']['follow'],before_end_78=x['rank']['selected']['xx_pair'],before_end_1024=d['xx_pair'],quartets=b['all']['contrast'],sites={},application={})
 for l,u in x['patch'].items():
  if l.endswith('control'):continue
  site=l.split('_')[0]
  x0=x['readout'][l+'_2']
  rr={'opening_probe_168':x0['onset_n'],'null_interval':x0['null_accuracy'],'opening_quartets_42':x0['cross_n'],'question_transfer':u['time_transfer'],'assignment_interaction':u['content_by_time']}
  rr.update(a['patch'][site]['selected'])
  model['sites'][site]=rr
 for mode in ['rank','free']:
  w=x['route'][mode+'_all']
  model['application'][mode]=dict(whole=w['joint'],cut=w['cut']['joint'],gains=w['cut']['gain'],losses=w['cut']['loss'],change=w['cut']['change'])
  if mode=='rank':model['application'][mode].update(local=w['local']['joint'],both=w['both']['joint'])
 w=c['all']
 model['application']['lookup']=dict(whole=w['full'],cut=w['cut'],gains=w['gain'],losses=w['loss'],change=w['net'])
 return model
if __name__=='__main__':
 tags=['large','q7','tulu']
 rows=list(csv.DictReader(open('cases39.csv')))
 assert len(rows)==39 and [sum(int(r[k]) for r in rows) for k in ['eight','one_move_86']]==[25,5]
 out=dict(openings=512,frames=128,archived_fits=39,selected_frames=21,one_move_overlap=5,rank_per_model=13312,interventions_per_model=3408,greedy_per_model=2560,models={t:report(t) for t in tags})
 Path('summary.json').write_text(json.dumps(out,indent=2)+'\n')
