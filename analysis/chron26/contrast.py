"""Follow-up checks of the same openings, including the 39 selected on original stories."""
from pathlib import Path
from collections import defaultdict
import csv,json
from audit import ci,read,get
base=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(base/'trials.csv')))
def group(form):
    d=defaultdict(list)
    for t in rows:
        if t['form']==form:d[t['opening']].append(t)
    assert list(d)==sorted(d) and len(d)==512
    assert all([s['id'][-2:] for s in v]==['00','11','01','10'] for v in d.values())
    return d
def stats(g,m):
    def gap(q):return sum(float(t[m+'_'+q]) for t in g[2:])/2
    def answer(t):return t[m+'_rooms']
    before=gap('B')
    between=gap('I')
    return dict(b=before,i=between,B_event_I_text=int(before>0>between),
        opposite=int(before<0<between),both_time=int(before>0 and between>0),both_mention=int(before<0 and between<0),
        always=int(all(answer(t)[0]=='I' and answer(t)[1]=='IE'[int(t['conflict'])] for t in g)),
        earlier_wrong=int(all(answer(t)[0]=='I' for t in g)),first_print=int(all(answer(t)[0]=='IE'[int(t['conflict'])] for t in g)))
def summarise(form):
    openings=group(form)
    summary={}
    ref=get(form)['scores']
    def strict(t,questions='BIE',m=0):
        return all((v:=ref[t['id']+q][m][:4]).count(max(v))==1 for q in questions)
    allpairs=[]
    for sample in ['all','selected']:
        view=[g for g in openings.values() if sample=='all' or g[0]['selected']=='1']
        a=[t for g in view for t in g[2:]]
        raw=[stats(g,'raw') for g in view]
        eligible=[t for t in a if t['raw_rooms']=='IIE']
        r=summary[sample]=dict(n=len(view),calibrated_earlier=len(eligible),unique_eligible=sum(strict(t) for t in eligible))
        for m in ['raw','late1','late2','full1','full2']:
            mm=[stats(g,m) for g in view]
            r[m]={k:sum(t[k] for t in mm) for k in raw[0] if k not in ('b','i')}
            r[m]['repair_earlier']=sum(t[m+'_rooms']=='PIE' for t in eligible)
            r[m]['remains_earlier']=sum(t[m+'_rooms'][0]=='I' for t in eligible)
            r[m]['control_losses']=sum(t[m+'_rooms'][1:]!='IE' for t in eligible)
            r[m]['retained_signs']=sum(t['B_event_I_text'] and v['B_event_I_text'] for t,v in zip(raw,mm))
            r[m]['both_questions_split']=sum(t[m+'_rooms'][:2]=='IE' for t in a)
            if m=='raw':
                r[m]['strict_always']=sum(t['always'] and all(strict(z,'BI') for z in g) for g,t in zip(view,mm))
                if sample=='all':
                    allpairs=[dict(form=form,opening=g[0]['opening'],**t) for g,t in zip(view,mm)]
                    r['opposed_percent']=ci([100*x['B_event_I_text'] for x in raw])
                    r['B_minus_I']=ci([t['b']-t['i'] for t in raw])
    return summary,allpairs
results={};rows2=[]
for form in 'CK':
    obj,rr=summarise(form)
    results[form]=obj;rows2.extend(rr)
    print(form,obj['all']['raw'],obj['all']['opposed_percent'],obj['all']['B_minus_I'])
    print('earlier',obj['all']['unique_eligible'],'late',obj['all']['late2'])
c,k=rows2[:512],rows2[512:]
assert [t['opening'] for t in c]==[t['opening'] for t in k]
results['K_minus_C_pp']=ci([100*(v['B_event_I_text']-u['B_event_I_text']) for u,v in zip(c,k)])
results['K_minus_C_gap']=ci([v['b']-v['i']-u['b']+u['i'] for u,v in zip(c,k)])
print(results['K_minus_C_pp'],results['K_minus_C_gap'])
(base/'contrast.json').write_text(json.dumps(results,indent=2)+'\n')
with open(base/'contrasts.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows2[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows2)
