"""Answer transitions, tie checks and denominators for the paper."""
from pathlib import Path
import json,csv,sys
from collections import Counter
import numpy as np
import audit as a
def tab(arr):
    return [int(v) for v in [arr.count(ch) for ch in 'PIEH']]
def compare(r,rec):
    f=[s for s in r if s['selected']]
    first=lambda x:'E' if x['conflict'] else 'I'
    def correct(s):return s['raw_rooms'][1:]=='IE'
    def strict(s,qs='BIE',cols=True):
        for q in qs:
            z=rec['scores'][s['id']+q][0]
            if z[:4].count(max(z[:4]))!=1 or (cols and z[4:].count(max(z[4:]))!=1):return False
        return True
    out={}
    for g,v in [('all',r),('selected',f)]:
        M=[s for s in v if s['raw_rooms'][0]==first(s)]
        valid=[s for s in M if correct(s)]
        both=[s for s in valid if s['raw_box'][1:]=='IE']
        alt=[s for s in both if s['raw_box'][0]=='P']
        strictIE=[s for s in valid if strict(s,cols=False)]
        out[g]=dict(n=len(v),rooms=Counter(s['raw_rooms'] for s in v),
            intermediate_if_first_mention=tab([s['raw_rooms'][1] for s in M]),
            both_control_n=len(both),box_B_given_first_mention=tab([s['raw_box'][0] for s in both]),
            strict_discordant=sum(strict(s) for s in alt),
            strict_first_IE=len(strictIE),
            masks={k:dict(never_changed=sum(s[k+'_rooms']==s['raw_rooms'] for s in v),
                         B_preserved=sum(s[k+'_rooms'][0]==first(s) for s in M),
                         repairs=sum(s[k+'_rooms']=='PIE' for s in valid),
                         strict_repairs=sum(s[k+'_rooms']=='PIE' for s in strictIE),
                         cal_losses=sum(not s[k+'_rooms'].endswith('IE') for s in valid))
                   for k in ['late1','late2','full1','full2']})
    return out
def main(forms):
    report={}
    for f in forms:
        rec=a.get(f)
        _,rows=a.analyze(f,rec)
        out=report[f]={}
        for d in [0,1][:1 if f=='R' else 2]:
            r=[s for s in rows if s['conflict']==d]
            dd=out[['aligned','reversed'][d]]=compare(r,rec)
            coeff=1-2*d
            def change(k,q):
                return a.ci([coeff*(s['raw_'+q]-s[k+'_'+q]) for s in r])
            dd['change']={k:{q:change(k,q) for q in 'BIE'} for k in ('late1','late2','full1','full2')}
            dd['B_I']=a.ci([coeff*(s['raw_B']-s['raw_I']) for s in r])
            assert len(r)==1024
            print(f,d,'strict',dd['all']['strict_first_IE'],'colour',dd['all']['box_B_given_first_mention'],dd['all']['strict_discordant'],'B-I',dd['B_I'])
        if f!='R':
            out['across']={}
            for g,v in [('all',rows),('selected',[z for z in rows if z['selected']])]:
                sets=Counter()
                for n in range(0,len(v),4):
                    t=v[n:n+4]
                    assert len(set(s['opening'] for s in t))==1
                    keys=[''.join(s['raw_rooms'][j] for s in t) for j in range(3)]
                    for j,key in enumerate(keys):
                        sets['BIE'[j]+'_'+key]+=1
                    if keys[1:]==['IIII','EEEE']:sets['I_E_correct']+=1
                    if keys[0]=='IIEE' and keys[1:]==['IIII','EEEE']:sets['M_I_E']+=1
                out['across'][g]=sets
    if forms=='RCK':(a.home/'checks.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'RCK')
