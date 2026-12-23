"""Reconstruct Table A14 from the four disjoint conditions for each source."""
import csv
from pathlib import Path
from collections import defaultdict

root=Path(__file__).resolve().parent
labels={
    'FLAN-T5-large':r'\flan-T5-large',
    'Qwen2.5-7B-Instruct':r'\qwen2.5 7B',
    'Mistral-7B-Instruct-v0.3':r'\mistral\ 7B',
    'Tulu 3 8B':r'\tulu\ 3 8B',
    'Human readers':'Human readers (3)',
}
groups={'pair_C','pair_L','triple_C','triple_L'}
by=defaultdict(dict)
with (root/'reader_counts.csv').open(newline='',encoding='utf-8') as file:
    for r in csv.DictReader(file):
        s,g=r.pop('source'),r.pop('condition')
        assert g not in by[s]
        by[s][g]={key:int(value) for key,value in r.items()}
assert set(by)==set(labels)
table=[]
for s,label in labels.items():
    cells=by[s]
    assert set(cells)==groups|{'all'}
    total=cells['all']
    assert total=={k:sum(cells[g][k] for g in groups) for k in total}
    for g,d in cells.items():
        n=d['pairs']
        assert n==(3 if s=='Human readers' else 1)*(48 if g=='all' else 12)
        assert min(d.values())>=0
        assert d['both']+d['repeated']<=d['final']<=n
        assert d['initial']+d['final']-n<=d['both']<=d['initial']<=n
        assert d['invalid']==d['invalid_first']+d['invalid_final']
        assert d['initial']+d['invalid_first']+d['wrong_room_first']+d['repeated']<=n
        assert d['final']+d['invalid_final']<=n
    n=total['pairs']
    row=[label]
    for field in ('initial','final','both','repeated','invalid'):
        item=f"{total[field]}/{n*2 if field=='invalid' else n}"
        if total['final']==n and field in ('final','both'):
            item=r'\keyval{'+item+'}'
        row.append(item)
        if field=='both':
            row.append(f"{100*total['both']/n:.2f}")
    table.append(' & '.join(row)+r' \\')
assert '\n'.join(table)+'\n'==(root/'all_readers.tex').read_text()
print('All 25 rows reconcile. The five printed rows match Table A14.')
