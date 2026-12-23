from records import choose, csvload, data, design_for, get, parse, read, root

models = {
    'large': 'FLAN-T5-large',
    'q7': 'Qwen2.5-7B-Instruct',
    'mis': 'Mistral-7B-Instruct-v0.3',
    'tulu': 'Tulu 3 8B',
}
sample = [s['key'] for s in read(data / 'reader_sample.json')]
assert len({key[1] for key in sample}) == len(sample) == 48
published = csvload(root / 'appendix/reader_counts.csv')

### Separate FP32 run for the three-object items
extra = {}
for item in parse(data / 'tulu_reader_run.jsonl'):
    key = item['i'], item['l'], item['k']
    if item['kind'] == 'triple':
        extra[key] = item
    else:
        assert item['text'] == get('tulu', 'pair', 'C')[key]['text']
assert len(extra) == 48

for tag, name in models.items():
    rows = []
    for design, i, l in sample:
        v = design_for(design)[i, l]
        task = extra if tag == 'tulu' and design == 'triple' else get(tag, design, 'C')
        x, y = [choose(task[i, l, k], 'C') for k in [0, 1]]
        first, last = v['first'], v['last']
        rows.append(dict(
            condition=design + '_' + l[0], pairs=1,
            initial=x == first, final=y == last, both=x == first and y == last,
            repeated=x == y == last, invalid_first=x is None, invalid_final=y is None,
            invalid=int(x is None) + int(y is None), wrong_room_first=x not in (first, last, None)
        ))
    for row in published:
        if row['source'] != name:
            continue
        selected = [r for r in rows if row['condition'] in ('all', r['condition'])]
        for field in set(rows[0]) - {'condition'}:
            assert sum(r[field] for r in selected) == int(row[field]), (tag, field)
print('Verified 384 generated answers against the model rows in Table A14.')
