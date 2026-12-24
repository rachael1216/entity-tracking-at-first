from records import read, data, res, design_for, choose, parse, save, boxes
from collections import Counter, defaultdict

sample = {s["id"]: s["key"] for s in read(data / "reader_sample.json")}
rows = parse(data / "glm_answers.jsonl")
pred = {(r["id"], r["k"]): choose(r, "C") for r in rows}
assert len(rows) == len(pred) == 96 and len(sample) == 48
boxpred = {
    (r["id"], r["k"]): r["text"].strip().lower() for r in rows if pred[r["id"], r["k"]] is None
}
assert all(x in {c + " box" for c in boxes} for x in boxpred.values())
summary = defaultdict(Counter)
for idx, (kind, i, l) in sample.items():
    v = design_for(kind)[i, l]
    x, y = pred[idx, 0], pred[idx, 1]
    p, g = v["first"], v["last"]
    for group in ["all", kind + "_" + l[0]]:
        for k, keyname in [(0, "old"), (1, "new")]:
            if (idx, k) in boxpred:
                summary[group]["box_" + keyname] += 1
                summary[group]["correct_box_" + keyname] += int(
                    boxpred[idx, k] == boxes[v[keyname]] + " box"
                )
        summary[group].update(
            pairs=1,
            initial=int(x == p),
            final=int(y == g),
            both=int(x == p and y == g),
            repeated=int(x == y == g),
            invalid=int(x is None) + int(y is None),
            wrong_room_first=int(x not in (None, p, g)),
        )
save(res / "glm_answers.json", summary)
