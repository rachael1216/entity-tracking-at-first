from map_design import *
import math
from estimates import report, ratio


def measure(tag):
    s = {
        r["id"]: r["scores"]
        for r in parse(data / "order" / (tag + ".jsonl"))
        if r["b"] == "A" and r["k"] == 0
    }
    records = []
    for v in make():
        if v["n"] or v["m"]:
            continue
        p, t, a, b = [v[z] for z in ("first", "last", "head", "second")]
        pair = []
        score = []
        tie = 0
        vals = []
        for k in range(2):
            q = s[v["id"][:-1] + str(k)]
            d = q[a] - q[b]
            g = q[p] - (q[a] + q[b]) / 2
            tlead = q[t] - max(q[a], q[b], q[p])
            assert math.isclose(g - abs(d) / 2, q[p] - max(q[a], q[b]), abs_tol=1e-6)
            pred = "ptab"[[p, t, a, b].index(q.index(max(q)))]
            pair.append(pred)
            tie += int(q.count(max(q)) > 1)
            if q.count(max(q)) == 1:
                assert (pred in "ab") == (abs(d) / 2 > g and tlead < 0)
            vals.append((d, g, g - abs(d) / 2, tlead))
        pat = "".join(pair)
        u, w = vals
        records.append(
            dict(
                tag=tag,
                frame=v["i"],
                h=v["l"][0],
                group=v["group"],
                pair=pat,
                tie=int(tie > 0),
                hscore=(u[0] - w[0]) / 2,
                gold_center=(u[1] + w[1]) / 2,
                gold_over_best=(u[2] + w[2]) / 2,
                destination_over_best=(u[3] + w[3]) / 2,
                opposite=int(pat in ["pa", "bp"]),
                mixed=int(pat in ["ap", "pb"]),
                both=int(pat == "ab"),
                both_destination=int(pat == "tt"),
                both_correct=int(pat == "pp"),
                positive_order=int(u[0] > w[0]),
                order_reversal=int(u[0] > 0 > w[0]),
                rev_dest=int(u[0] > 0 > w[0] and pat == "tt"),
                rev_gold=int(u[0] > 0 > w[0] and pat == "pp"),
                rev_mixed=int(u[0] > 0 > w[0] and pat in ["ap", "pb"]),
            )
        )
    x, y = [[r for r in records if r["h"] == h and r["group"] == "other"] for h in "CL"]
    assert len(x) == len(y) == 90 and [r["frame"] for r in x] == [r["frame"] for r in y]
    results = {}
    for k in list(x[0])[5:]:
        u, v = [np.asarray([r[k] for r in t]) for t in [x, y]]
        score = k in ("hscore", "gold_center", "gold_over_best", "destination_over_best")
        results[k] = dict(
            counts=None if score else [int(u.sum()), int(v.sum())],
            local=report(ratio(u, frames=90), 1),
            lists=report(ratio(v, frames=90), 1),
            change=report(ratio(v - u, frames=90), 1 if score else 100),
        )
    assert results["hscore"]["change"] == read(dest / "findings.json")[tag]["other"]["head_delta"]
    return results, records


if __name__ == "__main__":
    out = {}
    rows = []
    for tag in ["q7", "large"]:
        d, z = measure(tag)
        out[tag] = d
        rows.extend(z)
    save(dest / "margins.json", out)
    export(dest / "margins.csv", rows)
