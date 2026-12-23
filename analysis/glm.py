from pathlib import Path
import json, csv, hashlib, collections
import numpy as np

folder = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


inputs = folder / "data"
output_dir = folder / "results"
output_dir.mkdir(exist_ok=True)


def design():
    gold = read(inputs / "glm_texts.json")
    assert gold["flan86"] == read(inputs / "original86.json")
    return gold


def analyse():
    data = design()
    original = set(map(tuple, data["flan86"]))
    assert len(original) == 86
    path = inputs / "records/glm.jsonl"
    receipt = read(inputs / "glm_receipt.json")
    assert receipt["sha"] == digest(path) and receipt["n"] == 6336
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    scores = {(r["i"], r["l"], r["b"], r["k"]): r["scores"] for r in rows}
    assert len(scores) == len(rows) == 6336
    observations = {}
    by_key = {(v["i"], v["l"]): v for v in data["texts"]}
    assert len(by_key) == 1056
    for (i, l), v in by_key.items():
        raw = [scores[i, l, b, k] for b, n in [("A", 2), ("K", 4)] for k in range(n)]
        assert np.shape(raw) == (6, 4) and np.isfinite(raw).all()
        tie = int(any(vs.count(max(vs)) > 1 for vs in raw))
        x, y, *probes = np.argmax(raw, axis=1).tolist()
        p, t = v["first"], v["last"]
        eligible = probes == [v["old"], v["new"], p, t]
        state = "W" if y != t else "J" if x == p else "R" if x == t else "O"
        observations[i, l] = dict(
            state=state,
            eligible=eligible,
            tie=tie,
            first=x == p,
            final=y == t,
            joint=state == "J",
            answer=x,
            end=y,
            probe=probes,
        )

    ### Resample the four orders of a frame together
    rng = np.random.default_rng(220648)
    weights = rng.multinomial(128, [1 / 128] * 128, size=10000)
    pairs = [
        (i, j, observations[i, "C" + j], observations[i, "L" + j])
        for i in range(128)
        for j in ("00", "01", "10", "11")
    ]

    def estimate(use):
        picked = [(i, j, a, b) for i, j, a, b in pairs if use(i, j, a, b)]
        counts = collections.Counter(a["state"] + b["state"] for i, j, a, b in picked)
        numer, denom = np.zeros(128), np.zeros(128)
        for i, j, a, b in picked:
            key = a["state"] + b["state"]
            denom[i] += 1
            numer[i] += int(key == "JR") - int(key == "RJ")
        limits = None
        if picked:
            u, v = weights @ numer, weights @ denom
            dif = u[v > 0] / v[v > 0] * 100
            limits = [
                float(100 * numer.sum() / len(picked)),
                *map(float, np.quantile(dif, [0.025, 0.975])),
            ]
        return dict(
            n=len(picked),
            frames=int(sum(denom > 0)),
            JR=counts["JR"],
            RJ=counts["RJ"],
            net_pp=limits,
            transitions=dict(counts),
            ties=sum(bool(a["tie"] or b["tie"]) for _, _, a, b in picked),
            accuracy={
                stat: [
                    sum(a[stat] for _, _, a, b in picked),
                    sum(b[stat] for _, _, a, b in picked),
                ]
                for stat in ("first", "final", "joint")
            },
        )

    results = {}
    for group, restricted in [("all", False), ("flan86", True)]:

        def selected(i, j, a, b):
            return (i, j) in original or not restricted

        def eligible(i, j, a, b):
            return selected(i, j, a, b) and a["eligible"] and b["eligible"]

        results[group] = dict(
            unconditional=estimate(selected),
            eligible=estimate(eligible),
            strict=estimate(
                lambda i, j, a, b: eligible(i, j, a, b) and not a["tie"] and not b["tie"]
            ),
        )
    detail = []
    for i, j, a, b in pairs:
        detail.append(
            dict(
                frame=i,
                order=j,
                flan86=int((i, j) in original),
                transition=a["state"] + b["state"],
                all_probes=int(a["eligible"] and b["eligible"]),
                tie=int(a["tie"] or b["tie"]),
                initial_local=a["answer"],
                final_local=a["end"],
                initial_list=b["answer"],
                final_list=b["end"],
            )
        )
    with (output_dir / "glm_paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0]))
        w.writeheader()
        w.writerows(detail)

    ### Keep room identities constant across the two sentence orders
    examples = []
    for (i, l), v in sorted(by_key.items()):
        if len(l) != 5 or l[0] != "C" or l[-1] != "0":
            continue
        codes = [v[k] for k in ("first", "last", "head", "second")]
        assert sorted(codes) == [0, 1, 2, 3]
        row = dict(frame=i, item=v["item"])
        for h in "CL":
            u = [observations[i, h + l[1:-1] + s] for s in "01"]
            row[h] = "".join("ptab"[codes.index(r["answer"])] for r in u)
            row[h + "_all_probes"] = int(all(r["eligible"] for r in u))
            row[h + "_both_final"] = int(all(r["final"] for r in u))
            row[h + "_tie"] = int(any(r["tie"] for r in u))
        examples.append(row)
    assert len(examples) == 8
    results["eight"] = examples
    (output_dir / "glm_summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


### Room roles
analyse()
import re

deck = read(inputs / "glm_run.json")
deck["cases"] = [dict(v, kind="pair") for v in design()["texts"] if len(v["l"]) == 3]
keys = {(v["i"], v["l"]): v for v in deck["cases"] if v["kind"] == "pair"}
z = list(csv.DictReader((output_dir / "glm_paired.csv").open()))
for r in z:
    i = int(r["frame"])
    l = "L" + r["order"]
    a, b = keys[i, l], keys[i, l[:-1] + str(1 - int(l[-1]))]
    assert a["first"] != b["first"] and a["last"] == b["last"]

    def decode(s):
        h, *sentences = s.split(".")
        colors = re.findall(r"\b(blue|green|red|black) box", h)
        mapping = {}
        for t in sentences[:4]:
            (color,) = re.findall(r"\b(blue|green|red|black) box", t)
            (room,) = re.findall(r"\b(study|hall|kitchen|bedroom)\b", t)
            mapping[color] = deck["rooms"].index(room)
        assert len(set(mapping.values())) == 4
        return [mapping[c] for c in colors]

    decoded = decode(a["s"])
    assert decoded[int(l[1])] == a["first"] and decoded[1 - int(l[1])] == b["first"]
    roles = {a["first"]: "initial", a["last"]: "destination", b["first"]: "partner"}
    for head in ["local", "list"]:
        r[head + "_role"] = roles.get(int(r["initial_" + head]), "spare")
    if r["transition"] == "JO":
        assert r["list_role"] in ["partner", "spare"]
with (output_dir / "glm_roles.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, list(z[0]))
    w.writeheader()
    w.writerows(z)
counts = {}
for tag in ["all", "flan86"]:
    for group in ["all", "eligible", "strict"]:
        data = [
            r
            for r in z
            if (tag == "all" or int(r["flan86"]))
            and (group == "all" or int(r["all_probes"]))
            and (group != "strict" or not int(r["tie"]))
        ]
        a = [r for r in data if r["transition"] in ("JR", "JO")]
        counts[tag + "_" + group] = dict(
            n=len(data),
            initial_only_losses=len(a),
            counts=collections.Counter(r["list_role"] for r in a),
            by_position=[
                collections.Counter(r["list_role"] for r in a if r["order"][0] == t) for t in "01"
            ],
        )
(output_dir / "glm_roles.json").write_text(json.dumps(counts, indent=2) + "\n")
