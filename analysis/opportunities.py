from records import *
from estimates import complete, report, ratio


def choices(t, k, b):
    eligible = complete("_".join([t, k, "K"]))
    a = matched("large", k, b, eligible)
    z = matched(t, k, b, eligible)
    selected = []
    pairs = []
    counts = collections.Counter()
    probes = collections.Counter()
    common = 0
    for (x, y), (u, v) in zip(a, z, strict=True):
        assert (x["i"], x["l"], x["p"], x["t"]) == (u["i"], u["l"], u["p"], u["t"])
        ok = x["J"] and u["J"] and y["A1"] and v["A1"]
        co = lambda q: "I" if q["bad0"] else q["S"]
        pairs.append([int(ok), int(ok) * (y["R"] - v["R"])])
        pass16 = all(q["K4"] for q in (x, y, u, v)) if eligible else None
        common += int(bool(pass16))
        if not ok:
            continue
        if pass16:
            probes[co(y) + co(v)] += 1
        i = x["i"]
        l = y["l"]
        counts[co(y) + co(v)] += 1
        selected.append(
            dict(
                design=k,
                format=b,
                reader=t,
                frame=i,
                order=l[1:],
                pass16=pass16,
                gold=rooms[x["p"]],
                goal=rooms[x["t"]],
                flan=rooms[y["x"]] if y["x"] != None else "",
                other=rooms[v["x"]] if v["x"] != None else "",
                outcomes=co(y) + co(v),
            )
        )
    n = sum(counts.values())
    tally = lambda j: {e: sum(c for m, c in counts.items() if m[j] == e) for e in "JROI"}
    denominator, net = np.array(pairs).T
    out = dict(
        n=n,
        frames=len({s["frame"] for s in selected}),
        matrix=dict(counts),
        large=tally(0),
        other=tally(1),
        all=len(a),
    )
    if eligible:
        out.update(common16=common, matched16=sum(probes.values()), matrix16=dict(probes))
    if n:
        out["R_difference"] = report(ratio(net, denominator))
    assert n == len(selected) == sum(out["large"].values()) == sum(out["other"].values())
    return out, selected


def responses(t):
    alt = get(t, "selfalt", "A")
    goals = read(res / "summary.json")[t]["goal"]
    rows = []
    for x, y in matched(t, "pair", "A"):
        i = y["i"]
        f = source[i]
        g = f["where"][f["x"]]
        assert x["t"] == y["t"] == f["where"][f["f"]] and g != y["t"]
        a, b = [choose(alt[i, v["l"], 0], "A") for v in (x, y)]
        follows = [v["x"] == v["t"] and w == g for v, w in ((x, a), (y, b))]
        rows.append(
            dict(
                reader=t,
                frame=i,
                order=x["l"][1:],
                local=int(follows[0]),
                lists=int(follows[1]),
                flow=x["S"] + y["S"],
                eligible=x["K4"] * y["K4"],
            )
        )
    assert [sum(k[v] for k in rows) for v in ["local", "lists"]] == [
        goals[q]["self"][0] for q in "CL"
    ]
    flow = dict(collections.Counter(k["flow"] for k in rows if k["lists"]))
    inside = dict(collections.Counter(k["flow"] for k in rows if k["lists"] and k["eligible"]))
    if t == "tulu":
        assert flow == dict(RR=69, OR=17, JR=10) and inside.get("JR") == 7
    return dict(all=flow, eligible=inside), rows


def rotations(tag, mode):
    z = raw(tag, "triple", mode, False)
    rows = []
    out = {}
    col = []
    for h in "CL":
        bits = []
        counts = collections.Counter()
        for i, pos in itertools.product(range(128), "12"):
            u, v = [z[i, h + pos + j] for j in "01"]
            f = source[i]
            rooms1 = tuple(f["where"][f[j]] for j in "op")
            seq = u["x"], v["x"]
            assert (
                u["t"] == v["t"]
                and u["p"] != v["p"]
                and u["p"] != rooms1[0]
                and v["p"] != rooms1[1]
            )
            k = (
                "invalid"
                if None in seq
                else (
                    "first"
                    if seq == rooms1
                    else (
                        "right"
                        if seq == (u["p"], v["p"])
                        else "goal" if seq == (u["t"],) * 2 else "other"
                    )
                )
            )
            counts[k] += 1
            bits.append([int(k == q) for q in ("first", "right", "goal", "invalid")])
            rows.append(
                dict(
                    model=tag,
                    mode=mode,
                    form=h,
                    frame=i,
                    position=int(pos) + 1,
                    outcome=k,
                    answer0=u["x"],
                    answer1=v["x"],
                    first0=rooms1[0],
                    first1=rooms1[1],
                )
            )
        assert sum(counts.values()) == 256
        out[h] = dict(counts)
        col.append(np.array(bits))
    out["changes"] = {
        k: report(ratio(z, np.ones(256)))
        for k, z in zip(("first", "right", "goal", "invalid"), (col[1] - col[0]).T)
    }
    return out, rows


def early_fields():
    rows = {}
    for t in ("base", "large", "q15bf"):
        a = matched(t, "pair", "D", False)
        assert len(a) == 128
        vals = [v for pair in a for v in pair]
        rows[t] = dict(
            texts=len(vals),
            correct_initial_field=sum(q["initial_field"] for q in vals),
            valid_initial=sum(1 - q["bad0"] for q in vals),
            valid_final=sum(1 - q["bad1"] for q in vals),
            repeats=sum(q["R"] for q in vals),
        )
    assert [v["valid_final"] for v in rows.values()] == [0, 0, 0] and rows["q15bf"][
        "correct_initial_field"
    ] == 65
    save(res / "earlier_records.json", rows)


def main():
    early_fields()
    rows = []
    stats = {}
    for t, k, b in itertools.product(["q7", "mis", "tulu"], ["pair", "triple", "twice"], "AC"):
        if not complete("_".join([t, k, b])):
            continue
        m, r = choices(t, k, b)
        stats["_".join([t, k, b])] = m
        rows += r
    if "--proof" not in sys.argv:
        pending = read(data / "coverage.json")["unavailable"]
        assert len(stats) == 18 - sum(s.endswith(("_triple_C", "_twice_C")) for s in pending)
    if "q7_triple_A" in stats:
        x = stats["q7_triple_A"]
        assert [x["n"], x["large"]["R"], x["other"]["R"], x["other"]["O"], x["matrix"]["RO"]] == [
            174,
            162,
            7,
            37,
            35,
        ]
        if "matrix16" in x:
            assert [x["common16"], x["matched16"], x["matrix16"]["RO"]] == [113, 52, 8]
    if "q7_triple_C" in stats:
        assert stats["q7_triple_C"]["matrix"] == dict(RJ=6, RO=3, RI=2)
    export(res / "shared_questions.csv", rows)
    save(res / "shared_questions.json", stats)
    link = {}
    details = []
    for t in ("q7", "mis", "tulu"):
        if complete(t + "_pair_K", t + "_otheralt_A"):
            rec, r = responses(t)
            link[t] = rec
            details.extend(r)
    if details:
        save(res / "goal_flows.json", link)
        export(res / "goal_flows.csv", details)
    answers = {}
    rot = []
    for t in ["large", "q7", "mis", "tulu"]:
        for b in "AC":
            if t != "large" and not complete(t + "_triple_" + b):
                continue
            info, r = rotations(t, b)
            rot.extend(r)
            answers[t + "_" + b] = info
    save(res / "rotations.json", answers)
    export(res / "rotations.csv", rot)


if __name__ == "__main__":
    main()
