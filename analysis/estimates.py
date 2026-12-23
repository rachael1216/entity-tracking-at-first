from records import *
from moves import manip
import gzip


@functools.lru_cache(None)
def draws(frames):
    return (
        np.random.default_rng(220648)
        .multinomial(frames, [1 / frames] * frames, size=10000)
        .astype(float)
    )


def ratio(u, v=None, frames=128):
    weights = draws(frames)
    u = np.asarray(u, float).reshape(frames, -1).sum(1)
    if v is None:
        v = np.ones_like(u)
    else:
        v = np.asarray(v, float).reshape(frames, -1).sum(1)
    a = weights @ v
    return (
        (u.sum() / v.sum(), np.divide(weights @ u, a, out=np.full(a.shape, np.nan), where=a != 0))
        if v.sum()
        else None
    )


def report(r, scale=100):
    if r is None:
        return [None, None, None]
    return [round(float(x) * scale, 5) for x in [r[0], *np.nanquantile(r[1], [0.025, 0.975])]]


def minus(r, s):
    if r is None or s is None:
        return [None, None, None]
    return report((r[0] - s[0], r[1] - s[1]))


def complete(*names):
    return all((rawfiles / (k + ".jsonl")).exists() for k in names)


def table(a, boot=True):
    out = dict(
        n=len(a),
        frames=len({x["i"] for x, y in a}),
        flow=dict(collections.Counter(x["S"] + y["S"] for x, y in a)),
    )
    vecs = {}
    frames = out["frames"]
    for k in (
        "A0",
        "A1",
        "J",
        "R",
        "O",
        "W",
        "dest",
        "bad0",
        "bad1",
        "old",
        "K4",
        "tie",
        "middle",
        "partner",
        "moved",
        "Ktie",
    ):
        if not a or k not in a[0][0]:
            continue
        out[k] = [sum(v[j][k] for v in a) for j in range(2)]
        if boot:
            vecs[k] = ratio([y[k] - x[k] for x, y in a], np.ones(len(a)), frames)
    if boot:
        out["change"] = {k: report(t) for k, t in vecs.items()}
    statuses = [x["S"] + y["S"] for x, y in a]
    out.update(
        JR=statuses.count("JR"),
        RJ=statuses.count("RJ"),
        loss=sum(x["A0"] > y["A0"] for x, y in a),
        gain=sum(x["A0"] < y["A0"] for x, y in a),
        lossToGoal=sum(x["A0"] * y["dest"] for x, y in a),
    )
    if boot and a and "margin" in a[0][0]:
        out["margin"] = dict(
            smaller=sum(y["margin"] < x["margin"] for x, y in a),
            cross=sum(x["margin"] > 0 > y["margin"] for x, y in a),
            mean=report(
                ratio([y["margin"] - x["margin"] for x, y in a], np.ones(len(a)), frames), 1
            ),
        )
    if boot and a and "initial_field" in a[0][0]:
        for k in ["initial_field", "both_fields", "cap"]:
            out[k] = [sum(v[j][k] for v in a) for j in range(2)]
            out[k + "_on_R"] = [sum(v[j][k] * v[j]["R"] for v in a) for j in range(2)]
    return out, vecs


def compare(a, k, by):
    out = {}
    por = {}
    for name, ex in [
        ("all", lambda x, y: True),
        ("eligible", lambda x, y: x.get("K4") and y.get("K4")),
    ]:
        if name == "eligible" and "K4" not in a[0][0]:
            continue
        sub = [(x, y) for x, y in a if ex(x, y)]
        out[name], dummy = table(sub, boot=False)
        net = [
            int(x["S"] + y["S"] == "JR") - int(x["S"] + y["S"] == "RJ") if ex(x, y) else 0
            for x, y in a
        ]
        n = [int(ex(x, y)) for x, y in a]
        por[name] = ratio(net, n, len({x["i"] for x, y in a}))
        out[name]["net"] = report(por[name])
        if name == "eligible":
            out[name]["strict"] = (
                [
                    sum(
                        (
                            x["S"] + y["S"] == z
                            and not (x["tie"] or y["tie"] or x["Kt"] or y["Kt"])
                        )
                        for x, y in sub
                    )
                    for z in ["JR", "RJ"]
                ]
                if "tie" in a[0][0]
                else None
            )
    summary, vec = table(a)
    out["all"].update(summary)
    por.update(vec)
    if k == "pair":
        chosen = {tuple(v) for v in read(data / "original86.json")}
        s = [(x, y) for x, y in a if (x["i"], x["l"][1:]) in chosen]
        out["original86"] = table(s, False)[0]
        if "K4" in a[0][0]:
            out["eligible86"] = table([(x, y) for x, y in s if x["K4"] * y["K4"]], False)[0]
    if by:
        out["position"] = {}
        rat = []
        n = 3 if k == "triple" else 2
        for j in range(n):
            b = [(x, y) for x, y in a if int(x["l"][1]) == j]
            h = table(b, False)[0]
            loss = ratio([int(x["A0"] > y["A0"]) for x, y in b], [x["A0"] for x, y in b])
            rat.append(loss)
            h["loss_if_correct"] = report(loss)
            if "K4" in a[0][0]:
                h["eligible"] = table([(x, y) for x, y in b if x["K4"] and y["K4"]], False)[0]
            out["position"][j] = h
        out["loss_last_minus_first"] = minus(rat[-1], rat[0])
    return out, por


def expansions(tag, b, ks, probe):
    estimates = {}
    rv = {}
    for kind in ks:
        a = matched(tag, kind, b, probe)
        for u, v in a:
            f = source[u["i"]]
            for z in (u, v):
                if kind == "twice":
                    z["middle"] = int(z["x"] == f["where"][f["x"]])
                if kind != "triple":
                    z["partner"] = int(
                        z["x"]
                        == (
                            f["where"][f["p"]]
                            if z["p"] == f["where"][f["o"]]
                            else f["where"][f["o"]]
                        )
                    )
        estimates[kind], rv[kind] = compare(a, kind, b == "A")
        if kind != "pair":
            estimates[kind]["vs_pair"] = {
                k: minus(d, rv["pair"][k])
                for k, d in rv[kind].items()
                if k in ("eligible", "all", "A0", "A1", "J", "R", "dest")
            }
    return estimates


def goal(tag):
    out = {}
    rates = {}
    for h in "CL":
        out[h] = {}
        for m, k, kk in [("self", "pair", "selfalt"), ("other", "other", "otheralt")]:
            d = get(tag, k, "A")
            e = get(tag, kk, "A")
            vals = []
            for i in range(128):
                f = source[i]
                t, w = (f["where"][f[q]] for q in "fx")
                for j in ("00", "01", "10", "11"):
                    u, v = [choose(table[i, h + j, 0], "A") for table in (d, e)]
                    vals.append(int((u, v) == (t, w)) - int((u, v) == (w, t)))
            out[h][m] = [vals.count(1), vals.count(-1)]
            rates[h, m] = np.array(vals, float)
        rates[h, "diff"] = rates[h, "self"] - rates[h, "other"]
        out[h]["contrast"] = report(ratio(rates[h, "diff"], np.ones(512)))
    out["change"] = report(ratio(rates["L", "diff"] - rates["C", "diff"], np.ones(512)))
    return out


def single(tag):
    out = {}
    for b in "ABC":
        v = raw(tag, "single", b, False)
        pairs = [(v[i, "U"], v[i, "V"]) for i in range(512)]
        out[b] = dict(
            forward=sum((x["y"], y["y"]) == (x["p"], y["p"]) for x, y in pairs),
            reverse=sum((x["y"], y["y"]) == (y["p"], x["p"]) for x, y in pairs),
            invalid=sum(a["bad1"] for a in v.values()),
            bad0=sum(a["bad0"] for a in v.values()),
            both=sum(a["J"] for a in v.values()),
            final=sum(a["A1"] for a in v.values()),
        )
    return out


def natural(tag):
    q = raw(tag, "drop", "N", False)
    out = {}
    for domain in ("nfl", "history"):
        z = [a for (i, l), a in q.items() if design_for("drop")[i, l]["domain"] == domain]
        assert len(z) == 160
        out[domain] = {k: sum(a[k] for a in z) for k in ["A0", "A1", "J", "R", "bad0", "bad1"]}
    return out


def orders():
    r = get("large", "order", "A")
    data = {(s["i"], s["l"]): s for s in manip()}
    z = []
    summary = {}
    rates = {}
    assert len(r) == 24576
    for k, qs in enumerate(("initial", "final", "before")):
        for h, who in itertools.product("CL", ("xx", "xy", "yx", "yy")):
            vals = []
            for i, j in itertools.product(range(128), ("00", "01", "10", "11")):
                keys = [(i, h + j + who + n) for n in "01"]
                a, b = [data[key] for key in keys]
                qa, qb = [r[*key, k] for key in keys]
                u, v = [choose(val, "A") for val in (qa, qb)]
                assert a["g1"] == b["g2"] and a["g2"] == b["g1"]
                one = int((u, v) == (a["g1"], b["g1"]))
                two = int((u, v) == (a["g2"], b["g2"]))
                gold = "final" if k == 1 else "init"
                correct = int((u, v) == (a[gold], b[gold]))
                tie = int(any(x["scores"].count(max(x["scores"])) > 1 for x in (qa, qb)))
                assert one + two <= 1 and (k == 1 or correct + one + two <= 1)
                z.append(
                    dict(
                        i=i,
                        j=j,
                        question=qs,
                        form=h,
                        themes=who,
                        u=u,
                        v=v,
                        first=one,
                        second=two,
                        both=correct,
                        tied=tie,
                    )
                )
                vals.append([one, two, correct, tie])
            mat = np.array(vals, dtype=float)
            key = "_".join([qs, h, who])
            rates[key] = mat
            summary[key] = dict(zip(["first", "second", "both", "tied"], map(int, mat.sum(0))))
            summary[key]["net"] = report(ratio(mat[:, 0] - mat[:, 1], np.ones(512)))
    for a, b, idx in [
        ("initial_L_xx", "initial_L_yx", 0),
        ("initial_L_xy", "initial_L_yx", 0),
        ("initial_L_xx", "before_L_xx", 0),
        ("initial_L_xx", "initial_C_xx", 0),
        ("initial_L_xy", "initial_L_yy", 0),
        ("before_L_xx", "initial_L_xx", 2),
        ("final_L_xx", "initial_L_xx", 1),
    ]:
        summary[a + "-minus-" + b + f"-{idx}"] = report(
            ratio(rates[a][:, idx] - rates[b][:, idx], np.ones(512))
        )
    for h, who in itertools.product("CL", ("xx", "xy", "yx", "yy")):
        a, b, c = (rates[qs + "_" + h + "_" + who] for qs in ("initial", "final", "before"))
        both = a[:, 0] * b[:, 2]
        summary["overlap_" + h + "_" + who] = dict(
            first_and_correct_final=int(both.sum()),
            first_also_before=int((a[:, 0] * c[:, 0]).sum()),
            all_three=int((both * c[:, 0]).sum()),
        )
    export(res / "order_pairs.csv", z)
    return summary


def main():
    result = {}
    for tag in ("base", "large", "q15bf", "bf7", "q7", "mis", "tulu"):
        d = {}
        local = tag in ("base", "large", "q15bf", "bf7")
        kinds = ["pair", "triple", "twice"] if tag in ("large", "mis", "q7", "tulu") else ["pair"]
        for b in ("A", "C", "D"):
            if (b == "D" and local) or (tag == "bf7" and b != "A"):
                continue
            okay = [k for k in kinds if local or complete(f"{tag}_{k}_{b}")]
            if not okay or "pair" not in okay:
                continue
            probe = (local or all(complete(f"{tag}_{k}_K") for k in okay)) and b != "D"
            d[b] = expansions(tag, b, okay, probe)
            if not local and complete(f"{tag}_pair_K") and not probe and b != "D":
                with_k = [k for k in okay if complete(f"{tag}_{k}_K")]
                d[b].update(expansions(tag, b, with_k, True))
            if b == "D":
                for kind in okay:
                    d[b][kind]["plain32"] = table(
                        [a for a in matched(tag, kind, "C", False) if a[0]["i"] < 32], False
                    )[0]
        if tag in ("base", "large", "q15bf") or complete(*[f"{tag}_single_{k}" for k in "ABC"]):
            d["single"] = single(tag)
        if tag in ("base", "large", "q15bf") or complete(tag + "_drop_N"):
            d["drop"] = natural(tag)
        if complete(tag + "_otheralt_A"):
            d["goal"] = goal(tag)
        if d:
            result[tag] = d
    if complete("large_order_A"):
        result["orders"] = orders()
    if complete("q7_pair_A"):
        result["precision"] = {}
        for b in "AK":
            if complete(f"q7_pair_{b}"):
                a = get("q7", "pair", b)
                u = get("bf7", "pair", b)
                assert set(a) == set(u)
                result["precision"][b] = [
                    sum(choose(a[i], b) == choose(u[i], b) for i in a),
                    len(a),
                ]
    save(res / "summary.json", result)


if __name__ == "__main__":
    main()
