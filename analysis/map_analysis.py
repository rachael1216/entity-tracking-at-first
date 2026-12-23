from map_design import *
from estimates import ratio, report


def order_counts():
    results = {}
    rows = []
    sel = focus()
    q = matched("q7", "triple", "A")
    f = matched("large", "triple", "A")
    risk = []
    pass16 = []
    together = []
    split = []
    both = []
    for (c, l), (u, w) in zip(q, f):
        i, j = c["i"], c["l"][1:]
        assert (i, j) == (u["i"], u["l"][1:])
        pos = int(j[0])
        correct = c["J"] * u["J"] * l["A1"] * w["A1"]
        k = c["K4"] * u["K4"] * l["K4"] * w["K4"]
        if k:
            pass16.append(pos)
        if correct:
            risk.append(pos)
            if k:
                together.append(pos)
            if w["R"] and l["O"]:
                split.append(pos)
                if k:
                    assert sel[i] == j
                    both.append(pos)
    counts = [[g.count(n) for n in range(3)] for g in (risk, pass16, together, split, both)]
    assert counts == [[91, 49, 34], [106, 0, 7], [52, 0, 0], [18, 8, 9], [8, 0, 0]], counts
    results["selection_by_position"] = dict(
        zip(["common3", "components", "intersection", "split", "selected"], counts)
    )
    for t in ["large", "q7", "mis", "tulu"]:
        for mode in "AC":
            if not (rawfiles / f"{t}_triple_{mode}.jsonl").exists():
                continue
            a = matched(t, "triple", mode, False)
            for group in ["all", "without8", "first_without8"]:
                dat = []
                for c, l in a:
                    i = c["i"]
                    f = source[i]
                    h = f["where"][f["order"][0]]
                    eligible = (
                        h not in (l["p"], l["t"])
                        and (group == "all" or i not in sel)
                        and (not group.startswith("first") or l["l"][1] == "0")
                    )
                    dat.append(
                        [
                            int(eligible),
                            int(c["x"] == h and eligible),
                            int(l["x"] == h and eligible),
                        ]
                    )
                d, x, y = np.asarray(dat).T
                results[f"{t}_{mode}_{group}"] = dict(
                    n=int(d.sum()),
                    local=int(x.sum()),
                    lists=int(y.sum()),
                    delta=report(ratio(y - x, d)),
                )
    challenge = [r for r in make() if r["group"] == "other" and r["l"][0] == "L" and not r["m"]]
    assert len(challenge) == 90
    for tag in ("large", "q7", "mis", "tulu"):
        for mode in "AC":
            if not (rawfiles / f"{tag}_triple_{mode}.jsonl").exists():
                continue
            reader = raw(tag, "triple", mode, False)
            u, v = [
                np.array(
                    [int(reader[r["i"], h + r["l"][1:3]]["x"] == r["head"]) for r in challenge]
                )
                for h in "CL"
            ]
            results[f"{tag}_{mode}_challenge"] = dict(
                n=90,
                local=int(u.sum()),
                lists=int(v.sum()),
                delta=report(ratio(v - u, frames=90)),
            )
    for i, j in sel.items():
        r = exchange(i, j, "L", 0, 0)
        f = source[i]
        cols = [f[k] for k in "opx"]
        cols = cols[int(j[1]) :] + cols[: int(j[1])]
        row = dict(
            frame=i,
            order=j,
            object=r["item"],
            goal=rooms[r["last"]],
            initial=rooms[r["first"]],
            first_statement=rooms[r["head"]],
            after_swap=rooms[r["second"]],
            object_pos=cols.index(f["order"][0]) + 1,
        )
        for tag in ["large", "q7", "mis", "tulu"]:
            a = raw(tag, "triple", "A", False)
            c, l = [a[i, h + j] for h in "CL"]
            s = get(tag, "triple", "A")[i, "L" + j, 0]["scores"]
            row.update(
                {
                    tag + "_class": c["S"] + l["S"],
                    tag + "_answer": rooms[l["x"]],
                    tag + "_lead": max(s) - sorted(s)[-2],
                }
            )
            if tag in ("large", "q7"):
                assert not (l["tie"] or c["tie"])
                assert l["x"] == r["last" if tag == "large" else "head"]
                for h in "CL":
                    for k in (0, 1):
                        row[f"{tag}_generation_{h}{k}"] = get(tag, "triple", "C")[i, h + j, k][
                            "text"
                        ]
        rows.append(row)
    export(dest / "original.csv", rows)
    return results


def checked(tag, deck):
    f = data / "order" / (tag + ".jsonl")
    if tag == "tulu":
        deck = [r for r in deck if r["group"] == "eight" and not r["n"]]
    scores = {(r["id"], r["b"], r["k"]): r["scores"] for r in parse(f)}
    assert len(scores) == len(deck) * (6 if tag == "tulu" else 8)
    assert all(len(z) == 4 and np.isfinite(z).all() for z in scores.values())
    out = {}
    same = collections.Counter()
    for r in deck:
        key = r["id"]
        i = r["i"]
        l = r["l"][:3]
        v = {
            (b, k): scores[key, b, k]
            for b, k, _ in prompts_for(r, "flan")
            if tag != "tulu" or b != "E"
        }
        answer = lambda b, k: int(np.argmax(v[b, k]))
        if not (r["n"] or r["m"]):
            for (b, k), s in v.items():
                if b == "E" or b == "K" and tag == "tulu":
                    continue
                orig = get(tag, "triple", b)[i, l, k]["scores"]
                same["n"] += 1
                same["changed"] += int(np.argmax(orig) != answer(b, k))
                if i in focus():
                    same["eight"] += 1
                    same["changed8"] += int(np.argmax(orig) != answer(b, k))
                    if b == "A" and not k and l[0] == "L":
                        same["initial_list_changed8"] += int(np.argmax(orig) != answer(b, k))
        d = dict(
            A=answer("A", 0),
            final=answer("A", 1),
            K=int(
                [answer("K", k) for k in range(4)] == [r["old"], r["new"], r["first"], r["last"]]
            ),
            tie=int(any(u.count(max(u)) > 1 for u in v.values())),
            margin=v["A", 0][r["head"]] - v["A", 0][r["second"]],
        )
        if tag != "tulu":
            d.update(E=answer("E", 0), efinal=answer("E", 1))
        out[i, l[0], r["n"], r["m"]] = d
    return out, dict(same)


def changes(tag, deck):
    result = {}
    rows = []
    z, result["original_vs_rerun"] = checked(tag, deck)
    for r in deck:
        if r["n"] or r["m"] or tag == "tulu" and r["group"] != "eight":
            continue
        i = r["i"]
        h = r["l"][0]
        a, b = [z[i, h, 0, t] for t in [0, 1]]
        first, goal, head, other = [r[k] for k in ("first", "last", "head", "second")]

        def lab(x):
            return {first: "p", goal: "t", head: "a", other: "b"}[x]

        row = dict(
            tag=tag,
            i=i,
            h=h,
            subset=r["group"],
            A=lab(a["A"]) + lab(b["A"]),
            E="" if tag == "tulu" else lab(a["E"]) + lab(b["E"]),
            Kboth=a["K"] * b["K"],
            Kswap=b["K"],
            final_both=int(a["final"] == b["final"] == goal),
            final_swap=int(b["final"] == goal),
            tie_either=max(a["tie"], b["tie"]),
            head_logit_shift=(a["margin"] + b["margin"]) / 2,
            quartet="",
            quartetE="",
        )
        if tag != "tulu" and r["group"] == "eight":
            for col in ["A", "E"]:
                row["quartet" if col == "A" else "quartetE"] = "".join(
                    lab(z[i, h, n, m][col]) for n in range(2) for m in range(2)
                )
        rows.append(row)
    for group in ["eight", "other"][: 1 if tag == "tulu" else 2]:
        a = [row for row in rows if row["subset"] == group]
        n = len(a) // 2
        assert n == (8 if group == "eight" else 90)
        x, y = [[r for r in a if r["h"] == h] for h in "CL"]
        assert [r["i"] for r in x] == [r["i"] for r in y]
        output = {}
        result[group] = output
        for h, sub in zip("CL", [x, y]):
            counts = {
                f: dict(collections.Counter(r[f] for r in sub))
                for f in ("A", "E", "quartet", "quartetE")
            }
            counts.update(
                {
                    k: sum(r[k] for r in sub)
                    for k in ("final_both", "Kboth", "Kswap", "final_swap", "tie_either")
                }
            )
            counts.update(
                n=n,
                head_gain=sum(r["head_logit_shift"] > 0 for r in sub),
                avg_head=round(sum(r["head_logit_shift"] for r in sub) / n, 4),
            )
            output[h] = counts
        output["Kboth_all"] = sum(u["Kboth"] * v["Kboth"] for u, v in zip(x, y))
        output["Kswap_all"] = sum(u["Kswap"] * v["Kswap"] for u, v in zip(x, y))
        output["correct3swap"] = sum(
            u["A"][1] == "p" and u["final_swap"] and v["final_swap"] for u, v in zip(x, y)
        )
        if group == "other":
            for k in ["ab", "tt", "pp"]:
                output[k + "_delta"] = report(
                    ratio([int(v["A"] == k) - int(u["A"] == k) for u, v in zip(x, y)], frames=n)
                )
            for h, sub in zip("CL", [x, y]):
                output[h]["head_ci"] = report(
                    ratio([v["head_logit_shift"] for v in sub], frames=n), 1
                )
            for k in ["ab", "tt", "pp"]:
                output["cue_" + k + "_delta"] = report(
                    ratio([int(v["E"] == k) - int(u["E"] == k) for u, v in zip(x, y)], frames=n)
                )
            output["head_delta"] = report(
                ratio(
                    [v["head_logit_shift"] - u["head_logit_shift"] for u, v in zip(x, y)],
                    frames=n,
                ),
                1,
            )
    return result, rows


if __name__ == "__main__":
    result = order_counts()
    deck = make()
    assert deck == read(data / "order/passages.json")
    out = []
    for tag in ["large", "q7", "tulu"]:
        if not (data / "order" / (tag + ".jsonl")).exists():
            continue
        result[tag], rows = changes(tag, deck)
        out.extend(rows)
    export(dest / "contrasts.csv", out)
    save(dest / "findings.json", result)
