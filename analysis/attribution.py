from estimates import *
import foil


def losses(tag, kind, b):
    m = matched(tag, kind, b, False)
    counts = collections.Counter()
    cases = []
    for p, q in m:
        if p["S"] != "J" or q["S"] == "J":
            continue
        i = q["i"]
        l = q["l"]
        pos = int(l[1])
        r = source[i]
        cols = [r[c] for c in ("opx" if kind == "triple" else "op")]
        rot = int(l[2])
        cols = cols[rot:] + cols[:rot]
        loc = [r["where"][c] for c in cols]
        assert p["p"] == q["p"] == loc[pos]
        assert p["t"] == q["t"] and p["t"] not in loc
        if q["S"] == "W":
            reason = "missed_final"
        elif q["S"] == "R":
            reason = "goal"
        elif q["x"] == None:
            reason = "invalid"
        elif q["x"] in loc:
            reason = "first_box" if q["x"] == loc[0] else "other_partner"
        else:
            reason = "intermediate" if kind == "twice" else "unused"
        counts[reason] += 1
        cases.append(
            dict(
                i=i,
                form=l,
                model=tag,
                design=kind,
                mode=b,
                local="J",
                list=q["S"],
                reason=reason,
                questioned_position=pos,
                list_initial=q["x"],
                list_final=q["y"],
                initial_gold=q["p"],
                final_gold=q["t"],
                first_list_box_room=loc[0],
            )
        )
    return dict(counts), cases


def patterns(tag):
    v = {(a["i"], a["l"]): a for a in foil.build()}
    r = get(tag, "foil", "C")
    z = get(tag, "triple", "C")
    assert len(r) == 8192
    counts = {}
    rates = {}
    out = []
    for h in "CL":
        for k in [0, 1]:
            s = h + str(k)
            cnt = collections.Counter()
            row = []
            for i, pos, rot in itertools.product(range(128), "12", "01"):
                pre = h + pos + rot
                jj = ("00", "01", "10", "11")
                t = v[i, pre + "00"]
                a = t["a"]
                b = t["b"]
                p = t["first"]
                goal = t["last"]
                assert len(set([a, b, p, goal])) == 4
                y = [choose(r[i, pre + j, k], "C") for j in jj]
                seq = "".join("abptx"[[a, b, p, goal, None].index(x)] for x in y)
                prop = {
                    "abab": "first_box",
                    "baba": "other_box",
                    "abba": "first_partner",
                    "baab": "other_partner",
                    "pppp": "correct",
                    "tttt": "goal",
                }.get(seq, "invalid" if "x" in seq else "mixed")
                cnt[prop] += 1
                if k == 0:
                    cnt["same_original"] += int(y[0] == choose(z[i, pre, 0], "C"))
                    cnt["text_exact"] += int(r[i, pre + "00", 0]["text"] == z[i, pre, 0]["text"])
                row.append(
                    [
                        int(prop == t)
                        for t in ("first_box", "first_partner", "correct", "goal", "invalid")
                    ]
                )
                out.append(
                    dict(
                        model=tag,
                        form=h,
                        cue="at_first" if k == 0 else "initially",
                        i=i,
                        position=pos,
                        rotation=rot,
                        seq=seq,
                        pattern=prop,
                    )
                )
            rates[s] = np.asarray(row)
            counts[s] = dict(cnt)
    dif = {}
    for name, idx in zip(("first_box", "first_partner", "correct", "goal", "invalid"), range(5)):
        c, l, a, b = (rates[s][:, idx] for s in ("C0", "L0", "C1", "L1"))
        dif[name] = {
            k: report(ratio(t, np.ones(512)))
            for k, t in [
                ("at_first", l - c),
                ("initially", b - a),
                ("cue_in_lists", b - l),
                ("interaction", (b - a) - (l - c)),
            ]
        }
    return dict(counts=counts, effects=dif), out


def main():
    detail = []
    totals = {}
    sub = []
    counter = {}
    for tag in ["large", "q7", "mis", "tulu"]:
        for kind in ("pair", "triple", "twice"):
            for b in "AC" if tag == "large" else "ACD":
                if tag == "large" or complete(f"{tag}_{kind}_{b}"):
                    key = "_".join([tag, kind, b])
                    totals[key], rows = losses(tag, kind, b)
                    detail.extend(rows)
        if complete(tag + "_foil_C"):
            counter[tag], cases = patterns(tag)
            sub.extend(cases)
    export(res / "lost_joint.csv", detail)
    save(res / "lost_joint.json", totals)
    if counter:
        export(res / "foil_patterns.csv", sub)
        save(res / "foil_patterns.json", counter)


if __name__ == "__main__":
    main()
