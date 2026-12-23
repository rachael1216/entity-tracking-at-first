from stim import *


def manip():
    for s in stories():
        if s["kind"] != "pair":
            continue
        init = s["s"].rsplit(". ", 1)[0] + "."
        f = source[s["i"]]
        it = s["item"]
        other = things[(things.index(it) + 4) % 8]
        x, y = it, other
        qs = questions(s, "A") + [f"Which room was the {x} in before either move?"]
        for who in ["xx", "xy", "yx", "yy"]:
            a, b = [x if h == "x" else y for h in who]
            for n, order in enumerate(("xf", "fx")):
                u, v = [f[q] for q in order]
                assert {u, v}.isdisjoint({f["o"], f["p"]})
                c, d = [f["where"][j] for j in (u, v)]
                text = (
                    init
                    + f" Next, {f['name']} moved the {a} to the {boxes[u]} box. Later, {f['name']} moved the {b} to the {boxes[v]} box."
                )
                end = d if b == x else c if a == x else s["first"]
                q = [text + " " + a + " Give the room. Answer:" for a in qs]
                if n:
                    assert collections.Counter(q[0].split()) == collections.Counter(qorig.split())
                else:
                    qorig = q[0]
                yield dict(
                    i=s["i"],
                    l=s["l"] + who + str(n),
                    g1=c,
                    g2=d,
                    init=s["first"],
                    final=end,
                    prompts=q,
                )
