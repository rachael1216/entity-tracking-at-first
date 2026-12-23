from records import *
import os

dest = res


@functools.lru_cache(None)
def focus():
    out = [
        (int(v["frame"]), v["order"])
        for v in csvload(res / "shared_questions.csv")
        if (v["design"], v["format"], v["reader"], v["pass16"], v["outcomes"])
        == ("triple", "A", "q7", "True", "RO")
    ]
    assert out == [
        (0, "01"),
        (25, "01"),
        (32, "00"),
        (46, "01"),
        (58, "01"),
        (60, "01"),
        (106, "01"),
        (108, "01"),
    ]
    return dict(out)


def exchange(i, j, h, n, m):
    r = design_for("triple")[i, h + j]
    f = source[i]
    assert j[0] == "0"
    a, *links, end = r["s"].split(". ")
    assert len(links) == 4 and all(
        boxes[b] in sentence.split() and rooms[f["where"][b]] in sentence.split()
        for sentence, b in zip(links, f["order"])
    )
    side = [t for t, c in enumerate(f["order"]) if c not in [r["old"], r["new"]]]
    assert side[0] == 0
    if m:
        links[0], links[side[1]] = links[side[1]], links[0]
    if n:
        y, z = (things[(things.index(r["item"]) + delta) % 8] for delta in (4, 1))
        assert a.count(y) == a.count(z) == 1
        a = a.replace(y, "@").replace(z, y).replace("@", z)
    s = ". ".join([a] + links + [end])
    assert sorted(s.replace(",", "").split()) == sorted(r["s"].replace(",", "").split())
    d = [f["where"][f["order"][p]] for p in side]
    return dict(
        r,
        s=s,
        id=f"{i}.{h+j}.{n}{m}",
        m=m,
        n=n,
        head=d[m],
        second=d[1 - m],
        group="eight" if i in focus() else "other",
        l=h + j + str(n) + str(m),
    )


def make():
    selected = focus()
    deck = []
    for i, f in enumerate(source[:128]):
        cand = [
            j
            for j in ("00", "01")
            if f["order"][0] not in (design_for("triple")[i, "L" + j]["old"], f["f"])
        ]
        if not cand:
            continue
        j = selected.get(i, cand[0])
        assert j in cand
        for h in "CL":
            for n in range(2 if i in selected else 1):
                for m in [0, 1]:
                    deck.append(exchange(i, j, h, n, m))
    assert len({r["id"] for r in deck}) == len(deck)
    return deck


def prompts_for(r, reader):
    for b in "AKE":
        for k in range(4 if b == "K" else 2):
            yield b, k, prompt(r, k, b, reader)
