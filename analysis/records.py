from stim import *


def choose(v, b):
    if "scores" in v:
        return int(np.argmax(v["scores"]))
    s = v["text"].strip().lower()
    if b == "N":
        a = set(re.findall(r"(?<![\w.])\d+(?!\w|\.\d)", s))
        return next(iter(a)) if len(a) == 1 else None
    if b == "D":
        m = re.fullmatch(r"\s*final answer\s*:\s*(.*)", s.split("\n")[-1])
        if not m:
            return None
        s = m[1]
    a = [i for i, r in enumerate(rooms) if re.search(r"\b" + r + r"\b", s)]
    return a[0] if len(a) == 1 else None


def field(v, g):
    t = v["text"].lower().strip()

    def good(initial):
        x = "initial" if initial else "final"
        color = boxes[g["old" if initial else "new"]]
        room = rooms[g["first" if initial else "last"]]
        return bool(
            re.search(
                r"(?im)^"
                + x
                + r"\s*:\s*(?:the )?"
                + color
                + r" box\s*,\s*(?:the )?"
                + room
                + r"[. ]*$",
                t,
            )
        )

    return int(good(True)), int(good(False))


def state(p, t, u, v):
    return "W" if v != t else "J" if u == p else "R" if u == t else "O"


def csvload(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export(p, l):
    with p.open("w", encoding="utf8", newline="") as f:
        c = csv.DictWriter(f, list(l[0].keys()))
        c.writeheader()
        c.writerows(l)


def parse(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


@functools.lru_cache(None)
def get(tag, kind, b):
    z = parse(rawfiles / f"{tag}_{kind}_{b}.jsonl")
    d = {(r["i"], r["l"], r["k"]): r for r in z}
    assert len(z) == len(d)
    return d


@functools.lru_cache(None)
def design_for(kind):
    z = (
        list(corpus("N"))
        if kind == "drop"
        else (
            [v for v in corpus("A") if len(v["l"]) == 1]
            if kind == "single"
            else [v for v in stories() if v["kind"] == kind]
        )
    )
    return {(v["i"], v["l"]): v for v in z}


@functools.lru_cache(None)
def raw(tag, kind, b="A", probes=True):
    tasks = get(tag, kind, b)
    K = get(tag, kind, "K") if probes else None
    obs = {}
    for (i, l), v in design_for(kind).items():
        if (i, l, 0) not in tasks and b == "D":
            continue
        a, c = (tasks[i, l, k] for k in (0, 1))
        x, y = choose(a, b), choose(c, b)
        p, t = v["first"], v["last"]
        r = dict(
            i=i,
            l=l,
            p=p,
            t=t,
            x=x,
            y=y,
            A0=int(x == p),
            A1=int(y == t),
            S=state(p, t, x, y),
            bad0=int(x is None),
            bad1=int(y is None),
            dest=int(x == t),
            old=int(y == p),
        )
        for s in "JROW":
            r[s] = int(r["S"] == s)
        assert r["J"] + r["R"] + r["O"] == r["A1"]
        if b in "AB":
            r["margin"] = a["scores"][p] - a["scores"][t]
            r["tie"] = int(any(o["scores"].count(max(o["scores"])) > 1 for o in [a, c]))
        if K:
            ks = [choose(K[i, l, k], "K") for k in range(4)]
            r.update(
                color=ks[0],
                K4=int(ks == [v["old"], v["new"], p, t]),
                K2=int(ks[1] == v["new"] and ks[3] == t),
                Kt=int(
                    any(
                        K[i, l, k]["scores"].count(max(K[i, l, k]["scores"])) > 1
                        for k in range(4)
                    )
                ),
            )
        if b == "D":
            h, j = field(a, v)
            r.update(
                initial_field=h,
                both_fields=h * j,
                cap=int(len(a["tokens"]) == 200 or len(c["tokens"]) == 200),
            )
        obs[i, l] = r
    assert 2 * len(obs) == len(tasks)
    return obs


def pairs(z):
    return [(a, z[i, "L" + l[1:]]) for (i, l), a in sorted(z.items()) if l[0] == "C"]


def matched(tag, kind="pair", b="A", probes=True):
    return pairs(raw(tag, kind, b, probes))
