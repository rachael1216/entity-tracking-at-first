from stim import *
import gzip


def build():
    for v in stories():
        if v["kind"] != "triple" or v["l"][1] == "0":
            continue
        i = v["i"]
        f = source[i]
        x = v["item"]
        y, z = [things[(things.index(x) + d) % 8] for d in (4, 1)]
        h, pos, rot = v["l"]
        pos = int(pos)
        rot = int(rot)
        cols = [f[c] for c in "opx"]
        cols = cols[rot:] + cols[:rot]
        right = cols.pop(pos)
        assert right == v["old"]
        a, b = [f["where"][c] for c in cols]
        assert len(set([a, b, v["first"], v["last"]])) == 4
        q = questions(v, "A")[0]
        for obj, col in itertools.product(range(2), repeat=2):
            names = [y, z][:: 1 - 2 * obj]
            names.insert(pos, x)
            palette = cols[:: 1 - 2 * col]
            palette.insert(pos, right)
            opening = (
                jt([f"the {o} in the {boxes[c]} box" for o, c in zip(names, palette)])
                if h == "C"
                else jt(["the " + o for o in names])
                + " in "
                + jt(["the " + boxes[c] + " box" for c in palette])
                + ", respectively"
            )
            text = f["name"] + " put " + opening + ". " + v["s"].split(". ", 1)[1]
            if not obj and not col:
                assert text == v["s"]
            assert collections.Counter(re.findall(r"\w+", text)) == collections.Counter(
                re.findall(r"\w+", v["s"])
            )
            yield dict(
                kind="foil",
                i=i,
                l=v["l"] + str(obj) + str(col),
                s=text,
                q0=q,
                q1=q.replace("at first", "initially"),
                first=v["first"],
                last=v["last"],
                a=a,
                b=b,
                picked=False,
            )
