from pathlib import Path
import json, sys, random, hashlib, itertools, collections, re

here = Path(__file__).resolve().parent

import csv, functools
import numpy as np

root = here.parent
data = root / "data"
rawfiles = data / "records"
res = root / "results"
res.mkdir(exist_ok=True)
rooms = ["study", "hall", "kitchen", "bedroom"]
boxes = ["blue", "red", "green", "black"]
things = [
    "brass key",
    "small ball",
    "silver ring",
    "old watch",
    "toy car",
    "gold coin",
    "white cup",
    "brown book",
]


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


source = read(data / "frames.json")


def corpus(block):
    if block == "N":
        for i, r in enumerate(read(data / "drop.json")):
            for l in "UV":
                yield dict(
                    i=i,
                    l=l,
                    first=r["vals"][int(l == "V")],
                    last=r["vals"][2],
                    domain=r["domain"],
                )
    else:
        for r in read(data / "rooms.json"):
            if block in ("D", "E", "F") and r["i"] >= 32:
                continue
            yield r


def questions(r, block):
    if block == "N":
        return [
            (
                f"How many yards was the {t} touchdown pass mentioned in the text?"
                if r["domain"] == "nfl"
                else f"What is the {t} four-digit year mentioned in the text?"
            )
            for t in ["first", "last"]
        ]
    x = r["item"]
    if block == "E":
        return [f"Which room was the {x} in {w} the move?" for w in ("before", "after")]
    if block == "F":
        return [f"Where was the {x} initially?", f"Where is the {x} currently?"]
    if block == "K":
        return [
            f"Which box was the {x} in at first? Give the color.",
            f"Which box is the {x} in at the end? Give the color.",
            f"What room is the {boxes[r['old']]} box in?",
            f"What room is the {boxes[r['new']]} box in?",
        ]
    return [f"Which room was the {x} in at first?", f"Which room is the {x} in at the end?"]


def prompt(r, k, mode, engine):
    q = questions(r, mode)[k]
    s = r["s"]
    if mode in "ABEF":
        q += " Give the room."
        if mode == "B":
            q += " Choices: " + ", ".join(rooms[j] for j in r["opts"]) + "."
    if mode in "ABKEF":
        if engine == "flan":
            return ("Answer in one word. " if mode == "B" else "") + s + " " + q + " Answer:"
        end = (
            [
                "The initial box color was",
                "The final box color is",
                f"The {boxes[r['old']]} box is in the",
                f"The {boxes[r['new']]} box is in the",
            ][k]
            if mode == "K"
            else "The answer is the"
        )
        return "<|im_start|>user\n" + s + "\n" + q + "<|im_end|>\n<|im_start|>assistant\n" + end
    instruction = {
        "C": "Answer with only the exact room name from the passage. Do not add explanations.",
        "N": "Answer with only the number from the passage.",
        "D": "Report the object's initial and final placements on two lines: Initial: <color> box, <room> and Final: <color> box, <room>. Then answer the question on a new line: Final Answer: <room>.",
    }[mode]
    content = "Passage: " + s + "\nQuestion: " + q
    if engine == "flan":
        return instruction + "\n" + content + "\nAnswer:"
    return (
        "<|im_start|>system\n"
        + instruction
        + "<|im_end|>\n<|im_start|>user\n"
        + content
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


base = {(r["i"], r["l"]): r for r in corpus("A")}


def jt(values):
    return ", ".join(values[:-1]) + ", and " + values[-1]


def stories():
    for i, f in enumerate(source[:128]):
        x = f["item"]
        y = things[(things.index(x) + 4) % 8]
        z = things[(things.index(x) + 1) % 8]
        spare = boxes[f["x"]]
        for l in ("C", "L"):
            for j in ("00", "01", "10", "11"):
                v = base[i, l + j]
                yield dict(v, kind="pair")
                a, b = v["s"].rsplit(". ", 1)
                yield dict(
                    v,
                    kind="twice",
                    s=a + f". Next, {f['name']} moved the {x} to the {spare} box. " + b,
                )
            for pos in range(3):
                for rot in range(2):
                    objs = [y, z]
                    objs.insert(pos, x)
                    cols = [f[k] for k in "opx"]
                    cols = cols[rot:] + cols[:rot]
                    if l == "C":
                        first = jt([f"the {o} in the {boxes[c]} box" for o, c in zip(objs, cols)])
                    else:
                        first = (
                            jt(["the " + v for v in objs])
                            + " in "
                            + jt(["the " + boxes[c] + " box" for c in cols])
                            + ", respectively"
                        )
                    v = base[i, l + "00"]
                    story = f["name"] + " put " + first + ". " + v["s"].split(". ", 1)[1]
                    yield dict(
                        v,
                        kind="triple",
                        s=story,
                        l=l + str(pos) + str(rot),
                        old=cols[pos],
                        first=f["where"][cols[pos]],
                    )


def idx(v):
    return (v["kind"], v["i"], v["l"])
