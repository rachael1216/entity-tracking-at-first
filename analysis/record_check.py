from records import get, raw, boxes, rooms, design_for, res, read, save
import re, collections


def clean(text, story):
    lines = text.lower().strip().splitlines()
    if len(lines) != 3:
        return False
    for line, title, key, dest in zip(
        lines, ("initial", "final"), ("old", "new"), ("first", "last")
    ):
        color, room = boxes[story[key]], rooms[story[dest]]
        if not re.fullmatch(
            r"\s*"
            + title
            + r"\s*:\s*(?:the )?"
            + color
            + r" box\s*,\s*(?:the )?"
            + room
            + r"[. ]*",
            line,
        ):
            return False
    return bool(
        re.fullmatch(
            r"\s*final answer\s*:\s*(?:the )?(?:" + "|".join(rooms) + r")[. ]*", lines[2]
        )
    )


def counts(tag):
    totals = collections.Counter()
    cells = {}
    examples = []
    for design in ["pair", "triple", "twice"]:
        record = get(tag, design, "D")
        data = raw(tag, design, "D", False)
        plain = raw(tag, design, "C", False)
        stories = design_for(design)
        assert {i for i, l in data} == set(range(32))
        for s in ["C", "L"]:
            a = collections.Counter()
            for (i, l), v in sorted(data.items()):
                if l[0] != s:
                    continue
                text = record[i, l, 0]["text"]
                exact = clean(text, stories[i, l])
                if exact:
                    assert v["both_fields"] and not v["bad0"]
                a.update(
                    questions=1,
                    both_fields=v["both_fields"],
                    initial_field=v["initial_field"],
                    repeat=v["R"],
                    repeat_initial=v["R"] * v["initial_field"],
                    repeat_both=v["R"] * v["both_fields"],
                    strict=int(exact),
                    strict_repeat=v["R"] * int(exact),
                    strict_goal=int(exact) * v["dest"],
                    strict_first=int(exact) * v["A0"],
                    strict_direct_hit=int(exact) * plain[i, l]["A0"],
                    strict_direct_hit_repeat=int(exact) * plain[i, l]["A0"] * v["R"],
                    strict_other=int(exact) * (1 - v["A0"] - v["dest"]),
                    invalid_initial=v["bad0"],
                    invalid_final=v["bad1"],
                )
                if exact and v["R"]:
                    examples.append([design, i, l])
            assert a["strict_first"] + a["strict_goal"] + a["strict_other"] == a["strict"]
            cells[design + "_" + s] = dict(a)
            totals.update(a)
    assert totals["questions"] == 896 and totals["strict_repeat"] == len(examples)
    return dict(total=dict(totals), cells=cells, strict_repetitions=examples)


def common(tags):
    shared = collections.Counter()
    for design in ["pair", "triple", "twice"]:
        scores = {t: raw(t, design, "D", False) for t in tags}
        stories = design_for(design)
        for k in sorted(scores[tags[0]]):
            if not all(clean(get(t, design, "D")[k + (0,)]["text"], stories[k]) for t in tags):
                continue
            shared["questions"] += 1
            for t in tags:
                x = scores[t][k]
                for field in ("A0", "dest", "R"):
                    shared[t + "_" + field] += x[field]
    return dict(shared)


if __name__ == "__main__":
    results = {tag: counts(tag) for tag in ("q7", "mis", "tulu")}
    results["common"] = {
        "_".join(tags): common(tags)
        for tags in [("q7", "tulu"), ("q7", "mis"), ("mis", "tulu"), ("q7", "mis", "tulu")]
    }
    save(res / "placement_lines.json", results)
