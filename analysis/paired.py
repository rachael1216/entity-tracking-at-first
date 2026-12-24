from random import Random
from records import data, res, read, save, csvload, root


def estimate(rows):
    groups = ["pair_C", "pair_L", "triple_C", "triple_L"]
    cells = {g: [] for g in groups}
    for g, m, h, valid, n in rows:
        assert m in (0, 1) and 0 <= h <= 3 and valid in (0, 1) and n > 0
        cells[g].extend([(m, h, valid)] * n)
    assert [len(x) for x in cells.values()] == [12] * 4
    items = sum(cells.values(), [])

    def compare(kept, interval=None):
        n = len(kept)
        m = sum(t[0] for t in kept)
        h = sum(t[1] for t in kept)
        if not n:
            return dict(stories=0)
        return dict(
            stories=n,
            model_both=m,
            human_both=h,
            human_trials=3 * n,
            gap_pp=round(100 * (h - 3 * m) / (3 * n), 6),
            interval=interval,
            unanimous_human_correct=sum(t[1] == 3 for t in kept),
            majority_human_correct=sum(t[1] >= 2 for t in kept),
        )

    rng = Random(220648)
    differences = []
    for _ in range(10000):
        delta = sum(h - 3 * m for cell in cells.values() for m, h, v in rng.choices(cell, k=12))
        differences.append(delta)
    differences.sort()

    def q(p):
        pos = 9999 * p
        a = int(pos)
        return round(
            100 * (differences[a] + (pos - a) * (differences[a + 1] - differences[a])) / 144, 6
        )

    return dict(
        all=compare(items, [q(0.025), q(0.975)]),
        all_name_rooms=compare([v for v in items if v[-1]]),
    )


def run(hist):
    assert len(hist) == 4
    return {name: estimate(rows) for name, rows in hist.items()}


### Joint scores by construction
hist = read(data / "frequencies.json")
counts = {(r["source"], r["condition"]): r for r in csvload(root / "appendix/reader_counts.csv")}
for model, rows in hist.items():
    for group in ("pair_C", "pair_L", "triple_C", "triple_L"):
        subset = [r for r in rows if r[0] == group]
        assert sum(x[1] * x[4] for x in subset) == int(counts[model, group]["both"])
        assert sum(x[2] * x[4] for x in subset) == int(counts["Human readers", group]["both"])
save(res / "paired.json", run(hist))
