"""Frozen R6 finite-predicate study. No online inference or benchmark data."""
from hashlib import sha256
from itertools import combinations
import json
from math import comb, lcm
from pathlib import Path
from random import Random
from statistics import mean
import sys
from time import perf_counter

from .radius_basis import rare_first

WIDTH, LIMIT, SEED = 24, 4, 6121206
NAMES = ("interval", "affine", "quadratic", "divisibility")
METHODS = ("rare", "greedy", "mandatory", "inverse", "optimal", "uniform", "none")
FROZEN = "6550919a6bf4f794b5251f3a9aaf12c41d9bc313a98a80f730a7f8414fd8f8a7"
SCALE = lcm(*range(1, WIDTH+1))


def truth(args):
    a, b, c, m, k = args
    return sum(1 << x for x in range(WIDTH) if (a*x*x+b*x+c) % m < k)


def families():
    yield [(0, 1, c, 24, k) for c in range(24) for k in range(1, 24)]
    yield [(0, b, c, 17, 8) for b in range(1, 17) for c in range(17)]
    yield [(1, b, c, 19, 9) for b in range(19) for c in range(19)]
    yield [(0, 1, c, m, 1) for m in range(2, 25) for c in range(m)]


def roster(seed=SEED):
    for i, (name, formulas) in enumerate(zip(NAMES, families(), strict=True)):
        pool = {}
        for item in formulas:
            vector = truth(item)
            if vector not in (0, 2**WIDTH-1):
                pool.setdefault(vector, item)
        for j, target in enumerate(Random(seed+i).sample(sorted(pool), 16)):
            other = sorted(set(pool)-{target})
            rng = Random(seed*1000+100*i+j)
            rng.shuffle(other)
            n = len(other)//2
            yield name, pool, target, other[:n], other[n:], rng


def transpose(failures, width=WIDTH):
    return [sum(1 << i for i, v in enumerate(failures) if v >> x & 1)
            for x in range(width)]


def choose(failures, mode, limit=LIMIT, width=WIDTH):
    """Only the calibration disagreement signatures are accepted."""
    if not 0 <= limit <= width or not all(0 < v < 2**width for v in failures):
        raise ValueError("invalid calibration inputs")
    if mode == "none":
        return ()
    masks = transpose(failures, width)
    if mode == "optimal":
        def cover(xs):
            total = 0
            for x in xs:
                total |= masks[x]
            return total.bit_count()
        return max(combinations(range(width), limit), key=cover)
    if mode == "rare":
        chosen = [s["probe_index"] for s in rare_first(masks, limit)]
        return tuple((chosen + [x for x in range(width) if x not in chosen])[:limit])
    if mode not in ("greedy", "mandatory", "inverse"):
        raise ValueError(mode)
    chosen = []
    remaining = (1 << len(failures))-1
    groups = {k: sum(1 << i for i, f in enumerate(failures) if f.bit_count() == k)
              for k in {f.bit_count() for f in failures}}
    def score(x):
        fresh = masks[x] & remaining
        if mode == "mandatory":
            return (fresh & groups.get(1, 0)).bit_count(), fresh.bit_count()
        if mode == "inverse":
            return sum((fresh & v).bit_count()*(SCALE//k) for k, v in groups.items())
        return fresh.bit_count()
    for _ in range(limit):
        best = max((x for x in range(width) if x not in chosen), key=score)
        chosen.append(best)
        remaining &= ~masks[best]
    return tuple(chosen)


def miss(failures, chosen, limit=LIMIT, width=WIDTH):
    """Exact mean false-accept rate. None encodes uniform random subsets."""
    if chosen is None:
        return sum(comb(width-v.bit_count(), limit) for v in failures) / (
            len(failures)*comb(width, limit))
    bits = sum(1 << j for j in chosen)
    return sum(v & bits == 0 for v in failures)/len(failures)


def evaluate(name, pool, target, cal, unseen, rng):
    train = [target ^ v for v in cal]
    selected = {}
    for m in METHODS:
        start = perf_counter()
        chosen = None if m == "uniform" else choose(train, m)
        selected[m] = dict(chosen=chosen, seconds=perf_counter()-start)
    repeats = []
    shuffled = train.copy()
    for _ in range(16):
        rng.shuffle(shuffled)
        repeats.append(choose(shuffled, "rare"))
    # All choices fixed before accessing unseen outcomes.
    test = [target ^ v for v in unseen]
    a, b, c, mod, k = pool[target]
    valid = (a, b, c+mod, mod, k)
    if truth(valid) != target or set(cal) & set(unseen) or target in cal+unseen:
        raise ValueError("invalid partition")
    for entry in selected.values():
        xs = entry["chosen"]
        entry.update(train=miss(train, xs), test=miss(test, xs),
                     valid_reject=1-miss([truth(valid) ^ target], xs))
    sample = dict(family=name, target=pool[target], calibration=pool[cal[0]],
                  heldout=pool[unseen[0]], valid=valid)
    return dict(family=name, target=target, calibration=cal, unseen=unseen,
                results=selected, reshuffled=repeats,
                reshuffled_rates=[miss(test, xs) for xs in repeats]), sample


def summarize(rows):
    summary = {}
    for name in (*NAMES, "macro"):
        panel = [r for r in rows if r["family"] == name or name == "macro"]
        stats = {m: {k: mean(r["results"][m][k] for r in panel)
                     for k in ("train", "test", "valid_reject", "seconds")} for m in METHODS}
        stats["rare_reordered"] = dict(test=mean(mean(r["reshuffled_rates"]) for r in panel),
                                       spread=mean(max(r["reshuffled_rates"])-min(r["reshuffled_rates"])
                                                   for r in panel))
        stats["win"] = all(stats["rare"]["test"] < stats[m]["test"] for m in ("greedy", "mandatory"))
        summary[name] = stats
    return summary


def run(dest):
    if sha256((dest/"frozen.json").read_bytes()).hexdigest() != FROZEN:
        raise ValueError("changed specification")
    start = perf_counter()
    rows, samples = zip(*(evaluate(*row) for row in roster()))
    stats = summarize(rows)
    passed = (stats["macro"]["win"] and sum(stats[n]["win"] for n in NAMES) >= 3
              and all(stats["macro"][m]["valid_reject"] == 0 for m in METHODS))
    report = dict(gate=passed, seconds=perf_counter()-start, summary=stats,
                  calibration_cells=sum(len(r["calibration"])*WIDTH for r in rows),
                  heldout_reference_cells=sum(len(r["unseen"])*WIDTH for r in rows), rows=rows)
    (dest/"panel.json").write_text(json.dumps(report, separators=(",", ":")))
    (dest/"samples.json").write_text(json.dumps(samples, indent=2))
    print("gate", passed, report["seconds"], report["calibration_cells"], report["heldout_reference_cells"])
    for n, row in stats.items():
        print(n, {m: round(100*row[m]["test"], 3) for m in (*METHODS, "rare_reordered")})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
