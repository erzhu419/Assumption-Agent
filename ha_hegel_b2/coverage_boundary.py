"""Capacity and generalization are separate questions. R7 is CPU-only."""
from hashlib import sha256
from itertools import combinations
import json
from math import lcm
from pathlib import Path
from random import Random
from statistics import mean
import sys
from time import perf_counter

from .radius_basis import frozen_table
from .retention_transfer import choose, miss

FAMILIES = ("subcube", "ball", "parity", "sparse")
METHODS = ("greedy", "rare", "mandatory", "inverse", "optimal", "uniform", "overflow", "certified")
R6 = Path(__file__).resolve().parents[1]/"workflow/03_diagnosis/batch_006_retention_transfer/panel.json"
FREEZE = "04a4ca93756ba5b4fcee683cefc43e525f1445544fdc50e249129e50ebc7a88f"


def domains():
    xs = range(32)
    def bits(pred):
        return sum(1 << x for x in xs if pred(x))
    yield {bits(lambda x: x & m == v) for m in range(1, 32) for v in xs if v & m == v}
    yield {bits(lambda x: (x ^ c).bit_count() <= r) for c in xs for r in range(5)}
    yield {bits(lambda x: (x & m).bit_count() % 2 == v) for m in range(1, 32) for v in (0, 1)}
    yield {sum(1 << x for x in combo) for k in (1, 2) for combo in combinations(xs, k)}


def panel():
    for f, (name, pool) in enumerate(zip(FAMILIES, domains(), strict=True)):
        for i, target in enumerate(sorted(pool)):
            others = sorted(pool-{target})
            Random(7121200+f*1000+i).shuffle(others)
            n = len(others)//2
            yield name, target, others[:n], others[n:]


def weighted(failures, width):
    # Exact inverse support for the larger domain (R6 had 24 inputs).
    scale = lcm(*range(1, width+1))
    unseen = failures.copy()
    out = []
    for _ in range(4):
        def gain(j):
            return sum(scale//s.bit_count() for s in unseen if s >> j & 1)
        j = max((i for i in range(width) if i not in out), key=gain)
        out.append(j)
        unseen = [s for s in unseen if not s >> j & 1]
    return tuple(out)


def switch(failures, greedy, rare):
    mandatory = {v for v in failures if v.bit_count() == 1}
    force = miss(failures, rare) == 0 and miss(failures, greedy) > 0
    return dict(certified=rare if force else greedy,
                overflow=greedy if len(mandatory) > 4 else rare), len(mandatory), force


def evaluate(name, target, cal, held, width=32):
    src = [v ^ target for v in cal]
    picked, cost = {}, {}
    for method in METHODS[:5]:
        t = perf_counter()
        picked[method] = (weighted(src, width) if method == "inverse"
                          else choose(src, method, width=width))
        cost[method] = perf_counter()-t
    picked["uniform"] = None
    t = perf_counter()
    extra, count, force = switch(src, picked["greedy"], picked["rare"])
    cost["joint_check"] = perf_counter()-t
    picked.update(extra)
    dst = [v ^ target for v in held]
    if any(len(set(v)) != 4 for v in picked.values() if v is not None):
        raise ValueError("budget")
    train = {m: miss(src, xs, width=width) for m, xs in picked.items()}
    test = {m: miss(dst, xs, width=width) for m, xs in picked.items()}
    if any(miss([0], xs, width=width) != 1 for xs in picked.values()):
        raise ValueError("valid rejection")
    if train["certified"] > train["greedy"] or train["optimal"] > min(train.values()):
        raise ValueError("calibration guard")
    return dict(family=name, target=target, calibration=cal, unseen=held, selected=picked,
                train=train, test=test, seconds=cost, singletons=count, override=force)


def previous():
    # R5 includes equivalent and all-zero columns. Keep original column order
    # but remove the empty columns for the common nonzero-signature interface.
    data = frozen_table()
    masks = [int(m, 16) for m in data["eliminations_hex"]]
    vectors = [sum(1 << j for j, mask in enumerate(masks) if mask >> i & 1)
               for i in range(len(data["grid_order"]))]
    failures = [v for v in vectors if v]
    def pick(m):
        return choose(failures, m, width=len(masks))
    alt, n, forced = switch(failures, pick("greedy"), pick("rare"))
    r5 = dict(singletons=n, forced=forced,
              selected=[data["probes"][i] for i in alt["certified"]],
              missed=sum(1 for f in failures if not any(f >> i & 1 for i in alt["certified"])))
    source = json.loads(R6.read_text())["rows"]
    rows = [evaluate(v["family"], v["target"], v["calibration"], v["unseen"], 24)
            for v in source]
    for r, ref in zip(rows, source, strict=True):
        for key in METHODS[:6]:
            if ref["results"][key]["test"] != r["test"][key]:
                raise ValueError("R6 mismatch")
    return dict(r5=r5, r6_overrides=sum(x["override"] for x in rows),
                r6_rates={k: mean(v["test"][k] for v in rows) for k in METHODS},
                r6_case60=rows[60]["test"])


def summarize(rows):
    stats = {}
    for family in FAMILIES:
        group = [r for r in rows if r["family"] == family]
        stats[family] = dict(
            n=len(group), overrides=sum(r["override"] for r in group),
            overloads=sum(r["singletons"] > 4 for r in group),
            feasible=sum(r["train"]["optimal"] == 0 for r in group),
            **{split: {m: mean(r[split][m] for r in group) for m in METHODS}
               for split in ("train", "test")})
    macro = {m: mean(r["test"][m] for r in stats.values()) for m in METHODS}
    gate = (macro["certified"] < macro["greedy"] and sum(
        x["test"]["certified"] < x["test"]["greedy"] for x in stats.values()) >= 3)
    return dict(stats=stats, macro=macro, transfer=gate,
                cells=sum(len(r["calibration"])*32 for r in rows),
                heldout_cells=sum(len(r["unseen"])*32 for r in rows),
                seconds_by_method={m: sum(r["seconds"][m] for r in rows)
                                   for m in rows[0]["seconds"]})


def run(dest):
    if sha256((dest/"frozen.json").read_bytes()).hexdigest() != FREEZE:
        raise ValueError("changed design")
    audit = previous()
    print(audit, flush=True)
    started = perf_counter()
    rows = [evaluate(*args) for args in panel()]
    report = summarize(rows)
    report.update(development=audit, elapsed=perf_counter()-started)
    (dest/"coverage.json").write_text(json.dumps(dict(**report, rows=rows), separators=(",", ":")))
    print(json.dumps(report))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
