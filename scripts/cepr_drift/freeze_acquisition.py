"""Recover public archived evidence, select on a separate panel and seal for successors."""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from random import Random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.inquiry import TRACK, InquiryHegel, Method, propose_methods, process_score
from cepr_drift.suites.quote_preview import Scenario
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.recursive_preflight import develop, warm, write
from scripts.cepr_drift.review_recursive_preflight import paid_scope


def public_sources(root):
    refs = json.loads((root / "freeze.json").read_text())["refs"][:12]
    with gzip.open(root / "training.json.gz") as f:
        inputs = json.load(f)["training"][:12]
    if list(map(canonical_sha256, inputs)) != refs or len({r["scope"] for r in inputs}) != 12:
        raise ValueError("missing or duplicated public sources")
    return [dict(r, reconstructed_from=ref, surviving=paid_scope(r)["remaining"])
            for r, ref in zip(inputs, refs)]


def selection_scenes():
    rng = Random(91001)
    masks = [(0, False)] * 4 + [(x, False) for x in (1, 2, 4, 3, 5, 6)] + [(3, True), (6, True)]
    rng.shuffle(masks)
    return [Scenario(rng.getrandbits(60), m, disjoined) for m, disjoined in masks]


def freeze(archive, dest, reuse=None):
    started = time.perf_counter()
    sources = public_sources(archive)
    stream = build_rule_repo_suite(seed=42)[TRACK]
    a, costs = warm(stream, InquiryHegel)
    a.challenge_scope = True
    family = propose_methods(sources)
    cache = {}
    old = {}
    if reuse:
        old = json.loads((reuse / "freeze.json").read_text())
        with gzip.open(reuse / "validation.jsonl.gz") as f:
            prior = [json.loads(line) for line in f]
        if (list(map(canonical_sha256, prior)) != old["validation_refs"]
                or old["source_refs"] != [s["reconstructed_from"] for s in sources]):
            raise ValueError("changed selection receipts")
        cache = {(r["pair"], r["method"]): r for r in prior}
        if len(cache) != len(prior):
            raise ValueError("duplicate receipts")
    if (len(family) != 13 or Method(policy="minimax") not in family
            or any(Method(prefix_arity=k) not in family for k in range(1, 4))):
        raise ValueError("unexpected tournament size")
    trials = []
    dest.mkdir(exist_ok=False)
    with gzip.open(dest / "validation.jsonl.gz", "xt") as log:
        for method in family:
            rows = []
            for scene in selection_scenes():
                r = cache.get((canonical_sha256(asdict(scene)), method.digest))
                if r is None:
                    r = develop(stream[3].public_view, a, scene, method)
                log.write(json.dumps(r) + "\n")
                if r["bank"] != sources[0]["bank"] or r["steps"] > 6 or r["cost"]["probe_cost"] != r["steps"]*56:
                    raise ValueError("unexpected program bank or cost")
                rows.append(r)
            trials.append((method, rows))
    seal(dest, sources, trials, costs, cache, old, started)


def seal(dest, sources, trials, costs, cache, old, started):
    a = InquiryHegel()
    chosen, pairs = a.learn_from_returns(sources, trials)
    with gzip.open(dest / "pairs.json.gz", "xt") as f:
        json.dump(pairs, f)
    rows = [r for _, panel in trials for r in panel]
    output = dict(selected=asdict(chosen), digest=chosen.digest, bank=sources[0]["bank"],
                  source_refs=[r["reconstructed_from"] for r in sources],
                  source_scopes=[r["scope"] for r in sources],
                  surviving=[len(r["surviving"]) for r in sources],
                  validation_scopes=[r["scope"] for r in trials[0][1]],
                  validation_refs=list(map(canonical_sha256, rows)),
                  family=[dict(method=asdict(m), score=process_score(panel)) for m, panel in trials],
                  historical_steps=sum(r["steps"] for r in sources),
                  reused=len(cache), total_steps=sum(r["steps"] for r in rows),
                  new_steps=sum(r["steps"] for r in rows) - old.get("new_steps", 0),
                  bank_proxy=sum(r["total_cost"] for r in costs) + old.get("bank_proxy", 0),
                  proxy=sum(r["cost"]["total_cost"] for r in rows),
                  cpu=old.get("cpu", 0) + sum(c["cpu_sec"] for c in costs +
                        [r["cost"] for r in rows if (r["pair"], r["method"]) not in cache]),
                  prior_wall=old.get("wall", 0),
                  wall=time.perf_counter()-started)
    write(dest / "freeze.json", output)
    print(chosen, [x["score"] for x in output["family"]], output["new_steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    freeze(args.archive, args.destination, args.reuse)
