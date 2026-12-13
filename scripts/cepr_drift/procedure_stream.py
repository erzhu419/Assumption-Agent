"""Frozen synthetic streams. Select before opening a task. Share identical executions."""
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.inquiry import InquiryHegel, InquiryFlat, Method, TRACK
from cepr_drift.procedure_credit import Selector
from cepr_drift.suites.quote_preview import Scenario
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.recursive_preflight import warm, evaluate, totals, write
from scripts.cepr_drift.replay_credit import frozen_pair

MODES = ("mixture", "strict", "last", "switch", "incumbent", "alternate", "flat")
SOURCE = "5aaeb0f2ee1610e16eb5c65738312deb7a0cfeaeffc508bf89cb79bdcb7605b7"


def streams():
    rng = Random(93001)
    systems = {"forward": [0]*6+[1]*6, "reverse": [1]*6+[0]*6,
               "alternating": [0, 1]*6, "random": [0, 1]*6}
    rng.shuffle(systems["random"])
    for name, kinds in systems.items():
        by_kind = [[3, 5, 6]*2 for _ in range(2)]
        for masks in by_kind:
            rng.shuffle(masks)
        tasks = [(by_kind[i].pop(), bool(i)) for i in kinds]
        for neutral in (0, 0, 0, 1, 2, 4):
            tasks.insert(rng.randrange(len(tasks)+1), (neutral, False))
        yield name, [Scenario(rng.getrandbits(60), m, d) for m, d in tasks]


def run(selection, prior, out):
    start, cpu = time.perf_counter(), time.process_time()
    if hashlib.sha256(selection.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("wrong source selection")
    f = json.loads(selection.read_text())
    pair, uniform = frozen_pair(f), Method(policy="joint")
    bank = tuple(f["bank"])
    stream = build_rule_repo_suite(seed=42)[TRACK]
    template = stream[3].public_view
    plans = dict(streams())
    seen = set(f["source_scopes"] + f["validation_scopes"])
    with gzip.open(prior) as inp:
        seen.update(r["trace"]["scope"] for r in map(json.loads, inp))
    for tasks in plans.values():
        for scene in tasks:
            key = scene.bundle(template).public_view.input_digest()
            if key in seen:
                raise ValueError("repeated input")
            seen.add(key)
    out.mkdir(exist_ok=False)
    write(out/"design.json", dict(source=SOURCE, programs=bank, methods=[m.digest for m in (*pair,uniform)],
                                  modes=[*MODES,"uniform"], streams={k:list(map(asdict,v)) for k,v in plans.items()}))
    tree, costs = warm(stream, InquiryHegel)
    flat, boot = warm(stream, InquiryFlat)
    tree.challenge_scope = flat.challenge_scope = True
    costs.extend(boot)
    write(out/"bootstrap.json", costs)
    summary = {}
    with (out/"choices.jsonl").open("x", buffering=1) as decisions, gzip.open(out/"records.jsonl.gz","xt") as log:
        for label, tasks in plans.items():
            controllers = {k:Selector(pair, bank, "mixture" if k == "flat" else k) for k in MODES}
            groups = {k:[] for k in (*MODES, "uniform")}
            for step, scene in enumerate(tasks):
                # No current input, price, evaluator, prior opposing outcome or regime goes to predict().
                predictions = {k:c.predict() for k,c in controllers.items()}
                decisions.write(json.dumps([label, step, predictions])+"\n")
                cache = {}
                for key, rows in groups.items():
                    m = uniform if key == "uniform" else pair[predictions[key]["choice"]]
                    identity = (key == "flat", m.digest)
                    if identity not in cache:
                        r = evaluate(template, flat if key == "flat" else tree, scene, m, key)
                        cache[identity] = r
                        log.write(json.dumps(dict(r, stream=label, step=step))+"\n")
                        log.flush()
                        costs.append(r["row"]["cost_entry"])
                        if r["follow"]:
                            costs.append(r["follow"]["cost_entry"])
                    r = cache[identity]
                    t = r["trace"]
                    if (t["method"] != m.digest or tuple(t["bank"]) != bank or t["steps"] > 6
                            or t["scope"] != scene.bundle(template).public_view.input_digest()):
                        raise ValueError("inconsistent measurement contract")
                    rows.append(r)
                    if key != "uniform":
                        controllers[key].observe(step, t)
                assert len(cache) == 4
            def score(rows):
                return dict(totals(rows), wrong=sum(r["trace"]["status"]=="admitted" and
                            not r["row"]["private_completed_pass"] for r in rows))
            summary[label] = {k:score(v) for k,v in groups.items()}
            print(label, {k:(v["completed"],v["steps"],v["wrong"]) for k,v in summary[label].items()}, flush=True)
    ledger = {k:sum(r[k] for r in costs) for k in
              ("total_cost","probe_cost","llm_calls","actual_provider_input_tokens","cpu_sec")}
    write(out/"result.json", dict(summary=summary, ledger=ledger, elapsed=time.perf_counter()-start,
                                  cpu_seconds=time.process_time()-cpu))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
