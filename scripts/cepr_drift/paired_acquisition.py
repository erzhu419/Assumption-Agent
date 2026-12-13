"""Fresh development task transfer. No policy changes after validation."""
from dataclasses import asdict, replace
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.inquiry import InquiryHegel, InquiryFlat, Method, TRACK
from cepr_drift.suites.quote_preview import Scenario
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.recursive_preflight import warm, evaluate, totals, write


def method(values):
    return Method(mass=tuple(values["mass"]), policy=values["policy"],
                  prefix_arity=values["prefix_arity"], scope_weights=tuple(values.get("scope_weights", ())))


def arms(freeze, incumbent):
    selected = method(freeze["selected"])
    old = method(incumbent["selected"])
    if selected.digest != freeze["digest"] or old.digest != incumbent["digest"]:
        raise ValueError("freeze mismatch")
    family = [method(r["method"]) for r in freeze["family"]]
    learned = [m for m in family if m.policy == "joint" and m.scope_weights]
    if len(learned) != 2 or selected != learned[-1]:
        raise ValueError("expected the signed all-source winner in this study")
    panel = dict(risk=Method(), incumbent=old, prefix=Method(prefix_arity=old.prefix_arity),
                 minimax=Method(policy="minimax"), bound=Method(policy="bound"),
                 uniform=Method(policy="joint"), successful=learned[0], selected=selected, flat=selected)
    if len(set(panel.values())) != 8 or not set(panel.values()) <= set(family):
        raise ValueError("missing baseline")
    return panel


def scenes(batch):
    rng = Random(batch)
    changes = [1, 2, 4, 3, 5, 6]
    masks = {92001: ([0]*6 + changes)*2, 92002: changes*2, 92003: [3, 5, 6]*2}[batch]
    rng.shuffle(masks)
    return [Scenario(rng.getrandbits(60), m, batch == 92003) for m in masks]


def run(frozen, old, output, digest, reuse=None):
    started = time.perf_counter()
    freeze_bytes = frozen.read_bytes()
    if hashlib.sha256(freeze_bytes).hexdigest() != digest:
        raise ValueError("selection bytes changed")
    frozen = json.loads(freeze_bytes)
    panel = arms(frozen, json.loads(old.read_text()))
    output.mkdir(exist_ok=False)
    stream = build_rule_repo_suite(seed=42)[TRACK]
    tree, costs = warm(stream, InquiryHegel)
    flat, boot = warm(stream, InquiryFlat)
    tree.challenge_scope = flat.challenge_scope = True
    costs.extend(boot)
    seen = set(frozen["source_scopes"] + frozen["validation_scopes"])
    design = {b: scenes(b) for b in (92001, 92002, 92003)}
    write(output/"design.json", dict(selection=digest, arms={k:v.digest for k,v in panel.items()},
                                     cases={b:[canonical_sha256(asdict(s)) for s in cases]
                                            for b,cases in design.items()}, bootstrap=costs))
    recovered = {}
    if reuse:
        earlier = json.loads((reuse / "design.json").read_text())
        current = json.loads((output / "design.json").read_text())
        if any(earlier[k] != current[k] for k in ("selection", "arms", "cases")):
            raise ValueError("changed study")
        costs.extend(earlier["bootstrap"])
        with gzip.open(reuse / "records.jsonl.gz") as f:
            for line in f:
                prior = json.loads(line)
                identity = prior["batch"], prior["trace"]["scope"], prior["arm"]
                if identity in recovered:
                    raise ValueError("duplicated outcome")
                recovered[identity] = prior
    reused = len(recovered)
    summary = {}
    with gzip.open(output/"records.jsonl.gz", "xt") as log:
        for batch, cases in design.items():
            groups = {key: [] for key in panel}
            for scene in cases:
                scope = scene.bundle(stream[3].public_view).public_view.input_digest()
                if scope in seen:
                    raise ValueError("repeated scope")
                seen.add(scope)
                for key, policy in panel.items():
                    agent = flat if key == "flat" else tree
                    record = recovered.pop((batch, scope, key), None)
                    if record is None:
                        record = evaluate(stream[3].public_view, agent, scene, policy, key)
                    elif record["scenario"] != asdict(scene):
                        raise ValueError("changed task")
                    log.write(json.dumps(dict(record, batch=batch)) + "\n")
                    tr = record["trace"]
                    if (tr["bank"] != frozen["bank"] or tr["scope"] != scope
                            or tr["method"] != policy.digest or tr["steps"] > 6):
                        raise ValueError("changed input, policy, or budget")
                    groups[key].append(record)
                    costs.append(record["row"]["cost_entry"])
                    if record["follow"]:
                        assert record["follow"]["probe_steps_used"] == 0
                        costs.append(record["follow"]["cost_entry"])
            summary[batch] = {k: totals(rows) for k, rows in groups.items()}
            for key, rows in groups.items():
                diffs = [int(x["row"]["private_completed_pass"]) - int(y["row"]["private_completed_pass"])
                         for x,y in zip(groups["selected"], rows, strict=True)]
                summary[batch][key]["selected_wins_ties_losses"] = [diffs.count(i) for i in (1,0,-1)]
            print(batch, {k:(v["completed"], v["catastrophe"], v["steps"]) for k,v in summary[batch].items()},
                  flush=True)
    if recovered:
        raise ValueError("unconsumed prior outcomes")
    write(output/"result.json", dict(panels=summary, reused=reused, seconds=time.perf_counter()-started,
                                    ledger={k:sum(r[k] for r in costs) for k in
                                            ("total_cost", "llm_calls", "probe_cost", "cpu_sec",
                                             "actual_provider_input_tokens")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("freeze", type=Path)
    p.add_argument("incumbent", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("digest")
    p.add_argument("--reuse", type=Path)
    args = p.parse_args()
    run(args.freeze, args.incumbent, args.output, args.digest, args.reuse)
