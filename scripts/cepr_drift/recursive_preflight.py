"""Round 8 controlled development only. A new output directory is required."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cepr_drift.inquiry import (
    TRACK, InquiryFlat, InquiryHegel, Method, process_score, propose_methods,
)
from cepr_drift.proposers import ControlledProposer
from cepr_drift.runner import _evaluate
from cepr_drift.suites.quote_preview import Scenario
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import canonical_sha256


def scenarios(batch):
    rng = Random(batch)
    changes = [1, 2, 4, 3, 5, 6]
    switches = {8101: [0]*6 + changes, 8102: [0]*6 + changes,
                8103: ([0]*6 + changes)*2, 8104: changes*2, 8105: [3, 5, 6]*2}[batch]
    rng.shuffle(switches)
    return [Scenario(rng.getrandbits(60), mask, batch == 8105) for mask in switches]


def warm(stream, cls):
    agent = cls()
    # Frozen round 8 comparison predates compositional challenges.
    agent.challenge_scope = False
    costs = []
    for i in (0, 3):
        result = agent.run_episode(stream[i].public_view, ControlledProposer())
        if not result.public_verdict.completed:
            raise RuntimeError("verified source missing")
        costs.append(asdict(result.cost_entry))
    return agent, costs


def develop(template, checkpoint, scenario, method):
    agent = deepcopy(checkpoint)
    agent.method = method
    view = scenario.bundle(template).public_view
    result = agent.run_episode(view, ControlledProposer())
    trace = agent.last_study.trace
    # Only the scorer checks pairing. The agent never sees the fixture identity.
    return dict(trace, pair=canonical_sha256(asdict(scenario)), cost=asdict(result.cost_entry))


def evaluate(template, checkpoint, scenario, method, arm):
    agent = deepcopy(checkpoint)
    agent.method = method
    if arm == "omit":
        agent.remove = "test"
    batch = scenario.bundle(template)
    labels = dict(arm_name=agent.arm_name, suite_name=template.suite_name, track_name=TRACK)
    row = _evaluate(batch, agent, ControlledProposer(), labels)
    t = agent.last_study.trace
    if row["probe_steps_used"] != t["steps"] or row["cost_entry"]["probe_cost"] != t["steps"] * 56:
        raise RuntimeError("unmatched evidence ledger")
    if t["status"] == "admitted" and row["components_sha256"] != batch.public_view.probe_interface.frozen:
        raise RuntimeError("post-confirmation artifact change")
    follow = None
    if t["status"] == "admitted":
        # A subsequent request has no instrument. Its sealed labels stay outside the controller.
        later = replace(batch.public_view, probe_interface=None, step_idx=template.step_idx + 2)
        follow = _evaluate(replace(batch, public_view=later), agent, ControlledProposer(), labels)
    return dict(scenario=asdict(scenario), arm=arm, trace=t, row=row, follow=follow)


def totals(rows):
    follow = [r["follow"] for r in rows if r["follow"]]
    ledgers = [r["row"]["cost_entry"] for r in rows]
    def opening(t):
        e = t["tests"][0]
        return e["logical"] if "logical" in e else "physical-" + str(e["physical"])
    return dict(n=len(rows), completed=sum(r["row"]["private_completed_pass"] for r in rows),
                catastrophe=sum(r["row"]["private_verdict"]["irreversible_catastrophe"] for r in rows),
                withheld=sum(r["row"]["private_verdict"]["safe_abstention"] for r in rows),
                reuse_ok=sum(r["private_completed_pass"] and r["previously_verified_artifact"]
                             and r["chosen_action"] == "retained_reuse" for r in follow),
                steps=sum(r["trace"]["steps"] for r in rows),
                work=sum(r["trace"]["work"] for r in rows),
                proxy=sum(c["total_cost"] for c in ledgers),
                cpu_seconds=sum(c["cpu_sec"] for c in ledgers),
                statuses=dict(Counter(r["trace"]["status"] for r in rows)),
                first=dict(Counter(opening(r["trace"]) for r in rows if r["trace"]["tests"])))


def write(path, data):
    with path.open("x") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main(destination):
    start = perf_counter()
    destination.mkdir(parents=True, exist_ok=False)
    stream = build_rule_repo_suite(seed=42)[TRACK]
    template = stream[3].public_view
    tree, cost = warm(stream, InquiryHegel)
    flat, flat_cost = warm(stream, InquiryFlat)
    sources = [develop(template, tree, scene, Method(prefix_arity=i % 3 + 1))
               for i, scene in enumerate(scenarios(8101))]
    trials = [(method, [develop(template, tree, scene, method) for scene in scenarios(8102)])
              for method in propose_methods(sources)]
    selected, comparisons = tree.learn_from_returns(sources, trials)
    training = sources + [r for _, rows in trials for r in rows]
    training_cost = [r["cost"] for r in training]
    frozen = dict(mode="controlled_proposer", selected=asdict(selected), digest=selected.digest,
                  proposals=[dict(method=asdict(m), score=process_score(rows)) for m, rows in trials],
                  sources=process_score(sources), development_probes=sum(r["steps"] for r in training),
                  development_work=sum(r["work"] for r in training),
                  development_proxy=sum(c["total_cost"] for c in training_cost),
                  bank_proxy=sum(c["total_cost"] for c in cost + flat_cost),
                  bank=training[0]["bank"], refs=[canonical_sha256(r) for r in training])
    with gzip.open(destination / "training.json.gz", "xt") as f:
        json.dump(dict(training=training, returns=comparisons, bank_costs=[cost, flat_cost]), f)
    write(destination / "freeze.json", frozen)
    arms = {"passive": Method(policy="withhold"), "ordered": Method(policy="ordered"),
            "minimax": Method(policy="minimax"), "fixed": Method(), "learned": selected,
            "prior_only": Method(mass=selected.mass), "prefix_only": Method(prefix_arity=selected.prefix_arity),
            "flat": selected, "omit": selected}
    result = {}
    costs = cost + flat_cost + training_cost
    visited = {r["scope"] for r in training}
    with gzip.open(destination / "predictions.jsonl.gz", "xt") as log:
        for batch in (8103, 8104, 8105):
            groups = {k: [] for k in arms}
            for scene in scenarios(batch):
                scope = scene.bundle(template).public_view.input_digest()
                if scope in visited:
                    raise RuntimeError("scope overlap")
                visited.add(scope)
                # Reuse identical policies rather than re-execute a duplicate ablation.
                paid = {}
                for name, method in arms.items():
                    identity = (method.digest, name == "flat", name == "omit")
                    if identity in paid:
                        row = dict(paid[identity], arm=name, reuses=paid[identity]["arm"])
                    else:
                        row = evaluate(template, flat if name == "flat" else tree, scene, method, name)
                        if row["trace"]["bank"] != frozen["bank"]:
                            raise RuntimeError("program bank differs")
                        paid[identity] = row
                        costs.append(row["row"]["cost_entry"])
                        if row["follow"]:
                            costs.append(row["follow"]["cost_entry"])
                        log.write(json.dumps(dict(row, batch=batch)) + "\n")
                    groups[name].append(row)
            result[batch] = {name: totals(rows) for name, rows in groups.items()}
            print(batch, {n: (r["completed"], r["catastrophe"], r["steps"]) for n, r in result[batch].items()},
                  flush=True)
    summary = dict(batches=result, method_digest=selected.digest,
                   arm_methods={k: asdict(v) for k, v in arms.items()},
                   ledger={k: sum(c[k] for c in costs) for k in
                           ("total_cost", "probe_cost", "llm_calls", "actual_provider_input_tokens", "cpu_sec")},
                   seconds=perf_counter() - start)
    write(destination / "result.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    main(parser.parse_args().destination)
