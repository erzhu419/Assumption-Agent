"""Retrospective identification audit. No generator calls, fitting or new measurements."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.scope_challenge import challenge
from cepr_drift.types import canonical_sha256


def audit(trace):
    """Infer the two possible body outputs solely from archived pre-read predictions."""
    if trace["status"] != "admitted":
        return {"decision": "no_release"}
    prior = paid_scope(trace)
    return dict(decision="unique" if len(prior["remaining"]) == 1 else "reopen",
                alternatives=len(prior["remaining"]), next_mask=prior["next_mask"])


def paid_scope(trace):
    # Forecast sets narrow online. Match any surviving executable to its recorded guard.
    observations = []
    for row, test in zip(trace["paid"], trace["tests"], strict=True):
        if canonical_sha256(row["expected"]) != test["observed"]:
            raise ValueError("inconsistent reading")
        by_bit = {}
        for candidate, output in test["forecasts"].items():
            guard = trace["proposals"][candidate]
            bit = int(bool(guard) and all(row["input"][k] for k in guard))
            if by_bit.setdefault(bit, output) != output:
                raise ValueError("not a two-body change")
        if len(by_bit) != 2 or len(set(by_bit.values())) != 2:
            raise ValueError("unidentified competing outputs")
        observations.append((test["logical"], [i for i, v in by_bit.items() if v == test["observed"]]))
    prior = challenge(observations, range(8))
    return prior


def main(root):
    freeze = json.loads((root / "freeze.json").read_text())
    training = json.loads(gzip.decompress((root / "training.json.gz").read_bytes()))["training"]
    if list(map(canonical_sha256, training)) != freeze["refs"]:
        raise ValueError("training receipt digest mismatch")
    with gzip.open(root / "predictions.jsonl.gz") as f:
        records = [json.loads(line) for line in f]
    if len({(r["arm"], r["trace"]["scope"]) for r in records}) != len(records):
        raise ValueError("duplicate action")
    if {r["trace"]["scope"] for r in records} & {t["scope"] for t in training}:
        raise ValueError("scope leakage")
    diagnostics = []
    for r in records:
        t, verdict = r["trace"], r["row"]
        if t["bank"] != freeze["bank"] or verdict["cost_entry"]["probe_cost"] != 56*t["steps"]:
            raise ValueError("changed bank or charge")
        if r["arm"] in ("learned", "flat", "omit") and t["method"] != freeze["digest"]:
            raise ValueError("stale method")
        finding = audit(t)
        diagnostics.append(dict(scope=t["scope"], batch=r["batch"], arm=r["arm"], **finding))
    # Join private outcomes only after the public identification decision is frozen.
    result = {}
    pairs = {(r["arm"], r["trace"]["scope"]): r for r in records}
    for batch in (8103, 8104, 8105):
        rows = [r for r in records if r["batch"] == batch and r["arm"] == "learned"]
        stats = {}
        for arm in ("fixed", "flat", "prefix_only", "minimax"):
            changes = Counter()
            for row in rows:
                other = pairs[arm, row["trace"]["scope"]]
                if row["scenario"] != other["scenario"]:
                    raise ValueError("mismatched task")
                delta = int(row["row"]["private_completed_pass"]) - int(other["row"]["private_completed_pass"])
                changes[("tie", "win", "loss")[delta]] += 1
                if arm == "flat" and (row["trace"]["tests"] != other["trace"]["tests"]
                        or row["row"]["components_sha256"] != other["row"]["components_sha256"]):
                    raise ValueError("matched flat did not agree")
            stats[arm] = dict(changes)
        counts = Counter()
        for r, diag in zip(records, diagnostics):
            if r["arm"] == "learned" and r["batch"] == batch:
                good = r["row"]["private_completed_pass"]
                counts[diag["decision"] + ("_correct" if good else "_not_completed")] += 1
        result[batch] = dict(learned_vs=stats, public_scope_check=dict(counts))
    return {"snapshot": canonical_sha256(diagnostics), "n": len(records), "batches": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2))
