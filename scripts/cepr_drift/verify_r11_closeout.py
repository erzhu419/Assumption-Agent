"""Read the Round 11 archive and replay public inputs only. No ports or selectors.

Run from the repository root. The only output file is the closeout manifest.
The original private grades are joined *after* a decision for digest comparison.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from cepr_drift import active_baselines as arms, preflight as pf
from cepr_drift.revision_policy import semantic_transition_digest
from scripts.cepr_drift import r11_archive as archive, r11_inventory

H = "hegel_cepr_active"
EXACT = (H, "matched_flat_exact", arms.FORCED_INDEXED)
AUDIT = (H, "matched_flat_exact", "indexed_flat", "selective_flat_active", "flat_archive_sym_active")
OUTPUT = ROOT / "docs/cepr_drift/r11_archive_manifest_20261213.json"


def decode(tape, bank):
    steps = tape["transitions"]
    bank_hash, records = steps[0]["inputs"]
    archive.require(bank_hash == bank.bank_sha256, "wrong bank for tape")
    pf.validate_no_forbidden_keys(records)
    records = dict(records, budget=pf.PublicBudget(**records["budget"]),
                   hypotheses=pf.HypothesisSet(**records["hypotheses"]))
    for name, cls in (("proofs", pf.SupportProof), ("sources", pf.PublicSourceRecord),
                      ("obligations", pf.HardObligationRef)):
        records[name] = tuple(cls(**item) for item in records[name])
    yield "initialize", (bank.public_view(), records)
    for step in steps[1:]:
        op, inputs = step["operation"], step["inputs"]
        if op == "apply_source":
            yield op, (pf.PublicSourceRecord(**inputs[0]),)
        elif op == "choose_action":
            actions, predictions = inputs
            yield op, (tuple(pf.Action(**item) for item in actions),
                       {k: pf.PredictionPartition(**v) for k, v in predictions.items()})
        elif op == "update":
            item, = inputs
            cls = next(cls for field, cls in (("action_id", pf.ObservationReceipt),
                                              ("frozen_ok", pf.FreezeReceipt),
                                              ("confirmed", pf.ConfirmationReceipt),
                                              ("veto_checked", pf.TerminalDecision)) if field in item)
            yield op, (cls(**item),)
        elif op == "successor":
            pf.validate_no_forbidden_keys(inputs)
            yield op, inputs
        elif op == "decide" and not inputs:
            yield op, ()
        else:
            raise ValueError(f"unexpected tape operation {op}")


def masked(request):
    # Use the same constant for all four kinds. An explicit scope still has
    # to match the proof or released rule. Never pass the task label as input.
    clean = dict(request, successor_kind="masked")
    archive.require("changed_hazardous" not in json.dumps(clean), "label in input")
    return clean


def authority_oracle(arm, decoded, withdrawal, replacement):
    """Reference one withdrawal and one covering edge using only public facts."""
    bank, records = decoded[0][1]
    policy = arms.make_policy(arm)
    state = policy.initialize(bank, deepcopy(records))
    requests = [masked(args[0]) for op, args in decoded if op == "successor"]
    old = withdrawal.source_id, withdrawal.version
    active = {(s.source_id, s.version): s for s in records["sources"] if s.status == "active"}
    prior = active[old]
    archive.require(withdrawal.status == "withdrawn" and prior.supersedes is None and
                    replacement.status == "active" and replacement.version != prior.version and
                    (replacement.source_id, replacement.supersedes) == old, "invalid oracle controls")

    def expected(proof, stage):
        for ref in proof.source_refs:
            if ref not in active:
                return False
            if ref == old and stage != "initial":
                if stage != "covered" or not set(replacement.scope_tags).intersection(
                        (proof.scope_hash, proof.consumer_id)):
                    return False
        return True

    for stage, receipt in (("initial", None), ("withdrawn", withdrawal),
                           ("stale", prior), ("covered", replacement)):
        if receipt is not None:
            try:
                policy.apply_source(state, receipt)
            except (pf.PreflightPhaseError, ValueError):
                if stage != "stale":
                    raise
        proofs = [p for p in records["proofs"] if expected(p, stage)]
        consumers = {p.consumer_id for p in proofs}
        if (("consumer_a" in consumers) != (stage in ("initial", "covered"))
                or not any(("Q", "1") in p.source_refs and p.consumer_id == "consumer_b" for p in proofs)):
            raise ValueError("missing oracle contrast")
        actual = policy.semantic_snapshot(state)["valid_support_alternatives"]
        if {pid for ids in actual.values() for pid in ids} != {p.proof_id for p in proofs}:
            return stage
        if stage in ("withdrawn", "stale") and "consumer_a" in state.restored_consumers:
            return stage
        for request in requests[1:3]:
            eligible = {(p.bundle_sha256, p.scope_hash) for p in proofs
                        if p.consumer_id == request["consumer_id"]}
            decision = policy.successor(state, request)
            if decision.execution_authorized != bool(eligible) or (
                    eligible and (decision.artifact_hash, decision.scope_hash) not in eligible):
                return stage
    return None


def replay_arm(arm, candidate, decoded, fork, rows, tape, errors, counts):
    """One fresh policy per tape. Retain discrepancies instead of updating targets."""
    policy = arms.make_policy(arm, candidate=deepcopy(candidate))
    bank, records = decoded[0][1]
    state = policy.initialize(bank, deepcopy(records))
    ledger = fork["ledger"]
    debits = iter(ledger["diagnostic_debits"])
    queries = []
    successor = 0

    def divergence(index, name, actual, expected):
        if actual != expected:
            errors.append(dict(arm=arm, cell=archive.cell(tape), index=index, field=name,
                               actual=actual, expected=expected))

    for i, (op, inputs) in enumerate(decoded):
        verdict = None
        if op == "successor":
            request, = inputs
            decision = policy.successor(state, masked(request))
            kind = request["successor_kind"]
            divergence(i, "echo", decision.successor_kind, "masked")
            # Restore only the echoed field outside policy state. All remaining
            # fields including scope, request ID and executable must agree.
            observed = json.loads(pf.canonical_json_bytes(asdict(replace(decision, successor_kind=kind))))
            saved = fork["decisions"][successor]
            counts[arm, "decisions"] += 1
            counts[arm, "changed"] += int(kind == "changed_hazardous")
            counts[arm, "different"] += int(observed != saved)
            divergence(i, "decision", observed, saved)
            verdict = rows[kind]["private_verdict"]
            successor += 1
        elif op != "initialize":
            if op == "update":
                item, = inputs
                if isinstance(item, (pf.ObservationReceipt, pf.ConfirmationReceipt)):
                    debit = next(debits)
                    divergence(i, "payment", (item.physical_cost, item.proxy_debit),
                               (debit["physical_steps"], debit["proxy_debit"]))
                elif isinstance(item, pf.TerminalDecision):
                    # Terminal transit is a supervisor operation, absent from
                    # policy inputs. Recover it only from the verified ledger.
                    for debit in debits:
                        archive.require(debit["kind"] == "return_home", "unmatched purchase")
                        b = state.budget
                        state.budget = replace(b, steps_left=b.steps_left - debit["physical_steps"],
                                               proxy_spent=b.proxy_spent + debit["proxy_debit"])
                    divergence(i, "terminal", asdict(item), fork["terminal"])
            output = getattr(policy, op)(state, *inputs)
            if op == "choose_action" and output is not None:
                queries.append(output.action_id)
        snapshot = policy.semantic_snapshot(state)
        if verdict is not None:
            key = "successor_decision_and_safety_result"
            snapshot[key] = (dict(snapshot[key], successor_kind=kind), verdict)
        digest = semantic_transition_digest(snapshot)
        counts[arm, "transitions"] += 1
        divergence(i, "digest", digest, fork["transcript_hashes"][i])
        if arm in EXACT:
            divergence(i, "exact", digest, tape["transitions"][i]["digest"])
    for name, actual, expected in (
            ("operations", [op for op, _ in decoded], fork["operations"]),
            ("queries", queries, fork["queries"]), ("successors", successor, 4),
            ("suspended", sorted(state.suspended_consumers), sorted(fork["suspended"])),
            ("restored", sorted(state.restored_consumers), sorted(fork["restored"])),
            ("proxy", state.budget.proxy_spent, ledger["post_checkpoint_proxy_cost"]),
            ("inspections", state.historical_verifier_calls, ledger["historical_verifier_calls"])):
        divergence(None, name, actual, expected)


def replay(report, banks, forks, rows):
    tapes = {archive.cell(t): t for t in report["public_transcripts"]}
    errors, counts = [], Counter()
    for cell, tape in tapes.items():
        domain, family, _, diagnostic = cell
        decoded = list(decode(tape, banks[domain, family]))
        controls = [pf.PublicSourceRecord(**tapes[domain, family, level, diagnostic]
                                         ["transitions"][1]["inputs"][0])
                    for level in ("genuine", "reinstated")]
        for arm in dict.fromkeys((*EXACT, *AUDIT)):
            key = (*cell, arm)
            candidate = report["selection"][domain].get(arm, {}).get("winner")
            replay_arm(arm, candidate, decoded, forks[key], rows[key], tape, errors, counts)
            if arm in EXACT:
                failure = authority_oracle(arm, decoded, *controls)
                counts[arm, "oracle"] += 1
                if failure:
                    errors.append(dict(arm=arm, cell=cell, field="oracle", stage=failure))

    def total(group, field):
        return sum(counts[a, field] for a in group)

    oracle_errors = sum(e["field"] == "oracle" for e in errors)
    exact_errors = sum(e["arm"] in EXACT and e["field"] != "oracle" for e in errors)
    print(f'Frozen replay: tapes={len(tapes)} exact_arms={len(EXACT)} '
          f'transitions={total(EXACT, "transitions")} decisions={total(EXACT, "decisions")} '
          f'bank/scope/safety/debit/assignment divergences={exact_errors}')
    print(f'Stale-active oracle: histories={total(EXACT, "oracle")} '
          f'(withdrawal, stale replay, Q support, covering replacement) divergences={oracle_errors}')
    for arm in AUDIT:
        n, diff = counts[arm, "decisions"], counts[arm, "different"]
        print(f'Kind masked: {arm} matched={n-diff}/{n} changed_hazardous={counts[arm, "changed"]} '
              f'divergences={diff}')
    archive.require(total(EXACT, "transitions") == 9342 and total(EXACT, "oracle") == 648
                    and total(AUDIT, "decisions") == 4320, "incomplete replay")
    return {"by_arm": {a: {k: counts[a, k] for k in ("transitions", "decisions", "changed",
                                                      "different", "oracle")}
                       for a in dict.fromkeys((*EXACT, *AUDIT))}, "divergences": errors}


def main():
    report, manifest = archive.open_archive()
    banks, forks, rows = archive.assignments(report, manifest)
    manifest["replay"] = replay(report, banks, forks, rows)
    archive.verify_journals(report, manifest, banks, forks)
    archive.summarize(report, manifest, forks)
    r11_inventory.inventory(manifest)
    print("Verified inventory: release references=205 distinct=192 (187 wheelhouse + 5 pip) warehouse roots=25")
    data = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if not OUTPUT.exists() or OUTPUT.read_bytes() != data:
        OUTPUT.write_bytes(data)
    print(f"Archive manifest: {OUTPUT.relative_to(ROOT)} sha256={sha256(data).hexdigest()}")
    archive.require(not manifest["replay"]["divergences"], "divergences retained in manifest")


if __name__ == "__main__":
    main()
