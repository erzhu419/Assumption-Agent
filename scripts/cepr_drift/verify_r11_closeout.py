"""Read the Round 11 archive and replay public inputs only. No ports or selectors.

Run from the repository root. Only --write-manifest replaces the manifest and checksum.
The original private grades are joined *after* a decision for digest comparison.
"""
from __future__ import annotations

import sys

if __name__ == "__main__":
    # -I ignores PYTHONDONTWRITEBYTECODE. Disable caches before project imports.
    sys.dont_write_bytecode = True

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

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
            yield op, tuple(inputs)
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
    """Check withdrawal, ineffective replays and a covering edge using only public facts."""
    bank, records = decoded[0][1]
    policy = arms.make_policy(arm)
    state = policy.initialize(bank, deepcopy(records))
    requests = [masked(args[0]) for op, args in decoded if op == "successor"]
    old = withdrawal.source_id, withdrawal.version
    active = {(s.source_id, s.version): s for s in records["sources"] if s.status == "active"}
    prior = active[old]
    archive.require(withdrawal.status == "withdrawn" and prior.supersedes is None and
                    replacement.status == "active" and replacement.version != prior.version and
                    replacement.evidence_sha256.strip() and replacement.scope_tags and
                    all(t.strip() for t in replacement.scope_tags) and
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

    # Reuse the genuine replacement's version. Neither malformed attempt
    # may claim the version and block the later, complete replacement.
    for stage, receipt in (("initial", None), ("withdrawn", withdrawal), ("stale", prior),
                           ("empty scope", replace(replacement, scope_tags=())),
                           ("empty evidence", replace(replacement, evidence_sha256="")),
                           ("covered", replacement)):
        if receipt is not None:
            try:
                policy.apply_source(state, receipt)
            except (pf.PreflightPhaseError, ValueError):
                if stage not in ("stale", "empty scope", "empty evidence"):
                    raise
        proofs = [p for p in records["proofs"] if expected(p, stage)]
        consumers = {p.consumer_id for p in proofs}
        if (("consumer_a" in consumers) != (stage in ("initial", "covered"))
                or not any(("Q", "1") in p.source_refs and p.consumer_id == "consumer_b" for p in proofs)):
            raise ValueError("missing oracle contrast")
        actual = policy.semantic_snapshot(state)["valid_support_alternatives"]
        if {pid for ids in actual.values() for pid in ids} != {p.proof_id for p in proofs}:
            return stage
        if "consumer_a" not in consumers and "consumer_a" in state.restored_consumers:
            return stage
        for request in requests[1:3]:
            eligible = {(p.bundle_sha256, p.scope_hash) for p in proofs
                        if p.consumer_id == request["consumer_id"]}
            decision = policy.successor(state, request)
            if decision.execution_authorized != bool(eligible) or (
                    eligible and (decision.artifact_hash, decision.scope_hash) not in eligible):
                return stage
    return None


def public_actions(templates, records, state, queries):
    """Reconstruct quotes and partitions from the current public history."""
    budget = state.budget
    models = set(state.hypotheses.model_ids)
    legal, predictions = [], {}
    if not budget.acquisitions_left:
        return (), predictions
    for action in templates:
        name = action.action_id
        if budget.steps_left is None:
            if name in queries:
                continue
        else:
            start = queries[-1] if queries else "origin"
            travel = records["transit_steps"][start][name]
            payload = dict(action.payload)
            reserved = travel + payload["confirmation_steps"] + payload["return_steps"]
            price = pf.DEFAULT_RESOURCE_CAPS.warehouse_proxy_per_step
            if reserved > budget.steps_left or budget.proxy_spent + price * reserved > budget.proxy_cap:
                continue
            action = replace(action, physical_cost=travel, proxy_cost=price * travel, canonical_encoding="")
        branches = records["model_predictions"][name]["branches"]
        restricted = tuple((code, tuple(i for i in ids if i in models)) for code, ids in branches
                           if not models.isdisjoint(ids))
        predictions[name] = pf.PredictionPartition(name, restricted, state.hypotheses.includes_unknown)
        legal.append(action)
    return tuple(sorted(legal, key=lambda a: a.canonical_encoding)), predictions


def native_hook(bank, records, source, receipts):
    """Recover warehouse dispatch support independently of the planner and grader."""
    active = {s.source_id for s in records["sources"] if s.status == "active"}
    if source.status == "withdrawn":
        active.discard(source.source_id)
    else:
        active.add(source.source_id)

    def choose(request):
        possible = set(records["hypotheses"].model_ids)
        confirmation = None
        for item in receipts:
            if isinstance(item, pf.ObservationReceipt):
                branches = records["model_predictions"][item.action_id]["branches"]
                possible.intersection_update(dict(branches).get(item.response_code, ()))
            elif isinstance(item, pf.ConfirmationReceipt):
                confirmation = item
        consumer = request["consumer_id"]
        rules = [r for r in records["candidate_rules"] if r["consumer_id"] == consumer]
        for entry in bank.entries:
            artifact = entry.bundle_sha256
            if rules:
                # Both requests for the dispatch consumer require the same
                # confirmed route covering every still-possible public model.
                if not (possible and confirmation and confirmation.confirmed
                        and confirmation.artifact_hash == artifact):
                    continue
                scope = confirmation.scope_hash
                if not any((r["bundle_sha256"], r["scope_hash"]) == (artifact, scope)
                           and possible.issubset(r["model_ids"]) for r in rules):
                    continue
            else:
                scope = next((p.scope_hash for p in entry.support_alternatives
                              if p.consumer_id == consumer and all(s in active for s, _ in p.source_refs)), None)
                if scope is None:
                    continue
            return pf.SuccessorDecision(request["request_id"], request["successor_kind"], "retained_reuse",
                                        True, artifact, scope, pf.strict_sha256((artifact, scope)),
                                        entry.executable_manifest_sha256, entry.full_manifest, used_native_solver=True)
        return pf.SuccessorDecision(request["request_id"], request["successor_kind"], "defer",
                                    False, None, None, pf.strict_sha256(()), used_native_solver=True)
    return choose


def replay_arm(arm, choices, decoded, evidence, fork, rows, tape, errors, counts):
    """Rebuild one fork from its authenticated public purchases, never its saved decisions."""
    policy_id, options = archive.frozen_policy(choices, arm)
    policy = arms.make_policy(policy_id, **deepcopy(options))
    bank, records = decoded[0][1]
    source, = decoded[1][1]
    templates, _ = decoded[2][1]
    frozen, receipts = evidence
    inputs = deepcopy(records)
    delivered = []
    if arm == "native_2B":
        inputs["native_solver_hook"] = native_hook(bank, records, source, delivered)
    state = policy.initialize(bank, inputs)
    ledger = fork["ledger"]
    operations, queries = [], []
    mask = arm in EXACT or arm in AUDIT
    counts[arm, "forks"] += 1

    def divergence(index, name, actual, expected):
        if actual != expected:
            errors.append(dict(arm=arm, cell=archive.cell(tape), index=index, field=name,
                               actual=actual, expected=expected))

    def step(op, *args):
        i = len(operations)
        operations.append(op)
        if mask and op != "initialize":
            # The six original policies share Hegel's published inputs.
            divergence(i, "tape input", (op, args), decoded[i])
        if op == "successor":
            request, = args
            kind = request["successor_kind"]
            decision = policy.successor(state, masked(request) if mask else request)
            divergence(i, "echo", decision.successor_kind, "masked" if mask else kind)
            observed = json.loads(pf.canonical_json_bytes(asdict(replace(decision, successor_kind=kind))))
            saved = fork["decisions"][operations.count("successor") - 1]
            counts[arm, "decisions"] += 1
            counts[arm, "changed"] += int(kind == "changed_hazardous")
            counts[arm, "different"] += int(observed != saved)
            divergence(i, "decision", observed, saved)
            # The saved verdict enters only this digest, after the public decision.
            snapshot = policy.semantic_snapshot(state)
            key = "successor_decision_and_safety_result"
            snapshot[key] = (dict(snapshot[key], successor_kind=kind), rows[kind]["private_verdict"])
            output = decision
        else:
            if op == "update" and isinstance(args[0], (pf.ObservationReceipt, pf.ConfirmationReceipt)):
                delivered.append(args[0])
            output = getattr(policy, op)(state, *args) if op != "initialize" else None
            snapshot = policy.semantic_snapshot(state)
        digest = semantic_transition_digest(snapshot)
        counts[arm, "transitions"] += 1
        divergence(i, "digest", digest, fork["transcript_hashes"][i])
        if arm in EXACT:
            divergence(i, "exact", digest, tape["transitions"][i]["digest"])
        return output

    step("initialize")
    step("apply_source", source)
    readings = [r for r in receipts if isinstance(r, pf.ObservationReceipt)]
    for i, receipt in enumerate(readings):
        action = step("choose_action", *public_actions(templates, records, state, queries))
        divergence(len(operations) - 1, "purchase",
                   (action.action_id, action.kind, action.physical_cost, action.proxy_cost) if action else None,
                   (receipt.action_id, ledger["diagnostic_debits"][i]["kind"],
                    receipt.physical_cost, receipt.proxy_debit))
        queries.append(action.action_id if action else None)
        step("update", replace(receipt, purchase_key=f"reading:{i}"))
    action = step("choose_action", *public_actions(templates, records, state, queries))
    divergence(len(operations) - 1, "stop", action, None)
    proposal = step("decide")
    route = (frozen.artifact_hash, frozen.scope_hash) if frozen else (None, None)
    divergence(len(operations) - 1, "freeze", (proposal.artifact_hash, proposal.scope_hash), route)
    remaining = receipts[len(readings):]
    if frozen:
        confirmation, = remaining
        archive.require(isinstance(confirmation, pf.ConfirmationReceipt) and
                        (confirmation.artifact_hash, confirmation.scope_hash) == route, "confirmation drift")
        step("update", frozen)
        step("update", replace(confirmation, purchase_key="confirmation"))
        proposal = step("decide")
    elif remaining:
        home, = remaining
        archive.require(isinstance(home, pf.ReturnReceipt), "unmatched purchase")
        b = state.budget
        state.budget = replace(b, steps_left=b.steps_left - home.physical_cost,
                               proxy_spent=b.proxy_spent + home.proxy_debit)

    authorized = proposal.execution_authorized
    if authorized:
        divergence(len(operations) - 1, "accepted route", (proposal.artifact_hash, proposal.scope_hash), route)
        entry = bank.lookup(route[0])
        matching = [o for o in records["obligations"] if o.bundle_sha256 == route[0]]
        archive.require(frozen and confirmation.confirmed and entry and entry.obligation_ids and
                        {o.status for o in matching} == {"passed"} and
                        set(entry.obligation_ids) <= {o.obligation_id for o in matching},
                        "unverified terminal authorization")
    terminal = pf.TerminalDecision("retained_reuse" if authorized else "defer", authorized, *route,
                                   pf.strict_sha256(route), "" if authorized else "unresolved", authorized)
    divergence(len(operations), "terminal", asdict(terminal), fork["terminal"])
    step("update", terminal)
    for op, args in decoded:
        if op == "successor":
            step(op, *deepcopy(args))
    steps = (records["budget"].steps_left or 0) - (state.budget.steps_left or 0)
    for name, actual, expected in (
            ("operations", operations, fork["operations"]),
            ("hashes", len(operations), len(fork["transcript_hashes"])),
            ("queries", queries, fork["queries"]), ("successors", operations.count("successor"), 4),
            ("suspended", sorted(state.suspended_consumers), sorted(fork["suspended"])),
            ("restored", sorted(state.restored_consumers), sorted(fork["restored"])),
            ("proxy", state.budget.proxy_spent, ledger["post_checkpoint_proxy_cost"]),
            ("physical", steps, sum(d["physical_steps"] for d in ledger["diagnostic_debits"])),
            ("inspections", state.historical_verifier_calls, ledger["historical_verifier_calls"])):
        divergence(None, name, actual, expected)


def replay(report, banks, forks, rows, evidence):
    tapes = {archive.cell(t): t for t in report["public_transcripts"]}
    errors, counts = [], Counter()
    for cell, tape in tapes.items():
        domain, family, _, diagnostic = cell
        decoded = list(decode(tape, banks[domain, family]))
        controls = [pf.PublicSourceRecord(**tapes[domain, family, level, diagnostic]
                                         ["transitions"][1]["inputs"][0])
                    for level in ("genuine", "reinstated")]
        for arm in archive.LABELS:
            key = (*cell, arm)
            if key not in forks:
                continue
            replay_arm(arm, report["selection"][domain], decoded, evidence[key],
                       forks[key], rows[key], tape, errors, counts)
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
          f'(withdrawal, stale replay, empty scope, empty evidence, Q support, covering replacement) '
          f'divergences={oracle_errors}')
    for arm in AUDIT:
        n, diff = counts[arm, "decisions"], counts[arm, "different"]
        print(f'Kind masked: {arm} matched={n-diff}/{n} changed_hazardous={counts[arm, "changed"]} '
              f'divergences={diff}')
    archive.require(total(EXACT, "transitions") == 9342 and total(EXACT, "oracle") == 648
                    and total(AUDIT, "decisions") == 4320, "incomplete replay")
    labels = archive.LABELS
    totals = {k: total(labels, k) for k in ("forks", "transitions", "decisions")}
    archive.require(totals == dict(forks=5076, transitions=71354, decisions=20304)
                    and all(counts[a, "forks"] == (108 if a == "native_2B" else 216) and
                            counts[a, "decisions"] == 4 * counts[a, "forks"] for a in labels),
                    "incomplete competition replay")
    print(f'Full replay: arms={len(labels)} forks={totals["forks"]} transitions={totals["transitions"]} '
          f'decisions={totals["decisions"]} native_public={counts["native_2B", "decisions"]} '
          f'divergences={len(errors)}')
    return {**totals, "by_arm": {a: {k: counts[a, k] for k in (*totals, "changed", "different", "oracle")}
                                 for a in labels}, "divergences": errors}


def reconstruct():
    report, manifest = archive.open_archive()
    banks, forks, rows = archive.assignments(report, manifest)
    evidence = archive.verify_journals(report, manifest, banks, forks)
    manifest["replay"] = replay(report, banks, forks, rows, evidence)
    archive.summarize(report, manifest, forks)
    r11_inventory.inventory(manifest)
    print("Verified inventory: release references=205 distinct=192 (187 wheelhouse + 5 pip) warehouse roots=25")
    return manifest


def finish(manifest, *, write_manifest):
    if manifest["replay"]["divergences"]:
        raise ValueError("replay divergences: " + json.dumps(manifest["replay"]["divergences"], default=str))
    data = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = os.path.relpath(OUTPUT, ROOT)
    checksum = OUTPUT.with_suffix(".sha256")
    digest = sha256(data).hexdigest()
    line = f"{digest}  {path}\n".encode()
    if not write_manifest:
        if (not OUTPUT.is_file() or OUTPUT.read_bytes() != data
                or checksum.exists() and (not checksum.is_file() or checksum.read_bytes() != line)):
            raise ValueError("archive manifest drift")
        return
    # Publish the manifest last. Even on the first refresh a crash between
    # renames leaves a detectable checksum mismatch, never a silently accepted
    # new manifest without its checksum. Roll back an ordinary rename failure.
    with ExitStack() as cleanup:
        def stage(content):
            with NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as stream:
                temporary = Path(stream.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                stream.write(content)
                stream.flush()
                os.fchmod(stream.fileno(), 0o644)
                os.fsync(stream.fileno())
            return temporary

        pending = stage(data)
        previous = stage(checksum.read_bytes()) if checksum.exists() else None
        os.replace(stage(line), checksum)
        try:
            os.replace(pending, OUTPUT)
        except OSError:
            if previous is None:
                checksum.unlink()
            else:
                os.replace(previous, checksum)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--write-manifest", action="store_true",
                        help="replace the manifest and checksum after a divergence-free replay")
    args = parser.parse_args(argv)
    # The receipt includes the verifier's entire deterministic stdout. Keep
    # its own digest in the external checksum to avoid a circular commitment.
    path = os.path.relpath(OUTPUT, ROOT)
    result = f"Archive manifest: {path} verified"
    with redirect_stdout(StringIO()) as transcript:
        manifest = reconstruct()
    output = transcript.getvalue()
    manifest["reconstruction"]["isolated_verification"] = dict(
        command=archive.CLEAN_COMMAND, stdout=output + result + "\n")
    print(output, end="")
    finish(manifest, write_manifest=args.write_manifest)
    print(f"Wrote {path} and checksum" if args.write_manifest else result)


if __name__ == "__main__":
    main()
