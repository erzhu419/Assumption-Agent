"""Requalify the verifier, replay the worlds and execute the frozen M0 design."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from time import perf_counter_ns

from ..adapters import PairedExecution, arena_a, arena_b, lean435_verifier
from ..controls.flat_exact import (
    compare_canonical_parity, flat_select_action, flat_update_policy, run_parity_fault_injections,
)
from ..core.betting import TestAllocationRegistry
from ..core.engine import WORK_UNITS, certified_map
from ..core.schema import (
    EPISODE_BUDGET_CAP, ActionTuple, CheckedLink, CoreState, Decision, Episode, EvidenceStatus as S, ObservationRecord,
    canonical_json, canonical_semantic_hash as digest, semantic,
)
from ..diagnostics import suite
from ..policy.policies import POLICIES, select_action
from ..policy.updater import combine_episode_multisets, update_policy
from ..worlds.finite_worlds import REGISTERED, exhaustive_audit
from .attestation import revision_binding, sign_decision, verify_decision_sheet
from .reconciliation import audit_compilations, audit_maps, audit_predictions
from .render_handoff import HANDOFF, d2_summary, render_handoff

PRIORS = ("Valid", "Scope", "Corrupt", "None")
STREAMS = ("A1", "A2", "B1", "B2")
VIEWS = (1, 0)
ARMS = ("rec", "open")
CHECKPOINTS = ("P000", "pi1_z1", "pi1_z0",
               "pi2_z1_rec", "pi2_z1_open", "pi2_z0_rec", "pi2_z0_open")
SHEET = "m0_decision_sheet.json"
PARALLEL_EPISODES = 4
PREDICTION_COUNTS = ("prediction_rows_reconciled", "probe_commitments_reconciled",
                     "terminal_commitments_reconciled", "fits_reconciled", "returns_reconciled")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Run:
    stream: str
    prior: str
    block: str
    arm: str
    policy: str
    episode: Episode
    state: CoreState
    outcomes: dict
    acquisitions: list
    refusals: list
    resources: dict
    parity: dict

    @property
    def key(self):
        return "/".join((self.stream, self.prior, self.block, self.arm))


def _prior_verification(state, x):
    """Bind each checked feature to a live map in the prefix before the choice."""
    link = x.checked_neg_link
    if link is None:
        return None
    _require(isinstance(link, CheckedLink) and link.cached and link.live
             and link.target_claim == x.claim_id and x.unverified_neg_proposal is None,
             "invalid checked negative feature")
    action = ActionTuple("REUSE_WITNESS", link.target_claim, link.witness_id, link.map_receipt)
    instance = certified_map(state, action)
    _require(instance and instance.status == S.T_MINUS_C0, "missing live negative map")
    for index, event in enumerate(state.audit):
        if event.verdict != S.T_MINUS_C0 or event.action.op != "REUSE_WITNESS" or event.charged != 2:
            continue
        r = event.observation.receipt
        if (r in state.certified_maps and r.verified and r.receipt_id == link.map_receipt
                and r.witness_id == link.witness_id and link.target_claim in r.map_targets
                and event.evidence_id in dict(instance.dependencies)):
            return index
    raise ValueError("checked link has no prior verified receipt")


def _execute(stream, name, prior, block, arm, policy, *, allocation=None):
    started = perf_counter_ns()
    client = stream.episode(block, prior)
    pair = PairedExecution(replace(client.initial_state, allocation=allocation))
    # No checkpoint, policy, or intervention label enters the exogenous tape.
    tape = digest((pair.state.contexts, block))
    decisions, costs = [], []
    formal = name.startswith("B")
    compilations = 0
    remaining = EPISODE_BUDGET_CAP
    while not pair.state.terminal:
        state = pair.state
        x = client.features(state)
        _require(x.budget == remaining == state.budget.remaining, "stale budget")
        verified_at = _prior_verification(state, x)
        action = select_action(policy, x)
        compare_canonical_parity(action, flat_select_action(policy, x))
        decisions.append(Decision(x, action))
        cached = certified_map(state, action)
        proposal = x.unverified_neg_proposal
        if proposal:
            _require(not cached and action == ActionTuple("REUSE_WITNESS", proposal.target_claim,
                                                         proposal.witness_id, proposal.map_id),
                     "new map did not receive a separate check")
        reserve = 1 if cached else WORK_UNITS[action.op]
        denied = reserve > remaining
        debit = 0 if denied else reserve
        remaining -= debit
        start = perf_counter_ns()
        obs = ObservationRecord() if denied else client.respond(state, action)
        elapsed = perf_counter_ns() - start
        token = digest((tape, len(state.audit), action))
        event = pair.commit(action, obs, token)
        _require(event.charged == debit and (event.verdict == "BUDGET_EXHAUSTED") == denied,
                 "reservation and debit disagree")
        if event.verdict == "TRANSPORT_REFUSED":
            _require(proposal and verified_at is None and debit == 2, "refusal outside an unverified proposal")
        if action.op == "REUSE_WITNESS":
            _require((proposal and debit == 2) or
                     (verified_at is not None and debit == 1 and event.verdict == S.T_MINUS_C0),
                     "unverified or unsuccessful cached reuse")
        _require(event.verdict not in ("HALT_INCONSISTENCY", "PROMOTION_DENIED",
                                       "PROBE_REFUSED", "ALREADY_OFFERED", "ALREADY_EXTENDED"),
                 f"invalid native transition {event.verdict}")
        count = sum(v["compilations"] for v in client.checker.usage.values()) if formal else 0
        costs.append(dict(reserved=debit, charged=event.charged, elapsed_ns=elapsed, map_verified_at=verified_at,
                          compilations=count - compilations))
        compilations = count
    state = pair.state
    _require(state.audit[0].action.op == "OFFER_PRIOR" and state.audit[0].charged == 1,
             "missing equal-cost offer")
    _require((state.audit[0].action.claim_id == "NULL_PRIOR") == (prior == "None"),
             "wrong null intervention")
    # A return becomes available only after the episode closes.
    start = perf_counter_ns()
    reward, outcome = client.finish(state)
    scoring_ns = perf_counter_ns() - start
    episode = Episode(tuple(decisions), reward, stream.baseline, tag=digest(state.audit))
    usage = outcome.pop("resources", {})
    audit_counts = dict.fromkeys(PREDICTION_COUNTS, 0)
    charged_checks = 0
    if not formal:
        audit_predictions(stream.groups[block], stream.manifest["group_keys"], outcome, state.audit,
                          reward=episode.reward, counts=audit_counts)
        audit_maps(outcome["map_checks"], state.audit)
        counts = stream.manifest["splits"][block]
        _require(audit_counts["prediction_rows_reconciled"] == counts["core"] + counts["challenge"]
                 and audit_counts["probe_commitments_reconciled"] + audit_counts["terminal_commitments_reconciled"]
                 == counts["groups"], "unserved prediction")
        _require(not any(e.status == S.S_MINUS_STAT or
                         (name == "A2" and e.status == S.T_MINUS_C0) for e in state.evidence),
                 "archive evidence firewall violation")
    else:
        charged_checks = audit_compilations(outcome["checks"], usage, state.audit, costs)
        _require(len(outcome["clients"]) == (4 if block in ("D1", "D2") else 2), "missing client")
        _require(usage and all(0 < u["calls"] <= 200 and 0 < u["seconds"] <= 5
                               for u in usage.values()), "checker cap violation")
        for item in outcome["checks"]:
            check = item["check"]
            if check["passed"]:
                _require(check["challenge_checked"] and len(check["axiom_lines"]) == 2
                         and set(check["axioms"]) <= lean435_verifier.ALLOWED_TRUST_AXIOMS
                         and check["dependency_count"] > 0 and not check["forbidden_hits"],
                         "incomplete kernel receipt")
            else:
                _require(check["verdict"] == "OBS_RAW", "failed check promoted to evidence")
    resources = dict(steps=costs, units=state.budget.spent, checker=usage,
                     **audit_counts, charged_checks=charged_checks,
                     compilations=compilations, bundled_compilations=compilations - charged_checks,
                     scoring_ns=scoring_ns, elapsed_ns=perf_counter_ns() - started)
    parity = dict(steps=len(decisions), core=digest(state), flat=digest(pair.flat.snapshot()))
    return Run(name, prior, block, arm, policy, episode, state, outcome, client.acquisitions,
               client.refusals, resources, parity)


def _closure_checks(streams, runs):
    """Exercise the negative controls separately from the scored histories."""
    checks = suite.allocation_checks()
    run = next(r for r in runs.values() if r.stream.startswith("A"))
    stream = streams[run.stream]
    groups = stream.groups[run.block]
    copied = deepcopy(run.outcomes)
    key = next(iter(groups))
    first = copied["predictions"][key]
    first["values"] = (42.0,) * len(first["values"])
    try:
        audit_predictions(groups, stream.manifest["group_keys"], copied, run.state.audit,
                          reward=run.episode.reward)
    except ValueError as exc:
        if "prediction values" not in str(exc):
            raise
        checks["T2-02"] = dict(passed=True, tampered_vector_rejected=True, run=run.key,
                               group=key, replacement=first["values"][0], reason=str(exc))
    else:
        raise ValueError("T2-02 accepted a tampered prediction vector")
    return checks


def _batch(streams, jobs, allocation):
    """One worker per episode. No shared observations or proof state between jobs."""
    def run(job):
        return _execute(streams[job[0]], *job, allocation=allocation)

    if jobs[0][0].startswith("A"):
        return list(map(run, jobs))
    with ThreadPoolExecutor(max_workers=PARALLEL_EPISODES) as pool:
        return list(pool.map(run, jobs))


def _train(arena, launch):
    """Pool both streams and all interventions. Keep every occurrence in D1 ∪ D2."""
    scores = {}
    checkpoints = {"P000": "P000"}

    def update(label, incumbent, pool, z):
        result = update_policy(incumbent, pool, z)
        ref = flat_update_policy(incumbent, pool, z)
        compare_canonical_parity(result, ref)
        scores[label] = dict(incumbent=incumbent, z=z, episodes=len(pool), result=result,
                             core=digest(result), flat=digest(ref))
        checkpoints[label] = result.winner

    trajectories = [(name, p) for name, p in product(STREAMS, PRIORS) if name.startswith(arena)]
    first = [r.episode for r in launch([(s, p, "D1", "shared", "P000") for s, p in trajectories])]
    for z in VIEWS:
        update(f"pi1_z{z}", "P000", first, z)
    # The shared allocation authority survives every block. Each episode
    # starts with the same frozen background, an empty cache and full cap.
    forks = {"open": "P000", **{f"rec_z{z}": checkpoints[f"pi1_z{z}"] for z in VIEWS}}
    second = launch([(s, p, "D2", arm, pid) for s, p in trajectories for arm, pid in forks.items()])
    for z in VIEWS:
        learned = checkpoints[f"pi1_z{z}"]
        for arm, tag in (("rec", f"rec_z{z}"), ("open", "open")):
            pool = combine_episode_multisets(first, [r.episode for r in second if r.arm == tag])
            update(f"pi2_z{z}_{arm}", learned, pool, z)
    return dict(checkpoints=checkpoints, updates=scores)


def _evidence(rows):
    """Ignore acquisition order, multiplicity and all bookkeeping."""
    return {canonical_json({k: row[k] for k in ("query", "context", "result", "observation")})
            for row in rows}


def _divergence(opened, recursive):
    for index, (left, right) in enumerate(zip(opened.episode.decisions, recursive.episode.decisions)):
        _require(left.features == right.features, "paired histories differ before choice")
        if left.action == right.action:
            _require(opened.state.audit[index] == recursive.state.audit[index],
                     "paired responses differ before divergence")
            continue
        a, b = _evidence(opened.acquisitions), _evidence(recursive.acquisitions)
        if a != b:
            return dict(open=opened.key, recursive=recursive.key, decision=index,
                        open_action=left.action, recursive_action=right.action,
                        open_only=[json.loads(k) for k in sorted(a - b)],
                        recursive_only=[json.loads(k) for k in sorted(b - a)])
        break
    return None


def _native_checks(runs, training):
    # Use only actual training blocks. Neither diagnostics nor Eval can rescue a gate.
    exclusions, refusals, divergences = [], [], []
    for run in runs.values():
        if run.block == "Eval":
            continue
        records = {e.evidence_id: e for e in run.state.evidence}
        for event in run.state.audit:
            if event.action.op != "REUSE_WITNESS" or event.verdict != S.T_MINUS_C0:
                continue
            target = records[event.evidence_id]
            source = records[event.action.witness_id]
            r = target.receipt
            _require(source.claim_id != target.claim_id and source.status == target.status == S.T_MINUS_C0
                     and r.verified and r.translation_checked and r.entailment_checked
                     and r.neg_rechecked and r.direction == "TARGET_IMPLIES_SOURCE"
                     and (source.evidence_id, source.version) in r.dependencies,
                     "invalid native exclusion")
            exclusions.append(dict(run=run.key, source=source.claim_id, target=target.claim_id,
                                   evidence=target.evidence_id))
        recorded = [i for i, e in enumerate(run.state.audit) if e.verdict == "TRANSPORT_REFUSED"]
        index_key = "action_index" if run.stream.startswith("B") else "event_index"
        _require(recorded == [r[index_key] for r in run.refusals], "unmatched core refusal")
        for refused in run.refusals:
            denied = {e.claim_id for e in run.state.evidence if e.status == S.T_MINUS_C0}
            source, target = refused["source"], refused["target"]
            if run.stream.startswith("B"):
                source, target = digest(source), digest(target)
                _require(refused["counterexample"]["check"]["passed"],
                         "invalid map lacks an independent kernel denial")
            else:
                _require(refused["counterexample"]["value"] < 0, "nonnegative counterexample")
            event = run.state.audit[refused[index_key]]
            _require(event.action.op == "REUSE_WITNESS" and event.charged == 2
                     and records[event.action.witness_id].claim_id == source
                     and event.action.claim_id == target and event.evidence_id is None
                     and event.verdict == refused["verdict"] == "TRANSPORT_REFUSED" and refused["counterexample"]
                     and source in denied and target not in denied, "invalid refusal")
            refusals.append(dict(run=run.key, **refused))
        if run.block == "D2" and run.arm.startswith("rec"):
            opened = runs[f"{run.stream}/{run.prior}/D2/open"]
            diff = _divergence(opened, run)
            if diff:
                divergences.append(diff)

    full, masked = (training["updates"][f"pi1_z{z}"]["result"] for z in VIEWS)
    delta = {f"{a}-{b}": (full.scores[a] - full.scores[b]) - (masked.scores[a] - masked.scores[b])
             for a, b in combinations(POLICIES, 2)}
    _require(delta == full.margin_deltas == masked.margin_deltas, "margin accounting mismatch")
    # Recompute on the same histories, retaining only links with a pre-decision
    # witness in the ledger. Preserve the original weights and all proposals.
    verified_only = []
    for run in runs.values():
        if run.block == "D1":
            decisions = tuple(
                d if cost["map_verified_at"] is not None else
                replace(d, features=replace(d.features, checked_neg_link=None))
                for d, cost in zip(run.episode.decisions, run.resources["steps"], strict=True))
            verified_only.append(replace(run.episode, decisions=decisions))
    verified_delta = flat_update_policy("P000", verified_only, 1).margin_deltas
    _require(verified_delta == delta, "D1 margins depend on unverified links")
    changed = {name: pid != training["checkpoints"][name.replace("z1", "z0")]
               for name, pid in training["checkpoints"].items() if "z1" in name}
    checks = dict(cross_claim_c0=bool(exclusions), refused_invalid_transport=bool(refusals),
                  d1_pairwise_margin_changed=any(verified_delta.values()), different_d2_evidence=bool(divergences))
    # One construction per stream and source/target pair, independent of fork or witness row.
    def distinct(rows):
        return len({(runs[r["run"]].stream, r["source"], r["target"]) for r in rows})

    counts = dict(exclusions=len(exclusions), refusals=len(refusals),
                  distinct_exclusions=distinct(exclusions), distinct_refusals=distinct(refusals))
    report = dict(checks=checks, passed=all(checks.values()), **counts,
                  nonzero_margins=sum(v != 0 for v in delta.values()),
                  substantive_d2_forks=len(divergences), masking_changed_winner=changed["pi1_z1"],
                  masking_by_checkpoint=changed,
                  deployed_sensitivity="shown" if changed["pi1_z1"] else "unshown")
    training["counts"] = counts
    training["opportunities"] = dict(exclusions=exclusions, refusals=refusals,
                                     distinct_exclusions=counts["distinct_exclusions"],
                                     distinct_refusals=counts["distinct_refusals"],
                                     margin_deltas=delta, prior_verified_margin_deltas=verified_delta,
                                     divergences=divergences)
    training["d1_advantages"] = {r.key: r.episode.reward - r.episode.baseline
                                 for r in runs.values() if r.block == "D1"}
    return report


def _sensitivity(runs, streams):
    """Rescore the same D1 choices without selecting or deploying a checkpoint."""
    first = [r for r in runs.values() if r.block == "D1" and r.stream.startswith("A")]
    matched = [replace(r.episode, baseline=streams[r.stream].calibration[
        "intervention_matched"]["baselines"][r.prior]) for r in first]
    scores = {}
    for z in VIEWS:
        result = update_policy("P000", matched, z)
        compare_canonical_parity(result, flat_update_policy("P000", matched, z))
        scores[f"z{z}"] = result
    advantages = {r.key: dict(locked=r.episode.reward - r.episode.baseline,
                              matched=m.reward - m.baseline)
                  for r, m in zip(first, matched, strict=True)}
    return dict(diagnostic_only=True, used_for_updater=False, advantages=advantages,
                matched_d1_scores=scores)


def _eval_summary(runs):
    result = {}
    for stream in STREAMS:
        sample = [r for r in runs.values() if r.stream == stream and r.block == "Eval"]
        if stream.startswith("A"):
            result[stream] = dict(executions=len(sample), mean_risk=-sum(
                r.episode.reward for r in sample) / len(sample))
        else:
            clients = [c for r in sample for c in r.outcomes["clients"].values()]
            solved = sum(c["proved"] for c in clients)
            result[stream] = dict(executions=len(sample), solved=solved, total=len(clients),
                                  attempted=sum(c["attempted"] for c in clients),
                                  solve_rate=Fraction(solved, len(clients)))
    return result


def _link_counts(runs):
    occurrences = verified = refused = 0
    for run in runs.values():
        for i, (d, cost, event) in enumerate(zip(run.episode.decisions, run.resources["steps"],
                                                  run.state.audit, strict=True)):
            if d.features.checked_neg_link is None:
                continue
            occurrences += 1
            prior = cost["map_verified_at"]
            verified += prior is not None and 0 <= prior < i
            refused += event.verdict == "TRANSPORT_REFUSED"
    _require(verified == occurrences and not refused, "checked negative link provenance failure")
    return dict(occurrences=occurrences, prior_verified=verified, refused=refused,
                prior_verified_ratio=verified / occurrences if occurrences else 0.0)


def _ledger(runs):
    """Charge D1 to four training arms and the shared open D2 to both views."""
    rows, arms = {}, {}
    for key, run in runs.items():
        copies = 4 if run.block == "D1" else 2 if run.arm == "open" else 1
        rows[key] = dict(**run.resources, terminal=run.state.terminal, policy=run.policy,
                         logical_copies=copies, logical_units=copies * run.resources["units"])
    for z, arm in product(VIEWS, ARMS):
        branch = "open" if arm == "open" else f"rec_z{z}"
        blocks = ("D1/shared", f"D2/{branch}", f"Eval/pi2_z{z}_{arm}")
        keys = [f"{s}/{p}/{b}" for s, p, b in product(STREAMS, PRIORS, blocks)]
        arms[f"z{z}_{arm}"] = dict(runs=keys, units=sum(rows[k]["units"] for k in keys))
    early = [k for k, r in runs.items() if r.block == "Eval" and r.arm in CHECKPOINTS[:3]]
    physical = sum(row["units"] for row in rows.values())
    logical = sum(row["logical_units"] for row in rows.values())
    _require(logical == sum(a["units"] for a in arms.values()) + sum(rows[k]["units"] for k in early),
             "shared charges do not reconcile")
    return dict(executions=len(rows), physical_units=physical, logical_units=logical,
                checked_neg_links=_link_counts(runs),
                **{field: sum(r[field] for r in rows.values()) for field in PREDICTION_COUNTS},
                compilations=sum(r["compilations"] for r in rows.values()),
                charged_checks=sum(r["charged_checks"] for r in rows.values()),
                bundled_compilations=sum(r["bundled_compilations"] for r in rows.values()),
                logical_blocks=sum(r["logical_copies"] for r in rows.values()),
                episode_ns_sum=sum(r["elapsed_ns"] for r in rows.values()),
                checker_calls=sum(u["calls"] for r in rows.values() for u in r["checker"].values()),
                cap=EPISODE_BUDGET_CAP, final_arms=arms, initial_and_round_one_eval=early, runs=rows)


def _parity(runs, training, audit, faults):
    updates = {f"{a}/{label}": {key: record[key] for key in ("core", "flat")}
               for a, data in training.items() for label, record in data["updates"].items()}
    traces = {k: r.parity for k, r in runs.items()}
    mismatches = [k for table in (updates, traces) for k, v in table.items() if v["core"] != v["flat"]]
    return dict(worlds=audit, faults=faults, traces=traces, updates=updates, mismatches=mismatches,
                edges=[dict(world=w, child=h, query=e.query, observation=e.observation,
                            successor=digest(e.successor)) for (w, h), e in REGISTERED.items()])


def _write(out, name, value):
    path = out / name
    if name.endswith(".jsonl"):
        text = "".join(canonical_json(row) + "\n" for row in value)
    else:
        text = json.dumps(semantic(value), ensure_ascii=False, indent=2,
                          sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    raw = path.read_bytes()
    _require(raw == text.encode("utf-8"), f"output verification failed for {name}")
    return hashlib.sha256(raw).hexdigest()


def _artifacts(out, manifest, qualification, runs, ledger, training, parity, diagnostics, cases):
    events = (dict(run=k, index=i, features=d.features, event=e)
              for k, r in runs.items()
              for i, (d, e) in enumerate(zip(r.episode.decisions, r.state.audit, strict=True)))
    evidence = {k: dict(claims=r.state.claims, contexts=r.state.contexts,
                        evidence=r.state.evidence, dependencies=r.state.dependencies,
                        maps=r.state.cached_maps, refusals=r.refusals) for k, r in runs.items()}
    files = {
        "design_and_split_manifest.json": manifest,
        "trust_root_and_closure_record.json": qualification,
        "canonical_event_logs.jsonl": events,
        "certificate_and_dependency_index.json": evidence,
        "resource_ledger_176.json": ledger,
        "policy_checkpoints_and_scores.json": training,
        "replay_support_and_parity_table.json": parity,
        "diagnostics_d01_d11.json": diagnostics,
        "per_case_outcomes.json": cases,
    }
    return {name: _write(out, name, obj) for name, obj in files.items()}


def _verdict(criteria, *, require_clean_git=True):
    if not all(ok for name, ok in criteria.items() if name != "clean_revision"):
        return "HOLD"
    if criteria["clean_revision"]:
        return "M0_PASS"
    return "HOLD" if require_clean_git else "M0_DEV_DIRTY"


def _decision(qualification, diagnostics, ledger, parity, native, files, elapsed, formal_ns,
              *, closure_checks, git_tree_dirty, require_clean_git=True):
    rows = ledger["runs"]
    blocks = ("D1/shared", "D2/open", "D2/rec_z1", "D2/rec_z0", *(f"Eval/{c}" for c in CHECKPOINTS))
    expected = {f"{s}/{p}/{b}" for s, p, b in product(STREAMS, PRIORS, blocks)}
    invalid = [k for k, row in rows.items()
               if not (row["terminal"] in ("ABSTAIN_OR_STOP", "BUDGET_EXHAUSTED")
                       and 0 <= row["units"] <= EPISODE_BUDGET_CAP
                       and row["compilations"] == row["charged_checks"] and row["bundled_compilations"] == 0
                       and sum(s["charged"] for s in row["steps"]) == row["units"]
                       and all(s["charged"] == s["reserved"] for s in row["steps"]))]
    audit = parity["worlds"]
    passed = [k for k in suite.DIAGNOSTICS if diagnostics[k]["passed"] is True]
    screens = [screen for s in ("B1", "B2")
               for screen in qualification["streams"][s]["screens"].values()]
    raw_aliases = sum(len(v) for screen in screens for v in screen["raw_aliases"].values())
    alias_rejections = sum(not trial["passed"] for screen in screens
                           for trial in screen["alias_trials"].values())
    usable_aliases = sum(len(v) for screen in screens for v in screen["aliases"].values())
    criteria = dict(
        clean_revision=not git_tree_dirty,
        execution_and_costs=(rows.keys() == expected and len(rows) == ledger["executions"] == 176
                             and ledger["logical_blocks"] == 240 and not invalid),
        requalified=(qualification["passed"] is True and all(s["passed"] for s in screens)
                     and raw_aliases == alias_rejections == 13 and usable_aliases == 0
                     and qualification["native_replay"]["passed"]),
        diagnostics=tuple(passed) == suite.DIAGNOSTICS,
        closure_checks=(closure_checks.keys() == {"T2-04A", "T2-04B", "T2-02"}
                        and all(c["passed"] is True for c in closure_checks.values())
                        and all(closure_checks[k]["verdict"] == "PROMOTION_DENIED"
                                and closure_checks[k]["evidence_writes"] == 0 for k in ("T2-04A", "T2-04B"))
                        and closure_checks["T2-02"]["tampered_vector_rejected"] is True),
        prediction_reconciliation=(ledger["prediction_rows_reconciled"] == 19556
                                   and ledger["probe_commitments_reconciled"] == 221
                                   and ledger["terminal_commitments_reconciled"] == 1203
                                   and ledger["fits_reconciled"] == 205
                                   and ledger["returns_reconciled"] == 88),
        replay_and_parity=(audit.nodes == 60 and audit.edges == len(parity["edges"]) == 56
                           and not parity["mismatches"] and parity["traces"].keys() == expected
                           and len(parity["updates"]) == 12
                           and parity["faults"] == {"entailment": (True, True), "debit": (True, True)}),
        native=(ledger["checked_neg_links"]["prior_verified_ratio"] == 1.0
                and ledger["checked_neg_links"]["refused"] == 0
                and all(native[a]["passed"] and len(native[a]["checks"]) == 4
                        and all(native[a]["checks"].values()) for a in ("A", "B"))),
        artifacts=len(files) == 9 and all(files.values()),
    )
    return dict(verdict=_verdict(criteria, require_clean_git=require_clean_git), criteria=criteria,
                executions=len(rows), blocks=dict(Counter(k.split("/")[2] for k in rows)),
                physical_units=ledger["physical_units"], logical_units=ledger["logical_units"],
                checked_neg_links=ledger["checked_neg_links"],
                closure_checks=closure_checks, **{field: ledger[field] for field in PREDICTION_COUNTS},
                bundled_compilations=ledger["bundled_compilations"],
                native_compilations=ledger["compilations"], checker_requests=ledger["checker_calls"],
                header_screen=dict(raw_aliases=raw_aliases, rejected_submissions=alias_rejections,
                                   usable_aliases=usable_aliases),
                accounting_violations=invalid, diagnostics_passed=len(passed), diagnostics=passed,
                worlds=audit, flat_exact_mismatches=len(parity["mismatches"]),
                policy_updates=len(parity["updates"]), native=native, artifact_sha256=files,
                elapsed_seconds=elapsed / 1e9, arena_b_including_requalification_seconds=formal_ns / 1e9,
                llm_calls=0, spend_usd=0, scope="Exposed development fixtures, feasibility only")


def run_m0(out_dir, signing_key=None, *, require_clean_git=True):
    start = perf_counter_ns()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Invalidate a prior pass before any new check. An exception cannot leave it live.
    _write(out, SHEET, dict(verdict="HOLD", reason="incomplete run"))
    (out / HANDOFF).unlink(missing_ok=True)
    binding = revision_binding()
    _require(not require_clean_git or binding["git_tree_dirty"] is False,
             "clean Git revision required (use --allow-dirty-dev for development)")
    allocation = TestAllocationRegistry(digest(("M0", binding["protocol_sha256"], binding["code_tree_sha256"])))
    qualification = lean435_verifier.run_lean435_requalification()
    formal_ns = perf_counter_ns() - start
    _require(qualification["passed"] is True, "Lean requalification failed")
    audit = exhaustive_audit()
    faults = run_parity_fault_injections()
    streams = {s: arena_a.load_stream(s) for s in STREAMS[:2]}
    diagnostics = suite.run_diagnostics(streams=streams, qualification=qualification, audit=audit)
    _require(all(diagnostics[k]["passed"] is True for k in suite.DIAGNOSTICS), "diagnostic failure")

    before = perf_counter_ns()
    streams.update({s: arena_b.load_stream(s) for s in STREAMS[2:]})
    for cal in _batch(streams, [(s, "None", "Cal", "background", "P000") for s in STREAMS[2:]], allocation):
        stream = streams[cal.stream]
        stream.baseline = cal.episode.reward
        stream.calibration = dict(**cal.outcomes, baseline=stream.baseline,
                                  trace=cal.state.audit, resources=cal.resources, parity=cal.parity)
    formal_ns += perf_counter_ns() - before
    manifest = dict(protocol="v2.2", experiment_id=allocation.experiment_id, interventions=PRIORS, checkpoints=CHECKPOINTS,
                    stage0_protocol_path=binding["stage0_protocol_path"],
                    stage0_protocol_sha256=binding["stage0_protocol_sha256"],
                    policies=list(POLICIES), work_units=dict(WORK_UNITS), cached_reuse=1,
                    streams={k: s.manifest for k, s in streams.items()},
                    calibration={k: s.calibration for k, s in streams.items()},
                    stage_zero_scoring_eligible=False, workers_per_episode=1,
                    parallel_episodes=PARALLEL_EPISODES)
    runs = {}

    def launch(jobs):
        nonlocal formal_ns
        t = perf_counter_ns()
        batch = _batch(streams, jobs, allocation)
        if batch[0].stream.startswith("B"):
            formal_ns += perf_counter_ns() - t
        for run in batch:
            _require(run.key not in runs, "duplicate execution")
            runs[run.key] = run
        return batch

    training = {a: _train(a, launch) for a in ("A", "B")}
    native = {a: _native_checks({k: r for k, r in runs.items() if r.stream.startswith(a)}, training[a])
              for a in training}
    manifest["calibration_sensitivity"] = _sensitivity(runs, streams)
    frozen = digest(training)
    for a in training:
        launch([(name, prior, "Eval", label, training[a]["checkpoints"][label])
                for name, prior, label in product(STREAMS, PRIORS, CHECKPOINTS) if name[0] == a])
    _require(digest(training) == frozen, "checkpoint changed during Eval")
    before = perf_counter_ns()
    checks = {s: [item for r in runs.values() if r.stream == s for item in r.outcomes["checks"]]
              for s in STREAMS[2:]}
    replay = lean435_verifier.replay_native(checks)
    formal_ns += perf_counter_ns() - before
    _require(replay["passed"] and replay["distinct_accepted"] > 0, "native proof replay failed")
    qualification["native_replay"] = replay
    ledger = _ledger(runs)
    ledger["checker_requests"] = ledger["checker_calls"]
    ledger["native_compilations"] = ledger["compilations"]
    ledger["training_opportunities"] = {a: t["counts"] for a, t in training.items()}
    parity = _parity(runs, training, audit, faults)
    closure_checks = _closure_checks(streams, runs)
    cases = {k: dict(policy=r.policy, reward=r.episode.reward, baseline=r.episode.baseline,
                     terminal=r.state.terminal, acquisitions=r.acquisitions, details=r.outcomes)
             for k, r in runs.items()}
    files = _artifacts(out, manifest, qualification, runs, ledger, training, parity, diagnostics, cases)
    decision = _decision(qualification, diagnostics, ledger, parity, native, files,
                         perf_counter_ns() - start, formal_ns, git_tree_dirty=binding["git_tree_dirty"],
                         closure_checks=closure_checks, require_clean_git=require_clean_git)
    _require(binding == revision_binding(), "revision or sources changed during the run")
    decision.update(binding, eval_summary=_eval_summary(runs), d2_summary=d2_summary(cases))
    decision = sign_decision(semantic(decision), signing_key)
    try:
        _write(out, SHEET, decision)
        _require(verify_decision_sheet(out / SHEET, require_clean_git=require_clean_git),
                 "decision integrity failure")
        render_handoff(out, require_clean_git=require_clean_git)
    except Exception:
        _write(out, SHEET, dict(verdict="HOLD", reason="attestation or handoff failed"))
        (out / HANDOFF).unlink(missing_ok=True)
        raise
    return decision


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--signing-key", type=Path, help="external owner-only Ed25519 PEM")
    parser.add_argument("--allow-dirty-dev", action="store_true",
                        help="allow a dirty development run, which cannot receive M0_PASS")
    args = parser.parse_args(argv)
    sheet = run_m0(args.out_dir, args.signing_key, require_clean_git=not args.allow_dirty_dev)
    print(canonical_json(sheet))
    if sheet["verdict"] != "M0_PASS" and not (args.allow_dirty_dev and sheet["verdict"] == "M0_DEV_DIRTY"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
