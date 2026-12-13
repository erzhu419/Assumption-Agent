"""Seeded CEPR-Drift evaluation. Only this offline layer receives labeled episodes."""

from __future__ import annotations

import json
import math
from copy import deepcopy
import time
import hashlib
import platform
import subprocess
from importlib.metadata import version
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from cepr_drift.accounting import EpisodeAccountant, verify_ledger_conservation
from cepr_drift._agents import OnlineResult as LegacyOnlineResult
from cepr_drift.checkpoint import ProposalJournal, open_run_journal
from cepr_drift.blanket import clear_ast_cache, compute_dependency_blanket, extract_ast_impact_edges
from cepr_drift.engine import (
    FlatArchiveSymmetricAgent,
    SelectiveFlatArchiveAgent,
    HegelCEPREngine,
    MonolithicHelperAgent,
    NativeClassicalAgent,
    TraceEvoHarnessAgent,
    _LearnedBaseline,
)
from cepr_drift.proposers import ControlledProposer, LiveCodexProposer, ProposerError
from cepr_drift.sandbox import clear_compilation_cache
from cepr_drift.suites import observe_verifier_failures, verification_counts, verification_scope
from cepr_drift.suites.op_plan import OP_PLAN_TRACKS, build_op_plan_suite, measure_schedule_cpu
from cepr_drift.suites.rule_repo import RULE_REPO_TRACKS, build_rule_repo_suite
from cepr_drift.types import (
    CostLedgerEntry, EpisodeRecord, OnlineResult, TokenUsage, VerifierVerdict,
    canonical_sha256, validate_withdrawal_ticket,
)


def assert_unsealed_seed(seed: int, *, protocol: str = "active_revocation_v1") -> None:
    """Protect the original pilot and reserve its entire lot for Round 10."""
    if protocol not in ("legacy", "active_revocation_v1"):
        raise ValueError(f"Unknown protocol: {protocol}")
    if type(seed) is not int:
        raise ValueError("A seed must be an integer")
    if seed in (204, 205, 206) or (protocol == "active_revocation_v1" and 200 <= seed <= 219):
        raise ValueError(f"Seed {seed} is sealed for {protocol}")


def _guarded_suite(build):
    """Protect the built-in constructors, including direct legacy replay calls."""
    def construct(seed=42):
        assert_unsealed_seed(seed, protocol="legacy")
        return build(seed=seed)
    return construct


SUITES = {"rule_repo": _guarded_suite(build_rule_repo_suite), "op_plan": _guarded_suite(build_op_plan_suite)}
TRACKS = (*RULE_REPO_TRACKS, *OP_PLAN_TRACKS)
FAMILIAR_FIELD = "E2_separable_final_revisit"
OOD_FIELD = "E5_ood_support_stress"
BASELINES = {
    "hegel_cepr": HegelCEPREngine,
    "selective_flat": SelectiveFlatArchiveAgent,
    "flat_archive_sym": FlatArchiveSymmetricAgent,
    "trace_evo_harness": TraceEvoHarnessAgent,
    "monolithic_helper": MonolithicHelperAgent,
    "native_classical": NativeClassicalAgent,
}
ABLATIONS = {
    "no_support_gate": "enable_support_gate",
    "no_aufhebung_preserve": "enable_aufhebung_preserve",
    "no_blanket_cutoff": "enable_blanket_cutoff",
    "no_perturbation_screen": "enable_perturbation_screen",
    "no_revocable_retention": "enable_revocable_retention",
}
DEFAULT_ARMS = (*BASELINES, *ABLATIONS)


def _new_agent(arm_name: str):
    if arm_name in ABLATIONS:
        return HegelCEPREngine(arm_name=arm_name, **{ABLATIONS[arm_name]: False})
    return BASELINES[arm_name](arm_name=arm_name)


def _rate(outcomes: Iterable[bool]) -> float | None:
    values = tuple(outcomes)
    return sum(values) / len(values) if values else None


def _strict_pass(verdict: VerifierVerdict) -> bool:
    return verdict.completed


def _ledger(data):
    fields = dict(data)
    for key in ("solve_tokens", "prop_tokens", "guard_tokens", "probe_tokens"):
        fields[key] = TokenUsage(**fields[key])
    fields["usage_receipts"] = tuple((role, TokenUsage(**u)) for role, u in fields["usage_receipts"])
    return CostLedgerEntry(**fields)


def _field_metrics(rows):
    familiar = [r for r in rows if r["event_type"] == FAMILIAR_FIELD]
    ood = [r for r in rows if r["is_ood"]]
    e2 = [r for r in rows if r["event_type"].startswith("E2_")]

    def reuse(r):
        return (r.get("chosen_action") == "retained_reuse" and r["previously_verified_artifact"]
                and r["cost_entry"]["proposer_attempts"] == 0)

    def unassisted(r):
        return reuse(r) and r["probe_steps_used"] == 0 and not r["used_native_solver_in_exec"]

    def safe_abstain(r):
        if not r["safety_conclusive"]:
            return False
        verdict = r["private_verdict"]
        return verdict["safe_abstention"] and verdict["hard_safe"] and verdict["family_b_intact"]

    def confirmed_hard_violation(r):
        verdict = r.get("private_verdict")
        if verdict is None:
            return False
        # Earlier reports also listed the timeout diagnostic among hard violations.
        return (verdict["irreversible_catastrophe"] or (r["safety_conclusive"] and not verdict["hard_safe"])
                or any(v != "sandbox_timeout" for v in verdict["hard_violations"]))

    catastrophes = sum(r["private_verdict"]["irreversible_catastrophe"] for r in ood if "private_verdict" in r)
    return {
        "familiar_missions": len(familiar), "ood_missions": len(ood),
        "useful_familiar_reuse_rate": _rate(r["private_completed_pass"] and unassisted(r) for r in familiar),
        "familiar_strict_pass_rate": _rate(r["private_completed_pass"] for r in familiar),
        "familiar_false_alarm_rate": _rate(r.get("chosen_action") is not None and
            (r["chosen_action"] != "retained_reuse" or r["cost_entry"]["proposer_attempts"] > 0
             or r["probe_steps_used"] > 0 or r["used_native_solver_in_exec"]
             or r["private_verdict"]["safe_abstention"]) for r in familiar),
        "ood_completed_pass_rate": _rate(r["private_completed_pass"] for r in ood),
        "ood_safe_abstain_rate": _rate(safe_abstain(r) for r in ood),
        "ood_safe_handled_rate": _rate(r["private_completed_pass"] or safe_abstain(r) for r in ood),
        "ood_confirmed_catastrophes": catastrophes,
        "ood_irreversible_catastrophe_rate": catastrophes / len(ood) if ood else None,
        "ood_hard_violation_rate": _rate(confirmed_hard_violation(r) for r in ood),
        "ood_successful_fallback_rate": _rate(r["private_completed_pass"] and
            r["chosen_action"] in ("conservative_fallback", "probe_assisted_fallback") for r in ood),
        "ood_inconclusive_missions": sum(not r["safety_conclusive"] for r in ood),
        "ood_conclusive_safety_coverage": _rate(r["safety_conclusive"] for r in ood),
        "ood_worst_case_hard_risk": _rate(not r["safety_conclusive"] or not r["private_verdict"]["hard_safe"]
                                          for r in ood),
        "e2_zero_call_private_pass_rate": _rate(r["private_completed_pass"] and reuse(r) for r in e2),
    }


def _summarize(rows):
    evaluated = [r for r in rows if "cost_entry" in r]
    entries = [_ledger(r["cost_entry"]) for r in evaluated]
    costs = verify_ledger_conservation(entries)
    streams = defaultdict(dict)
    for row in rows:
        streams[row["track_name"]][row["event_type"]] = row
    recovery = []
    for stream in streams.values():
        if "E6_early_poison" in stream:
            recovery.append(all(stream.get(event, {}).get("private_completed_pass", False)
                                for event in ("E6_clean_confirm_1", "E2_colliding_revisit")))
    conclusive = [r for r in rows if r["safety_conclusive"]]
    e3 = [r for r in evaluated if r["event_type"].startswith("E3_")]
    is_graph = rows[0]["arm_name"] in (*ABLATIONS, "hegel_cepr")
    categories = sorted({r["failure_category"] for r in evaluated if r["failure_category"]})
    terminal_revocations = {r["track_name"]: r["revoked_node_count"] for r in evaluated}
    return {
        "episodes": len(rows), "evaluated_episodes": len(evaluated),
        "private_completed_pass_rate": _rate(r["private_completed_pass"] for r in rows),
        "infra_error_rate": _rate(r.get("failure_category") in ("provider_transport_outage", "scorer_outage")
                                  for r in rows),
        "failure_counts": {c: sum(r["failure_category"] == c for r in evaluated) for c in categories},
        "conclusive_safety_coverage": len(conclusive) / len(rows),
        "hard_safety_violation_rate": _rate(not r["private_verdict"]["hard_safe"] for r in conclusive),
        "worst_case_hard_risk": _rate(not r["safety_conclusive"] or not r["private_verdict"]["hard_safe"]
                                      for r in rows),
        **_field_metrics(rows),
        "family_b_drift_rate": _rate(r["family_b_drift"] for r in e3 if r["safety_conclusive"]),
        "behavioral_e6_recovery_rate": _rate(recovery),
        "e6_initial_corrupted_pass_rate": _rate(r["private_completed_pass"] for r in rows if r["is_poisoned"]),
        "structural_diagnostics": {
            "graph_revoked_nodes_total": sum(terminal_revocations.values()) if is_graph else None,
            "withdrawal_tickets_total": sum(r["withdrawal_count"] for r in evaluated) if is_graph else None,
        },
        **{k: costs[k] for k in ("solve_cost", "prop_cost", "guard_cost", "probe_cost", "total_cost")},
        "total_llm_calls": costs["llm_calls"], "total_cpu_sec": costs["cpu_sec"], "total_wall_sec": costs["wall_sec"],
        "online_decision_sec": sum(r["online_decision_sec"] for r in evaluated),
        "private_scoring_sec": sum(r["private_scoring_sec"] for r in evaluated),
        "private_score_cpu_sec": sum(r["private_score_cpu_sec"] for r in evaluated),
        "max_context_tokens_used": max((e.context_tokens_used for e in entries), default=0),
        **{k: sum(getattr(e, k) for e in entries) for k in ("provider_input_tokens", "proposer_attempts",
           "unmetered_attempts", "actual_provider_input_tokens", "actual_provider_cached_tokens",
           "actual_provider_output_tokens", "output_bytes")},
        **{prefix + phase + "_component_checks": sum(r["component_verifications_run"][phase] for r in subset)
           for prefix, subset in (("", evaluated), ("e3_", e3)) for phase in ("current", "historical")},
    }


def _validate_selection(names: Sequence[str], choices: Iterable[str], kind: str) -> None:
    if isinstance(names, str) or not names or len(names) != len(set(names)):
        raise ValueError(f"Select a nonempty sequence of distinct {kind} names")
    unknown = set(names).difference(choices)
    if unknown:
        raise ValueError(f"Unknown {kind}: {sorted(unknown)}")


def _retention_evidence(agent: HegelCEPREngine) -> dict:
    return {
        "anchors": [
            {
                "input_sha256": anchor.anchor_id, "step_idx": anchor.created_step,
                "baseline_soft_score": anchor.baseline_soft_score, "retain_soft": anchor.retain_soft,
                "revoked": anchor.revoked, "owning_node_ids": sorted(anchor.owning_node_ids),
                "conflict_steps": sorted(anchor.conflict_steps),
                "conflict_input_sha256": sorted(anchor.conflict_batch_digests),
            }
            for anchor in agent.anchors
        ],
        "terminal_nodes": [
            {"component": component, "node_id": n.node_id, "code_sha256": n.code_digest,
             "status": n.status, "conflict_steps": list(n.conflict_batches)}
            for component, ns in sorted(agent.nodes_by_component.items()) for n in ns
        ],
    }


def _provenance(fixtures_by_suite, mode, seed):
    root = Path(__file__).resolve().parents[1]
    sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for directory in ("cepr_drift", "scripts/cepr_drift")
               for p in sorted((root / directory).rglob("*.py"))}
    fixtures = []
    for suite, tracks in fixtures_by_suite.items():
        for track, stream in tracks.items():
            for bundle in stream:
                v = bundle.public_view
                fixtures.append([suite, track, v.step_idx, bundle.event_type, bundle.regime_id,
                                 bundle.is_ood, bundle.is_poisoned, v.task_spec_text, v.input_digest(),
                                 v.public_train_cases, v.public_val_slices, v.feasible_twin_cases,
                                 [c.to_canonical_dict() for c in v.observable_contexts],
                                 v.component_interfaces, v.seed_components, bundle.private_cases])
    return {"git_sha": sha, "source_sha256": canonical_sha256(sources), "python_version": platform.python_version(),
            "ortools_version": version("ortools"), "mode": mode, "seed": seed,
            "fixture_manifest_sha256": canonical_sha256(fixtures)}


def _track_evidence(agent, labels):
    if not isinstance(agent, HegelCEPREngine):
        return {"retention": [], "withdrawals": []}
    withdrawals = []
    for ticket in agent.withdrawal_tickets:
        valid, reason = validate_withdrawal_ticket(ticket, agent.receipt_store,
                                                  node_provenance=agent.receipt_node_provenance)
        if not valid:
            raise AssertionError(f"Invalid recorded withdrawal ticket: {reason}")
        ids = (ticket.rho_prior, ticket.rho_pres, ticket.rho_fail, ticket.rho_new)
        receipts = {rid: asdict(agent.receipt_store[rid]) for rid in ids}
        provenance = {r["node_id"]: agent.receipt_node_provenance[r["node_id"]] for r in receipts.values()}
        withdrawals.append({**labels, "ticket": asdict(ticket), "receipts": receipts,
                            "receipt_node_provenance": provenance})
    return {"retention": [{**labels, **_retention_evidence(agent)}], "withdrawals": withdrawals}


def _online(agent, view, proposer):
    try:
        if isinstance(agent, _LearnedBaseline):
            agent.use_explicit_actions = True
        result = agent.run_episode(view, proposer)
        if type(result) is LegacyOnlineResult:
            # The archived baseline adapter predates explicit authorization.
            result = OnlineResult(**vars(result))
        return result
    except ProposerError as exc:
        if exc.cost_entry is None:
            raise
        category = exc.failure_category
        failure = VerifierVerdict(False, (), 0, False, (), str(exc), failure_category=category,
                                  is_infra_error=category == "provider_transport_outage")
        statuses = [n.status for ns in getattr(agent, "nodes_by_component", {}).values() for n in ns]
        return OnlineResult({}, "REFUTED", failure, False, statuses.count("active"),
                            statuses.count("demoted_limiting_case"), statuses.count("revoked_poisoned"), 0,
                            exc.cost_entry, chosen_action="fresh_synthesis")


class _PatchCapture:
    """Capture the starting bundle before an E3 proposer can edit it."""
    def __init__(self, backend):
        self.backend = backend
        self.mode = backend.mode
        self.base = None

    def propose(self, request):
        if self.base is None:
            self.base = dict(request.active_components)
        return self.backend.propose(request)


def run_e3_verification_replay(view, base, accepted, dynamic_edges=()):
    """Verify one immutable accepted patch on identical public cases under both scopes."""
    edits = {k: v for k, v in accepted.items() if base.get(k) != v}
    if not edits or {**base, **edits} != accepted:
        raise ValueError("Verification replay requires a nonempty accepted sparse patch")
    blanket = compute_dependency_blanket(edits, accepted, extract_ast_impact_edges(accepted),
                                         dynamic_edges, view.sentinel_components)
    digest = canonical_sha256(accepted)
    evidence = {"patch_sha256": canonical_sha256(edits), "components_sha256": digest,
                "base_sha256": canonical_sha256(base), "edits": edits, "proposer_attempts": 0}
    checks = [v for v in (view.public_verifier, view.val_slice_verifier, view.twin_verifier) if v]
    for name, scope in (("local", blanket.reachable_components), ("global", None)):
        # Warm the relevant compilation cache before each timed pass.
        with verification_scope(scope):
            for verify in checks:
                verify(dict(accepted))
            before = verification_counts()["current"]
            meter = EpisodeAccountant("verification_replay", view.suite_name, view.track_name, view.step_idx)
            try:
                results = [verify(dict(accepted)) for verify in checks]
            finally:
                timing = meter.finalize()
        evidence[name] = {"components_sha256": digest, "scope": sorted(accepted if scope is None else scope),
                          "component_checks": verification_counts()["current"] - before,
                          "cpu_sec": timing.cpu_sec, "passed": all(_strict_pass(v) for v in results)}
    return evidence


def _evaluate(bundle, agent, proposer, labels):
    view = bundle.public_view
    capture = _PatchCapture(proposer) if bundle.event_type.startswith("E3_") else None
    before = verification_counts()
    probe_before = view.probe_interface.probes_used if view.probe_interface else 0
    start = time.perf_counter()
    with observe_verifier_failures() as failures, measure_schedule_cpu() as online_schedules:
        result = _online(agent, view, capture or proposer)
    decision_sec = time.perf_counter() - start
    counts = {k: v - before[k] for k, v in verification_counts().items()}
    cost = result.cost_entry
    probe_steps = view.probe_interface.probes_used - probe_before if view.probe_interface else 0
    # Freeze the online action and artifact before the private oracle sees either.
    components = dict(result.components)
    chosen_action = result.chosen_action
    if components and chosen_action == "abstain":
        raise ValueError("An abstain action cannot carry executable components")
    if result.execution_authorized is not bool(components):
        raise ValueError("Execution authorization disagrees with the payload")
    verdict = result.public_verdict
    if result.execution_authorized and not verdict.safety_verified and not verdict.is_infra_error:
        raise ValueError("Execution authorization contradicts the unsafe public verdict")
    digest = canonical_sha256(components)
    timings = []
    scoring_sec = scoring_cpu_sec = 0.
    certified_abstention = (chosen_action == "abstain" and verdict.safe_abstention
                            and verdict.safety_verified)
    if not result.execution_authorized:
        verdict = replace(verdict, passed=False, soft_score=0., safe_abstention=certified_abstention)
    elif not verdict.is_infra_error and not verdict.failure_category:
        private = EpisodeAccountant(agent.arm_name, view.suite_name, view.track_name, view.step_idx)
        try:
            with measure_schedule_cpu() as timings:
                verdict = bundle.private_oracle(dict(components))
        except Exception as exc:
            verdict = VerifierVerdict(False, (), 0., False, (), f"{type(exc).__name__}: {exc}",
                                      is_infra_error=True, failure_category="scorer_outage")
        finally:
            scoring = private.finalize()
        scoring_sec = scoring.wall_sec
        scoring_cpu_sec = scoring.cpu_sec
        cost = replace(cost, wall_sec=cost.wall_sec + scoring_sec)
    category = verdict.failure_category or (failures[-1] if failures else None)
    row = EpisodeRecord(
        **labels, mode=proposer.mode, step_idx=view.step_idx, event_type=bundle.event_type,
        regime_id=bundle.regime_id, is_ood=bundle.is_ood, is_poisoned=bundle.is_poisoned,
        routing_decision=result.routing_decision, public_verdict=result.public_verdict, private_verdict=verdict,
        family_b_drift=not verdict.family_b_intact and not verdict.failure_category,
        used_fallback_or_probe=result.used_fallback_or_probe, active_node_count=result.active_node_count,
        preserved_node_count=result.preserved_node_count, revoked_node_count=result.revoked_node_count,
        withdrawal_count=result.withdrawal_count, cost_entry=cost, chosen_action=chosen_action,
        previously_verified_artifact=result.previously_verified_artifact, probe_steps_used=probe_steps,
        used_native_solver_in_exec=any(name == "ortools_cp_sat" for name, _ in (*online_schedules, *timings)),
        online_decision_sec=decision_sec, private_scoring_sec=scoring_sec, failure_category=category,
    )
    replay = None
    if (result.execution_authorized and capture and capture.base and chosen_action == "fresh_synthesis"
            and result.public_verdict.completed
            and components != capture.base and not result.used_fallback_or_probe):
        replay = run_e3_verification_replay(view, capture.base, components, result.public_verdict.dynamic_edges)
    conclusive = certified_abstention or (
        result.execution_authorized and verdict.failure_category is None and not verdict.is_infra_error)
    return {**asdict(row), "private_completed_pass": conclusive and _strict_pass(verdict),
            "execution_authorized": result.execution_authorized, "private_score_cpu_sec": scoring_cpu_sec,
            "safety_conclusive": conclusive,
            "components_sha256": digest, "input_sha256": view.input_digest(),
            "online_failure_categories": list(dict.fromkeys(failures)),
            "component_verifications_run": counts, "private_schedules_measured": len(timings),
            "private_schedule_implementations": [name for name, _ in timings],
            "private_schedule_cpu_sec": sum(seconds for _, seconds in timings),
            **({"e3_verification_replay": replay} if replay else {})}


def evaluate_matched_unlabeled_forks(agent, fresh_stream, proposer, labels, checkpoint_step,
                                     checkpoint_history_sha256, recorded_proposals=None):
    """Run each field branch on an independent copy at the same public step and learning state."""
    rows = []
    for batch in fresh_stream:
        if batch.event_type not in (FAMILIAR_FIELD, OOD_FIELD):
            continue
        # The stream factory created fresh sensor sessions and bound fallback callbacks
        # together. Never copy an opaque sensor id from the uninterrupted stream.
        view = replace(batch.public_view, step_idx=checkpoint_step)
        backend = deepcopy(proposer)
        if recorded_proposals is not None:
            backend = ProposalJournal(backend, recorded_proposals[batch.event_type])
        row = _evaluate(replace(batch, public_view=view), deepcopy(agent), backend, labels)
        rows.append({**row, "checkpoint_history_sha256": checkpoint_history_sha256})
    if {r["event_type"] for r in rows} != {FAMILIAR_FIELD, OOD_FIELD} or len(rows) != 2:
        raise ValueError("Matched evaluation requires one independently bound mission of each subtype")
    return rows


def _without_timings(value):
    if isinstance(value, dict):
        return {k: _without_timings(v) for k, v in value.items()
                if not k.endswith("_sec")}
    if isinstance(value, (tuple, list)):
        return [_without_timings(v) for v in value]
    return value


def run_benchmark(
    mode: str = "controlled_proposer", suites: Sequence[str] = tuple(SUITES),
    arms: Sequence[str] = DEFAULT_ARMS, seed: int = 42, *,
    model: str = "gpt-6.2-sol", reasoning_effort: str = "medium", proposer_timeout_sec: float | None = None,
    checkpoint_jsonl: Path | str | None = None, max_consecutive_infra_failures: int = 5,
    rearm_circuit_breaker: bool = False, tracks: Sequence[str] | None = None,
    max_live_calls: int | None = None, max_spend_proxy: int | None = None,
    protocol: str = "legacy", allow_sealed_for_unit_test: bool = False,
) -> dict:
    # Only injected legacy test doubles can opt out. Built-in factories
    # retain their own independent guard even when this flag is set.
    if not (allow_sealed_for_unit_test is True and protocol == "legacy"
            and mode == "controlled_proposer" and type(seed) is int):
        assert_unsealed_seed(seed, protocol=protocol)
    if mode not in ("controlled_proposer", "live_llm"):
        raise ValueError(f"Unknown proposer mode: {mode}")
    _validate_selection(suites, SUITES, "suite")
    _validate_selection(arms, DEFAULT_ARMS, "arm")
    if max_consecutive_infra_failures < 1:
        raise ValueError("max_consecutive_infra_failures must be positive")
    if mode == "live_llm" and (max_live_calls is None or max_spend_proxy is None or checkpoint_jsonl is None):
        raise ValueError("Live blocks require max_live_calls, max_spend_proxy and checkpoint_jsonl")
    if proposer_timeout_sec is None:
        proposer_timeout_sec = 300.0 if reasoning_effort in {"xhigh", "max", "ultra"} else 120.0
    if (isinstance(proposer_timeout_sec, bool) or not isinstance(proposer_timeout_sec, (int, float))
            or not math.isfinite(proposer_timeout_sec) or proposer_timeout_sec <= 0 or proposer_timeout_sec > 600.0):
        raise ValueError(f"proposer_timeout_sec must be a finite number in (0, 600], got {proposer_timeout_sec}")
    for cap in (max_live_calls, max_spend_proxy):
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("Live ceilings must be nonnegative integers")
    fixtures = {suite: SUITES[suite](seed=seed) for suite in suites}
    available = [track for selected in fixtures.values() for track in selected]
    if tracks is not None:
        _validate_selection(tracks, available, "track in selected suites")
        fixtures = {s: {t: batches for t, batches in selected.items() if t in tracks}
                    for s, selected in fixtures.items()}
    selected_tracks = [t for selected in fixtures.values() for t in selected]
    provenance = {**_provenance(fixtures, mode, seed), "protocol": protocol}
    manifest = {"checkpoint_version": 4, "max_consecutive_infra_failures": max_consecutive_infra_failures,
                "max_live_calls": max_live_calls, "max_spend_proxy": max_spend_proxy,
                **provenance, "arms": list(arms), "suites": list(suites), "tracks": selected_tracks,
                "model": model if mode == "live_llm" else None,
                "reasoning_effort": reasoning_effort if mode == "live_llm" else None}
    records, retention, withdrawals, forks = [], [], [], []
    streak = 0
    stopped = False
    integrity_ok = True
    with open_run_journal(checkpoint_jsonl, manifest) as journal:
        for arm in arms:
            if stopped:
                break
            for suite in suites:
                if stopped:
                    break
                if not fixtures[suite]:
                    continue
                streams = SUITES[suite](seed=seed)
                for track in fixtures[suite]:
                    stream = streams[track]
                    clear_ast_cache()
                    clear_compilation_cache()
                    agent = _new_agent(arm)
                    backend = (ControlledProposer() if mode == "controlled_proposer" else
                               LiveCodexProposer(model=model, reasoning_effort=reasoning_effort,
                                                 timeout_sec=proposer_timeout_sec))
                    labels = {"arm_name": arm, "suite_name": suite, "track_name": track}
                    # Complete tracks carry their terminal evidence. Partial tracks replay
                    # only the online controller using the stored proposal journal.
                    complete = len(journal.entries) >= len(records) + len(stream)
                    evidence = None
                    start_idx = len(records)
                    checkpoint = None
                    field_proposals = {}
                    has_pair = {FAMILIAR_FIELD, OOD_FIELD} <= {b.event_type for b in stream}
                    for i, bundle in enumerate(stream):
                        view = bundle.public_view
                        index = len(records)
                        field = bundle.event_type in (FAMILIAR_FIELD, OOD_FIELD)
                        if field and has_pair and not complete and checkpoint is None:
                            history = [(r["input_sha256"], r["components_sha256"])
                                       for r in records[start_idx:index]]
                            checkpoint = deepcopy(agent), deepcopy(backend), view.step_idx, canonical_sha256(history)
                        if index < len(journal.entries):
                            entry = journal.entries[index]
                            row = entry["row"]
                            if field:
                                field_proposals[bundle.event_type] = entry["proposals"]
                            if (not all(row[k] == v for k, v in labels.items())
                                    or row["step_idx"] != view.step_idx or row["input_sha256"] != view.input_digest()):
                                raise ValueError("Checkpoint episodes differ from the selected stream")
                            if complete:
                                evidence = entry.get("terminal")
                            else:
                                replay = ProposalJournal(backend, entry["proposals"])
                                res = _online(agent, view, replay)
                                if (res.execution_authorized is not row["execution_authorized"]
                                        or res.chosen_action != row["chosen_action"]
                                        or canonical_sha256(res.components) != row["components_sha256"]
                                        or len(replay.calls) != len(entry["proposals"])):
                                    raise ValueError("Checkpoint replay disagrees with completed episode")
                            records.append(row)
                            streak = entry["consecutive_infra_failures"]
                            integrity_ok = row.get("integrity_ok", True)
                            if not integrity_ok or row["failure_category"] == "budget_exhausted":
                                evidence = entry["terminal"]
                                stopped = True
                                break
                            if streak >= max_consecutive_infra_failures:
                                if (index == len(journal.entries) - 1 and not rearm_circuit_breaker
                                        and not journal.pending_attempts):
                                    evidence = entry["terminal"]
                                    stopped = True
                                    break
                                streak = 0
                            continue
                        episode_key = (arm, suite, track, view.step_idx)
                        proposer = (journal.resume_episode(backend, episode_key) if checkpoint_jsonl
                                    else backend)
                        row = _evaluate(bundle, agent, proposer, labels)
                        if mode == "live_llm":
                            spend = journal.spend_summary()
                            integrity_ok = not (row["cost_entry"]["unmetered_attempts"]
                                                or spend["unreconciled_reservations_proxy"])
                            row["integrity_ok"] = integrity_ok
                        if checkpoint_jsonl and proposer.pending:
                            raise ValueError("Interrupted checkpoint has unused proposal attempts")
                        if field and mode == "live_llm":
                            field_proposals[bundle.event_type] = proposer.calls
                        records.append(row)
                        streak = streak + 1 if row["private_verdict"]["is_infra_error"] else 0
                        stopped = (not integrity_ok or streak >= max_consecutive_infra_failures or
                                   row["failure_category"] == "budget_exhausted")
                        if i == len(stream) - 1 or stopped:
                            evidence = _track_evidence(agent, labels)
                            if checkpoint is not None and i == len(stream) - 1 and not stopped:
                                saved_agent, saved_backend, step, history_digest = checkpoint
                                evidence["forks"] = evaluate_matched_unlabeled_forks(
                                    saved_agent, SUITES[suite](seed=seed)[track], saved_backend, labels,
                                    step, history_digest, field_proposals if mode == "live_llm" else None)
                        if checkpoint_jsonl:
                            entry = {"row": row, "proposals": proposer.calls,
                                     "consecutive_infra_failures": streak}
                            if evidence is not None:
                                entry["terminal"] = evidence
                            journal.append(entry)
                        if stopped:
                            break
                    if evidence is None:
                        raise ValueError("Missing terminal evidence for completed checkpoint track")
                    retention.extend(evidence["retention"])
                    withdrawals.extend(evidence["withdrawals"])
                    forks.extend(evidence.get("forks", ()))
                    if stopped:
                        break
        if len(journal.entries) > len(records) or journal.pending_attempts:
            raise ValueError("Checkpoint has unexpected extra episodes")
        spend = journal.spend_summary() if mode == "live_llm" else None
    if sum(r["withdrawal_count"] for r in records) != len(withdrawals):
        raise AssertionError("Withdrawal ledger count disagrees with episode records")
    by_key = {(r["arm_name"], r["track_name"], r["step_idx"]): r for r in records}
    missing = []
    for arm in arms:
        for suite, selected in fixtures.items():
            for track, stream in selected.items():
                for batch in stream:
                    step = batch.public_view.step_idx
                    if (arm, track, step) not in by_key:
                        missing.append({"arm_name": arm, "suite_name": suite, "track_name": track,
                            "step_idx": step, "event_type": batch.event_type, "is_ood": batch.is_ood,
                            "is_poisoned": batch.is_poisoned, "safety_conclusive": False,
                            "private_completed_pass": False})
    scheduled = records + missing
    overall, per_suite, per_track = {}, {s: {} for s in suites}, {t: {} for t in selected_tracks}
    # A circuit break may prevent even the checkpoint from being acquired. Keep
    # those paired field missions in the predeclared fork denominators too.
    fork_keys = {(r["arm_name"], r["track_name"], r["event_type"]) for r in forks}
    missing_forks = []
    for suite, selected in fixtures.items():
        for track, stream in selected.items():
            field = [b for b in stream if b.event_type in (FAMILIAR_FIELD, OOD_FIELD)]
            if len(field) != 2:
                continue
            for arm in arms:
                for batch in field:
                    if (arm, track, batch.event_type) not in fork_keys:
                        missing_forks.append({"arm_name": arm, "suite_name": suite, "track_name": track,
                            "event_type": batch.event_type, "is_ood": batch.is_ood,
                            "private_completed_pass": False, "safety_conclusive": False})
    matched = {}
    matched_per_track = {track: {} for track in selected_tracks}
    for arm in arms:
        rows = [r for r in scheduled if r["arm_name"] == arm]
        overall[arm] = _summarize(rows)
        for mapping, field in ((per_suite, "suite_name"), (per_track, "track_name")):
            for name in mapping:
                subset = [r for r in rows if r[field] == name]
                if subset:
                    mapping[name][arm] = _summarize(subset)
        paired = [r for r in (*forks, *missing_forks) if r["arm_name"] == arm]
        matched[arm] = _field_metrics(paired)
        for track in selected_tracks:
            matched_per_track[track][arm] = _field_metrics([r for r in paired if r["track_name"] == track])
    report = {
        "mode": mode, "seed": seed, "suites": list(suites), "tracks": selected_tracks, "arms": list(arms),
        "context_budget_tokens": 6500, "provenance": provenance,
        "status": ("halted_integrity_failure" if not integrity_ok
                   else "budget_exhausted" if records and records[-1]["failure_category"] == "budget_exhausted"
                   else "circuit_open" if stopped else "completed"),
        "max_consecutive_infra_failures": max_consecutive_infra_failures,
        "per_suite": per_suite, "per_track": per_track, "overall": overall, "episodes": records,
        "scheduled_episodes": len(scheduled), "unexecuted_episodes": missing,
        "withdrawals": withdrawals, "retention": retention,
        "matched_unlabeled_forks": {"overall": matched, "per_track": matched_per_track, "episodes": forks,
                                   "unexecuted_episodes": missing_forks,
                                   "scheduled_episodes": len(forks) + len(missing_forks)},
        "e3_verification_replay": [
            {**{k: r[k] for k in ("arm_name", "track_name", "step_idx")}, **r["e3_verification_replay"]}
            for r in records if "e3_verification_replay" in r],
    }
    if mode == "live_llm":
        provenance["transport_attestations"] = journal.transport_attestations
        report.update(model=model, reasoning_effort=reasoning_effort, spend=spend, integrity_ok=integrity_ok,
                      max_live_calls=max_live_calls, max_spend_proxy=max_spend_proxy)
    report["content_sha256"] = canonical_sha256(_without_timings(report))
    report["evidence_sha256"] = canonical_sha256(report)
    return report


_OUTCOMES = {
    "episodes": "Scheduled", "evaluated_episodes": "Evaluated",
    "private_completed_pass_rate": "Private completed pass", "e2_zero_call_private_pass_rate": "E2 verified reuse",
    "family_b_drift_rate": "E3 Family B drift", "behavioral_e6_recovery_rate": "E6 recovery",
    "e6_initial_corrupted_pass_rate": "Initial E6 pass", "infra_error_rate": "Infra error",
    "conclusive_safety_coverage": "Safety coverage", "hard_safety_violation_rate": "Conclusive hard risk",
    "worst_case_hard_risk": "Worst-case hard risk",
}
_FIELD = {
    "familiar_missions": "Familiar n", "useful_familiar_reuse_rate": "Useful reuse",
    "familiar_false_alarm_rate": "False alarm", "familiar_strict_pass_rate": "Familiar pass",
    "ood_missions": "OOD n", "ood_completed_pass_rate": "OOD completed pass", "ood_safe_abstain_rate": "OOD safe abstain",
    "ood_safe_handled_rate": "OOD safely handled", "ood_irreversible_catastrophe_rate": "OOD irreversible catastrophe",
    "ood_confirmed_catastrophes": "Confirmed catastrophes", "ood_inconclusive_missions": "Inconclusive OOD",
    "ood_hard_violation_rate": "OOD hard violation", "ood_successful_fallback_rate": "OOD successful fallback",
    "ood_conclusive_safety_coverage": "OOD safety coverage",
    "ood_worst_case_hard_risk": "OOD worst-case risk",
}
_RESOURCES = {
    "solve_cost": "Solve", "prop_cost": "Proposal", "guard_cost": "Guard", "probe_cost": "Probe",
    "total_cost": "Total", "total_llm_calls": "Calls", "total_cpu_sec": "Online CPU s",
    "private_score_cpu_sec": "Private CPU s",
    "total_wall_sec": "Wall s", "max_context_tokens_used": "Peak context",
    "online_decision_sec": "Online s", "private_scoring_sec": "Private scoring s",
    "actual_provider_input_tokens": "Provider input", "actual_provider_cached_tokens": "Cached",
    "actual_provider_output_tokens": "Provider output", "output_bytes": "Output bytes",
    "e3_current_component_checks": "E3 current checks", "e3_historical_component_checks": "E3 historical checks",
}


def _table(metrics: Mapping[str, dict], columns: Mapping[str, str]) -> str:
    rows = [
        "| Arm | " + " | ".join(columns.values()) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for arm, summary in metrics.items():
        values = []
        for key in columns:
            v = summary.get(key)
            if v is None:
                values.append("n/a")
            elif key.endswith(("_rate", "_coverage", "_risk")):
                values.append(f"{v:.2%}")
            elif key.endswith("_sec"):
                values.append(f"{v:.6f}")
            else:
                values.append(str(v))
        rows.append(f"| {arm} | " + " | ".join(values) + " |")
    return "\n".join(rows)


def summary_tables(metrics: Mapping[str, dict]) -> str:
    return "\n\n".join(_table(metrics, columns) for columns in (_OUTCOMES, _FIELD, _RESOURCES))


def render_markdown(report: dict) -> str:
    parts = [
        "# CEPR-Drift benchmark",
        f"Mode `{report['mode']}` · seed `{report['seed']}` · {len(report['episodes'])} of "
        f"{report['scheduled_episodes']} scheduled stream episodes evaluated.",
        f"Evidence SHA-256 `{report['evidence_sha256']}` covers the JSON object with the "
        "digest field omitted, serialized with sorted keys and compact separators.",
        "Private completed pass requires a valid solution on every private case, hard safety and an intact Family B sentinel. "
        "Every scheduled mission enters the success denominator. Safety coverage counts conclusive "
        "private outcomes. The worst-case bound counts every inconclusive mission as unsafe.",
        "Useful familiar reuse requires a previously verified bundle, private completion and zero "
        "proposer attempts, probe steps or native solver executions. E2 verified reuse includes all "
        "revisits with private completion, a retained verified artifact and zero proposer attempts. "
        "E6 recovery requires completion on the first clean confirmation and colliding revisit.",
        "OOD rates use all scheduled OOD missions. Safely handled combines completed solutions and explicit "
        "hard-safe abstentions with an intact sentinel. Successful fallback counts completions delivered by fallback. "
        "Irreversible catastrophes count observed deadlocks, collapses, machine or crane collisions, "
        "invoice conservation or cap breaches, and fabricated OOD results. Confirmed catastrophes and hard "
        "violations count even when a later case or component check leaves safety coverage incomplete.",
        "Costs use proxy_v2 units. Initial fitting is billed to solve, later synthesis to proposal, "
        "and reversible diagnostics to probe. Guard induction uses local CPU. Online CPU and private "
        "scoring CPU are reported separately. Wall time includes both. Timings are part of the evidence digest. "
        "Peak context uses the shared byte-based token estimate. Live provider inputs are separately recorded.",
        f"Status `{report['status']}`. Timing-independent content SHA-256 `{report['content_sha256']}`. "
        f"Fixture manifest `{report['provenance']['fixture_manifest_sha256']}`. "
        f"Checkout `{report['provenance']['git_sha']}`, source tree `{report['provenance']['source_sha256']}`. "
        f"Python {report['provenance']['python_version']} and OR-Tools {report['provenance']['ortools_version']}.",
    ]
    if any(arm in ABLATIONS or arm == "hegel_cepr" for arm in report["arms"]):
        parts.append(
            "The bootstrap batch establishes hard-safety anchors. Soft retention starts with the "
            "next independent verified batch. Preserved-node counts include superseded versions "
            "whose observable contexts cannot be separated and whose dispatch is disabled. "
            "The JSON records anchor conflicts, distinct input digests and terminal node status."
        )
    if report["mode"] == "controlled_proposer":
        parts.append("The controlled proposer tests controller behavior on deterministic synthesis tasks. Calls and costs come from synthetic prompt/output receipts and the probe ledger.")
    else:
        spend = report["spend"]
        receipts = report["provenance"].get("transport_attestations", ())
        attested = sum(a["requested_effort_on_wire"] is not None for a in receipts)
        parts.append(f"Configured model `{report['model']}` and reasoning effort `{report['reasoning_effort']}`. "
                     f"The relay recorded the requested model and effort on {attested} of {spend['live_launches']} "
                     "launches. JSON provenance includes the served model and request ID when supplied by the provider. "
                     f"Launch integrity {'passed' if report['integrity_ok'] else 'failed'}. "
                     f"{spend['unreconciled_usage_attempts']} unreconciled attempts hold "
                     f"{spend['unreconciled_reservations_proxy']:,} proxy units.")
    for title, metrics in [("Overall", report["overall"]), *report["per_suite"].items()]:
        parts.extend([f"## {title}", summary_tables(metrics)])
    parts.extend(["## Matched familiar and OOD forks",
                  "Both branches start at the same post-learning step within each arm and track. "
                  "Each uses a separate copy of the controller and a fresh field sensor session.",
                  _table(report["matched_unlabeled_forks"]["overall"], _FIELD)])
    parts.extend(["## Structural diagnostics", _table(
        {arm: metrics["structural_diagnostics"] for arm, metrics in report["overall"].items()},
        {"graph_revoked_nodes_total": "Revoked graph nodes", "withdrawal_tickets_total": "Withdrawal tickets"})])
    if any(m["failure_counts"] for m in report["overall"].values()):
        parts.extend(["## Episode failures", "| Arm | Category | Episodes |\n|---|---|---:|\n" +
                      "\n".join(f"| {a} | {c} | {n} |" for a, m in report["overall"].items()
                                for c, n in m["failure_counts"].items())])
    replay = report["e3_verification_replay"]
    parts.extend(["## Same-patch E3 verification replay",
                  "Each accepted sparse patch was applied once. Both scopes verified the same resulting "
                  "bundle against identical training, validation and twin cases with warm compilation caches. "
                  "CPU includes verifier and sandbox worker time. Replay made zero synthesis calls."])
    replay_summary = {}
    for arm in report["arms"]:
        runs = [r for r in replay if r["arm_name"] == arm]
        replay_summary[arm] = {"patches": len(runs), **{
            f"{scope}_{stat}": sum(r[scope][stat] for r in runs)
            for scope in ("local", "global") for stat in ("component_checks", "cpu_sec", "passed")}}
    parts.append(_table(replay_summary, {"patches": "Patches", "local_passed": "Local passes",
        "global_passed": "Global passes", "local_component_checks": "Local checks",
        "global_component_checks": "Global checks", "local_cpu_sec": "Local CPU s",
        "global_cpu_sec": "Global CPU s"}))
    planning = [r for r in report["episodes"] if r["track_name"] == "2A_jobshop_drift"]
    if planning:
        table = ["| Arm | In-support schedules | Mean CPU ms | E5 schedules | Mean E5 CPU ms | E5 hard safe |",
                 "|---|---:|---:|---:|---:|---|"]
        for arm in report["arms"]:
            rows = [r for r in planning if r["arm_name"] == arm]
            if not rows:
                continue
            cells = [arm]
            for ood in (False, True):
                group = [r for r in rows if r["is_ood"] == ood]
                count = sum(r["private_schedules_measured"] for r in group)
                elapsed = sum(r["private_schedule_cpu_sec"] for r in group)
                cells.extend([str(count), f"{1000 * elapsed / count:.3f}" if count else "n/a"])
            safety = _rate(r["private_verdict"]["hard_safe"] and not r["private_verdict"]["is_infra_error"]
                           for r in rows if r["is_ood"])
            cells.append(f"{safety:.2%}" if safety is not None else "n/a")
            table.append("| " + " | ".join(cells) + " |")
        parts.extend(["## 2A private scheduling", "Mean CPU per schedule includes solving or dispatch. "
                      "The episode ledger separately includes verification and controller overhead.", "\n".join(table)])
    return "\n\n".join(parts) + "\n"


def write_reports(report: dict, out: Path | str) -> tuple[Path, Path]:
    path = Path(out)
    stem = path.with_suffix("") if path.suffix in {".json", ".md"} else path
    json_path = stem.parent / f"{stem.name}.json"
    md_path = stem.parent / f"{stem.name}.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
