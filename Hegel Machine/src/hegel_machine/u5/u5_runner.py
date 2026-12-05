"""Locked public-stream execution and sealed, whole-lineage U5 scoring."""

from __future__ import annotations

from dataclasses import asdict
import math
import time
from typing import Any

import numpy as np

from .u5_adaptive_flat import AdaptiveFlatEngine, scoped_branch_masks
from .u5_benchmark_worlds import U5LineageWorld, U5SealedProbe, build_u5_lineage_world, compute_bounded_utility
from .u5_coding_and_eb import canonical_tick_value
from .u5_gate_evaluator import U5LineageScoreRecord, evaluate_u5_gates
from .u5_manifest import (
    DEFAULT_U5_BUDGET,
    GUARD_GRID_STEP,
    PRIMARY_EVAL_MODE,
    U5_PRIMARY_ARMS,
    U5_STRESS_REGIMES,
    U5_SUITE_SEEDS,
    U5BudgetConfig,
    U5ResourceLedger,
    manifest_sha256,
)
from .u5_prior_quarantine import ValidPriorTruthUnit, compute_scope_guard_digest
from .u5_shared_proposer import build_common_candidate_bank
from .u5_tree_engine import U5TreeEngine, coerce_to_world_observation

_COMMON_CANDIDATE_MODE = "mode_a_common_candidate"
_SCARCE_ROLES = ("E02_A2_scarce_low", "E06_A3_post_rev", "E07_N1_scarce", "E11_A_lim_ancestor")
_EVENT4_ROLE = "E04_A1_high_retro"
_EVENT4_PROBE = "A2_retroactive_high_field"
_EVENT5_ROLE = "E05_A_exc_local"
_PROTECTED_PROBE = "B1_protected_full"


def _valid_limiting_prior_units(world: U5LineageWorld) -> tuple[ValidPriorTruthUnit, ...]:
    """Score retirement of the true limiting law on A1/A2 low fields and the A_lim probe."""
    if world.regime not in {"P2_OutdatedPartialPrior", "P4_PairedContamination"}:
        return ()
    template_id = "tpl_sat_rational_core" if world.physics.variant == 0 else "tpl_sat_tanh_core"
    template = next(t for t in world.prior_package.templates if t.template_id == template_id)
    probes = {probe.probe_name: probe for group in world.sealed_event_probes.values() for probe in group}
    units = []
    for slot, probe_name in (("A1", "A1_low_field"), ("A2", "A2_low_field"), ("A_lim", "A_lim_ancestor_full")):
        guards = []
        if slot != "A_lim":
            cutoff = world.physics.params["u_c"] / world.physics.domain_specs[slot]["s"]
            tick = math.floor(cutoff / GUARD_GRID_STEP)
            endpoint = canonical_tick_value(tick, GUARD_GRID_STEP)
            if endpoint > cutoff:
                endpoint = canonical_tick_value(tick - 1, GUARD_GRID_STEP)
            guards.append({"feature_idx": world.physics.var_perm[0], "op": "<=", "threshold": endpoint})
        probe = probes[probe_name]
        units.append(ValidPriorTruthUnit(
            template_id, template.version, probe.domain_id, probe.x_probe, compute_scope_guard_digest(guards),
        ))
    return tuple(units)


def _active_branches(engine: U5TreeEngine | AdaptiveFlatEngine, domain: str) -> list[dict[str, Any]]:
    if isinstance(engine, U5TreeEngine):
        return [engine.theory_nodes[nid].to_branch_dict() for nid in engine.active_domain_node_ids.get(domain, ())]
    model = engine.domain_models.get(domain)
    return list(model.get("branches") or [model]) if model else []


def _rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(prediction - truth))))


def _protected_b_signature(
    engine: U5TreeEngine | AdaptiveFlatEngine, probe: U5SealedProbe,
) -> tuple[str, bool, bytes | None, str | None]:
    detail = engine.predict_public_probe(probe.to_public_input())
    pred = detail["predictions"] if detail["status"] == "valid" else None
    closure = (
        engine.blanket.execution_closure_digest(engine, probe.domain_id)
        if isinstance(engine, U5TreeEngine) else None
    )
    return detail["status"], detail["certified_closure"], None if pred is None else pred.tobytes(), closure


def run_single_lineage_arm(
    world: U5LineageWorld,
    arm: str,
    *,
    eval_mode: str = PRIMARY_EVAL_MODE,
    budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
    record_traces: bool = True,
) -> dict[str, Any]:
    """Run 12 complete events. Only public inputs and the budgeted oracle reach fitting."""
    if eval_mode not in (PRIMARY_EVAL_MODE, _COMMON_CANDIDATE_MODE):
        raise ValueError(f"Unknown U5 evaluation mode: {eval_mode!r}")
    if arm not in (*U5_PRIMARY_ARMS, "RigidTopDown_Tree"):
        raise ValueError(f"Unsupported U5 online arm: {arm!r}")
    events = world.public_stream()
    if tuple(event.event_idx for event in events) != tuple(range(1, 13)) or len(set(world.event_roles.values())) != 12:
        raise ValueError("U5 runner requires all 12 uniquely identified events in stream order")

    engine_cls = AdaptiveFlatEngine if arm.startswith("AdaptiveFlat_") else U5TreeEngine
    # Independent oracle counters enforce the cap. The engines charge each query
    # into the current event ledger and merge it once into the lineage ledger.
    oracle_ledger = U5ResourceLedger()
    engine = engine_cls(
        arm=arm, prior_pkg=world.prior_package if not arm.endswith("_NoPrior") else None,
        budget=budget, eval_mode=eval_mode, oracle=world.make_active_query_oracle(oracle_ledger, budget),
    )

    event_utilities: dict[str, float] = {}
    traces: list[dict[str, Any]] = []
    event4_sibling_utility = event5_exception_recovered = None
    seen_protected_event = False
    b_violations = scope_errors = false_branches = incorrect_closures = contract_errors = 0

    for event in events:
        role = world.event_roles[event.event_idx]
        probes = world.sealed_event_probes[event.event_idx]
        process_kwargs = {}
        if eval_mode == _COMMON_CANDIDATE_MODE:
            start = time.perf_counter()
            bank_ledger = U5ResourceLedger()
            prefix = list(engine.public_history)
            banks = []
            for batch in event.batches:
                prefix.append(coerce_to_world_observation(batch, len(prefix)))
                banks.append(build_common_candidate_bank(prefix, engine.effective_prior_pkg, budget, bank_ledger))
            bank_ledger.wall_ms_total = (time.perf_counter() - start) * 1000.0
            process_kwargs = {"common_banks_by_batch": banks, "common_bank_ledger": bank_ledger}

        if role == _EVENT4_ROLE:
            if not seen_protected_event:
                raise ValueError("Missing preceding E03_B1_protected event before Event 4")
            protected_probes = [probe for probe in probes if probe.probe_name == _PROTECTED_PROBE]
            if len(protected_probes) != 1:
                raise ValueError("Event 4 requires exactly one B1_protected_full probe")
            protected_probe = protected_probes[0]
            before_b = _protected_b_signature(engine, protected_probe)
        event_result = engine.process_event(event, **process_kwargs)
        if role == _EVENT4_ROLE:
            after_b = _protected_b_signature(engine, protected_probe)
            b_violations += int(after_b != before_b)
        if role == "E03_B1_protected":
            seen_protected_event = True

        # Only copied public coordinates cross the prediction boundary.
        probe_traces = []
        for probe in probes:
            detail = engine.predict_public_probe(probe.to_public_input())
            pred = detail["predictions"] if detail["status"] == "valid" else None
            rmse = _rmse(pred, probe.y_clean) if pred is not None else None
            utility = compute_bounded_utility(rmse, probe.tolerance) if rmse is not None else 0.0
            certified = bool(detail["certified_closure"])
            contract_errors += int(detail["status"] == "engine_contract_error")
            incorrect_closures += int(certified and (rmse is None or rmse > probe.tolerance))
            if pred is not None:
                # Count branch/probe occurrences, including unguarded branches.
                # Scope errors are guarded occurrences outside the accuracy
                # tolerance, plus routing abstentions with no applicable branch.
                branches = _active_branches(engine, probe.domain_id)
                for branch, mask in zip(branches, scoped_branch_masks(branches, probe.x_probe), strict=True):
                    if np.any(mask) and _rmse(pred[mask], probe.y_clean[mask]) > probe.tolerance:
                        false_branches += 1
                        scope_errors += int(bool(branch.get("scope_guard")))
            elif detail.get("error_message") == "OUT_OF_SCOPE":
                scope_errors += 1

            if role == _EVENT4_ROLE and probe.probe_name == _EVENT4_PROBE:
                if event4_sibling_utility is not None:
                    raise ValueError("Duplicate Event-4 sibling probe")
                event4_sibling_utility = utility
            if role == _EVENT5_ROLE and probe.probe_name == "A_exc_full_with_region":
                # Recovery requires accurate prediction on both sides of the
                # true exception boundary, not just good majority-region RMSE.
                z = probe.x_probe[:, world.physics.var_perm[1]]
                region = z > world.physics.params["z_cut"]
                event5_exception_recovered = bool(pred is not None and all(
                    np.any(mask) and _rmse(pred[mask], probe.y_clean[mask]) <= probe.tolerance
                    for mask in (region, ~region)
                ))
            probe_traces.append({
                "probe_name": probe.probe_name, "domain_id": probe.domain_id,
                "status": detail["status"], "certified_closure": certified, "rmse": rmse,
                "utility": utility,
            })
        event_utilities[role] = float(np.mean([probe["utility"] for probe in probe_traces]))
        if record_traces:
            traces.append({**event_result, "role": role, "utility": event_utilities[role], "probes": probe_traces})

    if event4_sibling_utility is None or event5_exception_recovered is None:
        raise ValueError("Missing prescribed sealed Event-4 or Event-5 endpoint")
    if (engine.ledger.active_query_calls, engine.ledger.active_query_rows) != (
        oracle_ledger.active_query_calls, oracle_ledger.active_query_rows
    ):
        raise AssertionError("U5 engine and oracle disagree on paid query totals")
    engine.ledger.assert_invariants(budget, per_event=False)
    has_prior = engine.effective_prior_pkg is not None
    prior_audit = engine.prior_registry.audit_against_ground_truth(
        valid_prior_regions=_valid_limiting_prior_units(world) if has_prior else (),
        false_relation_ids=world.private_metadata["false_relation_ids"] if has_prior else (),
    )
    record = U5LineageScoreRecord(
        lineage_idx=world.lineage_idx, regime=world.regime, arm=arm,
        overall_utility=float(np.mean(list(event_utilities.values()))),
        scarce_shot_utility=float(np.mean([event_utilities[role] for role in _SCARCE_ROLES])),
        event4_sibling_utility=event4_sibling_utility,
        solve_count=engine.ledger.solve_count, candidate_eval_count=engine.ledger.candidate_eval_count,
        auxiliary_eval_count=engine.ledger.auxiliary_eval_count,
        cpu_ms=engine.ledger.cpu_ms, wall_ms_total=engine.ledger.wall_ms_total,
        sibling_b_noninterference_violations=b_violations,
        false_relation_revoked=prior_audit["false_relation_revocation_count"],
        false_relation_total=prior_audit["false_relation_total"],
        valid_prior_destroyed=prior_audit["valid_prior_destruction_count"],
        valid_prior_total=prior_audit["valid_prior_total"],
        scope_errors=scope_errors, false_branch_count=false_branches,
        event5_exception_recovered=event5_exception_recovered, incorrect_closure_count=incorrect_closures,
    )
    return {
        "record": record, "eval_mode": eval_mode, "suite": world.suite, "seed": world.seed,
        "manifest_sha256": manifest_sha256(), "lineage_digest": world.lineage_digest,
        "ledger": engine.ledger.to_dict(), "event_utilities": event_utilities, "event_traces": traces,
        "engine_contract_errors": contract_errors, "prior_audit": prior_audit,
        "noninterference_audits": getattr(engine, "noninterference_audit_count", 0),
        "engine_noninterference_violations": getattr(engine, "sibling_b_noninterference_violations", 0),
        "retroactive_propagations": getattr(engine, "retroactive_propagations", []),
        "trial_propagations": getattr(engine, "trial_propagations", []),
        "revoked_false_relations": [rid for rid in world.private_metadata["false_relation_ids"]
                                    if engine.prior_registry.is_relation_revoked(rid)],
    }


def run_u5_suite(
    suite: str,
    *,
    g0_passed: bool,
    eval_mode: str = PRIMARY_EVAL_MODE,
    record_traces: bool = True,
) -> dict[str, Any]:
    """Run the full manifest cohort and primary factorial, with no size override."""
    if suite not in ("dev", "confirmation"):
        raise ValueError(f"Unknown U5 production suite: {suite!r}")
    results = []
    for lineage_idx in range(U5_SUITE_SEEDS[suite]["n_lineages"]):
        for regime in U5_STRESS_REGIMES:
            world = build_u5_lineage_world(suite=suite, lineage_idx=lineage_idx, regime=regime)
            results.extend(run_single_lineage_arm(world, arm, eval_mode=eval_mode, record_traces=record_traces)
                           for arm in U5_PRIMARY_ARMS)
    scores = [result["record"] for result in results]
    contract_errors = sum(result["engine_contract_errors"] for result in results)
    gates = evaluate_u5_gates(
        scores, suite=suite, expected_n=None, g0_passed=g0_passed and contract_errors == 0, eval_mode=eval_mode,
    )
    return {
        "suite": suite, "gates": gates, "engine_contract_errors": contract_errors,
        "results": [{**r, "record": asdict(r["record"])} for r in results],
    }
