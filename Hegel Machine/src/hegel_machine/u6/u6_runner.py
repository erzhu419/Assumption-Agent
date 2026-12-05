"""Single-lineage and full-suite execution engine for Hegel Machine U6 (`U6_FROZEN_SPEC_v5`).

Produces complete per-opportunity certification ledgers, revocation/destruction ledgers,
protected-B noninterference checks, and exact 5-channel compute telemetry across all 5 arms.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .u6_adaptive_flat import AdaptiveFlatEngine, EventStepTelemetry
from .u6_benchmark_worlds import LineageWorld, build_track_a_lineage, build_track_b_lineage
from .u6_coding_and_eb import ModelState, predict_decoded_model
from .u6_gate_evaluator import rmse_to_utility
from .u6_manifest import (
    U6_ALL_ARMS,
    U6_MAX_ACTIVE_QUERIES_PER_LINEAGE,
    U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE,
    U6_TOL,
)
from .u6_prior_quarantine import AssessmentReceipt, evaluate_prior_ledger
from .u6_tree_engine import U6TreeEngine


def make_u6_engine(arm_name: str, world: LineageWorld) -> Union[U6TreeEngine, AdaptiveFlatEngine]:
    """Instantiate one of the 5 U6 arms cleanly with strictly sanitized PublicPriorPackage."""
    pub_pkg = world.prior_package.to_public()
    if arm_name == "U6_Tree_NoPrior":
        return U6TreeEngine(arm_name=arm_name, use_prior=False, prior_package=None)
    if arm_name == "U6_Tree_WithPrior":
        return U6TreeEngine(arm_name=arm_name, use_prior=True, prior_package=pub_pkg)
    if arm_name == "AdaptiveFlat_NoPrior":
        return AdaptiveFlatEngine(arm_name=arm_name, use_prior=False, prior_package=None, matched_revision=False)
    if arm_name == "AdaptiveFlat_WithPrior":
        return AdaptiveFlatEngine(arm_name=arm_name, use_prior=True, prior_package=pub_pkg, matched_revision=False)
    if arm_name == "AdaptiveFlat_WithPrior_MatchedRevision":
        return AdaptiveFlatEngine(arm_name=arm_name, use_prior=True, prior_package=pub_pkg, matched_revision=True)
    raise ValueError(f"Unknown U6 arm_name: {arm_name!r}")


def _audit_all_certified_receipts_formal_p_in(
    world: LineageWorld,
    certified_log: Sequence[Tuple[AssessmentReceipt, ModelState, str, str, int]],
    n_mc: int = 4096,
) -> Dict[str, object]:
    """Audit EVERY issued certified receipt (including superseded ones!) on its exact event
    observation distribution P_{d,e} using an isolated 4096-draw MC sub-RNG (Appendix A.1/A.3)."""
    false_cnt = 0
    checked_cnt = 0
    for idx, (rec, model, dom_id, supp_regime, ev_idx) in enumerate(certified_log):
        if not rec.certified or dom_id not in world.domains:
            continue
        checked_cnt += 1
        dom_truth = world.domains[dom_id]
        rng = np.random.default_rng(world.seed + 777001 + ev_idx * 997 + rec.attempt_m * 31 + idx)
        X_mc = dom_truth.sample_covariates(rng, n_mc, supp_regime)
        y_mc = dom_truth.eval_true_clean(X_mc) + rng.normal(0.0, 0.2 * U6_TOL, size=n_mc)
        if world.regime == "P4":
            z = rng.random(size=n_mc) < 0.12
            y_mc = y_mc + np.where(
                z,
                rng.choice([-1.0, 1.0], size=n_mc) * rng.uniform(4.0 * U6_TOL, 8.0 * U6_TOL, size=n_mc),
                0.0,
            )
        y_pred = predict_decoded_model(model, X_mc)
        p_in_est = float(np.mean(np.abs(y_mc - y_pred) <= U6_TOL))
        if p_in_est < 0.50:
            false_cnt += 1
    return {
        "certified_receipts_audited": checked_cnt,
        "formally_false_p_in_receipts": false_cnt,
        "n_mc_per_receipt": n_mc,
    }


def run_single_lineage_arm(
    world: LineageWorld,
    arm_name: str,
    lineage_idx: int = 0,
    audit_formal_p_in: bool = True,
) -> Dict[str, object]:
    """Execute one complete lineage run for one arm and emit full audit ledger."""
    t0 = time.perf_counter()
    engine = make_u6_engine(arm_name, world)
    opportunities: List[Dict[str, object]] = []
    event_utilities: List[float] = []
    event_util_by_id: Dict[str, float] = {}
    probe_util_by_key: Dict[str, float] = {}

    # Track stream-defined certificate eligibility independently of arm choices!
    stream_has_abundant: Dict[str, bool] = {}
    certified_receipt_log: List[Tuple[AssessmentReceipt, ModelState, str, str, int]] = []

    # Track protected B1 baseline at E04/TB04 to detect any noninterference violation at E05/TB05
    b1_baseline_pred_sha: Optional[str] = None
    b1_baseline_rmse: Optional[float] = None
    sibling_b_violations = 0

    def _query_cb(dom_id: str, X_q: np.ndarray, q_idx: int):
        return world.query_oracle(dom_id, X_q, q_idx)

    for ev in world.events:
        if ev.spec.batch_size >= 18:
            stream_has_abundant[ev.spec.target_domain] = True

        tel = engine.observe_event(
            event_idx=ev.event_idx,
            event_id=ev.spec.event_id,
            domain_id=ev.spec.target_domain,
            raw_rows=ev.rows,
            allow_active_queries=ev.spec.allow_active_queries,
            query_callback=_query_cb if ev.spec.allow_active_queries else None,
        )

        # Record EVERY certified receipt issued (including later-superseded ones) with exact support_regime!
        if tel.receipt_certified:
            st = engine.domain_stores[ev.spec.target_domain]
            dep_now = engine.deployed[ev.spec.target_domain]
            if st.receipt_history and st.receipt_history[-1].certified:
                certified_receipt_log.append(
                    (st.receipt_history[-1], dep_now.model, ev.spec.target_domain, ev.spec.support_regime, ev.event_idx)
                )

        # Contract verification: zero active queries on disabled cold-start events!
        if not ev.spec.allow_active_queries and tel.active_queries_made > 0:
            engine.contract_errors.append(
                f"{ev.spec.event_id}: active_queries_made={tel.active_queries_made} when allow_active_queries=False"
            )

        # Evaluate all sealed probes for this event
        ev_probe_utils: List[float] = []
        for p_idx, pb in enumerate(ev.probes):
            preds, is_cert = engine.predict_domain(pb.domain_id, pb.X_probe)
            rmse = float(math.sqrt(float(np.mean((pb.y_clean - preds) ** 2))))
            util = rmse_to_utility(rmse, tol=U6_TOL)
            ev_probe_utils.append(util)
            probe_util_by_key[f"{ev.spec.event_id}__{pb.domain_id}"] = util

            is_elig = bool(stream_has_abundant.get(pb.domain_id, False))
            err_cert = bool(is_cert and rmse > U6_TOL)
            opportunities.append({
                "lineage_idx": lineage_idx,
                "regime": world.regime,
                "arm": arm_name,
                "event_idx": ev.event_idx,
                "event_id": ev.spec.event_id,
                "domain_id": pb.domain_id,
                "probe_idx": p_idx,
                "support_regime": pb.support_regime,
                "is_eligible": is_elig,
                "authorized_cert": is_cert,
                "erroneous_cert": err_cert,
                "rmse": rmse,
                "utility": util,
                "abstained": False,
            })

            # Protected-B noninterference check (E04 -> E05 in Track A; TB04 -> TB05 in Track B)
            if ev.spec.event_id in ("E04_B1_protected_abundant", "TB04_B1_protected_abundant") and pb.domain_id == "B1":
                dep_b = engine.deployed.get("B1")
                b1_baseline_pred_sha = dep_b.wire_sha256 if dep_b else None
                b1_baseline_rmse = rmse
            elif ev.spec.event_id in ("E05_A1_high_aufhebung", "TB05_A1_high_aufhebung") and pb.domain_id == "B1":
                dep_b = engine.deployed.get("B1")
                cur_sha = dep_b.wire_sha256 if dep_b else None
                if b1_baseline_pred_sha is not None and cur_sha != b1_baseline_pred_sha:
                    sibling_b_violations += 1

        ev_u = float(np.mean(ev_probe_utils)) if ev_probe_utils else 0.0
        event_utilities.append(ev_u)
        event_util_by_id[ev.spec.event_id] = ev_u

    # Check active query lineage caps
    if engine.active_queries_used > U6_MAX_ACTIVE_QUERIES_PER_LINEAGE:
        engine.contract_errors.append(f"active_queries_used={engine.active_queries_used} > {U6_MAX_ACTIVE_QUERIES_PER_LINEAGE}")
    if engine.active_query_rows_used > U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE:
        engine.contract_errors.append(f"active_query_rows_used={engine.active_query_rows_used} > {U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE}")

    overall_utility = float(np.mean(event_utilities))
    # Subset utilities (Appendix D.1)
    by_subset: Dict[str, List[float]] = {}
    for ev, u in zip(world.events, event_utilities):
        by_subset.setdefault(ev.spec.subset_tag, []).append(u)
    cold_start_u = float(np.mean(by_subset.get("cold_start", [0.0])))
    source_backed_u = float(np.mean(by_subset.get("source_backed_scarce", [0.0])))
    ancestor_u = float(np.mean(by_subset.get("ancestor_return", [0.0])))
    scarce_all_vals = (
        by_subset.get("cold_start", [])
        + by_subset.get("source_backed_scarce", [])
        + by_subset.get("ancestor_return", [])
    )
    scarce_all_u = float(np.mean(scarce_all_vals)) if scarce_all_vals else 0.0

    # Compute totals across all 5 channels
    total_solves = sum(t.solves_used for t in engine.event_telemetry)
    total_cand_evals = sum(t.candidate_evals_used for t in engine.event_telemetry)
    total_screen_evals = sum(t.screen_evals_used for t in engine.event_telemetry)
    total_aux_evals = sum(t.auxiliary_evals_used for t in engine.event_telemetry)
    total_surrogate_fg = sum(t.surrogate_fg_evals_used for t in engine.event_telemetry)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    prior_ledger = evaluate_prior_ledger(
        engine.prior_registry,
        world.prior_package if engine.use_prior else None,
    )
    formal_audit = (
        _audit_all_certified_receipts_formal_p_in(world, certified_receipt_log, n_mc=4096)
        if audit_formal_p_in
        else {"certified_receipts_audited": 0, "formally_false_p_in_receipts": 0, "n_mc_per_receipt": 0}
    )
    formal_false_p_in = int(formal_audit["formally_false_p_in_receipts"])
    dag_acyclic = engine.is_dag_acyclic() if isinstance(engine, U6TreeEngine) else True
    n_preserved_nodes = len(engine.nodes) if isinstance(engine, U6TreeEngine) else len(engine.concepts)
    sublates_edge_count = (
        sum(len(v) for v in engine.sublates_edges.values())
        if isinstance(engine, U6TreeEngine) else 0
    )

    return {
        "track": world.track,
        "seed": world.seed,
        "lineage_idx": lineage_idx,
        "regime": world.regime,
        "arm": arm_name,
        "world_digest": world.world_digest,
        "overall_utility": overall_utility,
        "subset_utilities": {
            "cold_start_subset": cold_start_u,
            "source_backed_scarce_subset": source_backed_u,
            "ancestor_return_subset": ancestor_u,
            "scarce_shot_all": scarce_all_u,
        },
        "event_utilities": event_util_by_id,
        "probe_utilities": probe_util_by_key,
        "sibling_b_noninterference_violations": sibling_b_violations,
        "prior_ledger": prior_ledger,
        "distinct_receipts_issued": engine.distinct_receipts_issued,
        "formally_false_p_in_receipts": formal_false_p_in,
        "formal_p_in_audit": formal_audit,
        "opportunities": opportunities,
        "compute": {
            "total_solves": total_solves,
            "total_candidate_evals": total_cand_evals,
            "total_screen_evals": total_screen_evals,
            "total_auxiliary_evals": total_aux_evals,
            "total_surrogate_fg_evals": total_surrogate_fg,
            "active_queries_used": engine.active_queries_used,
            "active_query_rows_used": engine.active_query_rows_used,
            "wall_ms": wall_ms,
        },
        "tree_diagnostics": {
            "dag_acyclic": dag_acyclic,
            "preserved_concept_count": n_preserved_nodes,
            "sublates_edge_count": sublates_edge_count,
        },
        "event_telemetry": [t.__dict__ for t in engine.event_telemetry],
        "contract_errors": list(engine.contract_errors),
    }
