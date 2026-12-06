"""Single-lineage and full-suite execution engine for Hegel Machine U6 (`U6_FROZEN_SPEC_v6`).

Supports all 6 primary 2x3 factorial arms + 2 dev-only `GraphDisabled_Diag` causal-ablation
arms, strict per-event incremental prior release (`public_delta_for_event`), shared-matrix
protected-`B1` noninterference (`X_probe_B1_E04`/`TB04`), shared-matrix diagnostic-only
`Delta_E05_jump` (`X_probe_Sk_E05`/`TB05`), `U_rev` / `U_core` / `U_all` / `cold_start` /
`E13`(`TB11`) ancestor telemetry, 4096-draw keyed MC certification audits, and full 5-channel
operation-count + wall-clock compute ledgers.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .u6_adaptive_flat import AdaptiveFlatEngine
from .u6_benchmark_worlds import LineageWorld
from .u6_coding_and_eb import (
    ModelState,
    ast_structure_digest,
    decoded_params_digest,
    predict_decoded_model,
)
from .u6_gate_evaluator import rmse_to_utility
from .u6_manifest import (
    U6_MAX_ACTIVE_QUERIES_PER_LINEAGE,
    U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE,
    U6_TOL,
)
from .u6_prior_quarantine import AssessmentReceipt, evaluate_prior_ledger
from .u6_tree_engine import U6TreeEngine


def make_u6_engine(
    arm_name: str,
    world: LineageWorld,
) -> Union[U6TreeEngine, AdaptiveFlatEngine]:
    """Instantiate any of the 6 primary V6 arms or 2 dev-only GraphDisabled_Diag arms.

    All WithPrior engines strictly start empty and receive event-indexed deltas via
    `engine.ingest_prior_release(world.prior_package.public_delta_for_event(ev.event_idx),
    current_event_idx=ev.event_idx)` before each event `ev` (V6 §3.1). Preloading future
    releases is prohibited. NoPrior engines treat `ingest_prior_release` as a strict no-op.
    """
    _ = world  # validated caller context; never preloads future-released priors
    if arm_name == "U6_Tree_NoPrior":
        return U6TreeEngine(arm_name=arm_name, use_prior=False, prior_package=None, graph_disabled=False)
    if arm_name == "U6_Tree_WithPrior":
        return U6TreeEngine(arm_name=arm_name, use_prior=True, prior_package=None, graph_disabled=False)
    if arm_name == "AdaptiveFlat_NoPrior":
        return AdaptiveFlatEngine(arm_name=arm_name, use_prior=False, prior_package=None, matched_revision=False)
    if arm_name == "AdaptiveFlat_WithPrior":
        return AdaptiveFlatEngine(arm_name=arm_name, use_prior=True, prior_package=None, matched_revision=False)
    if arm_name == "AdaptiveFlat_NoPrior_MatchedRevision":
        return AdaptiveFlatEngine(arm_name=arm_name, use_prior=False, prior_package=None, matched_revision=True)
    if arm_name == "AdaptiveFlat_WithPrior_MatchedRevision":
        return AdaptiveFlatEngine(arm_name=arm_name, use_prior=True, prior_package=None, matched_revision=True)
    if arm_name == "U6_Tree_NoPrior_GraphDisabled_Diag":
        return U6TreeEngine(arm_name=arm_name, use_prior=False, prior_package=None, graph_disabled=True)
    if arm_name == "U6_Tree_WithPrior_GraphDisabled_Diag":
        return U6TreeEngine(arm_name=arm_name, use_prior=True, prior_package=None, graph_disabled=True)
    raise ValueError(f"Unknown U6 arm_name: {arm_name!r}")


def _audit_all_certified_receipts_formal_p_in(
    world: LineageWorld,
    certified_log: Sequence[Tuple[AssessmentReceipt, ModelState, str, str, int]],
    n_mc: int = 4096,
) -> Dict[str, object]:
    """Audit EVERY issued certified receipt (including superseded ones!) on its exact event
    observation distribution P_{d,e} using an isolated 4096-draw keyed MC sub-RNG (V6 §5)."""
    false_cnt = 0
    checked_cnt = 0
    for idx, (rec, model, dom_id, supp_regime, ev_idx) in enumerate(certified_log):
        if not rec.certified or dom_id not in world.domains:
            continue
        checked_cnt += 1
        dom_truth = world.domains[dom_id]
        if world.key_ring is not None:
            mc_seed = world.key_ring.derive_seed_128(
                "sealed",
                world.track,
                world.lineage_idx,
                "cert_mc_audit",
                (world.load_tag, f"ev{ev_idx:02d}", f"m{rec.attempt_m:02d}", f"r{idx:03d}"),
            )
            rng = np.random.default_rng(mc_seed)
        else:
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
    lineage_idx: Optional[int] = None,
    audit_formal_p_in: bool = True,
) -> Dict[str, object]:
    """Execute one complete lineage run for one arm and emit full V6 audit ledger."""
    t0 = time.perf_counter()
    eff_lineage_idx = world.lineage_idx if lineage_idx is None else int(lineage_idx)
    cond_label = world.condition or world.regime
    engine = make_u6_engine(arm_name, world)

    opportunities: List[Dict[str, object]] = []
    event_utilities: List[float] = []
    event_util_by_id: Dict[str, float] = {}
    probe_util_by_key: Dict[str, float] = {}

    # Stream-defined certificate eligibility (independent of arm choices!)
    stream_has_abundant: Dict[str, bool] = {}
    certified_receipt_log: List[Tuple[AssessmentReceipt, ModelState, str, str, int]] = []
    domain_query_counts: Dict[str, int] = {}

    # Shared-matrix protected B1 noninterference baseline (captured at E04/TB04 on X_probe_B1_E04!)
    b1_dom_id: Optional[str] = None
    b1_probe_matrix: Optional[np.ndarray] = None
    b1_pre_ast: Optional[str] = None
    b1_pre_params: Optional[str] = None
    b1_pre_cert: Optional[bool] = None
    b1_pre_preds: Optional[np.ndarray] = None
    b1_max_abs_pred_diff: float = 0.0
    sibling_b_violations: int = 0

    # Shared-matrix diagnostic-only Delta_E05_jump snapshots (captured right after E04/TB04!)
    sib_set = set(world.sibling_public_ids)
    pre_e05_sib_models: Dict[str, Optional[ModelState]] = {}
    delta_e05_jump_by_sib: Dict[str, float] = {}

    # Revision policy-path estimand U_rev probe utilities (E05 & E14 Track A; TB05 & TB12 Track B)
    u_rev_probes: List[float] = []
    ancestor_diag: Optional[Dict[str, object]] = None

    for ev in world.events:
        # 1. Strict event-indexed public prior delta release BEFORE observe_event (NoPrior is strict no-op!)
        delta_pkg = world.prior_package.public_delta_for_event(ev.event_idx)
        engine.ingest_prior_release(delta_pkg, current_event_idx=ev.event_idx)

        if ev.spec.batch_size >= 18:
            stream_has_abundant[ev.spec.target_domain] = True

        def _query_cb(dom_id: str, X_q: np.ndarray, _lineage_q_idx: int, _ev_idx: int = ev.event_idx):
            dq = domain_query_counts.get(dom_id, 0) + 1
            domain_query_counts[dom_id] = dq
            return world.query_oracle(dom_id, X_q, dq, event_idx=_ev_idx)

        tel = engine.observe_event(
            event_idx=ev.event_idx,
            event_id=ev.spec.event_id,
            domain_id=ev.spec.target_domain,
            raw_rows=ev.rows,
            allow_active_queries=ev.spec.allow_active_queries,
            query_callback=_query_cb if ev.spec.allow_active_queries else None,
        )

        # Record EVERY committed certified receipt issued (including later-superseded ones)
        if tel.receipt_certified:
            st = engine.domain_stores[ev.spec.target_domain]
            dep_now = engine.deployed[ev.spec.target_domain]
            if (
                dep_now.certified_closure
                and dep_now.active_receipt is not None
                and dep_now.active_receipt.certified
                and st.receipt_history
                and st.receipt_history[-1] is dep_now.active_receipt
            ):
                certified_receipt_log.append(
                    (dep_now.active_receipt, dep_now.model, ev.spec.target_domain, ev.spec.support_regime, ev.event_idx)
                )

        if not ev.spec.allow_active_queries and tel.active_queries_made > 0:
            engine.contract_errors.append(
                f"{ev.spec.event_id}: active_queries_made={tel.active_queries_made} when allow_active_queries=False"
            )

        is_e04 = ev.spec.event_id in ("E04_B1_protected_abundant", "TB04_B1_protected_abundant")
        is_e05 = ev.spec.event_id in ("E05_A1_high_aufhebung", "TB05_A1_high_aufhebung")
        is_e14 = ev.spec.event_id in ("E14_terminal_check", "TB12_terminal_check")
        is_e13 = ev.spec.event_id in ("E13_A_lim_ancestor", "TB11_A_lim_ancestor")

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
                "lineage_idx": eff_lineage_idx,
                "condition": cond_label,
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

            # Targeted revision policy-path estimand U_rev (all 2 * K_sib sibling probes at E05 & E14 / TB05 & TB12)
            if (is_e05 or is_e14) and pb.domain_id in sib_set:
                u_rev_probes.append(util)

            # Shared-matrix diagnostic-only Delta_E05_jump on X_probe_Sk_E05 (ZERO extra scored opportunities!)
            if is_e05 and pb.domain_id in sib_set:
                pre_m = pre_e05_sib_models.get(pb.domain_id)
                if pre_m is not None:
                    pre_preds = predict_decoded_model(pre_m, pb.X_probe)
                else:
                    pre_preds = np.zeros(pb.X_probe.shape[0], dtype=np.float64)
                pre_rmse = float(math.sqrt(float(np.mean((pb.y_clean - pre_preds) ** 2))))
                pre_u = rmse_to_utility(pre_rmse, tol=U6_TOL)
                delta_e05_jump_by_sib[pb.domain_id] = float(util - pre_u)

            # Honest ancestor E13 / TB11 diagnostic
            if is_e13 and pb.domain_id == ev.spec.target_domain:
                ancestor_diag = {
                    "event_id": ev.spec.event_id,
                    "utility": util,
                    "rmse": rmse,
                    "rmse_le_tol": bool(rmse <= U6_TOL),
                    "l_pf_bits": int(tel.winner_l_pf_bits),
                    "solves": int(tel.solves_used),
                    "surrogate_fg": int(tel.surrogate_fg_evals_used),
                }

            # Capture shared-matrix B1 baseline at E04/TB04 (invariant to domain renaming!)
            if is_e04 and pb.domain_id == ev.spec.target_domain:
                b1_dom_id = pb.domain_id
                dep_b = engine.deployed.get(b1_dom_id)
                b1_probe_matrix = pb.X_probe.copy()
                b1_pre_preds = preds.copy()
                b1_pre_cert = bool(is_cert)
                if dep_b is not None:
                    b1_pre_ast = ast_structure_digest(dep_b.model)
                    b1_pre_params = decoded_params_digest(dep_b.model)

        # Snapshot pre-E05 sibling models right after E04/TB04 (diagnostic-only, zero extra opportunities!)
        if is_e04:
            for sib_id in world.sibling_public_ids:
                dep_s = engine.deployed.get(sib_id)
                pre_e05_sib_models[sib_id] = dep_s.model if dep_s is not None else None

        # Evaluate shared-matrix protected B1 noninterference right after E05/TB05 on X_probe_B1_E04!
        if is_e05 and b1_dom_id is not None and b1_probe_matrix is not None and b1_pre_preds is not None:
            post_preds, post_cert = engine.predict_domain(b1_dom_id, b1_probe_matrix)
            dep_b_post = engine.deployed.get(b1_dom_id)
            post_ast = ast_structure_digest(dep_b_post.model) if dep_b_post is not None else None
            post_params = decoded_params_digest(dep_b_post.model) if dep_b_post is not None else None
            max_diff = float(np.max(np.abs(post_preds - b1_pre_preds))) if post_preds.size > 0 else 0.0
            b1_max_abs_pred_diff = max_diff
            if (
                post_ast != b1_pre_ast
                or post_params != b1_pre_params
                or bool(post_cert) != bool(b1_pre_cert)
                or (not math.isfinite(max_diff))
                or max_diff > 0.0
            ):
                sibling_b_violations += 1

        ev_u = float(np.mean(ev_probe_utils)) if ev_probe_utils else 0.0
        event_utilities.append(ev_u)
        event_util_by_id[ev.spec.event_id] = ev_u

    # Active-query lineage cap verification
    if engine.active_queries_used > U6_MAX_ACTIVE_QUERIES_PER_LINEAGE:
        engine.contract_errors.append(
            f"active_queries_used={engine.active_queries_used} > {U6_MAX_ACTIVE_QUERIES_PER_LINEAGE}"
        )
    if engine.active_query_rows_used > U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE:
        engine.contract_errors.append(
            f"active_query_rows_used={engine.active_query_rows_used} > {U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE}"
        )

    # Endpoints on unified [0, 1] utility scale (V6 §4.1)
    u_all = float(np.mean(event_utilities)) if event_utilities else 0.0
    core_id_set = set(world.core_event_ids) if world.core_event_ids else {ev.spec.event_id for ev in world.events}
    core_utils = [u for ev, u in zip(world.events, event_utilities) if ev.spec.event_id in core_id_set]
    u_core = float(np.mean(core_utils)) if core_utils else 0.0
    u_rev = float(np.mean(u_rev_probes)) if u_rev_probes else 0.0
    delta_e05_jump = float(np.mean(list(delta_e05_jump_by_sib.values()))) if delta_e05_jump_by_sib else 0.0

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

    # Complete 5-channel operation-count telemetry + descriptive wall_ms (V6 §4.1)
    total_solves = sum(t.solves_used for t in engine.event_telemetry)
    total_cand_evals = sum(t.candidate_evals_used for t in engine.event_telemetry)
    total_screen_evals = sum(t.screen_evals_used for t in engine.event_telemetry)
    total_aux_evals = sum(t.auxiliary_evals_used for t in engine.event_telemetry)
    total_main_aux_evals = sum(t.main_aux_evals_used for t in engine.event_telemetry)
    total_retro_aux_evals = sum(t.retro_aux_evals_used for t in engine.event_telemetry)
    total_retro_solves = sum(t.retro_solves_used for t in engine.event_telemetry)
    total_retro_cand_evals = sum(t.retro_cand_evals_used for t in engine.event_telemetry)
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
        "namespace": world.namespace,
        "seed": world.seed,
        "lineage_idx": eff_lineage_idx,
        "condition": cond_label,
        "regime": world.regime,
        "load_tag": world.load_tag,
        "arm": arm_name,
        "world_digest": world.world_digest,
        "overall_utility": u_all,
        "u_all": u_all,
        "u_core": u_core,
        "u_rev": u_rev,
        "delta_e05_jump": delta_e05_jump,
        "delta_e05_jump_by_sibling": delta_e05_jump_by_sib,
        "ancestor_diag": ancestor_diag,
        "subset_utilities": {
            "cold_start_subset": cold_start_u,
            "source_backed_scarce_subset": source_backed_u,
            "ancestor_return_subset": ancestor_u,
            "scarce_shot_all": scarce_all_u,
        },
        "event_utilities": event_util_by_id,
        "probe_utilities": probe_util_by_key,
        "sibling_b_noninterference_violations": sibling_b_violations,
        "b1_shared_matrix_max_abs_pred_diff": b1_max_abs_pred_diff,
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
            "total_main_auxiliary_evals": total_main_aux_evals,
            "total_retro_auxiliary_evals": total_retro_aux_evals,
            "total_retro_solves": total_retro_solves,
            "total_retro_cand_evals": total_retro_cand_evals,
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
