#!/usr/bin/env python3
"""Run the U4 two-stage continual benchmark and its equal-power comparisons."""
from __future__ import annotations
import argparse, fcntl, hashlib, json, math, os, sys, time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4
import numpy as np
for _p in (Path(__file__).resolve().parents[1] / "src", Path(__file__).resolve().parents[1] / "scripts"):
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
from hegel_machine.cognition import experiment_runtime, cost_policy  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import read_json_checkpoint, write_json_checkpoint  # noqa: E402
from hegel_machine.cognition.m11_contracts import EXECUTION_ERROR, EXTRAPOLATED_UNVERIFIED, M11_ACTION_SPACE, NONFINITE, OUT_OF_SCOPE, UNEXPLAINED, UNIFIED_NLL_MDL_MODE, VALID_IN_SCOPE, EvaluationProbe, SymbolicMechanism, TheoryNode, WorldObservation  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import InfraExecutionPausedError, IsolatedGPTTheoryProposer, ProposerCallReceipt, _matches_output_schema, verify_sandbox_isolation  # noqa: E402
from hegel_machine.cognition.m11_revision_blanket import DynamicRevisionBlanket, audit_blanket_with_fault_injection  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState, compute_observation_noise_scale, evaluate_basis_term, fit_symbolic_regularized  # noqa: E402
from hegel_machine.cognition.m12_revision_policy import LearnedRevisionPolicy, PolicyGuidedRevisionEngine, update_policy_from_generation_trajectories  # noqa: E402
from hegel_machine.cognition.parallel_prediction import shutdown_prediction_workers  # noqa: E402
from run_u1_unified_kernel_validation import exact_sign_test_two_sided, exact_wilcoxon_signed_rank, scaled_paired_bootstrap_ci, sha256_bytes  # noqa: E402
from u4_benchmark_worlds import evaluate_u4_gates, verify_u4_timeline_causality, U4_CANARY_FORBIDDEN_STRINGS, U4_NESTED_CAL_SIZES, U4LineageSpec, assert_u4_zero_leakage, build_u4_confirmation_suite, build_u4_dev_suite, build_u4_pilot_suite, build_u4_scale_ladder_suite, estimate_serialized_prefix_tokens  # noqa: E402
from run_u3_recursive_coevolution import parse_lineage_indices, source_code_digest, _verify_sealed_sha256_manifest, U3ProtocolError
import u4_external_baselines as external
import u4_transport
IsolatedGPTPatchProposer = IsolatedGPTTheoryProposer
U4_HEGEL_ARMS: tuple[str, ...] = ("00_U4_LocalFixed", "10_U4_StructureFixed", "01_U4_LocalPolicy", "11_U4_FullHegel")
U4_HEGEL_ARM_FLAGS: dict[str, dict[str, bool]] = {
    "00_U4_LocalFixed": {"structure_growth": False, "policy_learning": False}, "10_U4_StructureFixed": {"structure_growth": True, "policy_learning": False},
    "01_U4_LocalPolicy": {"structure_growth": False, "policy_learning": True}, "11_U4_FullHegel": {"structure_growth": True, "policy_learning": True}}
U4_STAGE_ARMS: dict[str, tuple[str, ...]] = {
    "stage1_external": ("11_U4_FullHegel", "Strong_Online_MemoryArchive", "Online_PrefixFullHistory", "Offline_FullHistoryBatch"),
    "stage2_ablations": ("00_U4_LocalFixed", "10_U4_StructureFixed", "01_U4_LocalPolicy", "Online_SelfRefine"),
    "all": ("11_U4_FullHegel", "Strong_Online_MemoryArchive", "Online_PrefixFullHistory", "Offline_FullHistoryBatch", "00_U4_LocalFixed", "10_U4_StructureFixed", "01_U4_LocalPolicy", "Online_SelfRefine")}
DEFAULT_CODEX_ACCOUNTS, RETIRED_CODEX_ACCOUNTS = ("erzhu419-gmail", "zl701465"), frozenset({"erzhu419-me"})
ALLOWED_CODEX_ACCOUNTS = frozenset({*DEFAULT_CODEX_ACCOUNTS, *RETIRED_CODEX_ACCOUNTS})
DEFAULT_TIMEOUT_SECONDS = u4_transport.U4_DEFAULT_TIMEOUT_SECONDS
DEFAULT_MAX_CALLS_PER_LINEAGE = 24
U4_BUDGET_DEFAULTS: dict[str, Any] = {"max_calls_per_lineage": DEFAULT_MAX_CALLS_PER_LINEAGE, "max_retries": 1, "max_patches": 4,
                                      "max_active_queries_per_step": 1, "max_active_queries_per_generation": 2, "max_active_queries_per_lineage": 6, "active_query_points_per_call": 4}
class U4ProtocolError(RuntimeError, ValueError):
    """Raised on Stage U4 scientific, isolation, conservation, or account-safety contract violations."""
def _json_sha256(payload: Any) -> str: return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
def _light_structural_clone(th: GlobalTheoryState) -> GlobalTheoryState:
    c = th.clone(purpose="revision_candidate")
    c.verification_receipts, c.active_query_ledger = type(th.verification_receipts)(), {}
    return c
def parse_u4_codex_accounts(raw: str | Sequence[str] | None, *, allow_retired: bool = False) -> tuple[str, ...]:
    if raw is None: return DEFAULT_CODEX_ACCOUNTS
    items = tuple(a.strip() for a in (raw.split(",") if isinstance(raw, str) else raw))
    if not items or not all(items): raise U4ProtocolError("Empty Codex account assignment")
    if (retired := sorted(set(items) & RETIRED_CODEX_ACCOUNTS)) and not allow_retired:
        raise U4ProtocolError(f"Retired Codex account(s) blocked for Stage U4: {retired}. Use {list(DEFAULT_CODEX_ACCOUNTS)}.")
    if set(items) - ALLOWED_CODEX_ACCOUNTS: raise U4ProtocolError(f"Unknown Codex account in {items}")
    return tuple(dict.fromkeys(items))
def resolve_u4_max_workers_per_account(limit: int | None) -> int:
    val = 8 if limit is None else int(limit)
    if not (1 <= val <= 8): raise ValueError(f"--max-workers-per-account must be in [1, 8], got {val}")
    return val
def build_u4_suite_specs(suite: str, *, lineage_indices: str | Sequence[int] | None = None, scale: str = "medium") -> list[U4LineageSpec]:
    builders = {"pilot": lambda: build_u4_pilot_suite(scale=scale), "dev": lambda: build_u4_dev_suite(n=16, scale=scale),
                "confirmation": lambda: build_u4_confirmation_suite(n=24, scale=scale), "scale_ladder": lambda: list(build_u4_scale_ladder_suite(0).values())}
    if suite not in builders: raise ValueError(f"Unsupported U4 suite: {suite!r}")
    all_specs, idxs = builders[suite](), parse_lineage_indices(lineage_indices)
    if idxs is not None and any(i >= len(all_specs) for i in idxs): raise ValueError(f"Lineage index out of bounds for suite {suite!r} (len={len(all_specs)})")
    return all_specs if idxs is None else [all_specs[i] for i in idxs]
score_u4_predictions_fallback = external.score_u4_predictions_on_probe
def _predict_theory(theory: GlobalTheoryState, probe: EvaluationProbe) -> dict[str, Any]:
    pred = theory.predict_rows_detailed(probe.domain, probe.feature_names, probe.x_rows, is_interventional=probe.is_interventional, intervened_var=probe.intervened_var, allow_extrapolation=True)
    st = str(pred.execution_status)
    valid = st in {VALID_IN_SCOPE, EXTRAPOLATED_UNVERIFIED} and bool(pred.explanation_path) and len(pred.values) == len(probe.x_rows) and all(pred.valid_mask) and np.all(np.isfinite(pred.values))
    return {"predictions": pred.values, "execution_status": st, "status": "abstained" if st in {UNEXPLAINED, OUT_OF_SCOPE} else ("valid" if valid else "error"),
            "error_message": str(pred.failure_reason) if st in {EXECUTION_ERROR, NONFINITE} else f"unexpected:{st}"}
def score_u4_probe_on_theory(theory, probe):
    return external.probe_batch([probe], lambda p: _predict_theory(theory, p), score_u4_predictions_fallback, theory.theory_version, theory.theory_sha256())[0]
def _evaluate_probes_readonly(theory, policy, probes, *, verify_digest=True):
    pre = theory.full_checkpoint_digest(policy) if verify_digest else None
    clone = _light_structural_clone(theory) if verify_digest else theory
    digest = clone.theory_sha256()
    records = external.probe_batch(probes, lambda p: _predict_theory(clone, p), score_u4_predictions_fallback, clone.theory_version, digest)
    if verify_digest and theory.full_checkpoint_digest(policy) != pre: raise U4ProtocolError("Read-only probe evaluation mutated training state digest!")
    return {"utility": external.probe_utility(records), "per_probe": {p["probe_id"]: p for p in records}, "producing_state_digest": digest,
            "abstentions": sum(p["classification"] == "scientific_abstention" for p in records), "errors": sum(p["classification"] == "engine_contract_error" for p in records)}
def build_u4_calibrated_initial_policy() -> LearnedRevisionPolicy:
    base = LearnedRevisionPolicy()
    n, zero = len(base.feature_names), {fam: [0.0] * (len(base.feature_names) + 1) for fam in base.operator_families}
    lifted = update_policy_from_generation_trajectories(LearnedRevisionPolicy(
        operator_families=base.operator_families, feature_names=base.feature_names, feature_mean=[0.0] * n, feature_std=[1.0] * n,
        pass_weights=deepcopy(zero), advantage_weights=deepcopy(zero), cost_weights=deepcopy(zero), training_seed_tag="u4_calibrated_pi0_v1"), [])
    lifted.query_trigger_threshold, lifted.abstraction_priority_bias, lifted.selective_stop_margin = 2.15, 0.12, 0.025
    for fam, p_val, roi_val in (("Unify", 0.82, 0.78), ("ConceptInstantiate", 0.80, 0.76), ("LocalRefit", 0.78, 0.72), ("Specialize", 0.72, 0.64), ("Generalize", 0.68, 0.62), ("ConceptLift", 0.66, 0.60)):
        if fam in lifted.operator_families:
            lifted.empirical_pass_prior[fam], lifted.empirical_utility_over_cost_prior[fam] = p_val, roi_val
    return lifted
def make_u4_hegel_engine(arm: str, policy: LearnedRevisionPolicy, *, oracle: Any = None, external_proposer: Any = None, transport: str = "mock",
                         budget: Mapping[str, Any] | None = None, active_query_ledger_baseline_ids: tuple[str, ...] | frozenset[str] = (),
                         deferred_adoption_policy_version: str = "legacy_1d_v1", max_deferred_adoption_targets_per_event: int = 8) -> PolicyGuidedRevisionEngine:
    if arm not in U4_HEGEL_ARMS: raise ValueError(f"Unknown Hegel U4 arm {arm!r}")
    struct_on, b = bool(U4_HEGEL_ARM_FLAGS[arm]["structure_growth"]), {**U4_BUDGET_DEFAULTS, **(dict(budget) if budget else {})}
    lin_q = max(0, int(b["max_active_queries_per_lineage"]))
    gen_q = min(max(0, int(b["max_active_queries_per_generation"])), lin_q)
    return PolicyGuidedRevisionEngine(DialecticalRevisionEngine(
        arm="FullHegel" if struct_on else "EqualExprLocal", use_blanket=True, epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=gen_q, max_active_queries_per_step=min(max(0, int(b["max_active_queries_per_step"])), gen_q), max_active_queries_per_generation=gen_q, max_active_queries_per_lineage=lin_q,
        active_query_ledger_baseline_ids=active_query_ledger_baseline_ids, active_query_points_per_call=int(b["active_query_points_per_call"]),
        active_query_oracle=(oracle if lin_q > 0 else None), external_proposer=external_proposer,
        concept_proposal_mode="deterministic_grammar" if transport == "zero_token" else "open_dialectical",
        concept_evolution_enabled=struct_on, concept_instantiation_enabled=struct_on, concept_refutation_cascade_enabled=True, retrospective_relifting_enabled=struct_on,
        deferred_adoption_policy_version=deferred_adoption_policy_version, max_deferred_adoption_targets_per_event=max_deferred_adoption_targets_per_event,
        u4_empowered_mode=True, u4_zero_call_closure_enabled=True, u4_direct_full_theory_enabled=True, u4_partial_pooling_enabled=True), mode="learned", learned_policy=policy)
def _patch_item(*, op: str, dom: str, tgt: list[str], expr: str | None, lin: list[str], nlin: list[str], bnds: list[tuple[str, float, float]],
                claim: str, allow_c: bool, guard: list[dict[str, Any]] | None = None, cspec: dict[str, Any] | None = None, gid: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"operation": op, "target_node_ids": tgt, "domain": dom, "proposed_expression": expr, "linear_parameters": lin, "nonlinear_parameters": nlin,
                         "parameter_constraints": [{"param": p, "low": lo, "high": hi} for p, lo, hi in bnds], "basis_terms": [], "proposed_guard": guard,
                         "requested_dependencies": [], "feature_role_map": [], "claim": claim, "falsifiable_predictions": [{"regime": "public_in_scope", "expected_behavior": claim}], "compound_group_id": gid}
    if allow_c: d["concept_spec"] = cspec
    return d
def make_u4_mock_response_fn(*, allow_concept_invention: bool) -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    def _mock(sandbox_dir: Path, _host_ctx: dict[str, Any]) -> dict[str, Any]:
        pub = json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8"))
        schema = json.loads((sandbox_dir / "patch_schema.json").read_text(encoding="utf-8"))
        cur = pub["current_observation"]
        verify_sandbox_isolation(sandbox_dir, current_step_index=int(cur["step_index"]), extra_forbidden_strings=U4_CANARY_FORBIDDEN_STRINGS)
        dom, fnames = str(cur["domain"]), [str(f) for f in cur["feature_names"]]
        x_b, y_b = [np.asarray(cur["x_rows"], dtype=float)], [np.asarray(cur["y_values"], dtype=float)]
        for h in pub.get("historical_prefix_summary", []):
            if str(h.get("domain")) == dom and h.get("x_preview_rows"):
                x_b.append(np.asarray(h["x_preview_rows"], dtype=float))
                y_b.append(np.asarray(h["y_preview_values"], dtype=float))
        x_all, y_all, tol_c = np.vstack(x_b), np.concatenate(y_b), float(cur["tolerance"])
        cur_dom_ids = list((pub.get("routing_hints") or {}).get("current_domain_active_node_ids") or [])
        op_dom, tgt_ids = ("Generalize", cur_dom_ids[:1]) if cur_dom_ids else ("Specialize", [])
        wide_guard = None if cur_dom_ids else [{"field": fnames[0], "op": ">=", "value": -1000.0}]
        patches: list[dict[str, Any]] = []
        if "ctx_t" in fnames and len(fnames) >= 3:
            c_idx, (u_f, z_f) = fnames.index("ctx_t"), [f for f in fnames if f != "ctx_t"][:2]
            if len(x_b) >= 2:
                patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=f"((p0 + p1 * ctx_t) * maximum({u_f}, 0.0)) / (1.0 + p2 * maximum({u_f}, 0.0)) + (p3 + p4 * ctx_t) * {z_f} + p5",
                                           lin=["p0", "p1", "p3", "p4", "p5"], nlin=["p2"], bnds=[("p2", 0.05, 8.0)], claim=f"Public time-varying law on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
            else:
                x_cur = np.asarray(cur["x_rows"], dtype=float)
                t_guard = None if cur_dom_ids else [{"field": "ctx_t", "op": ">=", "value": round(float(np.min(x_cur[:, c_idx])) - 0.08, 4)}, {"field": "ctx_t", "op": "<=", "value": round(float(np.max(x_cur[:, c_idx])) + 0.08, 4)}]
                patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=f"p0 * (maximum({u_f}, 0.0) / (1.0 + p1 * maximum({u_f}, 0.0))) + p2 * {z_f} + p3",
                                           lin=["p0", "p2", "p3"], nlin=["p1"], bnds=[("p1", 0.05, 8.0)], claim=f"Public era window law on {dom}", allow_c=allow_concept_invention, guard=t_guard))
        else:
            f0, f1 = fnames[0], fnames[1] if len(fnames) > 1 else fnames[0]
            cond_0 = float(np.min(x_all[:, 0])) >= -1e-6 and (x_all.shape[1] < 2 or float(np.min(x_all[:, 1])) < -0.05 or float(np.max(x_all[:, 0])) >= float(np.max(x_all[:, 1])))
            u_idx, z_idx, u_f, z_f = (0, (1 if len(fnames) > 1 else 0), f0, f1) if cond_0 else (1, 0, f1, f0)
            u_vec, z_vec = np.maximum(x_all[:, u_idx], 0.0), x_all[:, z_idx]
            high_u, u_pos = float(np.max(u_vec)) > 2.15, f"maximum({u_f}, 0.0)"
            def _cls_rmse(tag: str) -> tuple[float, bool]:
                best_r, best_rat = float("inf"), True
                use_h = high_u and len(y_all) >= 5
                for sv in (0.88, 1.0, 1.15):
                    us = sv * u_vec
                    for is_r, cr in ((True, us / (1.0 + 1.15 * us)), (False, np.tanh(0.95 * us))):
                        h_t = np.maximum(us - 2.05, 0.0) ** 2 if tag != "even" else np.maximum(us - 2.05, 0.0)
                        z_t = us * z_vec if tag != "even" else us * (z_vec ** 2)
                        cols = [cr, *([h_t] if use_h else []), z_t, *([np.maximum(z_vec - 0.15, 0.0) * (us ** 2)] if (tag == "exc" and len(y_all) >= 6) else []), np.ones_like(y_all)]
                        mat = np.column_stack(cols)
                        rv = float(np.sqrt(np.mean((y_all - mat @ np.linalg.lstsq(mat, y_all, rcond=None)[0]) ** 2)))
                        if rv < best_r:
                            best_r, best_rat = rv, is_r
                return best_r, best_rat
            is_sparse = len(y_all) <= 5
            r_odd, use_rat = _cls_rmse("odd")
            r_even, use_rat_e = _cls_rmse("even")
            r_exc, _ = _cls_rmse("exc")
            is_even_dom = (not is_sparse) and (r_even + 0.12 * tol_c < r_odd) and (r_even < 1.65 * tol_c)
            is_odd_dom = (not is_sparse) and (not is_even_dom) and (r_odd < 1.65 * tol_c)
            is_exc_dom = (not is_sparse) and (not is_odd_dom) and (not is_even_dom) and (r_exc < 1.50 * tol_c)
            if is_even_dom:
                use_rat = use_rat_e
            c_core, d_core = ("(maximum(__a0, 0.0) / (1.0 + k_b * maximum(__a0, 0.0)))", f"({u_pos} / (1.0 + p1 * {u_pos}))") if use_rat else ("tanh(k_b * maximum(__a0, 0.0))", f"tanh(p1 * {u_pos})")
            active_cids = {str(c["concept_id"]): c for c in pub.get("active_concepts", [])}
            if allow_concept_invention and (is_odd_dom or is_even_dom):
                cid_f = "c_u4_k0" if is_odd_dom else "c_u4_k1"
                z_ir = "k_m * maximum(__a0, 0.0) * __a1" if is_odd_dom else "k_m * maximum(__a0, 0.0) * (__a1 ** 2)"
                h_ir = "- k_g * (maximum(__a0 - k_c, 0.0) ** 2)" if is_odd_dom else "+ k_g * maximum(__a0 - k_c, 0.0)"
                cspec_hi = {"concept_id": cid_f, "input_roles": ["__a0", "__a1"], "output_role": "y", "body_ir": f"{c_core} {h_ir} + {z_ir}", "parameter_names": ["k_b", "k_g", "k_c", "k_m"],
                            "parameter_constraints": [{"param": "k_b", "low": 0.2, "high": 4.0}, {"param": "k_g", "low": 0.0, "high": 3.0}, {"param": "k_c", "low": 0.9, "high": 3.8}, {"param": "k_m", "low": -3.0, "high": 3.0}], "dependency_concept_versions": [], "applicability_guard": None}
                c_expr = f"loc_a * {cid_f}(loc_s * {u_pos}, {z_f}) + loc_c"
                if cid_f not in active_cids:
                    cspec_use = cspec_hi if high_u else {**cspec_hi, "body_ir": f"{c_core} + {z_ir}", "parameter_names": ["k_b", "k_m"], "parameter_constraints": [cspec_hi["parameter_constraints"][0], cspec_hi["parameter_constraints"][3]]}
                    patches.append(_patch_item(op="InventOperator", dom=dom, tgt=tgt_ids, expr=c_expr, lin=["loc_a", "loc_c"], nlin=["loc_s"], bnds=[("loc_s", 0.2, 4.0)], claim=f"Public shared operator on {dom}", allow_c=True, cspec=cspec_use))
                elif high_u and "k_g" not in list(active_cids[cid_f].get("parameter_names") or ()):
                    patches.append(_patch_item(op="InventOperator", dom=dom, tgt=tgt_ids, expr=(None if cur_dom_ids else c_expr), lin=([] if cur_dom_ids else ["loc_a", "loc_c"]), nlin=([] if cur_dom_ids else ["loc_s"]), bnds=([] if cur_dom_ids else [("loc_s", 0.2, 4.0)]), claim=f"Public wide-range operator on {dom}", allow_c=True, cspec=cspec_hi))
            lp_h, nlp_h, b_h = ((["p0", "p2", "p4", "p5"], ["p1", "p3"], [("p1", 0.2, 4.0), ("p3", 0.9, 3.8)]) if high_u else (["p0", "p2", "p3"], ["p1"], [("p1", 0.2, 4.0)]))
            if is_odd_dom:
                expr_odd = f"p0 * {d_core} + p2 * (maximum({u_pos} - p3, 0.0) ** 2) + p4 * {u_pos} * {z_f} + p5" if high_u else f"p0 * {d_core} + p2 * {u_pos} * {z_f} + p3"
                patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=expr_odd, lin=lp_h, nlin=nlp_h, bnds=b_h, claim=f"Public odd law on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
            elif is_even_dom:
                expr_ev = f"p0 * {d_core} + p2 * maximum({u_pos} - p3, 0.0) + p4 * {u_pos} * ({z_f} ** 2) + p5" if high_u else f"p0 * {d_core} + p2 * {u_pos} * ({z_f} ** 2) + p3"
                patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=expr_ev, lin=lp_h, nlin=nlp_h, bnds=b_h, claim=f"Public even law on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
            elif is_exc_dom:
                if allow_concept_invention and "c_u4_k0" in active_cids:
                    patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=f"loc_a * c_u4_k0(loc_s * {u_pos}, {z_f}) + loc_d * maximum({z_f} - 0.15, 0.0) * ({u_pos} ** 2) + loc_c",
                                               lin=["loc_a", "loc_d", "loc_c"], nlin=["loc_s"], bnds=[("loc_s", 0.2, 4.0)], claim=f"Public concept exception branch on {dom}", allow_c=True, guard=wide_guard))
                ex_fb = (f"p0 * {d_core} + p2 * (maximum({u_pos} - p3, 0.0) ** 2) + p4 * {u_pos} * {z_f} + p5 * maximum({z_f} - 0.15, 0.0) * ({u_pos} ** 2) + p6" if high_u
                         else f"p0 * {d_core} + p2 * {u_pos} * {z_f} + p3 * maximum({z_f} - 0.15, 0.0) * ({u_pos} ** 2) + p4")
                patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=ex_fb, lin=(["p0", "p2", "p4", "p5", "p6"] if high_u else ["p0", "p2", "p3", "p4"]),
                                           nlin=(["p1", "p3"] if high_u else ["p1"]), bnds=([("p1", 0.2, 4.0), ("p3", 0.9, 3.8)] if high_u else [("p1", 0.2, 4.0)]),
                                           claim=f"Public branch fork on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
            else:
                if is_sparse and allow_concept_invention and "c_u4_k0" in active_cids:
                    patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=f"loc_a * c_u4_k0(loc_s * {u_pos}, {z_f}) + loc_c", lin=["loc_a", "loc_c"], nlin=["loc_s"], bnds=[("loc_s", 0.2, 4.0)], claim=f"Public sparse shared law on {dom}", allow_c=True, guard=wide_guard))
                for ex_nov, p_b in ((f"p0 * sin(p1 * {u_pos}) * exp(-0.22 * {u_pos}) + p2 * {z_f} + p3", (0.6, 3.4)), (f"p0 * {u_pos} * exp(-p1 * {u_pos}) + p2 * {z_f} + p3", (0.25, 2.8))):
                    patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=ex_nov, lin=["p0", "p2", "p3"], nlin=["p1"], bnds=[("p1", p_b[0], p_b[1])], claim=f"Public wave/surge law on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
        structured = {"scientific_rationale": f"Public synthesis for {dom} step {cur['step_index']}.", "patches": patches[:4]}
        if not _matches_output_schema(structured, schema):
            raise AssertionError(f"Mock U4 patch portfolio failed output schema on {dom}")
        return {"patches": structured["patches"], "usage": {"prompt_tokens": 900 + 25 * len(pub.get("historical_prefix_summary", [])), "cached_tokens": 200 if pub.get("historical_prefix_summary") else 0, "completion_tokens": 180}}
    return _mock
class U4JournaledProposer(IsolatedGPTTheoryProposer):
    def __init__(self, *, stream_key: str, allow_concept_invention: bool, transport: str, model: str = "gpt-6.2-astra", reasoning_effort: str = "high",
                 timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS, max_calls_per_lineage: int = DEFAULT_MAX_CALLS_PER_LINEAGE, max_retries: int = 1, max_patches: int = 4,
                 use_bwrap_isolation: bool = True, out_dir: Path | None = None, run_nonce: str = "u4_default",
                 mock_response_fn: Callable[[Path, dict[str, Any]], Any] | None = None, extra_forbidden_strings: Sequence[str] = (),
                 context_policy_version: str = "legacy_full_v1", proposal_context_token_budget: int = 15000) -> None:
        self.stream_key, self.max_calls_per_lineage, self.budget_exhaustion, self._mock_unk = str(stream_key), max(0, int(max_calls_per_lineage)), None, False
        self.calls_dir = (Path(out_dir) / "checkpoints" / "calls" / self.stream_key) if out_dir is not None else None
        self.retry_limit = max_retries
        self.orphan_intent = False
        prior: list[dict[str, Any]] = []
        if self.calls_dir is not None:
            self.calls_dir.mkdir(parents=True, exist_ok=True)
            prior = [read_json_checkpoint(p) for p in sorted(self.calls_dir.glob("c*.json"))]
            attempts = {(r["call_uuid"], a.get("attempt_uuid")) for r in prior for a in r["attempt_receipts"]}
            paths = [*(self.calls_dir / "intents").glob("*.json"), *(Path(out_dir) / "raw_events" / self.stream_key).glob("*.json")]
            self.orphan_intent = any((i.get("call_uuid"), i.get("attempt_uuid")) not in attempts for i in map(read_json_checkpoint, paths))
        base_ops = tuple(op for op in M11_ACTION_SPACE if op not in {"AcquireObservation", "InventOperator"} and (allow_concept_invention or op != "Unify"))
        ops = tuple(dict.fromkeys((*base_ops, "InventOperator") if allow_concept_invention else base_ops))
        raw_fn = (mock_response_fn or make_u4_mock_response_fn(allow_concept_invention=allow_concept_invention)) if transport == "mock" else None
        def _wrapped_mock(sdir: Path, pctx: dict[str, Any]) -> Any:
            resp = raw_fn(sdir, pctx)  # type: ignore[misc]
            if isinstance(resp, dict) and (("usage" in resp and resp["usage"] is None) or resp.get("usage_known") is False):
                self._mock_unk = True
            return resp
        forb = tuple(dict.fromkeys([*U4_CANARY_FORBIDDEN_STRINGS, *(str(s) for s in extra_forbidden_strings if s)]))
        super().__init__(attempt_intent_callback=self._save_intent, extra_codex_args=u4_transport.U4_CODEX_EXTRA_ARGS,
            arm="FullHegel" if allow_concept_invention else "EqualExprLocal", allowed_operations=ops, allow_concept_invention=allow_concept_invention, model=model, reasoning_effort=reasoning_effort,
            timeout_seconds=timeout_seconds, max_retries=max_retries, max_patches=max_patches, run_id=hashlib.sha256(f"{run_nonce}:{stream_key}".encode("utf-8")).hexdigest()[:16],
            use_bwrap_isolation=use_bwrap_isolation, canary_forbidden_strings=forb, mock_response_fn=(_wrapped_mock if raw_fn is not None else None),
            mode="mock" if transport == "mock" else "live", pause_on_infra_failure=True,
            raw_events_dir=(Path(out_dir) / "raw_events" / self.stream_key) if out_dir is not None else None,
            prior_call_receipts=prior, dialectical_context=True, generation_context=True, u4_empowered_context=True,
            context_policy_version=context_policy_version, proposal_context_token_budget=proposal_context_token_budget)
    def _save_intent(self, intent):
        if self.calls_dir:
            path = self.calls_dir / "intents" / f"i{intent['call_seq']:04d}_{intent.get('attempt_index', 0)}.json"
            write_json_checkpoint(path, intent, allow_nan=False)
    def _persist_new_receipts(self, start_idx: int) -> None:
        if self._mock_unk and len(self.call_receipts) > start_idx:
            last = self.call_receipts[-1]
            if isinstance(last, ProposerCallReceipt): self.call_receipts[-1] = replace(last, status="unknown_usage", usage_known=False, usage_unknown_attempt_count=max(1, last.usage_unknown_attempt_count))
            self._mock_unk = False
        if self.calls_dir is not None:
            for rec in self.call_receipts[start_idx:]:
                d = rec.to_dict() if isinstance(rec, ProposerCallReceipt) else dict(rec)
                if not (path := self.calls_dir / f"c{d['call_seq']:04d}.json").exists():
                    write_json_checkpoint(path, d, base=path, allow_nan=False)
    def __call__(self, public_state: Any, obs: WorldObservation, diagnosis: Any, blanket: Any = None) -> list[Any]:
        if self.orphan_intent or any((not r.usage_known) or r.usage_unknown_attempt_count > 0 for r in self.call_receipts):
            self.budget_exhaustion = "unknown_usage_unbounded"
            return []
        completed, bundle = self.find_completed_call(public_state, obs, diagnosis, blanket)
        if completed and completed.request_sha256 != bundle["req_sha"]: completed = None
        if any(_isolation_failed(r.to_dict(), self.mode) for r in self.call_receipts): return []
        left = _attempts_left(self.call_receipts, self.max_calls_per_lineage, self.retry_limit)
        self.max_retries = min(self.retry_limit, max(0, left - 1))
        if completed is None and (len(self.call_receipts) >= self.max_calls_per_lineage or left <= 0):
            self.budget_exhaustion = "max_calls_per_lineage_exhausted"
            return []
        before = len(self.call_receipts)
        try:
            out = super().__call__(public_state, obs, diagnosis, blanket, _prepared_request=(completed, bundle))
        finally:
            self._persist_new_receipts(before)
        if any((not r.usage_known) or r.usage_unknown_attempt_count > 0 for r in self.call_receipts):
            self.budget_exhaustion = "unknown_usage_unbounded"
        return out
def _receipt_count(th, kind): return th.verification_receipts.counts().get(kind, 0)
def _format_ledger(raw_calls: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    agg = cost_policy.aggregate_call_usages([dict(c) for c in raw_calls], deduplicate_uuid=True)
    tenths = int(agg["scope1_v2_known_tenths"])
    return {**agg, "scope1_v2_known": round(tenths / 10.0, 1), "scope1_v2_display": f"{tenths // 10}.{tenths % 10}"}
def _upsert_mech_node(th: GlobalTheoryState, nid: str, dom: str, expr: str, lin_p: Sequence[str], nlin_p: Sequence[str], params: Mapping[str, float], bcv: Mapping[str, int] | None = None, constraints=None, role_map: Mapping[str, str] | None = None) -> None:
    meta: dict[str, Any] = {"symbolic_mechanism": SymbolicMechanism(expression=expr, linear_parameters=tuple(lin_p), nonlinear_parameters=tuple(nlin_p), parameter_constraints={k: v for k, v in (constraints or {}).items() if k in params}, parameter_values={k: float(v) for k, v in params.items()}).to_dict()}
    if bcv: meta["bound_concept_versions"] = dict(bcv)
    th.upsert_node(TheoryNode(node_id=nid, domain=dom, layer_role="mid_mechanism", claim=expr, feature_role_map=dict(role_map or {}), metadata=meta))
def _calibrate_theory_slice_readonly(theory: GlobalTheoryState, cal_obs: WorldObservation, *, allow_concepts: bool, fit_fn=None) -> GlobalTheoryState:
    fit_fn = fit_fn or fit_symbolic_regularized
    th_c = _light_structural_clone(theory)
    fnames, x_mat, y_vec = cal_obs.feature_names, np.asarray(cal_obs.x_rows, dtype=float), np.asarray(cal_obs.y_values, dtype=float)
    n_rows, tol, sigma = len(cal_obs.x_rows), max(float(cal_obs.tolerance), 1e-6), max(compute_observation_noise_scale(cal_obs), 1e-6)
    cands, c_idx = [], th_c.active_concept_index()
    score_fn = lambda r, k: (r / tol) ** 2 + 0.03 * max(k, 1) / max(n_rows, 1)
    def record(fit, node_args, concept_update=None):
        reg = {**c_idx, concept_update[0].concept_id: replace(concept_update[0], version=concept_update[1], parameter_values=concept_update[2])} if concept_update else c_idx
        if u4_transport.strict_expression_valid_on_box(node_args[2], fnames, x_mat, fit["params"], role_map=(node_args[8] if len(node_args) > 8 else None), concept_registry=reg): cands.append((score_fn(float(fit["rmse"]), int(fit["effective_dof"])), float(fit["rmse"]), (node_args, concept_update)))
    def _safe_fit(*args, **kwargs):
        try: return fit_fn(*args, **kwargs)
        except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError): return {"ok": False}
    if allow_concepts:
        for cid, c_obj in list(c_idx.items())[:4]:
            arity = len(c_obj.input_roles)
            orders = [fnames[:arity], *(([(fnames[1], fnames[0])] if arity == 2 and len(fnames) >= 2 and float(np.min(x_mat[:, 1])) >= -0.05 else []))]
            for ord_f in orders:
                args_s = ", ".join(f"loc_s * maximum({f}, 0.0)" if idx == 0 else f for idx, f in enumerate(ord_f))
                expr, c_p, loc_p = f"loc_a * {cid}({args_s}) + loc_c", tuple(c_obj.parameter_names), ("loc_s", "loc_a", "loc_c")
                bnds = {**c_obj.parameter_constraints, "loc_s": (0.35, 2.5), "loc_a": external._DEFAULT_BOUNDS["loc_a"], "loc_c": external._DEFAULT_BOUNDS["loc_c"]}
                a0, c0 = 1.0, 0.0
                try:
                    env0 = {f: x_mat[:, idx] for idx, f in enumerate(fnames)}
                    g0 = np.asarray(np.broadcast_to(evaluate_basis_term(f"{cid}({args_s})", {**env0, **c_obj.parameter_values, "loc_s": 1.0}, strict=True, concept_registry=c_idx), y_vec.shape), dtype=float)
                    if np.all(np.isfinite(g0)) and float(np.std(g0)) > 1e-8:
                        sol0 = np.linalg.lstsq(np.column_stack([g0, np.ones_like(g0)]), y_vec, rcond=None)[0]
                        a0, c0 = float(np.clip(sol0[0], *bnds["loc_a"])), float(np.clip(sol0[1], *bnds["loc_c"]))
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError): pass
                init = {**c_obj.parameter_values, "loc_s": 1.0, "loc_a": a0, "loc_c": c0}
                modes = [({**c_obj.parameter_values, "loc_s": 1.0}, None, None)] if n_rows <= 3 else []
                modes.append((c_obj.parameter_values if c_p else None, {"loc_s": 1.0} if n_rows <= 4 else None, {"loc_s": 0.35} if n_rows <= 4 else None))
                if c_p and n_rows >= 4:
                    modes.append((None, {**c_obj.parameter_values, "loc_s": 1.0}, {**{p: 0.45 for p in c_p}, "loc_s": 0.35}))
                for frz, p_mean, p_prec in modes:
                    fit = _safe_fit(expr, fnames, x_mat, y_vec, (*c_p, *loc_p), param_bounds=bnds, param_init=init, prior_mean=p_mean, prior_precision_sqrt=p_prec, prior_param_names=tuple(p_mean or ()), frozen_params=frz, noise_sigma=sigma, concept_registry=c_idx, max_nfev=80, compute_support_summary=False)
                    if fit.get("ok"):
                        ver, update = int(c_obj.version), None
                        if c_p and (frz is None or any(p not in frz for p in c_p)): ver, update = ver + 1, (c_obj, ver + 1, {p: float(fit["params"][p]) for p in c_p})
                        record(fit, (f"ncal_{cal_obs.domain}", cal_obs.domain, expr, ("loc_a", "loc_c"), ("loc_s",), {k: fit["params"][k] for k in loc_p}, {cid: ver}, bnds), update)
    for item in th_c.retrieve_executable_hypotheses(cal_obs, include_archived=True, max_candidates=8)[:3]:
        nd = th_c.nodes.get(str(item.get("node_id", "")))
        sm_raw = (nd.metadata or {}).get("symbolic_mechanism") if nd is not None else None
        if not isinstance(sm_raw, dict) or any(cid in str(sm_raw.get("expression", "")) for cid in c_idx): continue
        sm = SymbolicMechanism.from_dict(sm_raw)
        rmap = {k: v for k, v in (nd.feature_role_map or {}).items() if v in fnames} if nd is not None else {}
        if all_p := tuple(dict.fromkeys([*sm.linear_parameters, *sm.nonlinear_parameters])):
            fit_d = _safe_fit(sm.expression, fnames, x_mat, y_vec, all_p, param_bounds={p: sm.parameter_constraints.get(p, (-25.0, 25.0)) for p in all_p}, param_init=sm.parameter_values, feature_role_map=rmap or None, prior_mean=sm.parameter_values, prior_precision_sqrt={p: 0.35 for p in all_p}, prior_param_names=all_p, noise_sigma=sigma, max_nfev=80, compute_support_summary=False)
            if fit_d.get("ok"): record(fit_d, (f"ncal_d_{cal_obs.domain}", cal_obs.domain, sm.expression, sm.linear_parameters, sm.nonlinear_parameters, {p: fit_d["params"][p] for p in all_p}, None, sm.parameter_constraints, rmap or None))
    if min((c[1] for c in cands), default=float("inf")) > tol and len(fnames) >= 2 and n_rows >= 2:
        d_f, z_f = (fnames[1], fnames[0]) if float(np.min(x_mat[:, 0])) < -0.05 and float(np.min(x_mat[:, 1])) >= 0.0 else (fnames[0], fnames[1])
        templates = [(f"loc_a * {d_f} + loc_b * {z_f} + loc_c", ("loc_a", "loc_b", "loc_c"), {"loc_a": 1.0, "loc_b": 0.5, "loc_c": 0.0}, None, None)]
        if n_rows >= 6:
            templates += [(f"loc_a * sin(loc_w * maximum({d_f}, 0.0)) * exp(-0.22 * maximum({d_f}, 0.0)) + loc_b * {z_f} + loc_c", ("loc_a", "loc_w", "loc_b", "loc_c"), {"loc_a": 2.0, "loc_w": 2.0, "loc_b": 0.5, "loc_c": 0.0}, {"loc_w": 2.0}, {"loc_w": 0.25}),
                          (f"loc_a * maximum({d_f}, 0.0) * exp(-loc_k * maximum({d_f}, 0.0)) + loc_b * {z_f} + loc_c", ("loc_a", "loc_k", "loc_b", "loc_c"), {"loc_a": 3.5, "loc_k": 0.9, "loc_b": -0.5, "loc_c": 0.0}, {"loc_k": 0.9}, {"loc_k": 0.25})]
        fb_bnds = dict(external._DEFAULT_BOUNDS)
        for t_expr, t_p, t_init, pm, ps in templates:
            fit_l = _safe_fit(t_expr, fnames, x_mat, y_vec, t_p, param_bounds={p: fb_bnds[p] for p in t_p}, param_init=t_init, prior_mean=pm, prior_precision_sqrt=ps, prior_param_names=tuple(pm or ()), noise_sigma=sigma, max_nfev=80, compute_support_summary=False)
            if fit_l.get("ok"):
                lin_p = tuple(p for p in t_p if p in {"loc_a", "loc_b", "loc_c"})
                record(fit_l, (f"ncal_l_{cal_obs.domain}", cal_obs.domain, t_expr, lin_p, [p for p in t_p if p not in lin_p], {p: fit_l["params"][p] for p in t_p}, None, fb_bnds))
    if not cands: return th_c
    node_args, update = min(cands, key=lambda item: (item[0], item[1]))[2]
    winner = _light_structural_clone(th_c)
    if update:
        concept, version, params = update
        winner.register_concept_node(replace(concept, version=version, parameter_values=params))
    _upsert_mech_node(winner, *node_args)
    return winner
def evaluate_nested_calibration_on_theory(theory: GlobalTheoryState, policy: LearnedRevisionPolicy, spec: U4LineageSpec, arm: str = "11_U4_FullHegel") -> dict[str, Any]:
    pre_dig, started = theory.full_checkpoint_digest(policy), time.process_time()
    work = {"fits": 0, "verifications": 0, "fit_cpu_ms": 0.0}
    def counted_fit(*args, **kwargs):
        work["fits"] += 1
        result = fit_symbolic_regularized(*args, **kwargs)
        work["fit_cpu_ms"] += result.get("fit_cpu_ms", 0.0)
        return result
    def score(task, n):
        allow = U4_HEGEL_ARM_FLAGS.get(arm, {"structure_growth": True})["structure_growth"]
        trial = _calibrate_theory_slice_readonly(theory, task.calibration_by_n[n], allow_concepts=allow, fit_fn=counted_fit)
        result = _evaluate_probes_readonly(trial, policy, task.probes, verify_digest=False)
        work["verifications"] += len(task.probes)
        return dict(result, engine_error_count=result["errors"], scientific_abstention_count=result["abstentions"])
    curve = external.nested_calibration_curve(spec, score)
    if theory.full_checkpoint_digest(policy) != pre_dig: raise U4ProtocolError("Nested calibration mutated terminal state digest!")
    work["cpu_ms"] = (time.process_time() - started) * 1000
    return dict(curve, non_llm_work=work)
def _build_state_snapshot(theory: GlobalTheoryState, policy: LearnedRevisionPolicy) -> dict[str, Any]:
    active_nodes = [{"node_id": nd.node_id, "domain": nd.domain, "layer_role": nd.layer_role, "version": int(nd.version),
                     "epistemic_tier": str((nd.metadata or {}).get("epistemic_tier", "local_verified")), "scope_guard": list(nd.scope_guard)}
                    for nd in sorted(theory.active_nodes(), key=lambda n: n.node_id)]
    return {"theory_sha256": theory.theory_sha256(), "policy_digest": policy.policy_digest(), "active_node_count": len(active_nodes), "active_nodes": active_nodes,
            "active_concepts": {cid: {"version": int(c.version), "body_ir": c.body_ir} for cid, c in sorted(theory.active_concept_index().items())},
            "validated_wormhole_count": sum(1 for w in theory.wormholes.values() if w.epistemic_status == "validated"), "obligation_count": len(theory.obligations)}
def _deterministic_hegel_state_digest(theory: GlobalTheoryState, policy: LearnedRevisionPolicy) -> str:
    obls = {eid: {"digest": obl.observation_digest, "status": obl.epistemic_status, "ever_validated": bool(obl.ever_validated), "path": list(obl.explanation_path),
                  "bound_nodes": dict(obl.bound_node_versions), "bound_concepts": dict(obl.bound_concept_versions)} for eid, obl in sorted(theory.obligations.items())}
    aq = {k: {"domain": v.get("domain"), "status": v.get("status"), "requested_rows": v.get("requested_rows")} for k, v in sorted(theory.active_query_ledger.items())}
    return _json_sha256({"schema_version": "u4_deterministic_hegel_digest_v1", "theory_version": int(theory.theory_version), "generation_index": int(theory.generation_index),
                         "snapshot": _build_state_snapshot(theory, policy), "archived_concepts": theory.archived_concept_snapshots, "obligations": obls,
                         "active_queries": aq, "verification_counts": theory.verification_receipts.counts(), "policy_digest": policy.policy_digest()})
def _traj_step_record(gen_idx: int, obs: WorldObservation, rep: Any, dts: list[dict[str, Any]], *, verif_ep: int = 1, fits_ep: int = 1, step_valid: bool | None = None) -> dict[str, Any]:
    dt0 = dts[0] if dts and isinstance(dts[0], dict) else {}
    return {"generation_index": int(gen_idx), "evidence_id": obs.evidence_id, "step_index": int(obs.step_index), "domain": obs.domain, "tolerance": float(obs.tolerance),
            "chosen_action": str(rep.chosen_action), "selected_meta_action": str(dt0.get("selected_meta_action", "")), "eligible_actions": list(dt0.get("eligible_actions") or ()),
            "queries_used": int(getattr(rep, "queries_used", 0) or 0), "verifier_calls": int(verif_ep), "candidate_eval_calls": int(fits_ep),
            "step_validated": bool(rep.contradiction_resolved) if step_valid is None else bool(step_valid), "contradiction_resolved": bool(rep.contradiction_resolved),
            "executed_concept_versions": {str(k): int(v) for k, v in dict((dts[-1] if dts else {}).get("executed_concept_versions") or {}).items()},
            "executed_feature_vector": [round(float(v), 6) for v in (dt0.get("executed_feature_vector") or ())], "decision_transitions": dts}
def run_u4_hegel_stream(spec: U4LineageSpec, arm: str, *, protocol: Mapping[str, Any] | None = None, out_dir: Path | None = None, transport: str = "mock",
                        model: str = "gpt-6.2-astra", reasoning_effort: str = "high", timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
                        max_calls_per_lineage: int = DEFAULT_MAX_CALLS_PER_LINEAGE, max_retries: int = 1, use_bwrap_isolation: bool = True,
                        mock_response_fn: Callable[[Path, dict[str, Any]], Any] | None = None, account_name: str | None = None) -> dict[str, Any]:
    assert_u4_zero_leakage(spec)
    if arm not in U4_HEGEL_ARMS or transport not in {"zero_token", "mock", "live"}:
        raise ValueError(f"Invalid arm={arm!r} or transport={transport!r}")
    stream_key, proto_dict = f"{spec.lineage_id}__{arm}", dict(protocol or {})
    timeout_seconds = _validate_timeout(proto_dict.get("timeout_seconds", timeout_seconds))
    account_name = _stream_account(account_name, transport, use_bwrap_isolation, proto_dict)
    proto_dig = _json_sha256([proto_dict, spec.scoring_truth_digest()])
    stream_ckpt = (Path(out_dir) / "checkpoints" / "streams" / f"{stream_key}.json") if out_dir is not None else None
    flags = U4_HEGEL_ARM_FLAGS[arm]
    budget = {**U4_BUDGET_DEFAULTS, "max_calls_per_lineage": int(max_calls_per_lineage), "max_retries": int(max_retries), **(proto_dict.get("budget") or {})}
    if "max_active_queries_per_lineage" in proto_dict and "max_active_queries_per_lineage" not in (proto_dict.get("budget") or {}):
        budget["max_active_queries_per_lineage"] = int(proto_dict["max_active_queries_per_lineage"])
    lin_q, pts = max(0, int(budget["max_active_queries_per_lineage"])), int(budget["active_query_points_per_call"])
    oracle = spec.online_oracle(lin_q, pts) if lin_q > 0 else None
    if paused := _disk_pause(out_dir, spec, arm, account_name, transport, budget["max_calls_per_lineage"], budget["max_retries"]): return paused
    proposer = None if transport == "zero_token" else U4JournaledProposer(
        stream_key=stream_key, allow_concept_invention=flags["structure_growth"], transport=transport, model=model, reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds, max_calls_per_lineage=int(budget["max_calls_per_lineage"]), max_retries=int(budget["max_retries"]),
        max_patches=int(budget["max_patches"]), use_bwrap_isolation=use_bwrap_isolation, out_dir=out_dir,
        run_nonce=str(proto_dict.get("run_nonce", "u4_run")), mock_response_fn=mock_response_fn, extra_forbidden_strings=external.u4_lineage_forbidden_strings(spec))
    if stream_ckpt is not None and stream_ckpt.exists() and not (proposer and proposer.orphan_intent):
        cached = read_json_checkpoint(stream_ckpt)
        if isinstance(cached, dict) and cached.get("protocol_digest") == proto_dig and cached.get("status") == "completed":
            return dict(cached["result"])
    state, policy, current_gen = GlobalTheoryState(), build_u4_calibrated_initial_policy(), 0
    state.lineage_id, state.generation_index = spec.lineage_id, 0
    eng, t0_cpu = make_u4_hegel_engine(arm, policy, oracle=oracle, external_proposer=proposer, transport=transport, budget=budget), time.process_time()
    public_trajectory, episode_timeline, blanket_ratios, domain_hist_utils = [], [], [], {}
    structural_revisions = total_abstentions = total_errors = blanket_failures = 0
    ep_probe_records, observed = [], []
    status = "completed"
    for ep in spec.episodes:
        if proposer and proposer.orphan_intent:
            status = "paused_unknown_usage"
            break
        if int(ep.generation_index) > current_gen:
            if flags["policy_learning"] and public_trajectory:
                policy = update_policy_from_generation_trajectories(policy, [{"trajectory_id": stream_key, "split": "public", "steps": list(public_trajectory)}], delayed_reuse_weight=0.5)
            current_gen = state.generation_index = int(ep.generation_index)
            rem_lin_q = max(0, lin_q - (int(oracle.calls_used) if oracle is not None else 0))
            eng = make_u4_hegel_engine(arm, policy, oracle=oracle, external_proposer=proposer, transport=transport,
                                       budget={**budget, "max_active_queries_per_generation": min(int(budget["max_active_queries_per_generation"]), rem_lin_q), "max_active_queries_per_lineage": rem_lin_q},
                                       active_query_ledger_baseline_ids=frozenset(state.active_query_ledger))
        pred_step, pre_state = 4 * int(ep.episode_index), state.clone(purpose="revision_candidate")
        exp_before, cand_before, q_before = _receipt_count(state, "explain_obligation"), _receipt_count(state, "candidate_eval"), set(state.active_query_ledger)
        rep = None
        try:
            for obs in ep.observations:
                observed.append(obs)
                if oracle: oracle.reveal_observation(obs)
                with _account_env_context(account_name):
                    rep = eng.hegel_step(state, obs)
        except InfraExecutionPausedError:
            status = "paused_cli_failure"
            break
        if proposer is not None and any((not r.usage_known) or r.usage_unknown_attempt_count > 0 for r in proposer.call_receipts):
            status = "paused_unknown_usage"
            break
        if proposer and any(_isolation_failed(r.to_dict(), transport) for r in proposer.call_receipts):
            status = "paused_isolation_failure"
            break
        assert rep is not None
        calls_ep = sum(r.evidence_id in {o.evidence_id for o in ep.observations} for r in proposer.call_receipts) if proposer else 0
        verif_ep, fits_ep = _receipt_count(state, "explain_obligation") - exp_before, _receipt_count(state, "candidate_eval") - cand_before
        q_ep = sum(1 for qid in (set(state.active_query_ledger) - q_before) if state.active_query_ledger[qid].get("status") == "succeeded")
        dts = [deepcopy(d) for d in (getattr(rep, "decision_transitions", None) or ())]
        for dt_item in dts:
            if isinstance(dt_item, dict) and isinstance(dt_item.get("actual_action_cost"), dict):
                dt_item["actual_action_cost"].pop("elapsed_ms", None)
        dt0 = dts[0] if dts and isinstance(dts[0], dict) else {}
        elig_actions, pol_sel = list(dt0.get("eligible_actions") or ()), str(dt0.get("policy_selected_action") or dt0.get("selected_meta_action") or "ExploreStructure")
        v_ratio: float | None = None
        if len(pre_state.obligations) > 0 and rep.chosen_action not in {"Reuse", "NoChange"}:
            if len(spec.episodes) <= 12 or int(ep.episode_index) in {1, len(spec.episodes) // 2, len(spec.episodes) - 1}:
                b_aud = audit_blanket_with_fault_injection(_light_structural_clone(pre_state), _light_structural_clone(state), fault_mode="none")
                blanket_failures += int(not b_aud.get("audit_passed"))
                v_ratio = round(float(b_aud["v_blanket_over_v_full"]), 6) if (b_aud.get("audit_passed") and b_aud.get("v_blanket_over_v_full") is not None) else None
            else:
                tb = DynamicRevisionBlanket.compute_candidate_blanket(pre_state, state)
                v_ratio = round(len(tb.obligations_to_reverify) / float(len(pre_state.obligations)), 6)
            if v_ratio is not None: blanket_ratios.append(v_ratio)
        last_obs = ep.observations[-1]
        step_valid = bool(rep.contradiction_resolved and math.isfinite(float(rep.final_rmse)) and float(rep.final_rmse) <= float(last_obs.tolerance) + 1e-9)
        public_trajectory.append(_traj_step_record(ep.generation_index, last_obs, rep, dts, verif_ep=verif_ep, fits_ep=fits_ep, step_valid=step_valid))
        scored = _evaluate_probes_readonly(state, policy, (*ep.eval_probes, *ep.retention_probes), verify_digest=False)
        structural_revisions += int(pre_state.theory_sha256() != scored["producing_state_digest"])
        total_abstentions += scored["abstentions"]
        total_errors += scored["errors"]
        probes = list(scored["per_probe"].values())
        gate_passed = any((dt.get("zero_call_gate") or {}).get("passed") is True or dt.get("zero_call_gate_passed") is True for dt in dts)
        ep_probe_records.append((ep.episode_index, probes))
        for pr_meta in probes:
            domain_hist_utils.setdefault((pr_meta["domain"], pr_meta["probe_kind"]), []).append((int(ep.episode_index), float(pr_meta["utility"])))
        episode_timeline.append({"episode_index": int(ep.episode_index), "generation_index": int(ep.generation_index), "domain": last_obs.domain,
            "observation_time_step": pred_step, "revision_time_step": pred_step + 1, "prediction_time_step": pred_step + 2, "scoring_time_step": pred_step + 3,
            "state_version": int(state.theory_version), "producing_state_version": int(state.theory_version), "producing_state_digest": scored["producing_state_digest"], **external.episode_prediction_digests(probes), "step_valid": step_valid,
            "episode_utility": external.probe_utility(probes[:len(ep.eval_probes)]), "retention_utility": external.probe_utility(probes[len(ep.eval_probes):]), "zero_call_gate_passed": gate_passed, "zero_call_closed": bool(calls_ep == 0 and step_valid and gate_passed),
            "eligible_actions": elig_actions, "policy_selected_action": pol_sel, "authorized_action": str(dt0.get("authorized_action") or pol_sel),
            "executed_action": str(dt0.get("executed_action") or rep.chosen_action), "override_reason": str(dt0.get("override_reason") or ""),
            "llm_calls_in_episode": calls_ep, "active_queries_in_episode": q_ep, "fits_in_episode": fits_ep, "verifications_in_episode": verif_ep, "v_blanket_over_v_full": v_ratio})
    if status == "completed" and flags["policy_learning"] and public_trajectory:
        policy = update_policy_from_generation_trajectories(policy, [{"trajectory_id": stream_key, "split": "public", "steps": list(public_trajectory)}], delayed_reuse_weight=0.5)
    raw_receipts = [{**(r.to_dict() if isinstance(r, ProposerCallReceipt) else dict(r)), "lineage_id": spec.lineage_id, "arm_label": arm} for r in (proposer.call_receipts if proposer is not None else ())]
    if (unknown_cnt := sum(1 for r in raw_receipts if (not bool(r.get("usage_known", True))) or int(r.get("usage_unknown_attempt_count", 0) or 0) > 0)) > 0:
        status = "paused_unknown_usage"
    if any(_isolation_failed(r, transport) for r in raw_receipts): status = "paused_isolation_failure"
    term_eval = _evaluate_probes_readonly(state, policy, spec.terminal_probes, verify_digest=True) if status == "completed" else {"utility": None, "per_probe": {}, "abstentions": 0, "errors": 0}
    nested_curve = evaluate_nested_calibration_on_theory(state, policy, spec, arm=arm) if status == "completed" else {}
    total_errors += term_eval["errors"] + nested_curve.get("engine_error_count", 0)
    total_abstentions += term_eval["abstentions"] + nested_curve.get("scientific_abstention_count", 0)
    if total_errors and status == "completed": status = "engine_contract_error"
    sel_metrics = external._compute_selective_propagation_metrics(spec, term_eval["per_probe"].values(), ep_probe_records) if status == "completed" else {}
    ep_utils = [float(e["episode_utility"]) for e in episode_timeline if e["episode_utility"] is not None]
    ret_utils = [float(e["retention_utility"]) for e in episode_timeline if e["retention_utility"] is not None]
    forgetting_drop = 0.0
    for seq_u in domain_hist_utils.values():
        peak = -1.0
        for _, u_v in seq_u:
            forgetting_drop = max(forgetting_drop, peak - u_v)
            peak = max(peak, u_v)
    q_attempts = list(state.active_query_ledger.values())
    q_succ = sum(1 for q in q_attempts if q.get("status") == "succeeded")
    zc_rate = round(sum(1 for e in episode_timeline if e["zero_call_closed"]) / len(episode_timeline), 6) if episode_timeline else 0.0
    tok_est = estimate_serialized_prefix_tokens(observed)
    nested_work = nested_curve.get("non_llm_work", {})
    non_llm_work = {**nested_work, **{k: nested_work.get(k, 0) + sum(e[f"{k}_in_episode"] for e in episode_timeline) for k in ("fits", "verifications")},
                    "cpu_ms": round((time.process_time() - t0_cpu) * 1000, 3), "actual_prompt_tokens_sent": sum(r["prompt_tokens"] for r in raw_receipts), "serialized_prefix_tokens": int(tok_est["approx_bpe_tokens"]), "serialized_prefix_token_details": tok_est,
                    "v_blanket_over_v_full": round(float(np.mean(blanket_ratios)), 6) if blanket_ratios else None, "active_query_attempts": len(q_attempts),
                    "active_query_succeeded": q_succ, "active_query_failed": len(q_attempts) - q_succ,
                    "active_query_rows_requested": sum(int(q.get("requested_rows", 0) or 0) for q in q_attempts),
                    "successful_zero_call_closure_rate": zc_rate, "budget_exhaustion": getattr(proposer, "budget_exhaustion", None)}
    result: dict[str, Any] = {
        "lineage_id": spec.lineage_id, "arm": arm, "is_online": True, "status": status, "assigned_account": account_name,
        "structural_revision_count": structural_revisions, "online_utility_mean_exact": external.exact_mean(ep_utils) if status == "completed" else None,
        "online_utility_mean": round(float(np.mean(ep_utils)), 6) if (status == "completed" and ep_utils) else None,
        "terminal_utility": term_eval["utility"] if status == "completed" else None, "historical_retention_mean": round(float(np.mean(ret_utils)), 6) if ret_utils else None,
        "forgetting_max_drop": round(float(forgetting_drop), 6), "selective_propagation_metrics": sel_metrics, "nested_calibration_curve": nested_curve,
        "episode_timeline": episode_timeline, "successful_zero_call_closure_rate": zc_rate, "call_ledger": _format_ledger(raw_receipts),
        "non_llm_work": non_llm_work, "final_state_digest": _deterministic_hegel_state_digest(state, policy), "state_snapshot": _build_state_snapshot(state, policy),
        "raw_call_receipts": raw_receipts, "engine_error_count": int(total_errors), "scientific_abstention_count": int(total_abstentions), "blanket_audit_failures": blanket_failures, "unknown_usage_count": int(unknown_cnt) + int(bool(proposer and proposer.orphan_intent))}
    if stream_ckpt is not None and status == "completed":
        write_json_checkpoint(stream_ckpt, {"protocol_digest": proto_dig, "status": status, "result": result}, base=stream_ckpt, allow_nan=False)
    return result
def run_u4_do_pi_intervention(spec: U4LineageSpec, state: GlobalTheoryState, *, episode_index: int, pi_a: LearnedRevisionPolicy, pi_b: LearnedRevisionPolicy, budget_overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    pre_dig, ep, b_cfg, outcomes = str(state.full_checkpoint_digest(pi_a)), spec.episodes[int(episode_index)], {**U4_BUDGET_DEFAULTS, **(dict(budget_overrides) if budget_overrides else {})}, {}
    for label, pol in (("pi_a", pi_a), ("pi_b", pi_b)):
        th_c, pol_c, q_cap = state.clone(purpose="isolated_branch"), LearnedRevisionPolicy.from_dict(pol.to_dict()), int(b_cfg["max_active_queries_per_lineage"])
        orc_c = spec.online_oracle(q_cap, int(b_cfg["active_query_points_per_call"]), episode_index) if q_cap > 0 else None
        rep = make_u4_hegel_engine("11_U4_FullHegel", pol_c, oracle=orc_c, transport="zero_token", budget=b_cfg, active_query_ledger_baseline_ids=frozenset(th_c.active_query_ledger)).hegel_step(th_c, ep.observations[-1])
        dt0, ev = (getattr(rep, "decision_transitions", None) or [{}])[0], _evaluate_probes_readonly(th_c, pol_c, ep.eval_probes)
        outcomes[label] = {"eligible_actions": list(dt0.get("eligible_actions") or ()), "policy_selected_action": str(dt0.get("policy_selected_action") or dt0.get("selected_meta_action") or ""),
                           "authorized_action": str(dt0.get("authorized_action") or ""), "executed_action": str(dt0.get("executed_action") or rep.chosen_action),
                           "override_reason": str(dt0.get("override_reason") or ""), "chosen_action": str(rep.chosen_action),
                           "queries_used": int(getattr(rep, "queries_used", 0) or 0), "episode_utility": float(ev["utility"] or 0.0), "post_theory_sha256": th_c.theory_sha256()}
    if str(state.full_checkpoint_digest(pi_a)) != pre_dig:
        raise U4ProtocolError("run_u4_do_pi_intervention mutated caller state!")
    return {"pi_a": outcomes["pi_a"], "pi_b": outcomes["pi_b"], "action_flipped": outcomes["pi_a"]["executed_action"] != outcomes["pi_b"]["executed_action"] or outcomes["pi_a"]["queries_used"] != outcomes["pi_b"]["queries_used"],
            "utility_delta_a_minus_b": round(outcomes["pi_a"]["episode_utility"] - outcomes["pi_b"]["episode_utility"], 6)}
def run_u4_do_h_intervention(spec: U4LineageSpec, state_with_h: GlobalTheoryState, policy: LearnedRevisionPolicy, *, generation_index: int = 1) -> dict[str, Any]:
    pre_dig, cids = str(state_with_h.full_checkpoint_digest(policy)), sorted(state_with_h.active_concept_index().keys())
    h_plus = state_with_h.clone(purpose="isolated_branch")
    h_minus = h_plus.clone_without_concepts(cids, allow_rediscovery=False)
    gen_eps, out = (spec.generation_episodes(generation_index) or spec.episodes[:2]), {}
    for tag, th_init in (("h_plus", h_plus), ("h_minus", h_minus)):
        pol_in, orc = LearnedRevisionPolicy.from_dict(policy.to_dict()), spec.online_oracle(2, 4, gen_eps[0].episode_index - 1)
        eng = make_u4_hegel_engine("11_U4_FullHegel", pol_in, oracle=orc, transport="zero_token", active_query_ledger_baseline_ids=frozenset(th_init.active_query_ledger))
        steps = []
        for ep in gen_eps:
            for obs in ep.observations:
                orc.reveal_observation(obs)
                rep = eng.hegel_step(th_init, obs)
                steps.append(_traj_step_record(ep.generation_index, obs, rep, deepcopy(rep.decision_transitions or [])))
        pol_next = update_policy_from_generation_trajectories(pol_in, [{"trajectory_id": spec.lineage_id, "split": "public", "steps": steps}])
        out[tag] = {"features": [s["executed_feature_vector"] for s in steps], "actions": [s["chosen_action"] for s in steps], "next_policy_digest": pol_next.policy_digest()}
    if str(state_with_h.full_checkpoint_digest(policy)) != pre_dig:
        raise U4ProtocolError("run_u4_do_h_intervention mutated caller state!")
    return {**out, "features_changed": out["h_plus"]["features"] != out["h_minus"]["features"], "policy_trajectory_altered": out["h_plus"]["next_policy_digest"] != out["h_minus"]["next_policy_digest"]}
def _scaled_units(values):
    fractions = [Fraction(str(v)) for v in values]
    scale = math.lcm(*(v.denominator for v in fractions))
    return [int(v * scale) for v in fractions], scale
def compute_u4_paired_contrast(vals_a: Sequence[float | Decimal], vals_b: Sequence[float | Decimal], *, estimand: str = "A - B") -> dict[str, Any]:
    if len(vals_a) != len(vals_b): raise ValueError("Paired contrast requires equal-length vectors")
    if not vals_a: return {"estimand": estimand, "n_lineages": 0, "mean": None, "mcid_005_supported": False}
    units, scale = _scaled_units([*vals_a, *vals_b])
    n = len(vals_a)
    deltas = [a - b for a, b in zip(units[:n], units[n:])]
    bootstrap, low, high = scaled_paired_bootstrap_ci(deltas, scale, full_precision_ci=True)
    return {"estimand": estimand, "n_lineages": n, "exact_deltas": [str(Fraction(d, scale)) for d in deltas], "per_lineage": [round(d / scale, 6) for d in deltas], "mean": bootstrap["mean_delta"],
            "bootstrap": bootstrap, "sign_test": exact_sign_test_two_sided(deltas, eps=0), "wilcoxon": exact_wilcoxon_signed_rank(deltas, eps=0),
            "decision_outcome": "positive" if low > 0 else ("negative" if high < 0 else "inconclusive_direction"), "mcid_005_supported": bool(low >= Fraction(1, 20))}
def compute_u4_factorial_contrasts(arm_scores_by_lineage: Mapping[str, Mapping[str, float | Decimal]]) -> dict[str, Any]:
    if not (lids := [l for l in sorted(arm_scores_by_lineage) if all(arm_scores_by_lineage[l].get(a) is not None for a in U4_HEGEL_ARMS)]):
        return {"status": "incomplete", "n_lineages": 0, "interaction": None, "secondary": {}}
    units, scale = _scaled_units(arm_scores_by_lineage[l][a] for l in lids for a in U4_HEGEL_ARMS)
    cols = {a: units[i :: len(U4_HEGEL_ARMS)] for i, a in enumerate(U4_HEGEL_ARMS)}
    u00, u10, u01, u11 = (cols[a] for a in U4_HEGEL_ARMS)
    inter = [a - b - c + d for a, b, c, d in zip(u11, u10, u01, u00)]
    bs, low, high = scaled_paired_bootstrap_ci(inter, scale, full_precision_ci=True)
    return {"status": "valid", "lineages": lids, "n_lineages": len(lids), "arm_means": {a: round(sum(c) / (len(lids) * scale), 6) for a, c in cols.items()},
            "interaction": {"estimand": "I_U = U_11 - U_10 - U_01 + U_00", "n_lineages": len(lids), "per_lineage": [round(v / scale, 6) for v in inter],
                            "mean": bs["mean_delta"], "bootstrap": bs, "sign_test": exact_sign_test_two_sided(inter, eps=0), "wilcoxon": exact_wilcoxon_signed_rank(inter, eps=0),
                            "decision_outcome": "positive_interaction" if low > 0 else ("negative_interaction" if high < 0 else "inconclusive_direction"), "mcid_005_supported": bool(low >= Fraction(1, 20))},
            "secondary": {f"11_minus_{tag}": compute_u4_paired_contrast([arm_scores_by_lineage[l]["11_U4_FullHegel"] for l in lids], [arm_scores_by_lineage[l][arm_b] for l in lids], estimand=f"11_U4_FullHegel - {arm_b}")
                          for tag, arm_b in (("10", "10_U4_StructureFixed"), ("01", "01_U4_LocalPolicy"), ("00", "00_U4_LocalFixed"))}}
def run_u4_scale_diagnostics(scale_specs: dict[str, U4LineageSpec] | None = None) -> dict[str, Any]:
    specs = scale_specs if scale_specs is not None else build_u4_scale_ladder_suite(0)
    per_scale: dict[str, Any] = {}
    for sc_name, spec in specs.items():
        res = run_u4_hegel_stream(spec, "11_U4_FullHegel", transport="zero_token")
        nlw = res["non_llm_work"]
        per_scale[sc_name] = {"lineage_id": spec.lineage_id, "n_episodes": len(spec.episodes), "generations": int(spec.generations), "serialized_prefix_tokens": nlw["serialized_prefix_tokens"],
                              "cpu_ms": nlw["cpu_ms"], "fits": nlw["fits"], "verifications": nlw["verifications"], "v_blanket_over_v_full": nlw["v_blanket_over_v_full"],
                              "successful_zero_call_closure_rate": res["successful_zero_call_closure_rate"], "online_utility_mean": res["online_utility_mean"],
                              "terminal_utility": res["terminal_utility"], "llm_calls": res["call_ledger"]["call_count"], "final_state_digest": res["final_state_digest"]}
    return {"mode": "zero_token", "paid_llm_calls": 0, "scales": per_scale}
def _usage_vector(r):
    return tuple(r.get(k) for k in ("call_uuid", "status", "bwrap_kernel_isolated", "prompt_tokens", "cached_tokens", "completion_tokens", "scope1_v2_cost_units", "usage_known"))
def _isolation_failed(receipt, mode):
    live = mode == "live" or receipt.get("mode") == "live"
    failed = {"isolation_failure", "isolation_error"}
    return (receipt.get("status") in failed or (live and receipt.get("bwrap_kernel_isolated") is not True) or
            any(r.get("status") in failed or ((live or r.get("mode") == "live") and r.get("bwrap_kernel_isolated") is not True)
                for r in (receipt.get("attempt_receipts") or ())))
def _attempts_left(receipts, calls, retries):
    return calls * (1 + retries) - sum(max(r.attempt_count, len(r.attempt_receipts)) for r in receipts)
def _disk_pause(out_dir, spec, arm, account, mode, calls, retries, *, hold=False):
    if out_dir is None: return None
    key = f"{spec.lineage_id}__{arm}"
    root = Path(out_dir) / "checkpoints"
    directory = root / "calls" / key
    receipts = [r.get("receipt", r) for r in map(read_json_checkpoint, sorted(directory.glob("c*.json")))]
    attempts = {r["call_uuid"]: {a.get("attempt_uuid") for a in r.get("attempt_receipts", ())} for r in receipts}
    raw = list(map(read_json_checkpoint, (Path(out_dir) / "raw_events" / key).glob("*.json")))
    intents = (directory / "intents", root / "intents" / key)
    unknown = sum(max(int(r.get("usage_unknown_attempt_count", 0)), int(not r.get("usage_known", True))) for r in receipts)
    orphan_events = {}
    for event in [*raw, *(read_json_checkpoint(p) for folder in intents for p in folder.glob("*.json"))]:
        ids = {v for v in [event.get("attempt_uuid"), event.get("active_attempt_uuid"), *event.get("dispatched_attempt_uuids", ())] if v}
        uid = event.get("call_uuid")
        if uid not in attempts or not ids <= attempts[uid]: unknown = max(1, unknown)
    for event in raw:
        uid, aid = event.get("call_uuid"), event.get("attempt_uuid")
        if event.get("status") != "in_flight" and aid not in attempts.get(uid, ()):
            orphan_events[uid, aid] = event
    if any(_isolation_failed(r, mode) for r in [*receipts, *(e for e in raw if e.get("status") != "in_flight")]): status = "paused_isolation_failure"
    elif unknown: status = "paused_unknown_usage"
    elif len(receipts) > calls or sum(max(r.get("attempt_count", 0), len(r.get("attempt_receipts", ()))) for r in receipts) > calls * (1 + retries): status = "paused_attempt_budget"
    elif hold and receipts:
        saved = root / "streams" / f"{key}.json"
        if saved.exists(): return read_json_checkpoint(saved)["result"]
        status = "paused"
    else: return None
    by_call = {r["call_uuid"]: r for r in receipts}
    for (uid, aid), event in orphan_events.items():
        call = by_call.setdefault(uid, {"call_uuid": uid, "attempt_receipts": [], "attempt_count": 0})
        usage = event.get("known_usage")
        if usage is None:
            p, c, o, *_ = IsolatedGPTTheoryProposer._parse_codex_usage_events(event.get("stdout"))
            usage = IsolatedGPTTheoryProposer._usage_fields(p, c, o)
        external.add_known_usage(call, [usage])
        call.update(status="uncommitted", usage_known=False, usage_unknown_attempt_count=max(1, call.get("usage_unknown_attempt_count", 0)),
                    attempt_count=call.get("attempt_count", 0) + 1, attempt_receipts=[*call.get("attempt_receipts", ()), {"attempt_uuid": aid, "known_usage": usage, "bwrap_kernel_isolated": event.get("bwrap_kernel_isolated")}])
    receipts.extend(r for uid, r in by_call.items() if uid not in attempts)
    return {"lineage_id": spec.lineage_id, "arm": arm, "is_online": arm != "Offline_FullHistoryBatch", "assigned_account": account,
            "status": status, "unknown_usage_count": unknown, "call_ledger": _format_ledger(receipts), "raw_call_receipts": receipts,
            "episode_timeline": [], "non_llm_work": {}, "online_utility_mean": None, "online_utility_mean_exact": None, "terminal_utility": None}
def _validate_account_name(account, *, allow_retired=False):
    return parse_u4_codex_accounts((account,), allow_retired=allow_retired is True)[0]
def _stream_account(account, mode, isolated, proto):
    if mode == "live" and (not isolated or not proto.get("use_bwrap_isolation", True)): raise ValueError("Live U4 requires bwrap isolation")
    if account is None and mode == "live": account = os.environ.get("CODEX_ROUTER_ACCOUNT", DEFAULT_CODEX_ACCOUNTS[0])
    return _validate_account_name(account, allow_retired=proto.get("allow_retired_accounts", False)) if account is not None else None
@contextmanager
def _account_env_context(account_name: str | None) -> Any:
    prev = os.environ.get("CODEX_ROUTER_ACCOUNT")
    try:
        if account_name: os.environ["CODEX_ROUTER_ACCOUNT"] = account_name
        yield
    finally:
        if account_name:
            os.environ.pop("CODEX_ROUTER_ACCOUNT", None) if prev is None else os.environ.__setitem__("CODEX_ROUTER_ACCOUNT", prev)
def _execute_single_u4_job(job: tuple[Any, ...]) -> dict[str, Any]:
    spec, arm, protocol, out_dir_str, account_name = job
    out_dir, proto_d = (Path(out_dir_str) if out_dir_str else None), dict(protocol)
    proto_dig = _json_sha256([proto_d, spec.scoring_truth_digest()])
    ext_ckpt = (out_dir / "checkpoints" / "streams" / f"{spec.lineage_id}__{arm}.json") if (out_dir is not None and arm not in U4_HEGEL_ARMS) else None
    if ext_ckpt is not None and ext_ckpt.exists():
        if paused := _disk_pause(out_dir, spec, arm, account_name, proto_d["transport"], proto_d["budget"]["max_calls_per_lineage"], proto_d["budget"]["max_retries"]): return paused
        cached = read_json_checkpoint(ext_ckpt)
        if isinstance(cached, dict) and cached.get("protocol_digest") == proto_dig and cached.get("status") == "completed":
            return dict(cached["result"])
    kw = {"protocol": proto_d, "out_dir": out_dir, "transport": str(proto_d["transport"]), "model": str(proto_d["model"]), "reasoning_effort": str(proto_d["reasoning_effort"]),
          "timeout_seconds": float(proto_d["timeout_seconds"]), "max_calls_per_lineage": int(proto_d["budget"]["max_calls_per_lineage"]),
          "max_retries": int(proto_d["budget"]["max_retries"]), "use_bwrap_isolation": bool(proto_d.get("use_bwrap_isolation", True)), "account_name": account_name}
    try:
        if arm in U4_HEGEL_ARMS: return run_u4_hegel_stream(spec, arm, **kw)
        res = dict(external.run_u4_external_stream(spec, arm, **kw))
        res["call_ledger"] = _format_ledger(res.get("raw_call_receipts") or ())
        if ext_ckpt is not None and res.get("status") == "completed":
            write_json_checkpoint(ext_ckpt, {"protocol_digest": proto_dig, "status": "completed", "result": res}, base=ext_ckpt, allow_nan=False)
        return res
    finally:
        shutdown_prediction_workers()
def _dispatch_u4_jobs_bounded(jobs, *, workers, accounts, max_workers_per_account, transport_mode=None, worker_stagger_sec=None):
    dispatched = u4_transport.dispatch_u4_jobs_bounded(
        jobs, worker_fn=_execute_single_u4_job, workers=workers, accounts=accounts, max_workers_per_account=max_workers_per_account,
        transport_mode=transport_mode or "mock", worker_stagger_sec=worker_stagger_sec)
    return dispatched[:2] if transport_mode is None else dispatched

def _validate_timeout(seconds):
    value = float(seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout_seconds must be positive and finite")
    return value
def _seal_directory_sha256(out_dir: Path) -> Path:
    files = [p for p in sorted(out_dir.rglob("*")) if p.is_file() and p != out_dir / "SHA256SUMS.txt"]
    sums_path, tmp_path = out_dir / "SHA256SUMS.txt", out_dir / f".SHA256SUMS.{uuid4().hex}.tmp"
    tmp_path.write_text("".join(f"{sha256_bytes(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in files), encoding="utf-8")
    os.replace(tmp_path, sums_path)
    return sums_path
def verify_u4_sha256sums(out_dir: Path) -> int:
    try:
        return len(_verify_sealed_sha256_manifest(Path(out_dir)))
    except U3ProtocolError as exc:
        raise U4ProtocolError(str(exc)) from exc
def _render_u4_markdown(summary: Mapping[str, Any]) -> str:
    proto = summary["protocol"]
    lines = [f"# Stage U4 Empowered Dialectical Benchmark (`stage={proto['stage']}`, `mode={proto['transport']}`)", "",
             f"- **Status**: `{summary['status']}`; `pilot_descriptive_only = {summary['pilot_descriptive_only']}` (`N = {len(proto['lineage_ids'])}`); **Model**: `{proto['model']} @ {proto['reasoning_effort']}`; accounts `{proto['codex_accounts']}` (cap `{proto['max_workers_per_account']}`)",
             f"- **Call-UUID Conservation**: `{summary['cost']['conservation']['conserved']}`; calls `{summary['cost']['total']['call_count']}`, Scope-1 v2 `{summary['cost']['total']['scope1_v2_display']}`",
             f"- **Contract Integrity Gate**: `{summary['gates']['contract_integrity_gate']['passed']}`; **Stage 1 Screening Gate**: `{summary['gates']['stage1_investment_screening_gate']['passed']}`", "",
             "| Arm | Online? | Online Utility Mean | Terminal Utility Mean | Zero-Call Closure | Calls | Scope-1 v2 | Fits | Verifications |",
             "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for arm in proto["arms"]:
        a_s, cl, nlw = summary["arm_summaries"][arm], summary["cost"]["by_arm"][arm], summary["non_llm_work_by_arm"][arm]
        lines.append(f"| `{arm}` | `{a_s['is_online']}` | `{a_s['online_utility_mean']}` | `{a_s['terminal_utility_mean']}` | `{nlw['successful_zero_call_closure_rate_mean']}` | `{cl['call_count']}` | `{cl['scope1_v2_display']}` | `{nlw['fits']}` | `{nlw['verifications']}` |")
    lines += ["", "## Primary Online Contrasts", ""]
    for k, v in summary["primary_contrasts"].items():
        bs = v.get("bootstrap") or {}
        lines.append(f"- **`{k}`**: mean `{v.get('mean')}` (95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, Scope-1 v2 ratio `{summary['scope1_v2_cost_ratios'].get(k)}`)")
    return "\n".join(lines) + "\n"
def run_u4_benchmark(*, out_dir, stage1_dir=None, stage="stage1_external", **options):
    out_dir = Path(out_dir).resolve()
    if stage == "stage2_ablations":
        if not stage1_dir: raise U4ProtocolError("Stage 2 requires --stage1-dir")
        if out_dir.is_relative_to(Path(stage1_dir).resolve()): raise U4ProtocolError("Output must be outside sealed Stage 1")
    if os.path.lexists(out_dir / "SHA256SUMS.txt") and not (out_dir / ".u4_benchmark.lock").exists(): raise U4ProtocolError("Output directory is already sealed")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".u4_benchmark.lock").open("a+b") as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc: raise U4ProtocolError("Concurrent benchmark run holds lock on output_dir") from exc
        return _run_locked(out_dir=out_dir, stage1_dir=stage1_dir, stage=stage, **options)
def _run_locked(*, out_dir: Path, stage1_dir: Path | None = None, suite: str = "pilot", stage: str = "stage1_external", mode: str = "mock", lineage_indices: str | Sequence[int] | None = None,
                     scale: str = "medium", model: str = "gpt-6.2-astra", reasoning_effort: str = "high", codex_accounts: str | Sequence[str] | None = None,
                     allow_retired_accounts: bool = False, max_workers_per_account: int = 8, workers: int = 8, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS, worker_stagger_sec: float | None = None,
                     max_calls_per_lineage: int = DEFAULT_MAX_CALLS_PER_LINEAGE, max_retries: int = 1, use_bwrap_isolation: bool = True, resume: bool = False, seal: bool = False) -> dict[str, Any]:
    timeout_seconds = _validate_timeout(timeout_seconds)
    if worker_stagger_sec is not None:
        worker_stagger_sec = u4_transport.resolve_u4_worker_stagger_seconds(mode, 0, worker_stagger_sec)
    if stage not in U4_STAGE_ARMS or mode not in {"zero_token", "mock", "live"}: raise ValueError(f"Invalid stage={stage!r} or mode={mode!r}")
    accounts, per_acc_cap, out_dir = parse_u4_codex_accounts(codex_accounts, allow_retired=allow_retired_accounts), resolve_u4_max_workers_per_account(max_workers_per_account), Path(out_dir).resolve()
    if os.path.lexists(out_dir / "SHA256SUMS.txt"): raise U4ProtocolError(f"{out_dir} is already sealed with SHA256SUMS.txt")
    _stream_account(accounts[0], mode, use_bwrap_isolation, {"allow_retired_accounts": allow_retired_accounts})
    if mode == "live" and stage == "all": raise U4ProtocolError("Live ablations require a separate passing --stage1-dir")
    specs, arms = build_u4_suite_specs(suite, lineage_indices=lineage_indices, scale=scale), U4_STAGE_ARMS[stage]
    if min(max_calls_per_lineage, max_retries) < 0: raise U4ProtocolError("Negative call or retry budget")
    budget = {**U4_BUDGET_DEFAULTS, "max_calls_per_lineage": int(max_calls_per_lineage), "max_retries": int(max_retries), "max_attempts_per_lineage": int(max_calls_per_lineage) * (1 + int(max_retries))}
    manifest = {"schema_version": "u4_benchmark_protocol_v1", "suite": suite, "scale": scale, "stage": stage, "arms": list(arms), "lineage_ids": [s.lineage_id for s in specs],
                "transport": mode, "transport_mode": mode, "model": model, "reasoning_effort": reasoning_effort, "codex_accounts": list(accounts), "max_workers_per_account": per_acc_cap,
                "timeout_seconds": float(timeout_seconds), "max_calls_per_lineage": int(max_calls_per_lineage), "max_retries": int(max_retries), "use_bwrap_isolation": bool(use_bwrap_isolation),
                "budget": budget, "max_attempts_per_lineage": budget["max_attempts_per_lineage"]}
    manifest.update(allow_retired_accounts=allow_retired_accounts, source_code_digest=_json_sha256([source_code_digest(), *(sha256_bytes(Path(__file__).with_name(n)) for n in (Path(__file__).name, "u4_benchmark_worlds.py", "u4_external_baselines.py", "u4_transport.py", "run_u3_bare_gpt_baseline.py"))]),
                    world_prefix_digest=_json_sha256([s.public_prefix_digest() for s in specs]), scoring_truth_digest=_json_sha256([s.scoring_truth_digest() for s in specs]))
    inherited = {}
    if stage == "stage2_ablations" and mode == "live" and suite == "pilot" and len(specs) != 4:
        raise U4ProtocolError("Live pilot ablations require the four screened lineages")
    if stage == "stage2_ablations" and stage1_dir:
        verify_u4_sha256sums(stage1_dir)
        prior = read_json_checkpoint(Path(stage1_dir) / "u4_summary.json")
        match = ("transport", "timeout_seconds", "model", "reasoning_effort", "lineage_ids", "source_code_digest", "world_prefix_digest", "scoring_truth_digest", "budget", "use_bwrap_isolation")
        if mode == "live" and (prior["protocol"].get("suite") not in {"pilot", "confirmation"} or prior.get("n_lineages", 0) < 4 or len(set(prior["protocol"]["lineage_ids"])) < 4): raise U4ProtocolError("Live Stage 2 requires at least four screened Stage 1 pilot or confirmation lineages")
        if prior.get("status") != "completed" or prior["gates"]["contract_integrity_gate"]["passed"] is not True or prior["protocol"]["stage"] != "stage1_external" or prior["gates"]["stage1_investment_screening_gate"]["passed"] is not True or any(prior["protocol"].get(k) != manifest[k] for k in match):
            raise U4ProtocolError("Stage 1 gate or protocol mismatch")
        inherited = {r["lineage_id"]: r["online_utility_mean_exact"] for r in prior["streams"] if r["arm"] == "11_U4_FullHegel" and r["status"] == "completed"}
        if set(inherited) != set(manifest["lineage_ids"]): raise U4ProtocolError("Incomplete Stage 1 FullHegel coverage")
        manifest["stage1_seal"] = sha256_bytes(Path(stage1_dir) / "SHA256SUMS.txt")
    proto_path = out_dir / "checkpoints" / "u4_protocol.json"
    if proto_path.exists():
        if not resume: raise U4ProtocolError(f"{out_dir} already holds checkpoints; pass --resume")
        protocol = read_json_checkpoint(proto_path)
        for k in manifest.keys() | {"stage1_seal"}:
            if protocol.get(k) != manifest.get(k): raise U4ProtocolError(f"--resume protocol mismatch on {k!r}")
    else:
        protocol = {**manifest, "run_nonce": uuid4().hex}
        write_json_checkpoint(proto_path, protocol, base=proto_path, allow_nan=False)
    jobs = [(s, a, protocol, str(out_dir)) for s in specs for a in arms]
    paused = [r for s, a, _, _ in jobs if (r := _disk_pause(out_dir, s, a, None, mode, max_calls_per_lineage, budget["max_retries"]))]
    if paused:
        held = {(r["lineage_id"], r["arm"]) for r in paused}
        paused.extend(r for s, a, _, _ in jobs if (s.lineage_id, a) not in held and (r := _disk_pause(out_dir, s, a, None, mode, max_calls_per_lineage, budget["max_retries"], hold=True)))
    if paused:
        rows, peak_per_account = paused, dict.fromkeys(accounts, 0)
        dispatch_runtime = dict(requested_workers=workers, effective_cap=0, live_smt_enabled=False,
                                worker_stagger_sec=u4_transport.resolve_u4_worker_stagger_seconds(mode, 0, worker_stagger_sec))
    else:
        rows, peak_per_account, *metadata = _dispatch_u4_jobs_bounded(
            jobs, workers=workers, accounts=accounts, max_workers_per_account=per_acc_cap, transport_mode=mode, worker_stagger_sec=worker_stagger_sec)
        dispatch_runtime = metadata[0] if metadata else {}
    by_id = {s.lineage_id: s for s in specs}
    for row in rows:
        if row["status"] == "completed" and (unsafe := _disk_pause(out_dir, by_id[row["lineage_id"]], row["arm"], row.get("assigned_account"), mode, max_calls_per_lineage, budget["max_retries"])):
            row.update({k: unsafe[k] for k in ("status", "unknown_usage_count", "online_utility_mean", "online_utility_mean_exact", "terminal_utility", "raw_call_receipts", "call_ledger")})
    all_receipts = [{**dict(c), "lineage_id": r["lineage_id"], "arm_label": r["arm"]} for r in rows for c in (r.get("raw_call_receipts") or ())]
    stream_ledgers = [_format_ledger(r.get("raw_call_receipts") or ()) for r in rows]
    total_ledger, by_arm_ledger = _format_ledger(all_receipts), {a: _format_ledger(c for c in all_receipts if c["arm_label"] == a) for a in arms}
    conservation = cost_policy.assert_hierarchical_ledger_conservation(reference_arm_ledger=total_ledger, named_partition_ledgers={"arms": by_arm_ledger.values(), "streams": stream_ledgers}, context_label="U4 benchmark partition")
    disk = [dict(item.get("receipt", item), stream_key=p.parent.name) for p in (out_dir / "checkpoints/calls").glob("*/c*.json") for item in [read_json_checkpoint(p)]]
    if not len({r["call_uuid"] for r in disk}) == len(disk) == len(all_receipts) or {(r["stream_key"], _usage_vector(r)) for r in disk} != {(f"{r['lineage_id']}__{r['arm_label']}", _usage_vector(r)) for r in all_receipts} or _format_ledger(disk) != total_ledger:
        conservation = {**conservation, "conserved": False, "reason": "disk_receipts_mismatch"}
    if sum(int(r.get("unknown_usage_count", 0) or 0) for r in rows) > 0:
        conservation = {**conservation, "conserved": False, "reason": "unknown_usage_detected"}
    arm_summaries, non_llm_by_arm, online_by_arm_lid = {}, {}, {a: {} for a in arms}
    for a in arms:
        sub, is_on = [r for r in rows if r["arm"] == a], (a != "Offline_FullHistoryBatch")
        on_vals, tm_vals = [float(r["online_utility_mean"]) for r in sub if is_on and r.get("online_utility_mean") is not None], [float(r["terminal_utility"]) for r in sub if r.get("terminal_utility") is not None]
        rt_vals, fg_vals = [float(r["historical_retention_mean"]) for r in sub if r.get("historical_retention_mean") is not None], [float(r["forgetting_max_drop"]) for r in sub if r.get("forgetting_max_drop") is not None]
        for r in sub:
            if is_on and r.get("status") == "completed" and r.get("online_utility_mean") is not None:
                online_by_arm_lid[a][r["lineage_id"]] = r["online_utility_mean_exact"]
        arm_summaries[a] = {"is_online": is_on, "n_streams": len(sub), "online_utility_mean": round(float(np.mean(on_vals)), 6) if (is_on and on_vals) else None,
                            "terminal_utility_mean": round(float(np.mean(tm_vals)), 6) if tm_vals else None, "historical_retention_mean": round(float(np.mean(rt_vals)), 6) if rt_vals else None,
                            "max_forgetting_drop": round(max(fg_vals, default=0.0), 6) if is_on else None}
        vb, zc = [float(r["non_llm_work"]["v_blanket_over_v_full"]) for r in sub if r["non_llm_work"].get("v_blanket_over_v_full") is not None], [float(r.get("successful_zero_call_closure_rate", 0.0)) for r in sub]
        non_llm_by_arm[a] = {"fits": int(sum(int(r["non_llm_work"].get("fits", 0)) for r in sub)), "verifications": int(sum(int(r["non_llm_work"].get("verifications", 0)) for r in sub)),
                             "cpu_ms": round(sum(float(r["non_llm_work"].get("cpu_ms", 0.0)) for r in sub), 3), "serialized_prefix_tokens_max": int(max((int(r["non_llm_work"].get("serialized_prefix_tokens", 0)) for r in sub), default=0)),
                             "v_blanket_over_v_full_mean": round(float(np.mean(vb)), 6) if vb else None, "active_query_attempts": int(sum(int(r["non_llm_work"].get("active_query_attempts", 0)) for r in sub)),
                             "active_query_rows_requested": int(sum(int(r["non_llm_work"].get("active_query_rows_requested", 0)) for r in sub)), "successful_zero_call_closure_rate_mean": round(float(np.mean(zc)), 6) if zc else 0.0}
    primary_contrasts, cost_ratios, secondary_contrasts = {}, {}, {}
    for ext_arm in ("Strong_Online_MemoryArchive", "Online_PrefixFullHistory"):
        if "11_U4_FullHegel" in online_by_arm_lid and ext_arm in online_by_arm_lid and (common := [s.lineage_id for s in specs if s.lineage_id in online_by_arm_lid["11_U4_FullHegel"] and s.lineage_id in online_by_arm_lid[ext_arm]]):
            key = f"11_U4_FullHegel_minus_{ext_arm}"
            primary_contrasts[key] = compute_u4_paired_contrast([online_by_arm_lid["11_U4_FullHegel"][l] for l in common], [online_by_arm_lid[ext_arm][l] for l in common], estimand=f"11_U4_FullHegel - {ext_arm} (online_utility_mean)")
            t_11, t_ex = int(by_arm_ledger["11_U4_FullHegel"]["scope1_v2_known_tenths"]), int(by_arm_ledger[ext_arm]["scope1_v2_known_tenths"])
            cost_ratios[key] = 1.0 if (t_11 == 0 and t_ex == 0) else (Fraction(t_11, t_ex) if t_ex > 0 else None)
    if inherited: online_by_arm_lid["11_U4_FullHegel"] = inherited
    if all(a in online_by_arm_lid for a in U4_HEGEL_ARMS):
        secondary_contrasts["hegel_2x2_factorial"] = compute_u4_factorial_contrasts({s.lineage_id: {a: online_by_arm_lid[a][s.lineage_id] for a in U4_HEGEL_ARMS if s.lineage_id in online_by_arm_lid[a]} for s in specs})
    if "11_U4_FullHegel" in online_by_arm_lid and "Online_SelfRefine" in online_by_arm_lid and (c_sr := [s.lineage_id for s in specs if s.lineage_id in online_by_arm_lid["11_U4_FullHegel"] and s.lineage_id in online_by_arm_lid["Online_SelfRefine"]]):
        secondary_contrasts["11_U4_FullHegel_minus_Online_SelfRefine"] = compute_u4_paired_contrast([online_by_arm_lid["11_U4_FullHegel"][l] for l in c_sr], [online_by_arm_lid["Online_SelfRefine"][l] for l in c_sr], estimand="11_U4_FullHegel - Online_SelfRefine")
    gates = evaluate_u4_gates(rows, conservation, primary_contrasts, cost_ratios, expected_streams=len(specs) * len(arms),
                              expected_episodes={(s.lineage_id, a): 0 if a == "Offline_FullHistoryBatch" else len(s.episodes) for s in specs for a in arms})
    cost_ratios = {k: float(v) if v is not None else None for k, v in cost_ratios.items()}
    overall_status = ("paused_isolation_failure" if any(r["status"] == "paused_isolation_failure" for r in rows) else "paused_unknown_usage" if any(str(r.get("status", "")).startswith("paused_unknown_usage") for r in rows) else
                      "paused" if any(str(r.get("status", "")).startswith("paused") for r in rows) else "engine_contract_error" if any(r.get("status") != "completed" for r in rows) else "completed" if conservation["conserved"] else "integrity_failure")
    summary: dict[str, Any] = {
        "schema_version": "u4_empowered_dialectical_summary_v1", "n_lineages": len(specs), "generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": overall_status, "pilot_descriptive_only": bool(len(specs) < 16),
        "protocol": protocol, "dispatch_runtime": dispatch_runtime, "peak_workers_per_account": peak_per_account, "arm_summaries": arm_summaries, "offline_terminal_reference": arm_summaries.get("Offline_FullHistoryBatch"),
        "primary_contrasts": primary_contrasts, "secondary_contrasts": secondary_contrasts, "scope1_v2_cost_ratios": cost_ratios, "gates": gates,
        "cost": {"total": total_ledger, "by_arm": by_arm_ledger, "conservation": conservation}, "non_llm_work_by_arm": non_llm_by_arm, "streams": [{k: v for k, v in r.items() if k != "raw_call_receipts"} for r in rows]}
    write_json_checkpoint(out_dir / "u4_summary.json", summary, base=out_dir / "u4_summary.json", indent=2, allow_nan=False)
    (out_dir / "u4_report.md").write_text(_render_u4_markdown(summary), encoding="utf-8")
    (out_dir / "u4_call_receipts.jsonl").write_text("".join(json.dumps(r, sort_keys=True, default=str) + "\n" for r in all_receipts), encoding="utf-8")
    if seal and overall_status == "completed":
        _seal_directory_sha256(out_dir); verify_u4_sha256sums(out_dir)
    return summary
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage U4 Empowered Dialectical Benchmark Runner")
    for flag, kw in (("--suite", {"choices": ("pilot", "dev", "confirmation", "scale_ladder"), "default": "pilot"}), ("--stage", {"choices": ("stage1_external", "stage2_ablations", "all"), "default": "stage1_external"}),
                     ("--mode", {"choices": ("zero_token", "mock", "live"), "default": "mock"}), ("--allow-paid-live", {"action": "store_true"}), ("--model", {"type": str, "default": "gpt-6.2-astra"}),
                     ("--reasoning-effort", {"type": str, "default": "high"}), ("--codex-accounts", {"type": str, "default": "erzhu419-gmail,zl701465"}), ("--max-workers-per-account", {"type": int, "default": 8}),
                     ("--timeout-seconds", {"type": _validate_timeout, "default": DEFAULT_TIMEOUT_SECONDS}), ("--worker-stagger-sec", {"type": float, "default": None}),
                     ("--stage1-dir", {"type": Path}), ("--allow-retired-accounts", {"action": "store_true"}), ("--workers", {"type": int, "default": 8}), ("--lineage-indices", {"type": str, "default": None}), ("--output-dir", {"type": Path, "required": True}), ("--resume", {"action": "store_true"}), ("--seal", {"action": "store_true"})):
        ap.add_argument(flag, **kw)
    return ap.parse_args(argv)
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "live" and not args.allow_paid_live: raise SystemExit("Refusing live paid execution without --allow-paid-live.")
    if args.suite == "scale_ladder" and args.mode == "zero_token" and args.stage != "stage2_ablations":
        if os.path.lexists(args.output_dir / "SHA256SUMS.txt"): raise U4ProtocolError("Output directory is already sealed")
        diag, out = run_u4_scale_diagnostics(build_u4_scale_ladder_suite(0)), Path(args.output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        write_json_checkpoint(out / "u4_scale_diagnostics.json", diag, base=out / "u4_scale_diagnostics.json", indent=2)
        if args.seal: _seal_directory_sha256(out)
        print(json.dumps({"status": "completed", "mode": "zero_token_scale_ladder", "scales": list(diag["scales"])}, indent=2)); return
    s = run_u4_benchmark(out_dir=args.output_dir, suite=args.suite, stage=args.stage, mode=args.mode, lineage_indices=args.lineage_indices, model=args.model, reasoning_effort=args.reasoning_effort,
                         timeout_seconds=args.timeout_seconds, worker_stagger_sec=args.worker_stagger_sec, stage1_dir=args.stage1_dir, allow_retired_accounts=args.allow_retired_accounts, codex_accounts=args.codex_accounts, max_workers_per_account=args.max_workers_per_account, workers=args.workers, resume=args.resume, seal=args.seal)
    print(json.dumps({"status": s["status"], "pilot_descriptive_only": s["pilot_descriptive_only"], "calls": s["cost"]["total"]["call_count"], "conserved": s["cost"]["conservation"]["conserved"],
                      "integrity_gate": s["gates"]["contract_integrity_gate"]["passed"], "stage1_gate": s["gates"]["stage1_investment_screening_gate"]["passed"]}, indent=2))
if __name__ == "__main__": main()
