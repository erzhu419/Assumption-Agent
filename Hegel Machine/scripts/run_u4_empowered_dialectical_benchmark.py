#!/usr/bin/env python3
"""Stage U4 Empowered Dialectical Benchmark Runner (`run_u4_empowered_dialectical_benchmark.py`, <900 lines).

Track 3B: Fair Non-Amnesic 2x2 Hegel Factorial (`00/10/01/11`), Two-Stage External & Ablation Execution,
Account Safety (`erzhu419-me` blocked, `<=8` workers/account), `cost_policy` v2 Call-UUID Conservation,
Exact Contrasts (`Z11`), Causal Online Checkpoints (`Z12`), and Zero-Token Multi-Scale Diagnostics.
"""
from __future__ import annotations

import argparse, hashlib, importlib, json, math, os, sys, time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4
import numpy as np

for _p in (Path(__file__).resolve().parents[1] / "src", Path(__file__).resolve().parents[1] / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition import cost_policy  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import read_json_checkpoint, write_json_checkpoint  # noqa: E402
from hegel_machine.cognition.m11_contracts import EXECUTION_ERROR, EXTRAPOLATED_UNVERIFIED, M11_ACTION_SPACE, NONFINITE, OUT_OF_SCOPE, UNEXPLAINED, UNIFIED_NLL_MDL_MODE, VALID_IN_SCOPE, EvaluationProbe, SymbolicMechanism, TheoryNode, WorldObservation  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import InfraExecutionPausedError, IsolatedGPTTheoryProposer, ProposerCallReceipt, _matches_output_schema, verify_sandbox_isolation  # noqa: E402
from hegel_machine.cognition.m11_revision_blanket import DynamicRevisionBlanket, audit_blanket_with_fault_injection  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState, compute_observation_noise_scale, evaluate_basis_term, fit_symbolic_regularized  # noqa: E402
from hegel_machine.cognition.m12_revision_policy import LearnedRevisionPolicy, PolicyGuidedRevisionEngine, update_policy_from_generation_trajectories  # noqa: E402
from hegel_machine.cognition.parallel_prediction import shutdown_prediction_workers  # noqa: E402
from run_u1_unified_kernel_validation import exact_sign_test_two_sided, exact_wilcoxon_signed_rank, scaled_decimal_units, scaled_paired_bootstrap_ci, sha256_bytes  # noqa: E402
from u4_benchmark_worlds import U4_CANARY_FORBIDDEN_STRINGS, U4_NESTED_CAL_SIZES, U4LineageSpec, assert_u4_zero_leakage, build_u4_confirmation_suite, build_u4_dev_suite, build_u4_pilot_suite, build_u4_scale_ladder_suite, estimate_serialized_prefix_tokens  # noqa: E402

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
DEFAULT_TIMEOUT_SECONDS, DEFAULT_MAX_CALLS_PER_LINEAGE = 1200.0, 24
U4_BUDGET_DEFAULTS: dict[str, Any] = {"max_calls_per_lineage": DEFAULT_MAX_CALLS_PER_LINEAGE, "max_retries": 1, "max_patches": 4,
                                      "max_active_queries_per_step": 1, "max_active_queries_per_generation": 2, "max_active_queries_per_lineage": 6, "active_query_points_per_call": 4}

class U4ProtocolError(RuntimeError):
    """Raised on Stage U4 scientific, isolation, conservation, or account-safety contract violations."""
def _load_external_baselines() -> Any: return importlib.import_module("u4_external_baselines")
def _json_sha256(payload: Any) -> str: return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
def _light_structural_clone(th: GlobalTheoryState) -> GlobalTheoryState:
    c = th.clone(purpose="revision_candidate")
    c.verification_receipts, c.active_query_ledger = type(th.verification_receipts)(), {}
    return c
def parse_lineage_indices(raw: str | Sequence[int] | None) -> list[int] | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()): return None
    out: list[int] = [int(x) for x in raw] if (isinstance(raw, Sequence) and not isinstance(raw, str)) else []
    if not out:
        for tok in (t.strip() for t in str(raw).split(",") if t.strip()):
            if "-" in tok and not tok.startswith("-"):
                lo, hi = (int(x) for x in tok.split("-", 1))
                if hi < lo: raise ValueError(f"Invalid lineage index range: {tok!r}")
                out.extend(range(lo, hi + 1))
            else: out.append(int(tok))
    if not out or len(set(out)) != len(out) or any(i < 0 for i in out): raise ValueError(f"Invalid or duplicate lineage_indices: {raw!r}")
    return out
def parse_u4_codex_accounts(raw: str | Sequence[str] | None, *, allow_retired: bool = False) -> tuple[str, ...]:
    if raw is None or (isinstance(raw, str) and not raw.strip()): return DEFAULT_CODEX_ACCOUNTS
    items = tuple(a.strip() for a in (raw.split(",") if isinstance(raw, str) else raw) if str(a).strip()) or DEFAULT_CODEX_ACCOUNTS
    if (retired := sorted(set(items) & RETIRED_CODEX_ACCOUNTS)) and not allow_retired:
        raise ValueError(f"Retired Codex account(s) blocked for Stage U4: {retired}. Use {list(DEFAULT_CODEX_ACCOUNTS)}.")
    return tuple(dict.fromkeys(items))
def resolve_u4_max_workers_per_account(limit: int | None) -> int:
    val = 8 if limit is None else int(limit)
    if not (1 <= val <= 8): raise ValueError(f"--max-workers-per-account must be in [1, 8], got {val}")
    return val
def build_u4_suite_specs(suite: str, *, lineage_indices: str | Sequence[int] | None = None, scale: str = "medium") -> list[U4LineageSpec]:
    builders = {"pilot": lambda: build_u4_pilot_suite(scale=scale), "dev": lambda: build_u4_dev_suite(n=16, scale=scale),
                "confirmation": lambda: build_u4_confirmation_suite(n=24, scale=scale), "scale_ladder": lambda: [build_u4_scale_ladder_suite(0)[k] for k in ("small", "medium", "large", "extra")]}
    if suite not in builders: raise ValueError(f"Unsupported U4 suite: {suite!r}")
    all_specs, idxs = builders[suite](), parse_lineage_indices(lineage_indices)
    if idxs is not None and any(i >= len(all_specs) for i in idxs): raise ValueError(f"Lineage index out of bounds for suite {suite!r} (len={len(all_specs)})")
    return all_specs if idxs is None else [all_specs[i] for i in idxs]

# --- 1. Canonical Probe Scoring & Read-Only Evaluators (`Z01`, `Z09`, `Z12`) ---

def score_u4_predictions_fallback(preds: np.ndarray | None, probe: EvaluationProbe, *, status: str = "valid", error_message: str = "") -> dict[str, Any]:
    try:
        if callable(fn := getattr(_load_external_baselines(), "score_u4_predictions_on_probe", None)):
            return dict(fn(preds, probe, status=status, error_message=error_message))
    except ImportError:
        pass
    if status == "abstained":
        return {"loss": 10.0, "utility": 0.0, "classification": "scientific_abstention", "rmse": None}
    if status != "valid" or preds is None:
        return {"loss": 10.0, "utility": 0.0, "classification": "engine_contract_error", "rmse": None, "error_message": str(error_message)}
    arr, target = np.asarray(preds, dtype=float).reshape(-1), np.asarray(probe.y_values, dtype=float).reshape(-1)
    if arr.shape != target.shape or not np.all(np.isfinite(arr)):
        return {"loss": 10.0, "utility": 0.0, "classification": "engine_contract_error", "rmse": None, "error_message": error_message or "nonfinite"}
    rmse = float(np.sqrt(np.mean((arr - target) ** 2)))
    loss = min(10.0, rmse / max(float(probe.tolerance), 1e-6))
    return {"loss": float(loss), "utility": round(1.0 - loss / 10.0, 6), "classification": "evaluated", "rmse": rmse}

def score_u4_probe_on_theory(theory: GlobalTheoryState, probe: EvaluationProbe) -> dict[str, Any]:
    pred = theory.predict_rows_detailed(probe.domain, probe.feature_names, probe.x_rows, is_interventional=probe.is_interventional, intervened_var=probe.intervened_var, allow_extrapolation=True)
    st = str(pred.execution_status)
    if st in {UNEXPLAINED, OUT_OF_SCOPE}:
        return score_u4_predictions_fallback(None, probe, status="abstained")
    if st in {VALID_IN_SCOPE, EXTRAPOLATED_UNVERIFIED} and bool(pred.explanation_path) and len(pred.values) == len(probe.x_rows) and all(pred.valid_mask) and np.all(np.isfinite(pred.values)):
        return score_u4_predictions_fallback(np.asarray(pred.values, dtype=float), probe, status="valid")
    return score_u4_predictions_fallback(None, probe, status="error", error_message=str(pred.failure_reason) if st in {EXECUTION_ERROR, NONFINITE} else f"unexpected:{st}")

def _evaluate_probes_readonly(theory: GlobalTheoryState, policy: LearnedRevisionPolicy, probes: Sequence[EvaluationProbe], *, verify_digest: bool = True) -> dict[str, Any]:
    if not probes:
        return {"utility": None, "per_probe": {}, "abstentions": 0, "errors": 0}
    pre_dig = str(theory.full_checkpoint_digest(policy)) if verify_digest else ""
    clone = _light_structural_clone(theory) if verify_digest else theory
    per_probe, losses, abstentions, errors = {}, [], 0, 0
    for pr in probes:
        sc = score_u4_probe_on_theory(clone, pr)
        per_probe[pr.probe_id] = {"domain": pr.domain, **sc}
        losses.append(float(sc["loss"]))
        abstentions += int(sc["classification"] == "scientific_abstention")
        errors += int(sc["classification"] == "engine_contract_error")
    if verify_digest and str(theory.full_checkpoint_digest(policy)) != pre_dig:
        raise U4ProtocolError("Read-only probe evaluation mutated training state digest!")
    return {"utility": round(1.0 - float(np.mean(losses)) / 10.0, 6), "per_probe": per_probe, "abstentions": abstentions, "errors": errors}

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
                         budget: Mapping[str, Any] | None = None, active_query_ledger_baseline_ids: tuple[str, ...] | frozenset[str] = ()) -> PolicyGuidedRevisionEngine:
    if arm not in U4_HEGEL_ARMS:
        raise ValueError(f"Unknown Hegel U4 arm {arm!r}; expected one of {U4_HEGEL_ARMS}")
    struct_on, b = bool(U4_HEGEL_ARM_FLAGS[arm]["structure_growth"]), {**U4_BUDGET_DEFAULTS, **(dict(budget) if budget else {})}
    lin_q = max(0, int(b["max_active_queries_per_lineage"]))
    gen_q = min(max(0, int(b["max_active_queries_per_generation"])), lin_q)
    return PolicyGuidedRevisionEngine(DialecticalRevisionEngine(
        arm="FullHegel", use_blanket=True, epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=gen_q, max_active_queries_per_step=min(max(0, int(b["max_active_queries_per_step"])), gen_q), max_active_queries_per_generation=gen_q, max_active_queries_per_lineage=lin_q,
        active_query_ledger_baseline_ids=active_query_ledger_baseline_ids, active_query_points_per_call=int(b["active_query_points_per_call"]),
        active_query_oracle=(oracle if lin_q > 0 else None), external_proposer=external_proposer,
        concept_proposal_mode="deterministic_grammar" if transport == "zero_token" else "open_dialectical",
        concept_evolution_enabled=struct_on, concept_instantiation_enabled=struct_on, concept_refutation_cascade_enabled=True, retrospective_relifting_enabled=struct_on,
        u4_empowered_mode=True, u4_zero_call_closure_enabled=True, u4_direct_full_theory_enabled=True, u4_partial_pooling_enabled=True), mode="learned", learned_policy=policy)

def _patch_item(*, op: str, dom: str, tgt: list[str], expr: str | None, lin: list[str], nlin: list[str], bnds: list[tuple[str, float, float]],
                claim: str, allow_c: bool, guard: list[dict[str, Any]] | None = None, cspec: dict[str, Any] | None = None, gid: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"operation": op, "target_node_ids": tgt, "domain": dom, "proposed_expression": expr, "linear_parameters": lin, "nonlinear_parameters": nlin,
                         "parameter_constraints": [{"param": p, "low": lo, "high": hi} for p, lo, hi in bnds], "basis_terms": [], "proposed_guard": guard,
                         "requested_dependencies": [], "feature_role_map": [], "claim": claim, "falsifiable_predictions": [{"regime": "public_in_scope", "expected_behavior": claim}], "compound_group_id": gid}
    if allow_c:
        d["concept_spec"] = cspec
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
                    patches.append(_patch_item(op="InventOperator", dom=dom, tgt=tgt_ids, expr=c_expr, lin=["loc_a", "loc_c"], nlin=["loc_s"], bnds=[("loc_s", 0.5, 1.8)], claim=f"Public shared operator on {dom}", allow_c=True, cspec=cspec_use))
                elif high_u and "k_g" not in list(active_cids[cid_f].get("parameter_names") or ()):
                    patches.append(_patch_item(op="InventOperator", dom=dom, tgt=tgt_ids, expr=(None if cur_dom_ids else c_expr), lin=([] if cur_dom_ids else ["loc_a", "loc_c"]), nlin=([] if cur_dom_ids else ["loc_s"]), bnds=([] if cur_dom_ids else [("loc_s", 0.5, 1.8)]), claim=f"Public wide-range operator on {dom}", allow_c=True, cspec=cspec_hi))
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
                                               lin=["loc_a", "loc_d", "loc_c"], nlin=["loc_s"], bnds=[("loc_s", 0.45, 2.2)], claim=f"Public concept exception branch on {dom}", allow_c=True, guard=wide_guard))
                ex_fb = (f"p0 * {d_core} + p2 * (maximum({u_pos} - p3, 0.0) ** 2) + p4 * {u_pos} * {z_f} + p5 * maximum({z_f} - 0.15, 0.0) * ({u_pos} ** 2) + p6" if high_u
                         else f"p0 * {d_core} + p2 * {u_pos} * {z_f} + p3 * maximum({z_f} - 0.15, 0.0) * ({u_pos} ** 2) + p4")
                patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=ex_fb, lin=(["p0", "p2", "p4", "p5", "p6"] if high_u else ["p0", "p2", "p3", "p4"]),
                                           nlin=(["p1", "p3"] if high_u else ["p1"]), bnds=([("p1", 0.2, 4.0), ("p3", 0.9, 3.8)] if high_u else [("p1", 0.2, 4.0)]),
                                           claim=f"Public branch fork on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
            else:
                if is_sparse and allow_concept_invention and "c_u4_k0" in active_cids:
                    patches.append(_patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=f"loc_a * c_u4_k0(loc_s * {u_pos}, {z_f}) + loc_c", lin=["loc_a", "loc_c"], nlin=["loc_s"], bnds=[("loc_s", 0.55, 1.8)], claim=f"Public sparse shared law on {dom}", allow_c=True, guard=wide_guard))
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
                 mock_response_fn: Callable[[Path, dict[str, Any]], Any] | None = None, extra_forbidden_strings: Sequence[str] = ()) -> None:
        self.stream_key, self.max_calls_per_lineage, self.budget_exhaustion, self._mock_unk = str(stream_key), max(0, int(max_calls_per_lineage)), None, False
        self.calls_dir = (Path(out_dir) / "checkpoints" / "calls" / self.stream_key) if out_dir is not None else None
        prior: list[dict[str, Any]] = []
        if self.calls_dir is not None:
            self.calls_dir.mkdir(parents=True, exist_ok=True)
            prior = [read_json_checkpoint(p) for p in sorted(self.calls_dir.glob("c*.json"))]
        base_ops = tuple(op for op in M11_ACTION_SPACE if op != "AcquireObservation")
        ops = (*base_ops, "InventOperator") if allow_concept_invention else base_ops
        raw_fn = (mock_response_fn or make_u4_mock_response_fn(allow_concept_invention=allow_concept_invention)) if transport == "mock" else None
        def _wrapped_mock(sdir: Path, pctx: dict[str, Any]) -> Any:
            resp = raw_fn(sdir, pctx)  # type: ignore[misc]
            if isinstance(resp, dict) and (("usage" in resp and resp["usage"] is None) or resp.get("usage_known") is False):
                self._mock_unk = True
            return resp
        forb = tuple(dict.fromkeys([*U4_CANARY_FORBIDDEN_STRINGS, *(str(s) for s in extra_forbidden_strings if s)]))
        super().__init__(
            arm="FullHegel", allowed_operations=ops, allow_concept_invention=allow_concept_invention, model=model, reasoning_effort=reasoning_effort,
            timeout_seconds=timeout_seconds, max_retries=max_retries, max_patches=max_patches, run_id=hashlib.sha256(f"{run_nonce}:{stream_key}".encode("utf-8")).hexdigest()[:16],
            use_bwrap_isolation=use_bwrap_isolation, canary_forbidden_strings=forb, mock_response_fn=(_wrapped_mock if raw_fn is not None else None),
            mode="mock" if transport == "mock" else "live", pause_on_infra_failure=True,
            raw_events_dir=(Path(out_dir) / "raw_events" / self.stream_key) if out_dir is not None else None,
            prior_call_receipts=prior, dialectical_context=True, generation_context=True, u4_empowered_context=True)

    def _persist_new_receipts(self, start_idx: int) -> None:
        if self._mock_unk and len(self.call_receipts) > start_idx:
            last = self.call_receipts[-1]
            if isinstance(last, ProposerCallReceipt):
                self.call_receipts[-1] = replace(last, status="unknown_usage", usage_known=False, usage_unknown_attempt_count=max(1, last.usage_unknown_attempt_count))
            self._mock_unk = False
        if self.calls_dir is not None:
            for rec in self.call_receipts[start_idx:]:
                d = rec.to_dict() if isinstance(rec, ProposerCallReceipt) else dict(rec)
                seq = int(d.get("call_seq", 0) or len(list(self.calls_dir.glob("c*.json"))) + 1)
                if not (path := self.calls_dir / f"c{seq:04d}.json").exists():
                    write_json_checkpoint(path, d, base=path, allow_nan=False)

    def __call__(self, public_state: Any, obs: WorldObservation, diagnosis: Any, blanket: Any = None) -> list[Any]:
        if any((not r.usage_known) or r.usage_unknown_attempt_count > 0 for r in self.call_receipts):
            self.budget_exhaustion = "unknown_usage_unbounded"
            return []
        pair = (obs.evidence_id, public_state.theory_sha256())
        if not any(c.evidence_id == pair[0] and c.base_theory_sha256 == pair[1] and c.status == "ok" and c.usage_known for c in self.call_receipts) and len(self.call_receipts) >= self.max_calls_per_lineage:
            self.budget_exhaustion = "max_calls_per_lineage_exhausted"
            return []
        before = len(self.call_receipts)
        try:
            out = super().__call__(public_state, obs, diagnosis, blanket)
        finally:
            self._persist_new_receipts(before)
        if any((not r.usage_known) or r.usage_unknown_attempt_count > 0 for r in self.call_receipts):
            self.budget_exhaustion = "unknown_usage_unbounded"
        return out

def _receipt_count(th: GlobalTheoryState, kind: str) -> int:
    return int(th.verification_receipts.counts().get(kind, 0))
def _format_ledger(raw_calls: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    agg = cost_policy.aggregate_call_usages([dict(c) for c in raw_calls], deduplicate_uuid=True)
    tenths = int(agg["scope1_v2_known_tenths"])
    return {**agg, "scope1_v2_known": round(tenths / 10.0, 1), "scope1_v2_display": f"{tenths // 10}.{tenths % 10}"}
def _upsert_mech_node(th: GlobalTheoryState, nid: str, dom: str, expr: str, lin_p: Sequence[str], nlin_p: Sequence[str], params: Mapping[str, float], bcv: Mapping[str, int] | None = None) -> None:
    meta: dict[str, Any] = {"symbolic_mechanism": SymbolicMechanism(expression=expr, linear_parameters=tuple(lin_p), nonlinear_parameters=tuple(nlin_p), parameter_values={k: float(v) for k, v in params.items()}).to_dict()}
    if bcv:
        meta["bound_concept_versions"] = dict(bcv)
    th.upsert_node(TheoryNode(node_id=nid, domain=dom, layer_role="mid_mechanism", claim=expr, metadata=meta))

def _calibrate_theory_slice_readonly(theory: GlobalTheoryState, cal_obs: WorldObservation, *, allow_concepts: bool) -> GlobalTheoryState:
    th_c = _light_structural_clone(theory)
    fnames, x_mat, y_vec = cal_obs.feature_names, np.asarray(cal_obs.x_rows, dtype=float), np.asarray(cal_obs.y_values, dtype=float)
    n_rows, tol, sigma = len(cal_obs.x_rows), max(float(cal_obs.tolerance), 1e-6), max(compute_observation_noise_scale(cal_obs), 1e-6)
    cands, c_idx = [], th_c.active_concept_index()
    score_fn = lambda r, k: (r / tol) ** 2 + 0.03 * max(k, 1) / max(n_rows, 1)
    if allow_concepts:
        for cid, c_obj in list(c_idx.items())[:4]:
            arity = len(c_obj.input_roles)
            orders = [fnames[:arity], *(([(fnames[1], fnames[0])] if arity == 2 and len(fnames) >= 2 and float(np.min(x_mat[:, 1])) >= -0.05 else []))]
            for ord_f in orders:
                args_s = ", ".join(f"loc_s * maximum({f}, 0.0)" if idx == 0 else f for idx, f in enumerate(ord_f))
                expr, c_p, loc_p = f"loc_a * {cid}({args_s}) + loc_c", tuple(c_obj.parameter_names), ("loc_s", "loc_a", "loc_c")
                bnds = {**c_obj.parameter_constraints, "loc_s": (0.35, 2.5), "loc_a": (-20.0, 20.0), "loc_c": (-10.0, 10.0)}
                a0, c0 = 1.0, 0.0
                try:
                    env0 = {f: x_mat[:, idx] for idx, f in enumerate(fnames)}
                    g0 = np.asarray(np.broadcast_to(evaluate_basis_term(f"{cid}({args_s})", {**env0, **c_obj.parameter_values, "loc_s": 1.0}, strict=True, concept_registry=c_idx), y_vec.shape), dtype=float)
                    if np.all(np.isfinite(g0)) and float(np.std(g0)) > 1e-8:
                        sol0 = np.linalg.lstsq(np.column_stack([g0, np.ones_like(g0)]), y_vec, rcond=None)[0]
                        a0, c0 = float(np.clip(sol0[0], -18.0, 18.0)), float(np.clip(sol0[1], -8.0, 8.0))
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError):
                    pass
                init = {**c_obj.parameter_values, "loc_s": 1.0, "loc_a": a0, "loc_c": c0}
                modes = [({**c_obj.parameter_values, "loc_s": 1.0}, None, None)] if n_rows <= 3 else []
                modes.append((c_obj.parameter_values if c_p else None, {"loc_s": 1.0} if n_rows <= 4 else None, {"loc_s": 0.35} if n_rows <= 4 else None))
                if c_p and n_rows >= 4:
                    modes.append((None, {**c_obj.parameter_values, "loc_s": 1.0}, {**{p: 0.45 for p in c_p}, "loc_s": 0.35}))
                for frz, p_mean, p_prec in modes:
                    fit = fit_symbolic_regularized(expr, fnames, x_mat, y_vec, (*c_p, *loc_p), param_bounds=bnds, param_init=init, prior_mean=p_mean, prior_precision_sqrt=p_prec,
                                                   prior_param_names=tuple(p_mean or ()), frozen_params=frz, noise_sigma=sigma, concept_registry=c_idx, max_nfev=80, compute_support_summary=False)
                    if fit.get("ok"):
                        sub, ver = _light_structural_clone(th_c), int(c_obj.version)
                        if c_p and (frz is None or any(p not in frz for p in c_p)):
                            ver += 1
                            sub.register_concept_node(replace(c_obj, version=ver, parameter_values={p: float(fit["params"][p]) for p in c_p}))
                        _upsert_mech_node(sub, f"ncal_{cal_obs.domain}", cal_obs.domain, expr, ("loc_a", "loc_c"), ("loc_s",), {k: fit["params"][k] for k in loc_p}, {cid: ver})
                        cands.append((score_fn(float(fit["rmse"]), int(fit["effective_dof"])), float(fit["rmse"]), sub))
    for item in th_c.retrieve_executable_hypotheses(cal_obs, include_archived=True, max_candidates=8)[:3]:
        nd = th_c.nodes.get(str(item.get("node_id", "")))
        sm_raw = (nd.metadata or {}).get("symbolic_mechanism") if nd is not None else None
        if not isinstance(sm_raw, dict) or any(cid in str(sm_raw.get("expression", "")) for cid in c_idx):
            continue
        sm = SymbolicMechanism.from_dict(sm_raw)
        if all_p := tuple(dict.fromkeys([*sm.linear_parameters, *sm.nonlinear_parameters])):
            fit_d = fit_symbolic_regularized(sm.expression, fnames, x_mat, y_vec, all_p, param_bounds={p: sm.parameter_constraints.get(p, (-25.0, 25.0)) for p in all_p}, param_init=sm.parameter_values,
                                             prior_mean=sm.parameter_values, prior_precision_sqrt={p: 0.35 for p in all_p}, prior_param_names=all_p, noise_sigma=sigma, max_nfev=80, compute_support_summary=False)
            if fit_d.get("ok"):
                sub = _light_structural_clone(th_c)
                _upsert_mech_node(sub, f"ncal_d_{cal_obs.domain}", cal_obs.domain, sm.expression, sm.linear_parameters, sm.nonlinear_parameters, {p: fit_d["params"][p] for p in all_p})
                cands.append((score_fn(float(fit_d["rmse"]), int(fit_d["effective_dof"])), float(fit_d["rmse"]), sub))
    if min((c[1] for c in cands), default=float("inf")) > tol and len(fnames) >= 2 and n_rows >= 2:
        d_f, z_f = (fnames[1], fnames[0]) if float(np.min(x_mat[:, 0])) < -0.05 and float(np.min(x_mat[:, 1])) >= 0.0 else (fnames[0], fnames[1])
        templates = [(f"loc_a * {d_f} + loc_b * {z_f} + loc_c", ("loc_a", "loc_b", "loc_c"), {"loc_a": 1.0, "loc_b": 0.5, "loc_c": 0.0}, None, None)]
        if n_rows >= 6:
            templates += [(f"loc_a * sin(loc_w * maximum({d_f}, 0.0)) * exp(-0.22 * maximum({d_f}, 0.0)) + loc_b * {z_f} + loc_c", ("loc_a", "loc_w", "loc_b", "loc_c"), {"loc_a": 2.0, "loc_w": 2.0, "loc_b": 0.5, "loc_c": 0.0}, {"loc_w": 2.0}, {"loc_w": 0.25}),
                          (f"loc_a * maximum({d_f}, 0.0) * exp(-loc_k * maximum({d_f}, 0.0)) + loc_b * {z_f} + loc_c", ("loc_a", "loc_k", "loc_b", "loc_c"), {"loc_a": 3.5, "loc_k": 0.9, "loc_b": -0.5, "loc_c": 0.0}, {"loc_k": 0.9}, {"loc_k": 0.25})]
        fb_bnds = {"loc_a": (-20.0, 20.0), "loc_b": (-10.0, 10.0), "loc_c": (-10.0, 10.0), "loc_w": (0.4, 5.0), "loc_k": (0.05, 4.0)}
        for t_expr, t_p, t_init, pm, ps in templates:
            fit_l = fit_symbolic_regularized(t_expr, fnames, x_mat, y_vec, t_p, param_bounds={p: fb_bnds[p] for p in t_p}, param_init=t_init,
                                             prior_mean=pm, prior_precision_sqrt=ps, prior_param_names=tuple(pm or ()), noise_sigma=sigma, max_nfev=80, compute_support_summary=False)
            if fit_l.get("ok"):
                sub, lin_p = _light_structural_clone(th_c), tuple(p for p in t_p if p in {"loc_a", "loc_b", "loc_c"})
                _upsert_mech_node(sub, f"ncal_l_{cal_obs.domain}", cal_obs.domain, t_expr, lin_p, [p for p in t_p if p not in lin_p], {p: fit_l["params"][p] for p in t_p})
                cands.append((score_fn(float(fit_l["rmse"]), int(fit_l["effective_dof"])), float(fit_l["rmse"]), sub))
    return min(cands, key=lambda item: (item[0], item[1]))[2] if cands else th_c

def evaluate_nested_calibration_on_theory(theory: GlobalTheoryState, policy: LearnedRevisionPolicy, spec: U4LineageSpec, arm: str = "11_U4_FullHegel") -> dict[str, Any]:
    pre_dig, roles = str(theory.full_checkpoint_digest(policy)), spec.private_truth.nested_task_roles
    by_n_vals, good_vals, bad_vals = ({n: [] for n in U4_NESTED_CAL_SIZES} for _ in range(3))
    per_task, allow_c = {}, bool(U4_HEGEL_ARM_FLAGS.get(arm, {"structure_growth": True})["structure_growth"])
    for task in spec.nested_calibration_tasks:
        per_task[task.task_id], t_role = {}, roles.get(task.task_id, "")
        for n_cal in U4_NESTED_CAL_SIZES:
            th_cal = _calibrate_theory_slice_readonly(theory, task.calibration_by_n[n_cal], allow_concepts=allow_c)
            u_val = float(_evaluate_probes_readonly(th_cal, policy, task.probes, verify_digest=False)["utility"] or 0.0)
            per_task[task.task_id][str(n_cal)] = u_val
            by_n_vals[n_cal].append(u_val)
            (good_vals[n_cal] if t_role == "good_prior" else bad_vals[n_cal]).append(u_val)
    if str(theory.full_checkpoint_digest(policy)) != pre_dig:
        raise U4ProtocolError("Nested calibration mutated terminal state digest!")
    by_n_cal = {str(n): round(float(np.mean(by_n_vals[n])), 6) if by_n_vals[n] else 0.0 for n in U4_NESTED_CAL_SIZES}
    return {"by_n_cal": by_n_cal, "utilities_by_n": dict(by_n_cal), "per_task": per_task, "state_digest_unchanged": True,
            "good_prior_by_n_cal": {str(n): round(float(np.mean(good_vals[n])), 6) if good_vals[n] else None for n in U4_NESTED_CAL_SIZES},
            "bad_prior_by_n_cal": {str(n): round(float(np.mean(bad_vals[n])), 6) if bad_vals[n] else None for n in U4_NESTED_CAL_SIZES}}

def _compute_selective_propagation_metrics(spec: U4LineageSpec, terminal_per_probe: Mapping[str, Mapping[str, Any]], domain_history_utilities: Mapping[str, Sequence[tuple[int, float]]]) -> dict[str, float | None]:
    roles, sent_ep, buckets = spec.private_truth.domain_roles, int(spec.private_truth.sentinel_episode_index), {"fam_a": [], "exc": [], "relift": [], "undet": []}
    for pr_info in terminal_per_probe.values():
        u_val, role = float(pr_info["utility"]), roles.get(str(pr_info["domain"]), "")
        if role in {"family_a_shared", "family_a_relift", "family_a_sentinel", "wormhole_scaled_permuted"}:
            buckets["fam_a"].append(u_val)
        for rk, bk in (("family_a_local_exception", "exc"), ("family_a_relift", "relift"), ("underdetermined", "undet")):
            if role == rk:
                buckets[bk].append(u_val)
    fam_b_drops: list[float] = []
    for dom, role in roles.items():
        if role == "family_b_control":
            hist = domain_history_utilities.get(dom, ())
            pre, post = [u for ep_i, u in hist if ep_i < sent_ep], [u for ep_i, u in hist if ep_i >= sent_ep]
            if pre and post:
                fam_b_drops.append(max(0.0, max(pre) - min(post)))
            elif term_b := [float(p["utility"]) for p in terminal_per_probe.values() if str(p["domain"]) == dom]:
                fam_b_drops.append(max(0.0, 1.0 - float(np.mean(term_b))))
    mean_or_none = lambda xs: round(float(np.mean(xs)), 6) if xs else None
    return {"family_a_high_utility": mean_or_none(buckets["fam_a"]), "family_b_degradation": round(float(max(fam_b_drops)), 6) if fam_b_drops else 0.0,
            "local_exception_utility": mean_or_none(buckets["exc"]), "retro_relift_utility": mean_or_none(buckets["relift"]), "underdetermined_utility": mean_or_none(buckets["undet"])}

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
    proto_dig = _json_sha256(proto_dict)
    stream_ckpt = (Path(out_dir) / "checkpoints" / "streams" / f"{stream_key}.json") if out_dir is not None else None
    if stream_ckpt is not None and stream_ckpt.exists():
        cached = read_json_checkpoint(stream_ckpt)
        if isinstance(cached, dict) and cached.get("protocol_digest") == proto_dig and cached.get("status") == "completed":
            return dict(cached["result"])
    flags = U4_HEGEL_ARM_FLAGS[arm]
    budget = {**U4_BUDGET_DEFAULTS, **(proto_dict.get("budget") or {}), "max_calls_per_lineage": int(max_calls_per_lineage), "max_retries": int(max_retries)}
    if "max_active_queries_per_lineage" in proto_dict and "max_active_queries_per_lineage" not in (proto_dict.get("budget") or {}):
        budget["max_active_queries_per_lineage"] = int(proto_dict["max_active_queries_per_lineage"])
    lin_q, pts = max(0, int(budget["max_active_queries_per_lineage"])), int(budget["active_query_points_per_call"])
    oracle = spec.oracle.clone_budget_clean(max_calls=lin_q, max_total_rows=lin_q * pts, max_points_per_call=pts) if lin_q > 0 else None
    lin_forb = tuple(sorted({*(p.probe_id for ep in spec.episodes for p in (*ep.eval_probes, *ep.retention_probes)), *(p.probe_id for p in spec.terminal_probes), *(t.task_id for t in spec.nested_calibration_tasks), *(p.probe_id for t in spec.nested_calibration_tasks for p in t.probes)}))
    proposer = None if transport == "zero_token" else U4JournaledProposer(
        stream_key=stream_key, allow_concept_invention=flags["structure_growth"], transport=transport, model=model, reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds, max_calls_per_lineage=int(budget["max_calls_per_lineage"]), max_retries=int(budget["max_retries"]),
        max_patches=int(budget["max_patches"]), use_bwrap_isolation=use_bwrap_isolation, out_dir=out_dir,
        run_nonce=str(proto_dict.get("run_nonce", "u4_run")), mock_response_fn=mock_response_fn, extra_forbidden_strings=lin_forb)
    state, policy, current_gen = GlobalTheoryState(), build_u4_calibrated_initial_policy(), 0
    state.lineage_id, state.generation_index = spec.lineage_id, 0
    eng, t0_cpu = make_u4_hegel_engine(arm, policy, oracle=oracle, external_proposer=proposer, transport=transport, budget=budget), time.process_time()
    public_trajectory, episode_timeline, blanket_ratios, domain_hist_utils = [], [], [], {}
    state_version = total_abstentions = total_errors = 0
    status = "completed"
    for ep in spec.episodes:
        if int(ep.generation_index) > current_gen:
            if flags["policy_learning"] and public_trajectory:
                policy = update_policy_from_generation_trajectories(policy, [{"trajectory_id": stream_key, "split": "public", "steps": list(public_trajectory)}], delayed_reuse_weight=0.5)
            current_gen = state.generation_index = int(ep.generation_index)
            rem_lin_q = max(0, lin_q - (int(oracle.calls_used) if oracle is not None else 0))
            eng = make_u4_hegel_engine(arm, policy, oracle=oracle, external_proposer=proposer, transport=transport,
                                       budget={**budget, "max_active_queries_per_generation": min(int(budget["max_active_queries_per_generation"]), rem_lin_q), "max_active_queries_per_lineage": rem_lin_q},
                                       active_query_ledger_baseline_ids=frozenset(state.active_query_ledger))
        pred_step, pre_state = 3 * int(ep.episode_index), state.clone(purpose="revision_candidate")
        calls_before = len(proposer.call_receipts) if proposer is not None else 0
        exp_before, cand_before, q_before = _receipt_count(state, "explain_obligation"), _receipt_count(state, "candidate_eval"), set(state.active_query_ledger)
        rep = None
        try:
            for obs in ep.observations:
                rep = eng.hegel_step(state, obs)
        except InfraExecutionPausedError:
            status = "paused_cli_failure"
            break
        if proposer is not None and any((not r.usage_known) or r.usage_unknown_attempt_count > 0 for r in proposer.call_receipts):
            status = "paused_unknown_usage"
            break
        assert rep is not None
        calls_ep = (len(proposer.call_receipts) if proposer is not None else 0) - calls_before
        verif_ep, fits_ep = _receipt_count(state, "explain_obligation") - exp_before, max(1, _receipt_count(state, "candidate_eval") - cand_before)
        q_ep = sum(1 for qid in (set(state.active_query_ledger) - q_before) if state.active_query_ledger[qid].get("status") == "succeeded")
        dts = [deepcopy(d) for d in (getattr(rep, "decision_transitions", None) or ())]
        for dt_item in dts:
            if isinstance(dt_item, dict) and isinstance(dt_item.get("actual_action_cost"), dict):
                dt_item["actual_action_cost"].pop("elapsed_ms", None)
        dt0 = dts[0] if dts and isinstance(dts[0], dict) else {}
        elig_actions, pol_sel = list(dt0.get("eligible_actions") or ()), str(dt0.get("policy_selected_action") or dt0.get("selected_meta_action") or "ExploreStructure")
        v_ratio: float | None = None
        if len(pre_state.obligations) > 0 and rep.chosen_action not in {"Reuse", "NoChange"}:
            tb = DynamicRevisionBlanket.compute_candidate_blanket(pre_state, state)
            v_ratio = round(len(tb.obligations_to_reverify) / float(len(pre_state.obligations)), 6)
            if len(spec.episodes) <= 12 or int(ep.episode_index) in {1, len(spec.episodes) // 2, len(spec.episodes) - 1}:
                b_aud = audit_blanket_with_fault_injection(_light_structural_clone(pre_state), _light_structural_clone(state), fault_mode="none")
                v_ratio = round(float(b_aud["v_blanket_over_v_full"]), 6) if (b_aud.get("audit_passed") and b_aud.get("v_blanket_over_v_full") is not None) else None
            if v_ratio is not None:
                blanket_ratios.append(v_ratio)
        last_obs = ep.observations[-1]
        step_valid = bool(rep.contradiction_resolved and math.isfinite(float(rep.final_rmse)) and float(rep.final_rmse) <= float(last_obs.tolerance) + 1e-9)
        public_trajectory.append(_traj_step_record(ep.generation_index, last_obs, rep, dts, verif_ep=verif_ep, fits_ep=fits_ep, step_valid=step_valid))
        state_version += 1
        ev_res, ret_res = _evaluate_probes_readonly(state, policy, ep.eval_probes, verify_digest=False), _evaluate_probes_readonly(state, policy, ep.retention_probes, verify_digest=False)
        total_abstentions += int(ev_res["abstentions"]) + int(ret_res["abstentions"])
        total_errors += int(ev_res["errors"]) + int(ret_res["errors"])
        for pr_meta in (*ev_res["per_probe"].values(), *ret_res["per_probe"].values()):
            domain_hist_utils.setdefault(str(pr_meta["domain"]), []).append((int(ep.episode_index), float(pr_meta["utility"])))
        episode_timeline.append({"episode_index": int(ep.episode_index), "generation_index": int(ep.generation_index), "domain": last_obs.domain,
            "prediction_time_step": pred_step, "observation_time_step": pred_step + 1, "state_version": state_version, "scoring_time_step": pred_step + 2,
            "episode_utility": ev_res["utility"], "retention_utility": ret_res["utility"], "zero_call_closed": bool(calls_ep == 0 and step_valid),
            "eligible_actions": elig_actions, "policy_selected_action": pol_sel, "authorized_action": str(dt0.get("authorized_action") or pol_sel),
            "executed_action": str(dt0.get("executed_action") or rep.chosen_action), "override_reason": str(dt0.get("override_reason") or ""),
            "llm_calls_in_episode": calls_ep, "active_queries_in_episode": q_ep, "fits_in_episode": fits_ep, "verifications_in_episode": verif_ep, "v_blanket_over_v_full": v_ratio})
    if status == "completed" and flags["policy_learning"] and public_trajectory:
        policy = update_policy_from_generation_trajectories(policy, [{"trajectory_id": stream_key, "split": "public", "steps": list(public_trajectory)}], delayed_reuse_weight=0.5)
    cpu_ms = round((time.process_time() - t0_cpu) * 1000.0, 3)
    raw_receipts = [{**(r.to_dict() if isinstance(r, ProposerCallReceipt) else dict(r)), "lineage_id": spec.lineage_id, "arm_label": arm} for r in (proposer.call_receipts if proposer is not None else ())]
    if (unknown_cnt := sum(1 for r in raw_receipts if (not bool(r.get("usage_known", True))) or int(r.get("usage_unknown_attempt_count", 0) or 0) > 0)) > 0:
        status = "paused_unknown_usage"
    term_eval = _evaluate_probes_readonly(state, policy, spec.terminal_probes, verify_digest=True) if status == "completed" else {"utility": None, "per_probe": {}, "abstentions": 0, "errors": 0}
    total_abstentions += int(term_eval["abstentions"])
    total_errors += int(term_eval["errors"])
    if status == "completed" and total_errors > 0:
        status = "engine_contract_error"
    nested_curve = evaluate_nested_calibration_on_theory(state, policy, spec, arm=arm) if status == "completed" else {}
    sel_metrics = _compute_selective_propagation_metrics(spec, term_eval["per_probe"], domain_hist_utils) if status == "completed" else {}
    ep_utils = [float(e["episode_utility"]) for e in episode_timeline if e["episode_utility"] is not None]
    ret_utils = [float(e["retention_utility"]) for e in episode_timeline if e["retention_utility"] is not None]
    forgetting_drop = 0.0
    for seq_u in domain_hist_utils.values():
        peak = -1.0
        for _, u_v in seq_u:
            if peak >= 0.0:
                forgetting_drop = max(forgetting_drop, peak - u_v)
            peak = max(peak, u_v)
    q_attempts = list(state.active_query_ledger.values())
    q_succ = sum(1 for q in q_attempts if q.get("status") == "succeeded")
    zc_rate = round(sum(1 for e in episode_timeline if e["zero_call_closed"]) / len(episode_timeline), 6) if episode_timeline else 0.0
    tok_est = estimate_serialized_prefix_tokens(spec)
    non_llm_work = {"fits": int(sum(int(e["fits_in_episode"]) for e in episode_timeline)), "verifications": int(sum(int(e["verifications_in_episode"]) for e in episode_timeline)),
                    "cpu_ms": cpu_ms, "serialized_prefix_tokens": int(tok_est["approx_bpe_tokens"]), "serialized_prefix_token_details": tok_est,
                    "v_blanket_over_v_full": round(float(np.mean(blanket_ratios)), 6) if blanket_ratios else None, "active_query_attempts": len(q_attempts),
                    "active_query_succeeded": q_succ, "active_query_failed": len(q_attempts) - q_succ,
                    "active_query_rows_requested": sum(int(q.get("requested_rows", 0) or 0) for q in q_attempts),
                    "successful_zero_call_closure_rate": zc_rate, "budget_exhaustion": getattr(proposer, "budget_exhaustion", None)}
    result: dict[str, Any] = {
        "lineage_id": spec.lineage_id, "arm": arm, "is_online": True, "status": status, "assigned_account": account_name,
        "online_utility_mean": round(float(np.mean(ep_utils)), 6) if (status == "completed" and ep_utils) else None,
        "terminal_utility": term_eval["utility"] if status == "completed" else None, "historical_retention_mean": round(float(np.mean(ret_utils)), 6) if ret_utils else None,
        "forgetting_max_drop": round(float(forgetting_drop), 6), "selective_propagation_metrics": sel_metrics, "nested_calibration_curve": nested_curve,
        "episode_timeline": episode_timeline, "successful_zero_call_closure_rate": zc_rate, "call_ledger": _format_ledger(raw_receipts),
        "non_llm_work": non_llm_work, "final_state_digest": _deterministic_hegel_state_digest(state, policy), "state_snapshot": _build_state_snapshot(state, policy),
        "raw_call_receipts": raw_receipts, "engine_error_count": int(total_errors), "scientific_abstention_count": int(total_abstentions), "unknown_usage_count": int(unknown_cnt)}
    if stream_ckpt is not None and status == "completed":
        write_json_checkpoint(stream_ckpt, {"protocol_digest": proto_dig, "status": status, "result": result}, base=stream_ckpt, allow_nan=False)
    return result

def run_u4_do_pi_intervention(spec: U4LineageSpec, state: GlobalTheoryState, *, episode_index: int, pi_a: LearnedRevisionPolicy, pi_b: LearnedRevisionPolicy, budget_overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    pre_dig, ep, b_cfg, outcomes = str(state.full_checkpoint_digest(pi_a)), spec.episodes[int(episode_index)], {**U4_BUDGET_DEFAULTS, **(dict(budget_overrides) if budget_overrides else {})}, {}
    for label, pol in (("pi_a", pi_a), ("pi_b", pi_b)):
        th_c, pol_c, q_cap = state.clone(purpose="isolated_branch"), LearnedRevisionPolicy.from_dict(pol.to_dict()), int(b_cfg["max_active_queries_per_lineage"])
        orc_c = spec.oracle.clone_budget_clean(max_calls=q_cap, max_total_rows=max(0, q_cap * 4), max_points_per_call=4) if q_cap > 0 else None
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
    h_minus = state_with_h.clone(purpose="isolated_branch").clone_without_concepts(cids, allow_rediscovery=False) if cids else GlobalTheoryState()
    gen_eps, out = (spec.generation_episodes(generation_index) or spec.episodes[:2]), {}
    for tag, th_init in (("h_plus", h_plus), ("h_minus", h_minus)):
        pol_in, orc = LearnedRevisionPolicy.from_dict(policy.to_dict()), spec.oracle.clone_budget_clean(max_calls=2, max_total_rows=8, max_points_per_call=4)
        eng = make_u4_hegel_engine("11_U4_FullHegel" if tag == "h_plus" else "01_U4_LocalPolicy", pol_in, oracle=orc, transport="zero_token", active_query_ledger_baseline_ids=frozenset(th_init.active_query_ledger))
        steps = [_traj_step_record(ep.generation_index, ep.observations[-1], rep := eng.hegel_step(th_init, ep.observations[-1]), [deepcopy(d) for d in (getattr(rep, "decision_transitions", None) or ())]) for ep in gen_eps]
        pol_next = update_policy_from_generation_trajectories(pol_in, [{"trajectory_id": f"{spec.lineage_id}__{tag}", "split": "public", "steps": steps}])
        out[tag] = {"features": [s["executed_feature_vector"] for s in steps], "actions": [s["chosen_action"] for s in steps], "next_policy_digest": pol_next.policy_digest()}
    if str(state_with_h.full_checkpoint_digest(policy)) != pre_dig:
        raise U4ProtocolError("run_u4_do_h_intervention mutated caller state!")
    return {**out, "features_changed": out["h_plus"]["features"] != out["h_minus"]["features"], "policy_trajectory_altered": out["h_plus"]["next_policy_digest"] != out["h_minus"]["next_policy_digest"]}

# --- 4. Exact Contrasts (`Z11`), Gates, Scale Diagnostics, & Two-Stage Suite Runner ---

def compute_u4_paired_contrast(vals_a: Sequence[float | Decimal], vals_b: Sequence[float | Decimal], *, estimand: str = "A - B") -> dict[str, Any]:
    if len(vals_a) != len(vals_b):
        raise ValueError("Paired contrast requires equal-length vectors")
    if not vals_a:
        return {"estimand": estimand, "n_lineages": 0, "mean": None, "mcid_005_supported": False}
    units, scale = scaled_decimal_units([*vals_a, *vals_b])
    n = len(vals_a)
    deltas = [a - b for a, b in zip(units[:n], units[n:])]
    bootstrap, low, high = scaled_paired_bootstrap_ci(deltas, scale, full_precision_ci=True)
    return {"estimand": estimand, "n_lineages": n, "per_lineage": [round(d / scale, 6) for d in deltas], "mean": bootstrap["mean_delta"],
            "bootstrap": bootstrap, "sign_test": exact_sign_test_two_sided(deltas, eps=0), "wilcoxon": exact_wilcoxon_signed_rank(deltas, eps=0),
            "decision_outcome": "positive" if low > 0 else ("negative" if high < 0 else "inconclusive_direction"), "mcid_005_supported": bool(low >= Fraction(1, 20))}

def compute_u4_factorial_contrasts(arm_scores_by_lineage: Mapping[str, Mapping[str, float | Decimal]]) -> dict[str, Any]:
    if not (lids := [l for l in sorted(arm_scores_by_lineage) if all(arm_scores_by_lineage[l].get(a) is not None for a in U4_HEGEL_ARMS)]):
        return {"status": "incomplete", "n_lineages": 0, "interaction": None, "secondary": {}}
    units, scale = scaled_decimal_units(arm_scores_by_lineage[l][a] for l in lids for a in U4_HEGEL_ARMS)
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

def verify_u4_timeline_causality(row: Mapping[str, Any]) -> list[str]:
    arm, is_online = str(row.get("arm", "")), bool(row.get("is_online", True))
    if arm == "Offline_FullHistoryBatch":
        return ["offline_batch_pooled_as_online"] if (is_online or row.get("online_utility_mean") is not None) else []
    issues = [] if is_online else [f"online_arm_marked_offline:{arm}"]
    prev_ver, prev_score_t = 0, -1
    for item in row.get("episode_timeline") or ():
        tp, to, ts, sv = int(item["prediction_time_step"]), int(item["observation_time_step"]), int(item["scoring_time_step"]), int(item["state_version"])
        if not (tp <= to <= ts):
            issues.append(f"non_causal_episode_timestamps:{tp},{to},{ts}")
        if prev_score_t >= 0 and tp < prev_score_t:
            issues.append(f"cross_episode_time_inversion:{tp}<{prev_score_t}")
        if sv <= prev_ver:
            issues.append(f"non_monotonic_state_version:{sv}<={prev_ver}")
        prev_ver, prev_score_t = sv, ts
    return issues

def evaluate_u4_gates(rows: Sequence[Mapping[str, Any]], conservation: Mapping[str, Any], primary_contrasts: Mapping[str, Mapping[str, Any]], cost_ratios: Mapping[str, float | None]) -> dict[str, Any]:
    tl_issues = [iss for r in rows for iss in verify_u4_timeline_causality(r)]
    err_tot, unk_tot, all_done = sum(int(r.get("engine_error_count", 0) or 0) for r in rows), sum(int(r.get("unknown_usage_count", 0) or 0) for r in rows), all(r.get("status") == "completed" for r in rows)
    integ_ok = bool(all_done and err_tot == 0 and unk_tot == 0 and bool(conservation.get("conserved")) and not tl_issues)
    integ_gate = {"passed": integ_ok, "all_streams_completed": all_done, "engine_error_count": err_tot, "unknown_usage_count": unk_tot, "ledger_conserved": bool(conservation.get("conserved")), "timeline_violations": tl_issues}
    scr_by_base: dict[str, Any] = {}
    for key, contrast in primary_contrasts.items():
        deltas, mean_d, ratio = contrast.get("per_lineage") or [], contrast.get("mean"), cost_ratios.get(key)
        if not deltas or mean_d is None:
            scr_by_base[key] = {"passed": False, "reason": "incomplete_pairs"}
            continue
        non_inf, max_drop = sum(1 for d in deltas if float(d) >= -0.02 - 1e-12) / len(deltas), max(0.0, -min(float(d) for d in deltas))
        path_a, path_b = (float(mean_d) >= 0.02 - 1e-12 and non_inf >= 0.75 - 1e-12), (float(mean_d) >= -0.02 - 1e-12 and (ratio is not None and float(ratio) <= 0.80 + 1e-12))
        scr_by_base[key] = {"passed": bool(integ_ok and max_drop <= 0.05 + 1e-12 and (path_a or path_b)), "mean_delta": float(mean_d),
                            "non_inferior_fraction": round(non_inf, 6), "max_single_world_drop": round(max_drop, 6), "scope1_v2_ratio": ratio,
                            "quality_lead_path": path_a, "efficiency_lead_path": path_b}
    return {"contract_integrity_gate": integ_gate, "stage1_investment_screening_gate": {"passed": bool(integ_ok and scr_by_base and all(v["passed"] for v in scr_by_base.values())), "by_baseline": scr_by_base}}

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

@contextmanager
def _account_env_context(account_name: str | None) -> Any:
    prev = os.environ.get("CODEX_ROUTER_ACCOUNT")
    try:
        if account_name:
            os.environ["CODEX_ROUTER_ACCOUNT"] = account_name
        yield
    finally:
        if account_name:
            os.environ.pop("CODEX_ROUTER_ACCOUNT", None) if prev is None else os.environ.__setitem__("CODEX_ROUTER_ACCOUNT", prev)
        shutdown_prediction_workers()

def _execute_single_u4_job(job: tuple[Any, ...]) -> dict[str, Any]:
    spec, arm, protocol, out_dir_str, account_name = job
    out_dir, proto_d = (Path(out_dir_str) if out_dir_str else None), dict(protocol)
    proto_dig = _json_sha256(proto_d)
    ext_ckpt = (out_dir / "checkpoints" / "streams" / f"{spec.lineage_id}__{arm}.json") if (out_dir is not None and arm not in U4_HEGEL_ARMS) else None
    if ext_ckpt is not None and ext_ckpt.exists():
        cached = read_json_checkpoint(ext_ckpt)
        if isinstance(cached, dict) and cached.get("protocol_digest") == proto_dig and cached.get("status") == "completed":
            return dict(cached["result"])
    kw = {"protocol": proto_d, "out_dir": out_dir, "transport": str(proto_d["transport"]), "model": str(proto_d["model"]), "reasoning_effort": str(proto_d["reasoning_effort"]),
          "timeout_seconds": float(proto_d["timeout_seconds"]), "max_calls_per_lineage": int(proto_d["budget"]["max_calls_per_lineage"]),
          "max_retries": int(proto_d["budget"]["max_retries"]), "use_bwrap_isolation": bool(proto_d.get("use_bwrap_isolation", True)), "account_name": account_name}
    with _account_env_context(account_name):
        if arm in U4_HEGEL_ARMS:
            return run_u4_hegel_stream(spec, arm, **kw)
        res = dict(_load_external_baselines().run_u4_external_stream(spec, arm, **kw))
        res["call_ledger"] = _format_ledger(res.get("raw_call_receipts") or ())
        if ext_ckpt is not None and res.get("status") == "completed":
            write_json_checkpoint(ext_ckpt, {"protocol_digest": proto_dig, "status": "completed", "result": res}, base=ext_ckpt, allow_nan=False)
        return res

def _dispatch_u4_jobs_bounded(jobs: Sequence[tuple[Any, ...]], *, workers: int, accounts: tuple[str, ...], max_workers_per_account: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if not jobs:
        return [], {a: 0 for a in accounts}
    cap, peak = min(max(1, int(workers)), len(jobs), max_workers_per_account * len(accounts)), {a: 0 for a in accounts}
    if cap == 1:
        rows = []
        for idx, jb in enumerate(jobs):
            acc = accounts[idx % len(accounts)]
            peak[acc] = max(peak[acc], 1)
            rows.append(_execute_single_u4_job((*jb[:4], acc)))
        return rows, peak
    shutdown_prediction_workers()
    active, results = {a: 0 for a in accounts}, [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=cap, mp_context=get_context("fork")) as ex:
        pending, nxt = {}, 0
        while nxt < len(jobs) or pending:
            while nxt < len(jobs) and len(pending) < cap:
                acc = min(active, key=active.__getitem__)
                if active[acc] >= max_workers_per_account:
                    break
                active[acc] = active.pop(acc) + 1
                peak[acc] = max(peak[acc], active[acc])
                pending[ex.submit(_execute_single_u4_job, (*jobs[nxt][:4], acc))] = (nxt, acc)
                nxt += 1
            for fut in wait(pending, return_when=FIRST_COMPLETED)[0]:
                pos, acc = pending.pop(fut)
                try:
                    results[pos] = fut.result()
                finally:
                    active[acc] -= 1
    return [r for r in results if r is not None], peak

def _seal_directory_sha256(out_dir: Path) -> Path:
    files = [p for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"]
    sums_path, tmp_path = out_dir / "SHA256SUMS.txt", out_dir / f".SHA256SUMS.{uuid4().hex}.tmp"
    tmp_path.write_text("".join(f"{sha256_bytes(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in files), encoding="utf-8")
    os.replace(tmp_path, sums_path)
    return sums_path
def verify_u4_sha256sums(out_dir: Path) -> int:
    if not (sums_path := Path(out_dir) / "SHA256SUMS.txt").is_file(): raise U4ProtocolError(f"Missing SHA256SUMS.txt in {out_dir}")
    entries = [ln for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for dig, rel in (ln.split("  ", 1) for ln in entries):
        if sha256_bytes(Path(out_dir) / rel) != dig: raise U4ProtocolError(f"SHA256 mismatch on {rel}")
    return len(entries)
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
def run_u4_benchmark(*, out_dir: Path, suite: str = "pilot", stage: str = "stage1_external", mode: str = "mock", lineage_indices: str | Sequence[int] | None = None,
                     scale: str = "medium", model: str = "gpt-6.2-astra", reasoning_effort: str = "high", codex_accounts: str | Sequence[str] | None = None,
                     allow_retired_accounts: bool = False, max_workers_per_account: int = 8, workers: int = 8, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
                     max_calls_per_lineage: int = DEFAULT_MAX_CALLS_PER_LINEAGE, use_bwrap_isolation: bool = True, resume: bool = False, seal: bool = False) -> dict[str, Any]:
    if stage not in U4_STAGE_ARMS or mode not in {"zero_token", "mock", "live"}: raise ValueError(f"Invalid stage={stage!r} or mode={mode!r}")
    accounts, per_acc_cap, out_dir = parse_u4_codex_accounts(codex_accounts, allow_retired=allow_retired_accounts), resolve_u4_max_workers_per_account(max_workers_per_account), Path(out_dir).resolve()
    if (out_dir / "SHA256SUMS.txt").exists() and not resume: raise U4ProtocolError(f"{out_dir} is already sealed with SHA256SUMS.txt")
    out_dir.mkdir(parents=True, exist_ok=True)
    specs, arms = build_u4_suite_specs(suite, lineage_indices=lineage_indices, scale=scale), U4_STAGE_ARMS[stage]
    manifest = {"schema_version": "u4_benchmark_protocol_v1", "suite": suite, "scale": scale, "stage": stage, "arms": list(arms), "lineage_ids": [s.lineage_id for s in specs],
                "transport": mode, "transport_mode": mode, "model": model, "reasoning_effort": reasoning_effort, "codex_accounts": list(accounts), "max_workers_per_account": per_acc_cap,
                "timeout_seconds": float(timeout_seconds), "max_calls_per_lineage": int(max_calls_per_lineage), "max_retries": 1, "use_bwrap_isolation": bool(use_bwrap_isolation),
                "budget": {**U4_BUDGET_DEFAULTS, "max_calls_per_lineage": int(max_calls_per_lineage)}}
    proto_path = out_dir / "checkpoints" / "u4_protocol.json"
    if proto_path.exists():
        if not resume: raise U4ProtocolError(f"{out_dir} already holds checkpoints; pass --resume")
        protocol = read_json_checkpoint(proto_path)
        for k in ("suite", "scale", "arms", "lineage_ids", "transport", "model", "reasoning_effort"):
            if protocol.get(k) != manifest[k]: raise U4ProtocolError(f"--resume protocol mismatch on {k!r}")
    else:
        protocol = {**manifest, "run_nonce": uuid4().hex}
        write_json_checkpoint(proto_path, protocol, base=proto_path, allow_nan=False)
    rows, peak_per_account = _dispatch_u4_jobs_bounded([(s, arm, protocol, str(out_dir)) for s in specs for arm in arms], workers=workers, accounts=accounts, max_workers_per_account=per_acc_cap)
    all_receipts = [{**dict(c), "lineage_id": r["lineage_id"], "arm_label": r["arm"]} for r in rows for c in (r.get("raw_call_receipts") or ())]
    stream_ledgers = [_format_ledger([{**dict(c), "lineage_id": r["lineage_id"], "arm_label": r["arm"]} for c in (r.get("raw_call_receipts") or ())]) for r in rows]
    total_ledger, by_arm_ledger = _format_ledger(all_receipts), {a: _format_ledger(c for c in all_receipts if c["arm_label"] == a) for a in arms}
    conservation = cost_policy.assert_hierarchical_ledger_conservation(reference_arm_ledger=total_ledger, named_partition_ledgers={"arms": by_arm_ledger.values(), "streams": stream_ledgers}, context_label="U4 benchmark partition")
    if sum(int(r.get("unknown_usage_count", 0) or 0) for r in rows) > 0:
        conservation = {**conservation, "conserved": False, "reason": "unknown_usage_detected"}
    arm_summaries, non_llm_by_arm, online_by_arm_lid = {}, {}, {a: {} for a in arms}
    for a in arms:
        sub, is_on = [r for r in rows if r["arm"] == a], (a != "Offline_FullHistoryBatch")
        on_vals, tm_vals = [float(r["online_utility_mean"]) for r in sub if is_on and r.get("online_utility_mean") is not None], [float(r["terminal_utility"]) for r in sub if r.get("terminal_utility") is not None]
        rt_vals, fg_vals = [float(r["historical_retention_mean"]) for r in sub if r.get("historical_retention_mean") is not None], [float(r["forgetting_max_drop"]) for r in sub if r.get("forgetting_max_drop") is not None]
        for r in sub:
            if is_on and r.get("status") == "completed" and r.get("online_utility_mean") is not None:
                online_by_arm_lid[a][r["lineage_id"]] = float(r["online_utility_mean"])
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
            cost_ratios[key] = 1.0 if (t_11 == 0 and t_ex == 0) else (round(t_11 / t_ex, 6) if t_ex > 0 else None)
    if all(a in online_by_arm_lid for a in U4_HEGEL_ARMS):
        secondary_contrasts["hegel_2x2_factorial"] = compute_u4_factorial_contrasts({s.lineage_id: {a: online_by_arm_lid[a][s.lineage_id] for a in U4_HEGEL_ARMS if s.lineage_id in online_by_arm_lid[a]} for s in specs})
    if "11_U4_FullHegel" in online_by_arm_lid and "Online_SelfRefine" in online_by_arm_lid and (c_sr := [s.lineage_id for s in specs if s.lineage_id in online_by_arm_lid["11_U4_FullHegel"] and s.lineage_id in online_by_arm_lid["Online_SelfRefine"]]):
        secondary_contrasts["11_U4_FullHegel_minus_Online_SelfRefine"] = compute_u4_paired_contrast([online_by_arm_lid["11_U4_FullHegel"][l] for l in c_sr], [online_by_arm_lid["Online_SelfRefine"][l] for l in c_sr], estimand="11_U4_FullHegel - Online_SelfRefine")
    gates = evaluate_u4_gates(rows, conservation, primary_contrasts, cost_ratios)
    overall_status = ("paused_unknown_usage" if any(str(r.get("status", "")).startswith("paused_unknown_usage") for r in rows) else
                      "paused" if any(str(r.get("status", "")).startswith("paused") for r in rows) else "engine_contract_error" if any(r.get("status") != "completed" for r in rows) else "completed")
    summary: dict[str, Any] = {
        "schema_version": "u4_empowered_dialectical_summary_v1", "generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": overall_status, "pilot_descriptive_only": bool(len(specs) < 16),
        "protocol": protocol, "peak_workers_per_account": peak_per_account, "arm_summaries": arm_summaries, "offline_terminal_reference": arm_summaries.get("Offline_FullHistoryBatch"),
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
                     ("--workers", {"type": int, "default": 8}), ("--lineage-indices", {"type": str, "default": None}), ("--output-dir", {"type": Path, "required": True}), ("--resume", {"action": "store_true"}), ("--seal", {"action": "store_true"})):
        ap.add_argument(flag, **kw)
    return ap.parse_args(argv)
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "live" and not args.allow_paid_live: raise SystemExit("Refusing live paid execution without --allow-paid-live.")
    if args.suite == "scale_ladder" and args.mode == "zero_token":
        diag, out = run_u4_scale_diagnostics(build_u4_scale_ladder_suite(0)), Path(args.output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        write_json_checkpoint(out / "u4_scale_diagnostics.json", diag, base=out / "u4_scale_diagnostics.json", indent=2)
        if args.seal: _seal_directory_sha256(out)
        print(json.dumps({"status": "completed", "mode": "zero_token_scale_ladder", "scales": list(diag["scales"])}, indent=2)); return
    s = run_u4_benchmark(out_dir=args.output_dir, suite=args.suite, stage=args.stage, mode=args.mode, lineage_indices=args.lineage_indices, model=args.model, reasoning_effort=args.reasoning_effort,
                         codex_accounts=args.codex_accounts, max_workers_per_account=args.max_workers_per_account, workers=args.workers, resume=args.resume, seal=args.seal)
    print(json.dumps({"status": s["status"], "pilot_descriptive_only": s["pilot_descriptive_only"], "calls": s["cost"]["total"]["call_count"], "conserved": s["cost"]["conservation"]["conserved"],
                      "integrity_gate": s["gates"]["contract_integrity_gate"]["passed"], "stage1_gate": s["gates"]["stage1_investment_screening_gate"]["passed"]}, indent=2))
if __name__ == "__main__": main()
