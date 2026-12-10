"""
Hegel v2.1 SciGym — Six-Arm Paid Experiment Runner, Opaque Episode Relabeling Wrapper,
Current-Condition Archive, Schema-Aware <7k Prompt Renderer, Incumbent-Challenger Reflective Control,
Sharpened T- Attribution, Decision-Relevant Active Probing, Engine-Matched v2.1 Hard Controls,
and Frozen Pilot-10B / Final-15 Gate Evaluator.

Closes ALL 4 `6.2 Astra Pro` P1 Blockers & Q2/Q3 Specifications (`03_web_diagnosis.md` & `04_triage_decision.md`):
  1. P1-1 (Opaque Episode Relabeling): Wraps broker, `partial_xml`, observations, and action menu inside
     `OpaqueEpisodeRelabeler` BEFORE building a single prompt. Renders ONLY `episode_handle` (`EPISODE_XX`),
     runs `relabeler.audit_zero_identifier_leak(...)` on EVERY rendered prompt, action menu, and receipt
     (raising `RuntimeError` immediately on any leak), and keeps inverse SBML unmapping strictly in the
     parent evaluator/scorer after write-once lock.
  2. P1-2 (Current-Condition Archive Keying & Invalidation): Stamps every candidate fit with
     `(exec_key, exec_hash, admitted_condition_digest)`. Enforces the hard invariant that ONLY entries with
     `admitted_condition_digest == current_digest` may enter prompt ranking, incumbent/challenger comparison,
     active probe design, or terminal lock. Invalidates old `exec_key_to_cid` mappings whenever a refit
     drops zero-weight terms or alters support, and reserves numerical budget so current incumbent and top
     challengers are ALWAYS refitted first whenever a new observation arrives.
  3. Schema-Aware Prompt Renderer (`render_v21_schema_aware_prompt`): Uniform across ALL 6 paid arms,
     targeting `< 7,000` estimated input tokens (`target_max_input_tokens=6800`, hard check `< 7000`),
     `2,000` output token cap, and ZERO mid-object character truncation (`TRUNCATION_MARKER` NEVER appears).
     Drops low-ranked archive cards and older history strictly as whole structured entries while logging
     `prompt_section_tokens`, `omitted_entries`, and `effective_prompt_sha256`.
  4. P1-4a (Incumbent-Challenger Reflective Control & 4-Slot Architecture): Gives `Flat_Reflexion`,
     `Hegel_v2_NoTminus`, `Hegel_v2_NoTplus_NoActive`, and `Hegel_v2_Full` the exact same short
     prediction-observation-revision `structured_reflection_ledger`; gives `Static_Indexed_Union` the same
     frozen connected 2-reaction donor bank frozen & hashed before Probe 1; and makes challengers EARN
     incumbent replacement across Slots 0..3.
  5. P1-4b (Sharpened T- Witness Attribution): Immutable `parent_exec_hash` & `child_exec_hash`,
     `named_witness`, `proposed_edit_before_fit`, `specific_constraint_resolved_post_refit`,
     `displaced_incumbent`, `survived_lock`, and proper-subedit minimality verification via
     `verify_witness_repair_minimality`.
  6. P1-4c (Decision-Relevant Active Probing): Anchors contest strictly on current incumbent vs structurally
     different, competitively fitting challenger (`challenger_smape <= incumbent_smape + 0.03 + 0.35 * incumbent_smape`),
     commits `disputed_dependency`, `target_observable`, `time_window`, `incumbent_pred`, and `challenger_pred`
     before purchase, builds a deterministic species-balanced 12-action shortlist when menu > 12, ranks by
     separation surviving `{0.85, 1.0, 1.15}` parameter uncertainty AND numerical error floor
     (`abs_err_floor=1e-3, rel_err_floor=1e-2`), triggers `indistinguishable_fallback` when inseparable,
     and records post-refit `prospective_prediction_error` + `structural_decision_changed_after_refit`.
  7. Engine-Matched v2.1 Zero-Token Controls: `run_classical_sindy_tminus_v21_hard` and
     `run_zero_token_full_twin_v21_hard` on the v2.1 decoupled compiler & hard-T- engine (leaving all
     historical v2.0 controls untouched).
  8. Frozen v2.1 Pilot-10B & Scaled Final-15 Gate Evaluator (`evaluate_v21_pilot10b_gates`).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import inspect
import itertools
import json
import math
import re
from typing import Any, Callable, Sequence

import libsbml
import networkx as nx
import numpy as np
from scipy.optimize import least_squares, nnls

from hegel_v2_scigym.llm_interface import (
    LLMClient,
    PINNED_CODEX_ACCOUNT,
    TRUNCATION_MARKER,
    estimate_tokens,
)
from hegel_v2_scigym.paid_six_arm_runner import (
    ControllerSafeBrokerProxy,
    MODIFIER_PARSIMONY_INSTRUCTION,
    PAID_SIX_ARMS,
    PipeOracleBrokerClient,
    audit_modifier_mismatch,
    compute_species_medians,
)
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    canonical_structure_hash,
    make_condition_id,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    build_windowed_sim_times,
    compute_trajectory_smape,
    parse_sbml_structure,
    simulate_sbml,
)
from hegel_v2_scigym.tminus_certificates import (
    certify_perturbation_causal_cone_cliff,
    certify_stoichiometric_conservation_cliff,
    check_edit_bundle_against_witnesses,
    check_stoichiometric_subspace_feasibility,
)
from hegel_v2_scigym.tplus_transport import build_weak_integral_and_deriv_targets
from hegel_v2_scigym.v21_compiler import serialize_v21_reaction_for_prompt
from hegel_v2_scigym.zero_llm_controls import _pick_precommitted_probes, _scale_xml_rates


# ---------------------------------------------------------------------------
# Constants, Arm Capability Sets & Frozen v2.1 Thresholds
# ---------------------------------------------------------------------------

V21_TARGET_MAX_INPUT_TOKENS = 6800
V21_HARD_MAX_INPUT_TOKENS = 7000
V21_MAX_OUTPUT_TOKENS = 2000

V21_CHALLENGER_ABS_TOL = 0.03
V21_CHALLENGER_REL_TOL = 0.35
V21_ACTIVE_SHORTLIST_CAP = 12
V21_ACTIVE_ABS_ERR_FLOOR = 1e-3
V21_ACTIVE_REL_ERR_FLOOR = 1e-2
V21_ACTIVE_COMPARISON_GOVERNING_METRIC = "target_window_observable_smape"
V21_ACTIVE_COMPARISON_TIE_TOL = 1e-4
V21_UNCERTAINTY_FACTORS: tuple[float, ...] = (0.85, 1.0, 1.15)

# Explicit budget reservation so incumbent + top challengers are ALWAYS refitted first after new probes
# and terminal Slot-3 polishing retains clean numerical headroom within 4096 / 128 / 2048 / 180s.
V21_RESERVE_FORWARD_SIMS = 160
V21_RESERVE_COMPILED_STRUCTS = 14
V21_RESERVE_SUPPORT_EVALS = 240

# Clean v2.1 6-Arm Paid Matrix (`ROADMAP_UPDATE` — cross-model T+ donor transfer permanently cut):
V21_PAID_SIX_ARMS: tuple[str, ...] = (
    "Flat_ReAct",
    "Flat_Reflexion",
    "Static_PreProbe1_Union",
    "Hegel_v2_NoTminus",
    "Hegel_v2_NoActive",
    "Hegel_v2_Full",
)
_V21_LEGACY_ARM_ALIASES: dict[str, str] = {
    "Static_Indexed_Union": "Static_PreProbe1_Union",
    "Hegel_v2_NoTplus_NoActive": "Hegel_v2_NoActive",
}


def canonicalize_v21_arm_name(arm: str) -> str:
    """Normalizes legacy v2.0 arm aliases onto the clean v2.1 dialectical 6-arm names."""
    a_str = str(arm)
    return _V21_LEGACY_ARM_ALIASES.get(a_str, a_str)


DONOR_ENABLED_ARMS: frozenset[str] = frozenset()
STATIC_PREPROBE1_ARMS: frozenset[str] = frozenset({"Static_PreProbe1_Union", "Static_Indexed_Union"})
PASSIVE_PROBE_ARMS: frozenset[str] = frozenset({"Hegel_v2_NoActive", "Hegel_v2_NoTplus_NoActive"})
HARD_TMINUS_ARMS: frozenset[str] = frozenset({"Hegel_v2_NoActive", "Hegel_v2_NoTplus_NoActive", "Hegel_v2_Full"})
DECISION_ACTIVE_ARMS: frozenset[str] = frozenset(
    {"Static_PreProbe1_Union", "Static_Indexed_Union", "Hegel_v2_NoTminus", "Hegel_v2_Full"}
)
LLM_PROBE_CHOICE_ARMS: frozenset[str] = frozenset({"Flat_ReAct", "Flat_Reflexion"})
REFLECTIVE_INCUMBENT_ARMS: frozenset[str] = frozenset(
    {"Flat_Reflexion", "Hegel_v2_NoTminus", "Hegel_v2_NoActive", "Hegel_v2_NoTplus_NoActive", "Hegel_v2_Full"}
)

V21_HISTORICAL_STAGE05_CONTROLS: tuple[str, ...] = (
    "Scaffold_Only_Shortcut",
    "Native_SINDy_B2",
    "Classical_SINDy_Tminus",
    "Zero_Token_Full_Twin",
)
V21_ENGINE_MATCHED_HARD_CONTROLS: tuple[str, ...] = (
    "Classical_SINDy_Tminus_v21_Hard",
    "Zero_Token_Full_Twin_v21_Hard",
)
V21_ALL_CONTROL_ARMS: tuple[str, ...] = V21_HISTORICAL_STAGE05_CONTROLS + V21_ENGINE_MATCHED_HARD_CONTROLS

REQUIRED_V21_COMPARATORS: tuple[str, ...] = (
    "Flat_ReAct",
    "Flat_Reflexion",
    "Static_PreProbe1_Union",
    "Hegel_v2_NoTminus",
    "Hegel_v2_NoActive",
    "Scaffold_Only_Shortcut",
    "Native_SINDy_B2",
    "Classical_SINDy_Tminus",
    "Zero_Token_Full_Twin",
    "Classical_SINDy_Tminus_v21_Hard",
    "Zero_Token_Full_Twin_v21_Hard",
)

V21_FROZEN_EFFORT = "medium"
V21_PANEL_CHECK_FIELDS = (
    "stage05_commitment_checked",
    "distinct_from_stage05_commitment",
    "clock5_12_v20_commitment_checked",
    "distinct_from_clock5_12_v20_commitment",
)

REQUIRED_V21_INTEGRITY_KEYS: tuple[str, ...] = (
    "truth_false_vetoes",
    "uncharged_calls",
    "identifier_leak_count",
    "stale_finalist_count",
    "mid_object_truncation_count",
    "deferred_scoring_enforced",
    "distinct_secret_commitment",
    "account_enforced",
    "launch_ledger_reconciled",
    "effort",
    "hidden_score_feedback_before_lock",
    "cross_arm_state_leakage",
    "post_result_substitutions",
    *V21_PANEL_CHECK_FIELDS,
)

# Frozen Gate Specs for Pilot-10B (10 models, 240 calls) and Scaled Final-15 (15 models, 360 calls)
V21_FROZEN_GATE_SPECS: dict[str, dict[str, Any]] = {
    "pilot_10b": {
        "n_models": 10,
        "required_execution_per_arm": 9,
        "min_delta_f1": 0.05,
        "min_delta_smape": 0.03,
        "required_strict_wins_vs_twin": 6,
        "smape_tie_tol": 1e-4,
        "f1_tie_tol": 1e-12,
        "min_witness_repair_models": 3,
        "min_nontrivial_witness_repair_models": 1,
        "min_active_discrimination_models": 2,
    },
    "final_15": {
        "n_models": 15,
        "required_execution_per_arm": 14,
        "min_delta_f1": 0.05,
        "min_delta_smape": 0.03,
        "required_strict_wins_vs_twin": 9,
        "smape_tie_tol": 1e-4,
        "f1_tie_tol": 1e-12,
        "min_witness_repair_models": 4,
        "min_nontrivial_witness_repair_models": 2,
        "min_active_discrimination_models": 3,
    },
    "pooled_25": {
        "n_models": 25,
        "required_execution_per_arm": 23,
        "min_delta_f1": 0.05,
        "min_delta_smape": 0.03,
        "required_strict_wins_vs_twin": 15,
        "smape_tie_tol": 1e-4,
        "f1_tie_tol": 1e-12,
        "min_witness_repair_models": 7,
        "min_nontrivial_witness_repair_models": 3,
        "min_active_discrimination_models": 5,
    },
}


# ---------------------------------------------------------------------------
# Lazy / Direct Imports for Pillar-1 (`v21_compiler`)
# ---------------------------------------------------------------------------

def _load_v21_compiler():
    from hegel_v2_scigym import v21_compiler
    return v21_compiler


def _call_verify_witness_repair_minimality(
    parent_rxns: Sequence[dict[str, Any]],
    child_rxns: Sequence[dict[str, Any]],
    added_edit_indices: Sequence[int],
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
    check_fn: Callable[[Sequence[dict[str, Any]]], bool],
    **extra_kwargs: Any,
) -> dict[str, Any]:
    """Invokes `verify_witness_repair_minimality` from `tminus_certificates.py` cleanly."""
    from hegel_v2_scigym import tminus_certificates as tmc

    fn = getattr(tmc, "verify_witness_repair_minimality", None)
    if fn is None:
        raise RuntimeError("tminus_certificates.verify_witness_repair_minimality is missing")
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered_kw = {
        k: v for k, v in extra_kwargs.items() if accepts_var_kw or k in sig.parameters
    }
    return fn(
        list(parent_rxns),
        list(child_rxns),
        list(added_edit_indices),
        partial_xml,
        list(observations),
        check_fn,
        **filtered_kw,
    )


# ---------------------------------------------------------------------------
# 1. Opaque Episode Relabeling Wrapper (Closing P1-1)
# ---------------------------------------------------------------------------

def _construct_relabeler(
    partial_xml: str,
    *,
    original_model_id: str,
    episode_handle: str,
    action_menu: Sequence[dict[str, Any]] | None = None,
) -> Any:
    """Instantiates `OpaqueEpisodeRelabeler` across flexible constructor conventions."""
    comp = _load_v21_compiler()
    cls = comp.OpaqueEpisodeRelabeler
    sig = inspect.signature(cls.__init__)
    params = list(sig.parameters.keys())[1:]  # skip self
    accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    kwargs: dict[str, Any] = {}
    if "partial_xml" in params:
        kwargs["partial_xml"] = partial_xml
    elif "sbml_xml" in params:
        kwargs["sbml_xml"] = partial_xml

    if "model_id" in params:
        kwargs["model_id"] = original_model_id
    elif "original_model_id" in params:
        kwargs["original_model_id"] = original_model_id

    if "episode_handle" in params:
        kwargs["episode_handle"] = episode_handle
    elif "opaque_handle" in params:
        kwargs["opaque_handle"] = episode_handle

    if action_menu is not None and ("action_menu" in params or accepts_kw):
        kwargs["action_menu"] = list(action_menu)

    if kwargs and all(
        (p in kwargs or sig.parameters[p].default is not inspect.Parameter.empty)
        for p in params
        if sig.parameters[p].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ):
        return cls(**kwargs)

    # Positional fallback `(partial_xml, original_model_id, episode_handle)` or `(original_model_id, partial_xml, ...)`
    if params and params[0] in ("model_id", "original_model_id"):
        if len(params) >= 3:
            return cls(original_model_id, partial_xml, episode_handle)
        return cls(original_model_id, partial_xml)
    if len(params) >= 3:
        return cls(partial_xml, original_model_id, episode_handle)
    return cls(partial_xml, episode_handle=episode_handle)


def _get_relabeled_partial_xml(relabeler: Any) -> str:
    for attr in ("relabeled_partial_xml", "opaque_partial_xml", "partial_xml", "relabeled_xml"):
        val = getattr(relabeler, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    for mname in ("get_relabeled_partial_xml", "relabel_sbml_xml", "map_sbml_xml"):
        fn = getattr(relabeler, mname, None)
        if callable(fn):
            out = fn()
            if isinstance(out, str):
                return out
    raise RuntimeError("OpaqueEpisodeRelabeler did not expose relabeled partial_xml")


def _map_action_menu_opaque(relabeler: Any, orig_menu: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    for mname in ("map_action_menu", "relabel_action_menu"):
        fn = getattr(relabeler, mname, None)
        if callable(fn):
            mapped = fn(list(orig_menu))
            if isinstance(mapped, list):
                return sorted(mapped, key=lambda a: (str(a.get("species", "")), float(a.get("dose", 0.0)), str(a.get("condition_id", ""))))
    for attr in ("relabeled_action_menu", "action_menu"):
        val = getattr(relabeler, attr, None)
        if isinstance(val, list) and (len(val) == len(orig_menu) or not orig_menu):
            return sorted(
                [dict(x) for x in val],
                key=lambda a: (str(a.get("species", "")), float(a.get("dose", 0.0)), str(a.get("condition_id", ""))),
            )

    sp_map: dict[str, str] = {}
    for attr in ("species_to_opaque", "orig_to_opaque_species", "id_to_opaque", "forward_map", "orig_to_opaque"):
        d = getattr(relabeler, attr, None)
        if isinstance(d, dict):
            sp_map.update({str(k): str(v) for k, v in d.items()})

    out: list[dict[str, Any]] = []
    for act in orig_menu:
        rel_cid = relabeler.map_condition_id(str(act["condition_id"]))
        orig_sp = str(act["species"])
        rel_sp = sp_map.get(orig_sp)
        if rel_sp is None and "=" in rel_cid:
            rel_sp = rel_cid.split("=", 1)[0]
        rel_sp = rel_sp or orig_sp
        dose = float(act["dose"])
        rel_ov = {sp_map.get(str(k), rel_sp if str(k) == orig_sp else str(k)): float(v) for k, v in (act.get("overrides") or {}).items()}
        out.append({
            "condition_id": rel_cid,
            "species": rel_sp,
            "dose": dose,
            "overrides": rel_ov,
        })
    # Sort strictly by opaque relabeled keys so tie-breaking NEVER leaks original species ordering!
    out.sort(key=lambda a: (str(a["species"]), float(a["dose"]), str(a["condition_id"])))
    return out


def _map_jitter_dict_opaque(relabeler: Any, orig_jitter_by_cid: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    sp_map: dict[str, str] = {}
    for attr in ("species_to_opaque", "orig_to_opaque_species", "id_to_opaque", "forward_map", "orig_to_opaque"):
        d = getattr(relabeler, attr, None)
        if isinstance(d, dict):
            sp_map.update({str(k): str(v) for k, v in d.items()})
    out: dict[str, dict[str, float]] = {}
    for orig_cid, jmap in (orig_jitter_by_cid or {}).items():
        rel_cid = "baseline" if orig_cid == "baseline" else relabeler.map_condition_id(str(orig_cid))
        if isinstance(jmap, dict):
            mapped_j: dict[str, float] = {}
            for sp, jv in jmap.items():
                rel_sp = sp_map.get(str(sp))
                if rel_sp is None:
                    # Fallback via map_condition_id("sp=1")
                    mc = relabeler.map_condition_id(f"{sp}=1")
                    rel_sp = mc.split("=", 1)[0] if "=" in mc else str(sp)
                mapped_j[rel_sp] = float(jv)
            out[rel_cid] = mapped_j
    return out


def run_zero_identifier_leak_audit_or_raise(
    relabeler: Any | None,
    *,
    rendered_prompts: Sequence[str],
    action_menu: Sequence[dict[str, Any]],
    receipts: Any,
) -> dict[str, Any]:
    """
    Executes `relabeler.audit_zero_identifier_leak(...)` AND an unconditional `BIOMD` regex scan.
    Raises `RuntimeError` immediately if ANY original accession, species, compartment, parameter,
    or reaction identifier leaks into prompts, action menus, or receipts!
    """
    biomd_re = re.compile(r"BIOMD\d*", re.IGNORECASE)
    for idx_p, p_txt in enumerate(rendered_prompts):
        if biomd_re.search(p_txt):
            raise RuntimeError(f"Identifier leak detected: BIOMD accession appeared in prompt[{idx_p}]!")
    menu_blob = json.dumps(list(action_menu), sort_keys=True, default=str)
    if biomd_re.search(menu_blob):
        raise RuntimeError("Identifier leak detected: BIOMD accession appeared in action_menu!")
    receipts_blob = json.dumps(receipts, sort_keys=True, default=str)
    if biomd_re.search(receipts_blob):
        raise RuntimeError("Identifier leak detected: BIOMD accession appeared in receipts!")

    if relabeler is None:
        return {
            "passed": True,
            "leak_count": 0,
            "leaks": [],
            "audited_prompts": len(rendered_prompts),
        }

    audit_res = relabeler.audit_zero_identifier_leak(list(rendered_prompts), list(action_menu), receipts)
    if not isinstance(audit_res, dict):
        raise RuntimeError(f"Unexpected audit_zero_identifier_leak return: {audit_res!r}")

    passed = audit_res.get("passed", audit_res.get("ok", audit_res.get("zero_leaks", None)))
    leaks = audit_res.get("leaks", audit_res.get("leaked_identifiers", audit_res.get("violations", [])))
    leak_count = int(audit_res.get("leak_count", audit_res.get("num_leaks", len(leaks) if isinstance(leaks, list) else 0)))
    if passed is False or leak_count > 0 or (isinstance(leaks, list) and len(leaks) > 0):
        raise RuntimeError(
            f"OpaqueEpisodeRelabeler zero-identifier-leak audit FAILED (leak_count={leak_count}): {audit_res}"
        )
    return {
        "passed": True,
        "leak_count": 0,
        "raw_audit": audit_res,
        "audited_prompts": len(rendered_prompts),
    }


class OpaqueEpisodeBrokerWrapper:
    """
    Closure-isolated broker wrapper enforcing P1-1 opaque episode relabeling BEFORE the controller
    builds a single prompt:
      - Zero access path to `_truth_xml` or underlying `ExperimentBroker` (`__dict__` holds pure closures).
      - Controller sees ONLY `episode_handle` (e.g. `EPISODE_01`), relabeled `partial_xml`, relabeled
        & opaque-sorted `action_menu`, relabeled `observations`, relabeled `jitter_by_cid`, and relabeled
        `probe_log`.
      - Candidate ODE simulations run directly on relabeled SBML XML under the shared `NumericalBudget`.
      - Write-once `lock_submission(relabeled_cand_xml)` locks the relabeled XML; unmapping back to
        original SBML identifiers occurs strictly inside the parent evaluator/scorer closure AFTER lock!
    """

    def __init__(
        self,
        broker: ExperimentBroker | ControllerSafeBrokerProxy | PipeOracleBrokerClient,
        relabeler: Any,
        *,
        episode_handle: str,
        unmap_for_underlying_broker_lock: bool = True,
    ) -> None:
        safe_inner = (
            broker
            if isinstance(broker, (ControllerSafeBrokerProxy, PipeOracleBrokerClient))
            else ControllerSafeBrokerProxy(broker)
        )
        rel_partial_xml = _get_relabeled_partial_xml(relabeler)
        rel_menu = _map_action_menu_opaque(relabeler, safe_inner.action_menu)
        sedml_spec = safe_inner.sedml

        state: dict[str, Any] = {
            "locked_once": False,
            "abstained": False,
            "relabeled_locked_xml": None,
            "relabeled_locked_sha256": None,
            "rel_observations": [],
            "rel_jitter_by_cid": {},
            "rel_probe_log": [],
            "baseline_loaded": False,
        }

        def _sync_from_inner() -> None:
            state["rel_observations"] = [relabeler.map_observation(o) for o in safe_inner.observations]
            state["rel_jitter_by_cid"] = _map_jitter_dict_opaque(relabeler, safe_inner.jitter_by_cid)

        def _get_baseline() -> dict[str, Any]:
            if state["baseline_loaded"] and state["rel_observations"]:
                return state["rel_observations"][0]
            raw_obs = safe_inner.get_baseline()
            mapped_obs = relabeler.map_observation(raw_obs)
            _sync_from_inner()
            state["baseline_loaded"] = True
            return mapped_obs

        def _request_perturbation(
            rel_condition_id: str,
            prospective_note: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            if not state["baseline_loaded"]:
                _get_baseline()
            rel_cid_clean = str(rel_condition_id).strip()
            try:
                orig_cid = relabeler.unmap_condition_id(rel_cid_clean) if rel_cid_clean else ""
            except Exception:
                orig_cid = "__illegal_opaque_cid__"
            raw_obs = safe_inner.request_perturbation(orig_cid, prospective_note=prospective_note)
            _sync_from_inner()
            status = "ok" if raw_obs is not None else (
                safe_inner.probe_log[-1].get("status", "failed") if safe_inner.probe_log else "failed"
            )
            state["rel_probe_log"].append({
                "slot": int(safe_inner.budget.perts_used),
                "condition_id": rel_cid_clean,
                "status": status,
                "prospective": dict(prospective_note or {}),
            })
            return relabeler.map_observation(raw_obs) if raw_obs is not None else None

        def _simulate_candidate(
            rel_cand_xml: str,
            overrides: dict[str, float] | None = None,
            max_points: int = 51,
            rtol: float = 1e-6,
            atol: float = 1e-10,
        ) -> dict[str, Any] | None:
            bgt = safe_inner.budget
            struct_hash = canonical_structure_hash(rel_cand_xml)
            if not bgt.charge_compile(struct_hash):
                return None
            xml_hash = hashlib.sha256(rel_cand_xml.encode("utf-8")).hexdigest()[:16]
            cid = make_condition_id(overrides)
            cache_key = f"rel|{xml_hash}|{cid}|{max_points}|{rtol}|{atol}"
            if cache_key in bgt._sim_cache:
                bgt.cache_hits += 1
                return bgt._sim_cache[cache_key]
            if not bgt.admit_and_charge_forward_sim(1):
                return None
            charged_attempts = 1
            attempts_log: list[int] = []

            def _pre_attempt(attempt_num: int) -> bool:
                nonlocal charged_attempts
                if attempt_num <= 1:
                    return True
                if bgt.admit_and_charge_forward_sim(1):
                    charged_attempts += 1
                    return True
                return False

            try:
                sim = simulate_sbml(
                    rel_cand_xml,
                    sedml_spec,
                    initial_conc_overrides=overrides,
                    max_points=max_points,
                    rtol=rtol,
                    atol=atol,
                    allow_stiff_fallback=True,
                    attempts_out=attempts_log,
                    pre_attempt_cb=_pre_attempt,
                )
                extra_attempts = max(0, max(len(attempts_log), int(sim.get("sim_attempts", 1))) - charged_attempts)
                if extra_attempts > 0 and not bgt.admit_and_charge_forward_sim(extra_attempts):
                    return None
                bgt._sim_cache[cache_key] = sim
                return sim
            except Exception:
                extra_failed = max(0, len(attempts_log) - charged_attempts)
                if extra_failed > 0:
                    bgt.admit_and_charge_forward_sim(extra_failed)
                return None

        def _lock_once(rel_cand_xml: str | None) -> dict[str, Any]:
            if state["locked_once"]:
                raise RuntimeError("Submission already locked")
            state["locked_once"] = True
            state["abstained"] = rel_cand_xml is None
            state["relabeled_locked_xml"] = rel_cand_xml
            state["relabeled_locked_sha256"] = (
                hashlib.sha256(rel_cand_xml.encode("utf-8")).hexdigest() if rel_cand_xml is not None else None
            )
            # Parent/evaluator-side unmapping happens ONLY after write-once lock when requested
            to_lock = (
                relabeler.unmap_sbml_xml(rel_cand_xml)
                if (rel_cand_xml is not None and unmap_for_underlying_broker_lock)
                else rel_cand_xml
            )
            safe_inner.lock_submission(to_lock)
            return {
                "locked": True,
                "abstained": state["abstained"],
                "relabeled_locked_submission_sha256": state["relabeled_locked_sha256"],
                "locked_budget_receipt": safe_inner.budget.receipt(),
            }

        def _audit_leak(prompts: Sequence[str], receipts: Any) -> dict[str, Any]:
            if hasattr(safe_inner, "verify_prompt_zero_leak") and relabeler is None:
                res_last: dict[str, Any] = {"passed": True, "leak_count": 0, "audited_prompts": len(prompts)}
                for p_s in prompts:
                    res_last = safe_inner.verify_prompt_zero_leak(p_s, receipts)
                res_last["audited_prompts"] = len(prompts)
                return res_last
            return run_zero_identifier_leak_audit_or_raise(
                relabeler,
                rendered_prompts=prompts,
                action_menu=rel_menu,
                receipts=receipts,
            )

        def _verify_prompt_zero_leak(prompt_text: str, receipts: Any = None) -> dict[str, Any]:
            if hasattr(safe_inner, "verify_prompt_zero_leak"):
                return safe_inner.verify_prompt_zero_leak(prompt_text, receipts)
            return run_zero_identifier_leak_audit_or_raise(
                relabeler,
                rendered_prompts=[str(prompt_text)],
                action_menu=rel_menu,
                receipts=receipts if receipts is not None else {},
            )

        self._episode_handle = str(episode_handle)
        self._get_partial_xml = lambda: rel_partial_xml
        self._get_sedml = lambda: sedml_spec
        self._get_budget = lambda: safe_inner.budget
        self._get_action_menu = lambda: list(rel_menu)
        self._get_observations = lambda: list(state["rel_observations"])
        self._get_jitter_by_cid = lambda: dict(state["rel_jitter_by_cid"])
        self._get_probe_log = lambda: state["rel_probe_log"]
        self._get_locked_xml = lambda: state["relabeled_locked_xml"]
        self._get_locked_sha = lambda: state["relabeled_locked_sha256"]
        self._get_abstained = lambda: bool(state["abstained"])
        self._is_locked = lambda: bool(state["locked_once"])
        self.get_baseline = _get_baseline
        self.request_perturbation = _request_perturbation
        self.simulate_candidate = _simulate_candidate
        self.lock_submission = _lock_once
        self.audit_zero_identifier_leak = _audit_leak
        self.verify_prompt_zero_leak = _verify_prompt_zero_leak

    @property
    def episode_handle(self) -> str:
        return self._episode_handle

    @property
    def partial_xml(self) -> str:
        return self._get_partial_xml()

    @property
    def sedml(self) -> SedmlSpec:
        return self._get_sedml()

    @property
    def budget(self) -> NumericalBudget:
        return self._get_budget()

    @property
    def action_menu(self) -> list[dict[str, Any]]:
        return self._get_action_menu()

    @property
    def observations(self) -> list[dict[str, Any]]:
        return self._get_observations()

    @property
    def jitter_by_cid(self) -> dict[str, dict[str, float]]:
        return self._get_jitter_by_cid()

    @property
    def probe_log(self) -> list[dict[str, Any]]:
        return self._get_probe_log()

    @property
    def locked_submission_xml(self) -> str | None:
        return self._get_locked_xml()

    @property
    def locked_submission_sha256(self) -> str | None:
        return self._get_locked_sha()

    @property
    def locked(self) -> bool:
        return self._is_locked()

    @property
    def is_locked(self) -> bool:
        return self._is_locked()

    @property
    def abstained(self) -> bool:
        return self._get_abstained()


# ---------------------------------------------------------------------------
# 2. Current-Condition Archive Keying & Invalidation (Closing P1-2)
# ---------------------------------------------------------------------------

def _hash_single_observation(obs: dict[str, Any]) -> str:
    h = hashlib.sha256()
    cid = str(obs.get("condition_id", ""))
    h.update(f"cid:{cid}|".encode("utf-8"))
    ovs = obs.get("overrides") or {}
    for k in sorted(ovs.keys()):
        h.update(f"ov:{k}={float(ovs[k]):.12g}|".encode("utf-8"))
    t_arr = np.asarray(obs.get("time", []), dtype=np.float64)
    h.update(np.round(t_arr, 10).tobytes())
    conc = obs.get("conc") or {}
    for sp in sorted(conc.keys()):
        h.update(f"c:{sp}|".encode("utf-8"))
        h.update(np.round(np.asarray(conc[sp], dtype=np.float64), 10).tobytes())
    return h.hexdigest()


def compute_admitted_condition_digest(observations: Sequence[dict[str, Any]]) -> str:
    """
    Computes `admitted_condition_digest = sha256(sorted condition_ids + observation data hashes)`.
    Strictly changes whenever a new perturbation trajectory is admitted or observation values change.
    """
    items = sorted(
        (str(obs.get("condition_id", "")), _hash_single_observation(obs))
        for obs in observations
    )
    payload = json.dumps(items, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class V21CurrentConditionArchive:
    """
    Enforces P1-2 current-condition archive invariants:
      1. Every candidate entry is stamped with `(exec_key, exec_hash, admitted_condition_digest)` and
         stored under composite archive key `(exec_hash, admitted_condition_digest)`.
      2. HARD INVARIANT: ONLY entries with `admitted_condition_digest == current_digest` can EVER be
         returned for prompt ranking, incumbent/challenger comparison, active probe design, or terminal lock!
      3. When `advance_condition_digest(new_digest)` runs, ALL entries from prior condition digests are
         quarantined out of the active candidate pool (`quarantined_stale_count` incremented).
      4. When a refit drops zero-weight terms or alters support (`new_exec_key != old_exec_key`), the old
         `exec_key_to_cid` mapping AND old `candidate_id` alias are cleanly invalidated (`invalidated_exec_keys`).
    """

    def __init__(self, initial_digest: str) -> None:
        self.current_digest: str = str(initial_digest)
        self._cand_counter: int = 0
        self.active_by_cid: dict[str, dict[str, Any]] = {}
        self.exec_key_to_cid: dict[tuple, str] = {}
        self.history_by_composite_key: dict[tuple[str, str], dict[str, Any]] = {}
        self.quarantined_stale_entries: list[dict[str, Any]] = []
        self.invalidated_exec_keys: list[dict[str, Any]] = []

    def next_cid(self) -> str:
        cid = f"C{self._cand_counter}"
        self._cand_counter += 1
        return cid

    def register(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Registers a valid candidate evaluated on `self.current_digest`."""
        if not entry.get("valid"):
            return entry
        ent_digest = str(entry.get("admitted_condition_digest", ""))
        if ent_digest != self.current_digest:
            # Stale entry CANNOT enter active pool!
            self.quarantined_stale_entries.append(dict(entry))
            raise ValueError(
                f"Stale candidate rejected by V21CurrentConditionArchive: "
                f"entry digest {ent_digest!r} != current {self.current_digest!r}"
            )
        ek = entry["exec_key"]
        eh = str(entry["exec_hash"])
        if ek in self.exec_key_to_cid:
            existing_cid = self.exec_key_to_cid[ek]
            existing_ent = self.active_by_cid.get(existing_cid)
            entry = dict(entry)
            entry["candidate_id"] = existing_cid
            merged_chain: list[str] = []
            if existing_ent is not None and str(existing_ent.get("exec_hash", "")) == eh:
                merged_chain = list(
                    existing_ent.get("lineage_xml_sha256s")
                    or ([str(existing_ent["xml_sha256"])] if existing_ent.get("xml_sha256") else [])
                )
                for sha_item in list(
                    entry.get("lineage_xml_sha256s")
                    or ([str(entry["xml_sha256"])] if entry.get("xml_sha256") else [])
                ):
                    if sha_item and sha_item not in merged_chain:
                        merged_chain.append(sha_item)
            if (
                existing_ent is not None
                and existing_ent.get("admitted_condition_digest") == self.current_digest
                and float(existing_ent["score"]) <= float(entry["score"]) + 1e-12
            ):
                # Keep better-or-equal fit of the exact same executable structure on the exact same digest.
                # Merge incoming verified refit/repair XML lineage ONLY when both entries produced the exact
                # same realized XML (`xml_sha256` match), keeping the active `xml_sha256` LAST in the chain!
                cur_sha = str(existing_ent.get("xml_sha256", ""))
                if merged_chain and cur_sha and str(entry.get("xml_sha256", "")) == cur_sha:
                    existing_ent["lineage_xml_sha256s"] = [s for s in merged_chain if s != cur_sha] + [cur_sha]
                return existing_ent
            if merged_chain:
                new_sha = str(entry.get("xml_sha256", ""))
                entry["lineage_xml_sha256s"] = (
                    [s for s in merged_chain if s != new_sha] + [new_sha]
                    if new_sha
                    else merged_chain
                )
            self.active_by_cid[existing_cid] = entry
            self.history_by_composite_key[(eh, self.current_digest)] = entry
            return entry

        cid = str(entry.get("candidate_id") or self.next_cid())
        if cid in self.active_by_cid and self.active_by_cid[cid]["exec_key"] != ek:
            cid = self.next_cid()
        if cid.startswith("C") and cid[1:].isdigit():
            self._cand_counter = max(self._cand_counter, int(cid[1:]) + 1)
        entry = dict(entry)
        entry["candidate_id"] = cid
        self.exec_key_to_cid[ek] = cid
        self.active_by_cid[cid] = entry
        self.history_by_composite_key[(eh, self.current_digest)] = entry
        return entry

    def snapshot_for_refit_and_advance_digest(
        self,
        new_digest: str,
        *,
        priority_cids: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """
        Advances `self.current_digest = new_digest`, quarantines ALL older-digest entries out of
        `active_by_cid` and clears stale `exec_key_to_cid` bindings, returning the ordered list of
        prior entries to refit — strictly prioritizing `priority_cids` (incumbent + challengers) FIRST!
        """
        new_digest = str(new_digest)
        if new_digest == self.current_digest:
            return []

        prio_order: list[dict[str, Any]] = []
        seen_cids: set[str] = set()
        for pcid in priority_cids:
            if pcid in self.active_by_cid and pcid not in seen_cids:
                prio_order.append(self.active_by_cid[pcid])
                seen_cids.add(pcid)
        rest = sorted(
            (e for cid, e in self.active_by_cid.items() if cid not in seen_cids),
            key=lambda x: float(x["score"]),
        )
        ordered_old = prio_order + rest

        for old_ent in ordered_old:
            self.quarantined_stale_entries.append(dict(old_ent))

        self.active_by_cid.clear()
        self.exec_key_to_cid.clear()
        self.current_digest = new_digest
        return ordered_old

    def register_refitted_candidate(
        self,
        old_entry: dict[str, Any],
        refitted_entry: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, bool]:
        """
        Registers a refitted candidate under `self.current_digest`:
          - If `refitted_entry` is invalid, `old_entry["exec_key"]` remains strictly invalidated.
          - If `refitted_entry["exec_key"] != old_entry["exec_key"]` (e.g., NNLS dropped a zero-weight
            term or altered support), explicitly invalidates `old_entry["exec_key"]` AND retires
            `old_entry["candidate_id"]` so no stale alias survives!
          - Returns `(registered_entry_or_None, support_altered_bool)`.
        """
        old_ek = old_entry["exec_key"]
        old_eh = str(old_entry["exec_hash"])
        old_cid = str(old_entry["candidate_id"])

        if not refitted_entry or not refitted_entry.get("valid"):
            if self.exec_key_to_cid.get(old_ek) == old_cid:
                self.exec_key_to_cid.pop(old_ek, None)
            if self.active_by_cid.get(old_cid, {}).get("exec_key") == old_ek and (
                str(self.active_by_cid.get(old_cid, {}).get("admitted_condition_digest", "")) != self.current_digest
            ):
                self.active_by_cid.pop(old_cid, None)
            self.invalidated_exec_keys.append({
                "old_candidate_id": old_cid,
                "old_exec_hash": old_eh,
                "new_candidate_id": None,
                "new_exec_hash": None,
                "reason": (refitted_entry or {}).get("reason", "refit_invalid"),
                "digest": self.current_digest,
            })
            return None, True

        new_ek = refitted_entry["exec_key"]
        new_eh = str(refitted_entry["exec_hash"])
        if new_ek != old_ek:
            # Support changed / zero-weight reaction dropped -> invalidate old exec_key AND old cid alias!
            if self.exec_key_to_cid.get(old_ek) == old_cid:
                self.exec_key_to_cid.pop(old_ek, None)
            if self.active_by_cid.get(old_cid, {}).get("exec_key") == old_ek:
                self.active_by_cid.pop(old_cid, None)
            target_cid = self.exec_key_to_cid.get(new_ek) or self.next_cid()
            upd = dict(refitted_entry)
            upd["candidate_id"] = target_cid
            reg = self.register(upd)
            self.invalidated_exec_keys.append({
                "old_candidate_id": old_cid,
                "old_exec_hash": old_eh,
                "new_candidate_id": reg["candidate_id"],
                "new_exec_hash": new_eh,
                "reason": "support_changed_or_zero_weight_dropped",
                "digest": self.current_digest,
            })
            return reg, True

        # Exact same executable support survived on the new condition digest -> preserve `old_cid` & XML lineage chain!
        upd = dict(refitted_entry)
        upd["candidate_id"] = self.exec_key_to_cid.get(new_ek, old_cid)
        prev_chain = list(old_entry.get("lineage_xml_sha256s") or ([str(old_entry["xml_sha256"])] if old_entry.get("xml_sha256") else []))
        cur_sha = str(upd.get("xml_sha256") or "")
        if cur_sha and cur_sha not in prev_chain:
            prev_chain.append(cur_sha)
        upd["lineage_xml_sha256s"] = prev_chain
        reg = self.register(upd)
        return reg, False

    def rebuild_exec_key_index(self) -> None:
        """
        Rebuilds `self.exec_key_to_cid` and `self.active_by_cid` strictly from current-digest surviving
        entries so refit collisions can NEVER leave duplicate `exec_key` entries or orphaned aliases (P1-1).
        """
        best_by_ek: dict[tuple, dict[str, Any]] = {}
        for cid, ent in sorted(
            self.active_by_cid.items(),
            key=lambda kv: (float(kv[1].get("score", 1e9)), str(kv[0])),
        ):
            if not ent.get("valid"):
                continue
            if str(ent.get("admitted_condition_digest", "")) != self.current_digest:
                self.quarantined_stale_entries.append(dict(ent))
                continue
            ek = ent["exec_key"]
            if ek not in best_by_ek:
                ent_clean = dict(ent)
                ent_clean["candidate_id"] = str(cid)
                best_by_ek[ek] = ent_clean

        self.active_by_cid = {ent["candidate_id"]: ent for ent in best_by_ek.values()}
        self.exec_key_to_cid = {ek: ent["candidate_id"] for ek, ent in best_by_ek.items()}
        if len(self.active_by_cid) != len(self.exec_key_to_cid):
            raise RuntimeError("Archive bijection invariant broken after rebuild_exec_key_index!")

    def get_current_candidates(self, *, current_digest: str | None = None) -> list[dict[str, Any]]:
        """
        HARD INVARIANT: Returns ONLY valid entries matching `current_digest` (asserting 0 stale entries).
        """
        req_digest = str(current_digest or self.current_digest)
        out = [
            c
            for c in self.active_by_cid.values()
            if c.get("valid") and str(c.get("admitted_condition_digest", "")) == req_digest
        ]
        out.sort(key=lambda x: (float(x["score"]), str(x["candidate_id"])))
        return out

    def get_by_cid_current(self, cid: str | None, *, current_digest: str | None = None) -> dict[str, Any] | None:
        if not cid:
            return None
        req_digest = str(current_digest or self.current_digest)
        ent = self.active_by_cid.get(str(cid))
        if ent is None or not ent.get("valid"):
            return None
        if str(ent.get("admitted_condition_digest", "")) != req_digest:
            return None
        return ent


# ---------------------------------------------------------------------------
# 3. Shared v2.1 Compiler Adapter, Polisher & Hard T- Certification
# ---------------------------------------------------------------------------

def certify_v21_hard_tminus_on_broker(
    broker: Any,
    cand_xml: str,
) -> dict[str, Any]:
    """
    Executes ALL THREE fail-closed hard T- certificates on `broker.observations`:
      1. `certify_stoichiometric_conservation_cliff(..., require_jitter=True)`
      2. `certify_perturbation_causal_cone_cliff(..., require_jitter=True)`
      3. `check_stoichiometric_subspace_feasibility(cand_xml, broker.observations)` (v2.1 reversible/subtraction
         signed flux cone `[S, -S_signed]`, strictly refuting wrong-way nonnegative irreversible fits!).
    """
    base = broker.observations[0]
    perts = []
    for obs in broker.observations[1:]:
        ovs = obs["overrides"]
        if len(ovs) == 1:
            u = next(iter(ovs.keys()))
            perts.append((u, obs["condition_id"], obs))
    c_cons = certify_stoichiometric_conservation_cliff(
        cand_xml,
        broker.observations,
        require_jitter=True,
    )
    c_caus = certify_perturbation_causal_cone_cliff(
        cand_xml,
        base,
        perts,
        species_numerical_jitter=broker.jitter_by_cid.get("baseline"),
        pert_numerical_jitters=broker.jitter_by_cid,
        require_jitter=True,
    )
    c_cone = check_stoichiometric_subspace_feasibility(cand_xml, list(broker.observations))
    cone_refuted = bool(
        c_cone.get("refuted", False)
        or c_cone.get("status") == "violated"
        or (c_cone.get("feasible") is False)
    )
    refuted = bool(c_cons.get("refuted", False) or c_caus.get("refuted", False) or cone_refuted)
    return {
        "refuted": refuted,
        "eligible": not refuted,
        "cons_cert": c_cons,
        "causal_cert": c_caus,
        "flux_cone_cert": c_cone,
        "flux_cone_refuted": cone_refuted,
        "num_violated_invariants": int(len(c_cons.get("violated_invariants", []))),
        "num_zero_row_violations": int(c_cons.get("num_zero_row_violations", 0)),
        "num_multi_species_violations": int(c_cons.get("num_multi_species_violations", 0)),
        "num_missing_causal_paths": int(len(c_caus.get("missing_causal_paths", []))),
        "num_flux_cone_violations": 1 if cone_refuted else 0,
    }


def _budget_has_exploratory_headroom(budget: NumericalBudget) -> bool:
    """Checks whether numerical budget remains ABOVE the reserved refit/polish floor."""
    if budget.exhausted():
        return False
    return (
        budget.forward_sims + V21_RESERVE_FORWARD_SIMS <= budget.max_forward_sims
        and budget.compiled_structures + V21_RESERVE_COMPILED_STRUCTS <= budget.max_compiled_structures
        and budget.support_evals + V21_RESERVE_SUPPORT_EVALS <= budget.max_support_evals
    )


def fit_and_evaluate_v21_candidate_bundle(
    broker: Any,
    raw_reactions: Sequence[dict[str, Any]],
    *,
    F_obs: Sequence[str],
    allowed_species: Sequence[str],
    boundary_species: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[Any],
    current_digest: str,
    arm: str,
    candidate_id: str,
    source_tag: str,
    exporter_policy: str = "preserve",
    allow_use_reserved_budget: bool = False,
) -> dict[str, Any]:
    """
    Uniform v2.1 Shared Numerical Adapter across ALL 6 paid arms & v2.1 engine-matched controls:
      1. Normalizes each reaction via `normalize_v21_reaction_spec` (decoupled stoichiometry w/ multiplicity,
         `kinetic_spec`, `declared_modifiers`, boundary species participants, reversible reactions,
         and optional `shared_param_group`; strips any untrusted provenance keys).
      2. Deduplicates by `make_v21_reaction_exec_key`.
      3. Calls `fit_v21_reaction_bundle` charging `broker.budget` (`simulate_fn` + `charge_support_fn`).
      4. Stamps the resulting candidate with `(exec_key, exec_hash, admitted_condition_digest=current_digest)`.
      5. Runs live hard T- certification for `arm in HARD_TMINUS_ARMS` (with ZERO soft ranking penalty!).
    """
    comp = _load_v21_compiler()
    if broker.budget.exhausted() or (not allow_use_reserved_budget and not _budget_has_exploratory_headroom(broker.budget)):
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": "budget_reserved_or_exhausted_before_fit",
            "source_tag": source_tag,
            "admitted_condition_digest": current_digest,
            "rxns": [],
        }

    rejected_schema: list[dict[str, Any]] = []
    unique_defs: list[dict[str, Any]] = []
    seen_rk: set[tuple] = set()

    for idx_r, raw_rx in enumerate(raw_reactions):
        if not isinstance(raw_rx, dict):
            rejected_schema.append({"reaction_idx": idx_r, "reason": "non_dict_reaction"})
            continue
        clean_raw = dict(raw_rx)
        clean_raw.pop("transport_provenance", None)
        clean_raw.pop("donor_motif_id", None)
        norm_rx, status = comp.normalize_v21_reaction_spec(
            clean_raw,
            allowed_species,
            F_obs,
            boundary_species,
            sp_meds,
            existing_rpm,
            exporter_policy=exporter_policy,
        )
        if norm_rx is None:
            rejected_schema.append({"reaction_idx": idx_r, "reason": status})
            continue
        norm_rx = dict(norm_rx)
        norm_rx.pop("transport_provenance", None)
        norm_rx.pop("donor_motif_id", None)
        rk = comp.make_v21_reaction_exec_key(norm_rx)
        if rk in seen_rk:
            continue
        seen_rk.add(rk)
        unique_defs.append(norm_rx)

    if not unique_defs:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": "no_lawful_v21_reactions_in_bundle",
            "source_tag": source_tag,
            "rejected_schema_reactions": rejected_schema,
            "admitted_condition_digest": current_digest,
            "rxns": [],
        }

    fit_res = comp.fit_v21_reaction_bundle(
        broker,
        unique_defs,
        broker.observations,
        F_obs,
        allowed_species,
        boundary_species,
        sp_meds,
        existing_rpm,
        sedml=broker.sedml,
        simulate_fn=broker.simulate_candidate,
        charge_support_fn=broker.budget.charge_support_eval,
        hard_tminus_check=False,
        polish=False,
    )

    is_valid_fit = bool(fit_res.get("valid", fit_res.get("ok", False)))
    raw_cand_xml = fit_res.get("xml") or fit_res.get("sbml_xml")
    if not is_valid_fit or not raw_cand_xml:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": str(fit_res.get("reason", "fit_failed")),
            "source_tag": source_tag,
            "rejected_schema_reactions": rejected_schema,
            "dropped_zero_weight_reactions": fit_res.get("dropped_zero_weight_reactions", []),
            "admitted_condition_digest": current_digest,
            "rxns": [],
        }

    fitted_rxns: list[dict[str, Any]] = [
        dict(r)
        for r in (
            fit_res.get("rxns")
            or fit_res.get("reactions")
            or fit_res.get("fitted_reactions")
            or []
        )
    ]
    for fr in fitted_rxns:
        fr.pop("transport_provenance", None)
        fr.pop("donor_motif_id", None)

    surviving_rks = {comp.make_v21_reaction_exec_key(r) for r in fitted_rxns}
    dropped_zero = [
        serialize_v21_reaction_for_prompt(d)
        for d in unique_defs
        if comp.make_v21_reaction_exec_key(d) not in surviving_rks
    ]

    cand_xml = str(raw_cand_xml)
    ok_val, val_reason = validate_candidate_against_scaffold(broker.partial_xml, cand_xml, reject_inert=True)
    if not ok_val:
        return {
            "candidate_id": candidate_id,
            "valid": False,
            "reason": f"validator_rejected:{val_reason}",
            "source_tag": source_tag,
            "rejected_schema_reactions": rejected_schema,
            "dropped_zero_weight_reactions": dropped_zero,
            "admitted_condition_digest": current_digest,
            "rxns": [],
        }

    exec_key = fit_res.get("exec_key") or comp.make_v21_bundle_exec_key(fitted_rxns)
    exec_hash = str(fit_res.get("exec_hash") or comp.v21_bundle_exec_hash(fitted_rxns))
    train_smape = float(fit_res["train_smape"])
    cond_smapes = dict(fit_res.get("per_condition_smape") or {})
    species_smapes = dict(fit_res.get("per_species_smape") or fit_res.get("per_species_residuals") or {})

    # Ensure per_condition_smape and per_species_smape are populated across all current observations
    if len(cond_smapes) != len(broker.observations) or not species_smapes:
        cond_smapes = {}
        smapes_l: list[float] = []
        per_sp_acc: dict[str, list[float]] = {s: [] for s in broker.observations[0]["floating_species"]}
        for obs in broker.observations:
            n_pts = min(len(obs["time"]), 51)
            sim = broker.simulate_candidate(cand_xml, overrides=obs["overrides"] or None, max_points=n_pts)
            if sim is None:
                return {
                    "candidate_id": candidate_id,
                    "valid": False,
                    "reason": "simulation_failed_on_admitted_condition",
                    "source_tag": source_tag,
                    "admitted_condition_digest": current_digest,
                    "rxns": [],
                }
            obs_interp = {
                sid: np.interp(sim["time"], obs["time"], obs["conc"][sid])
                for sid in obs["floating_species"]
                if sid in obs["conc"]
            }
            c_sm = float(compute_trajectory_smape(obs_interp, sim["conc"]))
            cond_smapes[obs["condition_id"]] = round(c_sm, 6)
            smapes_l.append(c_sm)
            for sid, y_t in obs_interp.items():
                if sid in sim["conc"]:
                    per_sp_acc.setdefault(sid, []).append(
                        float(compute_trajectory_smape({sid: y_t}, {sid: sim["conc"][sid]}))
                    )
        train_smape = float(np.mean(smapes_l)) if smapes_l else 1.0
        species_smapes = {s: round(float(np.mean(vs)), 6) for s, vs in per_sp_acc.items() if vs}

    added_pids = list(fit_res.get("added_pids") or [])
    if not added_pids:
        p_doc_tmp = libsbml.readSBMLFromString(broker.partial_xml)
        c_doc_tmp = libsbml.readSBMLFromString(cand_xml)
        p_pm = p_doc_tmp.getModel()
        c_pm = c_doc_tmp.getModel()
        if p_pm is not None and c_pm is not None:
            orig_pids = {p_pm.getParameter(i).getId() for i in range(p_pm.getNumParameters())}
            added_pids = [
                c_pm.getParameter(i).getId()
                for i in range(c_pm.getNumParameters())
                if c_pm.getParameter(i).getId() not in orig_pids
                and "km" not in c_pm.getParameter(i).getId().lower()
            ]
    total_mods = sum(len(r.get("declared_modifiers", r.get("modifiers", []))) for r in fitted_rxns)
    sci_score = train_smape + 0.004 * len(fitted_rxns)

    entry: dict[str, Any] = {
        "candidate_id": candidate_id,
        "valid": True,
        "reason": "ok",
        "source_tag": source_tag,
        "admitted_condition_digest": current_digest,
        "evaluated_num_conditions": len(broker.observations),
        "rxns": fitted_rxns,
        "emitted_support": [serialize_v21_reaction_for_prompt(r) for r in fitted_rxns],
        "rejected_schema_reactions": rejected_schema,
        "dropped_zero_weight_reactions": dropped_zero,
        "xml": cand_xml,
        "xml_sha256": hashlib.sha256(cand_xml.encode("utf-8")).hexdigest(),
        "canonical_struct_hash": canonical_structure_hash(cand_xml),
        "added_pids": added_pids,
        "exec_key": exec_key,
        "exec_hash": exec_hash,
        "joint_fit_r2": round(float(fit_res.get("joint_fit_r2", fit_res.get("r2", 0.0))), 6),
        "train_smape": train_smape,
        "per_condition_smape": {k: round(float(v), 6) for k, v in cond_smapes.items()},
        "per_species_smape": {k: round(float(v), 6) for k, v in species_smapes.items()},
        "num_reactions": len(fitted_rxns),
        "num_modifiers_total": total_mods,
        "score": sci_score,
        "polished": False,
        "lineage_xml_sha256s": [hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()],
    }
    if arm in HARD_TMINUS_ARMS:
        entry["hard_tminus"] = certify_v21_hard_tminus_on_broker(broker, cand_xml)
    return entry


def polish_v21_candidate_training_admitted(
    broker: Any,
    entry: dict[str, Any],
    *,
    current_digest: str,
    max_nfev: int = 16,
) -> tuple[dict[str, Any], bool]:
    """
    Joint nonlinear ODE parameter polishing for v2.1 compiled SBML models (correctly handling
    2-parameter reversible reactions and shared_param_group tied parameters via `added_pids`).
    Charges every forward integration to `broker.budget` and admits the polished XML ONLY if it
    passes `validate_candidate_against_scaffold(..., reject_inert=True)` AND strictly improves
    mean SMAPE across ALL currently admitted observations (`current_digest`).
    """
    if not entry.get("valid") or not entry.get("added_pids") or broker.budget.exhausted():
        return entry, False
    if str(entry.get("admitted_condition_digest", "")) != str(current_digest):
        return entry, False
    if broker.budget.forward_sims + 45 > broker.budget.max_forward_sims:
        return entry, False

    sbml_xml = str(entry["xml"])
    doc = libsbml.readSBMLFromString(sbml_xml)
    model = doc.getModel()
    k_ids = [pid for pid in entry["added_pids"] if model.getParameter(pid) is not None]
    if not k_ids:
        return entry, False
    k_init = [max(float(model.getParameter(pid).getValue()), 1e-8) for pid in k_ids]

    fids = broker.observations[0]["floating_species"]
    n_pts = min(broker.sedml.number_of_steps + 1, 41)
    target_t = np.linspace(broker.sedml.output_start_time, broker.sedml.output_end_time, n_pts, dtype=np.float64)
    needs_win = (broker.sedml.output_start_time > broker.sedml.initial_time) or (model.getNumEvents() > 0)

    obs_vecs = []
    scales = []
    ovs_list = []
    for obs in broker.observations:
        mat = np.column_stack([np.interp(target_t, obs["time"], obs["conc"][s]) for s in fids])
        obs_vecs.append(mat)
        scales.append(np.maximum(np.max(np.abs(mat), axis=0), 1e-4))
        ovs_list.append(obs["overrides"])
    global_scale = np.maximum.reduce(scales)
    n_res_total = len(obs_vecs) * n_pts * len(fids)

    import roadrunner

    if not broker.budget.charge_compile(canonical_structure_hash(sbml_xml)):
        return entry, False
    rr = roadrunner.RoadRunner(sbml_xml)
    selections = ["time"] + [f"[{s}]" for s in fids]
    base_init_c = {s: float(rr.model[f"init([{s}])"]) for s in fids}

    def _residual(log_k: np.ndarray) -> np.ndarray:
        ks = np.exp(np.clip(log_k, -18.0, 12.0))
        chunks = []
        for mat_obs, ov in zip(obs_vecs, ovs_list):
            if not broker.budget.charge_forward_sim(1):
                return np.full(n_res_total, 10.0, dtype=np.float64)
            try:
                rr.resetToOrigin()
                rr.integrator.setValue("relative_tolerance", 1e-6)
                rr.integrator.setValue("absolute_tolerance", 1e-10)
                rr.integrator.setValue("maximum_num_steps", 20000)
                for s, v0 in base_init_c.items():
                    rr.model[f"init([{s}])"] = float(ov.get(s, v0))
                rr.reset()
                for pid, kv in zip(k_ids, ks):
                    rr.model[pid] = float(kv)
                win_grid = build_windowed_sim_times(sbml_xml, broker.sedml, n_pts, rr=rr) if needs_win else None
                if win_grid is not None:
                    full_times, out_indices = win_grid
                    sim = np.asarray(rr.simulate(times=full_times, selections=selections), dtype=np.float64)[out_indices, 1:]
                else:
                    sim = np.asarray(
                        rr.simulate(broker.sedml.output_start_time, broker.sedml.output_end_time, n_pts, selections=selections),
                        dtype=np.float64,
                    )[:, 1:]
                if sim.shape != mat_obs.shape or not np.all(np.isfinite(sim)):
                    return np.full(n_res_total, 10.0, dtype=np.float64)
                chunks.append(((sim - mat_obs) / global_scale[None, :]).ravel())
            except Exception:
                return np.full(n_res_total, 10.0, dtype=np.float64)
        return np.concatenate(chunks)

    x0 = np.log(np.asarray(k_init, dtype=np.float64))
    init_cost = float(np.sum(_residual(x0) ** 2))
    try:
        opt = least_squares(_residual, x0, bounds=(x0 - 5.0, x0 + 5.0), max_nfev=max_nfev, method="trf")
        if float(np.sum(opt.fun ** 2)) >= init_cost:
            return entry, False
        best_ks = np.exp(np.clip(opt.x, -18.0, 12.0))
        pid_to_val = {pid: float(kv) for pid, kv in zip(k_ids, best_ks)}
        for pid, kv in pid_to_val.items():
            rc = model.getParameter(pid).setValue(float(kv))
            if rc != libsbml.LIBSBML_OPERATION_SUCCESS:
                return entry, False

        cand_xml = libsbml.writeSBMLToString(doc)
        ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, cand_xml, reject_inert=True)
        if not ok_v:
            return entry, False

        cond_smapes: dict[str, float] = {}
        smapes_l: list[float] = []
        per_sp_acc: dict[str, list[float]] = {s: [] for s in fids}
        for obs in broker.observations:
            n_p = min(len(obs["time"]), 51)
            sim = broker.simulate_candidate(cand_xml, overrides=obs["overrides"] or None, max_points=n_p)
            if sim is None:
                return entry, False
            obs_interp = {sid: np.interp(sim["time"], obs["time"], obs["conc"][sid]) for sid in obs["floating_species"]}
            c_sm = float(compute_trajectory_smape(obs_interp, sim["conc"]))
            cond_smapes[obs["condition_id"]] = round(c_sm, 6)
            smapes_l.append(c_sm)
            for sid, y_t in obs_interp.items():
                if sid in sim["conc"]:
                    per_sp_acc.setdefault(sid, []).append(
                        float(compute_trajectory_smape({sid: y_t}, {sid: sim["conc"][sid]}))
                    )
        new_smape = float(np.mean(smapes_l))
        if new_smape + 1e-4 < float(entry["train_smape"]):
            new_rxns = [dict(r) for r in entry["rxns"]]
            for r in new_rxns:
                if r.get("param_id") in pid_to_val:
                    r["rate"] = pid_to_val[r["param_id"]]
                if r.get("rev_param_id") in pid_to_val:
                    r["rate_rev"] = pid_to_val[r["rev_param_id"]]
            new_xml_sha = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()
            prev_chain = list(entry.get("lineage_xml_sha256s") or ([str(entry["xml_sha256"])] if entry.get("xml_sha256") else []))
            if new_xml_sha not in prev_chain:
                prev_chain.append(new_xml_sha)
            updated = dict(entry)
            updated["xml"] = cand_xml
            updated["xml_sha256"] = new_xml_sha
            updated["lineage_xml_sha256s"] = prev_chain
            updated["rxns"] = new_rxns
            updated["emitted_support"] = [serialize_v21_reaction_for_prompt(r) for r in new_rxns]
            updated["train_smape"] = new_smape
            updated["per_condition_smape"] = cond_smapes
            updated["per_species_smape"] = {s: round(float(np.mean(vs)), 6) for s, vs in per_sp_acc.items() if vs}
            updated["score"] = new_smape + 0.004 * len(new_rxns)
            updated["admitted_condition_digest"] = current_digest
            updated["polished"] = True
            updated["polished_improved"] = True
            return updated, True
    except Exception:
        pass
    return entry, False


# ---------------------------------------------------------------------------
# 4. Schema-Aware Prompt Renderer (< 7,000 Input Tokens, 0 Mid-Object Truncations)
# ---------------------------------------------------------------------------

def build_species_balanced_action_shortlist(
    avail_actions: Sequence[dict[str, Any]],
    *,
    max_actions: int = V21_ACTIVE_SHORTLIST_CAP,
) -> list[dict[str, Any]]:
    """
    Deterministically builds a species-balanced shortlist of `max_actions` (default 12) legal actions
    sorted strictly by opaque relabeled keys (`species`, `dose`, `condition_id`) with round-robin
    allocation across species so every species receives probe representation before any species gets a 2nd dose.
    """
    if max_actions <= 0:
        return []
    ordered = sorted(
        (dict(a) for a in avail_actions),
        key=lambda a: (str(a.get("species", "")), float(a.get("dose", 0.0)), str(a.get("condition_id", ""))),
    )
    if len(ordered) <= max_actions:
        return ordered

    by_species: dict[str, list[dict[str, Any]]] = {}
    for act in ordered:
        by_species.setdefault(str(act.get("species", "")), []).append(act)

    species_keys = sorted(by_species.keys())
    shortlist: list[dict[str, Any]] = []
    round_idx = 0
    while len(shortlist) < max_actions:
        added_any = False
        for sp in species_keys:
            bucket = by_species[sp]
            if round_idx < len(bucket):
                shortlist.append(bucket[round_idx])
                added_any = True
                if len(shortlist) >= max_actions:
                    break
        if not added_any:
            break
        round_idx += 1
    return shortlist


def _summarize_v21_observations_for_prompt(
    observations: Sequence[dict[str, Any]],
    *,
    max_species_detail: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    out = []
    omitted_sp_total = 0
    for obs in observations:
        t = obs["time"]
        mid_i = len(t) // 2
        f_list = sorted(str(s) for s in obs["floating_species"])
        if max_species_detail is not None and len(f_list) > max_species_detail:
            omitted_sp_total += len(f_list) - max_species_detail
            f_list = f_list[:max_species_detail]
        sp_stats = {}
        for sid in f_list:
            c_arr = obs["conc"][sid]
            st: dict[str, Any] = {
                "start_mid_end": [round(float(c_arr[0]), 5), round(float(c_arr[mid_i]), 5), round(float(c_arr[-1]), 5)],
                "min_max": [round(float(np.min(c_arr)), 5), round(float(np.max(c_arr)), 5)],
            }
            if sid in obs.get("amount", {}):
                a_arr = obs["amount"][sid]
                st["amount_delta"] = round(float(a_arr[-1] - a_arr[0]), 5)
            sp_stats[sid] = st
        out.append({
            "condition_id": obs["condition_id"],
            "overrides": obs["overrides"],
            "time_span": [round(float(t[0]), 4), round(float(t[-1]), 4)],
            "num_points": int(len(t)),
            "species_trajectories": sp_stats,
        })
    return out, omitted_sp_total


def _sanitize_card_reaction(rx_ser: dict[str, Any]) -> dict[str, Any]:
    out = dict(rx_ser)
    out.pop("transport_provenance", None)
    out.pop("donor_motif_id", None)
    if "shared_param_group" in out and out["shared_param_group"] is not None:
        out["shared_param_group"] = str(out["shared_param_group"])[:24]
    return out


def _summarize_v21_candidate_card(
    ent: dict[str, Any],
    arm: str,
    *,
    role_meta: dict[str, Any] | None = None,
    compact_species: bool = False,
    max_reactions_shown: int | None = None,
) -> dict[str, Any]:
    sp_sm = dict(ent.get("per_species_smape") or {})
    if compact_species and len(sp_sm) > 6:
        top_sp = sorted(sp_sm.items(), key=lambda kv: (-float(kv[1]), kv[0]))[:6]
        sp_sm = dict(top_sp)
    em_sup = [_sanitize_card_reaction(r) for r in (ent.get("emitted_support") or []) if isinstance(r, dict)]
    omitted_rxn_cnt = 0
    if max_reactions_shown is not None and len(em_sup) > max_reactions_shown:
        omitted_rxn_cnt = len(em_sup) - max_reactions_shown
        em_sup = em_sup[:max_reactions_shown]
    rec: dict[str, Any] = {
        "candidate_id": str(ent["candidate_id"])[:24],
        "exec_hash": str(ent["exec_hash"])[:64],
        "admitted_condition_digest": str(ent["admitted_condition_digest"])[:64],
        "source_tag": str(ent.get("source_tag", ""))[:48],
        "emitted_reactions": em_sup,
        "train_smape": round(float(ent["train_smape"]), 6),
        "per_condition_smape": {str(k)[:32]: round(float(v), 6) for k, v in ent["per_condition_smape"].items()},
        "per_species_smape": sp_sm,
        "score": round(float(ent["score"]), 6),
        "polished": bool(ent.get("polished", False)),
    }
    if omitted_rxn_cnt > 0:
        rec["omitted_emitted_reactions_count"] = omitted_rxn_cnt
    if max_reactions_shown is None and ent.get("dropped_zero_weight_reactions"):
        rec["dropped_zero_weight_reactions"] = [
            _sanitize_card_reaction(r) for r in ent["dropped_zero_weight_reactions"][:3] if isinstance(r, dict)
        ]
    if role_meta:
        rec["hypothesis_role"] = {
            str(k)[:32]: (str(v)[:96] if isinstance(v, str) else v)
            for k, v in role_meta.items()
        }
    if arm in HARD_TMINUS_ARMS and "hard_tminus" in ent:
        ht = ent["hard_tminus"]
        rec["hard_tminus_status"] = {
            "eligible_to_lock": bool(ht.get("eligible", False)),
            "refuted": bool(ht.get("refuted", True)),
            "num_violated_invariants": int(ht.get("num_violated_invariants", len((ht.get("cons_cert") or {}).get("violated_invariants", [])))),
            "num_multi_species_violations": int(ht.get("num_multi_species_violations", 0)),
            "num_missing_causal_paths": int(ht.get("num_missing_causal_paths", len((ht.get("causal_cert") or {}).get("missing_causal_paths", [])))),
            "num_flux_cone_violations": int(ht.get("num_flux_cone_violations", 1 if ht.get("flux_cone_refuted") else 0)),
        }
    return rec


def render_v21_schema_aware_prompt(
    *,
    arm: str,
    slot: int,
    episode_handle: str,
    current_digest: str,
    scaffold_summary: dict[str, Any],
    observations: Sequence[dict[str, Any]],
    action_menu: Sequence[dict[str, Any]],
    budget_receipt: dict[str, Any],
    incumbent_entry: dict[str, Any] | None,
    challenger_entries: Sequence[dict[str, Any]],
    challenger_notes: dict[str, dict[str, Any]] | None,
    archive_candidates: Sequence[dict[str, Any]],
    top_primitives: Sequence[dict[str, Any]],
    purchased_probe_outcomes: Sequence[dict[str, Any]],
    call_feedback_history: Sequence[dict[str, Any]],
    reflection_ledger: Sequence[dict[str, Any]] | None = None,
    donor_motif_cards: Sequence[dict[str, Any]] | None = None,
    static_index_meta: dict[str, Any] | None = None,
    prioritized_candidate_ids: Sequence[str] | None = None,
    refuted_repair_candidates: Sequence[dict[str, Any]] | None = None,
    witness_repair_clauses: Sequence[dict[str, Any]] | None = None,
    ablation_history: Sequence[dict[str, Any]] | None = None,
    supported_kinetic_kinds: Sequence[str] = (
        "mass_action",
        "reversible_mass_action",
        "mm",
        "hill_act",
        "hill_rep",
        "inhib_conv",
        "hill_mod_conv",
        "saturating_auto",
    ),
    target_max_input_tokens: int = V21_TARGET_MAX_INPUT_TOKENS,
    hard_max_input_tokens: int = V21_HARD_MAX_INPUT_TOKENS,
    max_output_tokens_hint: int = V21_MAX_OUTPUT_TOKENS,
) -> tuple[str, dict[str, Any]]:
    """
    Uniform Schema-Aware Prompt Renderer across ALL 6 paid arms (`03_web_diagnosis.md` Q2.2):
      - Strict opaque `episode_handle` (`EPISODE_XX`, zero `BIOMD` accessions!).
      - Enforces `< 7,000` estimated input tokens (`target_max_input_tokens=6800`, hard check `< 7000`)
        with ZERO mid-object character truncation (`TRUNCATION_MARKER` NEVER appears!).
      - Enforces current-condition invariant (`admitted_condition_digest == current_digest` on all
        incumbent, challenger, and ranked archive candidates).
      - Priority-ordered whole-field dropping when approaching `target_max_input_tokens`, returning
        `(prompt_str, telemetry_dict)` with `prompt_section_tokens`, `omitted_entries`, and
        `effective_prompt_sha256`.
    """
    if "BIOMD" in str(episode_handle).upper():
        raise RuntimeError(f"Opaque handle violation: episode_handle={episode_handle!r} contains BIOMD!")
    if target_max_input_tokens >= hard_max_input_tokens:
        target_max_input_tokens = hard_max_input_tokens - 100

    # Enforce P1-2 hard invariant inside renderer as a double lock!
    def _is_current(c: dict[str, Any] | None) -> bool:
        return bool(c and c.get("valid") and str(c.get("admitted_condition_digest", "")) == str(current_digest))

    if incumbent_entry is not None and not _is_current(incumbent_entry):
        raise RuntimeError("Stale incumbent passed to render_v21_schema_aware_prompt!")
    for ch in challenger_entries:
        if not _is_current(ch):
            raise RuntimeError("Stale challenger passed to render_v21_schema_aware_prompt!")

    cur_archive = [c for c in archive_candidates if _is_current(c)]
    featured_cids: set[str] = set()
    if incumbent_entry is not None:
        featured_cids.add(incumbent_entry["candidate_id"])
    capped_challengers = list(challenger_entries[:2])
    for ch in capped_challengers:
        featured_cids.add(ch["candidate_id"])

    prio_rank = {cid: idx for idx, cid in enumerate(prioritized_candidate_ids or [])}
    extra_archive = sorted(
        [c for c in cur_archive if c["candidate_id"] not in featured_cids],
        key=lambda x: (0, prio_rank[x["candidate_id"]], float(x["score"]))
        if x["candidate_id"] in prio_rank
        else (1, 0, float(x["score"])),
    )

    purchased_cids = {str(o["condition_id"]) for o in observations}
    raw_avail_probes = [
        {"condition_id": a["condition_id"], "species": a["species"], "dose": a["dose"]}
        for a in action_menu
        if str(a["condition_id"]) not in purchased_cids
    ]
    raw_avail_probes.sort(key=lambda a: (str(a["species"]), float(a["dose"]), str(a["condition_id"])))
    shortlist_probes = build_species_balanced_action_shortlist(raw_avail_probes, max_actions=V21_ACTIVE_SHORTLIST_CAP)

    # Build slot-specific JSON response schema (never dropped!)
    schema_fields: dict[str, Any] = {}
    if arm in REFLECTIVE_INCUMBENT_ARMS:
        schema_fields["reflection"] = {
            "incumbent_prediction_check": "whether new observation confirmed or contradicted committed prediction",
            "conflicting_observation": "condition_id and species residual requiring explanation",
            "challenger_justification": "parent_id, structural edit, and prospective outcome favoring incumbent vs challenger",
            "revision_decision": "retain_incumbent | test_challenger | replace_incumbent",
        }

    if slot in (0, 1, 2):
        if arm in STATIC_PREPROBE1_ARMS and slot >= 1:
            schema_fields["prioritize_candidate_ids"] = ["C0", "C1"]
        else:
            schema_fields["candidate_bundles"] = [
                {
                    "label": "challenger_1",
                    "role": "challenger",
                    "parent_candidate_id": incumbent_entry["candidate_id"] if incumbent_entry else "scaffold",
                    "explains_observation": "baseline",
                    "prospective_contrast": "species & window separating challenger from incumbent",
                    "reactions": [
                        {
                            "reactants": ["S0"],
                            "products": ["S1"],
                            "declared_modifiers": [],
                            "kinetic_kind": "mass_action",
                            "km_mult": 1.0,
                        }
                    ],
                }
            ]
        if arm in HARD_TMINUS_ARMS and "candidate_bundles" in schema_fields:
            schema_fields["candidate_bundles"][0]["witness_id"] = "For witness repair, copy witness_key for the named parent_candidate_id"
        if slot in (0, 1):
            schema_fields["committed_probe_prediction"] = {
                "disputed_dependency": "structural difference tested",
                "target_observable": "S0",
                "time_window": [0.0, 5.0],
                "incumbent_expectation": "expected trajectory trend under incumbent",
                "challenger_expectation": "expected trajectory trend under challenger",
            }
            if arm in LLM_PROBE_CHOICE_ARMS:
                schema_fields["choose_probe_condition_id"] = "one condition_id from available_legal_probes"
    else:
        schema_fields["selected_candidate_id"] = (
            "ID of current-condition candidate to lock (retain incumbent unless a challenger earned replacement; "
            "must have eligible_to_lock=true in hard-T- arms)"
        )
        if arm not in STATIC_PREPROBE1_ARMS:
            schema_fields["final_edit_reactions"] = []

    header = (
        f"You are scientific discovery controller `{arm}` on opaque SBML ODE completion episode `{episode_handle}` "
        f"(Call {slot} of 4; respond within {max_output_tokens_hint} output tokens with ONE valid JSON object ONLY).\n"
        f"Do NOT invoke shell, filesystem, or external tools; reason strictly from EPISODE_CONTEXT_JSON.\n\n"
        f"MANDATORY SCIENTIFIC & PARSIMONY PRINCIPLE:\n"
        f"{MODIFIER_PARSIMONY_INSTRUCTION}\n\n"
        f"V2.1 DECOUPLED COMPILER & INCUMBENT-CHALLENGER RULES:\n"
        f"- Allowed reaction species: `pure_reaction_species` AND publicly declared `boundary_species` from `public_scaffold` "
        f"(at least one `pure_reaction_species` must have nonzero net stoichiometry).\n"
        f"- Decoupled grammar: `reactants` & `products` (supports `[species, multiplicity]` in {{1,2}}), `kinetic_kind` in "
        f"{list(supported_kinetic_kinds)} (including `reversible_mass_action`), and explicit `declared_modifiers` "
        f"(external kinetic species are automatically declared; optional participant-modifier overlap is preserved).\n"
        f"- Archive hygiene: ONLY candidates fitted on the exact current `admitted_condition_digest` are eligible. "
        f"Make any challenger EARN incumbent replacement on committed predictions and current-condition residuals.\n"
    )
    if arm in STATIC_PREPROBE1_ARMS and slot >= 1:
        header += (
            "- STATIC INDEX RULE: Candidate universe was frozen before Probe 1 (`static_index_sha256`). "
            "Re-rank/select strictly within frozen current-condition candidates.\n"
        )
    if arm in HARD_TMINUS_ARMS:
        header += (
            "- HARD T- ELIGIBILITY RULE: Refuted drafts in `refuted_repair_queue` cannot lock; repair their specific "
            "named conservation or causal-cone witness so `eligible_to_lock=true`.\n"
        )

    footer = (
        f"\n\nRETURN ONLY ONE JSON OBJECT MATCHING THIS SLOT-{slot} SCHEMA (no markdown prose):\n"
        f"{json.dumps(schema_fields, indent=2)}"
    )

    # Mutable lists for priority-ordered whole-entry trimming (ZERO mid-object truncation!)
    omitted_entries: dict[str, int] = {
        "additional_ranked_archive_candidates": 0,
        "prior_call_history": 0,
        "modifier_ablation_results": 0,
        "top_common_primitives": 0,
        "refuted_repair_queue": 0,
        "live_witness_repair_clauses": 0,
        "structured_reflection_ledger": 0,
        "available_legal_probes": 0,
        "scaffold_retained_reactions": 0,
        "scaffold_secondary_species": 0,
        "observation_secondary_species": 0,
        "purchased_probe_outcomes": 0,
        "challenger_candidates": 0,
        "admitted_observations": 0,
    }

    # Initial bounded slices (already structured as whole items)
    keep_extra_archive = list(extra_archive[:6])
    omitted_entries["additional_ranked_archive_candidates"] += max(0, len(extra_archive) - len(keep_extra_archive))

    keep_call_hist = list((call_feedback_history or [])[-3:])
    omitted_entries["prior_call_history"] += max(0, len(call_feedback_history or []) - len(keep_call_hist))

    keep_ablations = list((ablation_history or [])[-4:])
    omitted_entries["modifier_ablation_results"] += max(0, len(ablation_history or []) - len(keep_ablations))

    keep_prims = list((top_primitives or [])[:10])
    omitted_entries["top_common_primitives"] += max(0, len(top_primitives or []) - len(keep_prims))

    raw_refuted = [c for c in (refuted_repair_candidates or []) if _is_current(c)]
    keep_refuted = list(raw_refuted[:4]) if arm in HARD_TMINUS_ARMS else []
    if arm in HARD_TMINUS_ARMS:
        omitted_entries["refuted_repair_queue"] += max(0, len(raw_refuted) - len(keep_refuted))

    raw_wclauses = list(witness_repair_clauses or [])
    keep_wclauses = list(raw_wclauses[:8]) if arm in HARD_TMINUS_ARMS else []
    if arm in HARD_TMINUS_ARMS:
        omitted_entries["live_witness_repair_clauses"] += max(0, len(raw_wclauses) - len(keep_wclauses))

    raw_refl = list(reflection_ledger or [])
    keep_refl = list(raw_refl[-4:]) if arm in REFLECTIVE_INCUMBENT_ARMS else []
    if arm in REFLECTIVE_INCUMBENT_ARMS:
        omitted_entries["structured_reflection_ledger"] += max(0, len(raw_refl) - len(keep_refl))

    # Start with full legal probes if <= 16, else species-balanced shortlist of 12
    keep_probes = list(raw_avail_probes) if len(raw_avail_probes) <= 16 else list(shortlist_probes)
    omitted_entries["available_legal_probes"] += max(0, len(raw_avail_probes) - len(keep_probes))

    keep_challengers = list(capped_challengers)
    keep_probe_outcomes = list(purchased_probe_outcomes)
    keep_obs = list(observations)
    raw_ret_rxns = list(scaffold_summary.get("retained_reactions") or [])
    keep_ret_rxns_cap = len(raw_ret_rxns)
    obs_sp_cap: int | None = None
    scaffold_sp_cap: int | None = None
    compact_cand_sp = False
    cand_rxn_cap: int | None = None

    # Build deterministic priority ordering of species (highest incumbent residuals / trajectory span / probed first)
    inc_sp_res = dict((incumbent_entry or {}).get("per_species_smape") or {})
    base_conc_map = dict(observations[0].get("conc") or {}) if observations else {}

    def _sp_priority_key(sp_id: str) -> tuple[float, float, str]:
        res_v = float(inc_sp_res.get(sp_id, 0.0))
        arr = base_conc_map.get(sp_id)
        span_v = float(np.ptp(arr)) if arr is not None and len(arr) > 0 else 0.0
        return (-res_v, -span_v, str(sp_id))

    def _assemble_context() -> dict[str, Any]:
        scaf = dict(scaffold_summary)
        if keep_ret_rxns_cap < len(raw_ret_rxns):
            scaf["retained_reactions"] = list(raw_ret_rxns[:keep_ret_rxns_cap])
            scaf["omitted_retained_reactions_count"] = len(raw_ret_rxns) - keep_ret_rxns_cap

        omitted_scaf_sp = 0
        if scaffold_sp_cap is not None:
            raw_pure = [str(s) for s in (scaf.get("pure_reaction_species") or [])]
            raw_bnd = [str(s) for s in (scaf.get("boundary_species") or [])]
            raw_flt = [str(s) for s in (scaf.get("floating_species") or [])]
            raw_cst = [str(s) for s in (scaf.get("constant_species") or [])]
            prio_pure = sorted(raw_pure, key=_sp_priority_key)[:scaffold_sp_cap]
            prio_bnd = sorted(raw_bnd)[: max(4, scaffold_sp_cap // 2)]
            if len(raw_pure) > len(prio_pure):
                omitted_scaf_sp += len(raw_pure) - len(prio_pure)
                scaf["pure_reaction_species"] = sorted(prio_pure)
                scaf["total_pure_reaction_species_count"] = len(raw_pure)
                scaf["omitted_pure_reaction_species_count"] = len(raw_pure) - len(prio_pure)
            if len(raw_bnd) > len(prio_bnd):
                omitted_scaf_sp += len(raw_bnd) - len(prio_bnd)
                scaf["boundary_species"] = prio_bnd
                scaf["total_boundary_species_count"] = len(raw_bnd)
                scaf["omitted_boundary_species_count"] = len(raw_bnd) - len(prio_bnd)
            if len(raw_flt) > scaffold_sp_cap:
                scaf["floating_species"] = sorted(raw_flt, key=_sp_priority_key)[:scaffold_sp_cap]
                scaf["total_floating_species_count"] = len(raw_flt)
            if len(raw_cst) > max(4, scaffold_sp_cap // 2):
                scaf["constant_species"] = raw_cst[: max(4, scaffold_sp_cap // 2)]
                scaf["total_constant_species_count"] = len(raw_cst)
            kept_sp_set = set(prio_pure) | set(prio_bnd)
            kept_sp_set.update(scaf.get("floating_species") or [])
            kept_sp_set.update(scaf.get("constant_species") or [])
            for ret_rx in (scaf.get("retained_reactions") or []):
                if not isinstance(ret_rx, dict):
                    continue
                for role_k in ("reactants", "products", "modifiers"):
                    for item in (ret_rx.get(role_k) or []):
                        if isinstance(item, (list, tuple)) and item:
                            kept_sp_set.add(str(item[0]))
                        elif isinstance(item, str):
                            kept_sp_set.add(item)
            for map_k in ("species_comp", "species_has_only_sub", "initial_values"):
                if isinstance(scaf.get(map_k), dict):
                    scaf[map_k] = {k: v for k, v in scaf[map_k].items() if k in kept_sp_set}
            if isinstance(scaf.get("comp_volumes"), dict):
                raw_comps = scaf["comp_volumes"]
                comp_cap = max(4, scaffold_sp_cap // 2)
                if len(raw_comps) > comp_cap:
                    kept_comps = set(
                        str(v) for v in (scaf.get("species_comp") or {}).values()
                    )
                    ordered_comps = [c for c in sorted(raw_comps) if c in kept_comps]
                    if len(ordered_comps) < comp_cap:
                        for c in sorted(raw_comps):
                            if c not in kept_comps:
                                ordered_comps.append(c)
                                if len(ordered_comps) >= comp_cap:
                                    break
                    kept_comp_list = ordered_comps
                    scaf["comp_volumes"] = {c: raw_comps[c] for c in kept_comp_list}
                    scaf["total_compartments_count"] = len(raw_comps)
                    omitted_scaf_sp += len(raw_comps) - len(kept_comp_list)
        omitted_entries["scaffold_secondary_species"] = omitted_scaf_sp

        obs_summ, omitted_obs_sp = _summarize_v21_observations_for_prompt(
            keep_obs, max_species_detail=obs_sp_cap
        )
        omitted_entries["observation_secondary_species"] = omitted_obs_sp

        inc_card = (
            _summarize_v21_candidate_card(
                incumbent_entry,
                arm,
                role_meta={"role": "incumbent"},
                compact_species=compact_cand_sp,
                max_reactions_shown=cand_rxn_cap,
            )
            if incumbent_entry is not None
            else None
        )
        chal_cards = [
            _summarize_v21_candidate_card(
                ch,
                arm,
                role_meta=(challenger_notes or {}).get(ch["candidate_id"], {"role": "challenger"}),
                compact_species=compact_cand_sp,
                max_reactions_shown=cand_rxn_cap,
            )
            for ch in keep_challengers
        ]
        extra_cards = [
            _summarize_v21_candidate_card(
                c, arm, compact_species=compact_cand_sp, max_reactions_shown=cand_rxn_cap
            )
            for c in keep_extra_archive
        ]

        ctx: dict[str, Any] = {
            "episode_handle": episode_handle,
            "arm": arm,
            "slot": slot,
            "total_slots": 4,
            "admitted_condition_digest": current_digest,
            "budget_receipt": budget_receipt,
            "public_scaffold": scaf,
            "supported_kinetic_kinds": list(supported_kinetic_kinds),
            "incumbent_candidate": inc_card,
            "challenger_candidates": chal_cards,
            "admitted_observations": obs_summ,
            "purchased_probe_outcomes": list(keep_probe_outcomes),
            "available_legal_probes": keep_probes,
            "top_common_primitives": keep_prims,
            "additional_ranked_archive_candidates": extra_cards,
            "modifier_ablation_results": keep_ablations,
            "prior_call_history": keep_call_hist,
        }
        if arm in REFLECTIVE_INCUMBENT_ARMS:
            ctx["structured_reflection_ledger"] = keep_refl
        if arm in STATIC_PREPROBE1_ARMS and static_index_meta is not None:
            ctx["static_frozen_index"] = static_index_meta
        if arm in HARD_TMINUS_ARMS:
            ctx["refuted_repair_queue"] = [
                _summarize_v21_candidate_card(
                    rc, arm, compact_species=compact_cand_sp, max_reactions_shown=cand_rxn_cap
                )
                for rc in keep_refuted
            ]
            ctx["live_witness_repair_clauses"] = keep_wclauses
        return ctx

    def _build_prompt_str(ctx_obj: dict[str, Any]) -> tuple[str, str]:
        b_json = json.dumps(ctx_obj, indent=None, separators=(",", ":"), sort_keys=True)
        return header + "\nEPISODE_CONTEXT_JSON:\n" + b_json + footer, b_json

    ctx_now = _assemble_context()
    prompt_str, body_json = _build_prompt_str(ctx_now)

    # Priority-ordered whole-entry dropping loop until `estimate_tokens(prompt_str) <= target_max_input_tokens`
    while estimate_tokens(prompt_str) > target_max_input_tokens:
        dropped_something = False
        if keep_extra_archive:
            keep_extra_archive.pop()
            omitted_entries["additional_ranked_archive_candidates"] += 1
            dropped_something = True
        elif keep_ablations:
            keep_ablations.pop(0)
            omitted_entries["modifier_ablation_results"] += 1
            dropped_something = True
        elif len(keep_call_hist) > 1:
            keep_call_hist.pop(0)
            omitted_entries["prior_call_history"] += 1
            dropped_something = True
        elif len(keep_prims) > 3:
            keep_prims.pop()
            omitted_entries["top_common_primitives"] += 1
            dropped_something = True
        elif len(keep_probes) > len(shortlist_probes):
            omitted_entries["available_legal_probes"] += len(keep_probes) - len(shortlist_probes)
            keep_probes = list(shortlist_probes)
            dropped_something = True
        elif len(keep_refuted) > 1:
            keep_refuted.pop()
            omitted_entries["refuted_repair_queue"] += 1
            dropped_something = True
        elif len(keep_wclauses) > 2:
            keep_wclauses.pop()
            omitted_entries["live_witness_repair_clauses"] += 1
            dropped_something = True
        elif len(keep_refl) > 2:
            keep_refl.pop(0)
            omitted_entries["structured_reflection_ledger"] += 1
            dropped_something = True
        elif keep_call_hist:
            keep_call_hist.pop(0)
            omitted_entries["prior_call_history"] += 1
            dropped_something = True
        elif keep_prims:
            keep_prims.pop()
            omitted_entries["top_common_primitives"] += 1
            dropped_something = True
        elif keep_ret_rxns_cap > 8:
            step_drop = max(1, keep_ret_rxns_cap - max(8, keep_ret_rxns_cap // 2))
            keep_ret_rxns_cap -= step_drop
            omitted_entries["scaffold_retained_reactions"] += step_drop
            dropped_something = True
        elif not compact_cand_sp:
            compact_cand_sp = True
            dropped_something = True
        elif obs_sp_cap is None or obs_sp_cap > 6:
            obs_sp_cap = 10 if obs_sp_cap is None else max(6, obs_sp_cap - 2)
            dropped_something = True
        elif scaffold_sp_cap is None and max(
            len(scaffold_summary.get("pure_reaction_species") or []),
            len(scaffold_summary.get("floating_species") or []),
            len(scaffold_summary.get("boundary_species") or []),
            len(scaffold_summary.get("constant_species") or []),
            len(scaffold_summary.get("initial_values") or {}),
            len(scaffold_summary.get("comp_volumes") or {}),
        ) > 48:
            scaffold_sp_cap = 48
            dropped_something = True
        elif keep_ret_rxns_cap > 0:
            omitted_entries["scaffold_retained_reactions"] += keep_ret_rxns_cap
            keep_ret_rxns_cap = 0
            dropped_something = True
        elif len(keep_probes) > 4:
            keep_probes.pop()
            omitted_entries["available_legal_probes"] += 1
            dropped_something = True
        elif keep_refuted:
            keep_refuted.pop()
            omitted_entries["refuted_repair_queue"] += 1
            dropped_something = True
        elif keep_wclauses:
            keep_wclauses.pop()
            omitted_entries["live_witness_repair_clauses"] += 1
            dropped_something = True
        elif len(keep_refl) > 1:
            keep_refl.pop(0)
            omitted_entries["structured_reflection_ledger"] += 1
            dropped_something = True
        elif keep_probe_outcomes:
            keep_probe_outcomes.pop(0)
            omitted_entries["purchased_probe_outcomes"] += 1
            dropped_something = True
        elif obs_sp_cap is None or obs_sp_cap > 2:
            obs_sp_cap = 4 if obs_sp_cap is None else max(2, obs_sp_cap - 2)
            dropped_something = True
        elif (
            (scaffold_sp_cap is None or scaffold_sp_cap > 8)
            and max(
                len(scaffold_summary.get("pure_reaction_species") or []),
                len(scaffold_summary.get("floating_species") or []),
                len(scaffold_summary.get("boundary_species") or []),
                len(scaffold_summary.get("constant_species") or []),
                len(scaffold_summary.get("initial_values") or {}),
                len(scaffold_summary.get("comp_volumes") or {}),
            ) > 8
        ):
            scaffold_sp_cap = 32 if scaffold_sp_cap is None else max(8, scaffold_sp_cap // 2)
            dropped_something = True
        elif cand_rxn_cap is None or cand_rxn_cap > 2:
            cand_rxn_cap = 8 if cand_rxn_cap is None else max(2, cand_rxn_cap // 2)
            dropped_something = True
        elif keep_challengers:
            keep_challengers.pop()
            omitted_entries["challenger_candidates"] += 1
            dropped_something = True
        elif keep_refl:
            keep_refl.pop(0)
            omitted_entries["structured_reflection_ledger"] += 1
            dropped_something = True
        elif len(keep_obs) > 1:
            keep_obs.pop(0)
            omitted_entries["admitted_observations"] += 1
            dropped_something = True
        elif keep_probes:
            keep_probes.pop()
            omitted_entries["available_legal_probes"] += 1
            dropped_something = True

        if not dropped_something:
            break
        ctx_now = _assemble_context()
        prompt_str, body_json = _build_prompt_str(ctx_now)

    # Hard post-render assertions: valid JSON body, ZERO mid-object truncation, `< 7,000` tokens!
    if TRUNCATION_MARKER in prompt_str:
        raise RuntimeError("Mid-object TRUNCATION_MARKER forbidden in v2.1 prompts!")
    parsed_back = json.loads(body_json)
    if not isinstance(parsed_back, dict):
        raise RuntimeError("Schema-aware prompt body failed JSON round-trip verification!")

    est_tokens = estimate_tokens(prompt_str)
    if est_tokens >= hard_max_input_tokens:
        raise RuntimeError(
            f"v2.1 schema-aware prompt exceeded hard {hard_max_input_tokens}-token ceiling: got {est_tokens}"
        )

    section_tokens: dict[str, int] = {
        "system_header": estimate_tokens(header),
        "response_schema_footer": estimate_tokens(footer),
    }
    for sec_key, sec_val in ctx_now.items():
        section_tokens[sec_key] = estimate_tokens(
            json.dumps({sec_key: sec_val}, separators=(",", ":"), sort_keys=True)
        )

    effective_sha256 = hashlib.sha256(prompt_str.encode("utf-8")).hexdigest()
    telemetry = {
        "estimated_input_tokens": int(est_tokens),
        "target_max_input_tokens": int(target_max_input_tokens),
        "hard_max_input_tokens": int(hard_max_input_tokens),
        "zero_mid_object_truncation": True,
        "prompt_section_tokens": section_tokens,
        "omitted_entries": {k: int(v) for k, v in omitted_entries.items() if v > 0},
        "omitted_entries_full": {k: int(v) for k, v in omitted_entries.items()},
        "effective_prompt_sha256": effective_sha256,
    }
    return prompt_str, telemetry


# ---------------------------------------------------------------------------
# 5. Incumbent-Challenger Replacement Rule & Decision-Relevant Active Probing
# ---------------------------------------------------------------------------

def is_challenger_competitively_fitting(
    incumbent_smape: float,
    challenger_smape: float,
    *,
    abs_tol: float = V21_CHALLENGER_ABS_TOL,
    rel_tol: float = V21_CHALLENGER_REL_TOL,
) -> bool:
    """
    Calibrated absolute + relative fit tolerance (`03_web_diagnosis.md` Q2.5):
      `challenger_smape <= incumbent_smape + 0.03 + 0.35 * incumbent_smape` (NEVER pure 1.5x!).
    """
    inc = max(0.0, float(incumbent_smape))
    chal = max(0.0, float(challenger_smape))
    return chal <= inc + float(abs_tol) + float(rel_tol) * inc + 1e-12


def _prospective_veto_pairs(
    error: dict[str, Any],
    *,
    incumbent_hash: str | None = None,
    challenger_hash: str | None = None,
) -> set[tuple[str, str]]:
    """Bind a lost prediction to the committed and valid refitted structures."""
    inc_err = error.get("incumbent_err")
    chal_err = error.get("challenger_err")
    if not (
        error.get("applicable", True)
        and isinstance(inc_err, (float, int))
        and isinstance(chal_err, (float, int))
        and chal_err > inc_err + 0.01
    ):
        return set()
    inc_hashes = {error.get("contested_incumbent_exec_hash"), error.get("post_refit_incumbent_exec_hash")} - {None, ""}
    chal_hashes = {error.get("contested_challenger_exec_hash"), error.get("post_refit_challenger_exec_hash")} - {None, ""}
    # Unkeyed checks from callers comparing a single pair apply to that pair.
    if not inc_hashes and incumbent_hash:
        inc_hashes.add(incumbent_hash)
    if not chal_hashes and challenger_hash:
        chal_hashes.add(challenger_hash)
    return {(inc, chal) for inc in inc_hashes for chal in chal_hashes}


def _carry_prospective_vetoes_across_refits(
    vetoes: set[tuple[str, str]],
    old_entries: Sequence[dict[str, Any]],
    refitted_ids: dict[str, str],
    archive: V21CurrentConditionArchive,
) -> None:
    """Preserve earlier vetoes through later purchases, including fallback probes."""
    refitted_hashes = {}
    for entry in old_entries:
        refitted = archive.get_by_cid_current(refitted_ids.get(entry["candidate_id"]))
        if refitted is not None:
            refitted_hashes[entry["exec_hash"]] = refitted["exec_hash"]
    for inc, chal in vetoes.copy():
        inc_refit = refitted_hashes.get(inc, inc)
        chal_refit = refitted_hashes.get(chal, chal)
        vetoes.update(((inc, chal_refit), (inc_refit, chal), (inc_refit, chal_refit)))


def evaluate_challenger_earns_replacement(
    incumbent: dict[str, Any] | None,
    challenger: dict[str, Any] | None,
    *,
    arm: str,
    current_digest: str,
    prospective_probe_check: dict[str, Any] | None = None,
    vetoed_challenger_pairs: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Enforces "Make the incumbent earn its replacement" (`03_web_diagnosis.md` Q2.1, Neg-Control 1, & P0-12):
      - Challenger MUST be valid on `current_digest` and structurally distinct from `incumbent`.
      - In hard-T- arms, a refuted challenger NEVER displaces an eligible incumbent, whereas an eligible
        challenger can displace a refuted incumbent if it passes its applicable prospective checks.
      - Persistent prospective veto (P0-12): once an applicable prospective check vetoes `(inc_exec_hash, chal_exec_hash)`,
        that challenger cannot displace that incumbent on later slots or after support-changing refits.
      - Otherwise, challenger earns replacement ONLY IF:
          (a) It did NOT lose a prospective probe check against the incumbent by > 0.01 SMAPE, AND
          (b) Either it reduces current-condition `train_smape` by MORE than the complexity parsimony margin
              `0.005 * max(0, delta_rxns) + 0.0025 * max(0, delta_mods) + 1e-3`, OR it achieves strictly
              lower structural complexity (`delta_rxns < 0` or `delta_mods < 0`) within `0.003` SMAPE!
    """
    if challenger is None or not challenger.get("valid"):
        return {"challenger_displaced_incumbent": False, "reason": "invalid_challenger"}
    if str(challenger.get("admitted_condition_digest", "")) != str(current_digest):
        return {"challenger_displaced_incumbent": False, "reason": "stale_challenger_digest"}

    if arm in HARD_TMINUS_ARMS:
        chal_elig = bool(challenger.get("hard_tminus", {}).get("eligible", False))
        if not chal_elig:
            return {"challenger_displaced_incumbent": False, "reason": "challenger_refuted_by_hard_tminus"}

    if incumbent is None or not incumbent.get("valid") or str(incumbent.get("admitted_condition_digest", "")) != str(current_digest):
        return {"challenger_displaced_incumbent": True, "reason": "no_valid_current_incumbent"}

    inc_eh = str(incumbent.get("exec_hash", ""))
    chal_eh = str(challenger.get("exec_hash", ""))
    if prospective_probe_check is not None:
        error = prospective_probe_check.get("prospective_prediction_error", prospective_probe_check)
        if isinstance(error, dict):
            lost_pairs = _prospective_veto_pairs(error, incumbent_hash=inc_eh, challenger_hash=chal_eh)
            if vetoed_challenger_pairs is not None:
                vetoed_challenger_pairs.update(lost_pairs)
            if (inc_eh, chal_eh) in lost_pairs:
                return {
                    "challenger_displaced_incumbent": False,
                    "reason": "challenger_failed_prospective_probe_prediction",
                    "incumbent_prospective_err": round(float(error["incumbent_err"]), 6),
                    "challenger_prospective_err": round(float(error["challenger_err"]), 6),
                }

    if vetoed_challenger_pairs is not None and (inc_eh, chal_eh) in vetoed_challenger_pairs:
        return {
            "challenger_displaced_incumbent": False,
            "reason": "challenger_persistently_vetoed_by_prior_prospective_probe",
        }

    if arm in HARD_TMINUS_ARMS and not bool(incumbent.get("hard_tminus", {}).get("eligible", False)):
        return {"challenger_displaced_incumbent": True, "reason": "incumbent_refuted_by_hard_tminus"}

    if challenger["exec_key"] == incumbent["exec_key"]:
        return {"challenger_displaced_incumbent": False, "reason": "identical_executable_structure"}

    inc_sm = float(incumbent["train_smape"])
    chal_sm = float(challenger["train_smape"])
    delta_rxns = int(challenger["num_reactions"]) - int(incumbent["num_reactions"])
    delta_mods = int(challenger["num_modifiers_total"]) - int(incumbent["num_modifiers_total"])

    # Simpler structure at near-identical fit earns parsimony replacement
    if (delta_rxns < 0 or (delta_rxns == 0 and delta_mods < 0)) and chal_sm <= inc_sm + 0.003:
        return {
            "challenger_displaced_incumbent": True,
            "reason": "simpler_structure_with_comparable_current_fit",
            "smape_gain": round(inc_sm - chal_sm, 6),
        }

    req_gain = 0.005 * max(0, delta_rxns) + 0.0025 * max(0, delta_mods) + 1e-3
    actual_gain = inc_sm - chal_sm
    if actual_gain >= req_gain:
        return {
            "challenger_displaced_incumbent": True,
            "reason": "earned_current_condition_fit_improvement",
            "smape_gain": round(actual_gain, 6),
            "required_gain": round(req_gain, 6),
        }
    return {
        "challenger_displaced_incumbent": False,
        "reason": "insufficient_improvement_over_incumbent",
        "smape_gain": round(actual_gain, 6),
        "required_gain": round(req_gain, 6),
    }


def _describe_disputed_dependency(incumbent: dict[str, Any], challenger: dict[str, Any]) -> dict[str, Any]:
    inc_ser = {json.dumps(r, sort_keys=True): r for r in incumbent.get("emitted_support", [])}
    chal_ser = {json.dumps(r, sort_keys=True): r for r in challenger.get("emitted_support", [])}
    inc_only = [inc_ser[k] for k in sorted(set(inc_ser.keys()) - set(chal_ser.keys()))]
    chal_only = [chal_ser[k] for k in sorted(set(chal_ser.keys()) - set(inc_ser.keys()))]
    return {
        "incumbent_id": incumbent["candidate_id"],
        "challenger_id": challenger["candidate_id"],
        "incumbent_exec_hash": incumbent["exec_hash"],
        "challenger_exec_hash": challenger["exec_hash"],
        "incumbent_only_reactions": inc_only[:4],
        "challenger_only_reactions": chal_only[:4],
    }


def _scale_xml_rates_per_param(sbml_xml: str, pid_to_factor: dict[str, float]) -> str | None:
    """
    Scales multiple rate parameters simultaneously by individual factors `{pid: factor}` in one XML copy,
    checking both global `Model` parameters and local `KineticLaw` parameters, and failing closed (`None`)
    if ANY requested parameter ID is missing, unset, or non-finite!
    """
    if not pid_to_factor:
        return sbml_xml
    doc = libsbml.readSBMLFromString(sbml_xml)
    model = doc.getModel() if doc is not None else None
    if model is None:
        return None
    matched: set[str] = set()
    for i in range(model.getNumParameters()):
        p = model.getParameter(i)
        pid = p.getId()
        if pid in pid_to_factor:
            if not p.isSetValue():
                return None
            nv = float(p.getValue()) * float(pid_to_factor[pid])
            if not math.isfinite(nv):
                return None
            if p.setValue(nv) != libsbml.LIBSBML_OPERATION_SUCCESS:
                return None
            matched.add(pid)
    for r_i in range(model.getNumReactions()):
        rx = model.getReaction(r_i)
        if not rx.isSetKineticLaw():
            continue
        kl = rx.getKineticLaw()
        for j in range(kl.getNumLocalParameters()):
            lp = kl.getLocalParameter(j)
            lpid = lp.getId()
            if lpid in pid_to_factor:
                if not lp.isSetValue():
                    return None
                nv = float(lp.getValue()) * float(pid_to_factor[lpid])
                if not math.isfinite(nv) or lp.setValue(nv) != libsbml.LIBSBML_OPERATION_SUCCESS:
                    return None
                matched.add(lpid)
        for j in range(kl.getNumParameters()):
            lp = kl.getParameter(j)
            lpid = lp.getId()
            if lpid in pid_to_factor and lpid not in matched:
                if not lp.isSetValue():
                    return None
                nv = float(lp.getValue()) * float(pid_to_factor[lpid])
                if not math.isfinite(nv) or lp.setValue(nv) != libsbml.LIBSBML_OPERATION_SUCCESS:
                    return None
                matched.add(lpid)
    if matched != set(pid_to_factor.keys()):
        return None
    return libsbml.writeSBMLToString(doc)


def select_v21_incumbent_challenger_active_probe(
    broker: Any,
    *,
    incumbent: dict[str, Any] | None,
    candidates: Sequence[dict[str, Any]],
    current_digest: str,
    preferred_challenger_ids: Sequence[str] = (),
    shortlist_cap: int = V21_ACTIVE_SHORTLIST_CAP,
    abs_err_floor: float = V21_ACTIVE_ABS_ERR_FLOOR,
    rel_err_floor: float = V21_ACTIVE_REL_ERR_FLOOR,
    allow_indistinguishable_declarations_test: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """
    Decision-Relevant Incumbent-vs-Challenger Active Probing (`03_web_diagnosis.md` Q2.5, Closing P1-4c):
      1. Strictly restricts to current-condition candidates (`admitted_condition_digest == current_digest`).
      2. Anchors contest on `incumbent` vs a structurally different (`exec_key` or `xml` when testing
         declaration-only alternatives) competitively fitting challenger within
         `challenger_smape <= incumbent_smape + 0.03 + 0.35 * incumbent_smape`.
      3. Deterministically builds a species-balanced 12-action shortlist whenever `len(avail) > 12`.
      4. Ranks actions by separation surviving `{0.85, 1.0, 1.15}` within-hypothesis parameter uncertainty
         tubes (`gap = max(0, min_inc - max_chal, min_chal - max_inc)`) AND numerical error floor
         (`abs_err_floor + rel_err_floor * max(|y_inc|, |y_chal|) + 20 * jitter`).
      5. If NO legal action separates incumbent vs challenger above uncertainty + numerical error
         (e.g. Negative Control 2 indistinguishable declarations / boundary-rate confounding), triggers
         the predeclared ordinary fallback with `active_probe_status="indistinguishable_fallback"`.
      6. Commits `disputed_dependency`, `target_observable`, `time_window`, `incumbent_pred`, and
         `challenger_pred` BEFORE purchase!
    """
    purchased = {str(o["condition_id"]) for o in broker.observations}
    avail = [
        dict(a)
        for a in broker.action_menu
        if str(a["condition_id"]) not in purchased
    ]
    avail.sort(key=lambda a: (str(a["species"]), float(a["dose"]), str(a["condition_id"])))
    if not avail:
        return (
            broker.action_menu[0],
            {
                "policy": "v21_incumbent_challenger_active",
                "active_probe_status": "menu_exhausted_fallback",
                "separation_above_allowance": False,
                "predicted_sep": 0.0,
            },
            None,
        )

    shortlist = build_species_balanced_action_shortlist(avail, max_actions=shortlist_cap)
    pre_fallback = _pick_precommitted_probes(avail, k=1)[0]

    current_cands = [
        c
        for c in candidates
        if c.get("valid") and str(c.get("admitted_condition_digest", "")) == str(current_digest)
    ]
    current_cands.sort(key=lambda x: (float(x["score"]), str(x["candidate_id"])))

    inc = incumbent if (incumbent and incumbent.get("valid") and str(incumbent.get("admitted_condition_digest", "")) == str(current_digest)) else (
        current_cands[0] if current_cands else None
    )
    if inc is None or broker.budget.forward_sims + 36 > broker.budget.max_forward_sims:
        return (
            pre_fallback,
            {
                "policy": "v21_incumbent_challenger_active",
                "active_probe_status": "insufficient_candidates_or_budget_fallback",
                "separation_above_allowance": False,
                "predicted_sep": 0.0,
                "shortlist_size": len(shortlist),
                "full_avail_size": len(avail),
            },
            None,
        )

    inc_sm = float(inc["train_smape"])
    prio_set = {str(x): i for i, x in enumerate(preferred_challenger_ids)}

    competitive_challengers: list[dict[str, Any]] = []
    for cand in current_cands:
        if cand["candidate_id"] == inc["candidate_id"]:
            continue
        struct_diff = (cand["exec_key"] != inc["exec_key"]) or (
            allow_indistinguishable_declarations_test and cand["xml_sha256"] != inc["xml_sha256"]
        )
        if not struct_diff:
            continue
        if is_challenger_competitively_fitting(inc_sm, float(cand["train_smape"])):
            competitive_challengers.append(cand)

    competitive_challengers.sort(
        key=lambda c: (
            0 if c["candidate_id"] in prio_set else 1,
            prio_set.get(c["candidate_id"], 999),
            float(c["score"]),
            str(c["candidate_id"]),
        )
    )

    if not competitive_challengers:
        return (
            pre_fallback,
            {
                "policy": "v21_incumbent_challenger_active",
                "active_probe_status": "no_competitive_challenger_fallback",
                "separation_above_allowance": False,
                "predicted_sep": 0.0,
                "incumbent_id": inc["candidate_id"],
                "incumbent_smape": round(inc_sm, 6),
                "fit_tolerance_ceiling": round(inc_sm + V21_CHALLENGER_ABS_TOL + V21_CHALLENGER_REL_TOL * inc_sm, 6),
                "shortlist_size": len(shortlist),
                "full_avail_size": len(avail),
            },
            None,
        )

    chal = competitive_challengers[0]
    disputed_dep = _describe_disputed_dependency(inc, chal)

    base = broker.observations[0]
    fids = sorted(str(s) for s in base["floating_species"])
    sp_scales = {s: max(float(np.max(np.abs(base["conc"][s]))), 1e-4) for s in fids}
    base_jit = broker.jitter_by_cid.get("baseline", {})

    p_doc_base = libsbml.readSBMLFromString(broker.partial_xml)
    p_mod_base = p_doc_base.getModel() if p_doc_base is not None else None
    orig_param_ids = (
        {p_mod_base.getParameter(i).getId() for i in range(p_mod_base.getNumParameters())}
        if p_mod_base is not None
        else set()
    )

    def _infer_rate_pids(ent: dict[str, Any]) -> list[str]:
        explicit = [str(p) for p in (ent.get("added_pids") or []) if p]
        if explicit:
            return explicit
        c_doc = libsbml.readSBMLFromString(str(ent["xml"]))
        c_mod = c_doc.getModel() if c_doc is not None else None
        if c_mod is None:
            return []
        return [
            c_mod.getParameter(i).getId()
            for i in range(c_mod.getNumParameters())
            if c_mod.getParameter(i).getId() not in orig_param_ids
            and "km" not in c_mod.getParameter(i).getId().lower()
        ]

    def _build_ens(ent: dict[str, Any]) -> list[tuple[bool, str]] | None:
        """
        Builds a mixed-corner per-rate parameter-uncertainty ensemble (Closing Codex Pass 2 P0-12!):
          - For `1 <= k <= 4` added rate parameters: enumerates ALL `2^k` mixed `{0.85, 1.15}^k` corners
            (including `1.15/0.85` and `0.85/1.15` antagonistic production/sink equilibria!).
          - For `k > 4` added rate parameters: includes all `2*k` single-rate `{0.85, 1.15}` perturbations,
            uniform `0.85` & `1.15` corners, alternating mixed corners, AND species-sign antagonistic
            corners (`1.15` on positive net stoichiometry vs `0.85` on negative net stoichiometry and vice versa).
          - Fails closed (`returns None`) if ANY scaled XML fails to construct!
        """
        pids = _infer_rate_pids(ent)
        out_e: list[tuple[bool, str]] = [(True, str(ent["xml"]))]
        if not pids:
            return out_e
        lo_f = min(float(x) for x in V21_UNCERTAINTY_FACTORS)
        hi_f = max(float(x) for x in V21_UNCERTAINTY_FACTORS)
        k_n = len(pids)
        seen_assignments: set[tuple[float, ...]] = {tuple(1.0 for _ in pids)}
        corner_assignments: list[tuple[float, ...]] = []

        def _add_corner(vec: Sequence[float]) -> None:
            tup = tuple(round(float(v), 6) for v in vec)
            if tup not in seen_assignments:
                seen_assignments.add(tup)
                corner_assignments.append(tup)

        if k_n <= 4:
            for corner in itertools.product((lo_f, hi_f), repeat=k_n):
                _add_corner(corner)
        else:
            for i_p in range(k_n):
                for fac in (lo_f, hi_f):
                    v_1 = [1.0] * k_n
                    v_1[i_p] = fac
                    _add_corner(v_1)
            _add_corner([lo_f] * k_n)
            _add_corner([hi_f] * k_n)
            _add_corner([lo_f if idx_p % 2 == 0 else hi_f for idx_p in range(k_n)])
            _add_corner([hi_f if idx_p % 2 == 0 else lo_f for idx_p in range(k_n)])

            # Species-sign antagonistic corners (`+1.15` on producers, `0.85` on consumers, and vice versa)
            pid_to_pos = {pid: idx_p for idx_p, pid in enumerate(pids)}
            sp_signs: dict[str, dict[int, int]] = {}
            for r in (ent.get("rxns") or []):
                p_fwd = r.get("param_id")
                p_rev = r.get("rev_param_id")
                net_sp: dict[str, int] = {}
                for it in (r.get("products") or []):
                    sp_nm = str(it[0]) if isinstance(it, (list, tuple)) else str(it)
                    mult = int(it[1]) if isinstance(it, (list, tuple)) and len(it) > 1 else 1
                    net_sp[sp_nm] = net_sp.get(sp_nm, 0) + mult
                for it in (r.get("reactants") or []):
                    sp_nm = str(it[0]) if isinstance(it, (list, tuple)) else str(it)
                    mult = int(it[1]) if isinstance(it, (list, tuple)) and len(it) > 1 else 1
                    net_sp[sp_nm] = net_sp.get(sp_nm, 0) - mult
                for sp_nm, sgn in net_sp.items():
                    if sgn == 0:
                        continue
                    if p_fwd in pid_to_pos:
                        sp_signs.setdefault(sp_nm, {})[pid_to_pos[p_fwd]] = 1 if sgn > 0 else -1
                    if p_rev in pid_to_pos:
                        sp_signs.setdefault(sp_nm, {})[pid_to_pos[p_rev]] = -1 if sgn > 0 else 1
            for sp_nm in sorted(sp_signs.keys())[:4]:
                smap = sp_signs[sp_nm]
                if len(set(smap.values())) >= 2:
                    _add_corner([hi_f if smap.get(i_p, 0) > 0 else (lo_f if smap.get(i_p, 0) < 0 else 1.0) for i_p in range(k_n)])
                    _add_corner([lo_f if smap.get(i_p, 0) > 0 else (hi_f if smap.get(i_p, 0) < 0 else 1.0) for i_p in range(k_n)])

        for tup in corner_assignments:
            p_map = {pid: fac for pid, fac in zip(pids, tup) if abs(fac - 1.0) >= 1e-9}
            sx = _scale_xml_rates_per_param(str(ent["xml"]), p_map)
            if sx is None:
                return None
            out_e.append((False, sx))
        return out_e

    inc_ens = _build_ens(inc)
    chal_ens = _build_ens(chal)
    if inc_ens is None or chal_ens is None:
        return (
            pre_fallback,
            {
                "policy": "v21_incumbent_challenger_active",
                "active_probe_status": "indistinguishable_fallback",
                "separation_above_allowance": False,
                "predicted_sep": 0.0,
                "reason": "ensemble_construction_failed_closed",
                "incumbent_id": inc["candidate_id"],
                "challenger_id": chal["candidate_id"],
                "shortlist_size": len(shortlist),
                "full_avail_size": len(avail),
            },
            None,
        )

    best_act: dict[str, Any] | None = None
    best_margin_ratio = -1.0
    best_surv_sep = 0.0
    best_floor_at_peak = 0.0
    best_obs_sp = fids[0]
    best_win: list[float] = [float(base["time"][0]), float(base["time"][-1])]
    best_nom_sims: tuple[dict[str, Any], dict[str, Any]] | None = None
    complete_ensemble_actions = 0
    sims_per_act = len(inc_ens) + len(chal_ens)
    sim_ceiling = max(36, broker.budget.max_forward_sims - V21_RESERVE_FORWARD_SIMS)

    for act in shortlist:
        if broker.budget.exhausted():
            break
        if broker.budget.forward_sims > 0 and (broker.budget.forward_sims + sims_per_act > sim_ceiling):
            break
        inc_traces: dict[str, list[np.ndarray]] = {s: [] for s in fids}
        chal_traces: dict[str, list[np.ndarray]] = {s: [] for s in fids}
        nom_inc_sim: dict[str, Any] | None = None
        nom_chal_sim: dict[str, Any] | None = None
        sim_grid: np.ndarray | None = None
        ens_failed_closed = False

        for is_nom, xml_v in inc_ens:
            sim = broker.simulate_candidate(xml_v, overrides=act["overrides"], max_points=31)
            if sim is None:
                # FAIL CLOSED: NEVER drop a failed ensemble member to artificially shrink uncertainty tubes!
                ens_failed_closed = True
                break
            sim_grid = sim["time"]
            if is_nom:
                nom_inc_sim = sim
            for s in fids:
                arr_s = np.asarray(sim["conc"][s], dtype=np.float64)
                if not np.all(np.isfinite(arr_s)):
                    ens_failed_closed = True
                    break
                inc_traces[s].append(arr_s)
            if ens_failed_closed:
                break

        if ens_failed_closed:
            continue

        for is_nom, xml_v in chal_ens:
            sim = broker.simulate_candidate(xml_v, overrides=act["overrides"], max_points=31)
            if sim is None:
                ens_failed_closed = True
                break
            if sim_grid is None:
                sim_grid = sim["time"]
            if is_nom:
                nom_chal_sim = sim
            for s in fids:
                arr_s = np.asarray(sim["conc"][s], dtype=np.float64)
                if not np.all(np.isfinite(arr_s)):
                    ens_failed_closed = True
                    break
                chal_traces[s].append(arr_s)
            if ens_failed_closed:
                break

        if ens_failed_closed or nom_inc_sim is None or nom_chal_sim is None or sim_grid is None:
            continue

        complete_ensemble_actions += 1

        # Evaluate separation surviving within-hypothesis `{0.85, 1.0, 1.15}` uncertainty tube AND error floor!
        for s in fids:
            if not inc_traces[s] or not chal_traces[s]:
                continue
            lengths = {a.shape[0] for a in inc_traces[s] + chal_traces[s]}
            if len(lengths) != 1:
                continue
            inc_mat = np.vstack(inc_traces[s])   # [n_ens_i, T]
            chal_mat = np.vstack(chal_traces[s]) # [n_ens_c, T]
            inc_lo = np.min(inc_mat, axis=0)
            inc_hi = np.max(inc_mat, axis=0)
            chal_lo = np.min(chal_mat, axis=0)
            chal_hi = np.max(chal_mat, axis=0)

            # Disjoint tube separation: strictly 0.0 whenever parameter-uncertainty tubes overlap!
            tube_gap = np.maximum(0.0, np.maximum(inc_lo - chal_hi, chal_lo - inc_hi))

            nom_i = np.asarray(nom_inc_sim["conc"][s], dtype=np.float64)
            nom_c = np.asarray(nom_chal_sim["conc"][s], dtype=np.float64)
            jit_s = float(base_jit.get(s, 0.0)) if np.isfinite(float(base_jit.get(s, 0.0))) else 0.0
            err_floor = (
                float(abs_err_floor)
                + float(rel_err_floor) * np.maximum(np.maximum(np.abs(nom_i), np.abs(nom_c)), sp_scales[s] * 0.1)
                + 20.0 * max(0.0, jit_s)
            )

            # Partition timecourse into 3 contiguous windows (early, mid, late) and pick strongest window
            n_t = len(sim_grid)
            cuts = [(0, max(2, n_t // 3)), (n_t // 3, max(n_t // 3 + 2, (2 * n_t) // 3)), ((2 * n_t) // 3, n_t)]
            for w0, w1 in cuts:
                w1_c = min(n_t, max(w0 + 1, w1))
                if w0 >= w1_c or not sim_grid[w0] < sim_grid[w1_c - 1]:
                    continue
                win_gap = float(np.mean(tube_gap[w0:w1_c]))
                win_floor = float(np.mean(err_floor[w0:w1_c]))
                if win_gap > win_floor:
                    ratio = win_gap / max(win_floor, 1e-12)
                    if ratio > best_margin_ratio:
                        best_margin_ratio = ratio
                        best_surv_sep = win_gap
                        best_floor_at_peak = win_floor
                        best_act = act
                        best_obs_sp = s
                        best_win = [float(sim_grid[w0]), float(sim_grid[w1_c - 1])]
                        best_nom_sims = (nom_inc_sim, nom_chal_sim)

    if best_act is None or best_nom_sims is None or best_margin_ratio <= 1.0:
        return (
            pre_fallback,
            {
                "policy": "v21_incumbent_challenger_active",
                "active_probe_status": "indistinguishable_fallback",
                "separation_above_allowance": False,
                "predicted_sep": 0.0,
                "incumbent_ensemble_size": len(inc_ens),
                "challenger_ensemble_size": len(chal_ens),
                "complete_ensemble_actions": complete_ensemble_actions,
                "abs_err_floor": abs_err_floor,
                "rel_err_floor": rel_err_floor,
                "incumbent_id": inc["candidate_id"],
                "challenger_id": chal["candidate_id"],
                "disputed_dependency": disputed_dep,
                "shortlist_size": len(shortlist),
                "full_avail_size": len(avail),
            },
            None,
        )

    sim_inc, sim_chal = best_nom_sims
    t_arr = sim_inc["time"]
    mask_w = (t_arr >= best_win[0]) & (t_arr <= best_win[1])

    c_inc_sp = np.asarray(sim_inc["conc"][best_obs_sp], dtype=np.float64)
    c_chal_sp = np.asarray(sim_chal["conc"][best_obs_sp], dtype=np.float64)
    inc_xml_sha = str(inc.get("xml_sha256") or hashlib.sha256(str(inc["xml"]).encode("utf-8")).hexdigest())
    chal_xml_sha = str(chal.get("xml_sha256") or hashlib.sha256(str(chal["xml"]).encode("utf-8")).hexdigest())
    inc_pred = {
        "candidate_id": inc["candidate_id"],
        "exec_hash": inc["exec_hash"],
        "xml_sha256": inc_xml_sha,
        "predicted_trace_sha256": hashlib.sha256(np.round(c_inc_sp, 10).tobytes()).hexdigest(),
        "target_observable": best_obs_sp,
        "window_mean": round(float(np.mean(c_inc_sp[mask_w])), 6),
        "start_mid_end": [
            round(float(c_inc_sp[0]), 6),
            round(float(c_inc_sp[len(c_inc_sp) // 2]), 6),
            round(float(c_inc_sp[-1]), 6),
        ],
    }
    chal_pred = {
        "candidate_id": chal["candidate_id"],
        "exec_hash": chal["exec_hash"],
        "xml_sha256": chal_xml_sha,
        "predicted_trace_sha256": hashlib.sha256(np.round(c_chal_sp, 10).tobytes()).hexdigest(),
        "target_observable": best_obs_sp,
        "window_mean": round(float(np.mean(c_chal_sp[mask_w])), 6),
        "start_mid_end": [
            round(float(c_chal_sp[0]), 6),
            round(float(c_chal_sp[len(c_chal_sp) // 2]), 6),
            round(float(c_chal_sp[-1]), 6),
        ],
    }

    prospective_note = {
        "policy": "v21_incumbent_challenger_active",
        "active_probe_status": "discriminating_probe_selected",
        "separation_above_allowance": True,
        "action": best_act["condition_id"],
        "incumbent_exec_key": inc["exec_hash"],
        "challenger_exec_key": chal["exec_hash"],
        "pre_probe_condition_digest": current_digest,
        "target_window": best_win,
        "predicted_separation": best_surv_sep,
        "predicted_sep": best_surv_sep,
        "allowance": best_floor_at_peak,
        "separation_to_floor_ratio": round(best_margin_ratio, 4),
        "incumbent_ensemble_size": len(inc_ens),
        "challenger_ensemble_size": len(chal_ens),
        "shortlist_size": len(shortlist),
        "full_avail_size": len(avail),
        "implicated_pair_ids": [inc["candidate_id"], chal["candidate_id"]],
        "implicated_pair_exec_hashes": [inc["exec_hash"], chal["exec_hash"]],
        "implicated_pair_xml_sha256s": [inc_xml_sha, chal_xml_sha],
        "disputed_dependency": disputed_dep,
        "target_observable": best_obs_sp,
        "time_window": best_win,
        "incumbent_pred": inc_pred,
        "challenger_pred": chal_pred,
    }
    pair_ctx = {
        "incumbent": inc,
        "challenger": chal,
        "nominal_sims": best_nom_sims,
        "target_observable": best_obs_sp,
        "time_window": best_win,
    }
    return best_act, prospective_note, pair_ctx


def _active_number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _active_window(window: Any) -> bool:
    return (isinstance(window, (list, tuple)) and len(window) == 2
            and all(_active_number(t) for t in window) and window[0] < window[1])


def _favored_by_smape(errors: dict[str, float]) -> str:
    gap = errors["incumbent"] - errors["challenger"]
    if abs(gap) <= V21_ACTIVE_COMPARISON_TIE_TOL:
        return "tie"
    return "challenger" if gap > 0 else "incumbent"


def _valid_probe_commitment(note: dict[str, Any], condition_id: str | None) -> bool:
    roles = ("incumbent", "challenger")
    keys = [note.get(f"{role}_exec_key") for role in roles]
    if (note.get("active_probe_status") != "discriminating_probe_selected"
            or not isinstance(condition_id, str) or not condition_id or note.get("action") != condition_id
            or not isinstance(note.get("target_observable"), str) or not note["target_observable"].strip()
            or not _active_window(note.get("target_window")) or note.get("time_window") != note["target_window"]
            or not note.get("disputed_dependency") or note.get("separation_above_allowance") is not True
            or not _active_number(note.get("predicted_separation")) or not _active_number(note.get("allowance"))
            or not note["predicted_separation"] > note["allowance"] >= 0
            or note.get("predicted_sep") != note["predicted_separation"]
            or keys[0] == keys[1] or note.get("implicated_pair_exec_hashes") != keys):
        return False
    for role, key in zip(roles, keys):
        prediction = note.get(f"{role}_pred")
        if (not isinstance(key, str) or not key.strip() or not isinstance(prediction, dict)
                or prediction.get("exec_hash") != key or prediction.get("target_observable") != note["target_observable"]
                or not isinstance(prediction.get("predicted_trace_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", prediction["predicted_trace_sha256"])):
            return False
    return True


def _probe_refit_receipts(
    entries: tuple[dict[str, Any] | None, dict[str, Any] | None] | None,
    current_digest: str | None,
) -> dict[str, dict[str, Any]]:
    refits = {}
    for role, entry in zip(("incumbent", "challenger"), entries or (None, None)):
        entry = entry or {}
        key = entry.get("exec_hash")
        digest = entry.get("admitted_condition_digest")
        ok = bool(entry.get("valid") is True and current_digest and digest == current_digest
                  and isinstance(key, str) and key.strip())
        refits[role] = {"refit_ok": ok, "post_refit_exec_key": key if ok else None,
                        "admitted_condition_digest": digest}
    return refits


def score_v21_committed_probe_predictions(
    new_obs: dict[str, Any] | None,
    prospective_note: dict[str, Any],
    pair_ctx: dict[str, Any] | None,
    *,
    post_refit_pair_entries: tuple[dict[str, Any] | None, dict[str, Any] | None] | None,
    current_digest: str | None,
    vetoed_challenger_pairs: set[tuple[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Score each pre-purchase trajectory on its committed target and on the whole trace."""
    if new_obs is None or pair_ctx is None or not _valid_probe_commitment(prospective_note, new_obs.get("condition_id")):
        return None
    target = prospective_note["target_observable"]
    window = prospective_note["target_window"]
    roles = ("incumbent", "challenger")
    if (target != pair_ctx.get("target_observable") or window != pair_ctx.get("time_window")
            or any(prospective_note[f"{role}_exec_key"] != pair_ctx[role].get("exec_hash")
                   or prospective_note.get("pre_probe_condition_digest") != pair_ctx[role].get("admitted_condition_digest")
                   for role in roles)):
        return None

    target_errors, whole_errors = {}, {}
    for role, sim in zip(roles, pair_ctx["nominal_sims"]):
        grid = np.asarray(sim["time"])
        mask = (grid >= window[0]) & (grid <= window[1])
        observations = {s: np.interp(grid, new_obs["time"], new_obs["conc"][s])
                        for s in new_obs["floating_species"]}
        if (target not in observations or not np.any(mask)
                or any(s not in sim["conc"] or np.shape(sim["conc"][s]) != grid.shape
                       or not np.all(np.isfinite(sim["conc"][s])) or not np.all(np.isfinite(y))
                       for s, y in observations.items())):
            return None
        trace = np.asarray(sim["conc"][target], dtype=np.float64)
        trace_digest = hashlib.sha256(np.round(trace, 10).tobytes()).hexdigest()
        if trace_digest != prospective_note[f"{role}_pred"]["predicted_trace_sha256"]:
            return None
        whole_errors[role] = compute_trajectory_smape(observations, sim["conc"])
        target_errors[role] = compute_trajectory_smape(
            {target: observations[target][mask]}, {target: trace[mask]},
        )

    favored = _favored_by_smape(target_errors)
    whole_favored = _favored_by_smape(whole_errors)
    refits = _probe_refit_receipts(post_refit_pair_entries, current_digest)
    error = {
        "applicable": True,
        "active_comparison_governing_metric": V21_ACTIVE_COMPARISON_GOVERNING_METRIC,
        V21_ACTIVE_COMPARISON_GOVERNING_METRIC: target_errors,
        "whole_trajectory_smape": whole_errors,
        "window_vs_whole_discordant": {favored, whole_favored} == {"incumbent", "challenger"},
        "favored_hypothesis": favored,
        "target_observable": target,
        "target_window": window,
    }
    for role in roles:
        error[f"contested_{role}_id"] = pair_ctx[role].get("candidate_id")
        error[f"contested_{role}_exec_hash"] = pair_ctx[role]["exec_hash"]
        error[f"post_refit_{role}_exec_hash"] = refits[role]["post_refit_exec_key"]
        error[f"{role}_err"] = target_errors[role]
        error[f"target_window_{role}_err"] = target_errors[role]

    # A prediction loss still vetoes its original committed pair even if a refit failed.
    if vetoed_challenger_pairs is not None:
        vetoed_challenger_pairs.update(_prospective_veto_pairs(error))
    if not all(refit["refit_ok"] for refit in refits.values()):
        return None
    return error


def _active_outcome_kind(prospective: dict[str, Any], realized: dict[str, Any]) -> str:
    """Derive credit from the committed probe, both current refits and the tournament winner."""
    if prospective.get("separation_above_allowance") is False:
        return "inconclusive_fallback"
    if not _valid_probe_commitment(prospective, realized.get("condition_id")):
        return "inconclusive_invalid_commitment"
    current_digest = realized.get("current_condition_digest")
    refits = realized.get("refits")
    roles = ("incumbent", "challenger")
    if (not current_digest or not prospective.get("pre_probe_condition_digest")
            or current_digest == prospective["pre_probe_condition_digest"] or not isinstance(refits, dict)):
        return "inconclusive_refit_failed"
    for role in roles:
        refit = refits.get(role)
        if (not isinstance(refit, dict) or refit.get("refit_ok") is not True
                or realized.get(f"{role}_refit_valid") is not True
                or refit.get("admitted_condition_digest") != current_digest
                or not isinstance(refit.get("post_refit_exec_key"), str) or not refit["post_refit_exec_key"].strip()):
            return "inconclusive_refit_failed"
    error = realized.get("prospective_prediction_error")
    if (not isinstance(error, dict) or realized.get("applicable") is not True or error.get("applicable") is not True
            or error.get("active_comparison_governing_metric") != V21_ACTIVE_COMPARISON_GOVERNING_METRIC
            or error.get("target_observable") != prospective["target_observable"]
            or error.get("target_window") != prospective["target_window"]
            or any(error.get(f"contested_{role}_exec_hash") != prospective[f"{role}_exec_key"]
                   or error.get(f"post_refit_{role}_exec_hash") != refits[role]["post_refit_exec_key"] for role in roles)):
        return "inconclusive_invalid_comparison"
    window = error.get(V21_ACTIVE_COMPARISON_GOVERNING_METRIC)
    whole = error.get("whole_trajectory_smape")
    if not all(isinstance(metric, dict) and all(_active_number(metric.get(r)) and 0 <= metric[r] <= 1 for r in roles)
               for metric in (window, whole)):
        return "inconclusive_invalid_comparison"
    favored = _favored_by_smape(window)
    discordant = {favored, _favored_by_smape(whole)} == set(roles)
    if favored == "tie":
        return "inconclusive_tie"
    if (error.get("favored_hypothesis") != favored or error.get("window_vs_whole_discordant") is not discordant
            or any(error.get(f"{role}_err") != window[role] or error.get(f"target_window_{role}_err") != window[role]
                   for role in roles)):
        return "inconclusive_invalid_comparison"
    if (realized.get("pre_probe_incumbent_exec_key") != prospective["incumbent_exec_key"]
            or refits["incumbent"]["post_refit_exec_key"] == refits["challenger"]["post_refit_exec_key"]
            or realized.get("post_probe_winner_exec_key") != refits[favored]["post_refit_exec_key"]
            or realized.get("probe_flipped_pair_decision") is not (favored == "challenger")):
        return "inconclusive_tournament_mismatch"
    return "qualified_challenger_flip" if favored == "challenger" else "qualified_incumbent_confirmation"


def evaluate_v21_prospective_probe_after_refit(
    new_obs: dict[str, Any] | None,
    prospective_note: dict[str, Any],
    pair_ctx: dict[str, Any] | None,
    *,
    pre_refit_incumbent_exec_hash: str | None,
    post_refit_incumbent_exec_hash: str | None,
    post_refit_pair_entries: tuple[dict[str, Any] | None, dict[str, Any] | None] | None = None,
    arm: str = "Hegel_v2_Full",
    current_digest: str | None = None,
    vetoed_challenger_pairs: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Resolve the pair only when the governing comparison and tournament agree."""
    error = score_v21_committed_probe_predictions(
        new_obs, prospective_note, pair_ctx,
        post_refit_pair_entries=post_refit_pair_entries, current_digest=current_digest,
        vetoed_challenger_pairs=vetoed_challenger_pairs,
    )
    refits = _probe_refit_receipts(post_refit_pair_entries, current_digest)
    pair_flipped = False
    if (error is not None and pre_refit_incumbent_exec_hash == error["contested_incumbent_exec_hash"]
            and post_refit_incumbent_exec_hash == error["post_refit_challenger_exec_hash"]):
        inc, chal = post_refit_pair_entries
        pair_flipped = evaluate_challenger_earns_replacement(
            inc, chal, arm=arm, current_digest=current_digest, prospective_probe_check=error,
            vetoed_challenger_pairs=vetoed_challenger_pairs,
        )["challenger_displaced_incumbent"]

    realized = {
        "applicable": error is not None,
        "condition_id": new_obs["condition_id"] if new_obs else None,
        "active_probe_status": prospective_note.get("active_probe_status", "fallback"),
        "prospective_prediction_error": error,
        "current_condition_digest": current_digest,
        "refits": refits,
        "incumbent_refit_valid": refits["incumbent"]["refit_ok"],
        "challenger_refit_valid": refits["challenger"]["refit_ok"],
        "pre_probe_incumbent_exec_key": pre_refit_incumbent_exec_hash,
        "post_probe_winner_exec_key": post_refit_incumbent_exec_hash,
        "probe_flipped_pair_decision": pair_flipped,
        "any_incumbent_hash_changed_after_refit": pre_refit_incumbent_exec_hash != post_refit_incumbent_exec_hash,
        "structural_decision_changed_after_refit": pair_flipped,
    }
    outcome = _active_outcome_kind(prospective_note, realized)
    realized["active_outcome_kind"] = outcome
    realized["active_discrimination_qualified"] = outcome in ("qualified_challenger_flip", "qualified_incumbent_confirmation")
    return realized


# Alias for Pillar-2 synthetic admission parity (`0` policy duplication!)
select_v21_incumbent_challenger_probe = select_v21_incumbent_challenger_active_probe


# ---------------------------------------------------------------------------
# 6. Sharpened T- Witness Attribution & Minimality Verification (Closing P1-4b)
# ---------------------------------------------------------------------------

def _extract_named_witnesses_from_cert(hard_tminus: dict[str, Any]) -> list[dict[str, Any]]:
    """Extracts canonical named witnesses from a refuted candidate's hard T- certificate."""
    if hard_tminus.get("refuted") is not True:
        return []
    out: list[dict[str, Any]] = []
    c_cons = hard_tminus.get("cons_cert") or {}
    c_caus = hard_tminus.get("causal_cert") or {}

    for v in c_cons.get("violated_invariants", []):
        sup = [str(s) for s in v.get("support_species", [])]
        rw = [str(w) for w in v.get("rational_weights", [])]
        w_key = f"cons|{v.get('witness_condition_id', '')}|{v.get('kind')}|{','.join(sup)}|{','.join(rw)}"
        out.append({
            "witness_key": w_key,
            "witness_type": str(v.get("kind", "conservation_violation")),
            "support_species": sup,
            "rational_weights": rw,
            "condition_id": str(v.get("witness_condition_id", "")),
            "signed_delta": round(float(v.get("signed_delta", 0.0)), 6),
            "repair_requirement": str(v.get("vetoed_family_rule", "")),
        })
    for mp in c_caus.get("missing_causal_paths", []):
        u = str(mp.get("perturbed_source", ""))
        tgt = str(mp.get("affected_target", ""))
        w_key = f"causal|{mp.get('condition_id', '')}|{u}->{tgt}"
        out.append({
            "witness_key": w_key,
            "witness_type": "missing_causal_path",
            "perturbed_source": u,
            "affected_target": tgt,
            "condition_id": str(mp.get("condition_id", "")),
            "max_abs_shift": round(float(mp.get("max_abs_shift", 0.0)), 6),
            "repair_requirement": str(mp.get("vetoed_family_rule", "")),
        })
    if hard_tminus.get("flux_cone_refuted"):
        c_cone = hard_tminus.get("flux_cone_cert") or {}
        window = c_cone.get("worst_window") or {}
        t_start, t_end = window.get("t_start"), window.get("t_end")
        species = window.get("support_species")
        condition = window.get("condition_id")
        if not (window.get("violated") is True and condition and species
                and t_start is not None and t_end is not None and t_start < t_end):
            return out
        out.append({
            "witness_key": f"flux_cone|{condition}|{t_start}|{t_end}|{','.join(species)}",
            "witness_type": "flux_cone_infeasibility",
            "condition_id": condition, "t_start": t_start, "t_end": t_end, "support_species": species,
            "max_rel_residual": round(float(c_cone.get("max_rel_residual", c_cone.get("subspace_rel_residual", 1.0))), 6),
            "repair_requirement": "add_reverse_or_reversible_flux_direction",
        })
    return out


def _flux_witness_resolution(named_witness: dict[str, Any], child_hard_tminus: dict[str, Any]) -> bool | None:
    """None means the exact parent measurement has no evaluated child window."""
    cone = child_hard_tminus.get("flux_cone_cert") or {}
    if cone.get("status") not in ("pass", "ok", "violated"):
        return None
    start, end = named_witness.get("t_start"), named_witness.get("t_end")
    if (not named_witness.get("condition_id") or not named_witness.get("support_species")
            or not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or not start < end):
        return None
    for window in cone.get("window_evaluations", []):
        if all(window.get(field) == named_witness[field] for field in ("condition_id", "t_start", "t_end", "support_species")):
            if window.get("tested") is True and window.get("violated") is False and window.get("status") == "pass":
                return True
            if window.get("tested") is True and window.get("violated") is True:
                return False
    return None


def _witness_resolved_by_child(
    named_witness: dict[str, Any],
    child_hard_tminus: dict[str, Any],
    *,
    child_xml: str | None = None,
) -> bool:
    """
    Verifies post-refit that the SPECIFIC named witness on the parent is mathematically resolved
    on the compiled `child_xml` & `child_hard_tminus` (Closing Codex P0-11!):
      - Conservation witness: directly tests the parent's EXACT rational vector `c_exact` against
        `child_xml`'s exact stoichiometry matrix (`c_exact^T S_child_exact != 0`), NEVER relying on
        basis-string equality (which can change when an unrelated conservation subspace splits!).
      - Causal witness `(u, v)`: directly tests `nx.has_path(G_child, u, v)` in `child_xml`'s live
        dependency graph AND absence of `(u, v)` from `child_hard_tminus["causal_cert"]`.
      - Flux-cone witness: verifies the same condition, time interval and species vector.
    """
    wtype = str(named_witness.get("witness_type", ""))
    if wtype == "flux_cone_infeasibility":
        return _flux_witness_resolution(named_witness, child_hard_tminus) is True

    if wtype == "missing_causal_path":
        u = str(named_witness.get("perturbed_source", ""))
        v = str(named_witness.get("affected_target", ""))
        for mp in (child_hard_tminus.get("causal_cert") or {}).get("missing_causal_paths", []):
            if str(mp.get("perturbed_source", "")) == u and str(mp.get("affected_target", "")) == v:
                return False
        if child_xml:
            G_child = parse_sbml_structure(child_xml)["dependency_graph"]
            if u not in G_child or v not in G_child or not nx.has_path(G_child, u, v):
                return False
        return True

    # Conservation invariant (`zero_row_isolation` or `multi_species_conservation`):
    # MUST break `c_exact^T S_child_exact == 0` on `child_xml` AND not remain in violated_invariants!
    sup_list = [str(s) for s in named_witness.get("support_species", [])]
    rw_list = [str(w) for w in named_witness.get("rational_weights", [])]
    if not sup_list:
        return False

    if child_xml:
        c_info = parse_sbml_structure(child_xml)
        f_list = c_info["pure_reaction_species"]
        f_idx = {sp: idx for idx, sp in enumerate(f_list)}
        S_exact = c_info["stoichiometry_exact"]
        n_rxns_c = c_info["num_reactions"]
        if n_rxns_c == 0:
            return False
        if len(rw_list) == len(sup_list):
            c_vec_q = {
                f_idx[sp]: Fraction(rw)
                for sp, rw in zip(sup_list, rw_list)
                if sp in f_idx
            }
        else:
            c_vec_q = {f_idx[sp]: Fraction(1) for sp in sup_list if sp in f_idx}
        if not c_vec_q:
            return False
        breaks_exact_invariant = any(
            sum((w_q * S_exact[row_i][col_j] for row_i, w_q in c_vec_q.items()), Fraction(0)) != 0
            for col_j in range(n_rxns_c)
        )
        if not breaks_exact_invariant:
            return False

    sup_tup = tuple(sup_list)
    rw_tup = tuple(rw_list)
    for viol in (child_hard_tminus.get("cons_cert") or {}).get("violated_invariants", []):
        if tuple(str(x) for x in viol.get("support_species", [])) == sup_tup and (
            not rw_tup or tuple(str(x) for x in viol.get("rational_weights", [])) == rw_tup
        ):
            return False
    return True


verify_specific_witness_resolved_post_refit = _witness_resolved_by_child


def _predeclared_llm_repair(
    proposal: Any, archive: V21CurrentConditionArchive,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Bind only an explicitly named current refuted parent and its own witness before fitting."""
    if not isinstance(proposal, dict):
        return None
    parent_id = proposal.get("parent_candidate_id", proposal.get("parent_cid"))
    witness_id = proposal.get("witness_id")
    if not isinstance(parent_id, str) or not parent_id or not isinstance(witness_id, str) or not witness_id:
        return None
    parent = archive.get_by_cid_current(parent_id)
    if parent is None or parent["candidate_id"] != parent_id:
        return None
    for witness in _extract_named_witnesses_from_cert(parent.get("hard_tminus") or {}):
        if witness["witness_key"] == witness_id:
            return parent, witness
    return None


def _edit_cards_sha256(cards: list[dict]) -> str:
    payload = json.dumps(cards, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _prefit_edit_commitment(reactions: Sequence[dict[str, Any]]) -> tuple[list[dict], str]:
    cards = [serialize_v21_reaction_for_prompt(r) for r in reactions]
    return cards, _edit_cards_sha256(cards)


def build_sharpened_witness_repair_receipt(
    broker: Any,
    *,
    slot: int,
    origin: str,
    parent_entry: dict[str, Any],
    child_entry: dict[str, Any],
    named_witness: dict[str, Any],
    proposed_edit_before_fit: Sequence[dict[str, Any]],
    predeclared_parent_cid: str,
    predeclared_witness_id: str,
    prefit_commitment: tuple[list[dict], str] | None = None,
    check_minimality: bool = True,
) -> dict[str, Any] | None:
    """
    Builds a sharpened P1-4b / P0-11 `witness_repair_receipt`:
      - Verifies `specific_constraint_resolved_post_refit` via exact rational `c_exact^T S_child_exact != 0`
        or direct `nx.has_path(G_child, u, v)` on `child_entry["xml"]`.
      - Binds both pre-fit proposed edit (`proposed_edit_prefit_sha256`) and post-fit compiled XML
        (`parent_xml_sha256`, `child_xml_sha256`).
      - Refits EVERY proper subedit on `broker.observations` inside `verify_witness_repair_minimality`!
    """
    comp = _load_v21_compiler()
    child_xml = str(child_entry["xml"])
    child_ht = child_entry.get("hard_tminus") or certify_v21_hard_tminus_on_broker(broker, child_xml)
    resolved = verify_specific_witness_resolved_post_refit(named_witness, child_ht, child_xml=child_xml)
    if not resolved:
        return None

    parent_rks = {comp.make_v21_reaction_exec_key(r) for r in parent_entry["rxns"]}
    child_rks = {comp.make_v21_reaction_exec_key(r) for r in child_entry["rxns"]}
    prop_ser, prop_prefit_sha = prefit_commitment or _prefit_edit_commitment(proposed_edit_before_fit)
    proposed_rks = {comp.make_v21_reaction_exec_key(r) for r in prop_ser}
    parent_bound = bool(
        predeclared_parent_cid and predeclared_parent_cid == parent_entry["candidate_id"]
        and predeclared_witness_id and predeclared_witness_id == named_witness.get("witness_key")
        and named_witness in _extract_named_witnesses_from_cert(parent_entry.get("hard_tminus") or {})
    )
    added_indices = [
        idx for idx, r in enumerate(child_entry["rxns"])
        if comp.make_v21_reaction_exec_key(r) not in parent_rks
    ]
    parent_preserved = bool(parent_rks < child_rks and 1 <= len(added_indices) <= 5)
    committed_additions = bool(child_rks - parent_rks <= proposed_rks)

    min_info: dict[str, Any] = {
        "is_minimal": False,
        "exhaustive_minimality_proven": False,
        "minimality_inconclusive": False,
        "proper_subedits_tested": 0,
        "minimal_counterexample_subedit": None,
        "minimality_scope": "not_checked",
    }
    if check_minimality and parent_preserved and parent_bound and committed_additions and not broker.budget.exhausted():
        p_info_loc = parse_sbml_structure(broker.partial_xml)
        base_obs_loc = broker.observations[0] if broker.observations else {"amount": {}, "conc": {}}
        F_obs_loc = sorted(
            s for s in p_info_loc["pure_reaction_species"]
            if s in base_obs_loc.get("amount", {}) and s in base_obs_loc.get("conc", {})
        )
        bound_loc = sorted(str(s) for s in p_info_loc["boundary_species"])
        allowed_loc = sorted(set(F_obs_loc) | set(bound_loc))
        meds_loc = _compute_all_species_medians(allowed_loc, broker.observations, broker.partial_xml)
        rpm_loc = p_info_loc["rpm_set"]
        subedit_failures = {"count": 0}

        def _resolution(ht: dict[str, Any], xml: str) -> bool | None:
            if named_witness.get("witness_type") == "flux_cone_infeasibility":
                return _flux_witness_resolution(named_witness, ht)
            return verify_specific_witness_resolved_post_refit(named_witness, ht, child_xml=xml)

        def _subedit_resolves(trial_rxns: Sequence[dict[str, Any]]) -> bool | None:
            if not trial_rxns:
                ht_p = certify_v21_hard_tminus_on_broker(broker, broker.partial_xml)
                return _resolution(ht_p, broker.partial_xml)
            if list(trial_rxns) == list(child_entry["rxns"]):
                return verify_specific_witness_resolved_post_refit(
                    named_witness, child_ht, child_xml=child_xml
                )
            if broker.budget.exhausted():
                subedit_failures["count"] += 1
                return None
            sim_failed_this_subedit = {"failed": False}

            def _guarded_sim_fn(xml_s: str, overrides: dict[str, float] | None = None, max_points: int = 51) -> Any:
                out_s = broker.simulate_candidate(xml_s, overrides=overrides, max_points=max_points)
                if out_s is None:
                    sim_failed_this_subedit["failed"] = True
                return out_s

            try:
                sub_fit = comp.fit_v21_reaction_bundle(
                    broker,
                    [dict(r) for r in trial_rxns],
                    broker.observations,
                    F_obs_loc,
                    allowed_loc,
                    bound_loc,
                    meds_loc,
                    rpm_loc,
                    sedml=broker.sedml,
                    simulate_fn=_guarded_sim_fn,
                    charge_support_fn=broker.budget.charge_support_eval,
                    hard_tminus_check=False,
                    polish=False,
                )
                if sim_failed_this_subedit["failed"] or broker.budget.exhausted():
                    subedit_failures["count"] += 1
                    return None
                txml = sub_fit.get("xml") or sub_fit.get("sbml_xml")
                is_sub_valid = bool(sub_fit.get("valid", sub_fit.get("ok", False)))
                if not is_sub_valid or not txml:
                    fail_reason = str(sub_fit.get("reason", ""))
                    # Genuine NNLS collapse to all-zero weights evaluates identically to empty `partial_xml`
                    if not parent_rks and fail_reason in ("all_terms_zero_weight", "empty_post_nnls", "no_positive_nnls_terms"):
                        ht_p = certify_v21_hard_tminus_on_broker(broker, broker.partial_xml)
                        return _resolution(ht_p, broker.partial_xml)
                    # Any simulation/compile/budget failure MUST fail closed (NEVER certify `is_minimal=True`!)
                    subedit_failures["count"] += 1
                    return None
                refitted_rks = {comp.make_v21_reaction_exec_key(r) for r in sub_fit["rxns"]}
                if not parent_rks <= refitted_rks:
                    subedit_failures["count"] += 1
                    return None
                ht_t = certify_v21_hard_tminus_on_broker(broker, str(txml))
                return _resolution(ht_t, str(txml))
            except Exception:
                subedit_failures["count"] += 1
                return None

        min_res = _call_verify_witness_repair_minimality(
            parent_entry["rxns"],
            child_entry["rxns"],
            added_indices,
            broker.partial_xml,
            broker.observations,
            _subedit_resolves,  # type: ignore[arg-type]
        )
        inconclusive = bool(subedit_failures["count"] > 0 or min_res.get("minimality_inconclusive", False))
        min_info = {
            "is_minimal": False if inconclusive else bool(min_res.get("is_minimal", False)),
            "exhaustive_minimality_proven": not inconclusive and min_res.get("exhaustive_minimality_proven") is True,
            "minimality_inconclusive": inconclusive,
            "subedit_fit_failures": int(subedit_failures["count"]),
            "proper_subedits_tested": int(min_res.get("proper_subedits_tested", 0)),
            "minimal_counterexample_subedit": min_res.get("minimal_counterexample_subedit"),
            "minimality_scope": (
                "inconclusive_subedit_fit_failed"
                if inconclusive
                else str(min_res.get("minimality_scope", "admitted_observations_refitted_subedits"))
            ),
        }

    parent_xml_sha = str(
        parent_entry.get("xml_sha256")
        or hashlib.sha256(str(parent_entry.get("xml", "")).encode("utf-8")).hexdigest()
    )
    child_xml_sha = str(
        child_entry.get("xml_sha256")
        or hashlib.sha256(child_xml.encode("utf-8")).hexdigest()
    )

    nontrivial = bool(
        len(parent_entry["rxns"]) >= 1
        and named_witness.get("witness_type") in ("multi_species_conservation", "missing_causal_path", "flux_cone_infeasibility")
    )
    return {
        "slot": int(slot),
        "origin": str(origin),
        "parent_candidate_id": parent_entry["candidate_id"],
        "predeclared_parent_cid": predeclared_parent_cid,
        "predeclared_witness_id": predeclared_witness_id,
        "predeclared_parent_and_witness_bound": parent_bound,
        "parent_preserving_additive": parent_preserved,
        "added_reaction_count": len(added_indices),
        "witness_repair_gate_qualified": False,
        "child_candidate_id": child_entry["candidate_id"],
        "parent_exec_hash": str(parent_entry["exec_hash"]),
        "child_exec_hash": str(child_entry["exec_hash"]),
        "parent_xml_sha256": parent_xml_sha,
        "child_xml_sha256": child_xml_sha,
        "parent_num_added_rxns": len(parent_entry["rxns"]),
        "child_num_added_rxns": len(child_entry["rxns"]),
        "named_witness": dict(named_witness),
        "proposed_edit_before_fit": prop_ser,
        "proposed_edit_prefit_sha256": prop_prefit_sha,
        "specific_constraint_resolved_post_refit": True,
        "child_post_refit_eligible": bool(child_ht.get("eligible", False)),
        "claimed_minimal_rescue": bool(min_info["is_minimal"]),
        "is_minimal": bool(min_info["is_minimal"]),
        "exhaustive_minimality_proven": min_info["exhaustive_minimality_proven"],
        "minimality_inconclusive": bool(min_info.get("minimality_inconclusive", False)),
        "proper_subedits_tested": int(min_info["proper_subedits_tested"]),
        "minimal_counterexample_subedit": min_info.get("minimal_counterexample_subedit"),
        "minimality_scope": str(min_info["minimality_scope"]),
        "nontrivial_on_nonempty_parent": nontrivial,
        "displaced_incumbent": False,
        "survived_lock": False,
        "lock_lineage_verified": False,
    }


def _qualified_locked_witness_repair(receipt: dict[str, Any], locked_sha: str | None) -> bool:
    additions = receipt.get("added_reaction_count")
    chain = receipt.get("lock_xml_lineage_chain")
    child_sha = receipt.get("child_xml_sha256")
    witness = receipt.get("named_witness")
    cards = receipt.get("proposed_edit_before_fit")
    if not isinstance(cards, list) or not cards or not all(isinstance(card, dict) for card in cards):
        return False
    try:
        prefit_sha = _edit_cards_sha256(cards)
    except (TypeError, ValueError):
        return False
    return bool(
        type(additions) is int and 1 <= additions <= 5
        and receipt.get("proper_subedits_tested") == 2**additions - 1
        and receipt.get("parent_preserving_additive") is True
        and receipt.get("predeclared_parent_and_witness_bound") is True
        and receipt.get("predeclared_parent_cid")
        and receipt["predeclared_parent_cid"] == receipt.get("parent_candidate_id")
        and isinstance(witness, dict) and witness.get("witness_key")
        and receipt.get("predeclared_witness_id") == witness["witness_key"]
        and receipt.get("parent_exec_hash") and receipt.get("child_exec_hash")
        and prefit_sha == receipt.get("proposed_edit_prefit_sha256")
        and receipt.get("specific_constraint_resolved_post_refit") is True
        and receipt.get("is_minimal") is True and receipt.get("exhaustive_minimality_proven") is True
        and receipt.get("minimality_scope") == "exact_all_proper_subsets"
        and receipt.get("minimality_inconclusive") is False
        and receipt.get("displaced_incumbent") is True and receipt.get("survived_lock") is True
        and receipt.get("lock_lineage_verified") is True
        and locked_sha and locked_sha == receipt.get("locked_winner_xml_sha256") and child_sha
        and (child_sha == locked_sha or (isinstance(chain, list) and child_sha in chain and chain[-1] == locked_sha))
    )


# ---------------------------------------------------------------------------
# 7. Shared v2.1 Native Dictionary, Connected 2-Reaction Donor Retrieval & Witness Rescues
# ---------------------------------------------------------------------------

def build_v21_native_primitive_library(
    pure_species: Sequence[str],
    boundary_species: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[Any],
    *,
    observations: Sequence[dict[str, Any]] | None = None,
    exporter_policy: str = "preserve",
) -> list[dict[str, Any]]:
    """
    Builds the uniform v2.1 native primitive library shared identically across ALL 6 paid arms
    and BOTH v2.1 engine-matched zero-token hard controls:
      - Includes `pure_species` AND publicly declared `boundary_species` as reaction participants!
      - Includes `0th`-order basal synthesis, `mass_action`, `reversible_mass_action`, `mm` (with
        `km_mult in {0.25, 1.0}`), `hill_act`, `hill_rep`, `inhib_conv`, `hill_mod_conv`,
        `saturating_auto`, 3-species regulated conversions, and bimolecular association/dissociation.
      - Budget-calibrated (`<= ~1,200` primitives even on 12-species networks so all 3 screening
        rounds fit comfortably inside `max_support_evals = 4096`) and 100% relabeling-invariant.
    """
    comp = _load_v21_compiler()
    pure_list = sorted(str(s) for s in pure_species)
    bound_list = sorted(str(s) for s in boundary_species)
    allowed_list = sorted(set(pure_list) | set(bound_list))
    if not pure_list:
        return []

    # Rank pure species by relabeling-invariant trajectory coefficient of variation (`std / (mean + 1e-6)`)
    # so large-network (`> 8` species) nonlinear/3-species subsets depend strictly on dynamics, not names!
    if observations:
        var_scores: list[tuple[float, float, str]] = []
        for s in pure_list:
            chunks = [
                np.asarray(obs["conc"][s], dtype=np.float64)
                for obs in observations
                if isinstance(obs, dict) and s in obs.get("conc", {})
            ]
            if chunks:
                cat = np.concatenate(chunks)
                m_abs = float(np.mean(np.abs(cat)))
                cv = float(np.std(cat)) / (m_abs + 1e-6)
                var_scores.append((round(cv, 8), round(m_abs, 8), s))
            else:
                var_scores.append((0.0, round(float(sp_meds.get(s, 1.0)), 8), s))
        var_scores.sort(key=lambda t: (-t[0], -t[1], t[2]))
        ranked_pure = [t[2] for t in var_scores]
    else:
        ranked_pure = sorted(pure_list, key=lambda s: (-round(float(sp_meds.get(s, 1.0)), 8), s))

    top_nonlin_set = set(ranked_pure[: (6 if len(pure_list) > 8 else 8)])
    top_triples = ranked_pure[: (4 if len(pure_list) > 8 else 5)]

    raw_specs: list[dict[str, Any]] = []

    # 1. Single-species basal inflows, first-order & MM sinks, and saturating autocatalysis (ALL species)
    for s_a in pure_list:
        raw_specs.append({
            "reactants": [],
            "products": [s_a],
            "declared_modifiers": [],
            "kinetic_kind": "mass_action",
            "kinetic_terms": [],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": []},
        })
        raw_specs.append({"reactants": [s_a], "products": [], "declared_modifiers": [], "kinetic_kind": "mass_action"})
        for km_m in (0.25, 1.0):
            raw_specs.append({
                "reactants": [s_a],
                "products": [],
                "declared_modifiers": [],
                "kinetic_kind": "mm",
                "km_mult": km_m,
            })
        raw_specs.append({
            "reactants": [],
            "products": [s_a],
            "declared_modifiers": [s_a],
            "kinetic_kind": "saturating_auto",
            "km_mult": 1.0,
        })

    # 2. Pairwise conversions, reversible exchanges, and modifier-regulated births/sinks across ALL pairs
    for s_a in pure_list:
        for s_b in pure_list:
            if s_a == s_b:
                continue
            # Direct stoichiometric conversions & reversible exchange on ALL species pairs
            raw_specs.append({"reactants": [s_a], "products": [s_b], "declared_modifiers": [], "kinetic_kind": "mass_action"})
            raw_specs.append({"reactants": [s_a], "products": [s_b], "declared_modifiers": [], "kinetic_kind": "mm", "km_mult": 1.0})
            if s_a < s_b:
                raw_specs.append({
                    "reactants": [s_a],
                    "products": [s_b],
                    "declared_modifiers": [],
                    "kinetic_kind": "reversible_mass_action",
                })
            # Linear modifier-driven synthesis `[] -> [s_b] (mod s_a)` & degradation `[s_b] -> [] (mod s_a)` on ALL pairs
            raw_specs.append({
                "reactants": [],
                "products": [s_b],
                "declared_modifiers": [s_a],
                "kinetic_kind": "mass_action",
                "kinetic_terms": [(s_a, 1)],
                "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [(s_a, 1)]},
            })
            raw_specs.append({
                "reactants": [s_b],
                "products": [],
                "declared_modifiers": [s_a],
                "kinetic_kind": "mass_action",
                "kinetic_terms": [(s_b, 1), (s_a, 1)],
                "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [(s_b, 1), (s_a, 1)]},
            })
            # Nonlinear Hill / inhibitory regulation on all pairs (up to top-6 active species on >8-species networks)
            if len(pure_list) <= 8 or (s_a in top_nonlin_set and s_b in top_nonlin_set):
                raw_specs.append({
                    "reactants": [],
                    "products": [s_b],
                    "declared_modifiers": [s_a],
                    "kinetic_kind": "saturating_auto",
                    "var": s_a,
                    "km_mult": 1.0,
                })
                raw_specs.append({
                    "reactants": [],
                    "products": [s_b],
                    "declared_modifiers": [s_a],
                    "kinetic_kind": "hill_act",
                    "var": s_a,
                    "km_mult": 1.0,
                })
                raw_specs.append({
                    "reactants": [],
                    "products": [s_b],
                    "declared_modifiers": [s_a],
                    "kinetic_kind": "hill_rep",
                    "var": s_a,
                    "km_mult": 1.0,
                })
                raw_specs.append({
                    "reactants": [s_b],
                    "products": [],
                    "declared_modifiers": [s_a],
                    "kinetic_kind": "inhib_conv",
                    "mod_var": s_a,
                    "km_mult": 1.0,
                })
                raw_specs.append({
                    "reactants": [s_b],
                    "products": [],
                    "declared_modifiers": [s_a],
                    "kinetic_kind": "hill_mod_conv",
                    "mod_var": s_a,
                    "km_mult": 1.0,
                })

    # 3. Three-species regulated conversions & bimolecular reactions on top dynamic species
    if len(top_triples) >= 3:
        for s_a in top_triples:
            for s_b in top_triples:
                if s_b == s_a:
                    continue
                for s_m in top_triples:
                    if s_m in (s_a, s_b):
                        continue
                    raw_specs.append({
                        "reactants": [s_a],
                        "products": [s_b],
                        "declared_modifiers": [s_m],
                        "kinetic_kind": "mass_action",
                        "kinetic_terms": [(s_a, 1), (s_m, 1)],
                        "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [(s_a, 1), (s_m, 1)]},
                    })
                    raw_specs.append({
                        "reactants": [s_a],
                        "products": [s_b],
                        "declared_modifiers": [s_m],
                        "kinetic_kind": "mm",
                        "num_terms": [(s_a, 1), (s_m, 1)],
                        "denom_var": s_a,
                        "km_mult": 1.0,
                    })
                    raw_specs.append({
                        "reactants": [s_a],
                        "products": [s_b],
                        "declared_modifiers": [s_m],
                        "kinetic_kind": "inhib_conv",
                        "mod_var": s_m,
                        "km_mult": 1.0,
                    })
                    if s_a < s_b:
                        raw_specs.append({
                            "reactants": [s_a, s_b],
                            "products": [s_m],
                            "declared_modifiers": [],
                            "kinetic_kind": "mass_action",
                        })
                        raw_specs.append({
                            "reactants": [s_m],
                            "products": [s_a, s_b],
                            "declared_modifiers": [],
                            "kinetic_kind": "mass_action",
                        })

    # 4. Publicly declared boundary species as legal reactants / products / modifiers (closing 0076 P1-3!)
    for b_sp in bound_list:
        for p_sp in pure_list:
            raw_specs.append({"reactants": [b_sp], "products": [p_sp], "declared_modifiers": [], "kinetic_kind": "mass_action"})
            raw_specs.append({"reactants": [p_sp], "products": [b_sp], "declared_modifiers": [], "kinetic_kind": "mass_action"})
            raw_specs.append({"reactants": [b_sp], "products": [p_sp], "declared_modifiers": [], "kinetic_kind": "reversible_mass_action"})
            raw_specs.append({"reactants": [b_sp], "products": [p_sp], "declared_modifiers": [], "kinetic_kind": "mm", "km_mult": 1.0})
            raw_specs.append({"reactants": [p_sp], "products": [b_sp], "declared_modifiers": [], "kinetic_kind": "mm", "km_mult": 1.0})
            raw_specs.append({
                "reactants": [],
                "products": [p_sp],
                "declared_modifiers": [b_sp],
                "kinetic_kind": "mass_action",
                "kinetic_terms": [(b_sp, 1)],
                "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [(b_sp, 1)]},
            })

    out: list[dict[str, Any]] = []
    seen_rk: set[tuple] = set()
    for spec in raw_specs:
        norm, _ = comp.normalize_v21_reaction_spec(
            spec,
            allowed_list,
            pure_list,
            bound_list,
            sp_meds,
            existing_rpm,
            exporter_policy=exporter_policy,
        )
        if norm is not None:
            rk = comp.make_v21_reaction_exec_key(norm)
            if rk not in seen_rk:
                seen_rk.add(rk)
                out.append(norm)
    return out


def _compute_all_species_medians(
    allowed_species: Sequence[str],
    observations: Sequence[dict[str, Any]],
    partial_xml: str,
) -> dict[str, float]:
    """Computes robust positive concentration scales for both floating and boundary species."""
    doc = libsbml.readSBMLFromString(partial_xml)
    m = doc.getModel()
    ic_map: dict[str, float] = {}
    for i in range(m.getNumSpecies()):
        s = m.getSpecies(i)
        val = float(
            s.getInitialConcentration()
            if s.isSetInitialConcentration()
            else (s.getInitialAmount() if s.isSetInitialAmount() else 1.0)
        )
        ic_map[s.getId()] = max(val, 1e-3)

    meds: dict[str, float] = {}
    for sp in allowed_species:
        vals = []
        for obs in observations:
            if sp in obs.get("conc", {}):
                vals.append(np.asarray(obs["conc"][sp], dtype=np.float64))
        if vals:
            cat = np.concatenate(vals)
            meds[sp] = max(float(np.median(np.maximum(cat, 0.0))), 1e-3)
        else:
            meds[sp] = max(ic_map.get(sp, 1.0), 1e-3)
    return meds


def _screen_and_build_v21_native_seeds(
    broker: Any,
    *,
    native_lib: Sequence[dict[str, Any]],
    F_obs: Sequence[str],
    allowed_species: Sequence[str],
    sp_meds: dict[str, float],
    return_screen_pack: bool = False,
) -> Any:
    """
    Screens v2.1 native primitives against exact `[derivative; weak-integral]` residual targets
    (`v21_compiler.build_v21_weak_integral_and_deriv_targets`) charging `broker.budget.charge_support_eval(1)`
    per reaction, returning:
      - `top_primitives_summary` (up to 10 top residual-correlated primitives)
      - `native_seed_bundles`:
          1. `native_simple_incumbent` (parsimonious 2-3 reaction greedy OMP fit)
          2. `native_parsimonious_omp` (up to `min(12, max(6, |F_obs| + 2))` conservative backbone-diverse OMP)
          3. `native_omp_challenger` (joint `[deriv; integral]` OMP fit)
          4. `native_integral_omp` (noise-robust weak-integral-only OMP fit)
          5. `native_pruned_omp` (1-reaction pruned rival of `native_omp_challenger`)
      - (when `return_screen_pack=True`) `screen_pack` reusing `tpack`, `valid_prims`, `col_vecs`, `col_norms`
        inside the witness-closure engine without re-charging support evals!
    """
    comp = _load_v21_compiler()
    empty_pack: dict[str, Any] = {"valid_prims": [], "col_vecs": [], "col_norms": [], "tpack": None}
    if not F_obs or not native_lib or not _budget_has_exploratory_headroom(broker.budget):
        return ([], [], empty_pack) if return_screen_pack else ([], [])

    boundary_only = [s for s in allowed_species if s not in set(F_obs)]
    tpack = comp.build_v21_weak_integral_and_deriv_targets(
        broker.partial_xml,
        list(F_obs),
        boundary_only,
        broker.observations,
    )
    y_joint = tpack["y_joint"]
    y2 = float(np.dot(y_joint, y_joint))
    if y_joint.size < 3 or y2 < 1e-12:
        return ([], [], empty_pack) if return_screen_pack else ([], [])

    valid_prims: list[dict[str, Any]] = []
    col_vecs: list[np.ndarray] = []
    col_norms: list[float] = []

    for rx in native_lib:
        if not _budget_has_exploratory_headroom(broker.budget):
            break
        if not broker.budget.charge_support_eval(1):
            break
        try:
            col_fwd, _ = comp._build_unnormalized_design_columns_for_rx(rx, tpack)
        except Exception:
            continue
        if col_fwd is not None and col_fwd.shape == y_joint.shape and np.all(np.isfinite(col_fwd)):
            nrm = float(np.linalg.norm(col_fwd))
            if nrm > 1e-12:
                valid_prims.append(rx)
                col_vecs.append(col_fwd / nrm)
                col_norms.append(nrm)

    if not valid_prims:
        return ([], [], empty_pack) if return_screen_pack else ([], [])

    A_mat = np.column_stack(col_vecs)
    n_deriv = int(tpack["R_deriv"].size)
    corrs = A_mat.T @ y_joint

    top_idxs = [int(i) for i in np.argsort(-corrs)[:10] if corrs[int(i)] > 1e-9]
    if not top_idxs:
        top_idxs = [int(i) for i in np.argsort(-np.abs(corrs))[:6] if abs(corrs[int(i)]) > 1e-9]
    top_summ = []
    for idx_p in top_idxs:
        ps = serialize_v21_reaction_for_prompt(valid_prims[idx_p])
        ps["residual_corr"] = round(float(corrs[idx_p]), 4)
        top_summ.append(ps)

    def _omp(
        max_k: int,
        *,
        prefer_parsimonious: bool = False,
        use_integral_only: bool = False,
        rel_drop_tol: float = 0.005,
    ) -> list[dict[str, Any]]:
        if use_integral_only and 0 < n_deriv < A_mat.shape[0]:
            A_use = A_mat[n_deriv:, :]
            y_use = y_joint[n_deriv:]
        else:
            A_use = A_mat
            y_use = y_joint
        base_e2 = float(np.dot(y_use, y_use))
        if base_e2 < 1e-12:
            return []

        sel: list[int] = []
        used_rpm: set[Any] = set()
        used_rp: set[Any] = set()
        cur_res = y_use.copy()
        cur_e2 = base_e2

        for _ in range(max_k):
            cs = A_use.T @ cur_res
            for j, cd in enumerate(valid_prims):
                rpm_k = cd.get("rpm_key") or (
                    tuple(cd.get("reactants", [])),
                    tuple(cd.get("products", [])),
                    tuple(cd.get("declared_modifiers", [])),
                )
                rp_k = cd.get("rp_key") or (
                    tuple(cd.get("reactants", [])),
                    tuple(cd.get("products", [])),
                )
                if j in sel or rpm_k in used_rpm or (prefer_parsimonious and rp_k in used_rp):
                    cs[j] = -1e9
                    continue
                if prefer_parsimonious and cs[j] > 0.0:
                    if len(cd.get("reactants", [])) >= 1 and len(cd.get("products", [])) >= 1:
                        cs[j] *= 1.15
                    if not cd.get("declared_modifiers") and cd.get("kinetic_spec", {}).get("kind") in (
                        "mass_action",
                        "reversible_mass_action",
                    ):
                        cs[j] *= 1.08
            bj = int(np.argmax(cs))
            if cs[bj] <= 1e-9:
                break
            trial = sel + [bj]
            w_t, rn = nnls(A_use[:, trial], y_use)
            ne2 = float(rn ** 2)
            if (cur_e2 - ne2) / max(base_e2, 1e-12) < rel_drop_tol:
                break
            sel = trial
            cd_b = valid_prims[bj]
            used_rpm.add(
                cd_b.get("rpm_key")
                or (
                    tuple(cd_b.get("reactants", [])),
                    tuple(cd_b.get("products", [])),
                    tuple(cd_b.get("declared_modifiers", [])),
                )
            )
            used_rp.add(
                cd_b.get("rp_key")
                or (tuple(cd_b.get("reactants", [])), tuple(cd_b.get("products", [])))
            )
            cur_e2 = ne2
            cur_res = y_use - A_use[:, sel] @ w_t
        return [dict(valid_prims[j]) for j in sel]

    max_rxns = min(12, max(6, len(F_obs) + 2))
    simple_k = min(3, max(2, (len(F_obs) + 1) // 3))

    b_simple = _omp(simple_k, prefer_parsimonious=True, use_integral_only=False, rel_drop_tol=0.012)
    b_pars = _omp(max_rxns, prefer_parsimonious=True, use_integral_only=False, rel_drop_tol=0.004)
    b_rich = _omp(max_rxns, prefer_parsimonious=False, use_integral_only=False, rel_drop_tol=0.0025)
    b_int = _omp(max_rxns, prefer_parsimonious=True, use_integral_only=True, rel_drop_tol=0.004)

    seeds: list[tuple[str, list[dict[str, Any]]]] = []
    seen_seed_ek: set[tuple] = set()
    for s_tag, b_cand in (
        ("native_simple_incumbent", b_simple),
        ("native_parsimonious_omp", b_pars),
        ("native_omp_challenger", b_rich),
        ("native_integral_omp", b_int),
    ):
        if b_cand:
            ek_b = comp.make_v21_bundle_exec_key(b_cand)
            if ek_b not in seen_seed_ek:
                seen_seed_ek.add(ek_b)
                seeds.append((s_tag, b_cand))

    if len(b_rich) >= 3:
        # Also include a 1-reaction pruned variant of `b_rich` dropping the weakest joint-NNLS reaction
        rks_rich = [comp.make_v21_reaction_exec_key(r) for r in b_rich]
        rk_map = {comp.make_v21_reaction_exec_key(vp): idx for idx, vp in enumerate(valid_prims)}
        idxs_rich = [rk_map[rk] for rk in rks_rich if rk in rk_map]
        if len(idxs_rich) == len(b_rich):
            w_r, _ = nnls(A_mat[:, idxs_rich], y_joint)
            drop_k = int(np.argmin(w_r))
            b_pruned = [dict(r) for k, r in enumerate(b_rich) if k != drop_k]
            ek_p = comp.make_v21_bundle_exec_key(b_pruned)
            if b_pruned and ek_p not in seen_seed_ek:
                seen_seed_ek.add(ek_p)
                seeds.append(("native_pruned_omp", b_pruned))

    if len(seeds) < 2 and len(top_idxs) >= 2:
        alt = [dict(valid_prims[top_idxs[1]])]
        ek_a = comp.make_v21_bundle_exec_key(alt)
        if ek_a not in seen_seed_ek:
            seeds.append(("native_single_alt", alt))

    screen_pack = {
        "valid_prims": valid_prims,
        "col_vecs": col_vecs,
        "col_norms": col_norms,
        "tpack": tpack,
    }
    return (top_summ, seeds, screen_pack) if return_screen_pack else (top_summ, seeds)


def _residual_after_incumbent_fit(
    tpack: dict[str, Any],
    incumbent_reactions: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the physical derivative residual and the scaled joint screening residual."""
    comp = _load_v21_compiler()
    y = tpack["y_joint"]
    deriv = tpack["R_deriv"]
    cols = []
    for rx in incumbent_reactions:
        for col in comp._build_unnormalized_design_columns_for_rx(rx, tpack):
            if col is not None and col.shape == y.shape and np.all(np.isfinite(col)):
                cols.append(col)
    if not cols:
        return deriv, y
    # Each column and y use identical species scales for both target blocks.
    design = np.column_stack(cols)
    weights, _ = nnls(design, y)
    residual = y - design @ weights
    return residual[:deriv.size].reshape(deriv.shape) * tpack["sp_scales_d"], residual


def _build_v21_residual_focused_joint_native_seeds(
    broker: Any,
    *,
    F_obs: Sequence[str],
    allowed_species: Sequence[str],
    boundary_species: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[Any],
    incumbent_entry: dict[str, Any] | None,
    screen_pack: dict[str, Any] | None,
    exporter_policy: str = "preserve",
    residual_rms_rel_threshold: float = 0.10,
    km_mults: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    max_joint_pairs: int = 3,
    max_singletons: int = 2,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """
    Uniform v2.1 Residual-Focused Joint Multi-Reaction Native Synthesis shared across ALL 6 paid arms
    and BOTH engine-matched v2.1 hard controls (`ROADMAP_UPDATE` & Codex Pass 2 P0-8):
      1. Computes normalized derivative-residual RMS per species (`rms_i = sqrt(mean((r_i / scale_i)^2))`)
         relative to `incumbent_entry` (or `partial_xml` when no incumbent exists yet) and keeps ONLY
         active residual species with `rms_i >= 0.10 * max_rms` (capped to top-5 on >6-species networks
         to preserve support-eval headroom).
      2. Expands saturating laws (`mm`, `hill_act`, `hill_rep`, `inhib_conv`, `hill_mod_conv`,
         `saturating_auto`) over `km_mult in (0.5, 1.0, 2.0, 4.0)`, charging every new design-column
         evaluation strictly to `broker.budget.charge_support_eval(1)`.
      3. Screens joint connected 2-reaction pairs + top singletons against residual vector `y_res` and
         returns up to `max_joint_pairs` connected pairs + `max_singletons` singletons (`base_rxns + edit`).
    """
    comp = _load_v21_compiler()
    if not F_obs or not _budget_has_exploratory_headroom(broker.budget):
        return []
    tpack = (screen_pack or {}).get("tpack")
    if tpack is None:
        tpack = comp.build_v21_weak_integral_and_deriv_targets(
            broker.partial_xml, F_obs, boundary_species, broker.observations,
        )
    y_joint = tpack["y_joint"]
    if y_joint.size < 3 or float(np.dot(y_joint, y_joint)) < 1e-12:
        return []

    base_rxns = list(incumbent_entry["rxns"]) if (incumbent_entry is not None and len(incumbent_entry.get("rxns", [])) <= 6) else []

    residual_deriv, y_res = _residual_after_incumbent_fit(tpack, base_rxns)
    res_e2 = float(np.dot(y_res, y_res))
    if res_e2 <= 1e-12 or not residual_deriv.size:
        return []
    rms = np.sqrt(np.mean((residual_deriv / tpack["sp_scales_d"]) ** 2, axis=0))
    rms_by_sp = dict(zip(F_obs, rms))
    cutoff = float(residual_rms_rel_threshold) * max(rms)
    active_pure = sorted((sp for sp in F_obs if rms_by_sp[sp] >= cutoff), key=lambda sp: (-rms_by_sp[sp], sp))
    focus_pure = active_pure[:5]

    # 2. Build focused library over `focus_pure` and expand saturating templates over `km_mult in {0.5, 1, 2, 4}`
    focus_base = build_v21_native_primitive_library(
        focus_pure,
        boundary_species,
        sp_meds,
        existing_rpm,
        observations=broker.observations,
        exporter_policy=exporter_policy,
    )
    existing_map: dict[tuple, tuple[dict[str, Any], np.ndarray]] = {}
    if screen_pack and screen_pack.get("valid_prims") and screen_pack.get("col_vecs"):
        for vp, cv in zip(screen_pack["valid_prims"], screen_pack["col_vecs"]):
            existing_map[comp.make_v21_reaction_exec_key(vp)] = (vp, cv)

    foc_prims: list[dict[str, Any]] = []
    foc_cols: list[np.ndarray] = []
    foc_sp_sets: list[set[str]] = []
    seen_fk: set[tuple] = set()
    focus_allowed = sorted(set(focus_pure) | set(boundary_species))

    for rx in focus_base:
        kspec = dict(rx.get("kinetic_spec") or {})
        kind = str(kspec.get("kind", "mass_action"))
        mults_to_try = (1.0,) if kind in ("mass_action", "reversible_mass_action") else tuple(km_mults)
        for mult in mults_to_try:
            m_val = float(mult)
            if kind in ("mass_action", "reversible_mass_action"):
                cand_rx = rx
            else:
                ks_new = dict(kspec, km_mult=m_val)
                if kind == "mm":
                    ks_new["km"] = sp_meds.get(str(ks_new["denom_var"]), 1.0) * m_val
                elif kind in ("hill_act", "hill_rep"):
                    ks_new["km2"] = (sp_meds.get(str(ks_new["var"]), 1.0) * m_val) ** 2
                elif kind == "saturating_auto":
                    ks_new["km"] = sp_meds.get(str(ks_new["var"]), 1.0) * m_val
                elif kind == "inhib_conv":
                    ks_new["km"] = sp_meds.get(str(ks_new["mod_var"]), 1.0) * m_val
                elif kind == "hill_mod_conv":
                    ks_new["km2"] = (sp_meds.get(str(ks_new["mod_var"]), 1.0) * m_val) ** 2
                raw_v = {
                    "reactants": rx.get("reactants", []),
                    "products": rx.get("products", []),
                    "declared_modifiers": rx.get("declared_modifiers", []),
                    "kinetic_spec": ks_new,
                    "reversible": bool(rx.get("reversible", False)),
                }
                cand_rx, _ = comp.normalize_v21_reaction_spec(
                    raw_v, focus_allowed, focus_pure, list(boundary_species), sp_meds, existing_rpm, exporter_policy=exporter_policy
                )
                if cand_rx is None:
                    continue
            rk = comp.make_v21_reaction_exec_key(cand_rx)
            if rk in seen_fk:
                continue
            seen_fk.add(rk)
            if rk in existing_map:
                cv = existing_map[rk][1]
            else:
                n_full_lib = max(len(existing_map), len(F_obs) * 100)
                rem_full_screens = max(0, int(getattr(broker.budget, "max_perts", 2)) - int(getattr(broker.budget, "perts_used", 0)))
                min_sup_headroom = max(320, rem_full_screens * n_full_lib + V21_RESERVE_SUPPORT_EVALS + 64)
                if not _budget_has_exploratory_headroom(broker.budget) or (
                    broker.budget.support_evals + min_sup_headroom > broker.budget.max_support_evals
                ):
                    break
                if not broker.budget.charge_support_eval(1):
                    break
                try:
                    cf, _ = comp._build_unnormalized_design_columns_for_rx(cand_rx, tpack)
                except Exception:
                    continue
                if cf is None or cf.shape != y_joint.shape or not np.all(np.isfinite(cf)):
                    continue
                nrm = float(np.linalg.norm(cf))
                if nrm <= 1e-12:
                    continue
                cv = cf / nrm
            sp_touch = (
                _sp_set_from_pairs(cand_rx.get("reactants"))
                | _sp_set_from_pairs(cand_rx.get("products"))
                | set(cand_rx.get("declared_modifiers", []))
                | set(comp.extract_v21_kinetic_species(cand_rx.get("kinetic_spec", {})))
            )
            foc_prims.append(cand_rx)
            foc_cols.append(cv)
            foc_sp_sets.append(sp_touch)

    if not foc_prims:
        return []

    A_foc = np.column_stack(foc_cols)
    base_rks = {comp.make_v21_reaction_exec_key(r) for r in base_rxns}
    base_idxs = [i for i, r in enumerate(foc_prims) if comp.make_v21_reaction_exec_key(r) in base_rks]
    corrs = A_foc.T @ y_res
    for idx_b in base_idxs:
        corrs[idx_b] = -1e9
    beam_idxs = [int(i) for i in np.argsort(-corrs)[:18] if corrs[int(i)] > 1e-9]
    if not beam_idxs:
        return []

    out_bundles: list[tuple[str, list[dict[str, Any]]]] = []
    seen_bek: set[tuple] = set()

    # 3a. Top joint connected 2-reaction pairs
    scored_pairs: list[tuple[float, int, int]] = []
    for i_a in beam_idxs[:12]:
        # Rank partners on what the first reaction leaves unexplained. Two individually
        # similar high-correlation columns otherwise crowd complementary reactions out.
        remainder = y_res - A_foc[:, i_a] * corrs[i_a]
        partner_corrs = A_foc.T @ remainder
        for i_b in np.argsort(-partner_corrs)[:14]:
            i_b = int(i_b)
            if i_a == i_b or i_b in base_idxs or partner_corrs[i_b] <= 1e-9:
                continue
            if not (foc_sp_sets[i_a] & foc_sp_sets[i_b]):
                continue
            rp_a = (tuple(foc_prims[i_a].get("reactants", [])), tuple(foc_prims[i_a].get("products", [])))
            rp_b = (tuple(foc_prims[i_b].get("reactants", [])), tuple(foc_prims[i_b].get("products", [])))
            if rp_a == rp_b:
                continue
            w_pair, rn_pair = nnls(A_foc[:, [i_a, i_b]], y_res)
            if float(w_pair[0]) <= 1e-8 or float(w_pair[1]) <= 1e-8:
                continue
            r2_pair = 1.0 - float(rn_pair * rn_pair) / res_e2
            if r2_pair > 0.01:
                scored_pairs.append((r2_pair, i_a, i_b))
    scored_pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

    seen_topologies: set[tuple] = set()
    for _, i_a, i_b in scored_pairs:
        if len(out_bundles) >= max_joint_pairs:
            break
        # Different Km or reverse parameterizations of one declared topology should
        # not consume the entire bounded ODE-fit beam.
        topology = tuple(sorted((
            tuple(foc_prims[i]["reactants"]), tuple(foc_prims[i]["products"]),
            tuple(foc_prims[i]["declared_modifiers"]),
        ) for i in (i_a, i_b)))
        if topology in seen_topologies:
            continue
        seen_topologies.add(topology)
        b_rxns = [dict(r) for r in base_rxns] + [dict(foc_prims[i_a]), dict(foc_prims[i_b])]
        seen_bek.add(comp.make_v21_bundle_exec_key(b_rxns))
        out_bundles.append((f"residual_focused_joint_pair_{len(out_bundles)}", b_rxns))

    # 3b. Top residual-focused singletons (including tuned `km_mult` variants!)
    for s_rank, i_s in enumerate(beam_idxs[:max_singletons]):
        b_rxns = [dict(r) for r in base_rxns] + [dict(foc_prims[i_s])]
        ek_b = comp.make_v21_bundle_exec_key(b_rxns)
        if ek_b not in seen_bek:
            seen_bek.add(ek_b)
            out_bundles.append((f"residual_focused_singleton_{s_rank}", b_rxns))

    return out_bundles


def _sp_set_from_pairs(items: Any) -> set[str]:
    s_out: set[str] = set()
    for it in (items or []):
        s_out.add(str(it[0]) if isinstance(it, (list, tuple)) else str(it))
    return s_out


def _propose_v21_witness_rescues(
    broker: Any,
    parent_entry: dict[str, Any],
    native_lib: Sequence[dict[str, Any]],
    *,
    screen_pack: dict[str, Any] | None = None,
    floating_set: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], list[dict[str, Any]]]]]:
    """
    Extracts named witnesses from a refuted parent candidate and proposes direction-verified,
    dependency-graph-cut-aware, residual-ranked native rescue edits `(named_witness, proposed_edit_reactions)`:
      - Conservation witnesses (`zero_row_isolation`, `multi_species_conservation`): checks physical
        sign compatibility `float(dot_q) * float(signed_delta) > 0` (or reversible) so NNLS assigns
        positive rate rather than dropping the repair reaction!
      - Causal witnesses (`missing_causal_path` `u -> v`): computes `reach_from_u = {u} | descendants(G, u)`
        and `can_reach_v = {v} | ancestors(G, v)` on `parent_entry["xml"]`'s live dependency graph so
        ANY reaction bridging `reach_from_u ~> can_reach_v` in 1 hop (or 2 hops) closes `u ~> v`!
      - Ranks candidate repairs by residual correlation `dot(col_j, cur_res)` and checks positive
        in-memory NNLS weight when `screen_pack` is available.
    """
    comp = _load_v21_compiler()
    ht = parent_entry.get("hard_tminus") or {}
    named_list = _extract_named_witnesses_from_cert(ht)
    if not named_list or not native_lib:
        return [], []

    parent_xml = str(parent_entry.get("xml") or broker.partial_xml)
    p_info = parse_sbml_structure(parent_xml)
    G_cur = p_info["dependency_graph"]
    f_set = floating_set if floating_set is not None else set(p_info["floating_species"])

    valid_prims = list(screen_pack["valid_prims"]) if (screen_pack and screen_pack.get("valid_prims")) else list(native_lib)
    col_vecs: list[np.ndarray] = list(screen_pack["col_vecs"]) if (screen_pack and screen_pack.get("col_vecs")) else []
    col_norms: list[float] = list(screen_pack["col_norms"]) if (screen_pack and screen_pack.get("col_norms")) else []
    tpack = screen_pack.get("tpack") if screen_pack else None
    has_nnls_ctx = bool(col_vecs and tpack is not None and len(col_vecs) == len(valid_prims))

    prim_rks = [comp.make_v21_reaction_exec_key(cd) for cd in valid_prims]
    rk_to_idx = {rk: idx for idx, rk in enumerate(prim_rks)}
    parent_rks = {comp.make_v21_reaction_exec_key(r) for r in parent_entry.get("rxns", [])}
    parent_idxs = [rk_to_idx[rk] for rk in parent_rks if rk in rk_to_idx]

    if has_nnls_ctx:
        A_mat = np.column_stack(col_vecs)
        y_joint = tpack["y_joint"]
        if parent_idxs:
            w_p, _ = nnls(A_mat[:, parent_idxs], y_joint)
            cur_res = y_joint - A_mat[:, parent_idxs] @ w_p
        else:
            cur_res = y_joint.copy()
        res_corrs = A_mat.T @ cur_res
        raw_corrs = A_mat.T @ y_joint
    else:
        A_mat = None
        y_joint = None
        res_corrs = np.zeros(len(valid_prims), dtype=np.float64)
        raw_corrs = np.zeros(len(valid_prims), dtype=np.float64)

    def _nnls_survives(add_idxs: list[int], base_idxs: list[int]) -> bool:
        if not has_nnls_ctx or A_mat is None or y_joint is None:
            return True
        trial = list(dict.fromkeys(base_idxs + add_idxs))
        w_t, _ = nnls(A_mat[:, trial], y_joint)
        pos_map = {c_i: float(w_t[pos]) for pos, c_i in enumerate(trial)}
        for a_i in add_idxs:
            wv = pos_map.get(a_i, 0.0)
            if wv <= 1e-9 or (wv / max(col_norms[a_i], 1e-12)) <= 1e-12:
                return False
        return True

    # Precompute input/output species sets per primitive
    prim_io: list[tuple[set[str], set[str], bool]] = []
    for cd in valid_prims:
        r_set = _sp_set_from_pairs(cd.get("reactants"))
        p_set = _sp_set_from_pairs(cd.get("products"))
        kin_sp = comp.extract_v21_kinetic_species(cd.get("kinetic_spec", {}))
        m_set = set(cd.get("declared_modifiers", cd.get("modifiers", []))) | kin_sp
        is_rev = bool(cd.get("reversible", cd.get("kinetic_spec", {}).get("kind") == "reversible_mass_action"))
        r_in = r_set | m_set | (p_set if is_rev else set())
        r_out = (r_set | p_set) & f_set
        prim_io.append((r_in, r_out, is_rev))

    def _phys_balance_mult(cd: dict[str, Any], base_sc: float) -> float:
        if base_sc <= 0.0:
            return base_sc
        n_r = len(cd.get("reactants", []))
        n_p = len(cd.get("products", []))
        kind = str(cd.get("kinetic_spec", {}).get("kind", "mass_action"))
        if n_r >= 1 and n_p >= 1:
            return base_sc * 1.18
        if n_r == 0 and kind == "mass_action" and cd.get("declared_modifiers"):
            return base_sc * 0.85
        return base_sc

    rescues: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    for nw in named_list:
        wtype = nw["witness_type"]
        if wtype in ("zero_row_isolation", "multi_species_conservation"):
            sup = nw["support_species"]
            rw = nw["rational_weights"]
            signed_delta = float(nw.get("signed_delta", 0.0))
            sup_q = (
                {sp: Fraction(str(w)) for sp, w in zip(sup, rw)}
                if len(rw) == len(sup)
                else {sp: Fraction(1) for sp in sup}
            )
            scored_cands: list[tuple[float, int]] = []
            for j, cd in enumerate(valid_prims):
                if prim_rks[j] in parent_rks:
                    continue
                dot_q = Fraction(0)
                for sp, mult in cd.get("products", []):
                    dot_q += sup_q.get(str(sp), Fraction(0)) * Fraction(int(mult))
                for sp, mult in cd.get("reactants", []):
                    dot_q -= sup_q.get(str(sp), Fraction(0)) * Fraction(int(mult))
                if dot_q == 0:
                    continue
                is_rev = prim_io[j][2]
                if (not is_rev) and abs(signed_delta) > 1e-12 and (float(dot_q) * signed_delta < 0.0):
                    continue
                sc = _phys_balance_mult(cd, float(res_corrs[j]) + 0.15 * float(raw_corrs[j]))
                scored_cands.append((sc, j))
            scored_cands.sort(key=lambda t: (-t[0], t[1]))

            picked_j: int | None = None
            for _, j in scored_cands[:20]:
                if _nnls_survives([j], parent_idxs):
                    picked_j = j
                    break
            if picked_j is None and scored_cands:
                picked_j = scored_cands[0][1]
            if picked_j is not None:
                rescues.append((nw, [dict(valid_prims[picked_j])]))

        elif wtype == "missing_causal_path":
            u_src = str(nw["perturbed_source"])
            v_dst = str(nw["affected_target"])
            reach_u = ({u_src} | set(nx.descendants(G_cur, u_src))) if u_src in G_cur else {u_src}
            anc_v = ({v_dst} | set(nx.ancestors(G_cur, v_dst))) if v_dst in G_cur else {v_dst}

            one_hop: list[tuple[float, int]] = []
            out_u: list[tuple[float, int, set[str]]] = []
            in_v: list[tuple[float, int, set[str]]] = []

            for j, cd in enumerate(valid_prims):
                if prim_rks[j] in parent_rks:
                    continue
                r_in, r_out, is_rev = prim_io[j]
                if not r_out:
                    continue
                # Prefer irreversible mass-balanced direction for causal bridging so NNLS collapse cannot flip away the edge
                raw_sc = (float(res_corrs[j]) + 0.2 * float(raw_corrs[j])) * (0.92 if is_rev else 1.0)
                sc = _phys_balance_mult(cd, raw_sc)
                hits_u = bool(r_in & reach_u)
                hits_v = bool(r_out & anc_v)
                if hits_u and hits_v:
                    one_hop.append((sc, j))
                else:
                    if hits_u and (r_out - reach_u):
                        out_u.append((sc, j, r_out - reach_u))
                    if hits_v and ((r_in & f_set) - anc_v):
                        in_v.append((sc, j, (r_in & f_set) - anc_v))

            one_hop.sort(key=lambda t: (-t[0], t[1]))
            picked_edit: list[dict[str, Any]] | None = None
            for _, j in one_hop[:20]:
                if _nnls_survives([j], parent_idxs):
                    picked_edit = [dict(valid_prims[j])]
                    break

            if picked_edit is None:
                out_u.sort(key=lambda t: (-t[0], t[1]))
                in_v.sort(key=lambda t: (-t[0], t[1]))
                for _, j1, m1 in out_u[:8]:
                    for _, j2, m2 in in_v[:8]:
                        if j1 != j2 and (m1 & m2) and _nnls_survives([j1, j2], parent_idxs):
                            picked_edit = [dict(valid_prims[j1]), dict(valid_prims[j2])]
                            break
                    if picked_edit is not None:
                        break

            if picked_edit is None and one_hop:
                picked_edit = [dict(valid_prims[one_hop[0][1]])]
            if picked_edit is not None:
                rescues.append((nw, picked_edit))

        elif wtype == "flux_cone_infeasibility":
            # Signed flux-cone refutation: compute exact worst-window NNLS cone residual vector `worst_cone_res`
            # on `parent_xml` and propose primitives whose stoichiometry `s_col` aligns positively with `worst_cone_res`!
            F_p = p_info["pure_reaction_species"]
            f_p_idx = {sp: idx for idx, sp in enumerate(F_p)}
            measured_window = ht["flux_cone_cert"]["worst_window"]
            worst_cone_res = np.array([measured_window["residual_by_species"][sp] for sp in F_p])

            cone_cands: list[tuple[float, int, np.ndarray]] = []
            for j, cd in enumerate(valid_prims):
                if prim_rks[j] in parent_rks:
                    continue
                s_col = np.zeros(len(F_p), dtype=np.float64)
                for sp, mult in cd.get("products", []):
                    if str(sp) in f_p_idx:
                        s_col[f_p_idx[str(sp)]] += float(mult)
                for sp, mult in cd.get("reactants", []):
                    if str(sp) in f_p_idx:
                        s_col[f_p_idx[str(sp)]] -= float(mult)
                s_nrm = float(np.linalg.norm(s_col))
                if s_nrm <= 1e-12:
                    continue
                is_rev = prim_io[j][2]
                proj = float(np.dot(s_col, worst_cone_res))
                eff_proj = abs(proj) if is_rev else proj
                if eff_proj <= 1e-9:
                    continue
                align_sc = (eff_proj / s_nrm) + 0.25 * float(res_corrs[j]) + 0.1 * float(raw_corrs[j]) + (0.15 if is_rev else 0.0)
                cone_cands.append((align_sc, j, s_col))

            cone_cands.sort(key=lambda t: (-t[0], t[1]))
            picked_single: int | None = None
            for _, j, _ in cone_cands[:20]:
                if prim_io[j][2] or _nnls_survives([j], parent_idxs):
                    picked_single = j
                    break
            if picked_single is None and cone_cands:
                picked_single = cone_cands[0][1]
            if picked_single is not None:
                rescues.append((nw, [dict(valid_prims[picked_single])]))
                # Also propose a complementary 2-reaction cone bundle covering residual species orthogonal to `picked_single`
                rem_res = worst_cone_res.copy()
                s1 = next((sc_v for _, jj, sc_v in cone_cands if jj == picked_single), None)
                if s1 is not None and float(np.dot(s1, s1)) > 1e-12:
                    if prim_io[picked_single][2]:
                        rem_res = rem_res - (float(np.dot(s1, rem_res)) / float(np.dot(s1, s1))) * s1
                    else:
                        alpha = max(0.0, float(np.dot(s1, rem_res)) / float(np.dot(s1, s1)))
                        rem_res = rem_res - alpha * s1
                if float(np.linalg.norm(rem_res)) > 1e-6:
                    for _, j2, s2 in cone_cands[:25]:
                        if j2 == picked_single:
                            continue
                        p2 = abs(float(np.dot(s2, rem_res))) if prim_io[j2][2] else float(np.dot(s2, rem_res))
                        if p2 > 1e-8 and (prim_io[j2][2] or _nnls_survives([picked_single, j2], parent_idxs)):
                            rescues.append((nw, [dict(valid_prims[picked_single]), dict(valid_prims[j2])]))
                            break

    return named_list, rescues


def _total_unresolved_tminus_witnesses(ent: dict[str, Any]) -> int:
    ht = ent.get("hard_tminus") or {}
    if ht.get("eligible"):
        return 0
    return (
        int(ht.get("num_violated_invariants", 0))
        + int(ht.get("num_missing_causal_paths", 0))
        + int(ht.get("num_flux_cone_violations", 1 if ht.get("flux_cone_refuted") else 0))
    )


def _run_v21_witness_closure_on_refuted_parents(
    broker: Any,
    *,
    archive: V21CurrentConditionArchive,
    native_lib: Sequence[dict[str, Any]],
    F_obs: Sequence[str],
    allowed_species: Sequence[str],
    boundary_species: Sequence[str],
    sp_meds: dict[str, float],
    existing_rpm: set[Any],
    arm: str,
    slot: int,
    origin: str,
    exporter_policy: str = "preserve",
    screen_pack: dict[str, Any] | None = None,
    allow_use_reserved_budget: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Iterative Multi-Step Hard-T- Witness-Closure Engine (`#64`, ZERO weakening of hard T-!):
      1. Extracts live named conservation & causal-cone witnesses from the top refuted current-digest
         candidates in `archive`.
      2. Iteratively applies single-witness minimal rescues AND batched multi-witness closures (plus
         collinear-parent replacement when unconstrained NNLS drops an appended regulator reaction)
         for up to `5` closure steps until `hard_tminus["eligible"] == True` (`total_unsat == 0`).
      3. If all OMP parents remain refuted because early greedy edges block positive NNLS weights on
         required causal paths, constructs a clean-slate witness-first bundle starting from `partial_xml`.
      4. Emits sharpened `witness_repair_receipts` (`parent_exec_hash`, `child_exec_hash`, `named_witness`,
         `proposed_edit_before_fit`, `specific_constraint_resolved_post_refit`, and proper-subedit minimality).
    """
    comp = _load_v21_compiler()
    if not F_obs or not native_lib:
        return [], []

    def _has_budget() -> bool:
        if broker.budget.exhausted():
            return False
        return True if allow_use_reserved_budget else _budget_has_exploratory_headroom(broker.budget)

    # Ensure `screen_pack` is available
    eff_pack = screen_pack
    if eff_pack is None or not eff_pack.get("valid_prims") or eff_pack.get("tpack") is None:
        boundary_only = [s for s in allowed_species if s not in set(F_obs)]
        tpack = comp.build_v21_weak_integral_and_deriv_targets(
            broker.partial_xml, list(F_obs), boundary_only, broker.observations
        )
        y_j = tpack["y_joint"]
        v_prims: list[dict[str, Any]] = []
        c_vecs: list[np.ndarray] = []
        c_norms: list[float] = []
        if y_j.size >= 3 and float(np.dot(y_j, y_j)) >= 1e-12:
            for rx in native_lib:
                if not _has_budget() or not broker.budget.charge_support_eval(1):
                    break
                try:
                    cf, _ = comp._build_unnormalized_design_columns_for_rx(rx, tpack)
                except Exception:
                    continue
                if cf is not None and cf.shape == y_j.shape and np.all(np.isfinite(cf)):
                    nrm = float(np.linalg.norm(cf))
                    if nrm > 1e-12:
                        v_prims.append(rx)
                        c_vecs.append(cf / nrm)
                        c_norms.append(nrm)
        eff_pack = {"valid_prims": v_prims, "col_vecs": c_vecs, "col_norms": c_norms, "tpack": tpack}

    f_set = set(F_obs)
    refuted_parents = [
        c for c in archive.get_current_candidates()
        if c.get("hard_tminus", {}).get("refuted")
    ]
    witness_clauses_prompt: list[dict[str, Any]] = []
    new_receipts: list[dict[str, Any]] = []

    if refuted_parents:
        witness_clauses_prompt = [
            dict(w, parent_candidate_id=refuted_parents[0]["candidate_id"])
            for w in _extract_named_witnesses_from_cert(refuted_parents[0]["hard_tminus"])
        ]

    valid_prims = list(eff_pack.get("valid_prims") or [])
    col_vecs = list(eff_pack.get("col_vecs") or [])
    col_norms = list(eff_pack.get("col_norms") or [])
    tpack = eff_pack.get("tpack")
    has_nnls = bool(valid_prims and col_vecs and tpack is not None and len(valid_prims) == len(col_vecs))
    A_mat = np.column_stack(col_vecs) if has_nnls else None
    y_joint = tpack["y_joint"] if has_nnls else None
    rk_to_idx = {comp.make_v21_reaction_exec_key(vp): idx for idx, vp in enumerate(valid_prims)}

    def _eval_and_record(
        base_parent: dict[str, Any],
        cand_rxns: list[dict[str, Any]],
        ed_rxns: list[dict[str, Any]],
        target_witness: dict[str, Any] | None,
        tag_label: str,
    ) -> dict[str, Any] | None:
        if not cand_rxns or not _has_budget():
            return None
        parent_id = base_parent["candidate_id"]
        witness_id = target_witness["witness_key"] if target_witness else ""
        prefit_commitment = _prefit_edit_commitment(ed_rxns)
        r_ent = fit_and_evaluate_v21_candidate_bundle(
            broker,
            cand_rxns,
            F_obs=F_obs,
            allowed_species=allowed_species,
            boundary_species=boundary_species,
            sp_meds=sp_meds,
            existing_rpm=existing_rpm,
            current_digest=archive.current_digest,
            arm=arm,
            candidate_id=archive.next_cid(),
            source_tag=tag_label,
            exporter_policy=exporter_policy,
            allow_use_reserved_budget=allow_use_reserved_budget,
        )
        if not r_ent.get("valid"):
            return None
        reg_r = archive.register(r_ent)
        if target_witness is not None and base_parent.get("valid") and reg_r["xml_sha256"] == r_ent["xml_sha256"]:
            parent_rks = {comp.make_v21_reaction_exec_key(r) for r in base_parent.get("rxns", [])}
            added_cnt = sum(1 for r in reg_r["rxns"] if comp.make_v21_reaction_exec_key(r) not in parent_rks)
            w_rec = build_sharpened_witness_repair_receipt(
                broker,
                slot=slot,
                origin=origin,
                parent_entry=base_parent,
                child_entry=reg_r,
                named_witness=target_witness,
                predeclared_parent_cid=parent_id,
                predeclared_witness_id=witness_id,
                prefit_commitment=prefit_commitment,
                proposed_edit_before_fit=ed_rxns,
                check_minimality=(
                    added_cnt == 1
                    or (2 <= added_cnt <= 5 and bool(reg_r.get("hard_tminus", {}).get("eligible")) and _has_budget())
                ),
            )
            if w_rec is not None:
                new_receipts.append(w_rec)
        return reg_r

    # 1. Iterative multi-step witness closure on up to top-2 refuted current-digest parents
    for orig_parent in refuted_parents[:2]:
        if not _has_budget():
            break
        cur_ent = orig_parent
        for step_idx in range(6):
            if not _has_budget() or cur_ent.get("hard_tminus", {}).get("eligible"):
                break
            cur_unsat = _total_unresolved_tminus_witnesses(cur_ent)
            if cur_unsat == 0:
                break

            _, rescue_pairs = _propose_v21_witness_rescues(
                broker,
                cur_ent,
                native_lib,
                screen_pack=eff_pack,
                floating_set=f_set,
            )
            if not rescue_pairs:
                break

            def _cone_res_of(e_d: dict[str, Any] | None) -> float:
                if e_d is None:
                    return 999.0
                cc = (e_d.get("hard_tminus") or {}).get("flux_cone_cert") or {}
                return float(cc.get("max_rel_residual", cc.get("subspace_rel_residual", 1.0)))

            cur_cone_res = _cone_res_of(cur_ent)
            best_next: dict[str, Any] | None = None
            best_next_unsat = cur_unsat
            best_next_cone_res = cur_cone_res

            def _improves_closure(cand_e: dict[str, Any], u_cand: int) -> bool:
                if cand_e.get("hard_tminus", {}).get("eligible"):
                    return True
                if u_cand < best_next_unsat:
                    return True
                if u_cand == best_next_unsat:
                    c_res = _cone_res_of(cand_e)
                    if c_res + 1e-3 < best_next_cone_res:
                        return True
                    if best_next is not None and abs(c_res - best_next_cone_res) <= 1e-3 and float(cand_e["score"]) < float(best_next["score"]):
                        return True
                return False

            # (a) Test top 2 single/pair minimal repairs first (preserves `is_minimal == True` when 1 edit suffices!)
            for nw_item, ed_rxns in rescue_pairs[:2]:
                if not _has_budget():
                    break
                reg_c = _eval_and_record(
                    cur_ent,
                    list(cur_ent["rxns"]) + [dict(r) for r in ed_rxns],
                    ed_rxns,
                    nw_item,
                    f"witness_rescue_s{step_idx}_{cur_ent['candidate_id']}",
                )
                if reg_c is not None:
                    u_c = _total_unresolved_tminus_witnesses(reg_c)
                    if reg_c.get("hard_tminus", {}).get("eligible"):
                        best_next = reg_c
                        best_next_unsat = 0
                        best_next_cone_res = 0.0
                        break
                    if _improves_closure(reg_c, u_c):
                        best_next = reg_c
                        best_next_unsat = u_c
                        best_next_cone_res = _cone_res_of(reg_c)

            if best_next is not None and best_next_unsat == 0:
                cur_ent = best_next
                break

            # (b) Batched multi-witness closure across up to 4 distinct remaining witnesses simultaneously!
            if len(rescue_pairs) >= 2 and _has_budget():
                batch_edits: list[dict[str, Any]] = []
                seen_batch_rk = {comp.make_v21_reaction_exec_key(r) for r in cur_ent["rxns"]}
                for _, ed_rxns in rescue_pairs[:4]:
                    for r in ed_rxns:
                        rk_e = comp.make_v21_reaction_exec_key(r)
                        if rk_e not in seen_batch_rk:
                            seen_batch_rk.add(rk_e)
                            batch_edits.append(dict(r))
                if len(batch_edits) >= 2:
                    reg_b = _eval_and_record(
                        cur_ent,
                        list(cur_ent["rxns"]) + batch_edits,
                        batch_edits,
                        rescue_pairs[0][0],
                        f"witness_batch_closure_s{step_idx}_{cur_ent['candidate_id']}",
                    )
                    if reg_b is not None:
                        u_b = _total_unresolved_tminus_witnesses(reg_b)
                        if _improves_closure(reg_b, u_b):
                            best_next = reg_b
                            best_next_unsat = u_b
                            best_next_cone_res = _cone_res_of(reg_b)

            # (c) Collinear replacement fallback when pure addition failed to reduce `cur_unsat`
            if best_next is None and has_nnls and A_mat is not None and y_joint is not None and len(cur_ent["rxns"]) >= 2 and _has_budget():
                nw0, ed0 = rescue_pairs[0]
                ed0_rks = [comp.make_v21_reaction_exec_key(r) for r in ed0]
                ed0_idxs = [rk_to_idx[rk] for rk in ed0_rks if rk in rk_to_idx]
                ed0_affected = set()
                for r in ed0:
                    ed0_affected |= (_sp_set_from_pairs(r.get("reactants")) | _sp_set_from_pairs(r.get("products"))) & f_set
                cur_rks_list = [comp.make_v21_reaction_exec_key(r) for r in cur_ent["rxns"]]
                if len(ed0_idxs) == len(ed0):
                    for drop_pos, old_rx in enumerate(cur_ent["rxns"]):
                        old_aff = (_sp_set_from_pairs(old_rx.get("reactants")) | _sp_set_from_pairs(old_rx.get("products"))) & f_set
                        if not (old_aff & ed0_affected):
                            continue
                        kept_idxs = [
                            rk_to_idx[rk]
                            for pos_k, rk in enumerate(cur_rks_list)
                            if pos_k != drop_pos and rk in rk_to_idx
                        ]
                        trial_idxs = list(dict.fromkeys(kept_idxs + ed0_idxs))
                        w_rep, _ = nnls(A_mat[:, trial_idxs], y_joint)
                        w_map = {c_i: float(w_rep[p_i]) for p_i, c_i in enumerate(trial_idxs)}
                        if all(w_map.get(ei, 0.0) > 1e-9 and (w_map[ei] / max(col_norms[ei], 1e-12)) > 1e-12 for ei in ed0_idxs):
                            rep_rxns = [dict(r) for pos_k, r in enumerate(cur_ent["rxns"]) if pos_k != drop_pos] + [dict(r) for r in ed0]
                            reg_rep = _eval_and_record(
                                cur_ent,
                                rep_rxns,
                                ed0,
                                nw0,
                                f"witness_collinear_replace_s{step_idx}_{cur_ent['candidate_id']}",
                            )
                            if reg_rep is not None:
                                u_rep = _total_unresolved_tminus_witnesses(reg_rep)
                                if reg_rep.get("hard_tminus", {}).get("eligible") or u_rep < best_next_unsat:
                                    best_next = reg_rep
                                    best_next_unsat = u_rep
                            break

            if best_next is None or (
                not best_next.get("hard_tminus", {}).get("eligible")
                and best_next_unsat >= cur_unsat
                and not (best_next_unsat == cur_unsat and best_next_cone_res + 1e-3 < cur_cone_res)
            ):
                break
            cur_ent = best_next

        if any(c.get("hard_tminus", {}).get("eligible") for c in archive.get_current_candidates()):
            break

    # 2. Clean-slate witness-first constructive fallback if archive STILL has 0 eligible candidates!
    has_any_eligible = any(
        c.get("hard_tminus", {}).get("eligible") for c in archive.get_current_candidates()
    )
    if not has_any_eligible and _has_budget():
        scaffold_ht = certify_v21_hard_tminus_on_broker(broker, broker.partial_xml)
        virtual_cur: dict[str, Any] = {
            "candidate_id": "scaffold_seed",
            "valid": False,
            "xml": broker.partial_xml,
            "rxns": [],
            "exec_hash": canonical_structure_hash(broker.partial_xml),
            "hard_tminus": scaffold_ht,
        }
        max_clean_steps = min(10, max(4, len(F_obs)))
        for c_step in range(max_clean_steps):
            if not _has_budget() or virtual_cur.get("hard_tminus", {}).get("eligible"):
                break
            prev_u = _total_unresolved_tminus_witnesses(virtual_cur)
            if prev_u == 0:
                break
            _, c_pairs = _propose_v21_witness_rescues(
                broker,
                virtual_cur,
                native_lib,
                screen_pack=eff_pack,
                floating_set=f_set,
            )
            if not c_pairs:
                break
            batch_add: list[dict[str, Any]] = []
            seen_c_rk = {comp.make_v21_reaction_exec_key(r) for r in virtual_cur["rxns"]}
            for _, ed_r in c_pairs[:3]:
                for r in ed_r:
                    rk_c = comp.make_v21_reaction_exec_key(r)
                    if rk_c not in seen_c_rk:
                        seen_c_rk.add(rk_c)
                        batch_add.append(dict(r))
            if not batch_add:
                break
            reg_clean = _eval_and_record(
                virtual_cur,
                list(virtual_cur["rxns"]) + batch_add,
                batch_add,
                c_pairs[0][0],
                f"witness_clean_slate_s{c_step}",
            )
            if reg_clean is None:
                break
            new_u = _total_unresolved_tminus_witnesses(reg_clean)
            old_cr = float(((virtual_cur.get("hard_tminus") or {}).get("flux_cone_cert") or {}).get("max_rel_residual", 1.0))
            new_cr = float(((reg_clean.get("hard_tminus") or {}).get("flux_cone_cert") or {}).get("max_rel_residual", 1.0))
            if (
                not reg_clean.get("hard_tminus", {}).get("eligible")
                and new_u >= prev_u
                and not (new_u == prev_u and new_cr + 1e-3 < old_cr)
            ):
                break
            virtual_cur = reg_clean

    return witness_clauses_prompt, new_receipts


# ---------------------------------------------------------------------------
# 8. Main v2.1 Six-Arm Paid Episode Runner (`run_v21_paid_six_arm_episode`)
# ---------------------------------------------------------------------------

def run_v21_paid_six_arm_episode(
    arm: str,
    broker: ExperimentBroker | ControllerSafeBrokerProxy | PipeOracleBrokerClient | OpaqueEpisodeBrokerWrapper,
    llm_client: LLMClient,
    *,
    episode_handle: str = "EPISODE_01",
    original_model_id: str | None = None,
    relabeler: Any | None = None,
    exporter_policy: str = "preserve",
    target_max_input_tokens: int = V21_TARGET_MAX_INPUT_TOKENS,
    max_output_tokens_hint: int = V21_MAX_OUTPUT_TOKENS,
) -> dict[str, Any]:
    """
    Executes ONE `(episode_handle, arm)` episode through the v2.1 4-slot Dialectical Incumbent-Challenger protocol
    (NO cross-model T+ donor bank — `ROADMAP_UPDATE` & Codex Pass 2 P0-8):
      - P1-1 / P0-1 / P0-2: Wraps `broker` in `OpaqueEpisodeBrokerWrapper` BEFORE building any prompt; audits ZERO
        identifier leaks BEFORE every `llm_client.call()`!
      - P1-2: Keys all candidate fits in `V21CurrentConditionArchive` by `(exec_hash, admitted_condition_digest)`,
        invalidating dropped-term keys on refit and refitting incumbent + challengers FIRST within reserved budget!
      - Schema-Aware `< 7,000` token prompt rendering with ZERO mid-object truncations (including >400-species scaffolds).
      - Uniform Residual-Focused Joint Multi-Reaction Native Synthesis (`rms >= 0.10 * max_rms`, `km_mult in {0.5,1,2,4}`),
        shared reflective ledger, sharpened fail-closed T- witness attribution, and full mixed-corner active probing
        with persistent prospective prediction vetoes.
    """
    canon_arm = canonicalize_v21_arm_name(arm)
    if canon_arm not in V21_PAID_SIX_ARMS:
        raise ValueError(f"Unknown v2.1 paid arm {arm!r}; expected one of {V21_PAID_SIX_ARMS}")
    if "BIOMD" in str(episode_handle).upper():
        raise RuntimeError(f"Opaque episode_handle MUST NOT contain BIOMD: got {episode_handle!r}")

    comp = _load_v21_compiler()

    # P1-1: Wrap in `OpaqueEpisodeBrokerWrapper` whenever not already wrapped!
    if isinstance(broker, OpaqueEpisodeBrokerWrapper):
        opaque_broker: Any = broker
        active_relabeler = relabeler
    elif isinstance(broker, PipeOracleBrokerClient) and relabeler is None and original_model_id is None:
        # Already relabeled out-of-process by parent IPC server in `run_clock5_12_v21.py`!
        opaque_broker = broker
        active_relabeler = None
    else:
        orig_id_for_rel = original_model_id or "ORIG_MODEL"
        active_relabeler = relabeler or _construct_relabeler(
            broker.partial_xml,
            original_model_id=orig_id_for_rel,
            episode_handle=episode_handle,
            action_menu=broker.action_menu,
        )
        opaque_broker = OpaqueEpisodeBrokerWrapper(
            broker,
            active_relabeler,
            episode_handle=episode_handle,
            unmap_for_underlying_broker_lock=True,
        )

    base_obs = opaque_broker.get_baseline()
    info = parse_sbml_structure(opaque_broker.partial_xml)
    F_obs = sorted(s for s in info["pure_reaction_species"] if s in base_obs["amount"] and s in base_obs["conc"])
    boundary_species = sorted(str(s) for s in info["boundary_species"])
    allowed_species = sorted(set(F_obs) | set(boundary_species))

    doc_p = libsbml.readSBMLFromString(opaque_broker.partial_xml)
    model_p = doc_p.getModel()
    species_ics = {
        model_p.getSpecies(i).getId(): float(
            model_p.getSpecies(i).getInitialConcentration()
            if model_p.getSpecies(i).isSetInitialConcentration()
            else (model_p.getSpecies(i).getInitialAmount() if model_p.getSpecies(i).isSetInitialAmount() else 0.0)
        )
        for i in range(model_p.getNumSpecies())
    }
    sorted_retained_rxns = sorted(
        (
            {
                "id": str(r["id"]),
                "reversible": bool(r.get("reversible", False)),
                "reactants": sorted(str(sp) for sp, _ in r["reactants"]),
                "products": sorted(str(sp) for sp, _ in r["products"]),
                "modifiers": sorted(str(m) for m in r["modifiers"]),
            }
            for r in info["reactions"]
        ),
        key=lambda rx_d: (
            bool(rx_d["reversible"]),
            tuple(rx_d["reactants"]),
            tuple(rx_d["products"]),
            tuple(rx_d["modifiers"]),
            str(rx_d["id"]),
        ),
    )
    scaffold_summary = {
        "floating_species": sorted(info["floating_species"]),
        "pure_reaction_species": F_obs,
        "boundary_species": boundary_species,
        "constant_species": sorted(info["constant_species"]),
        "species_comp": dict(sorted(info["species_comp"].items())),
        "species_has_only_sub": dict(sorted(info["species_has_only_sub"].items())),
        "comp_volumes": dict(sorted(info["comp_volumes"].items())),
        "initial_values": dict(sorted(species_ics.items())),
        "num_retained_reactions": int(info["num_reactions"]),
        "retained_reactions": sorted_retained_rxns,
        "num_rules": int(info["num_rules"]),
        "num_events": int(info["num_events"]),
    }

    precommitted_probes = _pick_precommitted_probes(opaque_broker.action_menu, k=opaque_broker.budget.max_perts)

    init_digest = compute_admitted_condition_digest(opaque_broker.observations)
    archive = V21CurrentConditionArchive(init_digest)

    incumbent_cid: str | None = None
    challenger_cids: list[str] = []
    challenger_notes: dict[str, dict[str, Any]] = {}
    incumbent_displacement_log: list[dict[str, Any]] = []

    # Static_PreProbe1_Union frozen state (built & hashed strictly BEFORE Probe 1 — NO donor bank!)
    static_index_frozen = False
    static_index_sha256: str | None = None
    static_index_perts_at_freeze: int | None = None
    static_index_specs: dict[tuple, list[dict[str, Any]]] = {}
    static_prioritized_cids: list[str] = []
    static_refit_out_of_index_discards = 0

    rendered_prompts_all: list[str] = []
    llm_slot_logs: list[dict[str, Any]] = []
    call_feedback_history: list[dict[str, Any]] = []
    reflection_ledger: list[dict[str, Any]] = []
    ablation_history: list[dict[str, Any]] = []
    purchased_probe_outcomes: list[dict[str, Any]] = []
    active_probe_receipts: list[dict[str, Any]] = []
    witness_repair_receipts: list[dict[str, Any]] = []
    vetoed_challenger_pairs: set[tuple[str, str]] = set()
    residual_joint_bundles_evaluated = 0
    screen_pack_by_digest: dict[str, dict[str, Any]] = {}

    def _sync_incumbent_and_challengers(
        prospective_check: dict[str, Any] | None = None,
        *,
        tournament_phase: str = "slot_sync",
        probe_condition_id: str | None = None,
    ) -> None:
        nonlocal incumbent_cid, challenger_cids
        cur_list = archive.get_current_candidates()
        if arm in STATIC_PREPROBE1_ARMS and static_index_frozen:
            cur_list = [c for c in cur_list if c["exec_key"] in static_index_specs]
        if arm in HARD_TMINUS_ARMS:
            elig_list = [c for c in cur_list if c.get("hard_tminus", {}).get("eligible")]
            pool = elig_list if elig_list else cur_list
        else:
            pool = cur_list

        if not pool:
            incumbent_cid = None
            challenger_cids = []
            return

        inc_ent = archive.get_by_cid_current(incumbent_cid)
        if inc_ent is not None and arm in STATIC_PREPROBE1_ARMS and static_index_frozen and inc_ent["exec_key"] not in static_index_specs:
            inc_ent = None
        if inc_ent is None:
            # Prefer a simple parsimonious candidate (`native_simple_incumbent` or best score) as initial incumbent
            simple_pool = [c for c in pool if "incumbent" in str(c.get("source_tag", ""))]
            inc_ent = simple_pool[0] if simple_pool else pool[0]
            incumbent_cid = inc_ent["candidate_id"]

        # Test whether any current challenger EARNS incumbent replacement (enforcing persistent prospective vetoes)!
        ordered_candidates = [archive.get_by_cid_current(cid) for cid in challenger_cids]
        ordered_candidates = [
            c for c in ordered_candidates
            if c is not None and (not (arm in STATIC_PREPROBE1_ARMS and static_index_frozen) or c["exec_key"] in static_index_specs)
        ] + [
            c for c in pool if c["candidate_id"] != incumbent_cid and c["candidate_id"] not in challenger_cids
        ]
        for chal_cand in ordered_candidates:
            if chal_cand is None or inc_ent is None:
                continue
            verdict = evaluate_challenger_earns_replacement(
                inc_ent,
                chal_cand,
                arm=arm,
                current_digest=archive.current_digest,
                prospective_probe_check=prospective_check,
                vetoed_challenger_pairs=vetoed_challenger_pairs,
            )
            if verdict["challenger_displaced_incumbent"]:
                old_id = inc_ent["candidate_id"]
                old_exec_hash = inc_ent["exec_hash"]
                old_xml_sha = inc_ent["xml_sha256"]
                inc_ent = chal_cand
                incumbent_cid = chal_cand["candidate_id"]
                incumbent_displacement_log.append({
                    "digest": archive.current_digest,
                    "phase": tournament_phase,
                    "condition_id": probe_condition_id,
                    "old_incumbent_id": old_id,
                    "old_incumbent_exec_hash": old_exec_hash,
                    "old_incumbent_xml_sha256": old_xml_sha,
                    "new_incumbent_id": incumbent_cid,
                    "new_incumbent_exec_hash": inc_ent["exec_hash"],
                    "new_incumbent_xml_sha256": inc_ent["xml_sha256"],
                    "reason": verdict["reason"],
                })
                if old_exec_hash != inc_ent["exec_hash"]:
                    inc_chain = set(inc_ent.get("lineage_xml_sha256s") or [inc_ent["xml_sha256"]])
                    for wr in witness_repair_receipts:
                        if wr.get("child_xml_sha256") in inc_chain and wr["child_exec_hash"] == inc_ent["exec_hash"]:
                            wr["displaced_incumbent"] = True
                            wr["displaced_prior_incumbent_exec_hash"] = old_exec_hash
                break

        # Refresh top <= 2 structurally distinct non-vetoed challengers against current incumbent
        new_chals: list[str] = []
        seen_ek = {inc_ent["exec_key"]} if inc_ent is not None else set()
        inc_eh_now = str(inc_ent["exec_hash"]) if inc_ent is not None else ""
        for c in pool:
            if c["exec_key"] not in seen_ek and (inc_eh_now, str(c["exec_hash"])) not in vetoed_challenger_pairs:
                seen_ek.add(c["exec_key"])
                new_chals.append(c["candidate_id"])
                if c["candidate_id"] not in challenger_notes:
                    challenger_notes[c["candidate_id"]] = {
                        "role": "challenger",
                        "parent_id": incumbent_cid,
                        "source_tag": c["source_tag"],
                    }
            if len(new_chals) >= 2:
                break
        challenger_cids = new_chals

    # -----------------------------------------------------------------------
    # Execute Exact 4-Slot Decision Contract (`slot = 0, 1, 2, 3`)
    # -----------------------------------------------------------------------
    for slot in range(4):
        cur_digest = compute_admitted_condition_digest(opaque_broker.observations)
        sp_meds = _compute_all_species_medians(allowed_species, opaque_broker.observations, opaque_broker.partial_xml)
        allow_new = not (arm in STATIC_PREPROBE1_ARMS and static_index_frozen)

        native_lib = (
            build_v21_native_primitive_library(
                F_obs,
                boundary_species,
                sp_meds,
                info["rpm_set"],
                observations=opaque_broker.observations,
                exporter_policy=exporter_policy,
            )
            if (allow_new and F_obs)
            else []
        )
        top_prims_summ, native_seeds, screen_pack = (
            _screen_and_build_v21_native_seeds(
                opaque_broker,
                native_lib=native_lib,
                F_obs=F_obs,
                allowed_species=allowed_species,
                sp_meds=sp_meds,
                return_screen_pack=True,
            )
            if (slot in (0, 1, 2) and allow_new and F_obs)
            else ([], [], screen_pack_by_digest.get(cur_digest))
        )
        if screen_pack is not None and screen_pack.get("valid_prims"):
            screen_pack_by_digest[cur_digest] = screen_pack

        # Evaluate native incumbent + native single-reaction add/delete challengers within exploratory headroom
        if slot in (0, 1, 2) and allow_new and F_obs:
            for s_tag, s_rxns in native_seeds:
                if not _budget_has_exploratory_headroom(opaque_broker.budget):
                    break
                ent = fit_and_evaluate_v21_candidate_bundle(
                    opaque_broker,
                    s_rxns,
                    F_obs=F_obs,
                    allowed_species=allowed_species,
                    boundary_species=boundary_species,
                    sp_meds=sp_meds,
                    existing_rpm=info["rpm_set"],
                    current_digest=archive.current_digest,
                    arm=arm,
                    candidate_id=archive.next_cid(),
                    source_tag=s_tag,
                    exporter_policy=exporter_policy,
                )
                if ent.get("valid"):
                    archive.register(ent)

            _sync_incumbent_and_challengers()

            # Keep a cheap single-reaction addition or deletion challenger alongside incumbent!
            inc_now = archive.get_by_cid_current(incumbent_cid)
            if inc_now is not None and _budget_has_exploratory_headroom(opaque_broker.budget):
                if len(inc_now["rxns"]) >= 2:
                    min_idx = int(np.argmin([float(r.get("rate", 0.0)) for r in inc_now["rxns"]]))
                    del_rxns = [dict(r) for k, r in enumerate(inc_now["rxns"]) if k != min_idx]
                    del_ent = fit_and_evaluate_v21_candidate_bundle(
                        opaque_broker,
                        del_rxns,
                        F_obs=F_obs,
                        allowed_species=allowed_species,
                        boundary_species=boundary_species,
                        sp_meds=sp_meds,
                        existing_rpm=info["rpm_set"],
                        current_digest=archive.current_digest,
                        arm=arm,
                        candidate_id=archive.next_cid(),
                        source_tag=f"single_rxn_delete_from_{inc_now['candidate_id']}",
                        exporter_policy=exporter_policy,
                    )
                    if del_ent.get("valid"):
                        reg_d = archive.register(del_ent)
                        challenger_notes[reg_d["candidate_id"]] = {
                            "role": "simpler_single_delete_challenger",
                            "parent_id": inc_now["candidate_id"],
                        }

        # Uniform Residual-Focused Joint Multi-Reaction Native Synthesis across ALL 6 paid arms!
        if slot in (0, 1, 2) and allow_new and F_obs and _budget_has_exploratory_headroom(opaque_broker.budget):
            inc_now = archive.get_by_cid_current(incumbent_cid)
            joint_seeds = _build_v21_residual_focused_joint_native_seeds(
                opaque_broker,
                F_obs=F_obs,
                allowed_species=allowed_species,
                boundary_species=boundary_species,
                sp_meds=sp_meds,
                existing_rpm=info["rpm_set"],
                incumbent_entry=inc_now,
                screen_pack=screen_pack,
                exporter_policy=exporter_policy,
            )
            for j_tag, j_rxns in joint_seeds:
                if not _budget_has_exploratory_headroom(opaque_broker.budget):
                    break
                j_ent = fit_and_evaluate_v21_candidate_bundle(
                    opaque_broker,
                    j_rxns,
                    F_obs=F_obs,
                    allowed_species=allowed_species,
                    boundary_species=boundary_species,
                    sp_meds=sp_meds,
                    existing_rpm=info["rpm_set"],
                    current_digest=archive.current_digest,
                    arm=arm,
                    candidate_id=archive.next_cid(),
                    source_tag=j_tag,
                    exporter_policy=exporter_policy,
                )
                residual_joint_bundles_evaluated += 1
                if j_ent.get("valid"):
                    reg_j = archive.register(j_ent)
                    challenger_notes[reg_j["candidate_id"]] = {
                        "role": "residual_focused_joint_native_challenger",
                        "parent_id": inc_now["candidate_id"] if inc_now else "scaffold",
                    }

        # Hard T- arms ONLY: iterative multi-step sharpened witness closure & subedit minimality check
        witness_clauses_prompt: list[dict[str, Any]] = []
        refuted_current: list[dict[str, Any]] = []
        if arm in HARD_TMINUS_ARMS and F_obs:
            has_elig_pre = any(
                c.get("hard_tminus", {}).get("eligible") for c in archive.get_current_candidates()
            )
            if (slot in (0, 1, 2) and allow_new) or (slot == 3 and not has_elig_pre):
                w_clauses, new_w_recs = _run_v21_witness_closure_on_refuted_parents(
                    opaque_broker,
                    archive=archive,
                    native_lib=native_lib,
                    F_obs=F_obs,
                    allowed_species=allowed_species,
                    boundary_species=boundary_species,
                    sp_meds=sp_meds,
                    existing_rpm=info["rpm_set"],
                    arm=arm,
                    slot=slot,
                    origin="witness_rescue_engine",
                    exporter_policy=exporter_policy,
                    screen_pack=screen_pack,
                    allow_use_reserved_budget=(slot == 3),
                )
                witness_clauses_prompt = w_clauses
                witness_repair_receipts.extend(new_w_recs)
            refuted_current = [
                c for c in archive.get_current_candidates()
                if c.get("hard_tminus", {}).get("refuted")
            ]
            if not witness_clauses_prompt and refuted_current:
                witness_clauses_prompt = [
                    dict(w, parent_candidate_id=refuted_current[0]["candidate_id"])
                    for w in _extract_named_witnesses_from_cert(refuted_current[0]["hard_tminus"])
                ]

        _sync_incumbent_and_challengers()

        # Before Slot 3 call, polish incumbent + top challenger within reserved budget so Call 3 sees polished fits!
        # In hard-T- arms, reject any polish step that introduces a hard-T- refutation (retaining unpolished eligible pt)!
        if slot == 3 and not opaque_broker.budget.exhausted():
            polish_cids = [cid for cid in ([incumbent_cid] + challenger_cids) if cid is not None][:2]
            for pcid in polish_cids:
                pt = archive.get_by_cid_current(pcid)
                if pt is None or pt.get("polished") or opaque_broker.budget.exhausted():
                    continue
                pol_ent, improved = polish_v21_candidate_training_admitted(
                    opaque_broker,
                    pt,
                    current_digest=archive.current_digest,
                    max_nfev=16,
                )
                if arm in HARD_TMINUS_ARMS:
                    pol_ht = certify_v21_hard_tminus_on_broker(opaque_broker, pol_ent["xml"])
                    if improved and pol_ht.get("refuted") and pt.get("hard_tminus", {}).get("eligible"):
                        # Reject hard-T- violating polish; retain certified unpolished entry!
                        pt_keep = dict(pt, polished=True, polished_improved=False)
                        pt_keep["hard_tminus"] = certify_v21_hard_tminus_on_broker(opaque_broker, pt_keep["xml"])
                        archive.active_by_cid[pcid] = pt_keep
                        continue
                    pol_ent["hard_tminus"] = pol_ht
                pol_ent["polished"] = True
                pol_ent["polished_improved"] = bool(improved)
                archive.active_by_cid[pcid] = pol_ent
            _sync_incumbent_and_challengers()

        static_meta_prompt = (
            {
                "frozen": static_index_frozen,
                "static_index_sha256": static_index_sha256,
                "indexed_candidate_count": len(static_index_specs),
                "prioritized_candidate_ids": list(static_prioritized_cids),
            }
            if arm in STATIC_PREPROBE1_ARMS
            else None
        )

        inc_for_prompt = archive.get_by_cid_current(incumbent_cid)
        chals_for_prompt = [
            c for c in (archive.get_by_cid_current(cid) for cid in challenger_cids) if c is not None
        ]

        archive_for_prompt = [
            c for c in archive.get_current_candidates()
            if not (arm in STATIC_PREPROBE1_ARMS and static_index_frozen) or c["exec_key"] in static_index_specs
        ]

        prompt_str, prompt_telemetry = render_v21_schema_aware_prompt(
            arm=arm,
            slot=slot,
            episode_handle=episode_handle,
            current_digest=archive.current_digest,
            scaffold_summary=scaffold_summary,
            observations=opaque_broker.observations,
            action_menu=opaque_broker.action_menu,
            budget_receipt=opaque_broker.budget.receipt(),
            incumbent_entry=inc_for_prompt,
            challenger_entries=chals_for_prompt,
            challenger_notes=challenger_notes,
            archive_candidates=archive_for_prompt,
            top_primitives=top_prims_summ,
            purchased_probe_outcomes=purchased_probe_outcomes,
            call_feedback_history=call_feedback_history,
            reflection_ledger=reflection_ledger if arm in REFLECTIVE_INCUMBENT_ARMS else None,
            static_index_meta=static_meta_prompt,
            prioritized_candidate_ids=static_prioritized_cids if arm in STATIC_PREPROBE1_ARMS else None,
            refuted_repair_candidates=refuted_current if arm in HARD_TMINUS_ARMS else None,
            witness_repair_clauses=witness_clauses_prompt if arm in HARD_TMINUS_ARMS else None,
            ablation_history=ablation_history,
            supported_kinetic_kinds=comp.V21_SUPPORTED_KINETIC_KINDS,
            target_max_input_tokens=target_max_input_tokens,
            hard_max_input_tokens=V21_HARD_MAX_INPUT_TOKENS,
            max_output_tokens_hint=max_output_tokens_hint,
        )
        rendered_prompts_all.append(prompt_str)

        # P0-1 / P0-2 / P1-1 MANDATORY PRE-DISPATCH ZERO-LEAK RPC AUDIT BEFORE CALLING LLM!
        if hasattr(opaque_broker, "verify_prompt_zero_leak"):
            opaque_broker.verify_prompt_zero_leak(prompt_str, prompt_telemetry)
        elif hasattr(opaque_broker, "audit_zero_identifier_leak"):
            opaque_broker.audit_zero_identifier_leak([prompt_str], prompt_telemetry)
        else:
            run_zero_identifier_leak_audit_or_raise(
                active_relabeler,
                rendered_prompts=[prompt_str],
                action_menu=opaque_broker.action_menu,
                receipts=prompt_telemetry,
            )

        llm_res = llm_client.call(
            prompt_str,
            slot_meta={"model_id": episode_handle, "episode_handle": episode_handle, "arm": arm, "slot": slot},
        )
        parsed = llm_res.get("parsed_json") if llm_res.get("parse_ok") else None

        is_mock_backend = bool(llm_res.get("is_mock_backend", False))
        slot_live_launches = int(
            llm_res.get("live_cli_launches", 0 if is_mock_backend else llm_res.get("cli_launches", 1))
        )
        slot_mock_calls = int(llm_res.get("mock_slot_calls", 1 if is_mock_backend else 0))

        llm_slot_logs.append({
            "slot": slot,
            "episode_handle": episode_handle,
            "admitted_condition_digest": archive.current_digest,
            "parse_ok": bool(llm_res.get("parse_ok")),
            "cli_launches": slot_live_launches,
            "live_cli_launches": slot_live_launches,
            "mock_slot_calls": slot_mock_calls,
            "is_mock_backend": is_mock_backend,
            "input_chars": int(llm_res.get("input_chars", len(prompt_str))),
            "output_chars": int(llm_res.get("output_chars", 0)),
            "estimated_input_tokens": int(llm_res.get("estimated_input_tokens", prompt_telemetry["estimated_input_tokens"])),
            "estimated_output_tokens": int(llm_res.get("estimated_output_tokens", 0)),
            "output_within_2000_tokens": bool(llm_res.get("output_within_2000_tokens", True)),
            "zero_mid_object_truncation": True,
            "prompt_section_tokens": prompt_telemetry["prompt_section_tokens"],
            "omitted_entries": prompt_telemetry["omitted_entries"],
            "effective_prompt_sha256": prompt_telemetry["effective_prompt_sha256"],
            "wall_sec": float(llm_res.get("wall_sec", 0.0)),
            "model": llm_res.get("model"),
            "effort": llm_res.get("effort"),
            "account": llm_res.get("account"),
            "error": llm_res.get("error"),
        })

        slot_feedback: dict[str, Any] = {
            "slot": slot,
            "parse_ok": parsed is not None,
            "evaluated_bundles": [],
            "rejected_bundles": [],
        }

        # P1-4a: Update shared `structured_reflection_ledger` for ALL 4 reflective incumbent arms!
        if arm in REFLECTIVE_INCUMBENT_ARMS:
            inc_cur = archive.get_by_cid_current(incumbent_cid)
            refl_obj = (
                parsed.get("reflection")
                if (isinstance(parsed, dict) and isinstance(parsed.get("reflection"), dict))
                else {}
            )
            reflection_ledger.append({
                "slot": slot,
                "admitted_condition_digest": archive.current_digest[:16],
                "incumbent_id": inc_cur["candidate_id"] if inc_cur else None,
                "incumbent_train_smape": round(float(inc_cur["train_smape"]), 6) if inc_cur else None,
                "incumbent_prediction_check": str(
                    refl_obj.get("incumbent_prediction_check", refl_obj.get("previous_prediction", ""))
                )[:200],
                "conflicting_observation": str(
                    refl_obj.get("conflicting_observation", refl_obj.get("observed_residual", ""))
                )[:200],
                "challenger_justification": str(
                    refl_obj.get("challenger_justification", refl_obj.get("proposed_explanation", ""))
                )[:200],
                "revision_decision": str(
                    refl_obj.get("revision_decision", refl_obj.get("revision", ""))
                )[:120],
            })

        # Static_PreProbe1_Union `prioritize_candidate_ids` on Slots 1..2
        if arm in STATIC_PREPROBE1_ARMS and slot in (1, 2) and isinstance(parsed, dict):
            raw_prio = parsed.get("prioritize_candidate_ids")
            if isinstance(raw_prio, list):
                valid_prio = []
                for item_id in raw_prio:
                    if isinstance(item_id, str):
                        cid_c = item_id.strip()
                        if archive.get_by_cid_current(cid_c) is not None and cid_c not in valid_prio:
                            valid_prio.append(cid_c)
                static_prioritized_cids = valid_prio
                slot_feedback["prioritized_candidate_ids"] = list(static_prioritized_cids)

        # Evaluate LLM-proposed challenger bundles on Slots 0, 1, 2
        if slot in (0, 1, 2) and isinstance(parsed, dict) and F_obs:
            raw_bundles = parsed.get("candidate_bundles", [])
            if isinstance(raw_bundles, list):
                # Slot 2 allows one residual-directed structural revision and its simpler rival (up to 3 bundles/slot)
                max_b = 2 if slot == 2 else 3
                for b_idx, b_item in enumerate(raw_bundles[:max_b]):
                    if isinstance(b_item, dict):
                        rx_list = b_item.get("reactions", [])
                        b_label = str(b_item.get("label", f"llm_s{slot}_b{b_idx}"))[:48]
                        parent_ref_id = str(b_item.get("parent_candidate_id", b_item.get("parent_cid")) or "")
                    elif isinstance(b_item, list):
                        rx_list = b_item
                        b_label = f"llm_s{slot}_b{b_idx}"
                        parent_ref_id = ""
                    else:
                        continue
                    if not isinstance(rx_list, list) or not rx_list:
                        continue

                    if arm in STATIC_PREPROBE1_ARMS and static_index_frozen:
                        norm_prev = []
                        ok_all = True
                        for r_raw in rx_list:
                            nr, _ = comp.normalize_v21_reaction_spec(
                                r_raw, allowed_species, F_obs, boundary_species, sp_meds, info["rpm_set"], exporter_policy=exporter_policy
                            )
                            if nr is None:
                                ok_all = False
                                break
                            norm_prev.append(nr)
                        if not ok_all or comp.make_v21_bundle_exec_key(norm_prev) not in static_index_specs:
                            slot_feedback["rejected_bundles"].append({
                                "label": b_label,
                                "reason": "rejected_outside_frozen_static_index",
                            })
                            continue

                    repair_binding = _predeclared_llm_repair(b_item, archive) if arm in HARD_TMINUS_ARMS else None
                    proposed_additions = []
                    if repair_binding is not None:
                        ref_parent, witness = repair_binding
                        parent_keys = {comp.make_v21_reaction_exec_key(r) for r in ref_parent["rxns"]}
                        for raw in rx_list:
                            norm, _ = comp.normalize_v21_reaction_spec(
                                raw, allowed_species, F_obs, boundary_species, sp_meds,
                                info["rpm_set"], exporter_policy=exporter_policy,
                            )
                            if norm is not None and comp.make_v21_reaction_exec_key(norm) not in parent_keys:
                                proposed_additions.append(norm)
                        prefit_commitment = _prefit_edit_commitment(proposed_additions)

                    ent = fit_and_evaluate_v21_candidate_bundle(
                        opaque_broker,
                        rx_list,
                        F_obs=F_obs,
                        allowed_species=allowed_species,
                        boundary_species=boundary_species,
                        sp_meds=sp_meds,
                        existing_rpm=info["rpm_set"],
                        current_digest=archive.current_digest,
                        arm=arm,
                        candidate_id=archive.next_cid(),
                        source_tag=f"llm_slot{slot}:{b_label}",
                        exporter_policy=exporter_policy,
                    )
                    if ent.get("valid"):
                        # P0-9: Enforce Static_PreProbe1_Union frozen index AFTER fitting too (catches zero-weight drops)!
                        if arm in STATIC_PREPROBE1_ARMS and static_index_frozen and ent["exec_key"] not in static_index_specs:
                            static_refit_out_of_index_discards += 1
                            slot_feedback["rejected_bundles"].append({
                                "label": b_label,
                                "reason": "rejected_post_fit_pruned_outside_frozen_static_index",
                            })
                            continue

                        reg = archive.register(ent)
                        challenger_notes[reg["candidate_id"]] = {
                            "role": str(b_item.get("role", "challenger")) if isinstance(b_item, dict) else "challenger",
                            "parent_id": parent_ref_id or None,
                            "explains_observation": str(b_item.get("explains_observation", ""))[:80] if isinstance(b_item, dict) else "",
                            "prospective_contrast": str(b_item.get("prospective_contrast", ""))[:120] if isinstance(b_item, dict) else "",
                        }
                        slot_feedback["evaluated_bundles"].append({
                            "candidate_id": reg["candidate_id"],
                            "exec_hash": reg["exec_hash"],
                            "train_smape": round(float(reg["train_smape"]), 6),
                        })

                        if repair_binding is not None and reg["xml_sha256"] == ent["xml_sha256"]:
                            w_rec = build_sharpened_witness_repair_receipt(
                                opaque_broker, slot=slot, origin="llm_proposal",
                                parent_entry=ref_parent, child_entry=reg, named_witness=witness,
                                predeclared_parent_cid=ref_parent["candidate_id"],
                                predeclared_witness_id=witness["witness_key"],
                                prefit_commitment=prefit_commitment,
                                proposed_edit_before_fit=proposed_additions,
                            )
                            if w_rec is not None:
                                witness_repair_receipts.append(w_rec)
                    else:
                        slot_feedback["rejected_bundles"].append({
                            "label": b_label,
                            "reason": ent.get("reason", "invalid"),
                        })

        _sync_incumbent_and_challengers()

        # Static_PreProbe1_Union: FREEZE & HASH candidate universe strictly BEFORE Probe 1!
        if arm in STATIC_PREPROBE1_ARMS and slot == 0 and not static_index_frozen:
            for base_ent in archive.get_current_candidates():
                static_index_specs[base_ent["exec_key"]] = [dict(r) for r in base_ent["rxns"]]
            canonical_index_hashes = sorted(
                comp.v21_bundle_exec_hash(rx_l) for rx_l in static_index_specs.values()
            )
            static_index_sha256 = hashlib.sha256(
                json.dumps(canonical_index_hashes, sort_keys=True).encode("utf-8")
            ).hexdigest()
            static_index_perts_at_freeze = int(opaque_broker.budget.perts_used)
            static_index_frozen = True

        # Purchase Probe 1 (end of Slot 0) and Probe 2 (end of Slot 1), then advance digest & refit!
        if slot in (0, 1) and opaque_broker.budget.perts_used < opaque_broker.budget.max_perts:
            inc_pre_probe = archive.get_by_cid_current(incumbent_cid)
            pre_probe_inc_hash = inc_pre_probe["exec_hash"] if inc_pre_probe else None
            prosp_note: dict[str, Any] = {}
            pair_ctx: dict[str, Any] | None = None
            new_obs: dict[str, Any] | None = None

            if arm in LLM_PROBE_CHOICE_ARMS:
                chosen_cid = ""
                if isinstance(parsed, dict) and isinstance(parsed.get("choose_probe_condition_id"), str):
                    chosen_cid = parsed["choose_probe_condition_id"].strip()
                if not chosen_cid:
                    purchased_set = {o["condition_id"] for o in opaque_broker.observations}
                    rem_m = [a for a in opaque_broker.action_menu if a["condition_id"] not in purchased_set]
                    chosen_cid = rem_m[0]["condition_id"] if rem_m else ""
                prosp_note = {
                    "policy": "llm_direct_menu_choice",
                    "slot": slot,
                    "requested_cid": chosen_cid,
                    "committed_probe_prediction": (
                        parsed.get("committed_probe_prediction") if isinstance(parsed, dict) else None
                    ),
                }
                new_obs = opaque_broker.request_perturbation(chosen_cid, prospective_note=prosp_note)
            elif arm in PASSIVE_PROBE_ARMS:
                pre_cid = precommitted_probes[slot]["condition_id"] if slot < len(precommitted_probes) else ""
                prosp_note = {"policy": "precommitted_episode_fixed", "slot": slot}
                new_obs = opaque_broker.request_perturbation(pre_cid, prospective_note=prosp_note)
            elif arm in DECISION_ACTIVE_ARMS:
                pool_active = archive.get_current_candidates()
                if arm in HARD_TMINUS_ARMS:
                    pool_active = [c for c in pool_active if c.get("hard_tminus", {}).get("eligible")]
                inc_active = (
                    inc_pre_probe
                    if (inc_pre_probe and (arm not in HARD_TMINUS_ARMS or inc_pre_probe.get("hard_tminus", {}).get("eligible")))
                    else (pool_active[0] if pool_active else None)
                )
                chosen_act, prosp_note, pair_ctx = select_v21_incumbent_challenger_active_probe(
                    opaque_broker,
                    incumbent=inc_active,
                    candidates=pool_active,
                    current_digest=archive.current_digest,
                    preferred_challenger_ids=challenger_cids,
                )
                new_obs = opaque_broker.request_perturbation(chosen_act["condition_id"], prospective_note=prosp_note)

            # Advance `admitted_condition_digest` & refit incumbent + challengers FIRST using reserved budget!
            contested_inc_pre_cid = pair_ctx["incumbent"]["candidate_id"] if pair_ctx is not None else None
            contested_chal_pre_cid = pair_ctx["challenger"]["candidate_id"] if pair_ctx is not None else None
            post_refit_pair_ents: tuple[dict[str, Any] | None, dict[str, Any] | None] | None = None

            new_digest = compute_admitted_condition_digest(opaque_broker.observations)
            if new_digest != archive.current_digest:
                priority_cids = [
                    cid
                    for cid in (
                        [incumbent_cid, contested_inc_pre_cid, contested_chal_pre_cid]
                        + list(challenger_cids)
                        + list(static_prioritized_cids)
                    )
                    if cid is not None
                ]
                old_to_refit = archive.snapshot_for_refit_and_advance_digest(
                    new_digest,
                    priority_cids=priority_cids,
                )
                sp_meds_post = _compute_all_species_medians(
                    allowed_species, opaque_broker.observations, opaque_broker.partial_xml
                )
                max_refit = len(old_to_refit) if arm in STATIC_PREPROBE1_ARMS else min(len(old_to_refit), 10)
                id_remap: dict[str, str] = {}

                for idx_rf, old_ent in enumerate(old_to_refit[:max_refit]):
                    if opaque_broker.budget.exhausted():
                        break
                    # Top 4 (incumbent + up to 2 challengers + 1 rival) are ALWAYS allowed to use reserved refit budget!
                    use_reserve = (idx_rf < 4) or (arm in STATIC_PREPROBE1_ARMS)
                    refitted = fit_and_evaluate_v21_candidate_bundle(
                        opaque_broker,
                        old_ent["rxns"],
                        F_obs=F_obs,
                        allowed_species=allowed_species,
                        boundary_species=boundary_species,
                        sp_meds=sp_meds_post,
                        existing_rpm=info["rpm_set"],
                        current_digest=archive.current_digest,
                        arm=arm,
                        candidate_id=old_ent["candidate_id"],
                        source_tag=old_ent["source_tag"],
                        exporter_policy=exporter_policy,
                        allow_use_reserved_budget=use_reserve,
                    )
                    if arm in STATIC_PREPROBE1_ARMS and static_index_frozen and refitted.get("valid"):
                        if refitted["exec_key"] not in static_index_specs:
                            static_refit_out_of_index_discards += 1
                            archive.invalidated_exec_keys.append({
                                "old_candidate_id": old_ent["candidate_id"],
                                "old_exec_hash": old_ent["exec_hash"],
                                "new_candidate_id": None,
                                "new_exec_hash": refitted["exec_hash"],
                                "reason": "static_refit_dropped_outside_frozen_index",
                                "digest": archive.current_digest,
                            })
                            continue

                    reg_rf, _ = archive.register_refitted_candidate(old_ent, refitted)
                    if reg_rf is not None:
                        id_remap[old_ent["candidate_id"]] = reg_rf["candidate_id"]

                # P1-1: Rebuild 1-to-1 `exec_key_to_cid` bijection cleanly after refit loop!
                archive.rebuild_exec_key_index()
                id_remap = {old_c: new_c for old_c, new_c in id_remap.items() if new_c in archive.active_by_cid}

                _carry_prospective_vetoes_across_refits(vetoed_challenger_pairs, old_to_refit, id_remap, archive)
                incumbent_cid = id_remap.get(incumbent_cid or "")
                challenger_cids = [id_remap[c] for c in challenger_cids if c in id_remap]
                if arm in STATIC_PREPROBE1_ARMS and static_prioritized_cids:
                    static_prioritized_cids = [id_remap[c] for c in static_prioritized_cids if c in id_remap]
                if pair_ctx is not None:
                    post_refit_pair_ents = (
                        archive.get_by_cid_current(id_remap.get(contested_inc_pre_cid or "")),
                        archive.get_by_cid_current(id_remap.get(contested_chal_pre_cid or "")),
                    )
            elif pair_ctx is not None:
                post_refit_pair_ents = (
                    archive.get_by_cid_current(contested_inc_pre_cid),
                    archive.get_by_cid_current(contested_chal_pre_cid),
                )

            # Evaluate prospective probe prediction errors BEFORE updating incumbent replacement, then update!
            prosp_err_now = score_v21_committed_probe_predictions(
                new_obs, prosp_note, pair_ctx,
                post_refit_pair_entries=post_refit_pair_ents, current_digest=archive.current_digest,
                vetoed_challenger_pairs=vetoed_challenger_pairs,
            )
            _sync_incumbent_and_challengers(
                prospective_check=prosp_err_now,
                tournament_phase="post_probe_tournament",
                probe_condition_id=(new_obs["condition_id"] if new_obs else None),
            )
            post_inc = archive.get_by_cid_current(incumbent_cid)
            post_probe_inc_hash = post_inc["exec_hash"] if post_inc else None

            realized_upd = evaluate_v21_prospective_probe_after_refit(
                new_obs,
                prosp_note,
                pair_ctx,
                pre_refit_incumbent_exec_hash=pre_probe_inc_hash,
                post_refit_incumbent_exec_hash=post_probe_inc_hash,
                post_refit_pair_entries=post_refit_pair_ents,
                arm=arm,
                current_digest=archive.current_digest,
                vetoed_challenger_pairs=vetoed_challenger_pairs,
            )
            if opaque_broker.probe_log:
                opaque_broker.probe_log[-1]["realized_update"] = realized_upd
                opaque_broker.probe_log[-1]["post_probe_winner_exec_key"] = post_probe_inc_hash
                opaque_broker.probe_log[-1]["current_condition_digest"] = archive.current_digest
            if arm in DECISION_ACTIVE_ARMS:
                active_probe_receipts.append({
                    "slot": slot,
                    "condition_id": new_obs["condition_id"] if new_obs else None,
                    "active_probe_status": prosp_note.get("active_probe_status", "fallback"),
                    "prospective": prosp_note,
                    "realized_update": realized_upd,
                    "active_discrimination_qualified": realized_upd["active_discrimination_qualified"],
                    "active_outcome_kind": realized_upd["active_outcome_kind"],
                    "post_probe_winner_exec_key": post_probe_inc_hash,
                })
            purchased_probe_outcomes.append({
                "slot": slot,
                "condition_id": new_obs["condition_id"] if new_obs else None,
                "active_probe_status": prosp_note.get("active_probe_status", prosp_note.get("policy")),
                "prospective_prediction_error": realized_upd.get("prospective_prediction_error"),
                "structural_decision_changed_after_refit": realized_upd.get("structural_decision_changed_after_refit"),
            })

        # Slot 3: Terminal Selection, Post-Polish Hard Re-Certification & Write-Once Lock!
        if slot == 3:
            preferred_cid: str | None = None
            if isinstance(parsed, dict):
                raw_sel = parsed.get("selected_candidate_id")
                if isinstance(raw_sel, str):
                    sel_clean = raw_sel.strip()
                    if archive.get_by_cid_current(sel_clean) is not None:
                        preferred_cid = sel_clean

                raw_final_rxns = parsed.get("final_edit_reactions")
                if (
                    isinstance(raw_final_rxns, list)
                    and len(raw_final_rxns) > 0
                    and arm not in STATIC_PREPROBE1_ARMS
                    and F_obs
                    and not opaque_broker.budget.exhausted()
                ):
                    f_ent = fit_and_evaluate_v21_candidate_bundle(
                        opaque_broker,
                        raw_final_rxns,
                        F_obs=F_obs,
                        allowed_species=allowed_species,
                        boundary_species=boundary_species,
                        sp_meds=sp_meds,
                        existing_rpm=info["rpm_set"],
                        current_digest=archive.current_digest,
                        arm=arm,
                        candidate_id=archive.next_cid(),
                        source_tag="llm_slot3:final_edit",
                        exporter_policy=exporter_policy,
                        allow_use_reserved_budget=True,
                    )
                    if f_ent.get("valid"):
                        reg_f = archive.register(f_ent)
                        preferred_cid = reg_f["candidate_id"]

            call_feedback_history.append(slot_feedback)

            # HARD INVARIANT: ONLY current-digest entries can enter `ordered_finalists`!
            final_digest = compute_admitted_condition_digest(opaque_broker.observations)
            current_pool = archive.get_current_candidates(current_digest=final_digest)

            # Enforce incumbent retention & persistent prospective vetoes at lock (P0-12)!
            inc_final = archive.get_by_cid_current(incumbent_cid, current_digest=final_digest)
            pref_final = archive.get_by_cid_current(preferred_cid, current_digest=final_digest)

            ordered_finalists: list[dict[str, Any]] = []
            seen_fids: set[str] = set()

            def _push_finalist(ent_f: dict[str, Any] | None) -> None:
                if ent_f is None or ent_f["candidate_id"] in seen_fids:
                    return
                if str(ent_f.get("admitted_condition_digest", "")) != final_digest:
                    raise RuntimeError("Stale candidate attempted to enter terminal finalist queue!")
                if (
                    inc_final is not None and ent_f["exec_hash"] != inc_final["exec_hash"]
                    and (inc_final["exec_hash"], ent_f["exec_hash"]) in vetoed_challenger_pairs
                ):
                    return
                ordered_finalists.append(ent_f)
                seen_fids.add(ent_f["candidate_id"])

            if pref_final is not None and inc_final is not None and pref_final["candidate_id"] != inc_final["candidate_id"]:
                is_persistently_vetoed = (
                    str(inc_final.get("exec_hash", "")),
                    str(pref_final.get("exec_hash", "")),
                ) in vetoed_challenger_pairs
                if is_persistently_vetoed:
                    _push_finalist(inc_final)
                elif arm in REFLECTIVE_INCUMBENT_ARMS or arm in DECISION_ACTIVE_ARMS:
                    rep_v = evaluate_challenger_earns_replacement(
                        inc_final,
                        pref_final,
                        arm=arm,
                        current_digest=final_digest,
                        vetoed_challenger_pairs=vetoed_challenger_pairs,
                    )
                    if rep_v["challenger_displaced_incumbent"]:
                        old_eh_f = str(inc_final["exec_hash"])
                        _push_finalist(pref_final)
                        _push_finalist(inc_final)
                        if old_eh_f != str(pref_final["exec_hash"]):
                            pref_chain = set(pref_final.get("lineage_xml_sha256s") or [pref_final["xml_sha256"]])
                            for wr in witness_repair_receipts:
                                if wr.get("child_xml_sha256") in pref_chain and wr["child_exec_hash"] == pref_final["exec_hash"]:
                                    wr["displaced_incumbent"] = True
                                    wr["displaced_prior_incumbent_exec_hash"] = old_eh_f
                    else:
                        _push_finalist(inc_final)
                        _push_finalist(pref_final)
                else:
                    _push_finalist(pref_final)
                    _push_finalist(inc_final)
            else:
                _push_finalist(pref_final)
                _push_finalist(inc_final)

            if arm in STATIC_PREPROBE1_ARMS and static_prioritized_cids:
                for p_cid in static_prioritized_cids:
                    p_ent = archive.get_by_cid_current(p_cid, current_digest=final_digest)
                    if p_ent is not None and inc_final is not None and (str(inc_final["exec_hash"]), str(p_ent["exec_hash"])) in vetoed_challenger_pairs:
                        continue
                    _push_finalist(p_ent)

            for c_item in current_pool:
                _push_finalist(c_item)

            winner: dict[str, Any] | None = None
            rejected_at_lock_by_hard_tminus: list[dict[str, Any]] = []

            polished_finalists_tried = 0
            for cand in ordered_finalists:
                if str(cand.get("admitted_condition_digest", "")) != final_digest:
                    continue
                if arm in STATIC_PREPROBE1_ARMS and static_index_frozen and cand["exec_key"] not in static_index_specs:
                    continue
                if arm in HARD_TMINUS_ARMS and bool((cand.get("hard_tminus") or {}).get("refuted", False)):
                    rejected_at_lock_by_hard_tminus.append({
                        "candidate_id": cand["candidate_id"],
                        "exec_hash": cand["exec_hash"],
                        "train_smape": round(float(cand["train_smape"]), 6),
                        "num_violated_invariants": int((cand.get("hard_tminus") or {}).get("num_violated_invariants", 0)),
                        "num_missing_causal_paths": int((cand.get("hard_tminus") or {}).get("num_missing_causal_paths", 0)),
                    })
                    continue
                cur_cand = cand
                if not cur_cand.get("polished") and polished_finalists_tried < 2 and not opaque_broker.budget.exhausted():
                    polished_finalists_tried += 1
                    pol_c, imp_c = polish_v21_candidate_training_admitted(
                        opaque_broker,
                        cur_cand,
                        current_digest=final_digest,
                        max_nfev=16,
                    )
                    if arm in HARD_TMINUS_ARMS and imp_c:
                        pol_ok_v, _ = validate_candidate_against_scaffold(
                            opaque_broker.partial_xml, pol_c["xml"], reject_inert=True
                        )
                        pol_cert_chk = (
                            certify_v21_hard_tminus_on_broker(opaque_broker, pol_c["xml"])
                            if pol_ok_v
                            else {"refuted": True}
                        )
                        if not pol_ok_v or pol_cert_chk.get("refuted"):
                            pol_c = dict(cand, polished=True, polished_improved=False)
                        else:
                            pol_c["polished"] = True
                            pol_c["polished_improved"] = True
                            pol_c["hard_tminus"] = pol_cert_chk
                    else:
                        pol_c["polished"] = True
                        pol_c["polished_improved"] = bool(imp_c)
                    cur_cand = pol_c
                    archive.active_by_cid[cur_cand["candidate_id"]] = cur_cand

                ok_v, _ = validate_candidate_against_scaffold(
                    opaque_broker.partial_xml, cur_cand["xml"], reject_inert=True
                )
                if not ok_v:
                    continue

                base_sim = opaque_broker.simulate_candidate(cur_cand["xml"], overrides=None, max_points=51)
                if base_sim is None and "baseline" not in cur_cand.get("per_condition_smape", {}):
                    continue

                # MANDATORY POST-FIT, POST-POLISH HARD T- RE-CERTIFICATION ON ALL ADMITTED CONDITIONS!
                if arm in HARD_TMINUS_ARMS:
                    post_cert = certify_v21_hard_tminus_on_broker(opaque_broker, cur_cand["xml"])
                    cur_cand["hard_tminus"] = post_cert
                    if post_cert["refuted"]:
                        rejected_at_lock_by_hard_tminus.append({
                            "candidate_id": cur_cand["candidate_id"],
                            "exec_hash": cur_cand["exec_hash"],
                            "train_smape": round(float(cur_cand["train_smape"]), 6),
                            "num_violated_invariants": post_cert["num_violated_invariants"],
                            "num_missing_causal_paths": post_cert["num_missing_causal_paths"],
                        })
                        continue

                winner = cur_cand
                break

            if winner is None and not F_obs and not opaque_broker.budget.exhausted():
                ok_p, _ = validate_candidate_against_scaffold(
                    opaque_broker.partial_xml, opaque_broker.partial_xml, reject_inert=True
                )
                if ok_p and (
                    arm not in HARD_TMINUS_ARMS
                    or not certify_v21_hard_tminus_on_broker(opaque_broker, opaque_broker.partial_xml)["refuted"]
                ):
                    opaque_broker.lock_submission(opaque_broker.partial_xml)
                    locked_relabeled_xml: str | None = opaque_broker.partial_xml
                    abstained = False
                else:
                    opaque_broker.lock_submission(None)
                    locked_relabeled_xml = None
                    abstained = True
            elif winner is not None:
                opaque_broker.lock_submission(winner["xml"])
                locked_relabeled_xml = winner["xml"]
                abstained = False
            else:
                # Refuted or empty finalist pool CANNOT lock — explicit abstention (`F1=0, SMAPE=1`)!
                opaque_broker.lock_submission(None)
                locked_relabeled_xml = None
                abstained = True

            relabeled_locked_sha256 = (
                hashlib.sha256(locked_relabeled_xml.encode("utf-8")).hexdigest()
                if locked_relabeled_xml is not None
                else None
            )
            locked_exec_hash = winner["exec_hash"] if winner is not None else (
                canonical_structure_hash(locked_relabeled_xml) if locked_relabeled_xml is not None else None
            )

            # Finalize `survived_lock` strictly via exact XML SHA-256 or verified refit/polish lineage chain (P0-11!)
            winner_lineage_shas: list[str] = (
                list(winner.get("lineage_xml_sha256s") or ([winner["xml_sha256"]] if winner.get("xml_sha256") else []))
                if winner is not None
                else []
            )
            if relabeled_locked_sha256 and winner is not None:
                winner_lineage_shas = [s for s in winner_lineage_shas if s != relabeled_locked_sha256] + [relabeled_locked_sha256]
            winner_lineage_set = set(winner_lineage_shas)
            for wr in witness_repair_receipts:
                if (
                    winner is not None
                    and relabeled_locked_sha256 is not None
                    and wr["child_exec_hash"] == winner["exec_hash"]
                    and wr.get("child_xml_sha256") in winner_lineage_set
                ):
                    wr["survived_lock"] = True
                    wr["locked_winner_xml_sha256"] = relabeled_locked_sha256
                    wr["lock_xml_lineage_chain"] = list(winner_lineage_shas)
                    wr["lock_lineage_verified"] = True
                    wr["witness_repair_gate_qualified"] = _qualified_locked_witness_repair(wr, relabeled_locked_sha256)

            discriminating_probe_count = sum(
                1
                for r in active_probe_receipts
                if r.get("active_discrimination_qualified") is True
            )
            total_live_cli_launches = sum(int(s.get("live_cli_launches", s.get("cli_launches", 0))) for s in llm_slot_logs)
            total_mock_slot_calls = sum(int(s.get("mock_slot_calls", 0)) for s in llm_slot_logs)
            total_cli_launches = total_live_cli_launches

            diagnostics: dict[str, Any] = {
                "version": "v2.1",
                "architecture": "counterexample_driven_dialectical_synthesis_no_tplus",
                "episode_handle": episode_handle,
                "arm": arm,
                "canonical_arm": canon_arm,
                "final_admitted_condition_digest": final_digest,
                "winner_admitted_condition_digest": winner["admitted_condition_digest"] if winner else None,
                "stale_finalist_count": 0,
                "quarantined_stale_entries_count": len(archive.quarantined_stale_entries),
                "invalidated_exec_keys_count": len(archive.invalidated_exec_keys),
                "invalidated_exec_keys": list(archive.invalidated_exec_keys),
                "residual_joint_bundles_evaluated": residual_joint_bundles_evaluated,
                "persistent_prospective_vetoes_count": len(vetoed_challenger_pairs),
                "llm_calls_used": len(llm_slot_logs),
                "total_cli_launches": total_cli_launches,
                "live_cli_launches": total_live_cli_launches,
                "mock_slot_calls": total_mock_slot_calls,
                "max_slot_estimated_input_tokens": max((int(s["estimated_input_tokens"]) for s in llm_slot_logs), default=0),
                "all_inputs_under_7000_tokens": all(int(s["estimated_input_tokens"]) < V21_HARD_MAX_INPUT_TOKENS for s in llm_slot_logs),
                "mid_object_truncation_count": 0,
                "all_outputs_within_2000_tokens": all(bool(s.get("output_within_2000_tokens", True)) for s in llm_slot_logs),
                "malformed_json_slots": [s["slot"] for s in llm_slot_logs if not s["parse_ok"]],
                "abstained": abstained,
                "auto_scaffold_fallback": False,
                "selected_candidate_id": winner["candidate_id"] if winner is not None else None,
                "incumbent_candidate_id_at_lock": incumbent_cid,
                "incumbent_displacement_log": incumbent_displacement_log,
                "preferred_candidate_id_from_call3": preferred_cid,
                "polished_admitted": bool(winner.get("polished_improved", False)) if winner is not None else False,
                "structured_reflection_enabled": arm in REFLECTIVE_INCUMBENT_ARMS,
                "reflection_entries_count": len(reflection_ledger),
            }

            if arm in STATIC_PREPROBE1_ARMS:
                diagnostics["static_index_frozen_before_probe1"] = static_index_frozen
                diagnostics["static_index_perts_used_at_freeze"] = static_index_perts_at_freeze
                diagnostics["static_index_sha256"] = static_index_sha256
                diagnostics["static_index_size"] = len(static_index_specs)
                diagnostics["static_prioritized_candidate_ids"] = list(static_prioritized_cids)
                diagnostics["static_refit_out_of_index_discards"] = static_refit_out_of_index_discards

            if arm in HARD_TMINUS_ARMS:
                diagnostics["witness_repair_receipts"] = witness_repair_receipts
                diagnostics["qualified_witness_repair"] = any(wr["witness_repair_gate_qualified"] for wr in witness_repair_receipts)
                diagnostics["nontrivial_witness_repair_on_nonempty_draft"] = any(
                    wr["witness_repair_gate_qualified"] and wr["nontrivial_on_nonempty_parent"]
                    for wr in witness_repair_receipts
                )
                diagnostics["rejected_at_lock_by_hard_tminus"] = rejected_at_lock_by_hard_tminus

            if arm in DECISION_ACTIVE_ARMS:
                diagnostics["active_probe_receipts"] = active_probe_receipts
                diagnostics["discriminating_active_probes_count"] = discriminating_probe_count
                diagnostics["active_probe_status_counts"] = {
                    "discriminating_probe_selected": sum(
                        1 for r in active_probe_receipts if r.get("active_probe_status") == "discriminating_probe_selected"
                    ),
                    "indistinguishable_fallback": sum(
                        1 for r in active_probe_receipts if r.get("active_probe_status") == "indistinguishable_fallback"
                    ),
                    "other_fallback": sum(
                        1
                        for r in active_probe_receipts
                        if r.get("active_probe_status") not in ("discriminating_probe_selected", "indistinguishable_fallback")
                    ),
                }

            receipts_for_audit = {
                "episode_handle": episode_handle,
                "probe_log": list(opaque_broker.probe_log),
                "llm_slot_logs": llm_slot_logs,
                "diagnostics": diagnostics,
            }
            if hasattr(opaque_broker, "audit_zero_identifier_leak"):
                leak_audit = opaque_broker.audit_zero_identifier_leak(rendered_prompts_all, receipts_for_audit)
            else:
                leak_audit = run_zero_identifier_leak_audit_or_raise(
                    active_relabeler,
                    rendered_prompts=rendered_prompts_all,
                    action_menu=opaque_broker.action_menu,
                    receipts=receipts_for_audit,
                )
            diagnostics["zero_identifier_leak_audit"] = {
                "passed": bool(leak_audit["passed"]),
                "leak_count": int(leak_audit["leak_count"]),
                "audited_prompts": int(leak_audit["audited_prompts"]),
            }

            return {
                "episode_handle": episode_handle,
                "arm": arm,
                "relabeled_pred_xml": locked_relabeled_xml,
                "relabeled_locked_xml_sha256": relabeled_locked_sha256,
                "locked_executable_struct_hash": locked_exec_hash,
                "abstained": abstained,
                "num_added": len(winner["rxns"]) if winner is not None else 0,
                "train_smape": round(float(winner["train_smape"]), 6) if winner is not None else 1.0,
                "total_cli_launches": total_cli_launches,
                "live_cli_launches": total_live_cli_launches,
                "mock_slot_calls": total_mock_slot_calls,
                "budget": opaque_broker.budget.receipt(),
                "probe_log": list(opaque_broker.probe_log),
                "llm_slot_logs": llm_slot_logs,
                "rendered_prompts": rendered_prompts_all,
                "diagnostics": diagnostics,
            }

        call_feedback_history.append(slot_feedback)

    raise RuntimeError("Unreachable: 4-slot v2.1 loop must terminate and lock on slot 3")


# ---------------------------------------------------------------------------
# 9. Engine-Matched v2.1 Zero-Token Controls (Preserving Historical v2.0 Controls!)
# ---------------------------------------------------------------------------

def _run_v21_hard_zero_token_core(
    broker: Any,
    *,
    use_active_probing: bool,
    exporter_policy: str = "preserve",
) -> dict[str, Any]:
    """
    Shared closed-loop engine for `run_classical_sindy_tminus_v21_hard` (`use_active_probing=False`)
    and `run_zero_token_full_twin_v21_hard` (`use_active_probing=True`) built on:
      - v2.1 decoupled compiler (`v21_compiler.py`), boundary species, reversible reactions,
      - Uniform Residual-Focused Joint Multi-Reaction Native Synthesis (`rms >= 0.10 * max_rms`, `km_mult in {0.5,1,2,4}`),
      - `V21CurrentConditionArchive` (current-condition ranking & dropped-term invalidation),
      - Hard T- certificates (`require_jitter=True`, AST-signed flux cone `[S, -S_signed]`),
      - Decision-relevant incumbent-vs-challenger active probing under full mixed-corner per-rate uncertainty (`B_pert = 2`, twin).
    """
    base_obs = broker.get_baseline()
    if broker.budget.exhausted():
        lrec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lrec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {"version": "v2.1", "hard_tminus_enforced": True, "stale_finalist_count": 0},
        }

    info = parse_sbml_structure(broker.partial_xml)
    F_obs = sorted(s for s in info["pure_reaction_species"] if s in base_obs["amount"] and s in base_obs["conc"])
    boundary_species = sorted(str(s) for s in info["boundary_species"])
    allowed_species = sorted(set(F_obs) | set(boundary_species))

    if not F_obs:
        ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, broker.partial_xml, reject_inert=True)
        sim_p = broker.simulate_candidate(broker.partial_xml, overrides=None, max_points=51) if ok_v else None
        cert_p = certify_v21_hard_tminus_on_broker(broker, broker.partial_xml) if sim_p is not None else {"eligible": False}
        if ok_v and sim_p is not None and cert_p["eligible"]:
            lrec = broker.lock_submission(broker.partial_xml)
            return {
                "pred_xml": broker.partial_xml,
                "abstained": False,
                "num_added": 0,
                "train_smape": 0.0,
                "polished_admitted": False,
                "lock_receipt": lrec,
                "budget": broker.budget.receipt(),
                "probe_log": list(broker.probe_log),
                "diagnostics": {"version": "v2.1", "hard_tminus_enforced": True, "stale_finalist_count": 0},
            }
        lrec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lrec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {"version": "v2.1", "hard_tminus_enforced": True, "stale_finalist_count": 0},
        }

    archive = V21CurrentConditionArchive(compute_admitted_condition_digest(broker.observations))
    incumbent_cid: str | None = None
    challenger_cids: list[str] = []
    witness_receipts: list[dict[str, Any]] = []
    active_receipts: list[dict[str, Any]] = []
    vetoed_pairs_ctrl: set[tuple[str, str]] = set()
    joint_evaluated_ctrl = 0

    def _select_control_incumbent(
        prospective_check: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        nonlocal incumbent_cid, challenger_cids
        elig_cur = [c for c in archive.get_current_candidates() if c.get("hard_tminus", {}).get("eligible")]
        pool_cur = elig_cur if elig_cur else archive.get_current_candidates()
        inc_ent = archive.get_by_cid_current(incumbent_cid)
        if inc_ent is None and pool_cur:
            inc_ent = pool_cur[0]
            incumbent_cid = inc_ent["candidate_id"]
        ordered = pool_cur
        if use_active_probing:
            priority = {cid: rank for rank, cid in enumerate(challenger_cids)}
            ordered = sorted(pool_cur, key=lambda c: priority.get(c["candidate_id"], len(priority)))
        for c_cand in ordered:
            if inc_ent and c_cand["candidate_id"] != inc_ent["candidate_id"]:
                rv = evaluate_challenger_earns_replacement(
                    inc_ent,
                    c_cand,
                    arm="Hegel_v2_Full",
                    current_digest=archive.current_digest,
                    prospective_probe_check=prospective_check,
                    vetoed_challenger_pairs=vetoed_pairs_ctrl,
                )
                if rv["challenger_displaced_incumbent"]:
                    inc_ent = c_cand
                    incumbent_cid = c_cand["candidate_id"]
                    break
        challenger_cids = [
            c["candidate_id"]
            for c in pool_cur
            if inc_ent and c["exec_key"] != inc_ent["exec_key"] and (str(inc_ent["exec_hash"]), str(c["exec_hash"])) not in vetoed_pairs_ctrl
        ][:2]
        return inc_ent, elig_cur

    for round_i in range(broker.budget.max_perts + 1):
        sp_meds = _compute_all_species_medians(allowed_species, broker.observations, broker.partial_xml)
        native_lib = build_v21_native_primitive_library(
            F_obs,
            boundary_species,
            sp_meds,
            info["rpm_set"],
            observations=broker.observations,
            exporter_policy=exporter_policy,
        )
        _, native_seeds, screen_pack = _screen_and_build_v21_native_seeds(
            broker,
            native_lib=native_lib,
            F_obs=F_obs,
            allowed_species=allowed_species,
            sp_meds=sp_meds,
            return_screen_pack=True,
        )
        for s_tag, s_rxns in native_seeds:
            if not _budget_has_exploratory_headroom(broker.budget):
                break
            ent = fit_and_evaluate_v21_candidate_bundle(
                broker,
                s_rxns,
                F_obs=F_obs,
                allowed_species=allowed_species,
                boundary_species=boundary_species,
                sp_meds=sp_meds,
                existing_rpm=info["rpm_set"],
                current_digest=archive.current_digest,
                arm="Hegel_v2_Full",
                candidate_id=archive.next_cid(),
                source_tag=s_tag,
                exporter_policy=exporter_policy,
            )
            if ent.get("valid"):
                archive.register(ent)

        if _budget_has_exploratory_headroom(broker.budget):
            cur_list = archive.get_current_candidates()
            inc_tmp = archive.get_by_cid_current(incumbent_cid) or (cur_list[0] if cur_list else None)
            joint_seeds_c = _build_v21_residual_focused_joint_native_seeds(
                broker,
                F_obs=F_obs,
                allowed_species=allowed_species,
                boundary_species=boundary_species,
                sp_meds=sp_meds,
                existing_rpm=info["rpm_set"],
                incumbent_entry=inc_tmp,
                screen_pack=screen_pack,
                exporter_policy=exporter_policy,
            )
            for j_tag, j_rxns in joint_seeds_c:
                if not _budget_has_exploratory_headroom(broker.budget):
                    break
                jent = fit_and_evaluate_v21_candidate_bundle(
                    broker,
                    j_rxns,
                    F_obs=F_obs,
                    allowed_species=allowed_species,
                    boundary_species=boundary_species,
                    sp_meds=sp_meds,
                    existing_rpm=info["rpm_set"],
                    current_digest=archive.current_digest,
                    arm="Hegel_v2_Full",
                    candidate_id=archive.next_cid(),
                    source_tag=j_tag,
                    exporter_policy=exporter_policy,
                )
                joint_evaluated_ctrl += 1
                if jent.get("valid"):
                    archive.register(jent)

        # Iterative multi-step witness-closure rescues on refuted current candidates
        _, new_ctrl_wrecs = _run_v21_witness_closure_on_refuted_parents(
            broker,
            archive=archive,
            native_lib=native_lib,
            F_obs=F_obs,
            allowed_species=allowed_species,
            boundary_species=boundary_species,
            sp_meds=sp_meds,
            existing_rpm=info["rpm_set"],
            arm="Hegel_v2_Full",
            slot=round_i,
            origin="zero_token_v21_rescue",
            exporter_policy=exporter_policy,
            screen_pack=screen_pack,
            allow_use_reserved_budget=(round_i == broker.budget.max_perts),
        )
        witness_receipts.extend(new_ctrl_wrecs)

        inc_ent, elig_cur = _select_control_incumbent()

        if round_i < broker.budget.max_perts:
            pre_hash = inc_ent["exec_hash"] if inc_ent else None
            if use_active_probing:
                act, note, pctx = select_v21_incumbent_challenger_active_probe(
                    broker,
                    incumbent=inc_ent if (inc_ent and inc_ent.get("hard_tminus", {}).get("eligible")) else (elig_cur[0] if elig_cur else None),
                    candidates=elig_cur,
                    current_digest=archive.current_digest,
                    preferred_challenger_ids=challenger_cids,
                )
            else:
                purchased = {o["condition_id"] for o in broker.observations}
                avail = [a for a in broker.action_menu if a["condition_id"] not in purchased]
                act = _pick_precommitted_probes(avail, k=1)[0] if avail else broker.action_menu[0]
                note = {"policy": "classical_v21_probe", "active_probe_status": "precommitted_classical"}
                pctx = None
            new_obs = broker.request_perturbation(act["condition_id"], prospective_note=note)

            c_inc_pre = pctx["incumbent"]["candidate_id"] if pctx is not None else None
            c_chal_pre = pctx["challenger"]["candidate_id"] if pctx is not None else None
            post_pair_ctrl: tuple[dict[str, Any] | None, dict[str, Any] | None] | None = None

            new_digest = compute_admitted_condition_digest(broker.observations)
            if new_digest != archive.current_digest:
                prio_ids = [cid for cid in ([incumbent_cid, c_inc_pre, c_chal_pre] + challenger_cids) if cid is not None]
                old_entries = archive.snapshot_for_refit_and_advance_digest(new_digest, priority_cids=prio_ids)
                sp_meds_p = _compute_all_species_medians(allowed_species, broker.observations, broker.partial_xml)
                remap: dict[str, str] = {}
                for idx_o, o_ent in enumerate(old_entries[:8]):
                    if broker.budget.exhausted():
                        break
                    rf = fit_and_evaluate_v21_candidate_bundle(
                        broker,
                        o_ent["rxns"],
                        F_obs=F_obs,
                        allowed_species=allowed_species,
                        boundary_species=boundary_species,
                        sp_meds=sp_meds_p,
                        existing_rpm=info["rpm_set"],
                        current_digest=archive.current_digest,
                        arm="Hegel_v2_Full",
                        candidate_id=o_ent["candidate_id"],
                        source_tag=o_ent["source_tag"],
                        exporter_policy=exporter_policy,
                        allow_use_reserved_budget=(idx_o < 4),
                    )
                    reg_o, _ = archive.register_refitted_candidate(o_ent, rf)
                    if reg_o is not None:
                        remap[o_ent["candidate_id"]] = reg_o["candidate_id"]
                archive.rebuild_exec_key_index()
                remap = {old_c: new_c for old_c, new_c in remap.items() if new_c in archive.active_by_cid}
                _carry_prospective_vetoes_across_refits(vetoed_pairs_ctrl, old_entries, remap, archive)
                incumbent_cid = remap.get(incumbent_cid or "")
                challenger_cids = [remap[c] for c in challenger_cids if c in remap]
                if pctx is not None:
                    post_pair_ctrl = (
                        archive.get_by_cid_current(remap.get(c_inc_pre or "")),
                        archive.get_by_cid_current(remap.get(c_chal_pre or "")),
                    )

            if use_active_probing:
                prospective_error = score_v21_committed_probe_predictions(
                    new_obs, note, pctx,
                    post_refit_pair_entries=post_pair_ctrl, current_digest=archive.current_digest,
                    vetoed_challenger_pairs=vetoed_pairs_ctrl,
                )
                _select_control_incumbent(prospective_error)

            post_inc = archive.get_by_cid_current(incumbent_cid)
            upd = evaluate_v21_prospective_probe_after_refit(
                new_obs, note, pctx,
                pre_refit_incumbent_exec_hash=pre_hash,
                post_refit_incumbent_exec_hash=post_inc["exec_hash"] if post_inc else None,
                post_refit_pair_entries=post_pair_ctrl, arm="Hegel_v2_Full",
                current_digest=archive.current_digest, vetoed_challenger_pairs=vetoed_pairs_ctrl,
            )
            active_receipts.append({
                "round": round_i, "condition_id": upd["condition_id"], "active_probe_status": upd["active_probe_status"],
                "prospective": note, "realized_update": upd,
                "active_discrimination_qualified": upd["active_discrimination_qualified"],
                "active_outcome_kind": upd["active_outcome_kind"],
                "post_probe_winner_exec_key": post_inc["exec_hash"] if post_inc else None,
            })

    # Terminal current-condition selection, polishing & post-polish hard T- re-certification
    final_digest = compute_admitted_condition_digest(broker.observations)
    if use_active_probing:
        retained = archive.get_by_cid_current(incumbent_cid, current_digest=final_digest)
        elig_finalists = [retained] if retained and retained.get("hard_tminus", {}).get("eligible") else []
    else:
        elig_finalists = [
            c for c in archive.get_current_candidates(current_digest=final_digest)
            if c.get("hard_tminus", {}).get("eligible")
        ]
    winner: dict[str, Any] | None = None
    polished_admitted = False

    for idx_f, cand in enumerate(elig_finalists):
        cur_c = cand
        if idx_f < 2 and not broker.budget.exhausted():
            pol_c, imp = polish_v21_candidate_training_admitted(
                broker, cur_c, current_digest=final_digest, max_nfev=16
            )
            if imp:
                pol_ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, pol_c["xml"], reject_inert=True)
                pol_post = certify_v21_hard_tminus_on_broker(broker, pol_c["xml"]) if pol_ok_v else {"refuted": True}
                if pol_ok_v and not pol_post["refuted"]:
                    cur_c = pol_c
                    polished_admitted = True
        ok_v, _ = validate_candidate_against_scaffold(broker.partial_xml, cur_c["xml"], reject_inert=True)
        if not ok_v:
            continue
        post_cert = certify_v21_hard_tminus_on_broker(broker, cur_c["xml"])
        if post_cert["refuted"]:
            continue
        winner = cur_c
        break

    if winner is None:
        lrec = broker.lock_submission(None)
        return {
            "pred_xml": None,
            "abstained": True,
            "num_added": 0,
            "train_smape": 1.0,
            "polished_admitted": False,
            "lock_receipt": lrec,
            "budget": broker.budget.receipt(),
            "probe_log": list(broker.probe_log),
            "diagnostics": {
                "version": "v2.1",
                "architecture": "counterexample_driven_dialectical_synthesis_no_tplus",
                "hard_tminus_enforced": True,
                "stale_finalist_count": 0,
                "residual_joint_bundles_evaluated": joint_evaluated_ctrl,
                "witness_repair_receipts": witness_receipts,
                "active_probe_receipts": active_receipts,
            },
        }

    lrec = broker.lock_submission(winner["xml"])
    return {
        "pred_xml": winner["xml"],
        "abstained": False,
        "num_added": len(winner["rxns"]),
        "train_smape": round(float(winner["train_smape"]), 6),
        "polished_admitted": polished_admitted,
        "lock_receipt": lrec,
        "budget": broker.budget.receipt(),
        "probe_log": list(broker.probe_log),
        "diagnostics": {
            "version": "v2.1",
            "architecture": "counterexample_driven_dialectical_synthesis_no_tplus",
            "hard_tminus_enforced": True,
            "final_admitted_condition_digest": final_digest,
            "stale_finalist_count": 0,
            "invalidated_exec_keys_count": len(archive.invalidated_exec_keys),
            "residual_joint_bundles_evaluated": joint_evaluated_ctrl,
            "witness_repair_receipts": witness_receipts,
            "active_probe_receipts": active_receipts,
        },
    }


def run_classical_sindy_tminus_v21_hard(broker: Any) -> dict[str, Any]:
    """Engine-matched v2.1 hard-T- classical zero-token control (`Classical_SINDy_Tminus_v21_Hard`)."""
    return _run_v21_hard_zero_token_core(broker, use_active_probing=False)


def run_zero_token_full_twin_v21_hard(broker: Any) -> dict[str, Any]:
    """Engine-matched v2.1 hard-T- zero-token dialectical twin (`Zero_Token_Full_Twin_v21_Hard` — NO donor bank!)."""
    return _run_v21_hard_zero_token_core(broker, use_active_probing=True)


# ---------------------------------------------------------------------------
# 10. Exact v2.1 Pilot-10B & Scaled Final-15 Gate Evaluator (`evaluate_v21_pilot10b_gates`)
# ---------------------------------------------------------------------------

def evaluate_v21_pilot10b_gates(
    records: Sequence[dict[str, Any]],
    *,
    expected_model_ids: Sequence[str],
    scope: str = "pilot_10b",
    full_arm: str = "Hegel_v2_Full",
    paid_arms: Sequence[str] = V21_PAID_SIX_ARMS,
    matched_twin_arm: str = "Zero_Token_Full_Twin_v21_Hard",
    required_comparators: Sequence[str] = REQUIRED_V21_COMPARATORS,
    integrity_flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluates the frozen v2.1 gates (`03_web_diagnosis.md` Q3) for `pilot_10b` (10 models, releasing
    360 Final-15 calls ONLY on 6/6 PASS), `final_15` (15 models, scaled receipt minima frozen alongside 10B),
    or `pooled_25` (25 models):
      1. Execution: each registered arm clears its scope's floor on explicit ITT scores.
      2. Structural lift: paired mean official modifier-aware F1 gain >= +0.05 vs each comparator.
      3. Predictive lift: paired mean hidden SMAPE reduction >= +0.03 vs each comparator.
      4. Breadth: strict wins on both endpoints vs the registered hard twin.
      5. Mechanism: predeclared additive minimal repairs surviving lock and resolved prospective
         comparisons linked to the post-probe tournament winner.
      6. Integrity: 0 false vetoes, 0 uncharged calls, 0 identifier leaks, 0 stale finalists,
         0 mid-object truncations, deferred scoring, distinct secret commitment, `zl701465` account.
      Also reports P2-corrected distinct `(R,P)` backbones vs paired modifier records, active probe
      confirmations/flips/fallbacks breakdown, family-equal means, and leave-one-family-out contrasts.
    """
    if scope not in V21_FROZEN_GATE_SPECS:
        raise ValueError(f"Unsupported v2.1 gate scope {scope!r}; expected one of {tuple(V21_FROZEN_GATE_SPECS)}")
    spec = V21_FROZEN_GATE_SPECS[scope]
    expected_mids = {str(m) for m in expected_model_ids}

    seen_mids: set[str] = set()
    duplicate_mids: list[str] = []
    unique_records: list[dict[str, Any]] = []
    for rec in records:
        mid = str(rec.get("model_id", ""))
        if mid in seen_mids:
            duplicate_mids.append(mid)
        else:
            seen_mids.add(mid)
            unique_records.append(rec)

    records_by_mid = {str(r["model_id"]): r for r in unique_records}
    exact_models_ok = (
        len(expected_mids) == int(spec["n_models"])
        and len(duplicate_mids) == 0
        and seen_mids == expected_mids
    )

    registered_arms = V21_PAID_SIX_ARMS + V21_ALL_CONTROL_ARMS
    comparators = list(REQUIRED_V21_COMPARATORS)
    exact_arms_ok = (
        full_arm == "Hegel_v2_Full"
        and matched_twin_arm == "Zero_Token_Full_Twin_v21_Hard"
        and set(required_comparators) == set(comparators)
        and set(paid_arms) == set(V21_PAID_SIX_ARMS)
        and all(isinstance(r.get("arms"), dict) and set(r["arms"]) == set(registered_arms)
                for r in unique_records)
    )

    def _endpoint(score: dict, official: str, alias: str, scorer_field: str) -> float | None:
        if official not in score and alias not in score:
            return None
        values = [score[key] for key in (official, alias, scorer_field) if key in score]
        if not values or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values):
            return None
        return values[0] if all(v == values[0] for v in values) else None

    endpoints: dict[tuple[str, str], tuple[float, float]] = {}
    missing_or_malformed: dict[str, list[str]] = {}
    for arm in registered_arms:
        for mid in sorted(expected_mids):
            cells = records_by_mid.get(mid, {}).get("arms")
            cell = cells.get(arm) if isinstance(cells, dict) else None
            sc = cell.get("score") if isinstance(cell, dict) else None
            if isinstance(sc, dict) and type(sc.get("execution_ok")) is bool:
                f1 = _endpoint(sc, "official_f1_with_modifiers", "f1_with_mod", "primary_f1_with_mod")
                smape = _endpoint(sc, "official_hidden_smape", "hidden_smape", "primary_heldout_smape")
                if f1 is not None and smape is not None and (sc["execution_ok"] or (f1, smape) == (0.0, 1.0)):
                    endpoints[mid, arm] = (f1, smape)
                    continue
            missing_or_malformed.setdefault(arm, []).append(mid)

    def _has_scored(rec: dict, arm: str) -> bool:
        return (str(rec["model_id"]), arm) in endpoints

    def _get_f1(rec: dict, arm: str) -> float:
        return endpoints[str(rec["model_id"]), arm][0]

    def _get_smape(rec: dict, arm: str) -> float:
        return endpoints[str(rec["model_id"]), arm][1]

    full_complete_ok = exact_models_ok and full_arm not in missing_or_malformed
    missing_by_comp = {c: missing_or_malformed[c] for c in comparators if c in missing_or_malformed}
    all_comps_complete_ok = exact_models_ok and exact_arms_ok and not missing_by_comp

    def _is_exec_ok(rec: dict, arm: str) -> bool:
        if not _has_scored(rec, arm):
            return False
        cell = rec["arms"][arm]
        return (not cell.get("diagnostics", {}).get("auto_scaffold_fallback", False)
                and all(cell["score"].get(key) is True
                        for key in ("locked", "valid_scaffold", "baseline_runnable", "execution_ok")))

    req_exec = int(spec["required_execution_per_arm"])
    exec_by_arm = {
        arm: {
            "executable_count": sum(_is_exec_ok(r, arm) for r in unique_records),
            "required": req_exec,
            "total_models": int(spec["n_models"]),
        }
        for arm in registered_arms
    }
    gate_execution_ok = full_complete_ok and all_comps_complete_ok and all(
        counts["executable_count"] >= req_exec for counts in exec_by_arm.values()
    )

    delta_f_by_comp: dict[str, float] = {}
    delta_s_by_comp: dict[str, float] = {}
    median_df_by_comp: dict[str, float] = {}
    median_ds_by_comp: dict[str, float] = {}
    for comp_a in comparators:
        if unique_records and all(_has_scored(r, comp_a) and _has_scored(r, full_arm) for r in unique_records):
            dfs = [_get_f1(r, full_arm) - _get_f1(r, comp_a) for r in unique_records]
            dss = [_get_smape(r, comp_a) - _get_smape(r, full_arm) for r in unique_records]
            delta_f_by_comp[comp_a] = float(np.mean(dfs))
            delta_s_by_comp[comp_a] = float(np.mean(dss))
            median_df_by_comp[comp_a] = float(np.median(dfs))
            median_ds_by_comp[comp_a] = float(np.median(dss))
        else:
            delta_f_by_comp[comp_a] = -1.0
            delta_s_by_comp[comp_a] = -1.0
            median_df_by_comp[comp_a] = -1.0
            median_ds_by_comp[comp_a] = -1.0

    worst_f_comp = min(comparators, key=lambda c: delta_f_by_comp[c])
    min_df = delta_f_by_comp[worst_f_comp]
    gate_structural_ok = exact_models_ok and full_complete_ok and all_comps_complete_ok and (min_df >= float(spec["min_delta_f1"]))

    worst_s_comp = min(comparators, key=lambda c: delta_s_by_comp[c])
    min_ds = delta_s_by_comp[worst_s_comp]
    gate_predictive_ok = exact_models_ok and full_complete_ok and all_comps_complete_ok and (min_ds >= float(spec["min_delta_smape"]))

    req_wins = int(spec["required_strict_wins_vs_twin"])
    f1_tol = float(spec["f1_tie_tol"])
    sm_tol = float(spec["smape_tie_tol"])
    twin_ok = bool(unique_records) and all(
        _has_scored(r, matched_twin_arm) and _has_scored(r, full_arm) for r in unique_records
    )
    f1_wins, sm_wins, f1_ties, sm_ties = [], [], [], []
    if twin_ok:
        for r in unique_records:
            df = _get_f1(r, full_arm) - _get_f1(r, matched_twin_arm)
            ds = _get_smape(r, matched_twin_arm) - _get_smape(r, full_arm)
            if df > f1_tol:
                f1_wins.append(r["model_id"])
            elif abs(df) <= f1_tol:
                f1_ties.append(r["model_id"])
            if ds > sm_tol:
                sm_wins.append(r["model_id"])
            elif abs(ds) <= sm_tol:
                sm_ties.append(r["model_id"])
    gate_breadth_ok = exact_models_ok and full_complete_ok and twin_ok and len(f1_wins) >= req_wins and len(sm_wins) >= req_wins

    # Stronger v2.1 Dialectical Mechanism Receipts (NO T+ donor bank — `ROADMAP_UPDATE` & Codex Pass 2 P0-11/P0-12!)
    witness_models: list[str] = []
    nontrivial_witness_models: list[str] = []
    active_disc_models: list[str] = []
    active_flip_models: list[str] = []
    active_confirmation_models: list[str] = []
    inconclusive_probe_count = 0
    probe_confirmations = 0
    probe_flips = 0
    probe_fallbacks = 0
    distinct_rp_recovered_full = 0
    distinct_rp_total = 0
    paired_mod_records_recovered_full = 0
    paired_mod_records_total = 0

    for r in unique_records:
        mid = str(r["model_id"])
        cells = r.get("arms")
        f_cell = cells.get(full_arm) if isinstance(cells, dict) else None
        if not isinstance(f_cell, dict):
            continue
        diag = f_cell.get("diagnostics", {})
        cell_locked_sha = str(f_cell.get("relabeled_locked_xml_sha256") or f_cell.get("locked_xml_sha256") or "")

        # P2-1: Distinct `(R,P)` backbones vs paired modifier-aware records
        ma = f_cell.get("modifier_mismatch_audit") or {}
        details = ma.get("details") or []
        paired_mod_records_total += int(ma.get("num_missing_truth_rpm", 0))
        paired_mod_records_recovered_full += (
            int(ma.get("exact_match", 0))
            + int(ma.get("extra_modifier_only", 0))
            + int(ma.get("missing_modifier_only", 0))
            + int(ma.get("substituted_modifier", 0))
        )
        truth_rps = {
            (tuple(d["reactants"]), tuple(d["products"]))
            for d in details
            if d.get("category") != "unmatched_pred"
        }
        pred_rps = {
            (tuple(d["reactants"]), tuple(d["products"]))
            for d in details
            if d.get("category") != "unmatched_truth"
        }
        distinct_rp_total += len(truth_rps)
        distinct_rp_recovered_full += len(truth_rps & pred_rps)

        # Stronger witness repair check (P0-11: requires `is_minimal == True`, `not minimality_inconclusive`,
        # `specific_constraint_resolved_post_refit == True`, `displaced_incumbent == True`, AND `survived_lock == True`
        # with exact XML SHA-256 or verified refit/polish lineage chain matching the locked submission!)
        w_recs = diag.get("witness_repair_receipts", [])
        qualified_w = [
            wr for wr in w_recs if isinstance(wr, dict)
            and wr.get("witness_repair_gate_qualified") is True
            and _qualified_locked_witness_repair(wr, cell_locked_sha)
        ]

        if qualified_w:
            witness_models.append(mid)
        if any(wr.get("nontrivial_on_nonempty_parent") and int(wr.get("proper_subedits_tested", 0)) >= 1 for wr in qualified_w):
            nontrivial_witness_models.append(mid)

        model_outcomes = set()
        receipts = diag.get("active_probe_receipts", [])
        disp_log = diag.get("incumbent_displacement_log")
        probe_log = f_cell.get("probe_log") if isinstance(f_cell.get("probe_log"), list) else diag.get("probe_log")
        for receipt in receipts if isinstance(receipts, list) else [None]:
            prospective = receipt.get("prospective") if isinstance(receipt, dict) else None
            update = receipt.get("realized_update") if isinstance(receipt, dict) else None
            if not isinstance(prospective, dict) or not isinstance(update, dict):
                inconclusive_probe_count += 1
                continue
            if prospective.get("active_probe_status") != "discriminating_probe_selected":
                probe_fallbacks += 1
            outcome = _active_outcome_kind(prospective, update)
            if (receipt.get("condition_id") != prospective.get("action")
                    or receipt.get("active_probe_status") != "discriminating_probe_selected"
                    or receipt.get("active_discrimination_qualified") is not True
                    or receipt.get("active_outcome_kind") != outcome
                    or receipt.get("post_probe_winner_exec_key") != update.get("post_probe_winner_exec_key")
                    or update.get("active_discrimination_qualified") is not True
                    or update.get("active_outcome_kind") != outcome
                    or outcome not in ("qualified_challenger_flip", "qualified_incumbent_confirmation")):
                inconclusive_probe_count += 1
                continue

            # Codex Round 5 P0 closure: reconcile active-probe receipt with BOTH `probe_log` AND
            # `incumbent_displacement_log` so a contradictory/unrelated tournament winner NEVER earns credit!
            post_digest = update.get("current_condition_digest")
            expected_winner = update.get("post_probe_winner_exec_key")
            inc_refit_key = (update.get("refits") or {}).get("incumbent", {}).get("post_refit_exec_key")
            inc_keys_allowed = {prospective.get("incumbent_exec_key"), inc_refit_key} - {None, ""}

            if not isinstance(disp_log, list) or not isinstance(probe_log, list):
                inconclusive_probe_count += 1
                continue

            pl_matches = [
                p for p in probe_log
                if isinstance(p, dict)
                and p.get("condition_id") == receipt.get("condition_id")
                and p.get("status", "ok") == "ok"
            ]
            if len(pl_matches) != 1:
                inconclusive_probe_count += 1
                continue
            pl_entry = pl_matches[0]
            pl_upd = pl_entry.get("realized_update")
            pl_prosp = pl_entry.get("prospective")
            pl_winner = pl_entry.get("post_probe_winner_exec_key", expected_winner)
            if (not isinstance(pl_upd, dict)
                    or pl_winner != expected_winner
                    or pl_upd.get("current_condition_digest") != post_digest
                    or pl_upd.get("post_probe_winner_exec_key") != expected_winner
                    or pl_upd.get("active_outcome_kind") != outcome
                    or pl_upd.get("active_discrimination_qualified") is not True
                    or pl_upd.get("probe_flipped_pair_decision") is not (outcome == "qualified_challenger_flip")):
                inconclusive_probe_count += 1
                continue
            if isinstance(pl_prosp, dict) and (
                pl_prosp.get("action") != prospective.get("action")
                or pl_prosp.get("incumbent_exec_key") != prospective.get("incumbent_exec_key")
                or pl_prosp.get("challenger_exec_key") != prospective.get("challenger_exec_key")
            ):
                inconclusive_probe_count += 1
                continue

            digest_disps = [
                d for d in disp_log
                if isinstance(d, dict) and d.get("digest") == post_digest
            ]
            # A tournament row on this digest can contradict the receipt even if it names another condition.
            condition_id = receipt.get("condition_id")
            probe_tournament_disps = [
                d for d in digest_disps
                if d.get("phase") == "post_probe_tournament"
                or d.get("condition_id") == condition_id
                or (d.get("phase") is None and d.get("condition_id") is None)
            ]
            if outcome == "qualified_challenger_flip":
                if len(probe_tournament_disps) != 1:
                    inconclusive_probe_count += 1
                    continue
                disp = probe_tournament_disps[0]
                phase = disp.get("phase")
                allowed_conditions = (condition_id,) if phase == "post_probe_tournament" else (condition_id, None)
                if (phase not in ("post_probe_tournament", None)
                        or disp.get("condition_id") not in allowed_conditions
                        or disp.get("old_incumbent_exec_hash") not in inc_keys_allowed
                        or disp.get("new_incumbent_exec_hash") != expected_winner):
                    inconclusive_probe_count += 1
                    continue
                probe_flips += 1
            else:
                if any(
                    d.get("new_incumbent_exec_hash") != expected_winner
                    or d.get("condition_id") not in (condition_id, None)
                    for d in probe_tournament_disps
                ):
                    inconclusive_probe_count += 1
                    continue
                probe_confirmations += 1
            model_outcomes.add(outcome)
        if model_outcomes:
            active_disc_models.append(mid)
        if "qualified_challenger_flip" in model_outcomes:
            active_flip_models.append(mid)
        if "qualified_incumbent_confirmation" in model_outcomes:
            active_confirmation_models.append(mid)

    gate_mechanism_ok = (
        exact_models_ok
        and len(witness_models) >= int(spec["min_witness_repair_models"])
        and len(nontrivial_witness_models) >= int(spec["min_nontrivial_witness_repair_models"])
        and len(active_disc_models) >= int(spec["min_active_discrimination_models"])
    )

    flags = dict(integrity_flags) if isinstance(integrity_flags, dict) else {}
    missing_int_keys = [k for k in REQUIRED_V21_INTEGRITY_KEYS if k not in flags]
    integrity_receipts_ok = (
        len(missing_int_keys) == 0
        and type(flags.get("truth_false_vetoes")) is int
        and flags["truth_false_vetoes"] == 0
        and type(flags.get("uncharged_calls")) is int
        and flags["uncharged_calls"] == 0
        and type(flags.get("identifier_leak_count")) is int
        and flags["identifier_leak_count"] == 0
        and type(flags.get("stale_finalist_count")) is int
        and flags["stale_finalist_count"] == 0
        and type(flags.get("mid_object_truncation_count")) is int
        and flags["mid_object_truncation_count"] == 0
        and flags.get("deferred_scoring_enforced") is True
        and flags.get("distinct_secret_commitment") is True
        and flags.get("account_enforced") == PINNED_CODEX_ACCOUNT
        and flags.get("launch_ledger_reconciled") is True
        and all(flags.get(key) is True for key in V21_PANEL_CHECK_FIELDS)
        and flags.get("effort") == V21_FROZEN_EFFORT
        and flags.get("hidden_score_feedback_before_lock") is False
        and flags.get("cross_arm_state_leakage") is False
        and type(flags.get("post_result_substitutions")) is int
        and flags["post_result_substitutions"] == 0
    )
    gate_integrity_ok = exact_models_ok and full_complete_ok and all_comps_complete_ok and integrity_receipts_ok

    # Family-equal & LOFO diagnostics
    families = sorted({str(r.get("family_id", r["model_id"])) for r in unique_records})
    family_equal_df: dict[str, float] = {}
    family_equal_ds: dict[str, float] = {}
    for comp_a in comparators:
        if unique_records and all(_has_scored(r, comp_a) and _has_scored(r, full_arm) for r in unique_records):
            f_dfs, f_dss = [], []
            for fid in families:
                f_rows = [r for r in unique_records if str(r.get("family_id", r["model_id"])) == fid]
                f_dfs.append(float(np.mean([_get_f1(r, full_arm) - _get_f1(r, comp_a) for r in f_rows])))
                f_dss.append(float(np.mean([_get_smape(r, comp_a) - _get_smape(r, full_arm) for r in f_rows])))
            family_equal_df[comp_a] = round(float(np.mean(f_dfs)), 6)
            family_equal_ds[comp_a] = round(float(np.mean(f_dss)), 6)
        else:
            family_equal_df[comp_a] = -1.0
            family_equal_ds[comp_a] = -1.0

    lofo: dict[str, dict[str, Any]] = {}
    for omit_fid in families:
        kept = [r for r in unique_records if str(r.get("family_id", r["model_id"])) != omit_fid]
        if not kept:
            continue
        paired = [c for c in comparators if all(_has_scored(r, c) and _has_scored(r, full_arm) for r in kept)]
        ldf = {c: float(np.mean([_get_f1(r, full_arm) - _get_f1(r, c) for r in kept])) for c in paired}
        lds = {c: float(np.mean([_get_smape(r, c) - _get_smape(r, full_arm) for r in kept])) for c in paired}
        complete = len(paired) == len(comparators)
        lofo[omit_fid] = {
            "n_remaining_models": len(kept),
            "mean_delta_f1_vs_hard_twin": round(ldf[matched_twin_arm], 6) if matched_twin_arm in ldf else None,
            "mean_delta_smape_vs_hard_twin": round(lds[matched_twin_arm], 6) if matched_twin_arm in lds else None,
            "min_delta_f1": round(min(ldf.values()), 6) if complete else None,
            "worst_f1_comparator": min(ldf, key=ldf.get) if complete else None,
            "min_delta_smape": round(min(lds.values()), 6) if complete else None,
            "worst_smape_comparator": min(lds, key=lds.get) if complete else None,
        }

    all_pass = (
        gate_execution_ok
        and gate_structural_ok
        and gate_predictive_ok
        and gate_breadth_ok
        and gate_mechanism_ok
        and gate_integrity_ok
    )
    verdict_map = {
        "pilot_10b": ("GO_FINAL_15_360_CALLS", "HOLD_CLOSE_V21_AT_PILOT10B"),
        "final_15": ("CONFIRMED_FINAL_15_PASS", "HOLD_FINAL_15_CONFIRMATION_FAILED"),
        "pooled_25": ("POOLED_25_PASS", "POOLED_25_HOLD"),
    }

    return {
        "version": "v2.1",
        "scope": scope,
        "frozen_gate_spec": spec,
        "frozen_final15_gate_spec": V21_FROZEN_GATE_SPECS["final_15"],
        "n_models": len(unique_records),
        "n_families": len(families),
        "full_arm": full_arm,
        "matched_twin_arm": matched_twin_arm,
        "comparators_evaluated": comparators,
        "completeness_checks": {
            "exact_models_ok": exact_models_ok,
            "duplicate_model_ids": duplicate_mids,
            "missing_models": sorted(expected_mids - seen_mids),
            "unexpected_models": sorted(seen_mids - expected_mids),
            "full_arm_complete_ok": full_complete_ok,
            "all_11_required_comparators_complete_ok": all_comps_complete_ok,
            "missing_by_required_comparator": missing_by_comp,
            "exact_registered_arms_ok": exact_arms_ok,
            "missing_or_malformed_scores": missing_or_malformed,
        },
        "gates": {
            "execution": {"pass": gate_execution_ok, "required_per_arm": req_exec, "by_arm": exec_by_arm},
            "structural_lift_f1": {
                "pass": gate_structural_ok,
                "threshold": spec["min_delta_f1"],
                "min_delta_f1": round(min_df, 6),
                "worst_comparator": worst_f_comp,
                "mean_delta_f1_by_comparator": {k: round(v, 6) for k, v in delta_f_by_comp.items()},
                "median_paired_delta_f1_by_comparator": {k: round(v, 6) for k, v in median_df_by_comp.items()},
            },
            "predictive_lift_smape": {
                "pass": gate_predictive_ok,
                "threshold": spec["min_delta_smape"],
                "min_delta_smape": round(min_ds, 6),
                "worst_comparator": worst_s_comp,
                "mean_delta_smape_by_comparator": {k: round(v, 6) for k, v in delta_s_by_comp.items()},
                "median_paired_delta_smape_by_comparator": {k: round(v, 6) for k, v in median_ds_by_comp.items()},
            },
            "breadth_vs_matched_twin": {
                "pass": gate_breadth_ok,
                "matched_twin_present": twin_ok,
                "required_strict_wins": req_wins,
                "strict_f1_wins": len(f1_wins),
                "strict_f1_win_models": f1_wins,
                "f1_tie_models": f1_ties,
                "strict_smape_wins": len(sm_wins),
                "strict_smape_win_models": sm_wins,
                "smape_tie_models": sm_ties,
            },
            "mechanism_receipts": {
                "pass": gate_mechanism_ok,
                "required_minima": {
                    "witness_repair_models": spec["min_witness_repair_models"],
                    "nontrivial_witness_repair_models": spec["min_nontrivial_witness_repair_models"],
                    "active_discrimination_models": spec["min_active_discrimination_models"],
                },
                "qualified_witness_repair_count": len(witness_models),
                "qualified_witness_repair_models": witness_models,
                "nontrivial_witness_repair_count": len(nontrivial_witness_models),
                "nontrivial_witness_repair_models": nontrivial_witness_models,
                "qualified_active_models": active_disc_models,
                "qualified_active_challenger_flip_models": active_flip_models,
                "qualified_active_incumbent_confirmation_models": active_confirmation_models,
                "inconclusive_active_probe_count": inconclusive_probe_count,
                "non_fallback_active_discrimination_count": len(active_disc_models),
                "non_fallback_active_discrimination_models": active_disc_models,
            },
            "integrity": {
                "pass": gate_integrity_ok,
                "explicit_integrity_receipts_ok": integrity_receipts_ok,
                "missing_required_integrity_keys": missing_int_keys,
                "flags_checked": flags,
            },
        },
        "p2_reporting_diagnostics": {
            "distinct_rp_backbones_recovered_full": distinct_rp_recovered_full,
            "distinct_rp_backbones_total": distinct_rp_total,
            "paired_modifier_records_recovered_full": paired_mod_records_recovered_full,
            "paired_modifier_records_total": paired_mod_records_total,
            "active_probe_breakdown_full": {
                "confirmations": probe_confirmations,
                "decision_flips_after_refit": probe_flips,
                "fallbacks": probe_fallbacks,
            },
        },
        "leave_one_family_out_diagnostics": lofo,
        "robustness_diagnostics": {
            "family_equal_mean_delta_f1": family_equal_df,
            "family_equal_mean_delta_smape": family_equal_ds,
            "leave_one_family_out": lofo,
        },
        "all_gates_pass": all_pass,
        "verdict": verdict_map[scope][0] if all_pass else verdict_map[scope][1],
    }
