"""M12.0–M12.1 — Trajectory Instrumentation & Exact Counterfactual Replay Kernel (`R3-04` / `C2` / `C3`).

Enforces cryptographic state/action/configuration identities, atomic snapshot verification, and
exact `VerificationReceiptStore` delta cost accounting without mutating `m11_dialectical_engine.py`
or `m11_theory_state.py`:

  1. **Three Cryptographic Identities (`R3-04`)**:
     - `theory_semantic_digest`: `theory.theory_sha256()` (structural theory semantics).
     - `decision_state_digest`: 64-hex SHA-256 of the FULL decision-relevant state — `theory_version`,
       `next_candidate_seq` allocator, ordered `nodes` & role maps, `forest` edges, `certificates`,
       ordered `obligations` (including `ever_validated`, `first_validated_at`, `epistemic_status`,
       `execution_status`, `residual_rmse`, `explanation_path`, `certificate_hash`), and incoming `obs`.
     - `transition_record_digest`: 64-hex SHA-256 binding `(pre_decision_state_digest, action_digest,
       config_digest, post_decision_state_digest, post_snapshot_digest, canonical_outcome, historical_cost)`.

  2. **Canonical v3 Replay Config Identity (`C2` — `m12_replay_config_v3`)**:
     - Single canonical configuration schema shared across `extract_engine_replay_config`,
       `build_single_action_replay_config`, `TrajectoryRecorder`, JSONL serialization, and
       `ExactCounterfactualReplayKernel` lookup, binding ALL decision-affecting parameters:
       `(config_schema_version, verifier_version, arm, allowed_actions, use_blanket, lambda_mdl,
       mu_cost, tie_margin, local_expressions_enabled, has_active_query_oracle,
       active_query_oracle_identity, has_external_proposer, external_proposer_identity,
       fitter_solver_version, extra_config)`.
     - Fails closed to `"unsupported_exact_replay_config"` (`executed=False`) on unidentifiable
       callbacks, non-canonical/nondeterministic `extra_config`, or legacy pre-v3 incomplete records.

  3. **Separated Actual vs Historical Replay Cost Accounting (`C3`)**:
     - Measures real verification work performed during `replay_step` via exact `VerificationReceiptStore`
       event deltas across all paths (`verified_exact_transition`, `invalid_snapshot_integrity` rollbacks,
       `recorded_result_only`, `unsupported_exact_replay_config`, `unknown_unrecorded`, and
       `true_counterfactual_exec`), keeping `actual_replay_cost` strictly separate from
       `replayed_historical_cost`.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

from .m11_contracts import (
    M11_ABLATION_ARMS,
    M11_ACTION_SPACE,
    M11StepReport,
    VerificationReceiptStore,
    WorldObservation,
    canonical_json_hash,
)
from .m11_dialectical_engine import ARM_ALLOWED_ACTIONS, CandidateProposal, DialecticalRevisionEngine
from .m11_revision_blanket import ContradictionEngine
from .m11_theory_state import GlobalTheoryState


DEFAULT_VERIFIER_VERSION: str = "m11_v2"
REPLAY_SCHEMA_VERSION: str = "m12_exact_replay_v3_c2_c3"
REPLAY_CONFIG_SCHEMA_VERSION: str = "m12_replay_config_v3"
REPLAY_CONFIG_SCHEMA_VERSION_V4: str = "m12_replay_config_v4"
BUILTIN_WORLD_ORACLE_ID: str = "builtin_deterministic_world_oracle_v1"

DEFAULT_LAMBDA_MDL: float = 0.03
DEFAULT_MU_COST: float = 0.005
DEFAULT_TIE_MARGIN: float = 0.045
FITTER_SOLVER_VERSION: str = "bounded_lsq_multistart_v2"

# Stage U1 (`U1.2`–`U1.4`) default execution parameters:
DEFAULT_EPISTEMIC_SCORING_MODE: str = "legacy_mdl"
VALID_EPISTEMIC_SCORING_MODES: frozenset[str] = frozenset({"legacy_mdl", "corroboration_aware"})
DEFAULT_DOF_PENALTY_GAMMA: float = 0.25
DEFAULT_ACTIVE_DISAMBIGUATION_MODE: str = "score_tie"
VALID_ACTIVE_DISAMBIGUATION_MODES: frozenset[str] = frozenset({"score_tie", "predictive_underdetermination"})
DEFAULT_MAX_ACTIVE_QUERIES: int = 2
DEFAULT_ACTIVE_QUERY_POINTS_PER_CALL: int = 3
DEFAULT_DISAGREEMENT_TOL_MULTIPLIER: float = 3.0
DEFAULT_POLICY_OBJECTIVE_MODE: str = "none"
VALID_POLICY_OBJECTIVE_MODES: frozenset[str] = frozenset({"none", "legacy_log_cost", "cost_normalized_roi"})

REQUIRED_V3_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "config_schema_version",
        "verifier_version",
        "arm",
        "allowed_actions",
        "use_blanket",
        "lambda_mdl",
        "mu_cost",
        "tie_margin",
        "local_expressions_enabled",
        "has_active_query_oracle",
        "active_query_oracle_identity",
        "has_external_proposer",
        "external_proposer_identity",
        "fitter_solver_version",
        "extra_config",
        "config_supported_for_exact_replay",
    }
)

U1_V4_EXTENSION_KEYS: frozenset[str] = frozenset(
    {
        "epistemic_scoring_mode",
        "dof_penalty_gamma",
        "active_disambiguation_mode",
        "max_active_queries",
        "active_query_points_per_call",
        "disagreement_tol_multiplier",
        "policy_objective_mode",
    }
)

REQUIRED_V4_CONFIG_KEYS: frozenset[str] = REQUIRED_V3_CONFIG_KEYS | U1_V4_EXTENSION_KEYS

ALLOWED_INPUT_CONFIG_KEYS: frozenset[str] = REQUIRED_V4_CONFIG_KEYS | frozenset(
    {
        "unsupported_config_reason",
        "schema_version",
    }
)


class ReplayKeyConflictError(ValueError):
    """Raised when two transitions share `K_new` (`state + action + config`) with differing post-state/outcome."""


class ReplayIntegrityError(ValueError):
    """Raised when a stored replay record or snapshot fails cryptographic or post-restore verification."""

    def __init__(
        self,
        message: str,
        *,
        actual_replay_cost: dict[str, Any] | None = None,
        verifier_calls_charged: int = 0,
    ) -> None:
        super().__init__(message)
        self.actual_replay_cost: dict[str, Any] = actual_replay_cost or {
            "explain_obligation_calls": 0,
            "candidate_eval_calls": 0,
            "rejected_candidate_work_calls": 0,
            "cert_reuse_calls": 0,
            "elapsed_ms": 0.0,
        }
        self.verifier_calls_charged: int = int(verifier_calls_charged)


def _safe_float_json(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def _compute_receipt_delta_cost(
    receipt_store: VerificationReceiptStore,
    start_event_index: int,
    elapsed_ms: float,
) -> dict[str, Any]:
    """Compute exact real verification work recorded in `receipt_store` since `start_event_index` (`C3`)."""
    new_events = receipt_store.events[start_event_index:]
    return {
        "explain_obligation_calls": sum(1 for e in new_events if e["kind"] == "explain_obligation"),
        "candidate_eval_calls": sum(1 for e in new_events if e["kind"] == "candidate_eval"),
        "rejected_candidate_work_calls": sum(1 for e in new_events if e["kind"] == "rejected_candidate_work"),
        "cert_reuse_calls": sum(1 for e in new_events if e["kind"] == "cert_reuse"),
        "elapsed_ms": round(float(elapsed_ms), 4),
    }


def compute_theory_semantic_digest(theory: GlobalTheoryState) -> str:
    """Structural theory semantic digest (`theory.theory_sha256()`)."""
    return str(theory.theory_sha256())


def compute_evidence_prefix_digest(
    theory: GlobalTheoryState,
    incoming_obs: WorldObservation,
) -> str:
    """Compute canonical 64-hex SHA-256 over the ordered historical obligation prefix + incoming `obs`."""
    prefix_items = [
        (eid, obl.observation_digest)
        for eid, obl in theory.obligations.items()
        if eid != incoming_obs.evidence_id
    ]
    return canonical_json_hash(
        {
            "historical_prefix": prefix_items,
            "incoming_evidence": (incoming_obs.evidence_id, incoming_obs.observation_digest()),
        },
        length=64,
    )


def compute_decision_state_digest(
    theory: GlobalTheoryState,
    incoming_obs: WorldObservation | None = None,
    *,
    extra_decision_context: dict[str, Any] | None = None,
) -> str:
    """Compute 64-hex SHA-256 of the FULL decision-relevant state (`H_t`, ledger statuses, allocator, `obs_t`)."""
    obligations_payload = {
        str(eid): obl.to_dict()
        for eid, obl in theory.obligations.items()
    }
    incoming_payload = (
        {
            "evidence_id": incoming_obs.evidence_id,
            "step_index": int(incoming_obs.step_index),
            "domain": incoming_obs.domain,
            "observation_digest": incoming_obs.observation_digest(),
        }
        if incoming_obs is not None
        else None
    )
    payload: dict[str, Any] = {
        "schema_version": "m12_decision_state_v2",
        "theory_semantic_digest": theory.theory_sha256(),
        "theory_version": int(theory.theory_version),
        "next_candidate_seq": int(theory.next_candidate_seq),
        "node_order": [str(nid) for nid in theory.nodes.keys()],
        "nodes": {str(nid): nd.to_dict() for nid, nd in theory.nodes.items()},
        "forest": theory._serialize_forest(),
        "certificates": [asdict(cert) for cert in theory.certificates],
        "obligation_order": [str(eid) for eid in theory.obligations.keys()],
        "obligations": obligations_payload,
        "incoming_observation": incoming_payload,
        "extra_decision_context": extra_decision_context or {},
    }
    # Preserve exact legacy digest when `wormholes` is empty; bind sorted `GeneralizedWormhole` state when non-empty!
    wormholes_map = getattr(theory, "wormholes", None)
    if isinstance(wormholes_map, dict) and wormholes_map:
        payload["wormholes"] = {
            str(wid): (wh.to_dict() if hasattr(wh, "to_dict") else deepcopy(wh))
            for wid, wh in sorted(wormholes_map.items())
        }
    return canonical_json_hash(payload, length=64)


def compute_snapshot_content_digest(snapshot: dict[str, Any] | None) -> str | None:
    """Compute canonical 64-hex SHA-256 over the full serialized `GlobalTheoryState` snapshot."""
    if snapshot is None:
        return None
    return canonical_json_hash(snapshot, length=64)


def compute_action_spec_digest(
    action_key: str,
    *,
    patch_spec: dict[str, Any] | None = None,
    allowed_actions: list[str] | tuple[str, ...] | frozenset[str] | None = None,
) -> str:
    """Bind concrete `TheoryPatch` or deterministic macro-action scope into a 64-hex `action_digest`."""
    sorted_allowed = (
        sorted(str(a) for a in allowed_actions)
        if allowed_actions is not None
        else [str(action_key)]
    )
    execution_kind = (
        "explicit_patch"
        if patch_spec is not None
        else ("single_macro_action" if len(sorted_allowed) == 1 else "multi_family_macro_search")
    )
    return canonical_json_hash(
        {
            "schema_version": "m12_action_spec_v2",
            "execution_kind": execution_kind,
            "action_key": str(action_key),
            "allowed_actions": sorted_allowed,
            "patch_spec": patch_spec,
        },
        length=64,
    )


# ============================================================================
# Canonical v3 Replay Configuration Schema (`C2` — `m12_replay_config_v3`)
# ============================================================================


def _canonicalize_json_value(value: Any) -> tuple[bool, Any]:
    """Recursively normalize strict JSON-primitive values (rejecting NaN/Inf, callables, sets, objects)."""
    if value is None or isinstance(value, (bool, str)):
        return True, value
    if isinstance(value, int):
        return True, int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return False, None
        return True, round(float(value), 12)
    if isinstance(value, (list, tuple)):
        out_list: list[Any] = []
        for item in value:
            ok, norm_item = _canonicalize_json_value(item)
            if not ok:
                return False, None
            out_list.append(norm_item)
        return True, out_list
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value.keys()):
            return False, None
        out_dict: dict[str, Any] = {}
        for k in sorted(value.keys()):
            ok, norm_val = _canonicalize_json_value(value[k])
            if not ok:
                return False, None
            out_dict[str(k)] = norm_val
        return True, out_dict
    return False, None


def _canonicalize_extra_config(extra_config: Any) -> tuple[bool, dict[str, Any], str]:
    """Validate and normalize `extra_config`, failing closed on non-deterministic or unserializable inputs."""
    if extra_config is None:
        return True, {}, ""
    if not isinstance(extra_config, dict):
        return False, {}, "extra_config_must_be_mapping"
    if extra_config.get("nondeterministic") is True or extra_config.get("allow_exact_replay") is False:
        return False, {}, "extra_config_marked_nondeterministic"
    ok, normalized = _canonicalize_json_value(extra_config)
    if not ok or not isinstance(normalized, dict):
        return False, {}, "extra_config_contains_unserializable_or_nonfinite_value"
    try:
        json.dumps(normalized, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False, {}, "extra_config_json_serialization_failed"
    return True, normalized, ""


def _identify_replay_callback(callback: Any, role: str) -> tuple[bool, str | None, str]:
    """Identify a callback deterministically, or fail closed if unidentifiable (`C2`)."""
    if callback is None:
        return True, None, ""
    declared = getattr(callback, "replay_callback_id", None) or getattr(callback, "__replay_config_id__", None)
    if isinstance(declared, str) and declared.strip():
        return True, f"declared:{declared.strip()}", ""
    if (
        role == "active_query_oracle"
        and callable(callback)
        and getattr(callback, "__module__", "")
        in {
            "hegel_machine.cognition.m11_benchmark_worlds",
            "hegel_machine.cognition.m12_revision_policy",
            "run_u1_unified_kernel_validation",
            "scripts.run_u1_unified_kernel_validation",
        }
        and getattr(callback, "__name__", "") in {"active_query_oracle", "_oracle", "_wrapped_oracle"}
    ):
        return True, BUILTIN_WORLD_ORACLE_ID, ""
    return False, f"unidentifiable:{type(callback).__qualname__}", f"unidentifiable_{role}_callback"


def _validate_base_v3_fields(cfg: dict[str, Any]) -> bool:
    if not REQUIRED_V3_CONFIG_KEYS.issubset(cfg.keys()):
        return False
    if cfg.get("config_supported_for_exact_replay") is not True:
        return False
    for num_key in ("lambda_mdl", "mu_cost", "tie_margin"):
        val = cfg.get(num_key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            return False
    if bool(cfg.get("has_active_query_oracle")):
        oid = cfg.get("active_query_oracle_identity")
        if not isinstance(oid, str) or not oid or oid.startswith("unidentifiable:"):
            return False
    if bool(cfg.get("has_external_proposer")):
        pid = cfg.get("external_proposer_identity")
        if not isinstance(pid, str) or not pid or pid.startswith("unidentifiable:"):
            return False
    ok_extra, _, _ = _canonicalize_extra_config(cfg.get("extra_config"))
    return ok_extra


def is_complete_v3_replay_config(cfg: Any) -> bool:
    """Return `True` iff `cfg` is a complete, supported `m12_replay_config_v3` dictionary."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("config_schema_version") != REPLAY_CONFIG_SCHEMA_VERSION:
        return False
    return _validate_base_v3_fields(cfg)


def is_complete_v4_replay_config(cfg: Any) -> bool:
    """Return `True` iff `cfg` is a complete, supported `m12_replay_config_v4` (`U1.4`) dictionary."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("config_schema_version") != REPLAY_CONFIG_SCHEMA_VERSION_V4:
        return False
    if not REQUIRED_V4_CONFIG_KEYS.issubset(cfg.keys()):
        return False
    if not _validate_base_v3_fields(cfg):
        return False
    if cfg.get("epistemic_scoring_mode") not in VALID_EPISTEMIC_SCORING_MODES:
        return False
    gamma = cfg.get("dof_penalty_gamma")
    if not isinstance(gamma, (int, float)) or isinstance(gamma, bool) or not math.isfinite(float(gamma)) or float(gamma) < 0.0:
        return False
    if cfg.get("active_disambiguation_mode") not in VALID_ACTIVE_DISAMBIGUATION_MODES:
        return False
    max_q = cfg.get("max_active_queries")
    if not isinstance(max_q, int) or isinstance(max_q, bool) or max_q < 0:
        return False
    q_pts = cfg.get("active_query_points_per_call")
    if not isinstance(q_pts, int) or isinstance(q_pts, bool) or q_pts < 1:
        return False
    tol_mult = cfg.get("disagreement_tol_multiplier")
    if (
        not isinstance(tol_mult, (int, float))
        or isinstance(tol_mult, bool)
        or not math.isfinite(float(tol_mult))
        or float(tol_mult) <= 0.0
    ):
        return False
    if cfg.get("policy_objective_mode") not in VALID_POLICY_OBJECTIVE_MODES:
        return False
    return True


def is_supported_replay_config(cfg: Any) -> bool:
    """Return `True` iff `cfg` is a complete, supported `v3` or `v4` replay execution configuration."""
    return is_complete_v3_replay_config(cfg) or is_complete_v4_replay_config(cfg)


def _has_nondefault_u1_values(
    *,
    epistemic_scoring_mode: str,
    dof_penalty_gamma: float,
    active_disambiguation_mode: str,
    max_active_queries: int,
    active_query_points_per_call: int,
    disagreement_tol_multiplier: float,
    policy_objective_mode: str,
) -> bool:
    return (
        epistemic_scoring_mode != DEFAULT_EPISTEMIC_SCORING_MODE
        or abs(float(dof_penalty_gamma) - DEFAULT_DOF_PENALTY_GAMMA) > 1e-12
        or active_disambiguation_mode != DEFAULT_ACTIVE_DISAMBIGUATION_MODE
        or int(max_active_queries) != DEFAULT_MAX_ACTIVE_QUERIES
        or int(active_query_points_per_call) != DEFAULT_ACTIVE_QUERY_POINTS_PER_CALL
        or abs(float(disagreement_tol_multiplier) - DEFAULT_DISAGREEMENT_TOL_MULTIPLIER) > 1e-12
        or policy_objective_mode != DEFAULT_POLICY_OBJECTIVE_MODE
    )


def extract_engine_replay_config(
    engine: DialecticalRevisionEngine,
    *,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract canonical `m12_replay_config_v3` (when U1 defaults hold) or `m12_replay_config_v4` (`U1.4`)."""
    reasons: list[str] = []
    arm = str(engine.arm)
    if arm not in M11_ABLATION_ARMS:
        reasons.append(f"unknown_arm:{arm}")

    raw_lambda = getattr(engine, "lambda_mdl", DEFAULT_LAMBDA_MDL)
    raw_mu = getattr(engine, "mu_cost", DEFAULT_MU_COST)
    raw_tie = getattr(engine, "tie_margin", DEFAULT_TIE_MARGIN)
    numeric_ok = True
    for name, val in (("lambda_mdl", raw_lambda), ("mu_cost", raw_mu), ("tie_margin", raw_tie)):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            reasons.append(f"nonfinite_{name}")
            numeric_ok = False

    lambda_val = round(float(raw_lambda), 12) if numeric_ok else 0.0
    mu_val = round(float(raw_mu), 12) if numeric_ok else 0.0
    tie_val = round(float(raw_tie), 12) if numeric_ok else 0.0

    # Parse and validate Stage U1 (`U1.2`–`U1.4`) engine parameters
    u1_invalid = False
    raw_scoring = getattr(engine, "epistemic_scoring_mode", DEFAULT_EPISTEMIC_SCORING_MODE)
    if not isinstance(raw_scoring, str) or raw_scoring not in VALID_EPISTEMIC_SCORING_MODES:
        reasons.append(f"invalid_epistemic_scoring_mode:{raw_scoring!r}")
        scoring_val = str(raw_scoring)
        u1_invalid = True
    else:
        scoring_val = raw_scoring

    raw_gamma = getattr(engine, "dof_penalty_gamma", DEFAULT_DOF_PENALTY_GAMMA)
    if (
        not isinstance(raw_gamma, (int, float))
        or isinstance(raw_gamma, bool)
        or not math.isfinite(float(raw_gamma))
        or float(raw_gamma) < 0.0
    ):
        reasons.append("invalid_dof_penalty_gamma")
        gamma_val = 0.0
        u1_invalid = True
    else:
        gamma_val = round(float(raw_gamma), 12)

    raw_disamb = getattr(engine, "active_disambiguation_mode", DEFAULT_ACTIVE_DISAMBIGUATION_MODE)
    if not isinstance(raw_disamb, str) or raw_disamb not in VALID_ACTIVE_DISAMBIGUATION_MODES:
        reasons.append(f"invalid_active_disambiguation_mode:{raw_disamb!r}")
        disamb_val = str(raw_disamb)
        u1_invalid = True
    else:
        disamb_val = raw_disamb

    raw_max_q = getattr(engine, "max_active_queries", DEFAULT_MAX_ACTIVE_QUERIES)
    if not isinstance(raw_max_q, int) or isinstance(raw_max_q, bool) or raw_max_q < 0:
        reasons.append("invalid_max_active_queries")
        max_q_val = 0
        u1_invalid = True
    else:
        max_q_val = int(raw_max_q)

    raw_q_pts = getattr(engine, "active_query_points_per_call", DEFAULT_ACTIVE_QUERY_POINTS_PER_CALL)
    if not isinstance(raw_q_pts, int) or isinstance(raw_q_pts, bool) or raw_q_pts < 1:
        reasons.append("invalid_active_query_points_per_call")
        q_pts_val = 1
        u1_invalid = True
    else:
        q_pts_val = int(raw_q_pts)

    raw_tol_mult = getattr(engine, "disagreement_tol_multiplier", DEFAULT_DISAGREEMENT_TOL_MULTIPLIER)
    if (
        not isinstance(raw_tol_mult, (int, float))
        or isinstance(raw_tol_mult, bool)
        or not math.isfinite(float(raw_tol_mult))
        or float(raw_tol_mult) <= 0.0
    ):
        reasons.append("invalid_disagreement_tol_multiplier")
        tol_mult_val = 0.0
        u1_invalid = True
    else:
        tol_mult_val = round(float(raw_tol_mult), 12)

    raw_pol_obj = getattr(engine, "_m12_policy_objective_mode", DEFAULT_POLICY_OBJECTIVE_MODE)
    if not isinstance(raw_pol_obj, str) or raw_pol_obj not in VALID_POLICY_OBJECTIVE_MODES:
        reasons.append(f"invalid_policy_objective_mode:{raw_pol_obj!r}")
        pol_obj_val = str(raw_pol_obj)
        u1_invalid = True
    else:
        pol_obj_val = raw_pol_obj

    # Check whether `_propose_local_expressions` was monkeypatched outside `configure_single_action_engine`
    m12_disabled = bool(getattr(engine, "_m12_local_expressions_disabled", False))
    if "_propose_local_expressions" in getattr(engine, "__dict__", {}) and not m12_disabled:
        reasons.append("unidentifiable_custom_local_expressions_override")
    local_expr_enabled = (arm in {"EqualExprLocal", "FullHegel"}) and not m12_disabled

    oracle_ok, oracle_id, oracle_reason = _identify_replay_callback(
        getattr(engine, "active_query_oracle", None),
        "active_query_oracle",
    )
    if not oracle_ok:
        reasons.append(oracle_reason)

    proposer_ok, proposer_id, proposer_reason = _identify_replay_callback(
        getattr(engine, "external_proposer", None),
        "external_proposer",
    )
    if not proposer_ok:
        reasons.append(proposer_reason)

    engine_extra = getattr(engine, "replay_extra_config", None)
    merged_extra: Any
    if engine_extra is not None and extra_config is not None:
        if isinstance(engine_extra, dict) and isinstance(extra_config, dict):
            merged_extra = {**engine_extra, **extra_config}
        else:
            merged_extra = extra_config
    elif extra_config is not None:
        merged_extra = extra_config
    else:
        merged_extra = engine_extra

    extra_ok, norm_extra, extra_reason = _canonicalize_extra_config(merged_extra)
    if not extra_ok:
        reasons.append(extra_reason)

    # Check for unexpected ad-hoc decision attributes attached onto `engine.__dict__`
    known_engine_attrs = {
        "arm",
        "allowed_actions",
        "lambda_mdl",
        "mu_cost",
        "use_blanket",
        "active_query_oracle",
        "external_proposer",
        "tie_margin",
        "epistemic_scoring_mode",
        "dof_penalty_gamma",
        "active_disambiguation_mode",
        "max_active_queries",
        "active_query_points_per_call",
        "disagreement_tol_multiplier",
        "active_queries_used",
        "last_disambiguation_telemetry",
        "_last_disambiguation_telemetry",
        "disambiguation_log",
        "_disambiguation_log",
        "_m12_policy_objective_mode",
        "_m12_selective_stop_loss",
        "_propose_local_expressions",
        "_m12_local_expressions_disabled",
        "replay_extra_config",
        "hegel_step",
        "evaluate_candidate",
        "_collect_all_proposals",
    }
    unexpected_attrs = sorted(set(getattr(engine, "__dict__", {}).keys()) - known_engine_attrs)
    if unexpected_attrs:
        reasons.append(f"unsupported_engine_instance_attributes:{','.join(unexpected_attrs)}")

    use_v4 = u1_invalid or _has_nondefault_u1_values(
        epistemic_scoring_mode=scoring_val,
        dof_penalty_gamma=gamma_val,
        active_disambiguation_mode=disamb_val,
        max_active_queries=max_q_val,
        active_query_points_per_call=q_pts_val,
        disagreement_tol_multiplier=tol_mult_val,
        policy_objective_mode=pol_obj_val,
    )

    dedup_reasons = list(dict.fromkeys(r for r in reasons if r))
    supported = len(dedup_reasons) == 0
    base_cfg: dict[str, Any] = {
        "config_schema_version": REPLAY_CONFIG_SCHEMA_VERSION_V4 if use_v4 else REPLAY_CONFIG_SCHEMA_VERSION,
        "verifier_version": str(verifier_version),
        "arm": arm,
        "allowed_actions": sorted(str(a) for a in engine.allowed_actions),
        "use_blanket": bool(engine.use_blanket),
        "lambda_mdl": lambda_val,
        "mu_cost": mu_val,
        "tie_margin": tie_val,
        "local_expressions_enabled": bool(local_expr_enabled),
        "has_active_query_oracle": bool(getattr(engine, "active_query_oracle", None) is not None),
        "active_query_oracle_identity": oracle_id,
        "has_external_proposer": bool(getattr(engine, "external_proposer", None) is not None),
        "external_proposer_identity": proposer_id,
        "fitter_solver_version": FITTER_SOLVER_VERSION,
        "extra_config": norm_extra,
        "config_supported_for_exact_replay": bool(supported),
        "unsupported_config_reason": ";".join(dedup_reasons),
    }
    if use_v4:
        base_cfg.update(
            {
                "epistemic_scoring_mode": scoring_val,
                "dof_penalty_gamma": gamma_val,
                "active_disambiguation_mode": disamb_val,
                "max_active_queries": max_q_val,
                "active_query_points_per_call": q_pts_val,
                "disagreement_tol_multiplier": tol_mult_val,
                "policy_objective_mode": pol_obj_val,
            }
        )
    return base_cfg


def build_single_action_replay_config(
    action_name: str,
    *,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
    arm: str = "FullHegel",
    use_blanket: bool = True,
    lambda_mdl: float = DEFAULT_LAMBDA_MDL,
    mu_cost: float = DEFAULT_MU_COST,
    tie_margin: float = DEFAULT_TIE_MARGIN,
    has_active_query_oracle: bool = False,
    active_query_oracle_identity: str | None = None,
    has_external_proposer: bool = False,
    external_proposer_identity: str | None = None,
    epistemic_scoring_mode: str = DEFAULT_EPISTEMIC_SCORING_MODE,
    dof_penalty_gamma: float = DEFAULT_DOF_PENALTY_GAMMA,
    active_disambiguation_mode: str = DEFAULT_ACTIVE_DISAMBIGUATION_MODE,
    max_active_queries: int = DEFAULT_MAX_ACTIVE_QUERIES,
    active_query_points_per_call: int = DEFAULT_ACTIVE_QUERY_POINTS_PER_CALL,
    disagreement_tol_multiplier: float = DEFAULT_DISAGREEMENT_TOL_MULTIPLIER,
    policy_objective_mode: str = DEFAULT_POLICY_OBJECTIVE_MODE,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical `m12_replay_config_v3` or `m12_replay_config_v4` dict for single-action execution."""
    act = str(action_name)
    resolved_oracle_id = (
        active_query_oracle_identity
        if active_query_oracle_identity is not None
        else (BUILTIN_WORLD_ORACLE_ID if has_active_query_oracle else None)
    )
    use_v4 = (
        epistemic_scoring_mode not in VALID_EPISTEMIC_SCORING_MODES
        or active_disambiguation_mode not in VALID_ACTIVE_DISAMBIGUATION_MODES
        or policy_objective_mode not in VALID_POLICY_OBJECTIVE_MODES
        or not isinstance(dof_penalty_gamma, (int, float))
        or isinstance(dof_penalty_gamma, bool)
        or not math.isfinite(float(dof_penalty_gamma))
        or float(dof_penalty_gamma) < 0.0
        or not isinstance(max_active_queries, int)
        or isinstance(max_active_queries, bool)
        or max_active_queries < 0
        or not isinstance(active_query_points_per_call, int)
        or isinstance(active_query_points_per_call, bool)
        or active_query_points_per_call < 1
        or not isinstance(disagreement_tol_multiplier, (int, float))
        or isinstance(disagreement_tol_multiplier, bool)
        or not math.isfinite(float(disagreement_tol_multiplier))
        or float(disagreement_tol_multiplier) <= 0.0
        or _has_nondefault_u1_values(
            epistemic_scoring_mode=epistemic_scoring_mode,
            dof_penalty_gamma=float(dof_penalty_gamma),
            active_disambiguation_mode=active_disambiguation_mode,
            max_active_queries=int(max_active_queries),
            active_query_points_per_call=int(active_query_points_per_call),
            disagreement_tol_multiplier=float(disagreement_tol_multiplier),
            policy_objective_mode=policy_objective_mode,
        )
    )
    raw: dict[str, Any] = {
        "config_schema_version": REPLAY_CONFIG_SCHEMA_VERSION_V4 if use_v4 else REPLAY_CONFIG_SCHEMA_VERSION,
        "verifier_version": str(verifier_version),
        "arm": str(arm),
        "allowed_actions": [act],
        "use_blanket": bool(use_blanket),
        "lambda_mdl": lambda_mdl,
        "mu_cost": mu_cost,
        "tie_margin": tie_margin,
        "local_expressions_enabled": bool(act == "Specialize" and str(arm) in {"EqualExprLocal", "FullHegel"}),
        "has_active_query_oracle": bool(has_active_query_oracle),
        "active_query_oracle_identity": resolved_oracle_id,
        "has_external_proposer": bool(has_external_proposer),
        "external_proposer_identity": external_proposer_identity,
        "fitter_solver_version": FITTER_SOLVER_VERSION,
        "extra_config": extra_config if extra_config is not None else {},
    }
    if use_v4:
        raw.update(
            {
                "epistemic_scoring_mode": epistemic_scoring_mode,
                "dof_penalty_gamma": dof_penalty_gamma,
                "active_disambiguation_mode": active_disambiguation_mode,
                "max_active_queries": max_active_queries,
                "active_query_points_per_call": active_query_points_per_call,
                "disagreement_tol_multiplier": disagreement_tol_multiplier,
                "policy_objective_mode": policy_objective_mode,
            }
        )
    return normalize_replay_execution_config(raw, default_verifier_version=verifier_version)


def normalize_replay_execution_config(
    raw_config: dict[str, Any] | DialecticalRevisionEngine,
    *,
    default_verifier_version: str = DEFAULT_VERIFIER_VERSION,
    require_explicit_v3_fields: bool = False,
) -> dict[str, Any]:
    """Normalize an engine or config dict into canonical `m12_replay_config_v3` or `v4` (fail-closed on invalid/legacy)."""
    if isinstance(raw_config, DialecticalRevisionEngine):
        return extract_engine_replay_config(raw_config, verifier_version=default_verifier_version)

    if not isinstance(raw_config, dict):
        return {
            "config_schema_version": "invalid_non_mapping_config",
            "verifier_version": str(default_verifier_version),
            "arm": "FullHegel",
            "allowed_actions": [],
            "use_blanket": True,
            "lambda_mdl": DEFAULT_LAMBDA_MDL,
            "mu_cost": DEFAULT_MU_COST,
            "tie_margin": DEFAULT_TIE_MARGIN,
            "local_expressions_enabled": True,
            "has_active_query_oracle": False,
            "active_query_oracle_identity": None,
            "has_external_proposer": False,
            "external_proposer_identity": None,
            "fitter_solver_version": FITTER_SOLVER_VERSION,
            "extra_config": {},
            "config_supported_for_exact_replay": False,
            "unsupported_config_reason": "execution_config_not_dict_or_engine",
        }

    reasons: list[str] = []
    unknown_keys = sorted(set(raw_config.keys()) - ALLOWED_INPUT_CONFIG_KEYS)
    if unknown_keys:
        reasons.append(f"unknown_execution_config_keys:{','.join(unknown_keys)}")

    explicit_schema = raw_config.get("config_schema_version", raw_config.get("schema_version"))
    has_any_u1_keys = bool(set(raw_config.keys()) & U1_V4_EXTENSION_KEYS)
    target_v4 = (explicit_schema == REPLAY_CONFIG_SCHEMA_VERSION_V4) or (
        explicit_schema is None and has_any_u1_keys
    )

    if require_explicit_v3_fields:
        base_req = {
            "config_schema_version",
            "verifier_version",
            "arm",
            "allowed_actions",
            "use_blanket",
            "lambda_mdl",
            "mu_cost",
            "tie_margin",
            "extra_config",
        }
        if explicit_schema == REPLAY_CONFIG_SCHEMA_VERSION_V4:
            req_set = base_req | U1_V4_EXTENSION_KEYS
            missing = sorted(req_set - set(raw_config.keys()))
            if missing:
                reasons.append(f"legacy_incomplete_replay_config:schema={explicit_schema!r},missing={missing}")
        elif explicit_schema == REPLAY_CONFIG_SCHEMA_VERSION:
            missing = sorted(base_req - set(raw_config.keys()))
            if missing:
                reasons.append(f"legacy_incomplete_replay_config:schema={explicit_schema!r},missing={missing}")
            if has_any_u1_keys:
                reasons.append("u1_fields_require_m12_replay_config_v4")
        else:
            missing = sorted(base_req - set(raw_config.keys()))
            reasons.append(f"legacy_incomplete_replay_config:schema={explicit_schema!r},missing={missing}")
    elif explicit_schema is not None and explicit_schema not in {
        REPLAY_CONFIG_SCHEMA_VERSION,
        REPLAY_CONFIG_SCHEMA_VERSION_V4,
    }:
        reasons.append(f"unsupported_config_schema_version:{explicit_schema!r}")
    elif explicit_schema == REPLAY_CONFIG_SCHEMA_VERSION and has_any_u1_keys:
        reasons.append("u1_fields_require_m12_replay_config_v4")

    if raw_config.get("config_supported_for_exact_replay") is False:
        prior_raw = str(raw_config.get("unsupported_config_reason") or "explicitly_marked_unsupported")
        for item in prior_raw.split(";"):
            if item.strip():
                reasons.append(item.strip())

    arm = str(raw_config.get("arm", "FullHegel"))
    if arm not in M11_ABLATION_ARMS:
        reasons.append(f"unknown_arm:{arm}")

    raw_allowed = raw_config.get("allowed_actions")
    if raw_allowed is None:
        allowed_list = sorted(str(a) for a in ARM_ALLOWED_ACTIONS.get(arm, M11_ACTION_SPACE))
    elif isinstance(raw_allowed, (list, tuple, set, frozenset)):
        allowed_list = sorted(str(a) for a in raw_allowed)
    else:
        allowed_list = []
        reasons.append("invalid_allowed_actions_type")

    def _parse_num(key: str, default: float) -> float:
        val = raw_config.get(key, default)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            reasons.append(f"nonfinite_or_invalid_{key}")
            return 0.0
        return round(float(val), 12)

    lam = _parse_num("lambda_mdl", DEFAULT_LAMBDA_MDL)
    mu = _parse_num("mu_cost", DEFAULT_MU_COST)
    tie = _parse_num("tie_margin", DEFAULT_TIE_MARGIN)

    default_local_expr = (
        (allowed_list == ["Specialize"] or len(allowed_list) > 1)
        and arm in {"EqualExprLocal", "FullHegel"}
    )
    local_expr = bool(raw_config.get("local_expressions_enabled", default_local_expr))

    has_oracle = bool(raw_config.get("has_active_query_oracle", False))
    if "active_query_oracle_identity" in raw_config:
        oracle_id = raw_config.get("active_query_oracle_identity")
    else:
        oracle_id = BUILTIN_WORLD_ORACLE_ID if has_oracle else None
    if has_oracle:
        if not isinstance(oracle_id, str) or not oracle_id or oracle_id.startswith("unidentifiable:"):
            reasons.append("unidentifiable_active_query_oracle_callback")
    else:
        oracle_id = None

    has_proposer = bool(raw_config.get("has_external_proposer", False))
    proposer_id = raw_config.get("external_proposer_identity")
    if has_proposer:
        if not isinstance(proposer_id, str) or not proposer_id or proposer_id.startswith("unidentifiable:"):
            reasons.append("unidentifiable_external_proposer_callback")
    else:
        proposer_id = None

    extra_ok, norm_extra, extra_reason = _canonicalize_extra_config(raw_config.get("extra_config"))
    if not extra_ok:
        reasons.append(extra_reason)

    u1_dict: dict[str, Any] = {}
    if target_v4:
        sc = raw_config.get("epistemic_scoring_mode", DEFAULT_EPISTEMIC_SCORING_MODE)
        if not isinstance(sc, str) or sc not in VALID_EPISTEMIC_SCORING_MODES:
            reasons.append(f"invalid_epistemic_scoring_mode:{sc!r}")
            sc = str(sc)
        gm = raw_config.get("dof_penalty_gamma", DEFAULT_DOF_PENALTY_GAMMA)
        if not isinstance(gm, (int, float)) or isinstance(gm, bool) or not math.isfinite(float(gm)) or float(gm) < 0.0:
            reasons.append("invalid_dof_penalty_gamma")
            gm_val = 0.0
        else:
            gm_val = round(float(gm), 12)
        dm = raw_config.get("active_disambiguation_mode", DEFAULT_ACTIVE_DISAMBIGUATION_MODE)
        if not isinstance(dm, str) or dm not in VALID_ACTIVE_DISAMBIGUATION_MODES:
            reasons.append(f"invalid_active_disambiguation_mode:{dm!r}")
            dm = str(dm)
        mq = raw_config.get("max_active_queries", DEFAULT_MAX_ACTIVE_QUERIES)
        if not isinstance(mq, int) or isinstance(mq, bool) or mq < 0:
            reasons.append("invalid_max_active_queries")
            mq_val = 0
        else:
            mq_val = int(mq)
        qp = raw_config.get("active_query_points_per_call", DEFAULT_ACTIVE_QUERY_POINTS_PER_CALL)
        if not isinstance(qp, int) or isinstance(qp, bool) or qp < 1:
            reasons.append("invalid_active_query_points_per_call")
            qp_val = 1
        else:
            qp_val = int(qp)
        tm = raw_config.get("disagreement_tol_multiplier", DEFAULT_DISAGREEMENT_TOL_MULTIPLIER)
        if (
            not isinstance(tm, (int, float))
            or isinstance(tm, bool)
            or not math.isfinite(float(tm))
            or float(tm) <= 0.0
        ):
            reasons.append("invalid_disagreement_tol_multiplier")
            tm_val = 0.0
        else:
            tm_val = round(float(tm), 12)
        po = raw_config.get("policy_objective_mode", DEFAULT_POLICY_OBJECTIVE_MODE)
        if not isinstance(po, str) or po not in VALID_POLICY_OBJECTIVE_MODES:
            reasons.append(f"invalid_policy_objective_mode:{po!r}")
            po = str(po)

        # If caller supplied unversioned dict whose U1 keys are ALL default, canonicalize cleanly to v3 unless v4 was explicit!
        if (
            explicit_schema is None
            and len(reasons) == 0
            and not _has_nondefault_u1_values(
                epistemic_scoring_mode=sc,
                dof_penalty_gamma=gm_val,
                active_disambiguation_mode=dm,
                max_active_queries=mq_val,
                active_query_points_per_call=qp_val,
                disagreement_tol_multiplier=tm_val,
                policy_objective_mode=po,
            )
        ):
            target_v4 = False
        else:
            u1_dict = {
                "epistemic_scoring_mode": sc,
                "dof_penalty_gamma": gm_val,
                "active_disambiguation_mode": dm,
                "max_active_queries": mq_val,
                "active_query_points_per_call": qp_val,
                "disagreement_tol_multiplier": tm_val,
                "policy_objective_mode": po,
            }

    dedup_reasons = list(dict.fromkeys(r for r in reasons if r))
    supported = len(dedup_reasons) == 0
    if require_explicit_v3_fields and explicit_schema not in {
        REPLAY_CONFIG_SCHEMA_VERSION,
        REPLAY_CONFIG_SCHEMA_VERSION_V4,
    }:
        schema_out = str(explicit_schema or "legacy_incomplete_pre_v3")
    else:
        schema_out = REPLAY_CONFIG_SCHEMA_VERSION_V4 if target_v4 else REPLAY_CONFIG_SCHEMA_VERSION

    out_cfg: dict[str, Any] = {
        "config_schema_version": schema_out,
        "verifier_version": str(raw_config.get("verifier_version", default_verifier_version)),
        "arm": arm,
        "allowed_actions": allowed_list,
        "use_blanket": bool(raw_config.get("use_blanket", True)),
        "lambda_mdl": lam,
        "mu_cost": mu,
        "tie_margin": tie,
        "local_expressions_enabled": local_expr,
        "has_active_query_oracle": has_oracle,
        "active_query_oracle_identity": oracle_id,
        "has_external_proposer": has_proposer,
        "external_proposer_identity": proposer_id,
        "fitter_solver_version": str(raw_config.get("fitter_solver_version", FITTER_SOLVER_VERSION)),
        "extra_config": norm_extra,
        "config_supported_for_exact_replay": bool(supported),
        "unsupported_config_reason": ";".join(dedup_reasons),
    }
    if target_v4:
        out_cfg.update(u1_dict)
    return out_cfg


def compute_replay_config_digest(
    *,
    execution_config: dict[str, Any] | DialecticalRevisionEngine | None = None,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
    arm: str = "FullHegel",
    allowed_actions: list[str] | tuple[str, ...] | frozenset[str] | None = None,
    use_blanket: bool = True,
    lambda_mdl: float = DEFAULT_LAMBDA_MDL,
    mu_cost: float = DEFAULT_MU_COST,
    tie_margin: float = DEFAULT_TIE_MARGIN,
    local_expressions_enabled: bool | None = None,
    has_active_query_oracle: bool = False,
    active_query_oracle_identity: str | None = None,
    has_external_proposer: bool = False,
    external_proposer_identity: str | None = None,
    epistemic_scoring_mode: str = DEFAULT_EPISTEMIC_SCORING_MODE,
    dof_penalty_gamma: float = DEFAULT_DOF_PENALTY_GAMMA,
    active_disambiguation_mode: str = DEFAULT_ACTIVE_DISAMBIGUATION_MODE,
    max_active_queries: int = DEFAULT_MAX_ACTIVE_QUERIES,
    active_query_points_per_call: int = DEFAULT_ACTIVE_QUERY_POINTS_PER_CALL,
    disagreement_tol_multiplier: float = DEFAULT_DISAGREEMENT_TOL_MULTIPLIER,
    policy_objective_mode: str = DEFAULT_POLICY_OBJECTIVE_MODE,
    extra_config: dict[str, Any] | None = None,
) -> str:
    """Compute 64-hex SHA-256 of the complete canonical `m12_replay_config_v3` or `v4` execution config."""
    if execution_config is not None:
        norm = normalize_replay_execution_config(
            execution_config,
            default_verifier_version=verifier_version,
        )
    else:
        acts = (
            sorted(str(a) for a in allowed_actions)
            if allowed_actions is not None
            else sorted(str(a) for a in ARM_ALLOWED_ACTIONS.get(arm, M11_ACTION_SPACE))
        )
        loc_enabled = (
            bool(local_expressions_enabled)
            if local_expressions_enabled is not None
            else ((acts == ["Specialize"] or len(acts) > 1) and str(arm) in {"EqualExprLocal", "FullHegel"})
        )
        use_v4 = _has_nondefault_u1_values(
            epistemic_scoring_mode=epistemic_scoring_mode,
            dof_penalty_gamma=dof_penalty_gamma,
            active_disambiguation_mode=active_disambiguation_mode,
            max_active_queries=max_active_queries,
            active_query_points_per_call=active_query_points_per_call,
            disagreement_tol_multiplier=disagreement_tol_multiplier,
            policy_objective_mode=policy_objective_mode,
        )
        raw: dict[str, Any] = {
            "config_schema_version": REPLAY_CONFIG_SCHEMA_VERSION_V4 if use_v4 else REPLAY_CONFIG_SCHEMA_VERSION,
            "verifier_version": str(verifier_version),
            "arm": str(arm),
            "allowed_actions": acts,
            "use_blanket": bool(use_blanket),
            "lambda_mdl": lambda_mdl,
            "mu_cost": mu_cost,
            "tie_margin": tie_margin,
            "local_expressions_enabled": loc_enabled,
            "has_active_query_oracle": bool(has_active_query_oracle),
            "active_query_oracle_identity": (
                active_query_oracle_identity
                if active_query_oracle_identity is not None
                else (BUILTIN_WORLD_ORACLE_ID if has_active_query_oracle else None)
            ),
            "has_external_proposer": bool(has_external_proposer),
            "external_proposer_identity": external_proposer_identity,
            "fitter_solver_version": FITTER_SOLVER_VERSION,
            "extra_config": extra_config if extra_config is not None else {},
        }
        if use_v4:
            raw.update(
                {
                    "epistemic_scoring_mode": epistemic_scoring_mode,
                    "dof_penalty_gamma": dof_penalty_gamma,
                    "active_disambiguation_mode": active_disambiguation_mode,
                    "max_active_queries": max_active_queries,
                    "active_query_points_per_call": active_query_points_per_call,
                    "disagreement_tol_multiplier": disagreement_tol_multiplier,
                    "policy_objective_mode": policy_objective_mode,
                }
            )
        norm = normalize_replay_execution_config(raw, default_verifier_version=verifier_version)

    key_set = (
        REQUIRED_V4_CONFIG_KEYS
        if norm.get("config_schema_version") == REPLAY_CONFIG_SCHEMA_VERSION_V4
        and REQUIRED_V4_CONFIG_KEYS.issubset(norm.keys())
        else REQUIRED_V3_CONFIG_KEYS
    )
    hash_payload = {
        k: norm[k]
        for k in sorted(key_set)
    }
    if not norm["config_supported_for_exact_replay"]:
        hash_payload["unsupported_config_reason"] = norm.get("unsupported_config_reason", "")
    return canonical_json_hash(hash_payload, length=64)


def compute_transition_lookup_key(
    decision_state_digest: str,
    action_digest: str,
    config_digest: str,
) -> str:
    """Compute `K_new = SHA256(decision_state_digest, action_digest, config_digest)`."""
    return canonical_json_hash(
        {
            "schema_version": "m12_transition_key_v3",
            "decision_state_digest": str(decision_state_digest),
            "action_digest": str(action_digest),
            "config_digest": str(config_digest),
        },
        length=64,
    )


def _canonical_step_outcome_projection(step_report: dict[str, Any]) -> dict[str, Any]:
    """Timing-invariant projection of `step_report` for deterministic conflict & record-integrity hashing."""
    if not step_report:
        return {}
    proj = {
        k: v
        for k, v in step_report.items()
        if k not in {"wall_clock_ms", "elapsed_ms"}
    }
    for float_key in ("initial_rmse", "final_rmse", "historical_retention_rate", "total_mdl_bits"):
        if float_key in proj and proj[float_key] is not None:
            proj[float_key] = round(float(proj[float_key]), 12)
    return proj


def _canonical_historical_cost_counts(cost_dict: dict[str, Any]) -> dict[str, int]:
    return {
        "explain_obligation_calls": int(cost_dict.get("explain_obligation_calls", 0)),
        "candidate_eval_calls": int(cost_dict.get("candidate_eval_calls", 0)),
        "rejected_candidate_work_calls": int(cost_dict.get("rejected_candidate_work_calls", 0)),
        "cert_reuse_calls": int(cost_dict.get("cert_reuse_calls", 0)),
    }


def compute_transition_record_digest(
    *,
    pre_theory_sha256: str,
    pre_decision_state_digest: str,
    evidence_prefix_digest: str,
    action_digest: str,
    config_digest: str,
    chosen_action: str,
    post_theory_sha256: str,
    post_decision_state_digest: str,
    post_snapshot_digest: str | None,
    step_report: dict[str, Any],
    historical_cost: dict[str, Any],
) -> str:
    """Compute 64-hex `transition_record_digest` binding input identities, action, config, post-state, and outcome."""
    return canonical_json_hash(
        {
            "schema_version": REPLAY_SCHEMA_VERSION,
            "pre_theory_sha256": str(pre_theory_sha256),
            "pre_decision_state_digest": str(pre_decision_state_digest),
            "evidence_prefix_digest": str(evidence_prefix_digest),
            "action_digest": str(action_digest),
            "config_digest": str(config_digest),
            "chosen_action": str(chosen_action),
            "post_theory_sha256": str(post_theory_sha256),
            "post_decision_state_digest": str(post_decision_state_digest),
            "post_snapshot_digest": post_snapshot_digest,
            "canonical_outcome": _canonical_step_outcome_projection(step_report),
            "historical_cost_counts": _canonical_historical_cost_counts(historical_cost),
        },
        length=64,
    )


@dataclass
class RevisionTrajectoryStep:
    """Append-only trajectory record emitted for one executed `(s_t, obs_t) -> s_{t+1}` revision step."""

    step_index: int
    pre_theory_sha256: str
    evidence_prefix_digest: str
    incoming_evidence_id: str
    incoming_observation_digest: str
    diagnosis_summary: dict[str, Any]
    candidate_records: list[dict[str, Any]]
    chosen_action: str
    post_theory_sha256: str
    verifier_version: str = DEFAULT_VERIFIER_VERSION
    action_key: str = ""
    pre_decision_state_digest: str = ""
    post_decision_state_digest: str = ""
    action_digest: str = ""
    config_digest: str = ""
    execution_config: dict[str, Any] = field(default_factory=dict)
    patch_spec: dict[str, Any] | None = None
    post_snapshot_digest: str | None = None
    transition_key_sha256: str = ""
    transition_record_digest: str = ""
    historical_cost: dict[str, Any] = field(default_factory=dict)
    step_report: dict[str, Any] = field(default_factory=dict)
    post_theory_snapshot: dict[str, Any] | None = None
    is_counterfactual_branch: bool = False

    def __post_init__(self) -> None:
        if not self.action_key:
            self.action_key = self.chosen_action
        if not self.pre_decision_state_digest:
            self.pre_decision_state_digest = canonical_json_hash(
                {
                    "legacy_pre_theory_sha256": self.pre_theory_sha256,
                    "legacy_evidence_prefix_digest": self.evidence_prefix_digest,
                },
                length=64,
            )
        if not self.post_decision_state_digest:
            if self.post_theory_snapshot is not None:
                recovered = GlobalTheoryState.from_dict(self.post_theory_snapshot)
                self.post_decision_state_digest = compute_decision_state_digest(recovered)
            else:
                self.post_decision_state_digest = self.post_theory_sha256
        if not self.execution_config:
            # Synthesized without explicit `execution_config` -> mark legacy incomplete (never silently fabricate v3!)
            self.execution_config = {
                "config_schema_version": "legacy_incomplete_pre_v3",
                "verifier_version": self.verifier_version,
                "arm": "FullHegel",
                "allowed_actions": (
                    [self.action_key]
                    if self.is_counterfactual_branch
                    else sorted(str(a) for a in ARM_ALLOWED_ACTIONS["FullHegel"])
                ),
                "config_supported_for_exact_replay": False,
                "unsupported_config_reason": "missing_explicit_v3_execution_config",
            }
        else:
            self.execution_config = normalize_replay_execution_config(
                self.execution_config,
                default_verifier_version=self.verifier_version,
                require_explicit_v3_fields=True,
            )
        if not self.action_digest:
            self.action_digest = compute_action_spec_digest(
                self.action_key,
                patch_spec=self.patch_spec,
                allowed_actions=self.execution_config.get("allowed_actions"),
            )
        if not self.config_digest:
            self.config_digest = compute_replay_config_digest(execution_config=self.execution_config)
        if self.post_snapshot_digest is None and self.post_theory_snapshot is not None:
            self.post_snapshot_digest = compute_snapshot_content_digest(self.post_theory_snapshot)
        if not self.historical_cost:
            ver_calls = sum(int(c.get("verifier_calls", 0)) for c in self.candidate_records)
            cert_reuses = sum(int(c.get("cert_reuse", c.get("cert_reuses", 0))) for c in self.candidate_records)
            rej_calls = sum(1 for c in self.candidate_records if not c.get("approved", False))
            self.historical_cost = {
                "explain_obligation_calls": int(ver_calls),
                "candidate_eval_calls": len(self.candidate_records),
                "rejected_candidate_work_calls": int(rej_calls),
                "cert_reuse_calls": int(cert_reuses),
                "elapsed_ms": round(sum(float(c.get("elapsed_ms", 0.0)) for c in self.candidate_records), 4),
            }
        if not self.transition_key_sha256:
            self.transition_key_sha256 = compute_transition_lookup_key(
                self.pre_decision_state_digest,
                self.action_digest,
                self.config_digest,
            )
        if not self.transition_record_digest:
            self.transition_record_digest = compute_transition_record_digest(
                pre_theory_sha256=self.pre_theory_sha256,
                pre_decision_state_digest=self.pre_decision_state_digest,
                evidence_prefix_digest=self.evidence_prefix_digest,
                action_digest=self.action_digest,
                config_digest=self.config_digest,
                chosen_action=self.chosen_action,
                post_theory_sha256=self.post_theory_sha256,
                post_decision_state_digest=self.post_decision_state_digest,
                post_snapshot_digest=self.post_snapshot_digest,
                step_report=self.step_report,
                historical_cost=self.historical_cost,
            )

    def transition_key(self) -> str:
        """Canonical 64-hex `K_new = SHA256(decision_state_digest, action_digest, config_digest)`."""
        return self.transition_key_sha256

    @property
    def lookup_key(self) -> str:
        return self.transition_key_sha256

    def verify_record_integrity(self) -> None:
        """Verify `config_digest`, `transition_key_sha256`, `post_snapshot_digest`, and `transition_record_digest`."""
        expected_cfg_dig = compute_replay_config_digest(execution_config=self.execution_config)
        if self.config_digest != expected_cfg_dig:
            raise ReplayIntegrityError(
                f"invalid_snapshot_integrity: config_digest mismatch ({self.config_digest} != {expected_cfg_dig})"
            )
        expected_key = compute_transition_lookup_key(
            self.pre_decision_state_digest,
            self.action_digest,
            self.config_digest,
        )
        if self.transition_key_sha256 != expected_key:
            raise ReplayIntegrityError(
                f"invalid_snapshot_integrity: transition_key_sha256 mismatch ({self.transition_key_sha256} != {expected_key})"
            )
        recomputed_snap_dig = compute_snapshot_content_digest(self.post_theory_snapshot)
        if self.post_theory_snapshot is not None and recomputed_snap_dig != self.post_snapshot_digest:
            raise ReplayIntegrityError(
                "invalid_snapshot_integrity: stored post_theory_snapshot content does not match post_snapshot_digest"
            )
        if self.post_theory_snapshot is None and self.post_snapshot_digest is not None:
            raise ReplayIntegrityError(
                "invalid_snapshot_integrity: post_theory_snapshot is missing while post_snapshot_digest is non-null"
            )
        expected_rec_dig = compute_transition_record_digest(
            pre_theory_sha256=self.pre_theory_sha256,
            pre_decision_state_digest=self.pre_decision_state_digest,
            evidence_prefix_digest=self.evidence_prefix_digest,
            action_digest=self.action_digest,
            config_digest=self.config_digest,
            chosen_action=self.chosen_action,
            post_theory_sha256=self.post_theory_sha256,
            post_decision_state_digest=self.post_decision_state_digest,
            post_snapshot_digest=self.post_snapshot_digest,
            step_report=self.step_report,
            historical_cost=self.historical_cost,
        )
        if self.transition_record_digest != expected_rec_dig:
            raise ReplayIntegrityError(
                "invalid_snapshot_integrity: transition_record_digest mismatch (record fields modified after signing)"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPLAY_SCHEMA_VERSION,
            "step_index": int(self.step_index),
            "pre_theory_sha256": self.pre_theory_sha256,
            "pre_decision_state_digest": self.pre_decision_state_digest,
            "evidence_prefix_digest": self.evidence_prefix_digest,
            "incoming_evidence_id": self.incoming_evidence_id,
            "incoming_observation_digest": self.incoming_observation_digest,
            "diagnosis_summary": deepcopy(self.diagnosis_summary),
            "candidate_records": deepcopy(self.candidate_records),
            "chosen_action": self.chosen_action,
            "action_key": self.action_key,
            "action_digest": self.action_digest,
            "config_digest": self.config_digest,
            "execution_config": deepcopy(self.execution_config),
            "patch_spec": deepcopy(self.patch_spec),
            "post_theory_sha256": self.post_theory_sha256,
            "post_decision_state_digest": self.post_decision_state_digest,
            "post_snapshot_digest": self.post_snapshot_digest,
            "transition_key_sha256": self.transition_key_sha256,
            "transition_record_digest": self.transition_record_digest,
            "historical_cost": deepcopy(self.historical_cost),
            "verifier_version": self.verifier_version,
            "step_report": deepcopy(self.step_report),
            "post_theory_snapshot": deepcopy(self.post_theory_snapshot),
            "is_counterfactual_branch": bool(self.is_counterfactual_branch),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RevisionTrajectoryStep":
        raw_exec_cfg = deepcopy(data.get("execution_config") or {})
        norm_exec_cfg = normalize_replay_execution_config(
            raw_exec_cfg,
            default_verifier_version=str(data.get("verifier_version", DEFAULT_VERIFIER_VERSION)),
            require_explicit_v3_fields=True,
        )
        # Preserve original legacy digests when loading pre-v3 JSONL records; only recompute if absent
        is_modern_schema = data.get("schema_version") == REPLAY_SCHEMA_VERSION and is_supported_replay_config(norm_exec_cfg)
        return cls(
            step_index=int(data["step_index"]),
            pre_theory_sha256=str(data["pre_theory_sha256"]),
            pre_decision_state_digest=str(data.get("pre_decision_state_digest", "")),
            evidence_prefix_digest=str(data["evidence_prefix_digest"]),
            incoming_evidence_id=str(data["incoming_evidence_id"]),
            incoming_observation_digest=str(data["incoming_observation_digest"]),
            diagnosis_summary=deepcopy(data.get("diagnosis_summary") or {}),
            candidate_records=deepcopy(data.get("candidate_records") or []),
            chosen_action=str(data["chosen_action"]),
            action_key=str(data.get("action_key") or data["chosen_action"]),
            action_digest=str(data.get("action_digest", "")),
            config_digest=str(data.get("config_digest", "")) if is_modern_schema else "",
            execution_config=norm_exec_cfg,
            patch_spec=deepcopy(data.get("patch_spec")),
            post_theory_sha256=str(data["post_theory_sha256"]),
            post_decision_state_digest=str(data.get("post_decision_state_digest", "")),
            post_snapshot_digest=data.get("post_snapshot_digest"),
            transition_key_sha256=str(data.get("transition_key_sha256", "")) if is_modern_schema else "",
            transition_record_digest=str(data.get("transition_record_digest", "")) if is_modern_schema else "",
            historical_cost=deepcopy(data.get("historical_cost") or {}),
            verifier_version=str(data.get("verifier_version", DEFAULT_VERIFIER_VERSION)),
            step_report=deepcopy(data.get("step_report") or {}),
            post_theory_snapshot=deepcopy(data.get("post_theory_snapshot")),
            is_counterfactual_branch=bool(data.get("is_counterfactual_branch", False)),
        )


def _sanitize_report_json(val: Any) -> Any:
    if isinstance(val, float):
        return _safe_float_json(val)
    if isinstance(val, dict):
        return {str(k): _sanitize_report_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_report_json(x) for x in val]
    return val


def _serialize_step_report(report: M11StepReport) -> dict[str, Any]:
    raw = _sanitize_report_json(asdict(report))
    raw["initial_rmse"] = _safe_float_json(report.initial_rmse)
    raw["final_rmse"] = _safe_float_json(report.final_rmse)
    return raw


def _deserialize_step_report(data: dict[str, Any]) -> M11StepReport:
    d = deepcopy(data)
    d["initial_rmse"] = float("inf") if d.get("initial_rmse") is None else float(d["initial_rmse"])
    d["final_rmse"] = float("inf") if d.get("final_rmse") is None else float(d["final_rmse"])
    allowed_fields = set(M11StepReport.__dataclass_fields__.keys())
    filtered = {k: v for k, v in d.items() if k in allowed_fields}
    return M11StepReport(**filtered)


class TrajectoryRecorder:
    """Non-invasive instance wrapper logging complete M12.0–M12.1 decision, v3 config, & cost traces."""

    def __init__(
        self,
        jsonl_path: str | Path | None = None,
        *,
        verifier_version: str = DEFAULT_VERIFIER_VERSION,
        store_post_snapshots: bool = True,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        self.jsonl_path: Path | None = Path(jsonl_path) if jsonl_path is not None else None
        self.verifier_version = str(verifier_version)
        self.store_post_snapshots = bool(store_post_snapshots)
        self.extra_config = deepcopy(extra_config) if extra_config is not None else None
        self.steps: list[RevisionTrajectoryStep] = []
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def _append_step(self, step_rec: RevisionTrajectoryStep) -> None:
        self.steps.append(step_rec)
        if self.jsonl_path is not None:
            line = json.dumps(step_rec.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
            with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(line)

    def run_step(
        self,
        engine: DialecticalRevisionEngine,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        *,
        action_key_override: str | None = None,
        patch_spec: dict[str, Any] | None = None,
        is_counterfactual_branch: bool = False,
        extra_config: dict[str, Any] | None = None,
    ) -> M11StepReport:
        """Execute `engine.hegel_step(theory, obs)` while recording full v3 state/action/config digests."""
        pre_sha = compute_theory_semantic_digest(theory)
        prefix_digest = compute_evidence_prefix_digest(theory, obs)
        pre_decision_digest = compute_decision_state_digest(theory, obs)

        merged_extra: dict[str, Any] | None
        if self.extra_config is not None and extra_config is not None:
            merged_extra = {**self.extra_config, **extra_config}
        elif extra_config is not None:
            merged_extra = extra_config
        else:
            merged_extra = self.extra_config

        exec_cfg = extract_engine_replay_config(
            engine,
            verifier_version=self.verifier_version,
            extra_config=merged_extra,
        )
        cfg_digest = compute_replay_config_digest(execution_config=exec_cfg)

        pred_pre = theory.predict_observation_detailed(obs)
        diag_pre = ContradictionEngine.diagnose(theory, obs, prediction=pred_pre)
        diag_summary = {
            "conflict_kind": diag_pre.conflict_kind,
            "initial_execution_status": pred_pre.execution_status,
            "initial_rmse": _safe_float_json(diag_pre.residual_rmse),
            "tolerance": float(obs.tolerance),
            "recommended_actions": list(diag_pre.recommended_actions),
        }

        candidate_records: list[dict[str, Any]] = []
        orig_eval_fn = engine.evaluate_candidate
        step_ev_start = len(theory.verification_receipts.events)
        t_step0 = time.perf_counter()

        def _instrumented_evaluate_candidate(
            th_arg: GlobalTheoryState,
            obs_arg: WorldObservation,
            proposal: CandidateProposal,
            **kwargs: Any,
        ) -> CandidateProposal:
            ev_idx_start = len(th_arg.verification_receipts.events)
            t_c0 = time.perf_counter()
            evaluated_prop = orig_eval_fn(th_arg, obs_arg, proposal, **kwargs)
            c_elapsed_ms = (time.perf_counter() - t_c0) * 1000.0
            new_events = th_arg.verification_receipts.events[ev_idx_start:]
            verifier_calls = sum(1 for e in new_events if e["kind"] == "explain_obligation")
            cert_reuses = sum(1 for e in new_events if e["kind"] == "cert_reuse")

            cand_sha = evaluated_prop.candidate_theory.theory_sha256()
            patch_digest = canonical_json_hash(
                {
                    "action": evaluated_prop.action,
                    "primary_node_id": evaluated_prop.primary_node_id,
                    "candidate_theory_sha256": cand_sha,
                },
                length=64,
            )
            candidate_records.append(
                {
                    "action": evaluated_prop.action,
                    "primary_node_id": evaluated_prop.primary_node_id,
                    "patch_digest": patch_digest,
                    "approved": bool(evaluated_prop.gate_passed),
                    "objective": _safe_float_json(evaluated_prop.objective_score),
                    "predicted_loss": _safe_float_json(evaluated_prop.new_loss),
                    "history_loss": _safe_float_json(evaluated_prop.history_loss),
                    "mdl_bits": _safe_float_json(evaluated_prop.mdl_bits),
                    "rejection_reason": "" if evaluated_prop.gate_passed else str(evaluated_prop.gate_reason),
                    "verifier_calls": int(verifier_calls),
                    "cert_reuses": int(cert_reuses),
                    "elapsed_ms": round(float(c_elapsed_ms), 4),
                }
            )
            return evaluated_prop

        engine.evaluate_candidate = _instrumented_evaluate_candidate  # type: ignore[method-assign]
        try:
            report = engine.hegel_step(theory, obs)
        finally:
            engine.evaluate_candidate = orig_eval_fn  # type: ignore[method-assign]

        step_elapsed_ms = (time.perf_counter() - t_step0) * 1000.0
        historical_cost = _compute_receipt_delta_cost(
            theory.verification_receipts,
            step_ev_start,
            step_elapsed_ms,
        )

        post_sha = compute_theory_semantic_digest(theory)
        post_decision_digest = compute_decision_state_digest(theory)
        act_key = action_key_override if action_key_override is not None else report.chosen_action
        act_digest = compute_action_spec_digest(
            act_key,
            patch_spec=patch_spec,
            allowed_actions=exec_cfg["allowed_actions"],
        )
        snap = theory.snapshot() if self.store_post_snapshots else None
        snap_digest = compute_snapshot_content_digest(snap)
        step_rep_dict = _serialize_step_report(report)
        lookup_key = compute_transition_lookup_key(pre_decision_digest, act_digest, cfg_digest)
        rec_digest = compute_transition_record_digest(
            pre_theory_sha256=pre_sha,
            pre_decision_state_digest=pre_decision_digest,
            evidence_prefix_digest=prefix_digest,
            action_digest=act_digest,
            config_digest=cfg_digest,
            chosen_action=report.chosen_action,
            post_theory_sha256=post_sha,
            post_decision_state_digest=post_decision_digest,
            post_snapshot_digest=snap_digest,
            step_report=step_rep_dict,
            historical_cost=historical_cost,
        )

        step_rec = RevisionTrajectoryStep(
            step_index=obs.step_index,
            pre_theory_sha256=pre_sha,
            pre_decision_state_digest=pre_decision_digest,
            evidence_prefix_digest=prefix_digest,
            incoming_evidence_id=obs.evidence_id,
            incoming_observation_digest=obs.observation_digest(),
            diagnosis_summary=diag_summary,
            candidate_records=candidate_records,
            chosen_action=report.chosen_action,
            action_key=act_key,
            action_digest=act_digest,
            config_digest=cfg_digest,
            execution_config=exec_cfg,
            patch_spec=patch_spec,
            post_theory_sha256=post_sha,
            post_decision_state_digest=post_decision_digest,
            post_snapshot_digest=snap_digest,
            transition_key_sha256=lookup_key,
            transition_record_digest=rec_digest,
            historical_cost=historical_cost,
            verifier_version=self.verifier_version,
            step_report=step_rep_dict,
            post_theory_snapshot=snap,
            is_counterfactual_branch=is_counterfactual_branch,
        )
        self._append_step(step_rec)
        return report

    def wrap_engine(self, engine: DialecticalRevisionEngine) -> DialecticalRevisionEngine:
        """Attach recorder transparently to `engine.hegel_step` without mutating `DialecticalRevisionEngine` class."""
        orig_hegel_step = engine.hegel_step

        def _wrapped_hegel_step(theory: GlobalTheoryState, obs: WorldObservation) -> M11StepReport:
            engine.hegel_step = orig_hegel_step  # type: ignore[method-assign]
            try:
                return self.run_step(engine, theory, obs)
            finally:
                engine.hegel_step = _wrapped_hegel_step  # type: ignore[method-assign]

        engine.hegel_step = _wrapped_hegel_step  # type: ignore[method-assign]
        return engine

    @staticmethod
    def load_jsonl(path: str | Path) -> list[RevisionTrajectoryStep]:
        p = Path(path)
        if not p.exists():
            return []
        steps: list[RevisionTrajectoryStep] = []
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped:
                steps.append(RevisionTrajectoryStep.from_dict(json.loads(stripped)))
        return steps


# ============================================================================
# 2. Exact Counterfactual Replay Kernel (`M12.1` + `R3-04` + `C2` + `C3`)
# ============================================================================


@dataclass
class ReplayOutcome:
    """Result of querying `ExactCounterfactualReplayKernel.replay_step`.

    `source` is one of:
      - `"verified_exact_transition"` (`executed=True`)
      - `"recorded_result_only"` (`executed=False`, snapshot absent)
      - `"unsupported_exact_replay_config"` (`executed=False`, unidentifiable/legacy/invalid config)
      - `"unknown_unrecorded"` (`executed=False`, state/action/config unrecorded)
      - `"true_counterfactual_exec"` (`executed=True`, live fallback executed)
      - `"invalid_snapshot_integrity"` (`executed=False`, when `strict_integrity_errors=False`)
    """

    source: str
    executed: bool
    proposed_action: str
    pre_theory_sha256: str
    pre_decision_state_digest: str
    evidence_prefix_digest: str
    action_digest: str
    config_digest: str
    transition_key_sha256: str
    verifier_version: str
    post_theory_sha256: str | None
    post_decision_state_digest: str | None
    transition_record_digest: str | None
    step_report: M11StepReport | None
    verifier_calls_charged: int
    actual_replay_cost: dict[str, Any]
    replayed_historical_cost: dict[str, Any] | None
    elapsed_ms: float
    reason: str = ""

    @property
    def is_exact_hit(self) -> bool:
        return self.source == "verified_exact_transition"


FallbackCounterfactualFn = Callable[
    [GlobalTheoryState, WorldObservation, str],
    M11StepReport,
]


class ExactCounterfactualReplayKernel:
    """State-exact replay kernel enforcing v3 `K_new` config binding, conflict rejection, and `C3` cost deltas."""

    def __init__(
        self,
        steps: list[RevisionTrajectoryStep] | None = None,
        *,
        verifier_version: str = DEFAULT_VERIFIER_VERSION,
    ) -> None:
        self.verifier_version = str(verifier_version)
        self._index: dict[str, RevisionTrajectoryStep] = {}
        self._by_decision_state: dict[str, list[RevisionTrajectoryStep]] = {}
        self._seen_structural_shas: set[str] = set()
        self._seen_prefixes: set[tuple[str, str]] = set()
        self._seen_decision_states: set[str] = set()
        self._seen_state_verifiers: set[tuple[str, str]] = set()
        self.idempotent_duplicate_count: int = 0
        self.conflict_count: int = 0
        for step in steps or []:
            self.add_step(step)

    @staticmethod
    def _steps_semantically_identical(existing: RevisionTrajectoryStep, candidate: RevisionTrajectoryStep) -> bool:
        return (
            existing.post_theory_sha256 == candidate.post_theory_sha256
            and existing.post_decision_state_digest == candidate.post_decision_state_digest
            and existing.post_snapshot_digest == candidate.post_snapshot_digest
            and existing.chosen_action == candidate.chosen_action
            and _canonical_step_outcome_projection(existing.step_report)
            == _canonical_step_outcome_projection(candidate.step_report)
        )

    def add_step(self, step: RevisionTrajectoryStep) -> None:
        """Insert a `RevisionTrajectoryStep`; raises `ReplayKeyConflictError` on any conflicting `K_new`."""
        step.verify_record_integrity()
        k_new = step.transition_key()
        existing = self._index.get(k_new)
        if existing is not None:
            if not self._steps_semantically_identical(existing, step):
                self.conflict_count += 1
                raise ReplayKeyConflictError(
                    f"Conflicting replay transition for K_new={k_new}: "
                    f"existing post_sha={existing.post_theory_sha256} (post_decision={existing.post_decision_state_digest}) "
                    f"!= new post_sha={step.post_theory_sha256} (post_decision={step.post_decision_state_digest})"
                )
            self.idempotent_duplicate_count += 1
            return

        self._index[k_new] = step
        self._by_decision_state.setdefault(step.pre_decision_state_digest, []).append(step)
        self._seen_structural_shas.add(step.pre_theory_sha256)
        self._seen_prefixes.add((step.pre_theory_sha256, step.evidence_prefix_digest))
        self._seen_decision_states.add(step.pre_decision_state_digest)
        self._seen_state_verifiers.add((step.pre_decision_state_digest, step.verifier_version))

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path,
        *,
        verifier_version: str = DEFAULT_VERIFIER_VERSION,
    ) -> "ExactCounterfactualReplayKernel":
        steps = TrajectoryRecorder.load_jsonl(jsonl_path)
        return cls(steps=steps, verifier_version=verifier_version)

    def recorded_transition_count(self) -> int:
        return len(self._index)

    def available_actions(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        *,
        verifier_version: str | None = None,
    ) -> list[str]:
        """Return all actions with exact supported v3/v4 recorded transitions at `(theory, obs)`."""
        v_ver = self.verifier_version if verifier_version is None else str(verifier_version)
        dec_dig = compute_decision_state_digest(theory, obs)
        candidates = self._by_decision_state.get(dec_dig, [])
        return sorted(
            {
                st.action_key
                for st in candidates
                if st.verifier_version == v_ver and is_supported_replay_config(st.execution_config)
            }
        )

    def _diagnose_miss(
        self,
        pre_sha: str,
        prefix_dig: str,
        pre_dec_dig: str,
        v_ver: str,
        proposed_action: str,
    ) -> str:
        if pre_dec_dig not in self._seen_decision_states:
            if pre_sha not in self._seen_structural_shas:
                return "divergent_pre_theory_state"
            if (pre_sha, prefix_dig) not in self._seen_prefixes:
                return "divergent_evidence_prefix"
            return "divergent_decision_state"
        if (pre_dec_dig, v_ver) not in self._seen_state_verifiers:
            return "verifier_version_mismatch"
        same_action = [
            st
            for st in self._by_decision_state.get(pre_dec_dig, [])
            if st.action_key == str(proposed_action) and st.verifier_version == v_ver
        ]
        if same_action:
            return "divergent_execution_config"
        return "unrecorded_counterfactual_action"

    @staticmethod
    def _is_standard_default_v3_config(cfg: dict[str, Any], v_ver: str) -> bool:
        """Check whether `cfg` uses standard unmodified `DialecticalRevisionEngine()` v3 defaults."""
        if not is_complete_v3_replay_config(cfg):
            return False
        return (
            cfg.get("verifier_version") == v_ver
            and cfg.get("arm") == "FullHegel"
            and cfg.get("use_blanket") is True
            and abs(float(cfg.get("lambda_mdl", -1.0)) - DEFAULT_LAMBDA_MDL) < 1e-12
            and abs(float(cfg.get("mu_cost", -1.0)) - DEFAULT_MU_COST) < 1e-12
            and abs(float(cfg.get("tie_margin", -1.0)) - DEFAULT_TIE_MARGIN) < 1e-12
            and cfg.get("has_external_proposer") is False
            and cfg.get("extra_config") == {}
        )

    def _resolve_hit(
        self,
        *,
        pre_dec_dig: str,
        proposed_action: str,
        v_ver: str,
        patch_spec: dict[str, Any] | None,
        execution_config: Any,
    ) -> tuple[RevisionTrajectoryStep | None, str, str, str, bool, str]:
        """Resolve `(hit, action_digest, config_digest, k_new, config_supported, unsupported_reason)`."""
        if execution_config is not None:
            norm_cfg = normalize_replay_execution_config(
                execution_config,
                default_verifier_version=v_ver,
            )
            allowed = norm_cfg["allowed_actions"]
            act_dig = compute_action_spec_digest(proposed_action, patch_spec=patch_spec, allowed_actions=allowed)
            cfg_dig = compute_replay_config_digest(execution_config=norm_cfg)
            k_new = compute_transition_lookup_key(pre_dec_dig, act_dig, cfg_dig)
            if not norm_cfg["config_supported_for_exact_replay"]:
                return (
                    None,
                    act_dig,
                    cfg_dig,
                    k_new,
                    False,
                    str(norm_cfg.get("unsupported_config_reason") or "unsupported_exact_replay_config"),
                )
            return self._index.get(k_new), act_dig, cfg_dig, k_new, True, ""

        # Default lookup (`execution_config=None`): ONLY matches standard default v3 `FullHegel` configs
        # (`lambda_mdl=0.03, mu_cost=0.005, tie_margin=0.045, extra_config={}, use_blanket=True`).
        # NEVER matches non-default hyperparameters (`C2`) and NEVER promotes legacy pre-v3 records!
        all_at_state = [
            st
            for st in self._by_decision_state.get(pre_dec_dig, [])
            if st.action_key == str(proposed_action)
            and st.verifier_version == v_ver
            and st.patch_spec == patch_spec
        ]
        valid_default_candidates = [
            st
            for st in all_at_state
            if self._is_standard_default_v3_config(st.execution_config, v_ver)
        ]
        if valid_default_candidates:
            single_act_matches = [
                st
                for st in valid_default_candidates
                if list(st.execution_config.get("allowed_actions") or []) == [str(proposed_action)]
            ]
            chosen = single_act_matches[0] if single_act_matches else valid_default_candidates[0]
            return chosen, chosen.action_digest, chosen.config_digest, chosen.transition_key_sha256, True, ""

        # If a record exists at this `(state, action)` ONLY with legacy/incomplete or unsupported config, fail closed!
        unsupported_at_state = [
            st for st in all_at_state if not is_supported_replay_config(st.execution_config)
        ]
        default_cfg = build_single_action_replay_config(proposed_action, verifier_version=v_ver)
        act_dig = compute_action_spec_digest(
            proposed_action,
            patch_spec=patch_spec,
            allowed_actions=default_cfg["allowed_actions"],
        )
        cfg_dig = compute_replay_config_digest(execution_config=default_cfg)
        k_new = compute_transition_lookup_key(pre_dec_dig, act_dig, cfg_dig)
        if unsupported_at_state:
            reason = str(
                unsupported_at_state[0].execution_config.get("unsupported_config_reason")
                or "legacy_incomplete_or_unsupported_stored_config"
            )
            return None, act_dig, cfg_dig, k_new, False, reason
        return None, act_dig, cfg_dig, k_new, True, ""

    @staticmethod
    def _verify_and_stage_snapshot_restore(
        prior_theory: GlobalTheoryState,
        incoming_obs: WorldObservation,
        hit: RevisionTrajectoryStep,
        deserialized_report: M11StepReport | None,
    ) -> GlobalTheoryState:
        """Verify record & snapshot digests, stage restore in a temporary clone, and check post-state invariants."""
        hit.verify_record_integrity()
        assert hit.post_theory_snapshot is not None

        # Note: `prior_theory.clone()` shares `prior_theory.verification_receipts`, so every real
        # `explain_obligation` re-verification call below is durably recorded in `prior_theory.verification_receipts`
        # even if a subsequent check raises `ReplayIntegrityError` and rolls back the candidate state (`C3`)!
        tmp_state = prior_theory.clone()
        try:
            tmp_state.restore(hit.post_theory_snapshot)
            tmp_state.validate_graph_integrity()
        except Exception as exc:
            raise ReplayIntegrityError(f"invalid_snapshot_integrity: restore/graph validation failed: {exc}") from exc

        if tmp_state.theory_sha256() != hit.post_theory_sha256:
            raise ReplayIntegrityError(
                f"invalid_snapshot_integrity: restored theory_sha256 ({tmp_state.theory_sha256()}) "
                f"!= advertised post_theory_sha256 ({hit.post_theory_sha256})"
            )

        restored_dec_dig = compute_decision_state_digest(tmp_state)
        if restored_dec_dig != hit.post_decision_state_digest:
            raise ReplayIntegrityError(
                f"invalid_snapshot_integrity: restored decision_state_digest ({restored_dec_dig}) "
                f"!= advertised post_decision_state_digest ({hit.post_decision_state_digest})"
            )

        # Enforce M11 non-negotiable historical retention invariant on every previously validated obligation!
        for eid, prior_obl in prior_theory.obligations.items():
            if prior_obl.ever_validated:
                post_obl = tmp_state.obligations.get(eid)
                if post_obl is None or not post_obl.ever_validated:
                    raise ReplayIntegrityError(
                        f"invalid_snapshot_integrity: ever_validated obligation {eid!r} lost validation flag on restore"
                    )
                recheck = tmp_state.explain_obligation(prior_obl.observation, update_ledger=False)
                if (
                    recheck.execution_status != "VALID_IN_SCOPE"
                    or not math.isfinite(recheck.residual_rmse)
                    or recheck.residual_rmse > prior_obl.observation.tolerance + 1e-12
                ):
                    raise ReplayIntegrityError(
                        f"invalid_snapshot_integrity: historical retention violated on {eid!r} "
                        f"(status={recheck.execution_status}, rmse={recheck.residual_rmse} > {prior_obl.observation.tolerance})"
                    )

        # Enforce prediction RMSE parity on `incoming_obs` against `hit.step_report`!
        if deserialized_report is not None and math.isfinite(deserialized_report.final_rmse):
            obs_recheck = tmp_state.explain_obligation(incoming_obs, update_ledger=False)
            if (
                not math.isfinite(obs_recheck.residual_rmse)
                or abs(obs_recheck.residual_rmse - deserialized_report.final_rmse) > 1e-8
            ):
                raise ReplayIntegrityError(
                    f"invalid_snapshot_integrity: restored incoming_obs RMSE ({obs_recheck.residual_rmse}) "
                    f"!= step_report.final_rmse ({deserialized_report.final_rmse})"
                )

        return tmp_state

    def replay_step(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        proposed_action: str,
        *,
        patch_spec: dict[str, Any] | None = None,
        execution_config: dict[str, Any] | DialecticalRevisionEngine | None = None,
        fallback_execute_fn: FallbackCounterfactualFn | None = None,
        verifier_version: str | None = None,
        mutate_theory: bool = True,
        strict_integrity_errors: bool = True,
    ) -> ReplayOutcome:
        """Replay `(theory, obs, proposed_action)` strictly on v3 `K_new` with `C3` receipt-delta cost accounting."""
        t0 = time.perf_counter()
        ev_start = len(theory.verification_receipts.events)
        v_ver = self.verifier_version if verifier_version is None else str(verifier_version)
        pre_sha = compute_theory_semantic_digest(theory)
        prefix_dig = compute_evidence_prefix_digest(theory, obs)
        pre_dec_dig = compute_decision_state_digest(theory, obs)

        hit, act_dig, cfg_dig, k_new, cfg_supported, unsupported_reason = self._resolve_hit(
            pre_dec_dig=pre_dec_dig,
            proposed_action=str(proposed_action),
            v_ver=v_ver,
            patch_spec=patch_spec,
            execution_config=execution_config,
        )

        # `C2` fail-closed gate: unidentifiable callbacks, invalid `extra_config`, or legacy pre-v3 config
        if not cfg_supported or (hit is not None and not is_supported_replay_config(hit.execution_config)):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            actual_cost = _compute_receipt_delta_cost(theory.verification_receipts, ev_start, elapsed_ms)
            reason_out = unsupported_reason or str(
                hit.execution_config.get("unsupported_config_reason")  # type: ignore[union-attr]
                or "legacy_incomplete_or_unsupported_replay_config"
            )
            return ReplayOutcome(
                source="unsupported_exact_replay_config",
                executed=False,
                proposed_action=proposed_action,
                pre_theory_sha256=pre_sha,
                pre_decision_state_digest=pre_dec_dig,
                evidence_prefix_digest=prefix_dig,
                action_digest=act_dig,
                config_digest=cfg_dig,
                transition_key_sha256=k_new,
                verifier_version=v_ver,
                post_theory_sha256=None,
                post_decision_state_digest=None,
                transition_record_digest=hit.transition_record_digest if hit is not None else None,
                step_report=None,
                verifier_calls_charged=int(actual_cost["explain_obligation_calls"]),
                actual_replay_cost=actual_cost,
                replayed_historical_cost=None,
                elapsed_ms=elapsed_ms,
                reason=reason_out,
            )

        if hit is not None:
            rep = _deserialize_step_report(hit.step_report) if hit.step_report else None

            # Case A: Snapshot absent (`store_post_snapshots=False`) -> `recorded_result_only` (`executed=False`)!
            if hit.post_theory_snapshot is None:
                try:
                    hit.verify_record_integrity()
                except ReplayIntegrityError as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    actual_cost = _compute_receipt_delta_cost(theory.verification_receipts, ev_start, elapsed_ms)
                    exc.actual_replay_cost = actual_cost
                    exc.verifier_calls_charged = int(actual_cost["explain_obligation_calls"])
                    if strict_integrity_errors:
                        raise
                    return ReplayOutcome(
                        source="invalid_snapshot_integrity",
                        executed=False,
                        proposed_action=proposed_action,
                        pre_theory_sha256=pre_sha,
                        pre_decision_state_digest=pre_dec_dig,
                        evidence_prefix_digest=prefix_dig,
                        action_digest=act_dig,
                        config_digest=cfg_dig,
                        transition_key_sha256=k_new,
                        verifier_version=v_ver,
                        post_theory_sha256=None,
                        post_decision_state_digest=None,
                        transition_record_digest=hit.transition_record_digest,
                        step_report=None,
                        verifier_calls_charged=int(actual_cost["explain_obligation_calls"]),
                        actual_replay_cost=actual_cost,
                        replayed_historical_cost=None,
                        elapsed_ms=elapsed_ms,
                        reason=str(exc),
                    )

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                actual_cost = _compute_receipt_delta_cost(theory.verification_receipts, ev_start, elapsed_ms)
                return ReplayOutcome(
                    source="recorded_result_only",
                    executed=False,
                    proposed_action=proposed_action,
                    pre_theory_sha256=pre_sha,
                    pre_decision_state_digest=pre_dec_dig,
                    evidence_prefix_digest=prefix_dig,
                    action_digest=act_dig,
                    config_digest=cfg_dig,
                    transition_key_sha256=k_new,
                    verifier_version=v_ver,
                    post_theory_sha256=hit.post_theory_sha256,
                    post_decision_state_digest=hit.post_decision_state_digest,
                    transition_record_digest=hit.transition_record_digest,
                    step_report=rep,
                    verifier_calls_charged=int(actual_cost["explain_obligation_calls"]),
                    actual_replay_cost=actual_cost,
                    replayed_historical_cost=deepcopy(hit.historical_cost),
                    elapsed_ms=elapsed_ms,
                    reason="snapshot_missing_recorded_metrics_only",
                )

            # Case B: Snapshot present -> verify digests & invariants in `tmp_state`, then commit atomically!
            try:
                self._verify_and_stage_snapshot_restore(theory, obs, hit, rep)
            except ReplayIntegrityError as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                actual_cost = _compute_receipt_delta_cost(theory.verification_receipts, ev_start, elapsed_ms)
                exc.actual_replay_cost = actual_cost
                exc.verifier_calls_charged = int(actual_cost["explain_obligation_calls"])
                if strict_integrity_errors:
                    raise
                return ReplayOutcome(
                    source="invalid_snapshot_integrity",
                    executed=False,
                    proposed_action=proposed_action,
                    pre_theory_sha256=pre_sha,
                    pre_decision_state_digest=pre_dec_dig,
                    evidence_prefix_digest=prefix_dig,
                    action_digest=act_dig,
                    config_digest=cfg_dig,
                    transition_key_sha256=k_new,
                    verifier_version=v_ver,
                    post_theory_sha256=None,
                    post_decision_state_digest=None,
                    transition_record_digest=hit.transition_record_digest,
                    step_report=None,
                    verifier_calls_charged=int(actual_cost["explain_obligation_calls"]),
                    actual_replay_cost=actual_cost,
                    replayed_historical_cost=None,
                    elapsed_ms=elapsed_ms,
                    reason=str(exc),
                )

            if mutate_theory:
                theory.restore(hit.post_theory_snapshot)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            actual_cost = _compute_receipt_delta_cost(theory.verification_receipts, ev_start, elapsed_ms)
            return ReplayOutcome(
                source="verified_exact_transition",
                executed=True,
                proposed_action=proposed_action,
                pre_theory_sha256=pre_sha,
                pre_decision_state_digest=pre_dec_dig,
                evidence_prefix_digest=prefix_dig,
                action_digest=act_dig,
                config_digest=cfg_dig,
                transition_key_sha256=k_new,
                verifier_version=v_ver,
                post_theory_sha256=hit.post_theory_sha256,
                post_decision_state_digest=hit.post_decision_state_digest,
                transition_record_digest=hit.transition_record_digest,
                step_report=rep,
                verifier_calls_charged=int(actual_cost["explain_obligation_calls"]),
                actual_replay_cost=actual_cost,
                replayed_historical_cost=deepcopy(hit.historical_cost),
                elapsed_ms=elapsed_ms,
                reason="verified_decision_state_action_config_snapshot_match",
            )

        miss_reason = self._diagnose_miss(pre_sha, prefix_dig, pre_dec_dig, v_ver, proposed_action)
        if fallback_execute_fn is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            actual_cost = _compute_receipt_delta_cost(theory.verification_receipts, ev_start, elapsed_ms)
            return ReplayOutcome(
                source="unknown_unrecorded",
                executed=False,
                proposed_action=proposed_action,
                pre_theory_sha256=pre_sha,
                pre_decision_state_digest=pre_dec_dig,
                evidence_prefix_digest=prefix_dig,
                action_digest=act_dig,
                config_digest=cfg_dig,
                transition_key_sha256=k_new,
                verifier_version=v_ver,
                post_theory_sha256=None,
                post_decision_state_digest=None,
                transition_record_digest=None,
                step_report=None,
                verifier_calls_charged=int(actual_cost["explain_obligation_calls"]),
                actual_replay_cost=actual_cost,
                replayed_historical_cost=None,
                elapsed_ms=elapsed_ms,
                reason=miss_reason,
            )

        work_theory = theory if mutate_theory else theory.clone()
        live_rep = fallback_execute_fn(work_theory, obs, proposed_action)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        actual_cost = _compute_receipt_delta_cost(theory.verification_receipts, ev_start, elapsed_ms)
        return ReplayOutcome(
            source="true_counterfactual_exec",
            executed=True,
            proposed_action=proposed_action,
            pre_theory_sha256=pre_sha,
            pre_decision_state_digest=pre_dec_dig,
            evidence_prefix_digest=prefix_dig,
            action_digest=act_dig,
            config_digest=cfg_dig,
            transition_key_sha256=k_new,
            verifier_version=v_ver,
            post_theory_sha256=work_theory.theory_sha256(),
            post_decision_state_digest=compute_decision_state_digest(work_theory),
            transition_record_digest=None,
            step_report=live_rep,
            verifier_calls_charged=int(actual_cost["explain_obligation_calls"]),
            actual_replay_cost=actual_cost,
            replayed_historical_cost=None,
            elapsed_ms=elapsed_ms,
            reason=f"fallback_executed_after:{miss_reason}",
        )


# ============================================================================
# 3. Single-Action Counterfactual Executor & Branching Dataset Builder
# ============================================================================


def configure_single_action_engine(
    engine: DialecticalRevisionEngine,
    proposed_action: str,
) -> DialecticalRevisionEngine:
    """Restrict `engine` strictly to `proposed_action` (marking `_m12_local_expressions_disabled` when != `Specialize`)."""
    act = str(proposed_action)
    engine.allowed_actions = frozenset({act})
    if act != "Specialize":
        engine._m12_local_expressions_disabled = True  # type: ignore[attr-defined]
        engine._propose_local_expressions = lambda *args, **kwargs: []  # type: ignore[method-assign]
    else:
        engine._m12_local_expressions_disabled = False  # type: ignore[attr-defined]
    return engine


def execute_single_action_counterfactual(
    theory: GlobalTheoryState,
    obs: WorldObservation,
    proposed_action: str,
    *,
    engine_factory: Callable[[], DialecticalRevisionEngine] | None = None,
) -> M11StepReport:
    """Execute a genuine single-action counterfactual step restricted to `proposed_action`."""
    eng = engine_factory() if engine_factory is not None else DialecticalRevisionEngine(arm="FullHegel")
    configure_single_action_engine(eng, proposed_action)
    return eng.hegel_step(theory, obs)


def generate_branching_replay_dataset(
    worlds: list[Any],
    engine_factory: Callable[[], DialecticalRevisionEngine] | None = None,
    *,
    branch_actions: tuple[str, ...] = (
        "LocalRefit",
        "Specialize",
        "Generalize",
        "Reground",
        "Unify",
        "Collapse",
    ),
    max_branch_snapshots_per_world: int = 4,
    jsonl_path: str | Path | None = None,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
) -> tuple[list[RevisionTrajectoryStep], ExactCounterfactualReplayKernel]:
    """Roll out `worlds` and enumerate distinct legal counterfactual actions at contradiction snapshots."""
    factory = engine_factory or (lambda: DialecticalRevisionEngine(arm="FullHegel"))
    recorder = TrajectoryRecorder(jsonl_path=jsonl_path, verifier_version=verifier_version, store_post_snapshots=True)

    for world in worlds:
        observations: list[WorldObservation] = (
            list(world.observations) if hasattr(world, "observations") else list(world)
        )
        theory = GlobalTheoryState()
        primary_engine = factory()
        branched_here = 0

        for obs in observations:
            pre_clone = theory.clone()
            primary_rep = recorder.run_step(primary_engine, theory, obs, is_counterfactual_branch=False)

            is_nontrivial_step = (not math.isfinite(primary_rep.initial_rmse)) or (
                primary_rep.initial_rmse > obs.tolerance
            )
            if is_nontrivial_step and branched_here < max_branch_snapshots_per_world:
                branched_here += 1
                for alt_act in branch_actions:
                    alt_theory = pre_clone.clone()
                    alt_engine = configure_single_action_engine(factory(), alt_act)
                    recorder.run_step(
                        alt_engine,
                        alt_theory,
                        obs,
                        action_key_override=alt_act,
                        is_counterfactual_branch=True,
                    )

    kernel = ExactCounterfactualReplayKernel(steps=recorder.steps, verifier_version=verifier_version)
    return recorder.steps, kernel


__all__ = [
    "BUILTIN_WORLD_ORACLE_ID",
    "DEFAULT_VERIFIER_VERSION",
    "REPLAY_CONFIG_SCHEMA_VERSION",
    "REPLAY_CONFIG_SCHEMA_VERSION_V4",
    "REPLAY_SCHEMA_VERSION",
    "ExactCounterfactualReplayKernel",
    "FallbackCounterfactualFn",
    "ReplayIntegrityError",
    "ReplayKeyConflictError",
    "ReplayOutcome",
    "RevisionTrajectoryStep",
    "TrajectoryRecorder",
    "build_single_action_replay_config",
    "compute_action_spec_digest",
    "compute_decision_state_digest",
    "compute_evidence_prefix_digest",
    "compute_replay_config_digest",
    "compute_snapshot_content_digest",
    "compute_theory_semantic_digest",
    "compute_transition_lookup_key",
    "compute_transition_record_digest",
    "configure_single_action_engine",
    "execute_single_action_counterfactual",
    "extract_engine_replay_config",
    "generate_branching_replay_dataset",
    "is_complete_v3_replay_config",
    "is_complete_v4_replay_config",
    "is_supported_replay_config",
    "normalize_replay_execution_config",
]
