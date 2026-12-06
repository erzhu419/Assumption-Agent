"""Zero-leakage isolated GPT/Codex `TheoryPatch` proposer bridge and M11.3A `D1-D6` Dev Suite.

Architectural & Anti-Leakage Guarantees (`G01–G08`):
  1. **Physical Filesystem Isolation**: Every external proposer invocation executes inside a fresh,
     empty temporary directory `/tmp/hegel_m11_3_sandbox_<run_id>_c<seq>_<nonce>/` containing ONLY:
       - `public_context.json` (prefix-only `WorldObservation` summary with `step_index <= t`, active
         theory summary, `ConflictDiagnosis`, `RevisionBlanketResult`, and `base_theory_sha256`),
       - `patch_schema.json` (strict JSON Schema with `additionalProperties: false`),
       - `instructions.txt` (read-only scientific proposer system prompt).
     ZERO repository paths, ZERO benchmark generator files, ZERO `oracle_audit_metadata`, ZERO
     `heldout_probes`, ZERO future observations (`step_index > t`), and ZERO `noise_std_hint` ever
     enter the sandbox or subprocess environment.
  2. **Hardened Subprocess Execution + 1 Bounded Retry**: Invokes
     `codex exec -C <sandbox_dir> --sandbox read-only` with all shell/file-write/web/MCP/plugin
     features disabled, scrubbed environment variables, dedicated process group (`start_new_session=True`),
     `os.killpg(..., SIGKILL)` timeout cleanup, and configurable bounded retry (`max_retries=1`) on
     transient CLI/router/timeout errors while logging EVERY attempt into `attempt_count` and tokens.
  3. **Authoritative `cost_policy` Conservation**: Uses `hegel_machine.cognition.cost_policy`
     (`COST_POLICY_VERSION`, `score_single_call_usage`, `aggregate_call_usages`,
     `assert_hierarchical_ledger_conservation`) for bit-exact Call-UUID Scope-1 v1 & v2 conservation.
  4. **Explicit `D1-D6` M11.3A Dev Suite + `D2` Donor Controls**: Permanently disjoint from `M11.3B`
     prospective confirmation seeds (`excluded_from_confirmation=True`).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field, fields
import datetime as dt
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from typing import Any
import uuid

import numpy as np

from .checkpoint_storage import write_json_checkpoint, write_text_incrementally
from .cost_policy import (
    COST_POLICY_VERSION,
    aggregate_call_usages,
    assert_hierarchical_ledger_conservation,
    score_single_call_usage,
)
from .m11_benchmark_worlds import (
    REGIME_I_CONTROLLED_DEV,
    HiddenWorldEpisode,
    _confounded_posterior_z,
    _deterministic_box_muller_noise,
    _make_observation,
    _make_probe,
    assert_world_zero_leakage,
)
from .m11_contracts import (
    FORBIDDEN_OBSERVATION_KEYS,
    M11_ACTION_SPACE,
    EvaluationProbe,
    RevisionBlanketResult,
    TheoryPatch,
    VerificationReceiptStore,
    WorldObservation,
)
from .m11_os_isolation import BwrapCodexIsolationWrapper, _router_script
from .m11_revision_blanket import ConflictDiagnosis
from .m11_theory_state import GlobalTheoryState

_REPO_ROOT = Path(__file__).resolve().parents[3]

M11_3_DEV_ARMS: tuple[str, ...] = (
    "Live_FullHegel",
    "Live_WormholeDAG",
    "Live_IndependentSymbolic",
    "ZeroToken_FullHegel",
)

_SCRUBBED_ENV_PREFIXES: tuple[str, ...] = ("RUOLI_", "GPT5_")
_SCRUBBED_ENV_EXACT: frozenset[str] = frozenset(
    {
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "GIT_DIR",
        "GIT_WORK_TREE",
    }
)

_DISABLED_CODEX_FEATURES: tuple[str, ...] = (
    "code_mode",
    "code_mode_host",
    "shell_tool",
    "unified_exec",
    "apps",
    "browser_use",
    "computer_use",
    "skill_search",
    "view_image",
    "sleep_tool",
    "tool_suggest",
    "plugins",
    "remote_plugin",
)

_EXPECTED_SANDBOX_FILES: frozenset[str] = frozenset(
    {"public_context.json", "patch_schema.json", "instructions.txt"}
)

LEGACY_CONTEXT_POLICY_VERSION: str = "legacy_full_v1"
U5_BOUNDED_PREFIX_POLICY_VERSION: str = "u5_bounded_prefix_v1"
DEFAULT_PROPOSAL_CONTEXT_TOKEN_BUDGET: int = 15000
_SUPPORTED_CONTEXT_POLICY_VERSIONS: frozenset[str] = frozenset(
    {LEGACY_CONTEXT_POLICY_VERSION, U5_BOUNDED_PREFIX_POLICY_VERSION}
)

_U5_PUBLIC_CONTEXT_FRONT_KEYS: tuple[str, ...] = (
    "schema_version",
    "allowed_operations",
    "max_patches",
    "u4_direct_full_theory_allowed",
    "historical_prefix_summary",
)
_U5_PUBLIC_CONTEXT_MIDDLE_KEYS: tuple[str, ...] = (
    "historical_domain_summary",
    "historical_prefix_status",
    "allowed_expression_grammar",
    "generation_index",
    "active_concepts",
    "concept_lineage",
    "revisable_historical_domains",
    "u4_archived_living_tree_nodes",
    "active_theory_nodes",
    "active_wormholes",
    "wormhole_status_summary",
    "persistent_epistemic_debt",
    "epistemic_debt",
    "inspection_scope",
)
_U5_PUBLIC_CONTEXT_BACK_KEYS: tuple[str, ...] = (
    "routing_hints",
    "base_theory_sha256",
    "current_observation",
    "conflict_diagnosis",
    "revision_blanket",
    "context_selection_manifest",
)
_U5_KNOWN_CONTEXT_KEYS: frozenset[str] = frozenset(
    (*_U5_PUBLIC_CONTEXT_FRONT_KEYS, *_U5_PUBLIC_CONTEXT_MIDDLE_KEYS, *_U5_PUBLIC_CONTEXT_BACK_KEYS)
)


class _DefaultMode(str):
    """Distinguish the default value from an explicit mode="live"."""


_DEFAULT_MODE = _DefaultMode("live")


def resolve_m11_3_arm_spec(arm_label: str) -> dict[str, Any]:
    """Map an `M11.3` benchmark arm label to `(engine_arm, use_external_proposer, allowed_operations)`."""
    legacy_ops = tuple(op for op in M11_ACTION_SPACE if op not in {"AcquireObservation", "InventOperator"})
    if arm_label == "Live_FullHegel":
        return {"arm_label": arm_label, "engine_arm": "FullHegel", "use_external_proposer": True, "allowed_operations": legacy_ops}
    if arm_label == "Live_WormholeDAG":
        ops = ("NoChange", "LocalRefit", "Reuse", "Specialize", "Unify")
        return {"arm_label": arm_label, "engine_arm": "WormholeDAG", "use_external_proposer": True, "allowed_operations": ops}
    if arm_label == "Live_IndependentSymbolic":
        ops = ("NoChange", "LocalRefit", "Specialize")
        return {"arm_label": arm_label, "engine_arm": "EqualExprLocal", "use_external_proposer": True, "allowed_operations": ops}
    if arm_label == "ZeroToken_FullHegel":
        return {"arm_label": arm_label, "engine_arm": "FullHegel", "use_external_proposer": False, "allowed_operations": legacy_ops}
    raise ValueError(f"Unknown M11.3 arm label: {arm_label!r} (expected one of {M11_3_DEV_ARMS})")


def allowed_operations_for_engine_arm(arm: str, *, allow_concept_invention: bool = False) -> tuple[str, ...]:
    """Canonical allowed external `TheoryPatch` operations for each engine arm (legacy default excludes InventOperator)."""
    if arm == "EqualExprLocal":
        return ("NoChange", "LocalRefit", "Specialize")
    if arm == "GrowingTree":
        return ("NoChange", "LocalRefit", "Reuse", "Specialize")
    if arm == "WormholeDAG":
        return ("NoChange", "LocalRefit", "Reuse", "Specialize", "Unify")
    if arm == "FixedGraph":
        return ("NoChange", "LocalRefit", "AncestorReweight", "Reuse")
    if arm == "FlatArchive":
        return ("NoChange", "LocalRefit")
    excluded = {"AcquireObservation"} if allow_concept_invention else {"AcquireObservation", "InventOperator"}
    return tuple(op for op in M11_ACTION_SPACE if op not in excluded)


def compute_scope1_v2_cost_units(
    *,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
) -> float:
    """Compute float Scope-1 v2 cost units (`uncached_in + 0.10 * cached_in + 4.0 * out`)."""
    p_tok = max(0, int(prompt_tokens))
    c_tok = max(0, min(int(cached_tokens), p_tok))
    o_tok = max(0, int(completion_tokens))
    uncached_in = p_tok - c_tok
    return round(float(uncached_in + 0.10 * c_tok + 4.0 * o_tok), 4)


@dataclass
class ProposerCallReceipt:
    """Authoritative per-call receipt compatible with `cost_policy.aggregate_call_usages`."""

    call_seq: int
    call_uuid: str
    run_id: str
    arm: str
    evidence_id: str
    step_index: int
    domain: str
    base_theory_sha256: str
    sandbox_dir: str
    model: str
    reasoning_effort: str
    status: str
    attempt_count: int
    usage_unknown_attempt_count: int = 0
    prompt_tokens: int = 0
    uncached_prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    proxy_v1_u_025c_1o: int = 0
    proxy_v2_u_010c_4o: int = 0
    scope1_v2_cost_units: float = 0.0
    wall_ms: float = 0.0
    raw_patches_returned: int = 0
    valid_patches_parsed: int = 0
    rejected_patches_count: int = 0
    scientific_rationale: str = ""
    proposed_patches: tuple[dict[str, Any], ...] = ()
    bwrap_kernel_isolated: bool = False
    error_message: str = ""
    request_sha256: str = ""
    started_at_utc: str = ""
    ended_at_utc: str = ""
    usage_known: bool = False
    attempt_receipts: list[dict[str, Any]] = field(default_factory=list)
    observation_digest: str = ""
    mode: str = ""
    context_policy_version: str = LEGACY_CONTEXT_POLICY_VERSION
    context_selection_manifest: dict[str, Any] | None = None

    @property
    def request_cache_key(self) -> tuple[str, ...]:
        base = (self.request_sha256, self.model, self.reasoning_effort, self.arm, self.mode, self.run_id)
        if self.context_policy_version != LEGACY_CONTEXT_POLICY_VERSION:
            return (*base, self.context_policy_version)
        return base

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "cost_policy_version": COST_POLICY_VERSION,
            "call_count": 1,
            "call_seq": self.call_seq,
            "call_uuid": self.call_uuid,
            "run_id": self.run_id,
            "arm": self.arm,
            "evidence_id": self.evidence_id,
            "step_index": self.step_index,
            "domain": self.domain,
            "base_theory_sha256": self.base_theory_sha256,
            "sandbox_dir": self.sandbox_dir,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "status": self.status,
            "attempt_count": self.attempt_count,
            "usage_unknown_attempt_count": self.usage_unknown_attempt_count,
            "usage_known": self.usage_known,
            "attempt_receipts": deepcopy(self.attempt_receipts),
            "observation_digest": self.observation_digest,
            "mode": self.mode,
            "prompt_tokens": self.prompt_tokens,
            "uncached_prompt_tokens": self.uncached_prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "proxy_v1_u_025c_1o": self.proxy_v1_u_025c_1o,
            "proxy_v2_u_010c_4o": self.proxy_v2_u_010c_4o,
            "scope1_v2_cost_units": self.scope1_v2_cost_units,
            "wall_ms": round(self.wall_ms, 2),
            "raw_patches_returned": self.raw_patches_returned,
            "valid_patches_parsed": self.valid_patches_parsed,
            "rejected_patches_count": self.rejected_patches_count,
            "scientific_rationale": self.scientific_rationale,
            "proposed_patches": [dict(p) for p in self.proposed_patches],
            "bwrap_kernel_isolated": bool(self.bwrap_kernel_isolated),
            "error_message": self.error_message,
            "request_sha256": self.request_sha256,
            "started_at_utc": self.started_at_utc,
            "ended_at_utc": self.ended_at_utc,
        }
        if self.context_policy_version != LEGACY_CONTEXT_POLICY_VERSION:
            out["context_policy_version"] = self.context_policy_version
        if self.context_selection_manifest is not None:
            out["context_selection_manifest"] = deepcopy(self.context_selection_manifest)
        return out


class InfraExecutionPausedError(RuntimeError):
    """A paid proposal attempt interrupted the scientific transaction."""

    def __init__(self, reason: str, receipt: ProposerCallReceipt, attempt: dict[str, Any] | None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.receipt = receipt
        self.call_uuid = receipt.call_uuid
        self.attempt_uuid = attempt["attempt_uuid"] if attempt else None
        self.known_usage = deepcopy(attempt["known_usage"]) if attempt else None
        self.raw_event_path = attempt.get("raw_event_path") if attempt else None


@dataclass
class _CliAttemptOutput:
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    response: str | None = None
    timed_out: bool = False
    response_read_error: str = ""
    bwrap_kernel_isolated: bool = False


def _matches_output_schema(value: Any, schema: dict[str, Any]) -> bool:
    """Check the schema keywords emitted by build_patch_output_json_schema."""
    kind = {
        dict: "object", list: "array", str: "string", type(None): "null",
        int: "number", float: "number",
    }.get(type(value))
    allowed = schema["type"]
    if kind not in ([allowed] if isinstance(allowed, str) else allowed):
        return False
    if kind == "object":
        properties = schema["properties"]
        return value.keys() == properties.keys() and all(
            _matches_output_schema(item, properties[name]) for name, item in value.items()
        )
    if kind == "array":
        return all(_matches_output_schema(item, schema["items"]) for item in value)
    if kind == "number" and isinstance(value, float) and not math.isfinite(value):
        return False
    return "enum" not in schema or value in schema["enum"]


def build_patch_output_json_schema(
    allowed_operations: tuple[str, ...] | list[str],
    *,
    allow_concept_invention: bool = False,
    generation_context: bool = False,
) -> dict[str, Any]:
    """Build strict OpenAI/Codex structured-output JSON Schema (`additionalProperties: false` everywhere).

    `generation_context=True` (Stage U3, opt-in) adds the required-nullable `compound_group_id` field for atomic
    define+call patch groups; the default keeps every legacy schema byte-identical.
    """
    schema = _build_patch_output_json_schema_base(allowed_operations, allow_concept_invention=allow_concept_invention)
    if generation_context:
        item = schema["properties"]["patches"]["items"]
        item["properties"]["compound_group_id"] = {
            "type": ["string", "null"],
            "description": (
                "null for an ordinary independent candidate. Patches sharing the same non-empty id are compiled by the "
                "host atomically as ONE candidate transaction (e.g. define a concept and call it in the same theory)."
            ),
        }
        item["required"] = [*item["required"], "compound_group_id"]
    return schema


def _build_patch_output_json_schema_base(
    allowed_operations: tuple[str, ...] | list[str],
    *,
    allow_concept_invention: bool = False,
) -> dict[str, Any]:
    valid_space = (
        {*M11_ACTION_SPACE, "InventOperator"}
        if allow_concept_invention
        else {op for op in M11_ACTION_SPACE if op != "InventOperator"}
    )
    ops = list(dict.fromkeys(op for op in allowed_operations if op in valid_space and op != "AcquireObservation"))
    if not ops:
        ops = ["NoChange"]

    guard_clause_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["field", "op", "value"],
        "properties": {
            "field": {"type": "string"},
            "op": {"type": "string", "enum": ["<", "<=", ">", ">=", "=="]},
            "value": {"type": "number"},
        },
    }
    param_bound_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["param", "low", "high"],
        "properties": {
            "param": {"type": "string"},
            "low": {"type": ["number", "null"]},
            "high": {"type": ["number", "null"]},
        },
    }

    req_fields = [
        "operation",
        "target_node_ids",
        "domain",
        "proposed_expression",
        "linear_parameters",
        "nonlinear_parameters",
        "parameter_constraints",
        "basis_terms",
        "proposed_guard",
        "requested_dependencies",
        "feature_role_map",
        "claim",
        "falsifiable_predictions",
    ]
    props: dict[str, Any] = {
        "operation": {"type": "string", "enum": ops},
        "target_node_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Existing active TheoryNode IDs from active_theory_nodes targeted by this operation "
                "([] ONLY for brand-new domain Specialize or fresh InventOperator; NEVER put feature/variable names here)."
            ),
        },
        "domain": {"type": "string"},
        "proposed_expression": {"type": ["string", "null"]},
        "linear_parameters": {"type": "array", "items": {"type": "string"}},
        "nonlinear_parameters": {"type": "array", "items": {"type": "string"}},
        "parameter_constraints": {
            "type": "array",
            "items": param_bound_schema,
        },
        "basis_terms": {"type": "array", "items": {"type": "string"}},
        "proposed_guard": {
            "type": ["array", "null"],
            "items": guard_clause_schema,
        },
        "requested_dependencies": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Node IDs of OTHER existing active TheoryNodes composed by this patch. "
                "ALWAYS set to [] (empty array) unless explicitly referencing an active node_id; "
                "NEVER put observed feature/column names (like u_0, x_0, q_1) here!"
            ),
        },
        "feature_role_map": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["role", "feature"],
                "properties": {
                    "role": {"type": "string"},
                    "feature": {"type": "string"},
                },
            },
            "description": (
                "Optional abstract variable-alias bindings ONLY when proposed_expression uses abstract "
                "Python identifier aliases not in feature_names. ALWAYS set to [] (empty array) whenever "
                "proposed_expression directly uses observed feature_names!"
            ),
        },
        "claim": {"type": "string"},
        "falsifiable_predictions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["regime", "expected_behavior"],
                "properties": {
                    "regime": {"type": "string"},
                    "expected_behavior": {"type": "string"},
                },
            },
        },
    }

    if allow_concept_invention:
        req_fields.append("concept_spec")
        props["concept_spec"] = {
            "type": ["object", "null"],
            "additionalProperties": False,
            "required": [
                "concept_id",
                "input_roles",
                "output_role",
                "body_ir",
                "parameter_names",
                "parameter_constraints",
                "dependency_concept_versions",
                "applicability_guard",
            ],
            "properties": {
                "concept_id": {
                    "type": "string",
                    "description": (
                        "Identifier for a new or revised reusable scientific concept (e.g. 'c_op_0', 'c_op_1', "
                        "'c_coupled'; must NOT collide with Python builtins or sin/cos/exp/log/log1p/sqrt/tanh/abs)."
                    ),
                },
                "input_roles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered canonical input roles of the concept, e.g. ['__a0'] or ['__a0', '__a1'].",
                },
                "output_role": {"type": "string"},
                "body_ir": {
                    "type": "string",
                    "description": (
                        "Typed symbolic expression over input_roles, parameter_names, base math functions, "
                        "and active concept calls (for 2nd-order concepts C_2(C_1(__a0), __a1))."
                    ),
                },
                "parameter_names": {"type": "array", "items": {"type": "string"}},
                "parameter_constraints": {"type": "array", "items": param_bound_schema},
                "dependency_concept_versions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["concept_id", "version"],
                        "properties": {
                            "concept_id": {"type": "string"},
                            "version": {"type": "number"},
                        },
                    },
                },
                "applicability_guard": {
                    "type": ["array", "null"],
                    "items": guard_clause_schema,
                },
            },
        }

    patch_item_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": req_fields,
        "properties": props,
    }

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["scientific_rationale", "patches"],
        "properties": {
            "scientific_rationale": {"type": "string"},
            "patches": {
                "type": "array",
                "items": patch_item_schema,
            },
        },
    }


def _prefix_filtered_theory(theory: GlobalTheoryState, step_index: int) -> GlobalTheoryState:
    """Project the restored theory onto the public step without modifying the live graph."""
    prefix = copy(theory)
    prefix.obligations = {
        eid: obl for eid, obl in theory.obligations.items() if obl.observation.step_index <= step_index
    }
    future_ids = {
        nid for nid, node in theory.nodes.items() if int(node.metadata.get("created_step", 0) or 0) > step_index
    }
    future_eids = theory.obligations.keys() - prefix.obligations.keys()
    prefix_max_gen = int(theory.generation_index)
    generations = {
        eid: int(gen)
        for eid, obl in theory.obligations.items()
        if (gen := obl.observation.observable_context.get("generation_index")) is not None
    }
    if generations:
        prefix_max_gen = max((generations.get(eid, 0) for eid in prefix.obligations), default=0)
        if future_eids:
            prefix.generation_index = prefix_max_gen
    for nid, node in theory.nodes.items():
        if node.layer_role != "concept" or nid in future_ids:
            continue
        contract = node.metadata.get("concept_contract") or {}
        meta = contract.get("metadata") or {}
        sources = set(contract.get("source_evidence_ids") or ())
        introduction = max(
            int(source.get(field, 0) or 0)
            for source in (contract, meta, node.metadata)
            for field in ("introduced_generation", "origin_generation")
        )
        if (
            int(meta.get("created_step", 0) or 0) > step_index
            or introduction > prefix_max_gen
            or (future_eids and not sources.issubset(prefix.obligations))
        ):
            future_ids.add(nid)
    if not future_ids:
        return prefix

    prefix.nodes = {}
    for nid, node in theory.nodes.items():
        if nid in future_ids:
            continue
        visible = copy(node)
        visible.wormhole_peer_ids = [peer for peer in node.wormhole_peer_ids if peer not in future_ids]
        visible.child_node_ids = [child for child in node.child_node_ids if child not in future_ids]
        visible.parent_node_ids = [parent for parent in node.parent_node_ids if parent not in future_ids]
        if node.limiting_case_of in future_ids:
            visible.limiting_case_of = None
        deps = node.metadata.get("dependency_node_ids")
        if deps and future_ids.intersection(deps):
            visible.metadata = {**node.metadata, "dependency_node_ids": [d for d in deps if d not in future_ids]}
        prefix.nodes[nid] = visible

    prefix.wormholes = {
        wid: wh for wid, wh in theory.wormholes.items()
        if wh.source_node_id not in future_ids and wh.target_node_id not in future_ids
    }
    forest = prefix.forest = copy(theory.forest)
    hidden = future_ids | {f"mid_port:{nid}" for nid in future_ids}
    forest.horizontal_wormhole_edges = {}
    kept_ports, removed_ports = set(), set()
    for wid, edge in theory.forest.horizontal_wormhole_edges.items():
        endpoints = (edge["node_a_id"], edge["node_b_id"])
        if hidden.isdisjoint(endpoints):
            forest.horizontal_wormhole_edges[wid] = edge
            kept_ports.update(endpoints)
        else:
            removed_ports.update(endpoints)
    # Linking a non-mid visible node to its first peer also creates a synthetic port on the visible side.
    hidden.update(port for port in removed_ports - kept_ports if port.startswith("mid_port:"))
    forest.nodes = {nid: node for nid, node in forest.nodes.items() if nid not in hidden}
    forest.local_implication_edges = [
        e for e in forest.local_implication_edges if e["stronger_node_id"] not in hidden and e["weaker_node_id"] not in hidden
    ]
    forest.coarse_graining_edges = [
        e for e in forest.coarse_graining_edges if e["fine_node_id"] not in hidden and e["coarse_node_id"] not in hidden
    ]
    return prefix


def prefix_filtered_theory_sha256(theory: GlobalTheoryState, step_index: int) -> str:
    """Return the patch base published by the U4 bridge at this step."""
    return _prefix_filtered_theory(theory, step_index).theory_sha256()


def _sort_nested_json_dicts(value: Any) -> Any:
    """Recursively sort nested dictionary keys while preserving primitive values and list order."""
    if isinstance(value, dict):
        return {str(k): _sort_nested_json_dicts(value[k]) for k in sorted(value.keys(), key=str)}
    if isinstance(value, (list, tuple)):
        return [_sort_nested_json_dicts(item) for item in value]
    return value


def order_u5_public_context_keys(public_context: dict[str, Any]) -> dict[str, Any]:
    """Order `public_context` with static/append-only keys first, semi-dynamic middle, and volatile back."""
    extra_keys = sorted(
        (str(k) for k in public_context.keys() if str(k) not in _U5_KNOWN_CONTEXT_KEYS),
        key=str,
    )
    ordered_keys = [
        *(k for k in _U5_PUBLIC_CONTEXT_FRONT_KEYS if k in public_context),
        *(k for k in _U5_PUBLIC_CONTEXT_MIDDLE_KEYS if k in public_context),
        *extra_keys,
        *(k for k in _U5_PUBLIC_CONTEXT_BACK_KEYS if k in public_context),
    ]
    return {k: _sort_nested_json_dicts(public_context[k]) for k in ordered_keys}


def serialize_public_proposer_context(
    public_context: dict[str, Any],
    *,
    context_policy_version: str = LEGACY_CONTEXT_POLICY_VERSION,
    u4_empowered_context: bool = False,
) -> str:
    """Serialize `public_context` deterministically according to `context_policy_version`."""
    if context_policy_version == U5_BOUNDED_PREFIX_POLICY_VERSION:
        ordered = order_u5_public_context_keys(public_context)
        return json.dumps(ordered, separators=(",", ":"), sort_keys=False, ensure_ascii=False)
    if u4_empowered_context:
        return json.dumps(public_context, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return json.dumps(public_context, indent=2, sort_keys=True, ensure_ascii=False)


def _ast_structural_skeleton(expr_text: str, concept_sem_map: dict[str, str] | None = None) -> str:
    """Identifier-invariant AST skeleton (normalizes variable/parameter names sequentially)."""
    txt = str(expr_text or "").strip()
    if not txt:
        return ""
    try:
        tree = ast.parse(txt, mode="eval")
    except SyntaxError:
        return "raw_expr"
    c_map = concept_sem_map or {}
    var_slots: dict[str, str] = {}
    call_func_ids = {id(nd.func) for nd in ast.walk(tree) if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)}

    def _fmt(nd: ast.AST) -> str:
        if isinstance(nd, ast.Expression):
            return _fmt(nd.body)
        if isinstance(nd, ast.Constant):
            if isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
                val = float(nd.value)
                return "0" if val == 0.0 else ("1" if val == 1.0 else "C")
            return "K"
        if isinstance(nd, ast.Name):
            if id(nd) in call_func_ids:
                return f"fn:{c_map.get(nd.id, nd.id)}"
            return var_slots.setdefault(nd.id, f"v{len(var_slots)}")
        if isinstance(nd, ast.UnaryOp):
            return f"{type(nd.op).__name__}({_fmt(nd.operand)})"
        if isinstance(nd, ast.BinOp):
            return f"{type(nd.op).__name__}({_fmt(nd.left)},{_fmt(nd.right)})"
        if isinstance(nd, ast.Call):
            fn_str = _fmt(nd.func) if isinstance(nd.func, ast.Name) else "call"
            return f"{fn_str}({','.join(_fmt(a) for a in nd.args)})"
        return type(nd).__name__

    return _fmt(tree)


def _infer_node_source_arity(nd: Any, dom_feat_counts: dict[str, int]) -> int:
    """Infer input feature arity of `nd` without relying on domain or node identifiers."""
    sym = (getattr(nd, "metadata", None) or {}).get("symbolic_mechanism")
    declared_params: set[str] = {"pi", "e"}
    texts: list[str] = []
    if isinstance(sym, dict) and sym.get("expression"):
        texts.append(str(sym["expression"]))
        declared_params.update(str(p) for p in (sym.get("linear_parameters") or ()))
        declared_params.update(str(p) for p in (sym.get("nonlinear_parameters") or ()))
        declared_params.update(str(p) for p in (sym.get("parameter_values") or {}).keys())
    else:
        texts.extend(str(t) for t in (getattr(nd, "basis_terms", None) or ()))
    used_vars: set[str] = set()
    for txt in texts:
        try:
            tree = ast.parse(txt.strip(), mode="eval")
        except SyntaxError:
            continue
        call_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and id(n) not in call_ids and n.id not in declared_params:
                used_vars.add(n.id)
    if used_vars:
        return len(used_vars)
    rmap = getattr(nd, "feature_role_map", None) or {}
    if rmap:
        return len(rmap)
    return int(dom_feat_counts.get(str(getattr(nd, "domain", "")), 0))


def _compact_symbolic_mechanism(sym_raw: Any, *, include_values: bool = True) -> dict[str, Any] | None:
    if not isinstance(sym_raw, dict):
        return None
    out: dict[str, Any] = {
        "expression": str(sym_raw.get("expression", "")),
        "linear_parameters": [str(p) for p in (sym_raw.get("linear_parameters") or ())],
        "nonlinear_parameters": [str(p) for p in (sym_raw.get("nonlinear_parameters") or ())],
    }
    raw_cons = sym_raw.get("parameter_constraints")
    if isinstance(raw_cons, dict) and raw_cons:
        out["parameter_constraints"] = {
            str(k): [None if v[0] is None else round(float(v[0]), 6), None if v[1] is None else round(float(v[1]), 6)]
            if isinstance(v, (list, tuple)) and len(v) == 2
            else deepcopy(v)
            for k, v in sorted(raw_cons.items(), key=lambda kv: str(kv[0]))
        }
    else:
        out["parameter_constraints"] = {}
    if include_values and isinstance(sym_raw.get("parameter_values"), dict):
        out["parameter_values"] = {
            str(k): round(float(v), 6) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None
            for k, v in sorted(sym_raw["parameter_values"].items(), key=lambda kv: str(kv[0]))
        }
    return out


def _summarize_theory_node_bounded(nd: Any, *, pinned: bool, ultra_compact: bool = False) -> dict[str, Any]:
    """Build node summary without duplicating `ConceptContract` bodies; trim verbose fields when requested."""
    dmaps = (getattr(nd, "metadata", None) or {}).get("domain_role_maps") or {}
    sym_raw = (getattr(nd, "metadata", None) or {}).get("symbolic_mechanism")
    sym_clean = _compact_symbolic_mechanism(sym_raw, include_values=not ultra_compact or pinned)
    if pinned or not ultra_compact:
        claim_txt = str(getattr(nd, "claim", "") or "")
        if not pinned and len(claim_txt) > 96:
            claim_txt = claim_txt[:96]
        weights_out = [round(float(w), 6) for w in (getattr(nd, "weights", None) or ())]
        if not pinned and sym_clean is not None:
            weights_out = []
        return {
            "node_id": str(nd.node_id),
            "domain": str(nd.domain),
            "layer_role": str(nd.layer_role),
            "claim": claim_txt,
            "basis_terms": list(getattr(nd, "basis_terms", None) or ()),
            "weights": weights_out,
            "scope_guard": deepcopy(list(getattr(nd, "scope_guard", None) or ())),
            "causal_parents": list(getattr(nd, "causal_parents", None) or ()),
            "feature_role_map": dict(getattr(nd, "feature_role_map", None) or {}),
            "domain_role_maps": deepcopy(dict(dmaps)),
            "symbolic_mechanism": sym_clean,
            "version": int(getattr(nd, "version", 1)),
            "mdl_bits": round(float(nd.mdl_bits()), 4) if hasattr(nd, "mdl_bits") else 0.0,
        }
    return {
        "node_id": str(nd.node_id),
        "domain": str(nd.domain),
        "layer_role": str(nd.layer_role),
        "basis_terms": list(getattr(nd, "basis_terms", None) or ()),
        "scope_guard": deepcopy(list(getattr(nd, "scope_guard", None) or ())),
        "feature_role_map": dict(getattr(nd, "feature_role_map", None) or {}),
        "domain_role_maps": deepcopy(dict(dmaps)),
        "symbolic_mechanism": sym_clean,
        "version": int(getattr(nd, "version", 1)),
    }


def _u5_batch_content(obs: WorldObservation) -> tuple[Any, ...]:
    return (
        int(obs.step_index), tuple(obs.feature_names), obs.x_rows, obs.y_values,
        float(obs.tolerance), bool(obs.is_interventional), obs.intervened_var or "",
    )


def _build_u5_bounded_proposer_context(
    *,
    public_state: Any,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    blanket: RevisionBlanketResult | None,
    allowed_operations: tuple[str, ...],
    max_patches: int,
    allow_concept_invention: bool,
    dialectical_context: bool,
    generation_context: bool,
    u4_empowered_context: bool,
    u4_direct_full_theory_allowed: bool | None,
    proposal_context_token_budget: int,
) -> dict[str, Any]:
    """Build token-budgeted, ID-invariant, static-prefix-ordered proposal context (`u5_bounded_prefix_v1`)."""
    if u4_empowered_context or isinstance(public_state, GlobalTheoryState):
        public_state = _prefix_filtered_theory(public_state, obs.step_index)

    base_sha = public_state.theory_sha256()
    raw_obligations = sorted(
        (public_state.obligations or {}).values(), key=lambda item: _u5_batch_content(item.observation),
    )
    prefix_obligations = []
    for obl in raw_obligations:
        if int(obl.observation.step_index) > int(obs.step_index):
            if u4_empowered_context:
                continue
            raise ValueError(
                f"Future leakage blocked: obligation {obl.observation.evidence_id} at step "
                f"{obl.observation.step_index} > {obs.step_index}"
            )
        prefix_obligations.append(obl)
    hist_obls = [obl for obl in prefix_obligations if obl.observation.evidence_id != obs.evidence_id]

    # Deduplicated active Concept Contracts (never duplicated inside node summaries).
    concept_map = public_state.active_concept_index() if hasattr(public_state, "active_concept_index") else {}
    dedup_concepts: dict[tuple[str, int], dict[str, Any]] = {}
    for cid, c_obj in sorted((concept_map or {}).items(), key=lambda kv: str(kv[0])):
        c_dict = c_obj.to_dict() if hasattr(c_obj, "to_dict") else dict(c_obj)
        ver = int(c_dict.get("version", 1))
        dedup_concepts[(str(cid), ver)] = {
            "concept_id": str(cid),
            "version": ver,
            "input_roles": list(c_dict.get("input_roles", ())),
            "output_role": str(c_dict.get("output_role", "y")),
            "body_ir": str(c_dict.get("body_ir", "")),
            "parameter_names": list(c_dict.get("parameter_names", ())),
            "parameter_values": {
                str(k): round(float(v), 6)
                for k, v in sorted((c_dict.get("parameter_values") or {}).items())
            },
            "dependency_concept_versions": {
                str(k): int(v)
                for k, v in sorted((c_dict.get("dependency_concept_versions") or {}).items())
            },
            "applicability_guard": list(c_dict.get("applicability_guard") or ()),
            "epistemic_status": str(c_dict.get("epistemic_status", "active")),
        }
    active_concepts_list = list(dedup_concepts.values())
    concept_ids = {c["concept_id"] for c in active_concepts_list}

    # Concept dependency depth & identifier-free semantic hashes for ID-invariant ranking.
    concept_deps = {c["concept_id"]: tuple(c["dependency_concept_versions"].keys()) for c in active_concepts_list}
    concept_depth: dict[str, int] = {}

    def _get_c_depth(cid: str, visiting: frozenset[str] = frozenset()) -> int:
        if cid in concept_depth:
            return concept_depth[cid]
        if cid in visiting or cid not in concept_deps:
            return 1
        d_val = 1 + max((_get_c_depth(dep, visiting | {cid}) for dep in concept_deps[cid]), default=0)
        concept_depth[cid] = d_val
        return d_val

    for cid in concept_deps:
        _get_c_depth(cid)
    concept_sem_map: dict[str, str] = {}
    for c_item in sorted(active_concepts_list, key=lambda c: concept_depth.get(c["concept_id"], 1)):
        c_skel = _ast_structural_skeleton(c_item["body_ir"], concept_sem_map)
        concept_sem_map[c_item["concept_id"]] = hashlib.sha256(
            f"{len(c_item['input_roles'])}:{c_skel}".encode("utf-8")
        ).hexdigest()[:16]

    # Per-domain strictly public prefix statistics (zero domain-name or hidden-data semantics).
    dom_support_rows: dict[str, int] = {}
    dom_explained_rows: dict[str, int] = {}
    dom_max_step: dict[str, int] = {}
    dom_min_step: dict[str, int] = {}
    dom_has_debt: dict[str, bool] = {}
    dom_feat_counts: dict[str, int] = {str(obs.domain): len(obs.feature_names)}
    dom_obs_tuples: dict[str, list[Any]] = {}
    dom_features = {str(obs.domain): tuple(obs.feature_names)}
    for obl in prefix_obligations:
        h_obs = obl.observation
        d_key = str(h_obs.domain)
        n_r = len(h_obs.x_rows)
        st_i = int(h_obs.step_index)
        dom_feat_counts.setdefault(d_key, len(h_obs.feature_names))
        dom_support_rows[d_key] = dom_support_rows.get(d_key, 0) + n_r
        if str(obl.epistemic_status) == "explained":
            dom_explained_rows[d_key] = dom_explained_rows.get(d_key, 0) + n_r
        if str(obl.epistemic_status) in {"unresolved", "refuted"} and h_obs.evidence_id != obs.evidence_id:
            dom_has_debt[d_key] = True
        dom_max_step[d_key] = max(dom_max_step.get(d_key, st_i), st_i)
        dom_min_step[d_key] = min(dom_min_step.get(d_key, st_i), st_i)
        dom_features.setdefault(d_key, tuple(h_obs.feature_names))
        dom_obs_tuples.setdefault(d_key, []).append(_u5_batch_content(h_obs))
    dom_min_step.setdefault(str(obs.domain), int(obs.step_index))
    dom_max_step.setdefault(str(obs.domain), int(obs.step_index))
    dom_values_digest: dict[str, str] = {
        d_key: hashlib.sha256(
            json.dumps(sorted(rows_list), separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]
        for d_key, rows_list in dom_obs_tuples.items()
    }

    # Partition eligible active non-concept nodes into pinned current-domain vs cross-domain donors.
    skip_concept_nodes = allow_concept_invention or bool(active_concepts_list)
    nodes_map = getattr(public_state, "nodes", None) or {}
    all_eligible_active_nodes = [
        nd for nd in nodes_map.values()
        if nd.epistemic_status == "active"
        and not (skip_concept_nodes and getattr(nd, "layer_role", "") == "concept")
    ]
    pinned_current_nodes: list[Any] = []
    candidate_donor_nodes: list[Any] = []
    for nd in all_eligible_active_nodes:
        dmaps = (getattr(nd, "metadata", None) or {}).get("domain_role_maps") or {}
        if nd.domain == obs.domain or (nd.domain in {"*", "global", "abstract"} and obs.domain in dmaps):
            pinned_current_nodes.append(nd)
        else:
            candidate_donor_nodes.append(nd)
    pinned_current_id_set = {str(nd.node_id) for nd in pinned_current_nodes}

    concept_caller_counts: dict[str, int] = {cid: 0 for cid in concept_ids}
    node_called_concepts: dict[str, list[str]] = {}
    for nd in all_eligible_active_nodes:
        c_called = _node_called_concept_ids(nd, concept_ids)
        node_called_concepts[str(nd.node_id)] = c_called
        for cid in c_called:
            concept_caller_counts[cid] = concept_caller_counts.get(cid, 0) + 1

    # Inspect non-revoked wormholes and compute validated wormhole incidence.
    raw_wormholes = getattr(public_state, "wormholes", None) or {}
    all_non_revoked_wh: list[tuple[str, Any, dict[str, Any], str, str]] = []
    validated_wh_degree: dict[str, int] = {}
    for wid, wh_obj in raw_wormholes.items():
        eff_status = (
            _effective_public_wormhole_status(public_state, wh_obj)
            if (dialectical_context or generation_context or u4_empowered_context)
            else str((wh_obj.to_dict() if hasattr(wh_obj, "to_dict") else dict(wh_obj)).get("epistemic_status", ""))
        )
        if eff_status == "revoked":
            continue
        wh_dict = wh_obj.to_dict() if hasattr(wh_obj, "to_dict") else dict(wh_obj)
        v_state = "validated" if eff_status == "validated" else "candidate"
        src_id = str(wh_dict.get("source_node_id", ""))
        tgt_id = str(wh_dict.get("target_node_id", ""))
        if v_state == "validated":
            validated_wh_degree[src_id] = validated_wh_degree.get(src_id, 0) + 1
            validated_wh_degree[tgt_id] = validated_wh_degree.get(tgt_id, 0) + 1
        all_non_revoked_wh.append((str(wid), wh_obj, wh_dict, eff_status, v_state))

    # Retrieve ranked executable hypotheses across all 5 priority tiers (`retrieve_executable_hypotheses`).
    retrieve_cap = max(64, len(nodes_map))
    retrieved_list: list[dict[str, Any]] = []
    if hasattr(public_state, "retrieve_executable_hypotheses") and callable(public_state.retrieve_executable_hypotheses):
        retrieved_list = list(
            public_state.retrieve_executable_hypotheses(
                obs,
                include_archived=True,
                max_candidates=retrieve_cap,
                # Use retrieval descriptors without its pre-ranking template
                # deduplication. U5 picks the representative by content below.
                include_node_ids=tuple(str(nd.node_id) for nd in all_eligible_active_nodes),
            )
        )
    retrieved_by_nid: dict[str, dict[str, Any]] = {}
    for item in retrieved_list:
        nid_s = str(item.get("node_id", ""))
        if nid_s and nid_s not in retrieved_by_nid:
            retrieved_by_nid[nid_s] = item

    n_obs_feats = len(obs.feature_names)
    donor_meta_by_id: dict[str, dict[str, Any]] = {}

    def _donor_rank_key(nd: Any) -> tuple[Any, ...]:
        nid_s = str(nd.node_id)
        dom_s = str(nd.domain)
        ret_item = retrieved_by_nid.get(nid_s)
        if ret_item is not None and int(ret_item.get("priority_tier", 4)) in {1, 2, 3, 4}:
            p_tier = int(ret_item["priority_tier"])
            s_arity = len(ret_item.get("source_roles") or ())
            arity_ok = bool(ret_item.get("arity_compatible", True))
        else:
            p_tier = (
                2 if validated_wh_degree.get(nid_s, 0) > 0
                else 3 if nd.layer_role == "concept" else 4
            )
            s_arity = _infer_node_source_arity(nd, dom_feat_counts)
            arity_ok = (s_arity <= n_obs_feats) if n_obs_feats > 0 else (s_arity == 0)

        called = node_called_concepts.get(nid_s, [])
        max_c_depth = max((concept_depth.get(c, 1) for c in called), default=0)
        tot_callers = sum(concept_caller_counts.get(c, 0) for c in called)

        sym_raw = (getattr(nd, "metadata", None) or {}).get("symbolic_mechanism")
        expr_txt = str(sym_raw.get("expression", "")) if isinstance(sym_raw, dict) else ""
        expr_skel = _ast_structural_skeleton(expr_txt, concept_sem_map) if expr_txt else "|".join(
            _ast_structural_skeleton(str(t), concept_sem_map) for t in (getattr(nd, "basis_terms", None) or ())
        )
        p_vals_sorted = (
            [round(float(v), 6) for _, v in sorted((sym_raw.get("parameter_values") or {}).items(), key=lambda kv: str(kv[0]))]
            if isinstance(sym_raw, dict)
            else []
        )
        positions = {name: i for i, name in enumerate(dom_features.get(dom_s, ()))}
        role_map = dict(nd.feature_role_map)
        role_map.update((nd.metadata.get("domain_role_maps") or {}).get(dom_s, {}))
        for role, feature in role_map.items():
            if feature in positions:
                positions[role] = positions[feature]
        guard_sig = []
        for guard in nd.scope_guard:
            field = str(guard.get("field", ""))
            slot = f"feature:{positions[field]}" if field in positions else f"expression:{field}"
            guard_sig.append((slot, str(guard.get("op", "")), guard.get("value")))
        guard_sig.sort(key=lambda clause: json.dumps(clause, sort_keys=True))
        struct_fp = hashlib.sha256(
            json.dumps(
                {
                    "role": str(getattr(nd, "layer_role", "")),
                    "ver": int(getattr(nd, "version", 1)),
                    "skel": expr_skel,
                    "arity": s_arity,
                    "params": p_vals_sorted,
                    "weights": [round(float(w), 6) for w in (getattr(nd, "weights", None) or ())],
                    "guards": guard_sig,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:24]
        family_sig = (
            ("concept", tuple(concept_sem_map.get(c, c) for c in called))
            if called
            else ("skel", expr_skel or struct_fp)
        )
        rank_tuple = (
            p_tier,
            not arity_ok,
            abs(n_obs_feats - s_arity),
            -max_c_depth,
            -tot_callers,
            -validated_wh_degree.get(nid_s, 0),
            -dom_explained_rows.get(dom_s, 0),
            -dom_support_rows.get(dom_s, 0),
            -dom_max_step.get(dom_s, -1),
            struct_fp,
            dom_values_digest.get(dom_s, ""),
        )
        donor_meta_by_id[nid_s] = {
            "rank_key": rank_tuple,
            "arity_ok": arity_ok,
            "source_arity": s_arity,
            "struct_fp": struct_fp,
            "family_sig": family_sig,
        }
        return rank_tuple

    pinned_current_nodes.sort(key=_donor_rank_key)
    pinned_current_ids = [str(nd.node_id) for nd in pinned_current_nodes]
    ranked_all_donors = sorted(candidate_donor_nodes, key=_donor_rank_key)
    # Deduplicate structurally identical cross-domain templates while keeping top structural representatives.
    dedup_ranked_donors: list[Any] = []
    seen_struct_fps: set[str] = set()
    for nd in ranked_all_donors:
        fp = donor_meta_by_id[str(nd.node_id)]["struct_fp"]
        if fp not in seen_struct_fps:
            seen_struct_fps.add(fp)
            dedup_ranked_donors.append(nd)
        if len(dedup_ranked_donors) >= 64:
            break

    max_initial_donors = 14
    selected_donors: list[Any] = []
    selected_donor_id_set: set[str] = set()
    fam_counts: dict[Any, int] = {}
    for nd in dedup_ranked_donors:
        if len(selected_donors) >= max_initial_donors:
            break
        meta = donor_meta_by_id[str(nd.node_id)]
        if not meta["arity_ok"]:
            continue
        f_sig = meta["family_sig"]
        if fam_counts.get(f_sig, 0) < 2:
            fam_counts[f_sig] = fam_counts.get(f_sig, 0) + 1
            selected_donors.append(nd)
            selected_donor_id_set.add(str(nd.node_id))
    if len(selected_donors) < max_initial_donors:
        for nd in dedup_ranked_donors:
            if len(selected_donors) >= max_initial_donors:
                break
            if str(nd.node_id) not in selected_donor_id_set:
                selected_donors.append(nd)
                selected_donor_id_set.add(str(nd.node_id))

    donor_rank_index = {str(nd.node_id): idx for idx, nd in enumerate(selected_donors)}
    dom_best_donor_rank: dict[str, int] = {}
    for idx, nd in enumerate(selected_donors):
        dom_best_donor_rank.setdefault(str(nd.domain), idx)

    # Select bounded wormholes (all current-domain wormholes + top donor/validated wormholes).
    use_v4_wh = dialectical_context or generation_context or u4_empowered_context

    def _format_wh(wid: str, _wh_obj: Any, wh_dict: dict[str, Any], eff_status: str, v_state: str) -> dict[str, Any]:
        entry = {
            "wormhole_id": wid,
            "source_node_id": str(wh_dict.get("source_node_id", "")),
            "target_node_id": str(wh_dict.get("target_node_id", "")),
            "morphism_kind": str(wh_dict.get("morphism_kind", "")),
            "input_mapping": deepcopy(wh_dict.get("input_mapping") or {}),
            "output_mapping": deepcopy(wh_dict.get("output_mapping") or {}),
            "epistemic_status": eff_status,
        }
        if use_v4_wh:
            entry["verification_state"] = v_state
        return entry

    def _wh_rank_key(wh_tuple: tuple[str, Any, dict[str, Any], str, str]) -> tuple[Any, ...]:
        _, _, wh_dict, _, v_state = wh_tuple
        src_id = str(wh_dict.get("source_node_id", ""))
        tgt_id = str(wh_dict.get("target_node_id", ""))
        touches_cur = (src_id in pinned_current_id_set) or (tgt_id in pinned_current_id_set)
        touches_sel = (src_id in selected_donor_id_set) or (tgt_id in selected_donor_id_set)
        best_d_idx = min(donor_rank_index.get(src_id, 9999), donor_rank_index.get(tgt_id, 9999))
        src_dom = str(nodes_map[src_id].domain) if src_id in nodes_map else ""
        tgt_dom = str(nodes_map[tgt_id].domain) if tgt_id in nodes_map else ""
        support_sum = dom_support_rows.get(src_dom, 0) + dom_support_rows.get(tgt_dom, 0)
        tier_w = 0 if touches_cur else (1 if (touches_sel and v_state == "validated") else (2 if touches_sel else 3))
        return (
            tier_w,
            0 if v_state == "validated" else 1,
            best_d_idx,
            -support_sum,
            str(wh_dict.get("morphism_kind", "")),
            dom_values_digest.get(src_dom, ""),
            dom_values_digest.get(tgt_dom, ""),
            donor_meta_by_id.get(src_id, {}).get("struct_fp", ""),
            donor_meta_by_id.get(tgt_id, {}).get("struct_fp", ""),
            json.dumps([
                wh_dict.get("input_mapping"), wh_dict.get("output_mapping"), wh_dict.get("applicability_guard"),
            ], sort_keys=True, separators=(",", ":")),
        )

    ranked_wh = sorted(all_non_revoked_wh, key=_wh_rank_key)
    max_initial_wh = 10
    selected_wh_tuples = [
        wt for idx, wt in enumerate(ranked_wh)
        if idx < max_initial_wh
        or str(wt[2].get("source_node_id", "")) in pinned_current_id_set
        or str(wt[2].get("target_node_id", "")) in pinned_current_id_set
    ]
    wh_rank_pos = {wt[0]: idx for idx, wt in enumerate(ranked_wh)}
    wh_touches_current = {
        wt[0]
        for wt in ranked_wh
        if str(wt[2].get("source_node_id", "")) in pinned_current_id_set
        or str(wt[2].get("target_node_id", "")) in pinned_current_id_set
    }
    selected_wh_id_set = {wt[0] for wt in selected_wh_tuples}

    # Chronological `historical_prefix_summary` (uniform 2-row preview, strictly append-only before overflow;
    # any cross-domain eviction happens transparently in overflow Step 2 with `overflow_applied=True`).
    chosen_hist_obls = list(hist_obls)

    def _build_prefix_entry(obl: Any, preview_cap: int) -> dict[str, Any]:
        h_obs = obl.observation
        k_prev = min(len(h_obs.x_rows), max(0, int(preview_cap)))
        return {
            "evidence_id": h_obs.evidence_id,
            "step_index": int(h_obs.step_index),
            "domain": h_obs.domain,
            "feature_names": list(h_obs.feature_names),
            "n_rows": len(h_obs.x_rows),
            "x_preview_rows": [list(r) for r in h_obs.x_rows[:k_prev]],
            "y_preview_values": list(h_obs.y_values[:k_prev]),
            "tolerance": float(h_obs.tolerance),
            "is_interventional": bool(h_obs.is_interventional),
            "intervened_var": h_obs.intervened_var,
        }

    prefix_history = [_build_prefix_entry(obl, preview_cap=2) for obl in chosen_hist_obls]
    prefix_status = {
        obl.evidence_id: {
            "epistemic_status": str(obl.epistemic_status),
            "ever_validated": bool(obl.ever_validated),
            "residual_rmse": round(float(obl.residual_rmse), 6) if math.isfinite(obl.residual_rmse) else None,
        }
        for obl in chosen_hist_obls
    }

    payload: dict[str, Any] = {
        "schema_version": "u2_3_public_context_v3" if allow_concept_invention else "m11_3_public_context_v2",
        "base_theory_sha256": str(base_sha),
        "max_patches": int(max_patches),
        "allowed_operations": list(dict.fromkeys(
            op for op in allowed_operations if op != "AcquireObservation" and (allow_concept_invention or op != "InventOperator")
        )),
        "allowed_expression_grammar": {
            "operators": ["+", "-", "*", "/", "**"],
            "functions": (
                ["sin", "cos", "tanh", "exp", "log1p", "sqrt", "abs", "maximum", "minimum"]
                if u4_empowered_context
                else ["sin", "cos", "tanh", "exp", "log1p", "sqrt", "abs"]
            ),
            "note": (
                "Provide symbolic structure ONLY (`proposed_expression` with named `linear_parameters` "
                "and `nonlinear_parameters`, OR `basis_terms`, never both). Do NOT hardcode fitted "
                "floating-point weights; the host fits parameters deterministically via bounded least-squares."
            ),
        },
        "current_observation": {
            "evidence_id": obs.evidence_id,
            "step_index": int(obs.step_index),
            "domain": obs.domain,
            "feature_names": list(obs.feature_names),
            "x_rows": [list(r) for r in obs.x_rows],
            "y_values": list(obs.y_values),
            "tolerance": float(obs.tolerance),
            "is_interventional": bool(obs.is_interventional),
            "intervened_var": obs.intervened_var,
        },
        "routing_hints": {
            "current_domain_active_node_ids": list(pinned_current_ids),
            "cross_domain_donor_node_ids": [str(nd.node_id) for nd in selected_donors],
        },
        "historical_prefix_summary": prefix_history,
        "active_theory_nodes": [
            *(_summarize_theory_node_bounded(nd, pinned=True) for nd in pinned_current_nodes),
            *(_summarize_theory_node_bounded(nd, pinned=False) for nd in selected_donors),
        ],
        "conflict_diagnosis": diagnosis.to_dict() if hasattr(diagnosis, "to_dict") else asdict(diagnosis),
        "revision_blanket": (
            (blanket.to_dict() if hasattr(blanket, "to_dict") else asdict(blanket))
            if blanket is not None
            else None
        ),
        "active_concepts": active_concepts_list if (allow_concept_invention or active_concepts_list) else [],
    }
    if allow_concept_invention:
        payload["allowed_expression_grammar"]["active_callable_concepts"] = [
            f"{c['concept_id']}({', '.join(c['input_roles'])})" for c in active_concepts_list
        ]
    if allow_concept_invention or use_v4_wh:
        payload["active_wormholes"] = [_format_wh(*wt) for wt in selected_wh_tuples]

    all_history_domains_set: set[str]
    ranked_cross_history_domains: list[str] = []
    if use_v4_wh:
        all_doms_union = dict.fromkeys([str(obs.domain), *(str(obl.domain) for obl in hist_obls)])
        all_history_domains_set = set(all_doms_union)
        cross_doms = [d for d in all_doms_union if d != obs.domain]
        ranked_cross_history_domains = sorted(
            cross_doms,
            key=lambda d: (
                0 if d in dom_best_donor_rank else 1,
                dom_best_donor_rank.get(d, 9999),
                0 if dom_has_debt.get(d, False) else 1,
                -dom_max_step.get(d, -1),
                -dom_support_rows.get(d, 0),
                dom_values_digest.get(d, ""),
            ),
        )
        selected_hist_dom_set = {str(obs.domain), *ranked_cross_history_domains[:7]}
        u24_sections = _build_u2_4_dialectical_sections(
            public_state=public_state,
            obs=obs,
            diagnosis=diagnosis,
            blanket=blanket,
            allow_concept_invention=allow_concept_invention,
            preview_domains=selected_hist_dom_set,
        )
        history_position = {d: i for i, d in enumerate(all_doms_union)}
        u24_sections["historical_domain_summary"] = sorted(
            u24_sections["historical_domain_summary"],
            key=lambda item: (
                dom_min_step.get(str(item["domain"]), int(obs.step_index)),
                dom_values_digest.get(str(item["domain"]), ""),
                history_position[str(item["domain"])],
            ),
        )
        u24_sections["active_wormholes"] = [_format_wh(*wt) for wt in selected_wh_tuples]
        u24_sections["wormhole_status_summary"] = {
            "validated": [wt[0] for wt in selected_wh_tuples if wt[4] == "validated"],
            "candidate": [wt[0] for wt in selected_wh_tuples if wt[4] != "validated"],
        }
        if active_concepts_list:
            u24_sections["active_concepts"] = active_concepts_list
        payload.update(u24_sections)
        payload["conflict_diagnosis"] = _scrub_oracle_keys(payload["conflict_diagnosis"])
        payload["revision_blanket"] = _scrub_oracle_keys(payload["revision_blanket"])
        payload["schema_version"] = "u2_4_public_context_v4"
    else:
        all_history_domains_set = {str(obl.domain) for obl in hist_obls}

    if generation_context or u4_empowered_context:
        payload.update(_build_u3_generation_sections(public_state=public_state, obs=obs))
        payload["schema_version"] = "u3_public_context_v5"

    if u4_empowered_context:
        archived_candidates = [
            nd for nd in nodes_map.values() if nd.epistemic_status in {"limiting_case", "deprecated", "archived"}
        ]
        for nd_a in archived_candidates:
            _donor_rank_key(nd_a)
        archived_candidates.sort(
            key=lambda nd_a: (
                0 if nd_a.domain == obs.domain else 1,
                0 if nd_a.epistemic_status == "limiting_case" else 1,
                -int(getattr(nd_a, "version", 1)),
                dom_values_digest.get(str(nd_a.domain), ""),
                donor_meta_by_id[str(nd_a.node_id)]["struct_fp"],
            )
        )
        payload["u4_archived_living_tree_nodes"] = [
            {
                "node_id": str(nd_a.node_id),
                "domain": str(nd_a.domain),
                "layer_role": str(nd_a.layer_role),
                "epistemic_status": str(nd_a.epistemic_status),
                "epistemic_tier": str((getattr(nd_a, "metadata", None) or {}).get("epistemic_tier", "local_verified")),
                "basis_terms": list(getattr(nd_a, "basis_terms", None) or ()),
                "scope_guard": deepcopy(list(getattr(nd_a, "scope_guard", None) or ())),
                "symbolic_mechanism": _compact_symbolic_mechanism((getattr(nd_a, "metadata", None) or {}).get("symbolic_mechanism")),
                "version": int(getattr(nd_a, "version", 1)),
            }
            for nd_a in archived_candidates[:8]
        ]
        payload["u4_direct_full_theory_allowed"] = u4_direct_full_theory_allowed is None or bool(u4_direct_full_theory_allowed)
        payload["schema_version"] = "u4_empowered_context_v6"

    # Bound epistemic_debt / persistent_epistemic_debt up front via strictly ID-free deterministic ranking
    # (allowlist of structural non-ID fields + resolved evidence batch content + wormhole rank positions).
    obl_by_eid = {str(o.evidence_id): o for o in prefix_obligations}
    _debt_structural_keys = (
        "kind",
        "status",
        "source",
        "step_index",
        "resolved_at_step",
        "residual_rmse",
        "post_disagreement",
        "unvisited_families",
        "tolerance",
        "severity",
        "resolved",
    )

    def _debt_wormhole_ids(item: dict[str, Any]) -> list[str]:
        out_w: list[str] = []
        if item.get("wormhole_id"):
            out_w.append(str(item["wormhole_id"]))
        c_wids = item.get("candidate_wormhole_ids")
        if isinstance(c_wids, (list, tuple)):
            out_w.extend(str(w) for w in c_wids if w)
        return out_w

    def _debt_evidence_obs(item: dict[str, Any]) -> list[WorldObservation]:
        eids: list[str] = []
        if item.get("evidence_id"):
            eids.append(str(item["evidence_id"]))
        e_refs = item.get("evidence_refs")
        if isinstance(e_refs, (list, tuple)):
            eids.extend(str(e) for e in e_refs if e)
        out_o: list[WorldObservation] = []
        seen_e: set[str] = set()
        for eid_k in eids:
            if eid_k in seen_e:
                continue
            seen_e.add(eid_k)
            if eid_k == str(obs.evidence_id):
                out_o.append(obs)
            elif eid_k in obl_by_eid:
                out_o.append(obl_by_eid[eid_k].observation)
        return out_o

    def _debt_is_current(item: dict[str, Any]) -> bool:
        if item.get("domain") is not None and str(item.get("domain", "")) != "":
            return str(item.get("domain", "")) == str(obs.domain)
        wids = _debt_wormhole_ids(item)
        if wids:
            return any(w in wh_touches_current for w in wids)
        ref_obs = _debt_evidence_obs(item)
        if ref_obs:
            return any(str(o.domain) == str(obs.domain) for o in ref_obs)
        return False

    def _debt_rank_key(item: dict[str, Any]) -> tuple[Any, ...]:
        ref_obs = _debt_evidence_obs(item)
        dom_d = str(item.get("domain") or "") or (str(ref_obs[0].domain) if ref_obs else "")
        wids = _debt_wormhole_ids(item)
        wh_pos_tuple = tuple(sorted(wh_rank_pos.get(w, 999999) for w in wids)) if wids else (999999,)
        is_cur = _debt_is_current(item)
        raw_step = item.get("step_index")
        if ref_obs:
            step_d = max(int(o.step_index) for o in ref_obs)
            batch_sigs: tuple[Any, ...] = tuple(sorted(_u5_batch_content(o) for o in ref_obs))
        else:
            step_d = int(raw_step) if isinstance(raw_step, int) and not isinstance(raw_step, bool) else dom_max_step.get(dom_d, -1)
            batch_sigs = ()
        struct_fields = {k: item[k] for k in _debt_structural_keys if k in item}
        struct_sig = json.dumps(struct_fields, sort_keys=True, separators=(",", ":"), default=str)
        return (
            0 if is_cur else 1,
            0 if dom_d in dom_best_donor_rank else 1,
            dom_best_donor_rank.get(dom_d, 9999),
            wh_pos_tuple,
            -step_d,
            -dom_support_rows.get(dom_d, 0),
            str(item.get("kind", "")),
            str(item.get("status", "")),
            dom_values_digest.get(dom_d, ""),
            batch_sigs,
            struct_sig,
        )

    def _prune_debt_wormholes(items: list[dict[str, Any]], allowed_wids: set[str]) -> list[dict[str, Any]]:
        pruned: list[dict[str, Any]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            if it.get("wormhole_id") and str(it["wormhole_id"]) not in allowed_wids:
                continue
            if isinstance(it.get("candidate_wormhole_ids"), (list, tuple)):
                kept_w = [str(w) for w in it["candidate_wormhole_ids"] if str(w) in allowed_wids]
                if not kept_w:
                    continue
                it = {**it, "candidate_wormhole_ids": kept_w}
            pruned.append(it)
        return pruned

    def _bound_debt_list(items: list[dict[str, Any]], *, max_cur: int = 8, max_cross: int = 4) -> list[dict[str, Any]]:
        filtered = _prune_debt_wormholes(items, selected_wh_id_set)
        cur_items = sorted((it for it in filtered if _debt_is_current(it)), key=_debt_rank_key)[:max_cur]
        cross_items = sorted((it for it in filtered if not _debt_is_current(it)), key=_debt_rank_key)[:max_cross]
        return [*cur_items, *cross_items]

    if payload.get("epistemic_debt"):
        payload["epistemic_debt"] = _bound_debt_list(payload["epistemic_debt"])
    if payload.get("persistent_epistemic_debt"):
        payload["persistent_epistemic_debt"] = _bound_debt_list(payload["persistent_epistemic_debt"])

    overflow_actions: list[str] = []
    total_eligible_nodes_count = len(all_eligible_active_nodes)
    total_non_revoked_wh_count = len(all_non_revoked_wh)

    # Measure optional selection in a fixed-width ID space. The actual
    # request keeps its original IDs, including the authoritative verify scope.
    all_concept_ids = (
        list(public_state.all_concept_contracts().keys())
        if hasattr(public_state, "all_concept_contracts")
        else [c["concept_id"] for c in active_concepts_list]
    )
    identities = dict.fromkeys([
        *nodes_map, *raw_wormholes, *public_state.obligations, obs.evidence_id,
        str(obs.domain), *dom_features, *(str(nd.domain) for nd in nodes_map.values()),
        *(c["concept_id"] for c in active_concepts_list), *all_concept_ids,
    ])
    surrogates = {str(key): f"@{i:023x}" for i, key in enumerate(identities) if key}
    claim_ids = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(key) for key in sorted(surrogates, key=len, reverse=True)) + r")(?!\w)"
    ) if surrogates else None
    id_keyed_maps = {
        "domain_role_maps",
        "historical_prefix_status",
        "boundary_certificates",
        "dependency_concept_versions",
    }
    embedded_id_fields = {
        "epistemic_debt",
        "persistent_epistemic_debt",
        "debt_id",
        "reason",
        "claim",
        "explanation_path",
        "expression",
        "body_ir",
        "basis_terms",
        "active_callable_concepts",
        "field",
    }
    debt_abs_re = re.compile(r"debt:abstraction:[0-9a-fA-F]{12}")

    def _with_surrogates(value: Any, *, field: str = "") -> Any:
        if isinstance(value, str):
            if value in surrogates:
                return surrogates[value]
            if field in embedded_id_fields:
                norm_s = debt_abs_re.sub("@debt_abs_0000000000000", value)
                if claim_ids is not None:
                    norm_s = claim_ids.sub(lambda match: surrogates[match[0]], norm_s)
                return norm_s
            return value
        if isinstance(value, dict):
            result = {
                (surrogates.get(key, key) if field in id_keyed_maps else key): _with_surrogates(v, field=key)
                for key, v in value.items()
            }
            if claim_ids is not None and "claim" in value and value.get("node_id") in nodes_map:
                # Normalize the full claim before applying the donor's preview
                # limit, so the position of the cutoff cannot depend on ID length.
                node_id = value["node_id"]
                claim = str(nodes_map[node_id].claim or "")
                claim = claim_ids.sub(lambda match: surrogates[match[0]], claim)
                result["claim"] = claim if node_id in pinned_current_id_set else claim[:96]
            return result
        if isinstance(value, (list, tuple)):
            return [_with_surrogates(v, field=field) for v in value]
        return value

    def _sync_and_estimate(*, wire: bool) -> int:
        payload["historical_prefix_status"] = {
            item["evidence_id"]: prefix_status[item["evidence_id"]] for item in payload["historical_prefix_summary"]
        }
        cur_nodes = payload["active_theory_nodes"]
        sel_nids = [str(n["node_id"]) for n in cur_nodes]
        payload["routing_hints"] = {
            "current_domain_active_node_ids": list(pinned_current_ids),
            "cross_domain_donor_node_ids": [nid for nid in sel_nids if nid not in pinned_current_id_set],
        }
        cur_whs = payload.get("active_wormholes") or []
        sel_wids = [str(w["wormhole_id"]) for w in cur_whs]
        sel_wid_set = set(sel_wids)
        if payload.get("epistemic_debt"):
            payload["epistemic_debt"] = _prune_debt_wormholes(payload["epistemic_debt"], sel_wid_set)
        if payload.get("persistent_epistemic_debt"):
            payload["persistent_epistemic_debt"] = _prune_debt_wormholes(payload["persistent_epistemic_debt"], sel_wid_set)
        if "wormhole_status_summary" in payload:
            payload["wormhole_status_summary"] = {
                "validated": [str(w["wormhole_id"]) for w in cur_whs if w.get("verification_state") == "validated" or w.get("epistemic_status") == "validated"],
                "candidate": [str(w["wormhole_id"]) for w in cur_whs if not (w.get("verification_state") == "validated" or w.get("epistemic_status") == "validated")],
            }
        if "historical_domain_summary" in payload:
            sel_h_doms = [str(d["domain"]) for d in payload["historical_domain_summary"]]
        else:
            sel_h_doms = list(dict.fromkeys(str(item["domain"]) for item in payload["historical_prefix_summary"]))
        excl_h_count = len(all_history_domains_set - set(sel_h_doms))
        manifest = {
            "context_policy_version": U5_BOUNDED_PREFIX_POLICY_VERSION,
            "token_budget": int(proposal_context_token_budget),
            "estimated_tokens": int(proposal_context_token_budget),
            "overflow_applied": bool(overflow_actions),
            "overflow_actions": list(dict.fromkeys(overflow_actions)),
            "selected_node_ids": sel_nids,
            "excluded_node_ids_count": max(0, total_eligible_nodes_count - len(sel_nids)),
            "selected_wormhole_ids": sel_wids,
            "excluded_wormhole_ids_count": max(0, total_non_revoked_wh_count - len(sel_wids)),
            "selected_history_domains": sel_h_doms,
            "excluded_history_domains_count": max(0, excl_h_count),
            "authoritative_store_full": True,
            "verification_scope_full": True,
        }
        payload["context_selection_manifest"] = manifest
        est_tokens = 0
        for _ in range(3):
            serialized = serialize_public_proposer_context(
                payload if wire else _with_surrogates(payload),
                context_policy_version=U5_BOUNDED_PREFIX_POLICY_VERSION,
                u4_empowered_context=u4_empowered_context,
            )
            est_tokens = math.ceil(len(serialized.encode("utf-8")) / 4)
            if manifest["estimated_tokens"] == est_tokens:
                break
            manifest["estimated_tokens"] = est_tokens
        return est_tokens

    donor_ultra_compact = False

    def _trim_domain_summaries(est: int, *, wire: bool) -> int:
        if est > proposal_context_token_budget and "historical_domain_summary" in payload:
            h_dom_map = {str(d["domain"]): d for d in payload["historical_domain_summary"]}
            drop_doms = [d for d in reversed(ranked_cross_history_domains) if d in h_dom_map]
            if drop_doms:
                overflow_actions.append("trim_cross_domain_historical_domain_summary")
                for rm_dom in drop_doms:
                    h_dom_map.pop(rm_dom, None)
                    payload["historical_domain_summary"] = sorted(
                        h_dom_map.values(),
                        key=lambda item: (
                            dom_min_step.get(str(item["domain"]), int(obs.step_index)),
                            dom_values_digest.get(str(item["domain"]), ""),
                            history_position[str(item["domain"])],
                        ),
                    )
                    est = _sync_and_estimate(wire=wire)
                    if est <= proposal_context_token_budget:
                        break
        return est

    def _apply_overflow(*, wire: bool) -> int:
        nonlocal donor_ultra_compact
        est = _sync_and_estimate(wire=wire)

        # Step 1: Drop `u4_archived_living_tree_nodes` first.
        if est > proposal_context_token_budget and payload.get("u4_archived_living_tree_nodes"):
            payload["u4_archived_living_tree_nodes"] = []
            overflow_actions.append("drop_u4_archived_living_tree_nodes")
            est = _sync_and_estimate(wire=wire)

        # Step 1B: Trim cross-domain `epistemic_debt` / `persistent_epistemic_debt` before trimming history or donors.
        if est > proposal_context_token_budget:
            trimmed_debt = False
            if payload.get("epistemic_debt"):
                cur_debt = [d for d in payload["epistemic_debt"] if _debt_is_current(d)]
                if len(cur_debt) < len(payload["epistemic_debt"]):
                    payload["epistemic_debt"] = cur_debt
                    trimmed_debt = True
            if payload.get("persistent_epistemic_debt"):
                cur_pdebt = [d for d in payload["persistent_epistemic_debt"] if _debt_is_current(d)]
                if len(cur_pdebt) < len(payload["persistent_epistemic_debt"]):
                    payload["persistent_epistemic_debt"] = cur_pdebt
                    trimmed_debt = True
            if trimmed_debt:
                overflow_actions.append("trim_cross_domain_epistemic_debt")
                est = _sync_and_estimate(wire=wire)

        # Step 2: Trim cross-domain `historical_prefix_summary` preview rows / oldest unrelated entries.
        if est > proposal_context_token_budget and payload["historical_prefix_summary"]:
            trimmed_prev = False
            for prev_cap in (1, 0):
                if est <= proposal_context_token_budget:
                    break
                changed_rows = False
                for p_item in payload["historical_prefix_summary"]:
                    if p_item["domain"] != obs.domain and len(p_item["x_preview_rows"]) > prev_cap:
                        p_item["x_preview_rows"] = p_item["x_preview_rows"][:prev_cap]
                        p_item["y_preview_values"] = p_item["y_preview_values"][:prev_cap]
                        changed_rows = True
                if changed_rows:
                    if not trimmed_prev:
                        overflow_actions.append("trim_cross_domain_prefix_preview_rows")
                        trimmed_prev = True
                    est = _sync_and_estimate(wire=wire)

            if est > proposal_context_token_budget:
                # Drop oldest unrelated cross-domain prefix entries first, then oldest donor entries, preserving `obs.domain`.
                drop_order = sorted(
                    [idx for idx, p_item in enumerate(payload["historical_prefix_summary"]) if p_item["domain"] != obs.domain],
                    key=lambda idx: (
                        0 if str(payload["historical_prefix_summary"][idx]["domain"]) not in dom_best_donor_rank else 1,
                        -dom_best_donor_rank.get(str(payload["historical_prefix_summary"][idx]["domain"]), 9999),
                        int(payload["historical_prefix_summary"][idx]["step_index"]),
                        idx,
                    ),
                )
                if drop_order:
                    overflow_actions.append("trim_cross_domain_historical_prefix_entries")
                    original_entries = payload["historical_prefix_summary"]
                    removed_indices: set[int] = set()
                    for rm_idx in drop_order:
                        removed_indices.add(rm_idx)
                        payload["historical_prefix_summary"] = [
                            entry for i, entry in enumerate(original_entries)
                            if i not in removed_indices
                        ]
                        est = _sync_and_estimate(wire=wire)
                        if est <= proposal_context_token_budget:
                            break

        # Step 3: Trim lower-priority cross-domain `historical_domain_summary` & non-matching-arity / lower-rank donor nodes.
        visible_ids = set(payload["context_selection_manifest"]["selected_node_ids"])
        active_donors_working = [nd for nd in selected_donors if nd.node_id in visible_ids]
        if est > proposal_context_token_budget and active_donors_working:
            exact_arity_donors = [
                nd for nd in active_donors_working
                if donor_meta_by_id[str(nd.node_id)]["arity_ok"]
                and donor_meta_by_id[str(nd.node_id)]["source_arity"] == n_obs_feats
            ]
            if len(exact_arity_donors) < len(active_donors_working):
                active_donors_working = exact_arity_donors
                payload["active_theory_nodes"] = [
                    *(_summarize_theory_node_bounded(nd, pinned=True) for nd in pinned_current_nodes),
                    *(_summarize_theory_node_bounded(nd, pinned=False, ultra_compact=donor_ultra_compact) for nd in active_donors_working),
                ]
                overflow_actions.append("drop_non_matching_arity_donor_nodes")
                est = _sync_and_estimate(wire=wire)

        if not wire:
            est = _trim_domain_summaries(est, wire=wire)

        if est > proposal_context_token_budget and active_donors_working and not donor_ultra_compact:
            donor_ultra_compact = True
            payload["active_theory_nodes"] = [
                *(_summarize_theory_node_bounded(nd, pinned=True) for nd in pinned_current_nodes),
                *(_summarize_theory_node_bounded(nd, pinned=False, ultra_compact=True) for nd in active_donors_working),
            ]
            overflow_actions.append("compact_donor_node_summaries")
            est = _sync_and_estimate(wire=wire)

        if est > proposal_context_token_budget and active_donors_working:
            overflow_actions.append("trim_lower_priority_donor_nodes")
            while active_donors_working and est > proposal_context_token_budget:
                active_donors_working.pop()
                payload["active_theory_nodes"] = [
                    *(_summarize_theory_node_bounded(nd, pinned=True) for nd in pinned_current_nodes),
                    *(_summarize_theory_node_bounded(nd, pinned=False, ultra_compact=True) for nd in active_donors_working),
                ]
                est = _sync_and_estimate(wire=wire)

        # Step 4: Trim distant non-current-domain wormholes (and compact non-pinned auxiliary lists if needed).
        if est > proposal_context_token_budget and payload.get("active_wormholes"):
            visible_wh = set(payload["context_selection_manifest"]["selected_wormhole_ids"])
            cur_wh_working = [wt for wt in selected_wh_tuples if wt[0] in visible_wh]
            distant_indices = [
                i for i in range(len(cur_wh_working) - 1, -1, -1)
                if str(cur_wh_working[i][2].get("source_node_id", "")) not in pinned_current_id_set
                and str(cur_wh_working[i][2].get("target_node_id", "")) not in pinned_current_id_set
            ]
            if distant_indices:
                overflow_actions.append("trim_distant_non_current_domain_wormholes")
                for rm_i in distant_indices:
                    cur_wh_working.pop(rm_i)
                    payload["active_wormholes"] = [_format_wh(*wt) for wt in cur_wh_working]
                    est = _sync_and_estimate(wire=wire)
                    if est <= proposal_context_token_budget:
                        break

        if est > proposal_context_token_budget:
            compacted_aux = False
            if payload.get("epistemic_debt"):
                cur_debt = [d for d in payload["epistemic_debt"] if _debt_is_current(d)]
                if len(cur_debt) < len(payload["epistemic_debt"]):
                    payload["epistemic_debt"] = cur_debt
                    compacted_aux = True
            if payload.get("persistent_epistemic_debt"):
                cur_pdebt = [d for d in payload["persistent_epistemic_debt"] if _debt_is_current(d)]
                if len(cur_pdebt) < len(payload["persistent_epistemic_debt"]):
                    payload["persistent_epistemic_debt"] = cur_pdebt
                    compacted_aux = True
            if payload.get("revisable_historical_domains"):
                sel_dom_now = set(payload["context_selection_manifest"]["selected_history_domains"])
                kept_rev = [d for d in payload["revisable_historical_domains"] if d in sel_dom_now]
                if len(kept_rev) < len(payload["revisable_historical_domains"]):
                    payload["revisable_historical_domains"] = kept_rev
                    compacted_aux = True
            rb = payload.get("revision_blanket")
            if isinstance(rb, dict):
                rb_copy = deepcopy(rb)
                if rb_copy.get("boundary_certificates") or rb_copy.get("obligations_certificate_reused") or rb_copy.get("d_separated_stopped_nodes"):
                    rb_copy["boundary_certificates"] = {}
                    rb_copy["obligations_certificate_reused"] = []
                    rb_copy["d_separated_stopped_nodes"] = []
                    compacted_aux = True
                keep_inspect = sorted(set(rb_copy.get("b_verify_nodes") or ()) | set(payload["context_selection_manifest"]["selected_node_ids"]))
                if len(keep_inspect) < len(rb_copy.get("b_inspect_nodes") or ()):
                    rb_copy["b_inspect_nodes"] = keep_inspect
                    if isinstance(payload.get("inspection_scope"), dict):
                        payload["inspection_scope"] = {
                            "b_inspect_nodes": keep_inspect,
                            "b_verify_nodes": list(payload["inspection_scope"]["b_verify_nodes"]),
                        }
                    compacted_aux = True
                payload["revision_blanket"] = rb_copy
            if compacted_aux:
                overflow_actions.append("compact_auxiliary_non_pinned_metadata")
                est = _sync_and_estimate(wire=wire)

        # In the actual-byte pass, exhaust optional donor and auxiliary
        # material before dropping any of the already ranked history domains.
        if wire:
            est = _trim_domain_summaries(est, wire=wire)
        return est

    _apply_overflow(wire=False)
    est = _sync_and_estimate(wire=True)
    if est > proposal_context_token_budget:
        # Unusually long IDs can exhaust the actual wire budget. Apply the
        # same content priority as a final size guard, never drop pinned data.
        est = _apply_overflow(wire=True)
    # Step 5: Pinned core floor — NEVER drop pinned core (`current_observation`, current-domain active nodes,
    # `active_concepts`, `conflict_diagnosis`, `revision_blanket` with full `b_verify_nodes`).
    if est > proposal_context_token_budget:
        overflow_actions.append("pinned_core_floor_reached")
        _sync_and_estimate(wire=True)

    return order_u5_public_context_keys(payload)


def build_public_proposer_context(
    *,
    public_state: Any,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    blanket: RevisionBlanketResult | None,
    allowed_operations: tuple[str, ...],
    max_patches: int = 4,
    allow_concept_invention: bool = False,
    dialectical_context: bool = False,
    generation_context: bool = False,
    u4_empowered_context: bool = False,
    u4_direct_full_theory_allowed: bool | None = None,
    context_policy_version: str = LEGACY_CONTEXT_POLICY_VERSION,
    proposal_context_token_budget: int = DEFAULT_PROPOSAL_CONTEXT_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Serialize strictly prefix-causal, zero-leakage public scientific context for the sandbox.

    `dialectical_context=True` (Stage U2.4, opt-in) emits schema `u2_4_public_context_v4`, adding the
    host-derived `historical_domain_summary`, `epistemic_debt`, `inspection_scope`, and explicit
    `validated` vs `candidate` wormhole status. `generation_context=True` (Stage U3, opt-in, implies the U2.4
    sections) emits `u3_public_context_v5`, adding `generation_index`, `concept_lineage` (parameter scopes,
    reference gauge, introducing generation), `persistent_epistemic_debt`, and `revisable_historical_domains`.
    `context_policy_version="u5_bounded_prefix_v1"` (Stage U5, opt-in) enforces token-budgeted donor/history
    selection via `retrieve_executable_hypotheses` and static-prefix ordering while keeping `legacy_full_v1`
    defaults 100% byte-identical.
    """
    if context_policy_version not in _SUPPORTED_CONTEXT_POLICY_VERSIONS:
        raise ValueError(
            f"Unsupported context_policy_version={context_policy_version!r} "
            f"(expected one of {sorted(_SUPPORTED_CONTEXT_POLICY_VERSIONS)})"
        )
    if isinstance(proposal_context_token_budget, bool) or not isinstance(proposal_context_token_budget, int) or proposal_context_token_budget <= 0:
        raise ValueError("proposal_context_token_budget must be a positive integer")
    if obs.noise_std_hint is not None:
        raise ValueError(f"Zero-leakage violation: obs.noise_std_hint is not None ({obs.evidence_id})")
    if context_policy_version == U5_BOUNDED_PREFIX_POLICY_VERSION:
        return _build_u5_bounded_proposer_context(
            public_state=public_state,
            obs=obs,
            diagnosis=diagnosis,
            blanket=blanket,
            allowed_operations=allowed_operations,
            max_patches=max_patches,
            allow_concept_invention=allow_concept_invention,
            dialectical_context=dialectical_context,
            generation_context=generation_context,
            u4_empowered_context=u4_empowered_context,
            u4_direct_full_theory_allowed=u4_direct_full_theory_allowed,
            proposal_context_token_budget=proposal_context_token_budget,
        )

    if u4_empowered_context:
        public_state = _prefix_filtered_theory(public_state, obs.step_index)

    base_sha = public_state.theory_sha256()
    history = sorted((public_state.obligations or {}).values(),
                     key=lambda item: (int(item.observation.step_index), str(item.evidence_id)))
    if u4_empowered_context:
        # Sample the latest batch in the current domain and the four most recent other domains.
        latest = {}
        for item in reversed(history):
            if item.evidence_id == obs.evidence_id or item.domain in latest:
                continue
            if item.domain == obs.domain or len(latest.keys() - {obs.domain}) < 4:
                latest[item.domain] = item
            if len(latest) == 5:
                break
        history = list(reversed(latest.values()))
    prefix_history: list[dict[str, Any]] = []
    for obl in history:
        h_obs = obl.observation
        if int(h_obs.step_index) > int(obs.step_index):
            raise ValueError(
                f"Future leakage blocked: obligation {h_obs.evidence_id} at step {h_obs.step_index} > {obs.step_index}"
            )
        if h_obs.evidence_id == obs.evidence_id:
            continue
        max_preview = min(len(h_obs.x_rows), 2 if u4_empowered_context and h_obs.domain != obs.domain else 16)
        prefix_history.append(
            {
                "evidence_id": h_obs.evidence_id,
                "step_index": int(h_obs.step_index),
                "domain": h_obs.domain,
                "feature_names": list(h_obs.feature_names),
                "n_rows": len(h_obs.x_rows),
                "x_preview_rows": [list(r) for r in h_obs.x_rows[:max_preview]],
                "y_preview_values": list(h_obs.y_values[:max_preview]),
                "tolerance": float(h_obs.tolerance),
                "is_interventional": bool(h_obs.is_interventional),
                "intervened_var": h_obs.intervened_var,
                "epistemic_status": str(obl.epistemic_status),
                "ever_validated": bool(obl.ever_validated),
                "residual_rmse": round(float(obl.residual_rmse), 6) if math.isfinite(obl.residual_rmse) else None,
            }
        )

    active_nodes_summary: list[dict[str, Any]] = []
    current_domain_active_ids: list[str] = []
    donor_node_ids: list[str] = []
    for nd in public_state.active_nodes():
        if allow_concept_invention and nd.layer_role == "concept":
            continue
        dmaps = (nd.metadata or {}).get("domain_role_maps") or {}
        if nd.domain == obs.domain or (nd.domain in {"*", "global", "abstract"} and obs.domain in dmaps):
            current_domain_active_ids.append(nd.node_id)
        else:
            donor_node_ids.append(nd.node_id)
        active_nodes_summary.append(
            {
                "node_id": nd.node_id,
                "domain": nd.domain,
                "layer_role": nd.layer_role,
                "claim": nd.claim,
                "basis_terms": list(nd.basis_terms),
                "weights": [round(float(w), 6) for w in nd.weights],
                "scope_guard": list(nd.scope_guard),
                "causal_parents": list(nd.causal_parents),
                "feature_role_map": dict(nd.feature_role_map),
                "domain_role_maps": dict(dmaps),
                "symbolic_mechanism": (nd.metadata or {}).get("symbolic_mechanism"),
                "version": int(nd.version),
                "mdl_bits": round(float(nd.mdl_bits()), 4),
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "u2_3_public_context_v3" if allow_concept_invention else "m11_3_public_context_v2",
        "base_theory_sha256": str(base_sha),
        "max_patches": int(max_patches),
        "allowed_operations": list(dict.fromkeys(
            op for op in allowed_operations if op != "AcquireObservation" and (allow_concept_invention or op != "InventOperator")
        )),
        "allowed_expression_grammar": {
            "operators": ["+", "-", "*", "/", "**"],
            "functions": (
                ["sin", "cos", "tanh", "exp", "log1p", "sqrt", "abs", "maximum", "minimum"]
                if u4_empowered_context
                else ["sin", "cos", "tanh", "exp", "log1p", "sqrt", "abs"]
            ),
            "note": (
                "Provide symbolic structure ONLY (`proposed_expression` with named `linear_parameters` "
                "and `nonlinear_parameters`, OR `basis_terms`, never both). Do NOT hardcode fitted "
                "floating-point weights; the host fits parameters deterministically via bounded least-squares."
            ),
        },
        "current_observation": {
            "evidence_id": obs.evidence_id,
            "step_index": int(obs.step_index),
            "domain": obs.domain,
            "feature_names": list(obs.feature_names),
            "x_rows": [list(r) for r in obs.x_rows],
            "y_values": list(obs.y_values),
            "tolerance": float(obs.tolerance),
            "is_interventional": bool(obs.is_interventional),
            "intervened_var": obs.intervened_var,
        },
        "routing_hints": {
            "current_domain_active_node_ids": current_domain_active_ids,
            "cross_domain_donor_node_ids": donor_node_ids,
        },
        "historical_prefix_summary": prefix_history,
        "active_theory_nodes": active_nodes_summary,
        "conflict_diagnosis": diagnosis.to_dict() if hasattr(diagnosis, "to_dict") else asdict(diagnosis),
        "revision_blanket": (
            (blanket.to_dict() if hasattr(blanket, "to_dict") else asdict(blanket))
            if blanket is not None
            else None
        ),
    }

    if allow_concept_invention:
        active_concepts_list: list[dict[str, Any]] = []
        concept_map = (
            public_state.active_concept_index()
            if hasattr(public_state, "active_concept_index")
            else {}
        )
        for cid, c_obj in sorted((concept_map or {}).items()):
            c_dict = c_obj.to_dict() if hasattr(c_obj, "to_dict") else dict(c_obj)
            active_concepts_list.append(
                {
                    "concept_id": str(cid),
                    "version": int(c_dict.get("version", 1)),
                    "input_roles": list(c_dict.get("input_roles", ())),
                    "output_role": str(c_dict.get("output_role", "y")),
                    "body_ir": str(c_dict.get("body_ir", "")),
                    "parameter_names": list(c_dict.get("parameter_names", ())),
                    "parameter_values": {
                        str(k): round(float(v), 6)
                        for k, v in sorted((c_dict.get("parameter_values") or {}).items())
                    },
                    "dependency_concept_versions": {
                        str(k): int(v)
                        for k, v in sorted((c_dict.get("dependency_concept_versions") or {}).items())
                    },
                    "applicability_guard": list(c_dict.get("applicability_guard") or ()),
                    "epistemic_status": str(c_dict.get("epistemic_status", "active")),
                }
            )
        active_wh_list: list[dict[str, Any]] = []
        for wid, wh_obj in sorted((getattr(public_state, "wormholes", None) or {}).items()):
            wh_dict = wh_obj.to_dict() if hasattr(wh_obj, "to_dict") else dict(wh_obj)
            if wh_dict.get("epistemic_status") == "revoked":
                continue
            active_wh_list.append(
                {
                    "wormhole_id": str(wid),
                    "source_node_id": str(wh_dict.get("source_node_id", "")),
                    "target_node_id": str(wh_dict.get("target_node_id", "")),
                    "morphism_kind": str(wh_dict.get("morphism_kind", "")),
                    "input_mapping": deepcopy(wh_dict.get("input_mapping") or {}),
                    "output_mapping": deepcopy(wh_dict.get("output_mapping") or {}),
                    "epistemic_status": str(wh_dict.get("epistemic_status", "")),
                }
            )
        payload["active_concepts"] = active_concepts_list
        payload["active_wormholes"] = active_wh_list
        payload["allowed_expression_grammar"]["active_callable_concepts"] = [
            f"{c['concept_id']}({', '.join(c['input_roles'])})" for c in active_concepts_list
        ]

    if dialectical_context or generation_context or u4_empowered_context:
        payload.update(
            _build_u2_4_dialectical_sections(
                public_state=public_state,
                obs=obs,
                diagnosis=diagnosis,
                blanket=blanket,
                allow_concept_invention=allow_concept_invention,
                preview_domains=({obs.domain, *(o.domain for o in history)} if u4_empowered_context else None),
            )
        )
        # Engine-authored diagnosis / blanket payloads are deep-scrubbed of oracle-only keys (defence in depth).
        payload["conflict_diagnosis"] = _scrub_oracle_keys(payload["conflict_diagnosis"])
        payload["revision_blanket"] = _scrub_oracle_keys(payload["revision_blanket"])
        payload["schema_version"] = "u2_4_public_context_v4"
    if generation_context or u4_empowered_context:
        payload.update(_build_u3_generation_sections(public_state=public_state, obs=obs))
        payload["schema_version"] = "u3_public_context_v5"
    if u4_empowered_context:
        archived_nodes_summary: list[dict[str, Any]] = []
        for nd in (getattr(public_state, "nodes", None) or {}).values():
            if getattr(nd, "epistemic_status", "active") in {"limiting_case", "deprecated", "archived"}:
                archived_nodes_summary.append(
                    {
                        "node_id": nd.node_id,
                        "domain": nd.domain,
                        "layer_role": nd.layer_role,
                        "epistemic_status": nd.epistemic_status,
                        "epistemic_tier": str((nd.metadata or {}).get("epistemic_tier", "local_verified")),
                        "basis_terms": list(nd.basis_terms),
                        "scope_guard": list(nd.scope_guard),
                        "symbolic_mechanism": (nd.metadata or {}).get("symbolic_mechanism"),
                        "version": int(nd.version),
                    }
                )
        payload["u4_archived_living_tree_nodes"] = archived_nodes_summary[:32]
        payload["u4_direct_full_theory_allowed"] = u4_direct_full_theory_allowed is None or bool(u4_direct_full_theory_allowed)
        payload["schema_version"] = "u4_empowered_context_v6"

    return payload


def _concept_generation_view(c_obj: Any) -> dict[str, Any]:
    """Public U3 concept facets: parameter ownership, reference gauge, and introducing generation."""
    c_dict = c_obj.to_dict() if hasattr(c_obj, "to_dict") else dict(c_obj)
    meta = c_dict.get("metadata") if isinstance(c_dict.get("metadata"), dict) else {}
    intro = meta.get("introduced_generation", c_dict.get("introduced_generation", c_dict.get("origin_generation", 0)))
    gauge = c_dict.get("reference_gauge") if isinstance(c_dict.get("reference_gauge"), dict) else {}
    return {
        "concept_id": str(c_dict.get("concept_id", "")),
        "version": int(c_dict.get("version", 1)),
        "parameter_scopes": {str(k): str(v) for k, v in sorted((c_dict.get("parameter_scopes") or {}).items())},
        "reference_gauge": _scrub_oracle_keys(deepcopy(gauge)),
        "introduced_generation": int(intro) if isinstance(intro, (int, float)) and not isinstance(intro, bool) else 0,
        "lifecycle_state": str(c_dict.get("lifecycle_state", meta.get("lifecycle_state", "active"))),
        "scope_tier": str(c_dict.get("scope_tier", meta.get("scope_tier", "domain"))),
    }


def _build_u3_generation_sections(*, public_state: Any, obs: WorldObservation) -> dict[str, Any]:
    """Host-derived Stage U3 context: generation index, concept lineage facets, persistent public epistemic debt."""
    concept_map = public_state.active_concept_index() if hasattr(public_state, "active_concept_index") else {}
    lineage = [_concept_generation_view(c) for _, c in sorted((concept_map or {}).items())]
    persistent: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in getattr(public_state, "persistent_epistemic_debt", None) or ():
        clean = _sanitize_public_debt_item(item)
        if clean is None:
            continue
        key = json.dumps(clean, sort_keys=True)
        if key not in seen:
            seen.add(key)
            persistent.append(clean)
    gen = getattr(public_state, "generation_index", 0)
    revisable = sorted(
        {str(obl.domain) for obl in (public_state.obligations or {}).values() if int(obl.observation.step_index) <= int(obs.step_index)}
    )
    return {
        "generation_index": int(gen) if isinstance(gen, int) and not isinstance(gen, bool) else 0,
        "concept_lineage": lineage,
        "persistent_epistemic_debt": persistent,
        "revisable_historical_domains": revisable,
    }


_ORACLE_ONLY_KEYS: frozenset[str] = frozenset({"oracle_audit_metadata", "heldout_probes", "noise_std_hint"})


def _scrub_oracle_keys(value: Any) -> Any:
    """Recursively drop `FORBIDDEN_OBSERVATION_KEYS` and oracle-only keys from a JSON-like structure."""
    forbidden = {str(k) for k in FORBIDDEN_OBSERVATION_KEYS} | _ORACLE_ONLY_KEYS
    if isinstance(value, dict):
        return {k: _scrub_oracle_keys(v) for k, v in value.items() if str(k) not in forbidden}
    if isinstance(value, list):
        return [_scrub_oracle_keys(v) for v in value]
    return value


_PUBLIC_DEBT_SCALAR_TYPES = (str, int, float, bool, type(None))


def _sanitize_public_debt_item(item: Any) -> dict[str, Any] | None:
    """Keep only JSON-primitive, non-oracle fields of an engine-reported epistemic-debt record."""
    if not isinstance(item, dict):
        return None
    forbidden = {str(k) for k in FORBIDDEN_OBSERVATION_KEYS} | _ORACLE_ONLY_KEYS
    clean: dict[str, Any] = {}
    for key, val in sorted(item.items(), key=lambda kv: str(kv[0])):
        k = str(key)
        if k in forbidden:
            continue
        if isinstance(val, float):
            clean[k] = round(val, 6) if math.isfinite(val) else None
        elif isinstance(val, _PUBLIC_DEBT_SCALAR_TYPES):
            clean[k] = val
        elif isinstance(val, (list, tuple)) and all(isinstance(v, _PUBLIC_DEBT_SCALAR_TYPES) for v in val):
            clean[k] = [round(v, 6) if isinstance(v, float) and math.isfinite(v) else v for v in val]
    return clean or None


def _effective_public_wormhole_status(public_state: Any, wh_obj: Any) -> str:
    eff = getattr(public_state, "_effective_wormhole_status", None)
    if callable(eff):
        try:
            return str(eff(wh_obj))
        except (KeyError, TypeError, ValueError):
            pass
    return str(getattr(wh_obj, "epistemic_status", "") or "")


def _node_called_concept_ids(node: Any, concept_ids: set[str]) -> list[str]:
    if not concept_ids:
        return []
    texts = [str(t) for t in (getattr(node, "basis_terms", None) or [])]
    sym = (getattr(node, "metadata", None) or {}).get("symbolic_mechanism")
    if isinstance(sym, dict) and sym.get("expression"):
        texts.append(str(sym["expression"]))
    blob = " ".join(texts)
    return sorted(cid for cid in concept_ids if f"{cid}(" in blob)


def _build_u2_4_dialectical_sections(
    *,
    public_state: Any,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    blanket: RevisionBlanketResult | None,
    allow_concept_invention: bool,
    preview_domains: set[str] | None = None,
) -> dict[str, Any]:
    """Host-derived, prefix-causal U2.4 context: domain coverage, debt, inspection scope, wormhole status."""
    concept_map = public_state.active_concept_index() if hasattr(public_state, "active_concept_index") else {}
    concept_ids = {str(c) for c in (concept_map or {})}

    # 1. Per-domain public coverage summary (pure statistics of public prefix obligations + current batch).
    dom_rows: dict[str, dict[str, Any]] = {}
    hist_obs = [
        obl.observation
        for obl in (public_state.obligations or {}).values()
        if int(obl.observation.step_index) <= int(obs.step_index) and obl.observation.evidence_id != obs.evidence_id
    ]
    if preview_domains is not None:
        hist_obs.sort(key=_u5_batch_content)
    status_by_eid = {str(eid): str(obl.epistemic_status) for eid, obl in (public_state.obligations or {}).items()}
    for h_obs in [*hist_obs, obs]:
        if preview_domains is not None and h_obs.domain not in preview_domains:
            continue
        entry = dom_rows.setdefault(
            h_obs.domain,
            {"domain": h_obs.domain, "feature_names": list(h_obs.feature_names), "x_cols": {}, "y": [], "batches": []},
        )
        x_arr = np.asarray(h_obs.x_rows, dtype=float).reshape(len(h_obs.x_rows), len(h_obs.feature_names))
        for j, fname in enumerate(h_obs.feature_names):
            entry["x_cols"].setdefault(fname, []).extend(x_arr[:, j].tolist())
        entry["y"].extend(float(v) for v in h_obs.y_values)
        entry["batches"].append(
            {
                "evidence_id": h_obs.evidence_id,
                "step_index": int(h_obs.step_index),
                "n_rows": len(h_obs.x_rows),
                "is_current": h_obs.evidence_id == obs.evidence_id,
                "epistemic_status": "current" if h_obs.evidence_id == obs.evidence_id else status_by_eid.get(h_obs.evidence_id, ""),
            }
        )
    active_by_domain: dict[str, list[Any]] = {}
    for nd in public_state.active_nodes():
        if nd.layer_role == "concept":
            continue
        active_by_domain.setdefault(str(nd.domain), []).append(nd)
    historical_domain_summary: list[dict[str, Any]] = []
    for dom in sorted(dom_rows):
        entry = dom_rows[dom]
        ys = np.asarray(entry["y"], dtype=float)
        nodes = active_by_domain.get(dom, [])
        historical_domain_summary.append(
            {
                "domain": dom,
                "feature_names": entry["feature_names"],
                "n_batches": len(entry["batches"]),
                "n_rows": int(ys.size),
                "feature_ranges": {
                    f: [round(float(np.min(v)), 6), round(float(np.max(v)), 6)] for f, v in sorted(entry["x_cols"].items())
                },
                "y_range": [round(float(np.min(ys)), 6), round(float(np.max(ys)), 6)] if ys.size else None,
                "batches": (
                    entry["batches"][-1:] if preview_domains is not None
                    else sorted(entry["batches"], key=lambda b: (b["step_index"], b["evidence_id"]))
                ),
                "active_node_ids": sorted(str(nd.node_id) for nd in nodes),
                "called_concepts": sorted({cid for nd in nodes for cid in _node_called_concept_ids(nd, concept_ids)}),
            }
        )

    # 2. Wormholes with explicit validated vs candidate status (`Rebind != Revalidate`).
    wormholes_v4: list[dict[str, Any]] = []
    validated_ids: list[str] = []
    candidate_ids: list[str] = []
    for wid, wh_obj in sorted((getattr(public_state, "wormholes", None) or {}).items()):
        status = _effective_public_wormhole_status(public_state, wh_obj)
        if status == "revoked":
            continue
        wh_dict = wh_obj.to_dict() if hasattr(wh_obj, "to_dict") else dict(wh_obj)
        verification_state = "validated" if status == "validated" else "candidate"
        (validated_ids if verification_state == "validated" else candidate_ids).append(str(wid))
        wormholes_v4.append(
            {
                "wormhole_id": str(wid),
                "source_node_id": str(wh_dict.get("source_node_id", "")),
                "target_node_id": str(wh_dict.get("target_node_id", "")),
                "morphism_kind": str(wh_dict.get("morphism_kind", "")),
                "input_mapping": deepcopy(wh_dict.get("input_mapping") or {}),
                "output_mapping": deepcopy(wh_dict.get("output_mapping") or {}),
                "epistemic_status": status,
                "verification_state": verification_state,
            }
        )

    # 3. Epistemic debt: host-public debt derived from the prefix ledger + sanitized engine-reported debt.
    debt: list[dict[str, Any]] = []
    for eid, obl in sorted((public_state.obligations or {}).items()):
        if int(obl.observation.step_index) > int(obs.step_index) or str(eid) == obs.evidence_id:
            continue
        if str(obl.epistemic_status) in {"unresolved", "refuted"}:
            debt.append(
                {
                    "kind": "explanation",
                    "evidence_id": str(eid),
                    "domain": str(obl.domain),
                    "status": str(obl.epistemic_status),
                }
            )
    for wid in candidate_ids:
        debt.append({"kind": "identification", "wormhole_id": wid, "status": "candidate_unverified"})
    engine_debt_sources: list[Any] = []
    for src in (
        getattr(diagnosis, "epistemic_debt", None),
        (getattr(diagnosis, "diagnostics", None) or {}).get("epistemic_debt") if isinstance(getattr(diagnosis, "diagnostics", None), dict) else None,
        getattr(public_state, "epistemic_debt", None),
    ):
        if isinstance(src, (list, tuple)):
            engine_debt_sources.extend(src)
    seen_debt = {json.dumps(d, sort_keys=True) for d in debt}
    for item in engine_debt_sources:
        clean = _sanitize_public_debt_item(item)
        if clean is None:
            continue
        key = json.dumps(clean, sort_keys=True)
        if key not in seen_debt:
            seen_debt.add(key)
            debt.append({"source": "host_engine", **clean})

    # 4. Inspection (broad epistemic scope) vs verification (strict executed-dependency closure) split.
    def _blanket_list(attr: str) -> list[str]:
        if blanket is None:
            return []
        return sorted(str(x) for x in (getattr(blanket, attr, None) or []))

    sections: dict[str, Any] = {
        "historical_domain_summary": historical_domain_summary,
        "active_wormholes": wormholes_v4,
        "wormhole_status_summary": {"validated": validated_ids, "candidate": candidate_ids},
        "epistemic_debt": debt,
        "inspection_scope": {
            "b_inspect_nodes": _blanket_list("b_inspect_nodes"),
            "b_verify_nodes": _blanket_list("b_verify_nodes"),
        },
    }
    if not allow_concept_invention:
        sections["active_concepts"] = []
    return sections


@functools.lru_cache(maxsize=64)
def _compile_forbidden_token_patterns(tokens: tuple[str, ...]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Compile exact case-insensitive alphanumeric-boundary regexes once per immutable token tuple (`P2-02`)."""
    return tuple(
        (tok, re.compile(r"(?<![a-z0-9])" + re.escape(tok) + r"(?![a-z0-9])", re.IGNORECASE))
        for tok in dict.fromkeys(tokens)
        if tok
    )


def verify_sandbox_isolation(
    sandbox_dir: Path,
    *,
    current_step_index: int,
    extra_forbidden_strings: tuple[str, ...] = (),
) -> None:
    """Cryptographically and structurally verify `/tmp` sandbox contains ZERO repo links or leaked secrets."""
    resolved = sandbox_dir.resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    if not str(resolved).startswith(str(tmp_root) + os.sep):
        raise AssertionError(f"Sandbox {resolved} is not isolated under temp root {tmp_root}")
    if str(_REPO_ROOT.resolve()) in str(resolved):
        raise AssertionError(f"Sandbox {resolved} overlaps repository root {_REPO_ROOT}")

    entries = list(sandbox_dir.iterdir())
    names = {p.name for p in entries}
    if names != _EXPECTED_SANDBOX_FILES:
        raise AssertionError(f"Unexpected files in isolated sandbox: {sorted(names)} != {sorted(_EXPECTED_SANDBOX_FILES)}")

    always_forbidden_tokens = (
        *FORBIDDEN_OBSERVATION_KEYS,
        str(_REPO_ROOT),
        str(_REPO_ROOT.resolve()),
        "Asumption Agent",
        "m11_benchmark_worlds",
        "oracle_audit_metadata",
        "heldout_probes",
        "noise_std_hint",
        "sparse_underdetermined",
        "multidomain_transfer",
        "shared_premise_refutation",
        "delayed_retroactive",
        "negative_control",
        "donor_deleted",
        "donor_corrupted",
        *extra_forbidden_strings,
    )
    # Natural scientific/mechanism identifiers must NEVER appear in host-supplied
    # prompts, schemas, sandbox paths, or observation/history inputs, but an
    # autonomous proposer may legitimately invent a concept named e.g.
    # `c_exp_saturation` on step t and see its own accepted concept/theory state
    # echoed back on step t+1.
    host_input_only_forbidden_tokens = (
        "damped_oscillator",
        "linear_noise",
        "exp_sat",
        "undamped_wave",
    )

    for tok in (*always_forbidden_tokens, *host_input_only_forbidden_tokens):
        if tok and tok in str(resolved):
            raise AssertionError(f"Zero-leakage canary triggered: token {tok!r} found in sandbox path {resolved}")

    always_patterns = _compile_forbidden_token_patterns(tuple(always_forbidden_tokens))
    all_file_patterns = _compile_forbidden_token_patterns((*always_forbidden_tokens, *host_input_only_forbidden_tokens))

    for entry in entries:
        if entry.is_symlink() or entry.is_dir():
            raise AssertionError(f"Forbidden symlink or subdirectory in sandbox: {entry}")
        content = entry.read_text(encoding="utf-8")
        patterns_for_file = always_patterns if entry.name == "public_context.json" else all_file_patterns
        for tok, pat in patterns_for_file:
            if pat.search(content):
                raise AssertionError(f"Zero-leakage canary triggered: token {tok!r} found in {entry.name}")

    pub = json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8"))
    # Scan strictly host-authored slices of `public_context.json` against
    # `host_input_only_forbidden_tokens` while allowing LLM-authored prior state
    # (`active_theory_nodes`, `active_concepts`, `active_wormholes`, node IDs).
    _llm_state_keys = {
        "active_theory_nodes",
        "active_concepts",
        "active_wormholes",
        "routing_hints",
        "conflict_diagnosis",
        "revision_blanket",
        # U2.4 (`dialectical_context=True`) slices echo node / concept / wormhole IDs the proposer authored.
        "historical_domain_summary",
        "wormhole_status_summary",
        "epistemic_debt",
        "inspection_scope",
        # U3 (`generation_context=True`) slices also echo proposer-authored concept identifiers.
        "concept_lineage",
        "persistent_epistemic_debt",
        "revisable_historical_domains",
        # U4 (`u4_empowered_context=True`) archived living-tree nodes echo proposer-authored expressions/IDs.
        "u4_archived_living_tree_nodes",
    }
    host_pub_slice: dict[str, Any] = {}
    for k, v in pub.items():
        if k in _llm_state_keys:
            continue
        if k == "allowed_expression_grammar" and isinstance(v, dict):
            host_pub_slice[k] = {gk: gv for gk, gv in v.items() if gk != "active_callable_concepts"}
        elif k == "context_selection_manifest" and isinstance(v, dict):
            host_pub_slice[k] = {
                key: value for key, value in v.items()
                if key not in {"selected_node_ids", "selected_wormhole_ids"}
            }
        else:
            host_pub_slice[k] = v
    if isinstance(pub.get("conflict_diagnosis"), dict):
        host_pub_slice["conflict_kind"] = pub["conflict_diagnosis"].get("conflict_kind")
    if isinstance(pub.get("revision_blanket"), dict):
        host_pub_slice["conflict_evidence_id"] = pub["revision_blanket"].get("conflict_evidence_id")
    host_pub_serialized = json.dumps(host_pub_slice, ensure_ascii=False)
    host_pub_lower = host_pub_serialized.lower()
    for tok in host_input_only_forbidden_tokens:
        if tok and tok.lower() in host_pub_lower:
            raise AssertionError(f"Zero-leakage canary triggered: token {tok!r} found in host public_context.json")

    for hist_item in pub.get("historical_prefix_summary", []):
        if int(hist_item["step_index"]) > int(current_step_index):
            raise AssertionError(
                f"Temporal prefix violation in public_context.json: {hist_item['step_index']} > {current_step_index}"
            )


def _build_u2_4_dialectical_instructions(max_patches: int, *, allow_concept_invention: bool) -> str:
    """Neutral Stage U2.4 proposer prompt: no task-family, mechanism, or functional-form hints of any kind."""
    txt = (
        "You are an isolated scientific hypothesis proposer for the Hegel Machine.\n"
        "You operate in a strict zero-tool, read-only sandbox containing ONLY `public_context.json`,\n"
        "`patch_schema.json`, and these instructions. Return JSON matching `patch_schema.json` exactly.\n\n"
        "A. WHAT THE HOST DOES WITH YOUR OUTPUT:\n"
        "   - The host fits every numeric parameter itself (bounded least squares), re-verifies EVERY historical\n"
        "     observation in `historical_prefix_summary` plus `current_observation` against its own `tolerance`,\n"
        "     rejects any candidate that breaks even one of them, and ranks survivors by a single description-length\n"
        "     score (theory size in bits + residual code length in bits). Simpler theories that explain everything win.\n"
        f"   - Emit a ranked portfolio of 1 to {max_patches} complementary candidates, simplest first. Never hardcode\n"
        "     fitted floating-point weights.\n\n"
        "B. EXPLAIN THE WHOLE HISTORY, NOT ONLY THE CURRENT BATCH:\n"
        "   - Inspect `historical_domain_summary`: it lists, per domain, the feature ranges and batches observed so far\n"
        "     and which active nodes / concepts currently explain them.\n"
        "   - If `current_observation` extends a driver feature beyond the range previously seen in its domain and the\n"
        "     current explanation fails there, first look for ONE law that explains the new regime AND every earlier\n"
        "     batch of that domain within tolerance. Earlier simple fits may be limiting cases of that law over a\n"
        "     narrow range. Propose it as `Generalize` (existing domain). Use a guarded `Specialize` only if the public\n"
        "     data show a genuine sharp boundary that no single smooth law can explain.\n"
        "   - Other domains whose observed driver range was narrow may obey the same law; their present simple fits can\n"
        "     also be limiting cases. Never merge domains whose public data contradict a shared form; the host rejects\n"
        "     any merge that breaks a historical tolerance.\n"
        "   - On zero-mean scatter around an already accurate explanation over the SAME driver range, prefer `NoChange`\n"
        "     (`patches: []`) over adding terms.\n\n"
        "C. ROUTING:\n"
        "   - Brand-new domain (`routing_hints.current_domain_active_node_ids` is empty): if `Unify` is allowed and a node\n"
        "     in `routing_hints.cross_domain_donor_node_ids` is qualitatively compatible (especially with few rows), emit\n"
        "     `Unify` with `target_node_ids: [\"<donor_node_id>\"]` and ALL structure fields empty/null. Otherwise emit a\n"
        "     `Specialize` with `target_node_ids: []`, a wide `proposed_guard` on the driver feature, and a symbolic law.\n"
        "   - Existing domain: `Generalize` candidates use `target_node_ids: <current_domain_active_node_ids>`,\n"
        "     `proposed_guard: null`, `basis_terms: []`. A shared node with `domain == \"*\"` covering this domain can be\n"
        "     recalibrated with `AncestorReweight` (structure fields empty). With `is_interventional: true`, prefer\n"
        "     `Reground` with expressions that exclude `intervened_var`.\n\n"
        "D. SYMBOLIC DISCIPLINE:\n"
        "   - Use only operators and functions listed in `allowed_expression_grammar`. Parameter names must never shadow\n"
        "     a feature name; use neutral names such as `A`, `B`, `c0`, `k1`, `k2`.\n"
        "   - Every parameter in `linear_parameters` / `nonlinear_parameters` must appear in `proposed_expression`;\n"
        "     linear parameters enter strictly affinely; give finite `[low, high]` bounds for every nonlinear parameter.\n"
        "   - Check behaviour as the driver approaches zero and at its largest observed values before omitting an offset\n"
        "     `+ c0`; list the parsimonious form first and the more general form second.\n"
        "   - `basis_terms` must be `[]` whenever `proposed_expression` is non-null. ALWAYS set\n"
        "     `requested_dependencies: []` and `feature_role_map: []` unless referencing real active node IDs / aliases.\n\n"
        "E. WORMHOLES AND OPEN DEBT:\n"
        "   - In `active_wormholes`, `verification_state: \"validated\"` links were re-verified by the host;\n"
        "     `\"candidate\"` links are unverified hypotheses and must not be treated as established.\n"
        "   - `epistemic_debt` lists open explanation / identification gaps the host has detected; resolving them with a\n"
        "     single coherent theory is preferred over patching each one separately.\n"
    )
    if allow_concept_invention:
        txt += (
            "\nF. REUSABLE CONCEPTS (`InventOperator`):\n"
            "   - When one law plausibly governs several domains, express it ONCE as a reusable concept and call it from\n"
            "     each domain with per-domain affine input/output adaptation (e.g. `A * c_new(k1 * x) + c0`). Emit an\n"
            "     `InventOperator` patch with a non-null `concept_spec`: `concept_id` (valid identifier, not a builtin or\n"
            "     grammar function), canonical ordered `input_roles` (`[\"__a0\"]`, `[\"__a0\", \"__a1\"]`, ...),\n"
            "     `output_role: \"y\"`, and `body_ir` over `input_roles`, `parameter_names`, grammar functions, and active\n"
            "     concepts from `active_concepts` (list each called concept in `dependency_concept_versions`).\n"
            "   - To revise an active concept that new data contradicts, re-emit the SAME `concept_id` with an upgraded\n"
            "     `body_ir`; the host re-verifies every dependent concept and domain before accepting it.\n"
            "   - Leave provenance to the host: it records which observations support each concept. Set\n"
            "     `concept_spec: null` on ordinary patches.\n"
        )
    return txt + "\nReturn valid JSON matching the output schema."


def _build_u3_generation_instructions(max_patches: int, *, allow_concept_invention: bool) -> str:
    """Stage U3 prompt = neutral U2.4 prompt + exact `G1-G3` host semantics (no task or mechanism hints)."""
    base = _build_u2_4_dialectical_instructions(max_patches, allow_concept_invention=allow_concept_invention)
    base = base.removesuffix("\nReturn valid JSON matching the output schema.")
    txt = (
        "\nG. GENERATIONS, HISTORICAL REVISION AND ATOMIC GROUPS:\n"
        "   - `generation_index` counts completed generations of this theory. Concepts in `concept_lineage` with an earlier\n"
        "     `introduced_generation` are vocabulary established by previous generations; reuse them before inventing new\n"
        "     ones. `persistent_epistemic_debt` lists gaps carried over from earlier generations.\n"
        "   - To revise an EARLIER domain (one listed in `revisable_historical_domains`) set `domain` to that domain id, or\n"
        "     to `\"*\"` for a shared concept-level revision. The host fits only on that domain's public history; never use a\n"
        "     variable that is not in that domain's `feature_names`.\n"
        "   - `compound_group_id`: `null` for an ordinary independent candidate. Give several patches the same non-empty id\n"
        "     to have them compiled together as ONE candidate (for example, one patch defines a new concept and another\n"
        "     calls it). Keep every member of a group within the `max_patches` limit; if any member is invalid or truncated,\n"
        "     that entire group is rejected atomically while other intact groups and ungrouped patches compete independently.\n"
    )
    if allow_concept_invention:
        txt += (
            "\nH. CALLING AND REVISING ACTIVE CONCEPTS:\n"
            "   - Call an active concept on observed features with domain-owned adaptation, e.g.\n"
            "     `A * c_id(s * x) + c0` with `linear_parameters: [\"A\", \"c0\"]` and `s` in `nonlinear_parameters` with bounds.\n"
            "     Domain-owned parameters never change the concept for other domains.\n"
            "   - `parameter_scopes` marks each concept parameter as `shared` (one value across all callers), `domain` (one per\n"
            "     calling domain) or `instance` (one per batch). `reference_gauge` names the domain whose input and output\n"
            "     scales are pinned to 1.0, so other domains' scales are measured relative to it.\n"
            "   - Revising an active concept: emit `InventOperator` with the SAME `concept_id` and compatible `input_roles`.\n"
            "     The host records your requested operation and normalizes it: unchanged `body_ir` -> parameter-only\n"
            "     re-fit; changed `body_ir` -> structural revision re-verified jointly across ALL callers. It is rejected if\n"
            "     the arm lacks that authority or the signature/arity changes (use a new `concept_id` for a different signature).\n"
        )
    return base + txt + "\nReturn valid JSON matching the output schema."


def _build_u4_empowered_instructions(max_patches: int, *, allow_concept_invention: bool) -> str:
    """Stage U4 empowered proposer prompt: full living-tree reuse + Direct Full-Theory composite fallback (no hints)."""
    base = _build_u3_generation_instructions(max_patches, allow_concept_invention=allow_concept_invention)
    base = base.removesuffix("\nReturn valid JSON matching the output schema.")
    txt = (
        "\nI. EMPOWERED FULL-THEORY & SELECTIVE REVISION (`U4`):\n"
        "   - When `u4_direct_full_theory_allowed` is true, Direct Full-Theory composite proposals are available.\n"
        "     Whenever public history reveals a clean mechanism across one or more domains, you may emit a complete\n"
        "     atomic multi-domain group using a shared `compound_group_id` (e.g. one shared `InventOperator` plus\n"
        "     all affected domain bindings/local exceptions in ONE candidate transaction), competing directly against\n"
        "     simpler single-domain patches.\n"
        "   - Selective shared revision: when a domain already bound to an active shared concept `c_id` enters a wider\n"
        "     regime where `c_id` fails, include an `InventOperator` candidate revising `c_id` (same `concept_id`,\n"
        "     upgraded `body_ir` that conservatively reduces to the prior law on narrow-range sibling batches; set\n"
        "     `proposed_expression: null` if the domain already calls `c_id`) alongside any domain-local `Generalize`\n"
        "     candidate. The host re-verifies every dependent domain in the revision blanket automatically—rejecting\n"
        "     the shared revision if any sibling contradicts it, and selectively propagating `c_id` to consistent\n"
        "     siblings while leaving unrelated domains untouched. In `concept_spec.parameter_constraints`, leave linear\n"
        "     coefficients unbounded (or symmetric around zero) so reference-gauge sign flips across callers are never\n"
        "     blocked, and use wide bounds for nonlinear scale/threshold parameters in canonical input coordinates.\n"
        "     Use a local `Specialize` fork when a domain exhibits a genuine domain-specific exception, and never merge\n"
        "     domains whose public evidence disagrees.\n"
        "   - Historical re-emergence & drift: inspect `u4_archived_living_tree_nodes` for previously superseded laws that\n"
        "     may re-emerge. Both piecewise threshold/hinge terms via `maximum(...)`/`minimum(...)` and explicit dependence\n"
        "     on observed context/time variables (or `proposed_guard` windows) are allowed whenever supported by public data.\n"
    )
    return base + txt + "\nReturn valid JSON matching the output schema."


def _build_proposer_system_instructions(
    max_patches: int,
    *,
    allow_concept_invention: bool = False,
    dialectical_context: bool = False,
    generation_context: bool = False,
    u4_empowered_context: bool = False,
) -> str:
    if u4_empowered_context:
        return _build_u4_empowered_instructions(max_patches, allow_concept_invention=allow_concept_invention)
    if generation_context:
        return _build_u3_generation_instructions(max_patches, allow_concept_invention=allow_concept_invention)
    if dialectical_context:
        return _build_u2_4_dialectical_instructions(max_patches, allow_concept_invention=allow_concept_invention)
    base_txt = (
        "You are an isolated mathematical physics hypothesis proposer for the Hegel Machine.\n"
        "You operate in a strict zero-tool, read-only sandbox containing ONLY `public_context.json`.\n\n"
        "EXACT `TheoryPatch` STRUCTURAL & SCIENTIFIC RULES (host verifier rejects any violation!):\n"
        f"1. RANKED HYPOTHESIS PORTFOLIO (up to {max_patches} patches): Whenever resolving a systematic contradiction,\n"
        f"   emit a diverse portfolio of 2 to {max_patches} complementary candidate `TheoryPatch` items (NEVER gamble on\n"
        "   a single brittle guess!). Order candidates from most parsimonious (simplest zero-intercept/zero-phase form\n"
        "   when plausible) to general (including affine baseline offset `+ c0` and phase/drift terms). The host fits\n"
        "   parameters via exact bounded least-squares, rejects any hypothesis whose RMSE exceeds `tolerance` or violates\n"
        "   `ConservativeExtensionCert`, and selects the minimum-MDL surviving hypothesis!\n"
        "2. BOUNDARY & ASYMPTOTE CHECK (`x -> 0` and large `x` in `historical_prefix_summary` + `current_observation`):\n"
        "   - Inspect `y` near `x ≈ 0` and the mean/tail of `y` at large `x` BEFORE omitting `+ c0` or phase `+ phi`:\n"
        "     * If `y` near `x ≈ 0` is non-zero OR oscillatory data fluctuates around a non-zero mean, you MUST include\n"
        "       an affine offset `+ c0` (in `linear_parameters`) AND phase freedom (e.g.\n"
        "       `A * exp(-k_rate * x) * sin(omega * x + phi) + c0` with `linear_parameters: [\"A\", \"c0\"]`,\n"
        "       `nonlinear_parameters: [\"k_rate\", \"omega\", \"phi\"]`, OR linear sine-cosine pair\n"
        "       `A_s * exp(-k_rate * x) * sin(omega * x) + A_c * exp(-k_rate * x) * cos(omega * x) + c0`).\n"
        "       Omitting `+ c0` or phase on offset/phase-shifted waves leaves RMSE >> `tolerance` and gets REJECTED!\n"
        "     * If `y` passes cleanly through `(0, 0)` (`y ≈ 0` as `x -> 0`), place the parsimonious zero-intercept law\n"
        "       FIRST (e.g. `A * (1.0 - exp(-k_rate * x)) + slope_b * x`, `A * (1.0 - exp(-k_rate * x))`, or\n"
        "       `A * sin(omega * x)` WITHOUT redundant `+ c0`) to preserve MDL parsimony and sparse transfer conditioning,\n"
        "       and include a `+ c0` / more general backup candidate second!\n"
        "3. CASE A — `routing_hints.current_domain_active_node_ids` is EMPTY (brand-new domain):\n"
        "   - Option A1 (Cross-domain donor transfer, PREFERRED when `Unify` is in `allowed_operations` and a donor in\n"
        "     `routing_hints.cross_domain_donor_node_ids` is qualitatively compatible with `current_observation`,\n"
        "     especially when `current_observation` has sparse `n <= 8` rows!): emit ONLY `Unify` patch(es) with\n"
        "     `target_node_ids: [\"<donor_node_id>\"]` and ALL structure fields empty/null:\n"
        "     `proposed_expression: null`, `basis_terms: []`, `proposed_guard: null`, `linear_parameters: []`,\n"
        "     `nonlinear_parameters: []`, `parameter_constraints: []`, `requested_dependencies: []`, `feature_role_map: []`.\n"
        "     (Do NOT emit overparameterized 5-parameter local `Specialize` patches on `n <= 6` rows when a compatible\n"
        "     donor exists, and NEVER unify qualitatively incompatible physics such as monotone saturation vs wave!)\n"
        "   - Option A2 (Local symbolic mechanism when no compatible donor exists, or when `n >= 8`): emit `Specialize` with\n"
        "     `target_node_ids: []` and a wide valid `proposed_guard` on the driver feature\n"
        "     (e.g. `[{\"field\": \"<driver_feature>\", \"op\": \">=\", \"value\": -1000.0}]`), plus `proposed_expression`,\n"
        "     `linear_parameters`, `nonlinear_parameters`, and `parameter_constraints`.\n"
        "4. CASE B — `routing_hints.current_domain_active_node_ids` is NON-EMPTY (existing domain):\n"
        "   - Shared universal node recalibration: if an active node with `domain == \"*\"` covers `current_observation.domain`\n"
        "     and `AncestorReweight` is in `allowed_operations`, emit `AncestorReweight` FIRST with\n"
        "     `target_node_ids: [\"<shared_node_id>\"]` and ALL structure fields empty/null!\n"
        "   - Interventional refutation (`current_observation.is_interventional` is `true`): if `Reground` is in\n"
        "     `allowed_operations`, emit `Reground` with `target_node_ids: <current_domain_active_node_ids>`,\n"
        "     `proposed_guard: null`, and invariant causal expression(s) excluding `intervened_var` (e.g. `A * z + c0` and `A * z`).\n"
        "   - Observational regime expansion (`is_interventional` is `false`):\n"
        "     * If `Generalize` is in `allowed_operations`: emit 2–3 `Generalize` candidates with\n"
        "       `target_node_ids: <current_domain_active_node_ids>`, `proposed_guard: null`, `basis_terms: []`, unifying\n"
        "       both `historical_prefix_summary` (in this domain) and `current_observation`.\n"
        "     * If `Generalize` is NOT in `allowed_operations` (`WormholeDAG` or `EqualExprLocal`): emit 2–3 `Specialize`\n"
        "       candidates with `target_node_ids: [\"<one_active_id_in_domain>\"]` and a non-null `proposed_guard`\n"
        "       (e.g. `[{\"field\": \"<driver_feature>\", \"op\": \">=\", \"value\": <min_x_in_current_obs>}]`).\n"
        "5. SYMBOLIC PARAMETER & ANTI-OVERFITTING DISCIPLINE:\n"
        "   - NEVER use a parameter name that matches/shadows any feature name in `current_observation.feature_names`.\n"
        "     Use clear names such as `A`, `A_s`, `A_c`, `c0`, `slope_b`, `k_rate`, `omega`, `phi`.\n"
        "   - EVERY parameter in `linear_parameters` and `nonlinear_parameters` MUST appear in `proposed_expression`.\n"
        "   - `linear_parameters` MUST enter `proposed_expression` strictly affinely (NEVER multiply two linear\n"
        "     parameters together! Write `A * (1.0 - exp(-k_rate * x)) + slope_b * x`, NOT `A * (1 - exp(...) + b*x)`).\n"
        "   - Provide finite numeric `[low, high]` bounds in `parameter_constraints` for EVERY nonlinear parameter\n"
        "     (e.g. `k_rate` in `[0.01, 6.0]`, `omega` in `[0.3, 6.0]`, `phi` in `[-3.15, 3.15]`).\n"
        "   - `basis_terms` MUST be `[]` whenever `proposed_expression` is non-null.\n"
        "   - CRITICAL SCHEMA FIELDS: ALWAYS set `requested_dependencies: []` and `feature_role_map: []`!\n"
        "     `requested_dependencies` expects `TheoryNode` IDs (putting observed feature names like `\"u_0\"` or `\"q_1\"`\n"
        "     there causes immediate host rejection!), and `feature_role_map` must be `[]` whenever `proposed_expression`\n"
        "     writes observed `feature_names` directly!\n"
        "   - On pure zero-mean white noise around an already accurate linear/simple model over the SAME `x` range,\n"
        "     prefer `NoChange` (`patches: []`) rather than overfitting nonlinear terms!\n"
    )
    if not allow_concept_invention:
        return base_txt + "Return valid JSON matching the output schema."

    u2_txt = (
        "6. STAGE U2 REUSABLE SCIENTIFIC CONCEPT INVENTION, HIGHER-ORDER COMPOSITION & DIALECTICAL CONCEPT REVISION:\n"
        "   - Inspect `active_concepts` and `active_wormholes` in `public_context.json`!\n"
        "   - When `InventOperator` is in `allowed_operations` and data exhibits a reusable nonlinear/transcendental\n"
        "     scientific kernel (or a composite higher-order kernel built on an active base concept `c_id` in\n"
        "     `active_concepts`!), emit an `InventOperator` patch with a non-null `concept_spec`:\n"
        "       * `concept_id`: valid identifier (e.g. `\"c_kernel\"` or `\"c_mod\"`; NOT a builtin/math primitive).\n"
        "       * `input_roles`: canonical ordered input slots `[\"__a0\"]` or `[\"__a0\", \"__a1\"]`.\n"
        "       * `output_role`: `\"y\"`.\n"
        "       * `body_ir`: canonical expression over `input_roles`, `parameter_names`, base math primitives\n"
        "         (`sin, cos, tanh, exp, log1p, sqrt, abs`), AND active lower-order concepts `c_id(__a0)` when\n"
        "         constructing `C_2(C_1(__a0), __a1)` (listing `[{\"concept_id\": c_id, \"version\": v}]`\n"
        "         in `dependency_concept_versions`!).\n"
        "       * Pair `concept_spec` with `proposed_expression` calling the concept on observed features (e.g.\n"
        "         `A * c_kernel(x_0) + c0` with `linear_parameters: [\"A\", \"c0\"]`), OR set `concept_spec: null`\n"
        "         on ordinary patches that do not invent/revise a concept.\n"
        "   - CONCEPT REVISION (`C_1 -> C_1'`): When new regime data contradicts an existing concept `c_id` in\n"
        "     `active_concepts` (revealing an unseen higher-regime structural or parametric shift shared across domains),\n"
        "     emit an `InventOperator` or `Generalize` patch revising `concept_spec` with the SAME `concept_id`\n"
        "     and upgraded `body_ir` so the host blanket propagates `c_id` v1 -> v2 across all dependent composite\n"
        "     concepts `C_2(c_id)` and peer domains! Conversely, if two domains genuinely obey incompatible physics,\n"
        "     keep `concept_spec: null` and specialize locally without corrupting the donor concept!\n"
    )
    return base_txt + u2_txt + "Return valid JSON matching the output schema."


def compute_prompt_schema_digest(
    allowed_operations: tuple[str, ...] | list[str] | None = None,
    *,
    allow_concept_invention: bool = True,
    dialectical_context: bool = True,
    generation_context: bool = False,
    u4_empowered_context: bool = False,
    max_patches: int = 4,
    context_policy_version: str = LEGACY_CONTEXT_POLICY_VERSION,
    proposal_context_token_budget: int = DEFAULT_PROPOSAL_CONTEXT_TOKEN_BUDGET,
) -> str:
    """64-hex SHA-256 binding the exact proposer instructions + output schema + public-context schema version (`G5`)."""
    if context_policy_version not in _SUPPORTED_CONTEXT_POLICY_VERSIONS:
        raise ValueError(f"Unsupported context_policy_version={context_policy_version!r}")
    ops = (
        tuple(allowed_operations)
        if allowed_operations is not None
        else allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=allow_concept_invention)
    )
    generation_context = generation_context or u4_empowered_context
    ctx_version = (
        "u4_empowered_context_v6" if u4_empowered_context else "u3_public_context_v5"
        if generation_context
        else "u2_4_public_context_v4"
        if dialectical_context
        else ("u2_3_public_context_v3" if allow_concept_invention else "m11_3_public_context_v2")
    )
    payload: dict[str, Any] = {
        "instructions": _build_proposer_system_instructions(
            max_patches,
            allow_concept_invention=allow_concept_invention,
            dialectical_context=dialectical_context,
            generation_context=generation_context,
            u4_empowered_context=u4_empowered_context,
        ),
        "patch_schema": build_patch_output_json_schema(
            ops, allow_concept_invention=allow_concept_invention, generation_context=generation_context
        ),
        "public_context_schema_version": ctx_version,
        "max_patches": int(max_patches),
    }
    if context_policy_version != LEGACY_CONTEXT_POLICY_VERSION:
        payload["context_policy_version"] = str(context_policy_version)
        payload["proposal_context_token_budget"] = int(proposal_context_token_budget)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


compute_prompt_and_schema_digest = compute_prompt_schema_digest


def prompt_schema_digest(**kwargs: Any) -> str:
    """Alias of `compute_prompt_schema_digest` (ruling name)."""
    return compute_prompt_schema_digest(**kwargs)


#: Provenance / authority fields that ONLY the host verifier may populate (`U24-G6`). Any proposer-declared
#: values are discarded before a `TheoryPatch` is built, so trusted provenance can only come from
#: host-verified execution receipts inside `DialecticalRevisionEngine`.
HOST_OWNED_CONCEPT_SPEC_KEYS: tuple[str, ...] = (
    "source_evidence_ids",
    "source_wormhole_ids",
    "verification_receipt_ids",
    "epistemic_status",
)
HOST_OWNED_WORMHOLE_SPEC_KEYS: tuple[str, ...] = (
    "source_evidence_ids",
    "verification_receipt_ids",
    "epistemic_status",
    "permission_tier",
)


def strip_host_owned_provenance(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return `(payload_copy, stripped_field_paths)` with proposer-declared provenance/authority removed."""
    out = dict(payload)
    stripped: list[str] = []
    raw_cs = out.get("concept_spec")
    if isinstance(raw_cs, dict):
        cs_clean = dict(raw_cs)
        for key in HOST_OWNED_CONCEPT_SPEC_KEYS:
            if key in cs_clean:
                cs_clean.pop(key)
                stripped.append(f"concept_spec.{key}")
        out["concept_spec"] = cs_clean
    raw_whs = out.get("wormhole_specs")
    if isinstance(raw_whs, (list, tuple)):
        clean_whs: list[Any] = []
        for idx, wh_spec in enumerate(raw_whs):
            if isinstance(wh_spec, dict):
                wh_clean = dict(wh_spec)
                for key in HOST_OWNED_WORMHOLE_SPEC_KEYS:
                    if key in wh_clean:
                        wh_clean.pop(key)
                        stripped.append(f"wormhole_specs[{idx}].{key}")
                clean_whs.append(wh_clean)
            else:
                clean_whs.append(wh_spec)
        out["wormhole_specs"] = clean_whs
    return out, stripped


def _normalize_raw_patch_dict(raw: dict[str, Any], base_theory_sha256: str, default_domain: str) -> TheoryPatch:
    """Convert structured-output JSON patch item into a validated `TheoryPatch` dataclass.

    Proposer-declared provenance (`source_evidence_ids`, `verification_receipt_ids`, ...) is ALWAYS stripped:
    the host owns provenance (`U24-G6`).
    """
    payload, _ = strip_host_owned_provenance(dict(raw))
    payload.setdefault("base_theory_sha256", base_theory_sha256)
    # U3 `compound_group_id`: `null` is dropped (legacy patches stay byte-identical); a non-empty group id is only
    # accepted when the host `TheoryPatch` contract supports atomic groups (fail-closed otherwise).
    if "compound_group_id" in payload:
        group_id = payload.pop("compound_group_id")
        if group_id is not None and not isinstance(group_id, str):
            raise TypeError(f"compound_group_id must be string or null, got {type(group_id).__name__}")
        if isinstance(group_id, str) and group_id != "":
            if not group_id.strip():
                raise ValueError("compound_group_id cannot be whitespace-only")
            if "compound_group_id" not in {f.name for f in fields(TheoryPatch)}:
                raise ValueError("compound_group_id requires a host TheoryPatch contract with atomic patch groups")
            payload["compound_group_id"] = group_id
    if not payload.get("domain"):
        payload["domain"] = default_domain

    raw_pc = payload.get("parameter_constraints")
    if isinstance(raw_pc, list):
        pc_dict: dict[str, list[float | None]] = {}
        for item in raw_pc:
            if not isinstance(item, dict) or "param" not in item:
                raise ValueError("Invalid parameter_constraints item")
            pc_dict[str(item["param"])] = [item.get("low"), item.get("high")]
        payload["parameter_constraints"] = pc_dict

    raw_rm = payload.get("feature_role_map")
    if isinstance(raw_rm, list):
        rm_dict: dict[str, str] = {}
        for item in raw_rm:
            if not isinstance(item, dict) or "role" not in item or "feature" not in item:
                raise ValueError("Invalid feature_role_map item")
            rm_dict[str(item["role"])] = str(item["feature"])
        payload["feature_role_map"] = rm_dict

    raw_cs = payload.get("concept_spec")
    if isinstance(raw_cs, dict):
        cs_norm = dict(raw_cs)
        cs_pc = cs_norm.get("parameter_constraints")
        if isinstance(cs_pc, list):
            cs_pc_dict: dict[str, list[float | None]] = {}
            for item in cs_pc:
                if not isinstance(item, dict) or "param" not in item:
                    raise ValueError("Invalid concept_spec.parameter_constraints item")
                cs_pc_dict[str(item["param"])] = [item.get("low"), item.get("high")]
            cs_norm["parameter_constraints"] = cs_pc_dict
        cs_dep = cs_norm.get("dependency_concept_versions")
        if isinstance(cs_dep, list):
            dep_dict: dict[str, int] = {}
            for item in cs_dep:
                if not isinstance(item, dict) or "concept_id" not in item or "version" not in item:
                    raise ValueError("Invalid concept_spec.dependency_concept_versions item")
                dep_dict[str(item["concept_id"])] = int(item["version"])
            cs_norm["dependency_concept_versions"] = dep_dict
        if cs_norm.get("applicability_guard") is None:
            cs_norm["applicability_guard"] = []
        payload["concept_spec"] = cs_norm

    return TheoryPatch.from_dict(payload)


def normalize_raw_patch_portfolio(
    raw_patches_list: list[Any],
    *,
    max_patches: int,
    base_theory_sha256: str,
    default_domain: str,
) -> tuple[list[TheoryPatch], list[dict[str, Any]]]:
    """Normalize a raw patch portfolio with strict pre-truncation `compound_group_id` atomicity (`P1-01`).

    1. Scans the FULL `raw_patches_list` BEFORE `[:max_patches]` truncation to register complete group membership.
    2. If any member of a non-empty `compound_group_id` sits at `index >= max_patches`, fails normalization, or an
       unparseable non-dict item prevents clean group exclusion, the ENTIRE `compound_group_id` is rejected atomically.
    3. Valid independent singletons (`compound_group_id` unset/`None`/`""`) and intact groups continue competing.
    """
    cap = max(0, int(max_patches))
    declared_group_indices: dict[str, list[int]] = {}
    tainted_groups: dict[str, str] = {}
    has_unparseable_ambiguous_item = False
    rejections: list[dict[str, Any]] = []

    def _raw_group_key(item: Any) -> tuple[str | None, str | None]:
        if isinstance(item, TheoryPatch):
            gid = getattr(item, "compound_group_id", None)
            return (str(gid).strip() if gid not in (None, "") else None), None
        if isinstance(item, dict):
            if "compound_group_id" not in item or item["compound_group_id"] in (None, ""):
                return None, None
            raw_gid = item["compound_group_id"]
            if not isinstance(raw_gid, str):
                return None, f"compound_group_id must be string or null, got {type(raw_gid).__name__}"
            if not raw_gid.strip():
                return raw_gid, "compound_group_id cannot be whitespace-only"
            return raw_gid.strip(), None
        return None, f"Unsupported patch item type: {type(item)!r}"

    for idx, item in enumerate(raw_patches_list):
        gid, gid_err = _raw_group_key(item)
        if not isinstance(item, (dict, TheoryPatch)):
            has_unparseable_ambiguous_item = True
        elif isinstance(item, dict) and gid_err is not None and gid is None:
            has_unparseable_ambiguous_item = True
        if gid is not None:
            declared_group_indices.setdefault(gid, []).append(idx)
            if gid_err is not None and gid not in tainted_groups:
                tainted_groups[gid] = f"compound_group_invalid_id(group={gid!r}, index={idx}): {gid_err}"
            if idx >= cap and gid not in tainted_groups:
                tainted_groups[gid] = (
                    f"compound_group_truncated_past_max_patches(group={gid!r}, member_index={idx}, "
                    f"max_patches={cap}, total_members={len(declared_group_indices[gid])})"
                )

    if has_unparseable_ambiguous_item:
        for gid in declared_group_indices:
            tainted_groups.setdefault(
                gid,
                f"compound_group_ambiguous_due_to_unparseable_item(group={gid!r})",
            )

    staged: list[tuple[int, str | None, TheoryPatch]] = []
    for idx, item in enumerate(raw_patches_list[:cap]):
        gid, _ = _raw_group_key(item)
        try:
            if isinstance(item, TheoryPatch):
                patch_obj = item
            elif isinstance(item, dict):
                patch_obj = _normalize_raw_patch_dict(item, base_theory_sha256, default_domain)
            else:
                raise TypeError(f"Unsupported patch item type: {type(item)!r}")
            eff_gid = getattr(patch_obj, "compound_group_id", None) or gid
            staged.append((idx, str(eff_gid).strip() if eff_gid not in (None, "") else None, patch_obj))
        except (KeyError, TypeError, ValueError) as exc:
            reason = str(exc)
            if gid is not None and gid not in tainted_groups:
                tainted_groups[gid] = f"compound_group_member_invalid(group={gid!r}, member_index={idx}): {reason}"
            rejections.append(
                {
                    "index": idx,
                    "compound_group_id": gid,
                    "stage": "proposer_schema_parse",
                    "reason": reason,
                }
            )

    valid_patches: list[TheoryPatch] = []
    for idx, gid, patch_obj in staged:
        if gid is not None and gid in tainted_groups:
            rejections.append(
                {
                    "index": idx,
                    "compound_group_id": gid,
                    "stage": "proposer_compound_group_atomic_reject",
                    "reason": tainted_groups[gid],
                }
            )
            continue
        valid_patches.append(patch_obj)

    return valid_patches, rejections


class IsolatedGPTTheoryProposer:
    """Run live Codex in a per-call sandbox, or use an explicitly supplied mock.

    Live infrastructure failures pause the scientific step. Set
    `pause_on_infra_failure=False` only to exercise legacy fault tolerance.
    Pass saved receipts as `prior_call_receipts` to restore costs and replay
    completed calls when resuming the same episode.
    """

    def __init__(
        self,
        *,
        arm: str = "FullHegel",
        allowed_operations: tuple[str, ...] | None = None,
        model: str = "gpt-6.2-sol",
        reasoning_effort: str = "high",
        executable: str | None = None,
        extra_codex_args: Sequence[str] = (),
        timeout_seconds: float = 600.0,
        max_retries: int = 1,
        max_patches: int = 4,
        run_id: str | None = None,
        keep_sandbox_for_audit: bool = False,
        fail_closed_on_error: bool = True,
        use_bwrap_isolation: bool = True,
        canary_forbidden_strings: tuple[str, ...] = (),
        mock_response_fn: Callable[[Path, dict[str, Any]], Any] | None = None,
        mode: str = _DEFAULT_MODE,
        pause_on_infra_failure: bool | None = None,
        raw_events_dir: str | Path | None = None,
        prior_call_receipts: Sequence[ProposerCallReceipt | dict[str, Any]] = (),
        allow_concept_invention: bool = False,
        dialectical_context: bool = False,
        generation_context: bool = False,
        u4_empowered_context: bool = False,
        u4_direct_full_theory_allowed: bool | None = None,
        context_policy_version: str = LEGACY_CONTEXT_POLICY_VERSION,
        proposal_context_token_budget: int = DEFAULT_PROPOSAL_CONTEXT_TOKEN_BUDGET,
        attempt_intent_callback: Callable[[dict[str, Any]], None] | None = None,
        allow_unisolated_live_for_test: bool = False,
    ) -> None:
        if context_policy_version not in _SUPPORTED_CONTEXT_POLICY_VERSIONS:
            raise ValueError(
                f"Unsupported context_policy_version={context_policy_version!r} "
                f"(expected one of {sorted(_SUPPORTED_CONTEXT_POLICY_VERSIONS)})"
            )
        if isinstance(proposal_context_token_budget, bool) or not isinstance(proposal_context_token_budget, int) or proposal_context_token_budget <= 0:
            raise ValueError("proposal_context_token_budget must be a positive integer")
        self.context_policy_version = str(context_policy_version)
        self.proposal_context_token_budget = int(proposal_context_token_budget)
        self.mode = "mock" if mode is _DEFAULT_MODE and mock_response_fn is not None else str(mode)
        if self.mode not in {"live", "mock"} or (self.mode == "mock") != (mock_response_fn is not None):
            raise ValueError("Select live mode without a mock or mock mode with mock_response_fn")
        if self.mode == "live" and not use_bwrap_isolation and not allow_unisolated_live_for_test:
            raise ValueError("Live Codex execution requires use_bwrap_isolation=True")
        self.attempt_intent_callback = attempt_intent_callback
        self.arm = str(arm)
        self.allow_concept_invention = bool(allow_concept_invention)
        self.u4_empowered_context = bool(u4_empowered_context)
        self.u4_direct_full_theory_allowed = (
            self.u4_empowered_context if u4_direct_full_theory_allowed is None else bool(u4_direct_full_theory_allowed)
        )
        self.generation_context = bool(generation_context) or self.u4_empowered_context
        self.dialectical_context = bool(dialectical_context) or self.generation_context
        default_ops = allowed_operations_for_engine_arm(self.arm)
        if self.allow_concept_invention and self.arm == "FullHegel" and "InventOperator" not in default_ops:
            default_ops = (*default_ops, "InventOperator")
        self.allowed_operations = (
            tuple(allowed_operations)
            if allowed_operations is not None
            else default_ops
        )
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.extra_codex_args = tuple(str(x) for x in extra_codex_args)
        self._custom_executable = executable is not None
        self.executable = executable or self._discover_codex_executable()
        self.use_bwrap_isolation = bool(use_bwrap_isolation)
        self.pause_on_infra_failure = True if pause_on_infra_failure is None else bool(pause_on_infra_failure)
        self._inline_raw_events = raw_events_dir is None
        self.raw_events_dir = Path(raw_events_dir).resolve() if raw_events_dir is not None else None
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self.max_patches = int(max_patches)
        saved_receipts = []
        for saved in prior_call_receipts:
            data = saved.to_dict() if isinstance(saved, ProposerCallReceipt) else saved
            saved_receipts.append(ProposerCallReceipt(**{
                spec.name: deepcopy(data[spec.name]) for spec in fields(ProposerCallReceipt) if spec.name in data
            }))
        self.run_id = str(run_id or (saved_receipts[0].run_id if saved_receipts else uuid.uuid4().hex[:10]))
        self.keep_sandbox_for_audit = bool(keep_sandbox_for_audit)
        self.fail_closed_on_error = bool(fail_closed_on_error)
        self.canary_forbidden_strings = tuple(canary_forbidden_strings)
        self.mock_response_fn = mock_response_fn

        self.call_receipts: list[ProposerCallReceipt] = saved_receipts
        self.attempt_receipts: list[dict[str, Any]] = [
            attempt for call in self.call_receipts for attempt in call.attempt_receipts
        ]
        self._call_seq = max((call.call_seq for call in self.call_receipts), default=0)
        self._completed_calls_by_request: dict[tuple[str, ...], ProposerCallReceipt] = {}
        self._completed_calls: dict[tuple[str, str], ProposerCallReceipt] = {}
        self.logical_cache_reuses = 0
        self.post_query_reproposal_calls = 0
        tagged_pairs = set()
        for call in sorted(self.call_receipts, key=lambda r: r.call_seq):
            pair = (call.evidence_id, call.base_theory_sha256)
            key = call.request_cache_key
            same_config = key == self._request_cache_key(call.request_sha256)
            if same_config and call.request_sha256 and self._has_other_completed_request(pair, call.request_sha256):
                self.post_query_reproposal_calls += 1
            if call.status != "ok" or not call.usage_known or call.usage_unknown_attempt_count:
                continue
            if call.request_sha256:
                self._completed_calls_by_request[key] = call
                tagged_pairs.add(pair)
                self._completed_calls.pop(pair, None)
            elif same_config and pair not in tagged_pairs:
                self._completed_calls[pair] = call
        self.verification_receipts = VerificationReceiptStore()
        self.last_sandbox_dir: Path | None = None
        self.replay_callback_id = (
            f"isolated_gpt_proposer:{self.mode}:{self.arm}:u2={int(self.allow_concept_invention)}:{self.model}:{self.reasoning_effort}"
        )
        if self.dialectical_context:
            self.replay_callback_id += ":u24_dialectical_context=1"
        if self.generation_context:
            self.replay_callback_id += ":u3_generation_context=1"
        if self.u4_empowered_context:
            self.replay_callback_id += ":u4_empowered_context=1"
            if not self.u4_direct_full_theory_allowed:
                self.replay_callback_id += ":u4_direct_full_theory_allowed=0"
        if self.context_policy_version != LEGACY_CONTEXT_POLICY_VERSION:
            self.replay_callback_id += f":ctx_policy={self.context_policy_version}:budget={self.proposal_context_token_budget}"
        self.replay_identity = self.replay_callback_id

    @staticmethod
    def _discover_codex_executable() -> str:
        home_codex = Path.home() / ".local" / "bin" / "codex"
        if home_codex.is_file():
            return str(home_codex)
        found = shutil.which("codex")
        return found or str(home_codex)

    def cost_ledger(self) -> dict[str, Any]:
        """Authoritative `cost_policy` ledger over all `call_receipts` (`deduplicate_uuid=True`)."""
        return aggregate_call_usages((
            {
                "call_uuid": receipt.call_uuid,
                "prompt_tokens": receipt.prompt_tokens,
                "cached_tokens": receipt.cached_tokens,
                "completion_tokens": receipt.completion_tokens,
                "wall_ms": receipt.wall_ms,
                "usage_unknown_attempt_count": receipt.usage_unknown_attempt_count,
            }
            for receipt in self.call_receipts
        ), deduplicate_uuid=True)

    def usage_summary(self) -> dict[str, Any]:
        """Aggregate `cost_policy` ledger + attempt/status breakdown across ALL calls."""
        ledger = self.cost_ledger()
        total_float_v2 = round(sum(r.scope1_v2_cost_units for r in self.call_receipts), 4)
        by_status: dict[str, int] = {}
        for r in self.call_receipts:
            by_status[r.status] = by_status.get(r.status, 0) + 1
        return {
            **ledger,
            "run_id": self.run_id,
            "arm": self.arm,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "total_calls": ledger["call_count"],
            "total_attempts": sum(r.attempt_count for r in self.call_receipts),
            "status_counts": by_status,
            "scope1_v2_cost_units": total_float_v2,
            "total_valid_patches": sum(r.valid_patches_parsed for r in self.call_receipts),
            "total_rejected_patches": sum(r.rejected_patches_count for r in self.call_receipts),
            "total_wall_ms": ledger["wall_ms"],
        }

    def build_scientific_request_bundle(
        self,
        public_state: Any,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult | None = None,
    ) -> dict[str, Any]:
        engine_override = getattr(public_state, "_u4_direct_full_theory_allowed", None)
        effective_direct = bool(self.u4_direct_full_theory_allowed) and (engine_override is None or bool(engine_override))
        public_context = build_public_proposer_context(
            public_state=public_state, obs=obs, diagnosis=diagnosis, blanket=blanket,
            allowed_operations=self.allowed_operations, max_patches=self.max_patches,
            allow_concept_invention=self.allow_concept_invention,
            dialectical_context=self.dialectical_context, generation_context=self.generation_context,
            u4_empowered_context=self.u4_empowered_context,
            u4_direct_full_theory_allowed=effective_direct,
            context_policy_version=self.context_policy_version,
            proposal_context_token_budget=self.proposal_context_token_budget,
        )
        output_schema = build_patch_output_json_schema(
            self.allowed_operations, allow_concept_invention=self.allow_concept_invention,
            generation_context=self.generation_context,
        )
        instructions_txt = _build_proposer_system_instructions(
            self.max_patches, allow_concept_invention=self.allow_concept_invention,
            dialectical_context=self.dialectical_context, generation_context=self.generation_context,
            u4_empowered_context=self.u4_empowered_context,
        )
        if self.context_policy_version == U5_BOUNDED_PREFIX_POLICY_VERSION:
            ctx_json = serialize_public_proposer_context(
                public_context,
                context_policy_version=self.context_policy_version,
                u4_empowered_context=self.u4_empowered_context,
            )
            schema_json = json.dumps(output_schema, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
        elif self.u4_empowered_context:
            ctx_json = json.dumps(public_context, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
            schema_json = json.dumps(output_schema, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
        else:
            ctx_json = json.dumps(public_context, indent=2, sort_keys=True, ensure_ascii=False)
            schema_json = json.dumps(output_schema, indent=2, sort_keys=True, ensure_ascii=False)
        req_sha = hashlib.sha256((instructions_txt + "\0" + schema_json + "\0" + ctx_json).encode("utf-8")).hexdigest()
        return {
            "public_context": public_context, "output_schema": output_schema, "instructions_txt": instructions_txt,
            "ctx_json": ctx_json, "schema_json": schema_json, "req_sha": req_sha,
        }

    def _request_cache_key(self, req_sha: str) -> tuple[str, ...]:
        base = (str(req_sha), self.model, self.reasoning_effort, self.arm, self.mode, self.run_id)
        if self.context_policy_version != LEGACY_CONTEXT_POLICY_VERSION:
            return (*base, self.context_policy_version)
        return base

    def _has_other_completed_request(self, pair: tuple[str, str], req_sha: str) -> bool:
        return any(
            (call.evidence_id, call.base_theory_sha256) == pair and call.request_sha256 != req_sha
            and key == self._request_cache_key(call.request_sha256)
            for key, call in self._completed_calls_by_request.items()
        )

    def find_completed_call(
        self, public_state: Any, obs: WorldObservation, diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult | None = None,
    ) -> tuple[ProposerCallReceipt | None, dict[str, Any]]:
        # A paused later step may already have registered its intake. Reconstruct an older
        # public prefix for receipt replay only; a new dispatch still requires a causal state.
        obligations = public_state.obligations or {}
        historical_replay = any(o.observation.step_index > obs.step_index for o in obligations.values())
        if historical_replay and not (
            self.u4_empowered_context or self.context_policy_version == U5_BOUNDED_PREFIX_POLICY_VERSION
        ):
            public_state = copy(public_state)
            public_state.obligations = {
                eid: o for eid, o in obligations.items() if o.observation.step_index <= obs.step_index
            }
        bundle = self.build_scientific_request_bundle(public_state, obs, diagnosis, blanket)
        completed = self._completed_calls_by_request.get(self._request_cache_key(bundle["req_sha"]))
        if completed is None:
            completed = self._completed_calls.get((obs.evidence_id, bundle["public_context"]["base_theory_sha256"]))
        if historical_replay and completed is None:
            raise ValueError(f"Future leakage blocked: no completed request for step {obs.step_index}")
        return completed, bundle

    def has_completed_call(
        self, public_state: Any, obs: WorldObservation, diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult | None = None,
    ) -> bool:
        if not self._completed_calls_by_request and not self._completed_calls:
            return False
        completed, _ = self.find_completed_call(public_state, obs, diagnosis, blanket)
        return completed is not None

    def __call__(
        self,
        public_state: Any,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult | None = None,
        *,
        _prepared_request: tuple[ProposerCallReceipt | None, dict[str, Any]] | None = None,
    ) -> list[TheoryPatch]:
        """Compatible directly with `DialecticalRevisionEngine(..., external_proposer=proposer)`."""
        completed, bundle = _prepared_request or self.find_completed_call(public_state, obs, diagnosis, blanket)
        if completed is not None:
            if completed.observation_digest != obs.observation_digest():
                raise ValueError(f"Conflicting observation for completed evidence_id {obs.evidence_id!r}")
            self.logical_cache_reuses += 1
            return [TheoryPatch.from_dict(deepcopy(patch)) for patch in completed.proposed_patches]

        public_context = bundle["public_context"]
        base_sha = public_context["base_theory_sha256"]
        req_sha = bundle["req_sha"]
        if self._has_other_completed_request((obs.evidence_id, base_sha), req_sha):
            self.post_query_reproposal_calls += 1
        self._call_seq += 1
        call_seq = self._call_seq
        call_uuid = uuid.uuid4().hex
        started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        t0 = time.perf_counter()

        receipt_stores = [self.verification_receipts]
        pub_store = getattr(public_state, "verification_receipts", None)
        if pub_store is not None and pub_store is not self.verification_receipts:
            receipt_stores.append(pub_store)

        def _record_receipt(kind: str, **fields: Any) -> None:
            for st in receipt_stores:
                st.record(kind, **fields)

        sandbox_dir = Path(
            tempfile.mkdtemp(
                prefix=f"hegel_m11_3_sandbox_{self.run_id}_c{call_seq:04d}_",
                dir=tempfile.gettempdir(),
            )
        )
        self.last_sandbox_dir = sandbox_dir

        call_attempts: list[dict[str, Any]] = []
        call_error: Exception | None = None
        status = "ok"
        err_msg = ""
        raw_count = 0
        rejected_count = 0
        valid_patches: list[TheoryPatch] = []
        rationale_txt = ""

        try:
            output_schema = bundle["output_schema"]
            instructions_txt = bundle["instructions_txt"]
            ctx_json = bundle["ctx_json"]
            schema_json = bundle["schema_json"]

            write_text_incrementally(sandbox_dir / "public_context.json", ctx_json + "\n")
            (sandbox_dir / "patch_schema.json").write_text(schema_json + "\n", encoding="utf-8")
            (sandbox_dir / "instructions.txt").write_text(instructions_txt + "\n", encoding="utf-8")

            verify_sandbox_isolation(
                sandbox_dir,
                current_step_index=obs.step_index,
                extra_forbidden_strings=self.canary_forbidden_strings,
            )

            max_total_attempts = 1 + self.max_retries
            for attempt_idx in range(max_total_attempts):
                attempt_uuid = uuid.uuid4().hex
                transport_error = None
                output = _CliAttemptOutput()
                usage = None
                complete_usage = False
                isolation_failure = False
                malformed_usage = False
                raw_mock = None
                intent = {
                    "call_seq": call_seq, "call_uuid": call_uuid, "attempt_uuid": attempt_uuid,
                    "attempt_index": attempt_idx + 1, "run_id": self.run_id, "arm": self.arm,
                    "model": self.model, "reasoning_effort": self.reasoning_effort,
                    "evidence_id": obs.evidence_id, "step_index": int(obs.step_index), "domain": obs.domain,
                    "base_theory_sha256": base_sha, "request_sha256": req_sha,
                    "started_at_utc": started_utc, "status": "in_flight",
                }
                if self.mode == "live" and self.raw_events_dir is None:
                    self.raw_events_dir = Path(tempfile.mkdtemp(prefix="hegel_proposer_events_"))
                if self.raw_events_dir is not None:
                    # Legacy consumers enumerate root-level JSON as completed raw events.
                    intent_dir = self.raw_events_dir
                    if not self.u4_empowered_context and self.attempt_intent_callback is None:
                        intent_dir = intent_dir / "intents"
                    path = intent_dir / f"intent_{call_seq}_a{attempt_idx + 1}_{attempt_uuid}.json"
                    write_json_checkpoint(path, intent)
                    dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                if self.attempt_intent_callback is not None:
                    self.attempt_intent_callback(dict(intent))
                try:
                    if self.mock_response_fn is not None:
                        raw_mock = self.mock_response_fn(sandbox_dir, public_context)
                    else:
                        (sandbox_dir / "last_message.json").unlink(missing_ok=True)
                        output = self._invoke_codex_sandbox(sandbox_dir=sandbox_dir, stdin_payload=ctx_json)
                        isolation_failure = self.use_bwrap_isolation and not output.bwrap_kernel_isolated
                        a_in, a_ca, a_out, saw_usage, malformed_usage, cli_errors = self._parse_codex_usage_events(output.stdout)
                        complete_usage = saw_usage and not malformed_usage
                        if saw_usage:
                            usage = self._usage_fields(a_in, a_ca, a_out)
                except Exception as exc:
                    transport_error = exc

                attempt = {
                    "call_uuid": call_uuid,
                    "attempt_uuid": attempt_uuid,
                    "attempt_index": attempt_idx + 1,
                    "evidence_id": obs.evidence_id,
                    "base_theory_sha256": base_sha,
                    "request_sha256": req_sha,
                    "known_usage": usage,
                    "usage_known": complete_usage,
                    "scope1_v2_cost_units": usage["scope1_v2_cost_units"] if usage else 0.0,
                    "returncode": output.returncode,
                    "timed_out": output.timed_out,
                    "bwrap_kernel_isolated": output.bwrap_kernel_isolated,
                }
                if isolation_failure or malformed_usage:
                    attempt["status"] = "isolation_failure" if isolation_failure else "unknown_usage"
                call_attempts.append(attempt)
                self.attempt_receipts.append(attempt)
                raw_event = {
                    **attempt,
                    **asdict(output),
                    "transport_error": repr(transport_error) if transport_error else "",
                }
                if self.mode == "mock" and raw_mock is not None:
                    raw_event["mock_response"] = repr(raw_mock)
                self._persist_attempt_event(attempt, raw_event)

                if isinstance(transport_error, AssertionError):
                    status, err_msg = "exception", str(transport_error)
                    attempt.update(status=status, error_message=err_msg)
                    raise transport_error

                status, err_msg = "ok", ""
                try:
                    if isolation_failure:
                        status = "isolation_failure"
                        raise RuntimeError("Live Codex response lacked bwrap kernel isolation attestation")
                    if transport_error is not None:
                        raise transport_error
                    if self.mode == "mock":
                        raw_patches_list, a_in, a_ca, a_out = self._unpack_mock_response(raw_mock)
                        usage = self._usage_fields(a_in, a_ca, a_out)
                        attempt.update(
                            known_usage=usage, usage_known=True,
                            scope1_v2_cost_units=usage["scope1_v2_cost_units"],
                        )
                    else:
                        if malformed_usage:
                            status = "unknown_usage"
                            raise ValueError("Codex reported incomplete usage")
                        if output.timed_out:
                            raise subprocess.TimeoutExpired("codex", self.timeout_seconds)
                        if output.returncode:
                            detail = "; ".join(cli_errors) or output.stderr.strip()[-400:]
                            raise subprocess.CalledProcessError(output.returncode, "codex", stderr=detail)
                        if output.response_read_error:
                            raise ValueError(output.response_read_error)
                        if output.response is None:
                            raise ValueError("Codex produced no --output-last-message file")
                        response = output.response.strip()
                        fence = re.search(r"(?:^|\n)```(?:json)?[ \t]*\r?\n(.*?)\r?\n```(?:\s|$)", response, re.IGNORECASE | re.DOTALL)
                        parsed = json.loads(fence.group(1) if fence else response)
                        if not _matches_output_schema(parsed, output_schema):
                            raise ValueError("Codex response does not match the structured output schema")
                        if usage is None:
                            status = "unknown_usage"
                            raise ValueError("Codex returned no parseable usage")
                        raw_patches_list = parsed["patches"]
                        rationale_txt = parsed["scientific_rationale"]
                except Exception as exc:
                    call_error = exc
                    if status == "ok":
                        status = self._failure_status(exc)
                    err_msg = f"{type(exc).__name__}: {exc}"
                    attempt.update(status=status, error_message=err_msg)
                    if (
                        self.mode == "live"
                        and (not self.use_bwrap_isolation or output.bwrap_kernel_isolated)
                        and attempt_idx + 1 < max_total_attempts
                        and (
                            (status == "malformed_json" and usage is not None)
                            or (status in {"timeout", "cli_error", "exception"} and (usage is not None or not self.pause_on_infra_failure))
                        )
                    ):
                        time.sleep(0.5)
                        continue
                    break
                else:
                    call_error = None
                    attempt.update(status="ok", error_message="")
                    break

            if call_error is not None:
                raise call_error

            raw_count = len(raw_patches_list)
            parsed_valid, group_rejections = normalize_raw_patch_portfolio(
                raw_patches_list,
                max_patches=self.max_patches,
                base_theory_sha256=base_sha,
                default_domain=obs.domain,
            )
            valid_patches.extend(parsed_valid)
            for rej in group_rejections:
                rejected_count += 1
                _record_receipt(
                    "rejected_candidate_work",
                    evidence_id=obs.evidence_id,
                    stage=rej["stage"],
                    reason=rej["reason"],
                    compound_group_id=rej["compound_group_id"],
                )

        except AssertionError:
            raise
        except Exception as exc:
            call_error = exc
            if status == "ok":
                status = self._failure_status(exc)
                err_msg = f"{type(exc).__name__}: {exc}"
            _record_receipt(
                "proposer_infra_failure" if self.mode == "live" else "rejected_candidate_work",
                evidence_id=obs.evidence_id,
                stage=f"proposer_{status}",
                reason=err_msg,
            )
        finally:
            known = [attempt["known_usage"] for attempt in call_attempts if attempt["known_usage"] is not None]
            unknown_count = sum(not attempt["usage_known"] for attempt in call_attempts)
            prompt_tok = sum(usage["input_tokens"] for usage in known)
            cached_tok = sum(usage["cached_input_tokens"] for usage in known)
            comp_tok = sum(usage["output_tokens"] for usage in known)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            ended_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            scored = score_single_call_usage(
                prompt_tokens=prompt_tok,
                cached_tokens=cached_tok,
                completion_tokens=comp_tok,
                wall_ms=wall_ms,
            )
            cost_units = compute_scope1_v2_cost_units(
                prompt_tokens=scored["prompt_tokens"],
                cached_tokens=scored["cached_tokens"],
                completion_tokens=scored["completion_tokens"],
            )
            receipt = ProposerCallReceipt(
                call_seq=call_seq,
                call_uuid=call_uuid,
                run_id=self.run_id,
                arm=self.arm,
                evidence_id=obs.evidence_id,
                step_index=int(obs.step_index),
                domain=obs.domain,
                base_theory_sha256=base_sha,
                sandbox_dir=str(sandbox_dir),
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                status=status,
                attempt_count=len(call_attempts),
                usage_known=bool(known) and unknown_count == 0,
                usage_unknown_attempt_count=unknown_count,
                attempt_receipts=call_attempts,
                observation_digest=obs.observation_digest(),
                mode=self.mode,
                prompt_tokens=scored["prompt_tokens"],
                uncached_prompt_tokens=scored["uncached_prompt_tokens"],
                cached_tokens=scored["cached_tokens"],
                completion_tokens=scored["completion_tokens"],
                total_tokens=scored["total_tokens"],
                proxy_v1_u_025c_1o=scored["proxy_v1_u_025c_1o"],
                proxy_v2_u_010c_4o=scored["proxy_v2_u_010c_4o"],
                scope1_v2_cost_units=cost_units,
                wall_ms=scored["wall_ms"],
                raw_patches_returned=raw_count,
                valid_patches_parsed=len(valid_patches),
                rejected_patches_count=rejected_count,
                scientific_rationale=rationale_txt,
                proposed_patches=tuple(asdict(p) for p in valid_patches),
                bwrap_kernel_isolated=bool(call_attempts) and all(a["bwrap_kernel_isolated"] for a in call_attempts),
                error_message=err_msg,
                request_sha256=req_sha,
                started_at_utc=started_utc,
                ended_at_utc=ended_utc,
                context_policy_version=self.context_policy_version,
                context_selection_manifest=(
                    deepcopy(public_context["context_selection_manifest"])
                    if self.context_policy_version == U5_BOUNDED_PREFIX_POLICY_VERSION else None
                ),
            )
            self.call_receipts.append(receipt)
            _record_receipt(
                "proposer_call",
                evidence_id=obs.evidence_id,
                call_seq=call_seq,
                call_uuid=call_uuid,
                status=status,
                attempt_count=receipt.attempt_count,
                valid_patches=len(valid_patches),
                proxy_v2_u_010c_4o=scored["proxy_v2_u_010c_4o"],
                scope1_v2_cost_units=cost_units,
            )
            if not self.keep_sandbox_for_audit and sandbox_dir.exists():
                shutil.rmtree(sandbox_dir, ignore_errors=True)

        if call_error is not None:
            if self.pause_on_infra_failure:
                raise InfraExecutionPausedError(err_msg, receipt, call_attempts[-1] if call_attempts else None) from call_error
            if not self.fail_closed_on_error:
                raise call_error
            return []

        if receipt.usage_known and receipt.usage_unknown_attempt_count == 0:
            self._completed_calls_by_request[self._request_cache_key(req_sha)] = receipt
            self._completed_calls.pop((obs.evidence_id, base_sha), None)
        return valid_patches

    @staticmethod
    def _failure_status(exc: Exception) -> str:
        if isinstance(exc, subprocess.TimeoutExpired):
            return "timeout"
        if isinstance(exc, subprocess.CalledProcessError):
            return "cli_error"
        if isinstance(exc, (json.JSONDecodeError, ValueError)):
            return "malformed_json"
        return "exception"

    @staticmethod
    def _usage_fields(input_tokens: int, cached_input_tokens: int, output_tokens: int) -> dict[str, Any]:
        return {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_input_tokens,
            "output_tokens": output_tokens,
            "scope1_v2_cost_units": compute_scope1_v2_cost_units(
                prompt_tokens=input_tokens, cached_tokens=cached_input_tokens, completion_tokens=output_tokens,
            ),
        }

    def _persist_attempt_event(self, attempt: dict[str, Any], raw_event: dict[str, Any]) -> None:
        encoded = (json.dumps(raw_event, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        attempt["raw_event_sha256"] = digest
        attempt["raw_event_path"] = None
        attempt["raw_event"] = raw_event
        if self.raw_events_dir is not None and not self._inline_raw_events:
            path = self.raw_events_dir / f"{digest}.json"
            write_json_checkpoint(path, json.loads(encoded), indent=None, separators=(",", ":"))
            attempt["raw_event_path"] = str(path)
            del attempt["raw_event"]

    @staticmethod
    def _unpack_mock_response(raw_resp: Any) -> tuple[list[Any], int, int, int]:
        if isinstance(raw_resp, str):
            parsed = json.loads(raw_resp)
            if isinstance(parsed, dict):
                usage = parsed.get("usage") or {}
                return (
                    list(parsed.get("patches") or []),
                    int(usage.get("prompt_tokens") or 0),
                    int(usage.get("cached_tokens") or 0),
                    int(usage.get("completion_tokens") or 0),
                )
            if isinstance(parsed, list):
                return parsed, 0, 0, 0
            raise ValueError("JSON response must be an object with 'patches' or a list")

        if isinstance(raw_resp, TheoryPatch):
            return [raw_resp], 0, 0, 0

        if isinstance(raw_resp, list):
            return raw_resp, 0, 0, 0

        if isinstance(raw_resp, dict):
            usage = raw_resp.get("usage") or {}
            if "patches" in raw_resp:
                patches = list(raw_resp["patches"])
            else:
                patches = [raw_resp]
            return (
                patches,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("cached_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )

        raise TypeError(f"Unsupported mock_response_fn output type: {type(raw_resp)!r}")

    def _invoke_codex_sandbox(
        self,
        *,
        sandbox_dir: Path,
        stdin_payload: str,
    ) -> _CliAttemptOutput:
        schema_path = sandbox_dir / "patch_schema.json"
        instr_path = sandbox_dir / "instructions.txt"
        resp_path = sandbox_dir / "last_message.json"
        guest_sandbox_dir = BwrapCodexIsolationWrapper.DEFAULT_GUEST_SANDBOX_DIR if self.use_bwrap_isolation else None

        # Pass host `sandbox_dir` paths to the host router (`R4-P1-01`), and let
        # `BwrapCodexIsolationWrapper.verified_codex_argv` rewrite them to `guest_sandbox_dir`
        # immediately before entering `bwrap`.
        codex_tail: list[str] = [
            "-a",
            "never",
            "exec",
            "-C",
            str(sandbox_dir),
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--ephemeral",
            "--json",
            "--color",
            "never",
            "--output-schema",
            str(schema_path),
            "--output-last-message",
            str(resp_path),
            "-c",
            f"model_instructions_file={json.dumps(str(instr_path))}",
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            'developer_instructions=""',
            "-c",
            'web_search="disabled"',
            "-c",
            "mcp_servers={}",
            "-c",
            "plugins={}",
            "-c",
            "notify=[]",
            "-c",
            "features.memories=false",
            "-c",
            "features.multi_agent=false",
            "-c",
            "features.plugins=false",
            "-c",
            "features.remote_plugin=false",
            "-c",
            f"model_reasoning_effort={json.dumps(self.reasoning_effort)}",
            "--enable",
            "skip_host_skill_discovery",
        ]
        for feat in _DISABLED_CODEX_FEATURES:
            codex_tail.extend(("--disable", feat))
        if self.extra_codex_args:
            codex_tail.extend(self.extra_codex_args)
        codex_tail.extend(("--model", self.model, "-"))

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in _SCRUBBED_ENV_EXACT and not k.startswith(_SCRUBBED_ENV_PREFIXES)
        }
        clean_env["PWD"] = str(sandbox_dir)

        def spawn_and_wait(cmd: list[str], env: dict[str, str]) -> _CliAttemptOutput:
            timed_out = False
            with subprocess.Popen(
                cmd,
                cwd=sandbox_dir,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            ) as proc:
                try:
                    out, err = proc.communicate(input=stdin_payload.encode("utf-8"), timeout=self.timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    # The host router forwards SIGTERM to its separately supervised child group.
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        out, err = proc.communicate(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        try:
                            out, err = proc.communicate(timeout=1.0)
                        except subprocess.TimeoutExpired as exc:
                            out, err = exc.output or b"", exc.stderr or b""
                result = _CliAttemptOutput(
                    proc.returncode, out.decode("utf-8", "surrogateescape"),
                    err.decode("utf-8", "surrogateescape"), timed_out=timed_out,
                )
            try:
                fd = os.open(resp_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as response:
                    if not stat.S_ISREG(os.fstat(response.fileno()).st_mode):
                        raise OSError("Codex response is not a regular file")
                    raw_response = response.read()
                try:
                    result.response = raw_response.decode("utf-8")
                except UnicodeDecodeError as exc:
                    result.response = raw_response.decode("utf-8", "surrogateescape")
                    result.response_read_error = f"Cannot decode Codex response: {exc}"
            except FileNotFoundError:
                pass
            except OSError as exc:
                result.response_read_error = f"Cannot read Codex response: {exc}"
            return result

        require_router = self.mode == "live" and bool(os.environ.get("CODEX_ROUTER_ACCOUNT"))
        if not self.use_bwrap_isolation:
            if require_router:
                raise RuntimeError("Requested CODEX_ROUTER_ACCOUNT requires the routed launcher")
            return spawn_and_wait([self.executable, *codex_tail], clean_env)

        router = _router_script(None) if require_router else None
        if require_router and not router:
            raise RuntimeError("Requested CODEX_ROUTER_ACCOUNT could not resolve a Codex router")
        wrapper = BwrapCodexIsolationWrapper(
            sandbox_dir, routed_codex_script=router,
            codex_real_bin=self.executable if self._custom_executable else None,
            discover_runtime=not self._custom_executable,
            guest_sandbox_dir=guest_sandbox_dir,
        )
        if self._custom_executable and not require_router:
            account = clean_env.get("CODEX_HOME") or Path.home() / ".codex"
            with wrapper.verified_codex_argv(codex_tail, codex_home=account) as cmd:
                result = spawn_and_wait(cmd, clean_env)
                result.bwrap_kernel_isolated = True
                return result

        with wrapper.routed_launcher_context() as (launcher_path, host_cmd_prefix):
            result = spawn_and_wait(
                [*host_cmd_prefix, *codex_tail], {**clean_env, "CODEX_REAL_BIN": str(launcher_path)},
            )
        result.bwrap_kernel_isolated = wrapper.PREFLIGHT_MARKER in result.stderr.splitlines()
        return result

    @staticmethod
    def _parse_codex_jsonl_events(stdout_txt: str | None) -> tuple[int, int, int, bool, list[str]]:
        counts_in, cached, out, seen, malformed, errors = IsolatedGPTTheoryProposer._parse_codex_usage_events(stdout_txt)
        return counts_in, cached, out, seen and not malformed, errors

    @staticmethod
    def _parse_codex_usage_events(stdout_txt: str | None) -> tuple[int, int, int, bool, bool, list[str]]:
        if not stdout_txt:
            return 0, 0, 0, False, False, []
        in_t = ca_t = out_t = 0
        saw_u = False
        bad_u = False
        errs: list[str] = []
        for line in stdout_txt.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                ev = json.loads(s)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            if ev.get("type") == "turn.completed":
                u = ev.get("usage")
                if not isinstance(u, dict):
                    bad_u = True
                    continue
                input_tokens = u.get("input_tokens")
                cached_tokens = u.get("cached_input_tokens")
                output_tokens = u.get("output_tokens")
                if not all(type(value) is int and value >= 0 for value in (input_tokens, cached_tokens, output_tokens)):
                    bad_u = True
                    continue
                if cached_tokens > input_tokens:
                    bad_u = True
                    continue
                in_t += input_tokens
                ca_t += cached_tokens
                out_t += output_tokens
                saw_u = True
            elif ev.get("type") in {"error", "turn.failed"}:
                errs.append(str(ev.get("message") or ev.get("error") or ""))
        return in_t, ca_t, out_t, saw_u, bad_u, errs


# ============================================================================
# M11.3A `D1-D6` Development Suite + `D2` Donor Attribution Controls
# ============================================================================


def build_m11_3_dev_suite(n_worlds: int = 6, base_seed: int = 5026) -> list[HiddenWorldEpisode]:
    """Build the explicit `M11.3A` `D1-D6` Development Suite (`excluded_from_confirmation=True`).

    Worlds (`n_worlds=6` canonical default):
      - `D1_oot_damped_oscillator`: 5-param damped harmonic oscillation + confounded `do(x_0)` Reground.
      - `D2_sparse_underdetermined_transfer`: Dense `n=48` donor in `d2_da` (`A*exp(-k*u)*sin(w*u+phi)+c`)
        followed by a SINGLE strictly underdetermined `n_train=4` batch in `d2_dc` (`5` params > `4` points).
      - `D3_multidomain_transfer_chain`: 3-domain shared Bateman surge-depletion chain (`A + B -> * -> C`,
        with ultra-sparse `n_train=4` narrow-range batch in `C`).
      - `D4_shared_premise_refutation_4th_inst`: Shared Bateman premise across 4 instances (`1, 2, 4, 3`),
        where a wide-range counterexample on Instance 3 recalibrates shared `*` to improve unseen Instance 4!
      - `D5_delayed_retroactive_resolution`: Early Nyquist-aliased/interventional `do(q_0)` anomaly in `d5_dc`
        at Step 1 (`unresolved` at `t=1`), full damped wave discovered in `d5_da` at Step 2, unified at Step 3 ->
        retroactively resolves Step 1 (`R_retro`) and solves unseen dense `d5_dc` probes!
      - `D6_negative_control_noise_and_false_commonality`: Pure-noise shocks + structurally incompatible
        domains (`exp` saturation vs undamped `sin` wave) testing `NoChange` restraint and `Unify == 0`.
    """
    if n_worlds <= 0:
        raise ValueError("n_worlds must be positive")

    builders = (
        _build_d1_oot_damped_oscillator,
        _build_d2_sparse_underdetermined_transfer,
        _build_d3_multidomain_transfer_chain,
        _build_d4_shared_premise_refutation_4th_inst,
        _build_d5_delayed_retroactive_resolution,
        _build_d6_negative_control_noise_and_false_commonality,
    )
    worlds: list[HiddenWorldEpisode] = []
    for idx in range(n_worlds):
        fn = builders[idx % len(builders)]
        w_seed = int(base_seed * 1021 + idx * 8191)
        ep = fn(w_seed)
        if idx >= len(builders):
            ep.world_id = f"{ep.world_id}_rep{idx // len(builders)}"
        worlds.append(ep)
    return worlds


def _build_d1_oot_damped_oscillator(seed: int) -> HiddenWorldEpisode:
    rng = np.random.default_rng(seed)
    wid = "D1_oot_damped_oscillator"
    obs_wid = "ep_d1"
    dom_a, dom_b = "d1_da", "d1_db"
    fa, fb = ("u_0", "u_1"), ("x_0", "z_0")
    amp, k_dec, omega, phi, c_off = 2.45, 0.24, 2.35, 0.25, 0.35
    al_b, be_b = 0.90, 2.15
    z_lo, z_hi = 0.40, 3.20

    def _fa(u: np.ndarray) -> np.ndarray:
        return amp * np.exp(-k_dec * u) * np.sin(omega * u + phi) + c_off

    obs: list[WorldObservation] = []
    # Step 0: Small-u linear tangent limit
    u0 = rng.uniform(0.02, 0.14, size=24)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=0, domain=dom_a, feature_names=fa,
        x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=24)]),
        y_arr=_fa(u0) + rng.normal(0.0, 0.010, size=24), tolerance=0.070,
    ))
    # Step 1: Pure noise perturbation in small-u regime
    u1 = rng.uniform(0.02, 0.14, size=28)
    wn1 = rng.normal(0.0, 0.020, size=28)
    wn1 -= float(np.mean(wn1))
    obs.append(_make_observation(
        world_id=obs_wid, step_index=1, domain=dom_a, feature_names=fa,
        x_arr=np.column_stack([u1, rng.uniform(-0.4, 0.4, size=28)]),
        y_arr=_fa(u1) + wn1, tolerance=0.070,
    ))
    # Step 2: Multi-cycle damped oscillation (`n=48`) -> forces upward `Generalize`!
    u2 = np.linspace(0.35, 5.80, 48)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=2, domain=dom_a, feature_names=fa,
        x_arr=np.column_stack([u2, rng.uniform(-0.5, 0.5, size=48)]),
        y_arr=_fa(u2) + rng.normal(0.0, 0.012, size=48), tolerance=0.075,
    ))
    # Step 3: Confounded observational regime in `d1_db`
    zt3 = rng.uniform(z_lo, z_hi, size=32)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=3, domain=dom_b, feature_names=fb,
        x_arr=np.column_stack([al_b * zt3 + rng.normal(0.0, 0.006, size=32), zt3 + rng.normal(0.0, 0.020, size=32)]),
        y_arr=be_b * zt3 + rng.normal(0.0, 0.015, size=32), tolerance=0.095,
    ))
    # Step 4: Interventional `do(x_0)` regime -> forces `Reground`!
    zt4 = rng.uniform(z_lo, z_hi, size=32)
    xi4 = rng.uniform(0.45, 3.15, size=32)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=4, domain=dom_b, feature_names=fb,
        x_arr=np.column_stack([xi4, zt4 + rng.normal(0.0, 0.020, size=32)]),
        y_arr=be_b * zt4 + rng.normal(0.0, 0.015, size=32),
        tolerance=0.095, is_interventional=True, intervened_var="x_0",
    ))

    z20 = np.zeros(20)
    u_ood = np.linspace(5.95, 7.60, 20)
    u_lim = np.linspace(0.02, 0.14, 20)
    zp = np.linspace(0.55, 3.05, 20)
    xp = np.linspace(3.05, 0.55, 20)
    y_int_pr = np.array(
        [be_b * _confounded_posterior_z(float(x), float(z), al_b, 0.006, 0.020, True, "x_0", "x_0", "z_0", z_bounds=(z_lo, z_hi)) for x, z in zip(xp, zp)],
        dtype=float,
    )
    probes = [
        _make_probe(
            probe_id=f"{wid}_probe_trans_da", probe_kind="transition_ood",
            domain=dom_a, feature_names=fa,
            x_arr=np.column_stack([u_ood, z20]), y_arr=_fa(u_ood),
            tolerance=0.095, active_after_step=2,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_int_db", probe_kind="interventional_ood",
            domain=dom_b, feature_names=fb,
            x_arr=np.column_stack([xp, zp]), y_arr=y_int_pr,
            tolerance=0.105, is_interventional=True, intervened_var="x_0", active_after_step=4,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_lim_da", probe_kind="limiting_case",
            domain=dom_a, feature_names=fa,
            x_arr=np.column_stack([u_lim, z20]), y_arr=_fa(u_lim),
            tolerance=0.070, active_after_step=2,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_lim_obs_db", probe_kind="limiting_case",
            domain=dom_b, feature_names=fb,
            x_arr=np.column_stack([al_b * zp, zp]), y_arr=be_b * zp,
            tolerance=0.100, active_after_step=4,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain == dom_a:
                yc = float(_fa(np.array([fm["u_0"]]))[0])
            elif domain == dom_b:
                ze = _confounded_posterior_z(fm["x_0"], fm["z_0"], al_b, 0.006, 0.020, is_int, ivar, "x_0", "z_0", z_bounds=(z_lo, z_hi))
                yc = be_b * ze
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(float(yc + _deterministic_box_muller_noise(seed, domain, idx, tuple(r), is_int, ivar, 0.012)), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description="D1 OOT damped harmonic oscillator (`Generalize`) + confounded `do(x_0)` (`Reground`).",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "diagnostic_code": "D1",
            "stratum": "stratum_A_damped_oscillator_and_reground",
            "is_out_of_template": True,
            "ground_truth_formulas": {
                dom_a: f"{amp} * exp(-{k_dec} * u_0) * sin({omega} * u_0 + {phi}) + {c_off}",
                dom_b: f"{be_b} * z_0_true",
            },
            "systematic_steps": [0, 2, 3, 4],
            "noise_only_steps": [1],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_d2_sparse_underdetermined_transfer(seed: int) -> HiddenWorldEpisode:
    rng = np.random.default_rng(seed)
    wid = "D2_sparse_underdetermined_transfer"
    obs_wid = "ep_d2"
    dom_a, dom_c = "d2_da", "d2_dc"
    fa, fc = ("u_0", "u_1"), ("q_0", "q_1")
    # 5-parameter damped oscillator in donor `d2_da`; target `d2_dc` shares nonlinear `(k, w, phi)` with new `(A_c, c_c)`!
    amp_a, c_a = 2.60, 0.40
    amp_c, c_c = 1.85, -0.25
    k_dec, omega, phi = 0.26, 2.45, 0.30

    def _fa(u: np.ndarray) -> np.ndarray:
        return amp_a * np.exp(-k_dec * u) * np.sin(omega * u + phi) + c_a

    def _fc(q: np.ndarray) -> np.ndarray:
        return amp_c * np.exp(-k_dec * q) * np.sin(omega * q + phi) + c_c

    obs: list[WorldObservation] = []
    # Step 0: Small-u linear limit in donor `d2_da`
    u0 = rng.uniform(0.02, 0.13, size=24)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=0, domain=dom_a, feature_names=fa,
        x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=24)]),
        y_arr=_fa(u0) + rng.normal(0.0, 0.010, size=24), tolerance=0.070,
    ))
    # Step 1: Dense `n=48` multi-cycle damped oscillation in donor `d2_da`
    u1 = np.linspace(0.30, 5.80, 48)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=1, domain=dom_a, feature_names=fa,
        x_arr=np.column_stack([u1, rng.uniform(-0.5, 0.5, size=48)]),
        y_arr=_fa(u1) + rng.normal(0.0, 0.010, size=48), tolerance=0.075,
    ))
    # Step 2: Domain C appears ONLY ONCE with strictly underdetermined `n_train = 4` narrow-range points (`4 < 5` params)!
    # On `[0.25, 1.15]` (less than half an oscillation cycle!), 5-parameter local fitting from 4 points is severely
    # underdetermined (`k, w, phi` non-identifiable without donor), whereas transferring fixed `(k, w, phi)` from `d2_da`
    # leaves only 2 linear parameters `(A_c, c_c)` overdetermined on 4 points!
    q1_sparse = np.array([0.25, 0.55, 0.85, 1.15])
    q0_distract = np.array([-0.30, 0.25, -0.20, 0.35])
    obs.append(_make_observation(
        world_id=obs_wid, step_index=2, domain=dom_c, feature_names=fc,
        x_arr=np.column_stack([q0_distract, q1_sparse]),
        y_arr=_fc(q1_sparse) + np.array([0.003, -0.003, 0.002, -0.002]),
        tolerance=0.065,
    ))

    z20 = np.zeros(20)
    q_ood = np.linspace(1.60, 5.80, 24)
    z24 = np.zeros(24)
    u_ood = np.linspace(5.95, 7.50, 20)
    u_lim = np.linspace(0.02, 0.13, 20)
    probes = [
        _make_probe(
            probe_id=f"{wid}_probe_transfer_dc", probe_kind="cross_domain_transfer",
            domain=dom_c, feature_names=fc,
            x_arr=np.column_stack([z24, q_ood]), y_arr=_fc(q_ood),
            tolerance=0.105, active_after_step=2,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_trans_da", probe_kind="transition_ood",
            domain=dom_a, feature_names=fa,
            x_arr=np.column_stack([u_ood, z20]), y_arr=_fa(u_ood),
            tolerance=0.095, active_after_step=1,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_lim_da", probe_kind="limiting_case",
            domain=dom_a, feature_names=fa,
            x_arr=np.column_stack([u_lim, z20]), y_arr=_fa(u_lim),
            tolerance=0.070, active_after_step=1,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            yc = float(_fa(np.array([fm["u_0"]]))[0]) if domain == dom_a else float(_fc(np.array([fm["q_1"]]))[0])
            out.append(round(float(yc + _deterministic_box_muller_noise(seed, domain, idx, tuple(r), is_int, ivar, 0.010)), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description="D2 sparse underdetermined `n_train=4` OOT transfer (`5` params > `4` target points; donor transfer required).",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "diagnostic_code": "D2",
            "stratum": "stratum_C_underdetermined_4pt_oot_transfer",
            "n_sparse_target_points": 4,
            "is_out_of_template": True,
            "ground_truth_formulas": {
                dom_a: f"{amp_a} * exp(-{k_dec} * u_0) * sin({omega} * u_0 + {phi}) + {c_a}",
                dom_c: f"{amp_c} * exp(-{k_dec} * q_1) * sin({omega} * q_1 + {phi}) + ({c_c})",
            },
            "systematic_steps": [0, 1, 2],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def build_m11_3_d2_donor_controls(base_seed: int = 5026) -> dict[str, HiddenWorldEpisode]:
    """Build companion `donor_deleted` and `donor_corrupted` control episodes for `D2` (`n_train=4`)."""
    d2 = [w for w in build_m11_3_dev_suite(n_worlds=6, base_seed=base_seed) if w.world_id.startswith("D2_")][0]
    tgt_obs = d2.observations[-1]
    tgt_probes = [p for p in d2.heldout_probes if p.domain == tgt_obs.domain]

    del_obs = [
        WorldObservation(
            evidence_id="ep_d2c_0_obs_00",
            step_index=0,
            domain=tgt_obs.domain,
            feature_names=tgt_obs.feature_names,
            x_rows=tgt_obs.x_rows,
            y_values=tgt_obs.y_values,
            tolerance=tgt_obs.tolerance,
        )
    ]
    del_probes = [
        EvaluationProbe(
            probe_id=f"{p.probe_id}_donor_deleted",
            probe_kind=p.probe_kind,
            domain=p.domain,
            feature_names=p.feature_names,
            x_rows=p.x_rows,
            y_values=p.y_values,
            tolerance=p.tolerance,
            active_after_step=0,
        )
        for p in tgt_probes
    ]
    ep_del = HiddenWorldEpisode(
        world_id="D2_control_donor_deleted",
        seed=d2.seed + 1000,
        description="D2 donor-deletion control (`n_train=4` target batch ONLY without donor `d2_da`).",
        observations=del_obs,
        heldout_probes=del_probes,
        active_query_oracle=d2.active_query_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "control_kind": "donor_deleted",
            "systematic_steps": [0],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep_del)

    rng_c = np.random.default_rng(d2.seed + 2000)
    src_t = d2.observations[0]
    u0_c = rng_c.uniform(0.02, 0.14, size=24)
    u1_c = np.linspace(0.25, 5.50, 48)
    # Corrupted non-oscillatory monotone hyperbolic-tangent saturation in donor `d2_da`!
    cor_obs = [
        _make_observation(
            world_id="ep_d2c_1",
            step_index=0,
            domain=src_t.domain,
            feature_names=src_t.feature_names,
            x_arr=np.column_stack([u0_c, rng_c.uniform(-0.4, 0.4, size=24)]),
            y_arr=3.80 * np.tanh(0.95 * u0_c) + rng_c.normal(0.0, 0.008, size=24),
            tolerance=0.070,
        ),
        _make_observation(
            world_id="ep_d2c_1",
            step_index=1,
            domain=src_t.domain,
            feature_names=src_t.feature_names,
            x_arr=np.column_stack([u1_c, rng_c.uniform(-0.4, 0.4, size=48)]),
            y_arr=3.80 * np.tanh(0.95 * u1_c) + rng_c.normal(0.0, 0.010, size=48),
            tolerance=0.075,
        ),
        WorldObservation(
            evidence_id="ep_d2c_1_obs_02",
            step_index=2,
            domain=tgt_obs.domain,
            feature_names=tgt_obs.feature_names,
            x_rows=tgt_obs.x_rows,
            y_values=tgt_obs.y_values,
            tolerance=tgt_obs.tolerance,
        ),
    ]
    cor_probes = [
        EvaluationProbe(
            probe_id=f"{p.probe_id}_donor_corrupted",
            probe_kind=p.probe_kind,
            domain=p.domain,
            feature_names=p.feature_names,
            x_rows=p.x_rows,
            y_values=p.y_values,
            tolerance=p.tolerance,
            active_after_step=2,
        )
        for p in tgt_probes
    ]
    ep_cor = HiddenWorldEpisode(
        world_id="D2_control_donor_corrupted",
        seed=d2.seed + 2000,
        description="D2 incompatible-donor control (monotone `tanh` donor vs damped-oscillator `n_train=4` target).",
        observations=cor_obs,
        heldout_probes=cor_probes,
        active_query_oracle=d2.active_query_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "control_kind": "donor_corrupted",
            "systematic_steps": [0, 1, 2],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep_cor)
    return {"donor_deleted": ep_del, "donor_corrupted": ep_cor}


def _build_d3_multidomain_transfer_chain(seed: int) -> HiddenWorldEpisode:
    rng = np.random.default_rng(seed)
    wid = "D3_multidomain_transfer_chain"
    obs_wid = "ep_d3"
    da, db, dc = "d3_da", "d3_db", "d3_dc"
    fa, fb, fc = ("u_0", "u_1"), ("p_0", "p_1"), ("q_0", "q_1", "q_2")
    # Universal Bateman surge-depletion law across 3 domains (`A + B -> shared * -> C`)
    amp, k_rate, slope_b = 4.40, 2.15, -0.54

    def _bateman(x: np.ndarray) -> np.ndarray:
        return amp * (1.0 - np.exp(-k_rate * x)) + slope_b * x

    obs: list[WorldObservation] = []
    # Step 0 (`d3_da`): Short-time linear limit (`u_0 in [0.01, 0.07]`)
    u0 = rng.uniform(0.01, 0.07, size=24)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=0, domain=da, feature_names=fa,
        x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=24)]),
        y_arr=_bateman(u0) + rng.normal(0.0, 0.008, size=24), tolerance=0.065,
    ))
    # Step 1 (`d3_da`): Full Bateman surge + linear depletion span (`u_0 in [0.15, 6.40]`, `n=48`)
    u1 = np.linspace(0.15, 6.40, 48)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=1, domain=da, feature_names=fa,
        x_arr=np.column_stack([u1, rng.uniform(-0.4, 0.4, size=48)]),
        y_arr=_bateman(u1) + rng.normal(0.0, 0.010, size=48), tolerance=0.070,
    ))
    # Step 2 (`d3_db`, active `p_1`): Moderate 8-point batch -> promotes `A + B` into shared `domain="*"`!
    p1 = np.linspace(0.20, 4.20, 8)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=2, domain=db, feature_names=fb,
        x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=8), p1]),
        y_arr=_bateman(p1) + rng.normal(0.0, 0.008, size=8), tolerance=0.070,
    ))
    # Step 3 (`d3_dc`, active `q_2` in 3D): Ultra-sparse `n_train=4` narrow-range `[0.18, 0.78]` (before peak!)
    # Local fitting on `[0.18, 0.78]` cannot see the negative depletion tail `slope_b * q_2`, whereas chaining
    # from the promoted `domain="*"` Bateman principle predicts `q_2 in [3.50, 7.20]` accurately!
    q2 = np.array([0.18, 0.38, 0.58, 0.78])
    obs.append(_make_observation(
        world_id=obs_wid, step_index=3, domain=dc, feature_names=fc,
        x_arr=np.column_stack([np.array([0.3, -0.2, 0.4, -0.3]), np.array([-0.4, 0.3, -0.1, 0.2]), q2]),
        y_arr=_bateman(q2) + np.array([0.002, -0.002, 0.002, -0.002]), tolerance=0.065,
    ))

    z20 = np.zeros(20)
    u_ood = np.linspace(6.60, 8.60, 20)
    p_ood = np.linspace(4.50, 7.20, 20)
    q_ood = np.linspace(3.50, 7.20, 20)
    u_lim = np.linspace(0.01, 0.07, 20)
    probes = [
        _make_probe(
            probe_id=f"{wid}_probe_trans_da", probe_kind="transition_ood",
            domain=da, feature_names=fa,
            x_arr=np.column_stack([u_ood, z20]), y_arr=_bateman(u_ood),
            tolerance=0.090, active_after_step=1,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_transfer_db", probe_kind="cross_domain_transfer",
            domain=db, feature_names=fb,
            x_arr=np.column_stack([z20, p_ood]), y_arr=_bateman(p_ood),
            tolerance=0.095, active_after_step=2,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_chain_dc", probe_kind="cross_domain_transfer",
            domain=dc, feature_names=fc,
            x_arr=np.column_stack([z20, z20, q_ood]), y_arr=_bateman(q_ood),
            tolerance=0.105, active_after_step=3,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_lim_da", probe_kind="limiting_case",
            domain=da, feature_names=fa,
            x_arr=np.column_stack([u_lim, z20]), y_arr=_bateman(u_lim),
            tolerance=0.065, active_after_step=1,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            x_v = fm["u_0"] if domain == da else (fm["p_1"] if domain == db else fm["q_2"])
            yc = float(_bateman(np.array([max(x_v, 0.0)]))[0])
            out.append(round(float(yc + _deterministic_box_muller_noise(seed, domain, idx, tuple(r), is_int, ivar, 0.010)), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description="D3 3-domain Bateman transfer chain (`A + B -> shared * -> C` with 4-point pre-peak target `C`).",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "diagnostic_code": "D3",
            "stratum": "stratum_BC_three_domain_bateman_chain",
            "is_out_of_template": True,
            "ground_truth_formulas": {
                da: f"{amp} * (1.0 - exp(-{k_rate} * u_0)) + ({slope_b}) * u_0",
                db: f"{amp} * (1.0 - exp(-{k_rate} * p_1)) + ({slope_b}) * p_1",
                dc: f"{amp} * (1.0 - exp(-{k_rate} * q_2)) + ({slope_b}) * q_2",
            },
            "systematic_steps": [0, 1, 2, 3],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_d4_shared_premise_refutation_4th_inst(seed: int) -> HiddenWorldEpisode:
    rng = np.random.default_rng(seed)
    wid = "D4_shared_premise_refutation_4th_inst"
    obs_wid = "ep_d4"
    i1, i2, i3, i4 = "d4_inst_1", "d4_inst_2", "d4_inst_3", "d4_inst_4"
    f1, f2, f3, f4 = ("u_0", "u_1"), ("q_0", "q_1"), ("r_0", "r_1"), ("w_0", "w_1")
    # Shared Bateman premise: on post-peak `[0.12, 2.65]` (`u_peak = 1.45`), pure monotone saturation is rejected
    # (`RMSE > 0.097 > tol 0.075`) while initial asymptotic drift estimate is `b_p1 = -0.39`, and wide-range
    # `[5.60, 8.60]` counterexample on `d4_inst_3` reveals true `b_true = -0.46`!
    amp, k_rate = 4.30, 2.20
    b_p1, b_true = -0.39, -0.46

    def _law(x: np.ndarray, slope: float) -> np.ndarray:
        return amp * (1.0 - np.exp(-k_rate * x)) + slope * x

    obs: list[WorldObservation] = []
    # Step 0 (`d4_inst_1`): ultra-short linear regime (`u_0 in [0.01, 0.07]`)
    u0 = rng.uniform(0.01, 0.07, size=24)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=0, domain=i1, feature_names=f1,
        x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=24)]),
        y_arr=_law(u0, b_p1) + rng.normal(0.0, 0.006, size=24), tolerance=0.065,
    ))
    # Step 1 (`d4_inst_1`): post-peak regime (`u_0 in [0.12, 2.65]`, `n=40`) -> forces Bateman (`b ≈ -0.39`)
    u1 = np.linspace(0.12, 2.65, 40)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=1, domain=i1, feature_names=f1,
        x_arr=np.column_stack([u1, rng.uniform(-0.4, 0.4, size=40)]),
        y_arr=_law(u1, b_p1) + rng.normal(0.0, 0.006, size=40), tolerance=0.075,
    ))
    # Step 2 (`d4_inst_2`, active `q_1`): promotes shared `domain="*"` Bateman principle!
    q1 = np.linspace(0.15, 2.50, 14)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=2, domain=i2, feature_names=f2,
        x_arr=np.column_stack([rng.uniform(-0.3, 0.3, size=14), q1]),
        y_arr=_law(q1, b_p1) + rng.normal(0.0, 0.006, size=14), tolerance=0.075,
    ))
    # Step 3 (`d4_inst_4` — Unseen 4th Dependent Instance! Never touched after Step 3!): binds to shared `*`!
    w1 = np.linspace(0.15, 2.50, 12)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=3, domain=i4, feature_names=f4,
        x_arr=np.column_stack([rng.uniform(-0.3, 0.3, size=12), w1]),
        y_arr=_law(w1, b_p1) + rng.normal(0.0, 0.006, size=12), tolerance=0.075,
    ))
    # Step 4 (`d4_inst_3`, active `r_0`): binds to shared `*`!
    r0 = np.linspace(0.15, 2.50, 12)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=4, domain=i3, feature_names=f3,
        x_arr=np.column_stack([r0, rng.uniform(-0.3, 0.3, size=12)]),
        y_arr=_law(r0, b_p1) + rng.normal(0.0, 0.006, size=12), tolerance=0.075,
    ))
    # Step 5 (`d4_inst_3` ONLY — Wide-Range Counterexample!): `r_0 in [5.60, 8.60]` reveals `b_true = -0.46`
    r_hi = np.linspace(5.60, 8.60, 32)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=5, domain=i3, feature_names=f3,
        x_arr=np.column_stack([r_hi, rng.uniform(-0.3, 0.3, size=32)]),
        y_arr=_law(r_hi, b_true) + rng.normal(0.0, 0.008, size=32), tolerance=0.105,
    ))

    z20 = np.zeros(20)
    w_probe = np.linspace(5.80, 8.60, 20)
    u_probe = np.linspace(5.60, 8.20, 20)
    u_lim = np.linspace(0.01, 0.07, 20)
    probes = [
        _make_probe(
            probe_id=f"{wid}_probe_inst4_propagation", probe_kind="cross_domain_transfer",
            domain=i4, feature_names=f4,
            x_arr=np.column_stack([z20, w_probe]), y_arr=_law(w_probe, b_true),
            tolerance=0.125, active_after_step=5,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_trans_inst1", probe_kind="transition_ood",
            domain=i1, feature_names=f1,
            x_arr=np.column_stack([u_probe, z20]), y_arr=_law(u_probe, b_true),
            tolerance=0.125, active_after_step=5,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_lim_inst1", probe_kind="limiting_case",
            domain=i1, feature_names=f1,
            x_arr=np.column_stack([u_lim, z20]), y_arr=_law(u_lim, b_p1),
            tolerance=0.065, active_after_step=1,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            xv = fm["u_0"] if domain == i1 else (fm["q_1"] if domain == i2 else (fm["r_0"] if domain == i3 else fm["w_1"]))
            yc = float(_law(np.array([max(xv, 0.0)]), b_true)[0])
            out.append(round(float(yc + _deterministic_box_muller_noise(seed, domain, idx, tuple(r), is_int, ivar, 0.010)), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description="D4 shared Bateman premise refutation on Instance 3 propagating via `AncestorReweight` to unseen Instance 4.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "diagnostic_code": "D4",
            "stratum": "stratum_B_fourth_instance_shared_ancestor_propagation",
            "fourth_dependent_instance_domain": i4,
            "fourth_dependent_instance_probe_id": f"{wid}_probe_inst4_propagation",
            "pre_counterexample_step": 3,
            "counterexample_step": 5,
            "is_out_of_template": True,
            "ground_truth_formulas": {
                i1: f"{amp} * (1.0 - exp(-{k_rate} * u_0)) + ({b_true}) * u_0",
                i2: f"{amp} * (1.0 - exp(-{k_rate} * q_1)) + ({b_true}) * q_1",
                i3: f"{amp} * (1.0 - exp(-{k_rate} * r_0)) + ({b_true}) * r_0",
                i4: f"{amp} * (1.0 - exp(-{k_rate} * w_1)) + ({b_true}) * w_1",
            },
            "systematic_steps": [0, 1, 2, 3, 4, 5],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_d5_delayed_retroactive_resolution(seed: int) -> HiddenWorldEpisode:
    rng = np.random.default_rng(seed)
    wid = "D5_delayed_retroactive_resolution"
    obs_wid = "ep_d5"
    da, dc = "d5_da", "d5_dc"
    fa, fc = ("u_0", "u_1"), ("q_0", "q_1")
    # Delayed retroactive OOT resolution:
    # At Step 1 (`t=1`), `d5_dc` observes an underdetermined `n=4` narrow-arc batch (`4 < 5` wave parameters) BEFORE
    # `d5_da` discovers the full damped wave at Step 2 (`n=52`). FullHegel falsifies premature 4-point overfitting at
    # `t=1` via `AcquireObservation` (`ep_d5_obs_01` stays `unresolved`), discovers the wave in `d5_da` at `t=2`
    # (`Generalize`), and transfers it via `Unify` at `t=3` (`n=4` narrow batch), retroactively resolving `t=1`!
    amp_a, c_a = 2.50, 0.30
    amp_c, c_c = 1.85, -0.25
    k_dec, omega, phi = 0.26, 2.45, 0.30

    def _fa(u: np.ndarray) -> np.ndarray:
        return amp_a * np.exp(-k_dec * u) * np.sin(omega * u + phi) + c_a

    def _fc(q: np.ndarray) -> np.ndarray:
        return amp_c * np.exp(-k_dec * q) * np.sin(omega * q + phi) + c_c

    obs: list[WorldObservation] = []
    # Step 0 (`d5_da`): Small-u linear tangent limit (`H_0`)
    u0 = rng.uniform(0.02, 0.11, size=24)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=0, domain=da, feature_names=fa,
        x_arr=np.column_stack([u0, rng.uniform(-0.4, 0.4, size=24)]),
        y_arr=_fa(u0) + rng.normal(0.0, 0.008, size=24), tolerance=0.065,
    ))
    # Step 1 (`t=1` — Underdetermined Early Anomaly in `d5_dc`, `n=4 < 5` params, before `d5_da` wave discovery!)
    q1_s1 = np.array([0.25, 0.55, 0.85, 1.15])
    q0_s1 = np.array([-0.30, 0.25, -0.20, 0.35])
    obs.append(_make_observation(
        world_id=obs_wid, step_index=1, domain=dc, feature_names=fc,
        x_arr=np.column_stack([q0_s1, q1_s1]),
        y_arr=_fc(q1_s1) + np.array([0.003, -0.003, 0.002, -0.002]),
        tolerance=0.065,
    ))
    # Step 2 (`t=2` — Dense Discovery in `d5_da`): `n=52` dense multi-cycle wave (`u_0 in [0.20, 5.80]`)
    u2 = np.linspace(0.20, 5.80, 52)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=2, domain=da, feature_names=fa,
        x_arr=np.column_stack([u2, rng.uniform(-0.4, 0.4, size=52)]),
        y_arr=_fa(u2) + rng.normal(0.0, 0.010, size=52), tolerance=0.075,
    ))
    # Step 3 (`t=3` — Sparse `n=4` Batch in `d5_dc` after `d5_da` donor exists):
    # `Unify` transfers `(k_dec, omega, phi)` onto `q_1`, resolving Step 3 AND retroactively resolving Step 1!
    q1_s3 = np.array([0.32, 0.62, 0.92, 1.22])
    q0_s3 = np.array([-0.25, 0.20, -0.15, 0.30])
    obs.append(_make_observation(
        world_id=obs_wid, step_index=3, domain=dc, feature_names=fc,
        x_arr=np.column_stack([q0_s3, q1_s3]),
        y_arr=_fc(q1_s3) + np.array([0.002, -0.002, 0.003, -0.003]), tolerance=0.065,
    ))

    z24 = np.zeros(24)
    z20 = np.zeros(20)
    q_unseen = np.linspace(1.60, 5.80, 24)
    u_ood = np.linspace(5.95, 7.40, 20)
    u_lim = np.linspace(0.02, 0.11, 20)
    probes = [
        _make_probe(
            probe_id=f"{wid}_probe_transfer_unseen_dc", probe_kind="cross_domain_transfer",
            domain=dc, feature_names=fc,
            x_arr=np.column_stack([z24, q_unseen]), y_arr=_fc(q_unseen),
            tolerance=0.095, active_after_step=3,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_trans_da", probe_kind="transition_ood",
            domain=da, feature_names=fa,
            x_arr=np.column_stack([u_ood, z20]), y_arr=_fa(u_ood),
            tolerance=0.095, active_after_step=2,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_lim_da", probe_kind="limiting_case",
            domain=da, feature_names=fa,
            x_arr=np.column_stack([u_lim, z20]), y_arr=_fa(u_lim),
            tolerance=0.065, active_after_step=2,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            yc = float(_fa(np.array([fm["u_0"]]))[0]) if domain == da else float(_fc(np.array([fm["q_1"]]))[0])
            out.append(round(float(yc + _deterministic_box_muller_noise(seed, domain, idx, tuple(r), is_int, ivar, 0.010)), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description="D5 delayed retroactive resolution (`t=1` underdetermined `n=4` anomaly resolved at `t=3` via cross-domain OOT `Unify`).",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "diagnostic_code": "D5",
            "stratum": "stratum_D_delayed_retroactive_oot_resolution",
            "delayed_anomaly_evidence_id": f"{obs_wid}_obs_01",
            "is_out_of_template": True,
            "ground_truth_formulas": {
                da: f"{amp_a} * exp(-{k_dec} * u_0) * sin({omega} * u_0 + {phi}) + {c_a}",
                dc: f"{amp_c} * exp(-{k_dec} * q_1) * sin({omega} * q_1 + {phi}) + ({c_c})",
            },
            "systematic_steps": [0, 1, 2, 3],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_d6_negative_control_noise_and_false_commonality(seed: int) -> HiddenWorldEpisode:
    rng = np.random.default_rng(seed)
    wid = "D6_negative_control_noise_and_false_commonality"
    obs_wid = "ep_d6"
    d1, d2, d3 = "d6_da", "d6_db", "d6_dc"
    f1, f2, f3 = ("u_0", "u_1"), ("v_0", "v_1"), ("w_0", "w_1")
    c0, c1 = 0.55, 1.95
    amp_exp, k_exp = 3.90, 1.85
    amp_sin, w_sin = 2.30, 2.55

    obs: list[WorldObservation] = []
    # Step 0 (`d1`): Clean affine baseline `0.55 + 1.95 * u_0`
    u0 = np.linspace(0.20, 3.20, 28)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=0, domain=d1, feature_names=f1,
        x_arr=np.column_stack([u0, rng.uniform(-1.0, 1.0, size=28)]),
        y_arr=c0 + c1 * u0 + rng.normal(0.0, 0.015, size=28), tolerance=0.075,
    ))
    # Steps 1 & 2 (`d1`): Zero-mean white-noise shocks -> tests `NoChange` restraint!
    for n_st in (1, 2):
        un = rng.uniform(0.20, 3.20, size=28)
        wn = rng.normal(0.0, 0.095, size=28)
        wn -= float(np.mean(wn))
        obs.append(_make_observation(
            world_id=obs_wid, step_index=n_st, domain=d1, feature_names=f1,
            x_arr=np.column_stack([un, rng.uniform(-1.0, 1.0, size=28)]),
            y_arr=c0 + c1 * un + wn, tolerance=0.070,
        ))

    # Steps 3 & 4 (`d2`): Monotone exponential saturation `3.90 * (1 - exp(-1.85 * v_0))`
    v3 = rng.uniform(0.01, 0.08, size=24)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=3, domain=d2, feature_names=f2,
        x_arr=np.column_stack([v3, rng.uniform(-0.4, 0.4, size=24)]),
        y_arr=amp_exp * (1.0 - np.exp(-k_exp * v3)) + rng.normal(0.0, 0.008, size=24), tolerance=0.065,
    ))
    v4 = np.linspace(0.20, 4.80, 36)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=4, domain=d2, feature_names=f2,
        x_arr=np.column_stack([v4, rng.uniform(-0.4, 0.4, size=36)]),
        y_arr=amp_exp * (1.0 - np.exp(-k_exp * v4)) + rng.normal(0.0, 0.010, size=36), tolerance=0.075,
    ))

    # Steps 5 & 6 (`d3`): Structurally incompatible undamped harmonic wave `2.30 * sin(2.55 * w_0)` -> MUST NOT `Unify`!
    w5 = rng.uniform(0.02, 0.11, size=24)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=5, domain=d3, feature_names=f3,
        x_arr=np.column_stack([w5, rng.uniform(-0.4, 0.4, size=24)]),
        y_arr=amp_sin * np.sin(w_sin * w5) + rng.normal(0.0, 0.008, size=24), tolerance=0.065,
    ))
    w6 = np.linspace(0.25, 5.20, 44)
    obs.append(_make_observation(
        world_id=obs_wid, step_index=6, domain=d3, feature_names=f3,
        x_arr=np.column_stack([w6, rng.uniform(-0.4, 0.4, size=44)]),
        y_arr=amp_sin * np.sin(w_sin * w6) + rng.normal(0.0, 0.010, size=44), tolerance=0.075,
    ))

    z20 = np.zeros(20)
    u_ood = np.linspace(3.50, 5.20, 20)
    v_ood = np.linspace(5.00, 7.20, 20)
    w_ood = np.linspace(5.40, 7.20, 20)
    probes = [
        _make_probe(
            probe_id=f"{wid}_probe_ood_d1", probe_kind="transition_ood",
            domain=d1, feature_names=f1,
            x_arr=np.column_stack([u_ood, z20]), y_arr=c0 + c1 * u_ood,
            tolerance=0.095, active_after_step=2,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_ood_d2", probe_kind="transition_ood",
            domain=d2, feature_names=f2,
            x_arr=np.column_stack([v_ood, z20]), y_arr=amp_exp * (1.0 - np.exp(-k_exp * v_ood)),
            tolerance=0.095, active_after_step=4,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_ood_d3", probe_kind="transition_ood",
            domain=d3, feature_names=f3,
            x_arr=np.column_stack([w_ood, z20]), y_arr=amp_sin * np.sin(w_sin * w_ood),
            tolerance=0.095, active_after_step=6,
        ),
        _make_probe(
            probe_id=f"{wid}_probe_lim_d1", probe_kind="limiting_case",
            domain=d1, feature_names=f1,
            x_arr=np.column_stack([np.linspace(0.25, 1.20, 20), z20]),
            y_arr=c0 + c1 * np.linspace(0.25, 1.20, 20),
            tolerance=0.075, active_after_step=2,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain == d1:
                yc = c0 + c1 * fm["u_0"]
            elif domain == d2:
                yc = amp_exp * (1.0 - math.exp(-k_exp * max(fm["v_0"], 0.0)))
            elif domain == d3:
                yc = amp_sin * math.sin(w_sin * fm["w_0"])
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(float(yc + _deterministic_box_muller_noise(seed, domain, idx, tuple(r), is_int, ivar, 0.012)), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description="D6 negative control combining pure-noise restraint (`NoChange`) and incompatible physics (`Unify == 0`).",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "diagnostic_code": "D6",
            "stratum": "stratum_E_negative_control_noise_and_false_commonality",
            "is_negative_control": True,
            "is_out_of_template": True,
            "ground_truth_formulas": {
                d1: f"{c0} + {c1} * u_0",
                d2: f"{amp_exp} * (1.0 - exp(-{k_exp} * v_0))",
                d3: f"{amp_sin} * sin({w_sin} * w_0)",
            },
            "systematic_steps": [0, 3, 4, 5, 6],
            "noise_only_steps": [1, 2],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


__all__ = [
    "COST_POLICY_VERSION",
    "HOST_OWNED_CONCEPT_SPEC_KEYS",
    "HOST_OWNED_WORMHOLE_SPEC_KEYS",
    "InfraExecutionPausedError",
    "IsolatedGPTTheoryProposer",
    "M11_3_DEV_ARMS",
    "ProposerCallReceipt",
    "allowed_operations_for_engine_arm",
    "assert_hierarchical_ledger_conservation",
    "build_m11_3_d2_donor_controls",
    "build_m11_3_dev_suite",
    "build_patch_output_json_schema",
    "build_public_proposer_context",
    "compute_prompt_schema_digest",
    "compute_prompt_and_schema_digest",
    "compute_scope1_v2_cost_units",
    "prompt_schema_digest",
    "resolve_m11_3_arm_spec",
    "strip_host_owned_provenance",
    "verify_sandbox_isolation",
]
