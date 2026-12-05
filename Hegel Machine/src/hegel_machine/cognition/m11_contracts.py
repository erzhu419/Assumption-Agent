"""Shared data contracts and anti-leakage protocols for Hegel Machine M11 (Global Dialectical Theory Evolution).

Strict invariants:
  1. `WorldObservation` exposes ONLY observable inputs `x`, observed targets `y`, domain tag,
     intervention metadata (`intervened_var`), and pre-specified evaluation tolerance `tolerance`.
     It MUST NEVER carry hidden ground-truth equations, hidden family labels, latent confounders
     (unless explicitly observed as a measured column in `x`), or expected revision action labels.
  2. `ExplanationObligation` records immutable historical evidence plus the active theory's
     explanation path, bound node versions, residual, and incremental verification certificate hash.
  3. `ConservativeExtensionCert` implements the live, data-computed (zero-fixture) version of the
     six dialectical promotion relations from `assumption_os/conservative_generalization_gate.py`:
     `GENERALIZES`, `REDUCES_TO_UNDER_SCOPE`, `EXPLAINS_RESIDUAL`, `PRESERVES_SUCCESS_CASES`,
     `MODIFIES_BOUNDARY_OF`, and `PREDICTION_READY`. Independent observations can subsequently
     establish `PREDICTS_NEW_CASE`.
"""

from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
import hashlib
import json
import keyword
import math
import re
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from .wormhole_forest import (
    ObservationMap,
    PERMISSION_ORDER,
    ScaleMap,
    authorize_abstraction_use,
    compose_wormhole_chain,
)

if TYPE_CHECKING:
    from .m11_theory_state import GlobalTheoryState

evaluate_permission_gate = authorize_abstraction_use

_IMMUTABLE_SCALAR_TYPES = (str, int, float, bool, type(None), bytes)


def _fast_copy_plain(obj: Any) -> Any:
    """Fast exact copy for nested JSON/numpy primitives without `copy.deepcopy` memo overhead."""
    t = type(obj)
    if t in _IMMUTABLE_SCALAR_TYPES:
        return obj
    if t is dict:
        return {k: _fast_copy_plain(v) for k, v in obj.items()}
    if t is list:
        return [_fast_copy_plain(v) for v in obj]
    if t is tuple:
        return tuple(_fast_copy_plain(v) for v in obj)
    if t is set:
        return {_fast_copy_plain(v) for v in obj}
    if t is np.ndarray and not obj.dtype.hasobject:
        return obj.copy()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj
    return deepcopy(obj)


def _assert_json_finite(obj: Any) -> None:
    """Fast equivalent of `json.dumps(obj, sort_keys=True, allow_nan=False)` without string serialization."""
    t = type(obj)
    if t is str or t is int or t is bool or obj is None:
        return
    if t is float:
        if not math.isfinite(obj):
            raise ValueError("Out of range float values are not JSON compliant")
        return
    if t is dict:
        if not obj:
            return
        for k, v in obj.items():
            if type(k) is not str:
                json.dumps(obj, sort_keys=True, allow_nan=False)
                return
            _assert_json_finite(v)
        return
    if t is list or t is tuple:
        for item in obj:
            _assert_json_finite(item)
        return
    json.dumps(obj, sort_keys=True, allow_nan=False)

GENERALIZED_WORMHOLE_MORPHISM_KINDS: tuple[str, ...] = (
    "role_permutation",
    "affine_scale",
    "conjugate_transform",
    "approximate_commutativity",
    "composed_chain",
)

GENERALIZED_WORMHOLE_STATUSES: tuple[str, ...] = (
    "candidate",
    "validated",
    "stale_requires_reverify",
    "revoked",
)

CONCEPT_EPISTEMIC_STATUSES: tuple[str, ...] = (
    "candidate",
    "semantically_verified",
    "transfer_validated",
    "active",
    "deprecated",
    "refuted",
    "archived",
)

CONCEPT_PARAMETER_SCOPES: frozenset[str] = frozenset({"shared", "domain", "instance"})
CONCEPT_LIFECYCLE_STATES: frozenset[str] = frozenset({"active", "deprecated", "archived"})
CONCEPT_SCOPE_TIERS: frozenset[str] = frozenset({"global", "domain", "instance"})
PARAMETER_GAUGE_VERSION: str = "u3_ref_gauge_v1"

U4_EPISTEMIC_TIERS: tuple[str, ...] = (
    "local_verified",
    "transfer_supported",
    "active_shared",
)
SHARED_DEPENDENCY_AMBIGUITY_STATES: tuple[str, ...] = (
    "none",
    "underdetermined",
    "partial_regime",
    "contested",
)
PARAMETER_IDENTIFIABILITY_STATUSES: frozenset[str] = frozenset(
    {"identified", "regularized", "unidentified"}
)

CONCEPT_PROPOSAL_MODES: frozenset[str] = frozenset(
    {"deterministic_grammar", "open_dialectical", "auto"}
)

UNIFIED_NLL_MDL_MODE: str = "unified_nll_mdl"
DEFAULT_PUBLIC_NOISE_SCALE_RATIO: float = 0.20

_ALLOWED_CONCEPT_PRIMITIVES: frozenset[str] = frozenset(
    {
        "abs",
        "sqrt",
        "log1p",
        "exp",
        "tanh",
        "sin",
        "cos",
        "maximum",
        "minimum",
    }
)

RESERVED_CONCEPT_IDENTIFIERS: frozenset[str] = _ALLOWED_CONCEPT_PRIMITIVES | frozenset(
    {
        "log",
        "min",
        "max",
        "sum",
        "pow",
        "len",
        "int",
        "float",
        "bool",
        "str",
        "dict",
        "list",
        "tuple",
        "set",
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "True",
        "False",
        "None",
    }
)


M11_REQUIRED_PROMOTION_RELATIONS: tuple[str, ...] = (
    "GENERALIZES",
    "REDUCES_TO_UNDER_SCOPE",
    "EXPLAINS_RESIDUAL",
    "PRESERVES_SUCCESS_CASES",
    "MODIFIES_BOUNDARY_OF",
    "PREDICTION_READY",
)

M11_LEGACY_ACTION_SPACE: tuple[str, ...] = (
    "NoChange",
    "Reuse",
    "LocalRefit",
    "AncestorReweight",
    "Specialize",
    "Generalize",
    "Reground",
    "Unify",
    "Collapse",
    "Rewire",
    "Merge",
    "AcquireObservation",
)

M11_ACTION_SPACE: tuple[str, ...] = (
    *M11_LEGACY_ACTION_SPACE,
    "InventOperator",
)

M11_ABLATION_ARMS: tuple[str, ...] = (
    "FlatArchive",   # Arm A: independent per-episode memorization / flat archive
    "GrowingTree",   # Arm B: downward specialization & local refit only (no upward abstraction)
    "FixedGraph",    # Arm C: parametric reweight on fixed topology only
    "WormholeDAG",   # Arm D: split + reweight + lateral reuse + local merge (M10-style, no upward Generalize/Reground/Collapse)
    "FullHegel",     # Arm E: full M11 dialectical engine (all operators + Dynamic Revision Blanket + GlobalConsistencyGate)
    "EqualExprLocal",  # Arm F: equal expression search with domain-local revisions
)

VALID_IN_SCOPE = "VALID_IN_SCOPE"
EXTRAPOLATED_UNVERIFIED = "EXTRAPOLATED_UNVERIFIED"
OUT_OF_SCOPE = "OUT_OF_SCOPE"
EXECUTION_ERROR = "EXECUTION_ERROR"
NONFINITE = "NONFINITE"
UNEXPLAINED = "UNEXPLAINED"
PREDICTION_STATUSES = frozenset({
    VALID_IN_SCOPE, EXTRAPOLATED_UNVERIFIED, OUT_OF_SCOPE, EXECUTION_ERROR, NONFINITE, UNEXPLAINED,
})

FORBIDDEN_OBSERVATION_KEYS: frozenset[str] = frozenset(
    {
        "oracle_action",
        "expected_action",
        "ground_truth_expr",
        "hidden_formula",
        "hidden_family",
        "hidden_regime",
        "true_causal_graph",
        "stage_action_label",
    }
)


def canonical_json_hash(payload: Any, length: int = 16) -> str:
    """Deterministic SHA-256 digest over canonical JSON representation."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


@dataclass
class PredictionResult:
    """Row-wise execution and applicability evidence for a prediction batch."""

    values: np.ndarray | tuple[float, ...]
    valid_mask: tuple[bool, ...]
    in_scope_mask: tuple[bool, ...]
    explanation_path: list[str]
    bound_node_versions: dict[str, int]
    execution_status: str
    failure_reason: str = ""
    executed_concept_versions: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.execution_status not in PREDICTION_STATUSES:
            raise ValueError(f"Unknown prediction execution status: {self.execution_status}")
        if len(self.values) != len(self.valid_mask) or len(self.values) != len(self.in_scope_mask):
            raise ValueError("Prediction values and row masks must have equal lengths")
        self.executed_concept_versions = {
            str(k): int(v) for k, v in sorted((self.executed_concept_versions or {}).items(), key=lambda kv: str(kv[0]))
        }

    @property
    def is_valid_in_scope(self) -> bool:
        return (
            self.execution_status == VALID_IN_SCOPE
            and bool(self.explanation_path)
            and bool(self.valid_mask)
            and all(self.valid_mask)
            and all(self.in_scope_mask)
            and bool(np.all(np.isfinite(self.values)))
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "values": [float(v) if math.isfinite(v) else None for v in self.values],
            "valid_mask": [bool(value) for value in self.valid_mask],
            "in_scope_mask": [bool(value) for value in self.in_scope_mask],
            "explanation_path": list(self.explanation_path),
            "bound_node_versions": dict(self.bound_node_versions),
            "execution_status": self.execution_status,
            "failure_reason": self.failure_reason,
        }
        if self.executed_concept_versions:
            out["executed_concept_versions"] = dict(self.executed_concept_versions)
        return out

    def fast_clone(self) -> PredictionResult:
        vals = self.values.copy() if isinstance(self.values, np.ndarray) else self.values
        obj = PredictionResult.__new__(PredictionResult)
        obj.values = vals
        obj.valid_mask = self.valid_mask
        obj.in_scope_mask = self.in_scope_mask
        obj.explanation_path = list(self.explanation_path)
        obj.bound_node_versions = dict(self.bound_node_versions)
        obj.execution_status = self.execution_status
        obj.failure_reason = self.failure_reason
        obj.executed_concept_versions = dict(self.executed_concept_versions)
        return obj

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredictionResult:
        return cls(
            values=tuple(float(v) if v is not None else math.nan for v in data["values"]),
            valid_mask=tuple(bool(value) for value in data["valid_mask"]),
            in_scope_mask=tuple(bool(value) for value in data["in_scope_mask"]),
            explanation_path=list(data["explanation_path"]),
            bound_node_versions=dict(data["bound_node_versions"]),
            execution_status=data["execution_status"],
            failure_reason=data.get("failure_reason", ""),
            executed_concept_versions={
                str(k): int(v) for k, v in (data.get("executed_concept_versions") or {}).items()
            },
        )


@dataclass(frozen=True)
class WorldObservation:
    """Public, zero-leakage empirical batch presented to the online theory engine at step `t`."""

    evidence_id: str
    step_index: int
    domain: str
    feature_names: tuple[str, ...]
    x_rows: tuple[tuple[float, ...], ...]
    y_values: tuple[float, ...]
    tolerance: float
    is_interventional: bool = False
    intervened_var: str | None = None
    noise_std_hint: float | None = None
    observable_context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        context = object.__getattribute__(self, "observable_context")
        if not isinstance(context, dict):
            raise ValueError("observable_context must be a dictionary")
        try:
            json.dumps(context, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("observable_context must contain canonical JSON data") from exc
        pending: list[Any] = [context]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                if not all(isinstance(key, str) for key in value):
                    raise ValueError("observable_context keys must be strings")
                bad = value.keys() & FORBIDDEN_OBSERVATION_KEYS
                if bad:
                    raise ValueError(f"Zero-leakage violation: forbidden keys in observable_context: {sorted(bad)}")
                pending.extend(value.values())
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
        feature_names = tuple(self.feature_names)
        x_rows = tuple(tuple(row) for row in self.x_rows)
        y_values = tuple(self.y_values)
        if len(x_rows) != len(y_values):
            raise ValueError(f"x_rows ({len(x_rows)}) and y_values ({len(y_values)}) length mismatch")
        if any(len(row) != len(feature_names) for row in x_rows):
            raise ValueError("Every x_rows column width must match feature_names")
        if any(not math.isfinite(value) for row in x_rows for value in row):
            raise ValueError("x_rows must contain only finite values")
        if any(not math.isfinite(value) for value in y_values):
            raise ValueError("y_values must contain only finite values")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and strictly positive")
        if self.is_interventional and self.intervened_var is not None and self.intervened_var not in feature_names:
            raise ValueError("intervened_var must be one of feature_names")
        object.__setattr__(self, "step_index", int(self.step_index))
        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "x_rows", tuple(tuple(float(value) for value in row) for row in x_rows))
        object.__setattr__(self, "y_values", tuple(float(value) for value in y_values))
        object.__setattr__(self, "tolerance", float(self.tolerance))
        object.__setattr__(self, "is_interventional", bool(self.is_interventional))
        if self.noise_std_hint is not None:
            object.__setattr__(self, "noise_std_hint", float(self.noise_std_hint))
        object.__setattr__(self, "observable_context", deepcopy(context))

    def __getattribute__(self, name: str) -> Any:
        value = object.__getattribute__(self, name)
        # Preserve the public dict/list interface without giving out mutable evidence.
        return deepcopy(value) if name == "observable_context" else value

    def observation_digest(self) -> str:
        return canonical_json_hash(self.to_dict(), length=64)

    def measurement_content_digest(self) -> str:
        """Hash the measured batch independently of its observation identity."""
        return canonical_json_hash(
            [
                self.domain,
                list(self.feature_names),
                [list(row) for row in self.x_rows],
                list(self.y_values),
                self.tolerance,
                self.is_interventional,
                self.intervened_var,
            ],
            length=64,
        )

    def measurement_provenance_key(self) -> str | None:
        """Identify a declared acquisition or replay of this exact batch."""
        context = self.observable_context
        for key in ("replay_of_evidence_id", "acquisition_id"):
            prov_id = context.get(key)
            if isinstance(prov_id, str) and prov_id:
                return canonical_json_hash([prov_id, self.measurement_content_digest()], length=64)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "step_index": self.step_index,
            "domain": self.domain,
            "feature_names": list(self.feature_names),
            "x_rows": [list(r) for r in self.x_rows],
            "y_values": list(self.y_values),
            "tolerance": self.tolerance,
            "is_interventional": self.is_interventional,
            "intervened_var": self.intervened_var,
            "noise_std_hint": self.noise_std_hint,
            "observable_context": self.observable_context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorldObservation":
        return cls(
            evidence_id=str(data["evidence_id"]),
            step_index=int(data["step_index"]),
            domain=str(data["domain"]),
            feature_names=tuple(str(f) for f in data["feature_names"]),
            x_rows=tuple(tuple(float(v) for v in row) for row in data["x_rows"]),
            y_values=tuple(float(v) for v in data["y_values"]),
            tolerance=float(data["tolerance"]),
            is_interventional=bool(data.get("is_interventional", False)),
            intervened_var=(str(data["intervened_var"]) if data.get("intervened_var") is not None else None),
            noise_std_hint=(float(data["noise_std_hint"]) if data.get("noise_std_hint") is not None else None),
            observable_context=data.get("observable_context") or {},
        )


@dataclass(frozen=True)
class EvaluationProbe:
    """Held-out evaluation batch NEVER revealed during online theory revision.

    Used strictly offline after each step or end-of-episode to score:
      - `transition_ood`: unseen intermediate/coupled transition regimes between old branches;
      - `interventional_ood`: unseen causal interventions testing whether confounding was genuinely resolved;
      - `limiting_case`: historical limiting domains testing `REDUCES_TO_UNDER_SCOPE`;
      - `cross_domain_transfer`: unseen target-domain samples testing `Unify` / wormhole generalization.
    """

    probe_id: str
    probe_kind: str  # "transition_ood" | "interventional_ood" | "limiting_case" | "cross_domain_transfer"
    domain: str
    feature_names: tuple[str, ...]
    x_rows: tuple[tuple[float, ...], ...]
    y_values: tuple[float, ...]
    tolerance: float
    is_interventional: bool = False
    intervened_var: str | None = None
    active_after_step: int = 0


# Optional active-query oracle callback for `AcquireObservation`:
# Given `(domain, feature_names, query_x_rows, is_interventional, intervened_var)`, returns observed `y_values`.
ActiveQueryOracleFn = Callable[
    [str, tuple[str, ...], list[tuple[float, ...]], bool, str | None],
    list[float],
]


@dataclass
class ExplanationObligation:
    """Persistent historical evidence obligation tracked inside `GlobalTheoryState.obligations` (`Omega_t`)."""

    evidence_id: str
    domain: str
    observation_digest: str
    observation: WorldObservation
    tolerance: float
    explanation_path: list[str] = field(default_factory=list)
    bound_node_versions: dict[str, int] = field(default_factory=dict)
    bound_guard_digest: str = ""
    residual_rmse: float = float("inf")
    residual_max_abs: float = float("inf")
    epistemic_status: str = "unresolved"
    certificate_hash: str = ""
    ever_validated: bool = False
    first_validated_at: int | None = None
    execution_status: str = UNEXPLAINED
    failure_reason: str = ""
    prediction_result: PredictionResult | None = None
    bound_concept_versions: dict[str, int] = field(default_factory=dict)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"evidence_id", "domain", "observation_digest", "observation", "tolerance"} and name in self.__dict__:
            raise AttributeError(f"Historical evidence field {name} is immutable")
        if name == "epistemic_status":
            value = {"reinterpreted": "explained", "noisy_accepted": "noise_compatible"}.get(value, value)
            if value not in {"explained", "unresolved", "noise_compatible", "refuted"}:
                raise ValueError(f"Unknown obligation epistemic status: {value}")
        super().__setattr__(name, value)

    @property
    def is_currently_validated(self) -> bool:
        result = self.prediction_result
        return (
            self.execution_status == VALID_IN_SCOPE
            and bool(self.explanation_path)
            and math.isfinite(self.residual_rmse)
            and self.residual_rmse <= self.tolerance
            and result is not None
            and result.is_valid_in_scope
            and len(result.values) == len(self.observation.y_values)
            and result.explanation_path == self.explanation_path
            and result.bound_node_versions == self.bound_node_versions
            and result.executed_concept_versions == self.bound_concept_versions
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "evidence_id": self.evidence_id,
            "domain": self.domain,
            "observation_digest": self.observation_digest,
            "observation": self.observation.to_dict(),
            "tolerance": self.tolerance,
            "explanation_path": list(self.explanation_path),
            "bound_node_versions": dict(self.bound_node_versions),
            "bound_guard_digest": self.bound_guard_digest,
            "residual_rmse": self.residual_rmse,
            "residual_max_abs": self.residual_max_abs,
            "epistemic_status": self.epistemic_status,
            "certificate_hash": self.certificate_hash,
            "ever_validated": self.ever_validated,
            "first_validated_at": self.first_validated_at,
            "execution_status": self.execution_status,
            "failure_reason": self.failure_reason,
            "prediction_result": self.prediction_result.to_dict() if self.prediction_result is not None else None,
        }
        if self.bound_concept_versions:
            out["bound_concept_versions"] = dict(sorted(self.bound_concept_versions.items(), key=lambda kv: str(kv[0])))
        return out

    def fast_clone(self) -> "ExplanationObligation":
        obj = ExplanationObligation.__new__(ExplanationObligation)
        d = obj.__dict__
        d["evidence_id"] = self.evidence_id
        d["domain"] = self.domain
        d["observation_digest"] = self.observation_digest
        d["observation"] = self.observation
        d["tolerance"] = self.tolerance
        d["explanation_path"] = list(self.explanation_path)
        d["bound_node_versions"] = dict(self.bound_node_versions)
        d["bound_guard_digest"] = self.bound_guard_digest
        d["residual_rmse"] = self.residual_rmse
        d["residual_max_abs"] = self.residual_max_abs
        d["epistemic_status"] = self.epistemic_status
        d["certificate_hash"] = self.certificate_hash
        d["ever_validated"] = self.ever_validated
        d["first_validated_at"] = self.first_validated_at
        d["execution_status"] = self.execution_status
        d["failure_reason"] = self.failure_reason
        d["prediction_result"] = self.prediction_result.fast_clone() if self.prediction_result is not None else None
        d["bound_concept_versions"] = dict(self.bound_concept_versions)
        return obj

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExplanationObligation":
        observation = WorldObservation.from_dict(data["observation"])
        if (data["evidence_id"], data["domain"], float(data["tolerance"])) != (
            observation.evidence_id, observation.domain, observation.tolerance,
        ):
            raise ValueError(f"Evidence binding mismatch for {observation.evidence_id}")
        digest = observation.observation_digest()
        stored_digest = str(data["observation_digest"])
        if stored_digest != digest:
            legacy = observation.to_dict()
            for key in ("step_index", "observable_context", "noise_std_hint"):
                del legacy[key]
            if stored_digest != canonical_json_hash(legacy):
                raise ValueError(f"Evidence digest mismatch for {observation.evidence_id}")
        result_obj = PredictionResult.from_dict(data["prediction_result"]) if data.get("prediction_result") is not None else None
        raw_bcv = data.get("bound_concept_versions")
        if raw_bcv is not None:
            bcv = {str(k): int(v) for k, v in raw_bcv.items()}
        elif result_obj is not None and result_obj.executed_concept_versions:
            bcv = dict(result_obj.executed_concept_versions)
        else:
            bcv = {}
        obligation = cls(
            evidence_id=str(data["evidence_id"]),
            domain=str(data["domain"]),
            observation_digest=digest,
            observation=observation,
            tolerance=float(data["tolerance"]),
            explanation_path=list(data.get("explanation_path") or []),
            bound_node_versions={str(k): int(v) for k, v in (data.get("bound_node_versions") or {}).items()},
            bound_guard_digest=str(data.get("bound_guard_digest") or ""),
            residual_rmse=float(data.get("residual_rmse", float("inf"))),
            residual_max_abs=float(data.get("residual_max_abs", float("inf"))),
            epistemic_status=str(data.get("epistemic_status", "unresolved")),
            certificate_hash=str(data.get("certificate_hash") or ""),
            ever_validated=bool(data.get("ever_validated", False)),
            first_validated_at=(int(data["first_validated_at"]) if data.get("first_validated_at") is not None else None),
            execution_status=str(data.get("execution_status", UNEXPLAINED)),
            failure_reason=str(data.get("failure_reason", "")),
            prediction_result=result_obj,
            bound_concept_versions=bcv,
        )
        if obligation.epistemic_status == "explained" and not obligation.is_currently_validated:
            obligation.epistemic_status = "unresolved"
        return obligation


def _string_tuple(value: Any, name: str, *, unique: bool = False) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} must be a sequence of nonempty strings")
    if unique and len(set(value)) != len(value):
        raise ValueError(f"{name} must contain unique strings")
    return tuple(value)


def _parameter_spec(
    linear: Any, nonlinear: Any, bounds: Any,
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, tuple[float | None, float | None]]]:
    linear = _string_tuple(linear, "linear_parameters", unique=True)
    nonlinear = _string_tuple(nonlinear, "nonlinear_parameters", unique=True)
    parameters = set(linear) | set(nonlinear)
    if set(linear) & set(nonlinear) or any(not name.isidentifier() or keyword.iskeyword(name) for name in parameters):
        raise ValueError("Symbolic parameter names must be distinct Python identifiers")
    if not isinstance(bounds, dict) or not set(bounds) <= parameters:
        raise ValueError("parameter_constraints must refer to declared parameters")
    constraints: dict[str, tuple[float | None, float | None]] = {}
    for name, pair in bounds.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Parameter {name} requires a lower and upper bound")
        if any(value is not None and not _is_finite_number(value) for value in pair):
            raise ValueError(f"Parameter {name} bounds must be finite numbers or None")
        lo, hi = (float(value) if value is not None else None for value in pair)
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"Parameter {name} lower bound exceeds its upper bound")
        constraints[name] = lo, hi
    return linear, nonlinear, constraints


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(value)


def _dict_records(value: Any, name: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{name} must be a sequence of dictionaries")
    records = tuple(deepcopy(value))
    json.dumps(records, sort_keys=True, allow_nan=False)
    return records


@lru_cache(maxsize=4096)
def _validate_concept_body_ast_cached(
    body_ir_stripped: str,
    concept_id: str,
    allowed_vars: frozenset[str],
    declared_dep_concepts: frozenset[str],
) -> tuple[bool, frozenset[str], str]:
    try:
        tree = ast.parse(body_ir_stripped, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        return False, frozenset(), f"Invalid ConceptContract body_ir syntax {body_ir_stripped!r}: {exc}"

    called_concepts: set[str] = set()

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _walk(node.body)
            return
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not _is_finite_number(node.value):
                raise ValueError(f"Unsupported constant {node.value!r} in ConceptContract {concept_id!r}")
            return
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise ValueError(f"Invalid Name context in ConceptContract {concept_id!r}")
            if node.id in RESERVED_CONCEPT_IDENTIFIERS:
                raise ValueError(f"Reserved identifier {node.id!r} used as variable in ConceptContract {concept_id!r}")
            if node.id not in allowed_vars:
                raise ValueError(f"Unbound variable {node.id!r} in ConceptContract {concept_id!r} (allowed: {sorted(allowed_vars)!r})")
            return
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ValueError(f"Unsupported unary op {type(node.op).__name__} in ConceptContract {concept_id!r}")
            _walk(node.operand)
            return
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise ValueError(f"Unsupported binary op {type(node.op).__name__} in ConceptContract {concept_id!r}")
            _walk(node.left)
            _walk(node.right)
            return
        if isinstance(node, ast.Call):
            if node.keywords or not isinstance(node.func, ast.Name):
                raise ValueError(f"Invalid call syntax in ConceptContract {concept_id!r}")
            fn = node.func.id
            if fn == concept_id:
                raise ValueError(f"Direct self-recursive call to {concept_id!r} is forbidden")
            if fn in _ALLOWED_CONCEPT_PRIMITIVES:
                expected_arity = 2 if fn in {"maximum", "minimum"} else 1
                if len(node.args) != expected_arity:
                    raise ValueError(f"Primitive {fn}() expects {expected_arity} argument(s), got {len(node.args)}")
            else:
                if fn in RESERVED_CONCEPT_IDENTIFIERS or not fn.isidentifier() or keyword.iskeyword(fn):
                    raise ValueError(f"Disallowed function call {fn!r} in ConceptContract {concept_id!r}")
                if fn not in declared_dep_concepts:
                    raise ValueError(
                        f"Concept {concept_id!r} calls {fn!r} without declaring it in dependency_concept_versions"
                    )
                if len(node.args) < 1:
                    raise ValueError(f"Concept call {fn}() requires at least 1 argument")
                called_concepts.add(fn)
            for arg in node.args:
                _walk(arg)
            return
        raise ValueError(f"Disallowed AST construct {type(node).__name__} in ConceptContract {concept_id!r}")

    try:
        _walk(tree)
    except ValueError as exc:
        return False, frozenset(), str(exc)
    return True, frozenset(called_concepts), ""


def _validate_concept_body_ast(
    body_ir: str,
    *,
    concept_id: str,
    allowed_vars: set[str],
    declared_dep_concepts: set[str],
) -> set[str]:
    """Validate safe typed `ConceptContract.body_ir` AST and return called sub-concept IDs (`U2.0`)."""
    if not isinstance(body_ir, str) or not body_ir.strip():
        raise ValueError("ConceptContract body_ir must be a non-empty expression string")
    ok, called, err = _validate_concept_body_ast_cached(
        body_ir.strip(),
        str(concept_id),
        frozenset(allowed_vars),
        frozenset(declared_dep_concepts),
    )
    if not ok:
        raise ValueError(err)
    return set(called)


@lru_cache(maxsize=4096)
def _concept_body_has_free_multiplicative_scale_ast_cached(
    body_ir_stripped: str,
    in_roles: tuple[str, ...],
    p_names: tuple[str, ...],
    p_vals_items: tuple[tuple[str, float], ...],
    p_constraints_items: tuple[tuple[str, tuple[float | None, float | None]], ...],
    declared_dep_concepts: frozenset[str],
) -> bool:
    if not p_names:
        return False
    p_vals = dict(p_vals_items)
    p_constraints = dict(p_constraints_items)
    try:
        tree = ast.parse(body_ir_stripped, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return False

    probe_pts = np.asarray([0.37, 1.13, 2.41], dtype=float)
    base_env: dict[str, Any] = {
        in_r: probe_pts + 0.19 * float(idx)
        for idx, in_r in enumerate(in_roles)
    }

    def _eval_node(node: ast.AST, env: dict[str, Any]) -> np.ndarray | float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, env)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            operand = _eval_node(node.operand, env)
            return +operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left, env)
            right = _eval_node(node.right, env)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                eps = 1e-12
                r_arr = np.asarray(right, dtype=float)
                safe_den = np.where(np.abs(r_arr) < eps, np.where(r_arr < 0.0, -eps, eps), r_arr)
                return left / safe_den
            if isinstance(node.op, ast.Pow):
                with np.errstate(all="ignore"):
                    return np.power(left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [_eval_node(a, env) for a in node.args]
            if fn == "abs":
                return np.abs(args[0])
            if fn == "sqrt":
                return np.sqrt(np.maximum(args[0], 0.0))
            if fn == "log1p":
                return np.log1p(np.maximum(args[0], -1.0 + 1e-12))
            if fn == "exp":
                return np.exp(np.clip(args[0], -60.0, 60.0))
            if fn == "tanh":
                return np.tanh(args[0])
            if fn == "sin":
                return np.sin(args[0])
            if fn == "cos":
                return np.cos(args[0])
            if fn == "maximum":
                return np.maximum(args[0], args[1])
            if fn == "minimum":
                return np.minimum(args[0], args[1])
            if fn in declared_dep_concepts:
                acc: np.ndarray | float = 0.61
                for j_idx, arg_v in enumerate(args):
                    acc = acc + (float(j_idx) + 1.17) * np.tanh(0.43 * np.asarray(arg_v, dtype=float) + 0.29)
                return acc
        raise ValueError(f"Unsupported AST construct in scale probe for {body_ir_stripped!r}")

    mid_params: dict[str, float] = {}
    bounds_num: dict[str, tuple[float, float]] = {}
    for pn in p_names:
        lo_raw, hi_raw = p_constraints.get(pn, (None, None))
        lo_p = -100.0 if lo_raw is None else float(lo_raw)
        hi_p = 100.0 if hi_raw is None else float(hi_raw)
        bounds_num[pn] = (lo_p, hi_p)
        seed = float(p_vals[pn]) if pn in p_vals and abs(float(p_vals[pn])) >= 1e-4 else 0.5 * (lo_p + hi_p)
        if abs(seed) < 1e-4:
            seed = min(hi_p, max(lo_p, 0.73))
        mid_params[pn] = seed

    for pn in p_names:
        lo_p, hi_p = bounds_num[pn]
        if hi_p <= lo_p + 1e-9:
            continue
        try:
            with np.errstate(all="ignore"):
                y0 = np.asarray(np.broadcast_to(_eval_node(tree, {**base_env, **mid_params, pn: 0.0}), probe_pts.shape), dtype=float)
                y1 = np.asarray(np.broadcast_to(_eval_node(tree, {**base_env, **mid_params, pn: 1.0}), probe_pts.shape), dtype=float)
                y2 = np.asarray(np.broadcast_to(_eval_node(tree, {**base_env, **mid_params, pn: 2.0}), probe_pts.shape), dtype=float)
        except (ArithmeticError, KeyError, TypeError, ValueError):
            continue
        scale_y1 = float(np.max(np.abs(y1))) if np.isfinite(y1).all() else 0.0
        if (
            np.isfinite(y0).all()
            and np.isfinite(y2).all()
            and scale_y1 > 1e-6
            and float(np.max(np.abs(y0))) <= 1e-9 * max(1.0, scale_y1)
            and float(np.max(np.abs(y2 - 2.0 * y1))) <= 1e-7 * max(1.0, scale_y1)
        ):
            return True
    return False


def _concept_body_has_free_multiplicative_scale_ast(
    body_ir: str,
    *,
    in_roles: tuple[str, ...],
    p_names: tuple[str, ...],
    p_vals: dict[str, float],
    p_constraints: dict[str, tuple[float | None, float | None]],
    declared_dep_concepts: set[str],
) -> bool:
    """Verify via safe AST probing that `body_ir` has a genuine free multiplicative output scale parameter (`P1-02`)."""
    if not p_names:
        return False
    return _concept_body_has_free_multiplicative_scale_ast_cached(
        body_ir.strip(),
        tuple(in_roles),
        tuple(p_names),
        tuple(sorted((str(k), float(v)) for k, v in p_vals.items())),
        tuple(sorted((str(k), (None if lo is None else float(lo), None if hi is None else float(hi))) for k, (lo, hi) in p_constraints.items())),
        frozenset(declared_dep_concepts),
    )


@dataclass(frozen=True)
class ConceptContract:
    """First-class falsifiable, versioned concept contract in `ConceptView(H_t)` (`U2.0`)."""

    concept_id: str
    version: int = 1
    input_roles: tuple[str, ...] = ()
    output_role: str = "y"
    body_ir: str = ""
    parameter_names: tuple[str, ...] = ()
    parameter_values: dict[str, float] = field(default_factory=dict)
    parameter_constraints: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    parameter_scopes: dict[str, str] = field(default_factory=dict)
    dependency_concept_versions: dict[str, int] = field(default_factory=dict)
    applicability_guard: tuple[dict[str, Any], ...] = ()
    preservation_contract: dict[str, Any] = field(default_factory=dict)
    source_evidence_ids: tuple[str, ...] = ()
    source_wormhole_ids: tuple[str, ...] = ()
    verification_receipt_ids: tuple[str, ...] = ()
    epistemic_status: str = "candidate"
    reference_gauge: dict[str, Any] = field(default_factory=dict)
    introduced_generation: int = 0
    scope_tier: str = "domain"
    lifecycle_state: str = "active"
    minted_by: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cid = str(self.concept_id).strip()
        if (
            not cid
            or not cid.isidentifier()
            or keyword.iskeyword(cid)
            or cid in RESERVED_CONCEPT_IDENTIFIERS
            or cid.startswith("__r")
            or cid.startswith("__a")
        ):
            raise ValueError(f"Invalid or reserved concept_id: {self.concept_id!r}")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError(f"ConceptContract version must be int >= 1, got {self.version!r}")

        in_roles = _string_tuple(self.input_roles, "input_roles", unique=True)
        if not in_roles:
            raise ValueError(f"ConceptContract {cid!r} requires at least one input_role")
        for r_name in in_roles:
            if not r_name.isidentifier() or keyword.iskeyword(r_name) or r_name in RESERVED_CONCEPT_IDENTIFIERS or r_name == cid:
                raise ValueError(f"Invalid input_role {r_name!r} on ConceptContract {cid!r}")

        out_role = str(self.output_role).strip()
        if not out_role or not out_role.isidentifier() or keyword.iskeyword(out_role):
            raise ValueError(f"Invalid output_role {self.output_role!r} on ConceptContract {cid!r}")

        p_names, _, p_constraints = _parameter_spec(self.parameter_names, (), self.parameter_constraints)
        if set(p_names) & set(in_roles) or cid in p_names or any(p in RESERVED_CONCEPT_IDENTIFIERS for p in p_names):
            raise ValueError(f"ConceptContract {cid!r} parameter_names collide with input_roles or reserved names")
        if not isinstance(self.parameter_values, dict) or not set(self.parameter_values.keys()) <= set(p_names):
            raise ValueError(f"ConceptContract {cid!r} parameter_values must be a subset of parameter_names")
        p_vals: dict[str, float] = {}
        for pname in p_names:
            if pname in self.parameter_values:
                raw_v = self.parameter_values[pname]
                if not _is_finite_number(raw_v):
                    raise ValueError(f"Non-finite parameter value for {pname!r} on {cid!r}")
                fv = float(raw_v)
                lo, hi = p_constraints.get(pname, (None, None))
                if (lo is not None and fv < lo - 1e-12) or (hi is not None and fv > hi + 1e-12):
                    raise ValueError(f"Parameter {pname!r}={fv} violates bounds {(lo, hi)!r} on {cid!r}")
                p_vals[pname] = fv

        if not isinstance(self.parameter_scopes, dict) or not set(self.parameter_scopes.keys()) <= set(p_names):
            raise ValueError(f"ConceptContract {cid!r} parameter_scopes keys must be a subset of parameter_names")
        p_scopes: dict[str, str] = {}
        for pname in p_names:
            sc_raw = str(self.parameter_scopes.get(pname, "shared")).strip()
            if sc_raw not in CONCEPT_PARAMETER_SCOPES:
                raise ValueError(
                    f"Invalid parameter_scope {sc_raw!r} for {pname!r} on {cid!r}; expected one of {sorted(CONCEPT_PARAMETER_SCOPES)}"
                )
            p_scopes[pname] = sc_raw

        if not isinstance(self.dependency_concept_versions, dict):
            raise ValueError("dependency_concept_versions must be a dict[str, int]")
        dep_versions: dict[str, int] = {}
        for d_cid, d_ver in sorted(self.dependency_concept_versions.items(), key=lambda kv: str(kv[0])):
            dc = str(d_cid).strip()
            if not dc or not dc.isidentifier() or keyword.iskeyword(dc) or dc in RESERVED_CONCEPT_IDENTIFIERS:
                raise ValueError(f"Invalid dependency concept_id {d_cid!r} on {cid!r}")
            if dc == cid:
                raise ValueError(f"ConceptContract {cid!r} cannot depend on itself")
            if isinstance(d_ver, bool) or not isinstance(d_ver, int) or d_ver < 1:
                raise ValueError(f"Invalid dependency version {d_ver!r} for {dc!r} on {cid!r}")
            dep_versions[dc] = int(d_ver)

        _validate_concept_body_ast(
            self.body_ir,
            concept_id=cid,
            allowed_vars=set(in_roles) | set(p_names),
            declared_dep_concepts=set(dep_versions.keys()),
        )

        guards = _dict_records(self.applicability_guard, "applicability_guard") if self.applicability_guard else ()
        for rule in guards:
            if set(rule) - {"field", "op", "value"} or not isinstance(rule.get("field"), str) or not rule["field"].strip():
                raise ValueError(f"Invalid applicability_guard clause on {cid!r}")
            op = rule.get("op", "==")
            val = rule.get("value")
            if op in ("in", "not_in"):
                valid = isinstance(val, (list, tuple)) and all(_is_finite_number(x) for x in val)
            else:
                valid = op in ("==", "!=", "<", "<=", ">", ">=") and _is_finite_number(val)
            if not valid:
                raise ValueError(f"Invalid applicability_guard comparator/value on {cid!r}")
            # Guard field must only reference `in_roles`
            _validate_concept_body_ast(
                str(rule["field"]),
                concept_id=cid,
                allowed_vars=set(in_roles),
                declared_dep_concepts=set(),
            )

        if self.epistemic_status not in CONCEPT_EPISTEMIC_STATUSES:
            raise ValueError(f"Unknown ConceptContract epistemic_status: {self.epistemic_status!r}")
        if not isinstance(self.preservation_contract, dict):
            raise ValueError("preservation_contract must be a dict")
        _assert_json_finite(self.preservation_contract)

        if not isinstance(self.reference_gauge, dict):
            raise ValueError("reference_gauge must be a dict")
        _assert_json_finite(self.reference_gauge)
        norm_gauge = _fast_copy_plain(self.reference_gauge)
        if norm_gauge:
            if "gauge_version" in norm_gauge and (
                not isinstance(norm_gauge["gauge_version"], str) or not norm_gauge["gauge_version"].strip()
            ):
                raise ValueError(f"Invalid reference_gauge.gauge_version on {cid!r}")
            if "reference_domain" in norm_gauge and not isinstance(norm_gauge["reference_domain"], str):
                raise ValueError(f"Invalid reference_gauge.reference_domain on {cid!r}")
            for g_key in ("pinned_input_scale", "pinned_output_scale"):
                if g_key in norm_gauge and norm_gauge[g_key] is not None:
                    gv = norm_gauge[g_key]
                    if not _is_finite_number(gv) or abs(float(gv)) < 1e-12:
                        raise ValueError(f"Invalid reference_gauge.{g_key}={gv!r} on {cid!r}")
                    norm_gauge[g_key] = float(gv)
            if not _concept_body_has_free_multiplicative_scale_ast(
                self.body_ir.strip(),
                in_roles=in_roles,
                p_names=p_names,
                p_vals=p_vals,
                p_constraints=p_constraints,
                declared_dep_concepts=set(dep_versions.keys()),
            ):
                raise ValueError(
                    f"ConceptContract {cid!r} declares non-empty reference_gauge on body_ir {self.body_ir!r} "
                    "without a free multiplicative scale parameter"
                )

        if isinstance(self.introduced_generation, bool) or not isinstance(self.introduced_generation, int) or self.introduced_generation < 0:
            raise ValueError(f"ConceptContract introduced_generation must be int >= 0, got {self.introduced_generation!r}")
        sc_tier = str(self.scope_tier).strip()
        if sc_tier not in CONCEPT_SCOPE_TIERS:
            raise ValueError(f"Invalid ConceptContract scope_tier: {self.scope_tier!r}")
        lc_state = str(self.lifecycle_state).strip()
        if lc_state not in CONCEPT_LIFECYCLE_STATES:
            raise ValueError(f"Invalid ConceptContract lifecycle_state: {self.lifecycle_state!r}")
        if not isinstance(self.minted_by, str):
            raise ValueError("ConceptContract minted_by must be a string")
        if not isinstance(self.metadata, dict):
            raise ValueError("ConceptContract metadata must be a dict")
        _assert_json_finite(self.metadata)

        src_ev = tuple(str(x) for x in (self.source_evidence_ids or ()))
        src_wh = tuple(str(x) for x in (self.source_wormhole_ids or ()))
        v_recs = tuple(str(x) for x in (self.verification_receipt_ids or ()))

        object.__setattr__(self, "concept_id", cid)
        object.__setattr__(self, "version", int(self.version))
        object.__setattr__(self, "input_roles", in_roles)
        object.__setattr__(self, "output_role", out_role)
        object.__setattr__(self, "body_ir", self.body_ir.strip())
        object.__setattr__(self, "parameter_names", p_names)
        object.__setattr__(self, "parameter_values", p_vals)
        object.__setattr__(self, "parameter_constraints", p_constraints)
        object.__setattr__(self, "parameter_scopes", p_scopes)
        object.__setattr__(self, "dependency_concept_versions", dep_versions)
        object.__setattr__(self, "applicability_guard", guards)
        object.__setattr__(self, "preservation_contract", _fast_copy_plain(self.preservation_contract))
        object.__setattr__(self, "source_evidence_ids", src_ev)
        object.__setattr__(self, "source_wormhole_ids", src_wh)
        object.__setattr__(self, "verification_receipt_ids", v_recs)
        object.__setattr__(self, "reference_gauge", norm_gauge)
        object.__setattr__(self, "introduced_generation", int(self.introduced_generation))
        object.__setattr__(self, "scope_tier", sc_tier)
        object.__setattr__(self, "lifecycle_state", lc_state)
        object.__setattr__(self, "minted_by", self.minted_by.strip())
        object.__setattr__(self, "metadata", _fast_copy_plain(self.metadata))

    @property
    def is_executable(self) -> bool:
        return (
            self.lifecycle_state == "active"
            and self.epistemic_status in {"semantically_verified", "transfer_validated", "active"}
        )

    def validate_call_arity_and_values(
        self,
        args: list[Any] | tuple[Any, ...],
        *,
        check_finite: bool = True,
        term_src: str = "",
    ) -> None:
        validate_concept_call_arity_and_values(
            self,
            args,
            check_finite=check_finite,
            term_src=term_src,
        )

    def mdl_bits(self) -> float:
        if self.epistemic_status in {"deprecated", "refuted", "archived"} or self.lifecycle_state in {"deprecated", "archived"}:
            return 0.25
        bits = 1.25 + _expression_description_bits(self.body_ir)
        bits += 0.5 * len(self.input_roles)
        for pname in self.parameter_names:
            bounds = self.parameter_constraints.get(pname)
            if bounds is not None and bounds[0] is not None and bounds[0] == bounds[1]:
                continue
            bits += 1.0
            if pname in self.parameter_values:
                bits += _numeric_description_bits(self.parameter_values[pname])
        for rule in self.applicability_guard:
            bits += 1.0 + _expression_description_bits(str(rule.get("field", "")))
            bits += _data_description_bits(rule.get("value"))
        bits += 0.5 * len(self.dependency_concept_versions)
        return float(bits)

    def semantic_digest(self) -> str:
        return canonical_json_hash(self.to_dict(), length=64)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "concept_id": self.concept_id,
            "version": int(self.version),
            "input_roles": list(self.input_roles),
            "output_role": self.output_role,
            "body_ir": self.body_ir,
            "parameter_names": list(self.parameter_names),
            "parameter_values": dict(sorted(self.parameter_values.items(), key=lambda kv: kv[0])),
            "parameter_constraints": {
                k: list(v) for k, v in sorted(self.parameter_constraints.items(), key=lambda kv: kv[0])
            },
            "dependency_concept_versions": dict(sorted(self.dependency_concept_versions.items(), key=lambda kv: kv[0])),
            "applicability_guard": [deepcopy(g) for g in self.applicability_guard],
            "preservation_contract": deepcopy(self.preservation_contract),
            "source_evidence_ids": list(self.source_evidence_ids),
            "source_wormhole_ids": list(self.source_wormhole_ids),
            "verification_receipt_ids": list(self.verification_receipt_ids),
            "epistemic_status": self.epistemic_status,
        }
        if any(v != "shared" for v in self.parameter_scopes.values()):
            out["parameter_scopes"] = dict(sorted(self.parameter_scopes.items(), key=lambda kv: kv[0]))
        if self.reference_gauge:
            out["reference_gauge"] = deepcopy(self.reference_gauge)
        if int(self.introduced_generation) != 0:
            out["introduced_generation"] = int(self.introduced_generation)
        if self.scope_tier != "domain":
            out["scope_tier"] = self.scope_tier
        if self.lifecycle_state != "active":
            out["lifecycle_state"] = self.lifecycle_state
        if self.minted_by:
            out["minted_by"] = self.minted_by
        if self.metadata:
            out["metadata"] = _fast_copy_plain(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConceptContract":
        if not isinstance(data, dict):
            raise ValueError("ConceptContract data must be a dict")
        return cls(
            concept_id=str(data["concept_id"]),
            version=int(data.get("version", 1)),
            input_roles=tuple(str(x) for x in (data.get("input_roles") or ())),
            output_role=str(data.get("output_role", "y")),
            body_ir=str(data["body_ir"]),
            parameter_names=tuple(str(x) for x in (data.get("parameter_names") or ())),
            parameter_values={str(k): float(v) for k, v in (data.get("parameter_values") or {}).items()},
            parameter_constraints={
                str(k): (
                    float(v[0]) if v[0] is not None else None,
                    float(v[1]) if v[1] is not None else None,
                )
                for k, v in (data.get("parameter_constraints") or {}).items()
            },
            parameter_scopes={str(k): str(v) for k, v in (data.get("parameter_scopes") or {}).items()},
            dependency_concept_versions={
                str(k): int(v) for k, v in (data.get("dependency_concept_versions") or {}).items()
            },
            applicability_guard=tuple(_fast_copy_plain(g) for g in (data.get("applicability_guard") or ())),
            preservation_contract=_fast_copy_plain(data.get("preservation_contract") or {}),
            source_evidence_ids=tuple(str(x) for x in (data.get("source_evidence_ids") or ())),
            source_wormhole_ids=tuple(str(x) for x in (data.get("source_wormhole_ids") or ())),
            verification_receipt_ids=tuple(str(x) for x in (data.get("verification_receipt_ids") or ())),
            epistemic_status=str(data.get("epistemic_status", "candidate")),
            reference_gauge=_fast_copy_plain(data.get("reference_gauge") or {}),
            introduced_generation=int(data.get("introduced_generation", 0)),
            scope_tier=str(data.get("scope_tier", "domain")),
            lifecycle_state=str(data.get("lifecycle_state", "active")),
            minted_by=str(data.get("minted_by", "")),
            metadata=_fast_copy_plain(data.get("metadata") or {}),
        )


def validate_concept_call_arity_and_values(
    contract: ConceptContract,
    args: list[Any] | tuple[Any, ...],
    *,
    check_finite: bool = True,
    term_src: str = "",
) -> None:
    """Validate runtime/static call arity and finite numeric argument values for `contract` (`U24-G7`)."""
    if not isinstance(args, (list, tuple)):
        raise ValueError(f"Concept {contract.concept_id!r} call arguments must be a list or tuple")
    expected = len(contract.input_roles)
    if len(args) != expected:
        ctx = f" in {term_src!r}" if term_src else ""
        raise ValueError(
            f"Concept {contract.concept_id!r} expects {expected} argument(s), got {len(args)}{ctx}"
        )
    if not check_finite:
        return
    for idx, arg_val in enumerate(args):
        if isinstance(arg_val, (bool, str, bytes, dict)) or arg_val is None:
            raise ValueError(
                f"Concept {contract.concept_id!r} argument {idx} ({contract.input_roles[idx]!r}) must be numeric"
            )
        arr = np.asarray(arg_val, dtype=float)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Concept {contract.concept_id!r} argument {idx} ({contract.input_roles[idx]!r}) contains non-finite values"
            )


@dataclass(frozen=True)
class TheoryPatch:
    """Untrusted proposal structure. The engine owns fitting and verification."""

    base_theory_sha256: str
    operation: str
    target_node_ids: tuple[str, ...] = ()
    domain: str = ""
    proposed_expression: str | None = None
    linear_parameters: tuple[str, ...] = ()
    nonlinear_parameters: tuple[str, ...] = ()
    parameter_constraints: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    basis_terms: tuple[str, ...] = ()
    proposed_guard: tuple[dict[str, Any], ...] = None  # type: ignore[assignment]
    requested_dependencies: tuple[str, ...] = ()
    feature_role_map: dict[str, str] = field(default_factory=dict)
    claim: str = ""
    falsifiable_predictions: tuple[dict[str, Any], ...] = ()
    concept_spec: dict[str, Any] | None = None
    wormhole_specs: tuple[dict[str, Any], ...] = ()
    compound_group_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base_theory_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.base_theory_sha256):
            raise ValueError("base_theory_sha256 must be a full, lowercase SHA-256 digest")
        if self.operation not in M11_ACTION_SPACE:
            raise ValueError(f"Unknown TheoryPatch operation: {self.operation}")
        if not isinstance(self.domain, str) or not isinstance(self.claim, str):
            raise ValueError("domain and claim must be strings")
        if self.proposed_expression is not None and (
            not isinstance(self.proposed_expression, str) or not self.proposed_expression.strip()
        ):
            raise ValueError("proposed_expression must be a nonempty string or None")
        targets = _string_tuple(self.target_node_ids, "target_node_ids", unique=True)
        dependencies = _string_tuple(self.requested_dependencies, "requested_dependencies", unique=True)
        terms = _string_tuple(self.basis_terms, "basis_terms")
        linear, nonlinear, constraints = _parameter_spec(
            self.linear_parameters, self.nonlinear_parameters, self.parameter_constraints,
        )
        if self.proposed_expression is not None and terms:
            raise ValueError("Specify one symbolic expression or a list of basis terms")
        if self.proposed_expression is None and (linear or nonlinear):
            raise ValueError("Named parameters require a symbolic expression")
        if not isinstance(self.feature_role_map, dict) or any(
            not isinstance(key, str) or not key.strip() or not isinstance(value, str) or not value.strip()
            for key, value in self.feature_role_map.items()
        ):
            raise ValueError("feature_role_map must map nonempty strings to nonempty strings")

        guard = self.proposed_guard
        if guard is not None:
            guard = _dict_records(guard, "proposed_guard")
            for rule in guard:
                if set(rule) - {"field", "op", "value"} or not isinstance(rule.get("field"), str) or not rule["field"].strip():
                    raise ValueError("Guard clauses require a nonempty field and a supported comparison")
                op = rule.get("op", "==")
                value = rule.get("value")
                if op in ("in", "not_in"):
                    valid = isinstance(value, (list, tuple)) and all(_is_finite_number(item) for item in value)
                else:
                    valid = op in ("==", "!=", "<", "<=", ">", ">=") and _is_finite_number(value)
                if not valid:
                    raise ValueError("Guard clauses must compare finite numeric observable values")

        object.__setattr__(self, "target_node_ids", targets)
        object.__setattr__(self, "requested_dependencies", dependencies)
        object.__setattr__(self, "basis_terms", terms)
        object.__setattr__(self, "linear_parameters", linear)
        object.__setattr__(self, "nonlinear_parameters", nonlinear)
        object.__setattr__(self, "parameter_constraints", constraints)
        object.__setattr__(self, "proposed_guard", guard)
        object.__setattr__(self, "feature_role_map", dict(self.feature_role_map))
        object.__setattr__(self, "falsifiable_predictions", _dict_records(self.falsifiable_predictions, "falsifiable_predictions"))

        norm_concept_spec: dict[str, Any] | None = None
        if self.concept_spec is not None:
            if not isinstance(self.concept_spec, dict):
                raise ValueError("TheoryPatch concept_spec must be a dict or None")
            # External `TheoryPatch` cannot author `reference_gauge`; strip untrusted gauge before contract parse (`P1-02`).
            norm_concept_spec = ConceptContract.from_dict({**self.concept_spec, "reference_gauge": {}}).to_dict()
        elif self.operation == "InventOperator":
            raise ValueError("InventOperator TheoryPatch requires a non-empty concept_spec")

        norm_wh_specs = _dict_records(self.wormhole_specs, "wormhole_specs") if self.wormhole_specs else ()
        norm_group_id: str | None = None
        if self.compound_group_id is not None:
            if not isinstance(self.compound_group_id, str) or not self.compound_group_id.strip():
                raise ValueError("compound_group_id must be a non-empty string or None")
            norm_group_id = self.compound_group_id.strip()
        object.__setattr__(self, "concept_spec", norm_concept_spec)
        object.__setattr__(self, "wormhole_specs", norm_wh_specs)
        object.__setattr__(self, "compound_group_id", norm_group_id)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TheoryPatch:
        if not isinstance(data, dict):
            raise ValueError("TheoryPatch must be a dictionary")
        unknown = set(data) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unsupported TheoryPatch fields: {sorted(map(str, unknown))}")
        return cls(**data)


@dataclass(frozen=True)
class SymbolicMechanism:
    """A symbolic expression with separately declared linear and nonlinear parameters."""

    expression: str
    linear_parameters: tuple[str, ...] = ()
    nonlinear_parameters: tuple[str, ...] = ()
    parameter_constraints: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    parameter_values: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.expression, str) or not self.expression.strip():
            raise ValueError("A symbolic mechanism requires a nonempty expression")
        linear, nonlinear, constraints = _parameter_spec(
            self.linear_parameters, self.nonlinear_parameters, self.parameter_constraints,
        )
        if not isinstance(self.parameter_values, dict) or not set(self.parameter_values) <= set(linear + nonlinear):
            raise ValueError("Symbolic values must refer to declared parameters")
        values: dict[str, float] = {}
        for name, value in self.parameter_values.items():
            if not _is_finite_number(value):
                raise ValueError(f"Parameter {name} must be finite")
            lo, hi = constraints.get(name, (None, None))
            if (lo is not None and value < lo) or (hi is not None and value > hi):
                raise ValueError(f"Parameter {name} violates its bounds")
            values[name] = float(value)
        object.__setattr__(self, "expression", self.expression.strip())
        object.__setattr__(self, "linear_parameters", linear)
        object.__setattr__(self, "nonlinear_parameters", nonlinear)
        object.__setattr__(self, "parameter_constraints", constraints)
        object.__setattr__(self, "parameter_values", values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "linear_parameters": list(self.linear_parameters),
            "nonlinear_parameters": list(self.nonlinear_parameters),
            "parameter_constraints": {name: list(pair) for name, pair in self.parameter_constraints.items()},
            "parameter_values": dict(self.parameter_values),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SymbolicMechanism:
        return cls(**data)


def _numeric_description_bits(value: int | float) -> float:
    # Python's canonical shortest round-trip float encoding determines the precision charge.
    if isinstance(value, int):
        return 0.25 * abs(value).bit_length()
    return 0.125 * len(repr(float(value)))


@lru_cache(maxsize=1024)
def _expression_description_bits(expression: str, mode: str = "eval") -> float:
    try:
        tree = ast.parse(expression.strip(), mode=mode)
    except (SyntaxError, ValueError, RecursionError):
        # Malformed expressions still occupy their literal encoding.
        return 8.0 * len(expression.encode("utf-8"))

    bits = 0.0
    for node in ast.walk(tree):
        bits += 0.5
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                bits += _numeric_description_bits(node.value)
            elif isinstance(node.value, (str, bytes)):
                bits += len(node.value)
    return bits


def _data_description_bits(value: Any) -> float:
    if isinstance(value, dict):
        return 0.5 + sum(0.5 + _data_description_bits(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return 0.5 + sum(_data_description_bits(item) for item in value)
    if isinstance(value, (int, float)):
        return 0.5 + _numeric_description_bits(value)
    if isinstance(value, str):
        return 0.5 + 0.125 * len(value.encode("utf-8"))
    return 0.5


@dataclass
class TheoryNode:
    """First-class versioned theory / mechanism node in `GlobalTheoryState` (`V_t`)."""

    node_id: str
    domain: str
    layer_role: str  # "abstract_principle" | "mid_mechanism" | "scoped_branch" | "executable_program"
    claim: str
    basis_terms: list[str] = field(default_factory=list)   # safe symbolic terms over feature names, e.g. ["1", "v", "v**2"]
    weights: list[float] = field(default_factory=list)     # fitted parameters aligned 1-to-1 with basis_terms
    feature_role_map: dict[str, str] = field(default_factory=dict)  # abstract_var -> domain_feature_name
    scope_guard: list[dict[str, Any]] = field(default_factory=list) # conjunction of {field, op, value} predicates
    causal_parents: list[str] = field(default_factory=list)
    causal_edges: list[tuple[str, str]] = field(default_factory=list)  # local causal DAG edges inside node
    parent_node_ids: list[str] = field(default_factory=list)
    child_node_ids: list[str] = field(default_factory=list)
    wormhole_peer_ids: list[str] = field(default_factory=list)
    executable_code: str = ""
    lipschitz_bound: float = 1.0
    version: int = 1
    epistemic_status: str = "active"  # "active" | "limiting_case" | "collapsed" | "regrounded" | "deprecated"
    limiting_case_of: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    epistemic_level: str = "L1_observational"

    def __post_init__(self) -> None:
        if self.epistemic_level not in {"L1_observational", "L2_interventional_invariant", "L3_causal_identified"}:
            raise ValueError(f"Unknown theory epistemic level: {self.epistemic_level}")

    def guard_digest(self) -> str:
        return canonical_json_hash(self.scope_guard)

    def mdl_bits(self) -> float:
        """Canonical AST description length of the active mechanism and its applicability."""
        # The live theory references a retired mechanism via an archival pointer.
        if self.epistemic_status in {"limiting_case", "collapsed", "regrounded", "deprecated"}:
            return 0.35
        if self.layer_role == "concept":
            raw_cc = self.metadata.get("concept_contract")
            if isinstance(raw_cc, ConceptContract):
                return raw_cc.mdl_bits()
            if isinstance(raw_cc, dict):
                return ConceptContract.from_dict(raw_cc).mdl_bits()
        mechanism = self.metadata.get("symbolic_mechanism")
        if isinstance(mechanism, SymbolicMechanism):
            mechanism = mechanism.to_dict()
        expression = str(mechanism.get("expression", "")).strip() if isinstance(mechanism, dict) else None
        basis_terms = [term for term in self.basis_terms if term.strip() != expression]
        bits = 2.0 + sum(_expression_description_bits(term) for term in basis_terms)
        bits += max(len(basis_terms), len(self.weights))
        bits += sum(_numeric_description_bits(weight) for weight in self.weights)
        for rule in self.scope_guard:
            bits += 1.0 + _expression_description_bits(str(rule.get("field", "")))
            bits += _data_description_bits(rule.get("value"))
        bits += 0.75 * (
            len(self.causal_parents) + len(self.causal_edges) + len(self.parent_node_ids) + len(self.child_node_ids)
            + len(self.wormhole_peer_ids) + len(self.metadata.get("dependency_node_ids") or ())
            + len(self.metadata.get("requested_dependencies") or ())
        )
        bits += len(self.feature_role_map)
        bits += sum(0.5 + len(mapping) for mapping in (self.metadata.get("domain_role_maps") or {}).values())
        for equation in (self.metadata.get("structural_equations") or {}).values():
            bits += 1.0  # Target binding for the equation.
            if isinstance(equation, str):
                bits += _expression_description_bits(equation)
            elif isinstance(equation, dict):
                terms = equation.get("basis_terms") or ()
                weights = equation.get("weights") or ()
                bits += sum(_expression_description_bits(term) for term in terms)
                bits += max(len(terms), len(weights)) + sum(_numeric_description_bits(weight) for weight in weights)
        if isinstance(mechanism, dict) and expression is not None:
            bits += _expression_description_bits(expression)
            bits += len(mechanism.get("linear_parameters") or ()) + 1.5 * len(mechanism.get("nonlinear_parameters") or ())
            bits += sum(_numeric_description_bits(value) for value in (mechanism.get("parameter_values") or {}).values())
            bits += _data_description_bits(mechanism.get("parameter_constraints") or {})
        if self.executable_code:
            bits += _expression_description_bits(self.executable_code, mode="exec")
        wh_in = self.metadata.get("wormhole_input_mapping")
        if isinstance(wh_in, dict):
            for sc in (wh_in.get("scales") or {}).values():
                if isinstance(sc, (int, float)) and abs(float(sc) - 1.0) > 1e-9:
                    bits += _numeric_description_bits(float(sc))
            for sh in (wh_in.get("shifts") or {}).values():
                if isinstance(sh, (int, float)) and abs(float(sh)) > 1e-9:
                    bits += _numeric_description_bits(float(sh))
        wh_out = self.metadata.get("wormhole_output_mapping")
        if isinstance(wh_out, dict):
            sc_y = wh_out.get("scale", 1.0)
            sh_y = wh_out.get("shift", 0.0)
            if isinstance(sc_y, (int, float)) and abs(float(sc_y) - 1.0) > 1e-9:
                bits += _numeric_description_bits(float(sc_y))
            if isinstance(sh_y, (int, float)) and abs(float(sh_y)) > 1e-9:
                bits += _numeric_description_bits(float(sh_y))
        seen_param_keys: set[tuple[str, str]] = set()
        for b_key in ("concept_param_bindings", "instance_param_bindings", "domain_param_bindings"):
            c_bindings = self.metadata.get(b_key)
            if isinstance(c_bindings, dict):
                for cid_k, cid_map in c_bindings.items():
                    if isinstance(cid_map, dict):
                        for pname_k, pval in cid_map.items():
                            pk = (str(cid_k), str(pname_k))
                            if pk in seen_param_keys:
                                continue
                            if _is_finite_number(pval):
                                seen_param_keys.add(pk)
                                bits += 1.0 + _numeric_description_bits(float(pval))
        return bits

    def to_dict(self) -> dict[str, Any]:
        meta_out: dict[str, Any] = {}
        for mk, mv in self.metadata.items():
            if mk == "symbolic_mechanism" and isinstance(mv, SymbolicMechanism):
                meta_out[mk] = mv.to_dict()
            elif mk == "structural_equations" and isinstance(mv, dict):
                # JSON key sorting must not change the execution sequence. Encode old
                # weighted-basis specs as JSON strings alongside symbolic expressions.
                meta_out[mk] = [
                    [str(var), spec if isinstance(spec, str) else json.dumps(spec, sort_keys=True)]
                    for var, spec in mv.items()
                ]
            elif isinstance(mv, ConceptContract):
                meta_out[mk] = asdict(mv)
            else:
                meta_out[mk] = _fast_copy_plain(mv)
        return {
            "node_id": self.node_id,
            "domain": self.domain,
            "layer_role": self.layer_role,
            "claim": self.claim,
            "basis_terms": list(self.basis_terms),
            "weights": list(self.weights),
            "feature_role_map": dict(self.feature_role_map),
            "scope_guard": _fast_copy_plain(self.scope_guard),
            "causal_parents": list(self.causal_parents),
            "causal_edges": [[u, v] for u, v in self.causal_edges],
            "parent_node_ids": list(self.parent_node_ids),
            "child_node_ids": list(self.child_node_ids),
            "wormhole_peer_ids": list(self.wormhole_peer_ids),
            "executable_code": self.executable_code,
            "lipschitz_bound": self.lipschitz_bound,
            "version": self.version,
            "epistemic_status": self.epistemic_status,
            "limiting_case_of": self.limiting_case_of,
            "metadata": meta_out,
            "epistemic_level": self.epistemic_level,
        }

    def fast_clone(self) -> "TheoryNode":
        obj = TheoryNode.__new__(TheoryNode)
        obj.node_id = self.node_id
        obj.domain = self.domain
        obj.layer_role = self.layer_role
        obj.claim = self.claim
        obj.basis_terms = list(self.basis_terms)
        obj.weights = list(self.weights)
        obj.feature_role_map = dict(self.feature_role_map)
        obj.scope_guard = _fast_copy_plain(self.scope_guard)
        obj.causal_parents = list(self.causal_parents)
        obj.causal_edges = list(self.causal_edges)
        obj.parent_node_ids = list(self.parent_node_ids)
        obj.child_node_ids = list(self.child_node_ids)
        obj.wormhole_peer_ids = list(self.wormhole_peer_ids)
        obj.executable_code = self.executable_code
        obj.lipschitz_bound = self.lipschitz_bound
        obj.version = self.version
        obj.epistemic_status = self.epistemic_status
        obj.limiting_case_of = self.limiting_case_of
        obj.metadata = _fast_copy_plain(self.metadata)
        obj.epistemic_level = self.epistemic_level
        return obj

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TheoryNode":
        metadata = deepcopy(data.get("metadata") or {})
        equations = metadata.get("structural_equations")
        if isinstance(equations, list):
            metadata["structural_equations"] = {
                str(var): json.loads(spec) if isinstance(spec, str) and spec.startswith("{") else spec
                for var, spec in equations
            }
        return cls(
            node_id=str(data["node_id"]),
            domain=str(data["domain"]),
            layer_role=str(data.get("layer_role", "mid_mechanism")),
            claim=str(data.get("claim", "")),
            basis_terms=list(data.get("basis_terms") or []),
            weights=[float(w) for w in (data.get("weights") or [])],
            feature_role_map=dict(data.get("feature_role_map") or {}),
            scope_guard=deepcopy(data.get("scope_guard") or []),
            causal_parents=list(data.get("causal_parents") or []),
            causal_edges=[(str(u), str(v)) for u, v in (data.get("causal_edges") or [])],
            parent_node_ids=list(data.get("parent_node_ids") or []),
            child_node_ids=list(data.get("child_node_ids") or []),
            wormhole_peer_ids=list(data.get("wormhole_peer_ids") or []),
            executable_code=str(data.get("executable_code") or ""),
            lipschitz_bound=float(data.get("lipschitz_bound", 1.0)),
            version=int(data.get("version", 1)),
            epistemic_status=str(data.get("epistemic_status", "active")),
            limiting_case_of=(str(data["limiting_case_of"]) if data.get("limiting_case_of") is not None else None),
            metadata=metadata,
            epistemic_level=str(data.get("epistemic_level", "L1_observational")),
        )


@dataclass
class RevisionBlanketResult:
    """Output of `DynamicRevisionBlanket`: nested `B_edit <= B_verify <= B_inspect` plus verification audit."""

    conflict_evidence_id: str
    b_edit_nodes: list[str]
    b_verify_nodes: list[str]
    b_inspect_nodes: list[str]
    b_boundary_nodes: list[str]
    obligations_to_reverify: list[str]
    obligations_certificate_reused: list[str]
    expanded_to_global: bool
    boundary_certificates: dict[str, dict[str, Any]] = field(default_factory=dict)
    d_separated_stopped_nodes: list[str] = field(default_factory=list)


@dataclass
class ConservativeExtensionCert:
    """Data-computed conservative-generalization certificate (zero fixtures)."""

    certificate_id: str
    action: str
    candidate_node_id: str
    parent_node_ids: list[str]
    old_success_preservation: float
    residual_explanation_gain: float
    limiting_case_reduction_fidelity: float
    mdl_compression_delta: float  # negative means theory became more compact!
    novel_prediction_readiness: float
    max_historical_regression: float
    relation_types: list[str]
    retroactive_projection_passed: bool | None = None
    approved: bool = False
    reason: str = ""
    certificate_hash: str = ""
    bound_node_digests: dict[str, str] = field(default_factory=dict)
    bound_evidence_digests: dict[str, str] = field(default_factory=dict)
    novel_prediction_witness_ids: list[str] = field(default_factory=list)
    parent_reduction_witnesses: dict[str, dict[str, Any]] = field(default_factory=dict)
    candidate_node_version: int = 0
    candidate_semantic_digest: str = ""
    candidate_guard_digest: str = ""
    verifier_version: str = "m11_v2"

    def __post_init__(self) -> None:
        if not self.certificate_hash:
            self.certificate_hash = self.compute_certificate_hash()

    def to_dict(self) -> dict[str, Any]:
        return {
            "certificate_id": self.certificate_id,
            "action": self.action,
            "candidate_node_id": self.candidate_node_id,
            "parent_node_ids": list(self.parent_node_ids),
            "old_success_preservation": self.old_success_preservation,
            "residual_explanation_gain": self.residual_explanation_gain,
            "limiting_case_reduction_fidelity": self.limiting_case_reduction_fidelity,
            "mdl_compression_delta": self.mdl_compression_delta,
            "novel_prediction_readiness": self.novel_prediction_readiness,
            "max_historical_regression": self.max_historical_regression,
            "relation_types": list(self.relation_types),
            "retroactive_projection_passed": self.retroactive_projection_passed,
            "approved": self.approved,
            "reason": self.reason,
            "certificate_hash": self.certificate_hash,
            "bound_node_digests": dict(self.bound_node_digests),
            "bound_evidence_digests": dict(self.bound_evidence_digests),
            "novel_prediction_witness_ids": list(self.novel_prediction_witness_ids),
            "parent_reduction_witnesses": _fast_copy_plain(self.parent_reduction_witnesses),
            "candidate_node_version": self.candidate_node_version,
            "candidate_semantic_digest": self.candidate_semantic_digest,
            "candidate_guard_digest": self.candidate_guard_digest,
            "verifier_version": self.verifier_version,
        }

    def fast_clone(self) -> "ConservativeExtensionCert":
        obj = ConservativeExtensionCert.__new__(ConservativeExtensionCert)
        obj.certificate_id = self.certificate_id
        obj.action = self.action
        obj.candidate_node_id = self.candidate_node_id
        obj.parent_node_ids = list(self.parent_node_ids)
        obj.old_success_preservation = self.old_success_preservation
        obj.residual_explanation_gain = self.residual_explanation_gain
        obj.limiting_case_reduction_fidelity = self.limiting_case_reduction_fidelity
        obj.mdl_compression_delta = self.mdl_compression_delta
        obj.novel_prediction_readiness = self.novel_prediction_readiness
        obj.max_historical_regression = self.max_historical_regression
        obj.relation_types = list(self.relation_types)
        obj.retroactive_projection_passed = self.retroactive_projection_passed
        obj.approved = self.approved
        obj.reason = self.reason
        obj.certificate_hash = self.certificate_hash
        obj.bound_node_digests = dict(self.bound_node_digests)
        obj.bound_evidence_digests = dict(self.bound_evidence_digests)
        obj.novel_prediction_witness_ids = list(self.novel_prediction_witness_ids)
        obj.parent_reduction_witnesses = _fast_copy_plain(self.parent_reduction_witnesses)
        obj.candidate_node_version = self.candidate_node_version
        obj.candidate_semantic_digest = self.candidate_semantic_digest
        obj.candidate_guard_digest = self.candidate_guard_digest
        obj.verifier_version = self.verifier_version
        return obj

    def compute_certificate_hash(self) -> str:
        payload = self.to_dict()
        del payload["certificate_hash"]
        payload["relation_types"] = sorted(self.relation_types)
        return canonical_json_hash(payload, length=64)


def is_certificate_currently_valid(theory: GlobalTheoryState, cert: ConservativeExtensionCert) -> bool:
    """Check that an issued certificate still binds the same executable theory and guard."""
    node = theory.nodes.get(cert.candidate_node_id)
    if (
        node is None
        or node.epistemic_status != "active"
        or cert.verifier_version not in ("m11_v2", "m11_v3")
        or cert.candidate_node_version != node.version
        or not cert.candidate_semantic_digest
        or cert.candidate_guard_digest != node.guard_digest()
        or cert.certificate_hash != cert.compute_certificate_hash()
    ):
        return False
    try:
        is_v3 = cert.verifier_version == "m11_v3"
        if cert.candidate_semantic_digest != theory.node_semantic_digest(node.node_id, ignore_backlinks=is_v3):
            return False
        if is_v3 or not theory.wormholes:
            return True
        # v2 bound donor & transitive concept snapshots separately from the candidate's semantic digest.
        for _, target, wh in theory.iter_semantic_inputs(node.node_id, follow_wormholes=True):
            if target is None or wh is None:
                continue
            src_id = wh.source_node_id
            donor = theory.nodes.get(src_id)
            if donor is None or donor.version != wh.source_node_version:
                return False
            if src_id in cert.bound_node_digests:
                if theory.node_semantic_digest(src_id) != cert.bound_node_digests[src_id]:
                    return False
                continue
            for dep_id, dep_node, _ in theory.iter_semantic_inputs(src_id, follow_wormholes=False):
                if dep_node is None:
                    return False
                key = f"candidate:{dep_id}"
                if key in cert.bound_node_digests:
                    digest = canonical_json_hash(TheoryNode.from_dict(dep_node.to_dict()).to_dict())
                elif dep_id in cert.bound_node_digests:
                    key = dep_id
                    digest = theory.node_semantic_digest(dep_id)
                elif target.metadata.get("wormhole_sync_donor"):
                    return False
                else:
                    continue
                if digest != cert.bound_node_digests[key]:
                    return False
        return True
    except KeyError:
        return False


class VerificationReceiptStore:
    """Append receipts when verification calls occur, including failed and rejected work."""

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []

    @property
    def events(self) -> list[dict[str, Any]]:
        return deepcopy(self._events)

    def record(self, kind: str, *, evidence_id: str = "", candidate_id: str = "", **details: Any) -> str:
        receipt_id = f"m11v_{len(self._events) + 1}"
        self._events.append({
            "receipt_id": receipt_id,
            "kind": kind,
            "evidence_id": evidence_id,
            "candidate_id": candidate_id,
            "details": deepcopy(details),
        })
        return receipt_id

    def counts(self) -> dict[str, int]:
        return dict(Counter(event["kind"] for event in self._events))


@dataclass
class GeneralizedWormhole:
    """First-class versioned cross-domain morphism composing `.wormhole_forest` 4-contracts (`U1.1`)."""

    wormhole_id: str
    version: int = 1
    source_node_id: str = ""
    source_node_version: int = 1
    target_node_id: str = ""
    target_node_version: int = 1
    morphism_kind: str = "role_permutation"
    input_mapping: dict[str, Any] = field(default_factory=dict)
    output_mapping: dict[str, Any] = field(default_factory=dict)
    structure_mapping: dict[str, Any] = field(default_factory=dict)
    applicability_guard: list[dict[str, Any]] = field(default_factory=list)
    observation_map: dict[str, Any] = field(default_factory=dict)
    scale_map: dict[str, Any] = field(default_factory=dict)
    preservation_contract: dict[str, Any] = field(default_factory=dict)
    permission_tier: str = "local_solver_guidance"
    epistemic_status: str = "validated"
    source_evidence_ids: list[str] = field(default_factory=list)
    verification_receipt_ids: list[str] = field(default_factory=list)
    composed_from_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.wormhole_id, str) or not self.wormhole_id.strip():
            raise ValueError("wormhole_id must be a non-empty string")
        if not isinstance(self.source_node_id, str) or not self.source_node_id.strip():
            raise ValueError("source_node_id must be a non-empty string")
        if not isinstance(self.target_node_id, str) or not self.target_node_id.strip():
            raise ValueError("target_node_id must be a non-empty string")
        if self.source_node_id == self.target_node_id:
            raise ValueError(f"GeneralizedWormhole {self.wormhole_id!r} cannot link node {self.source_node_id!r} to itself")
        if int(self.version) < 1 or int(self.source_node_version) < 1 or int(self.target_node_version) < 1:
            raise ValueError("GeneralizedWormhole versions must be positive integers")
        if self.morphism_kind not in GENERALIZED_WORMHOLE_MORPHISM_KINDS:
            raise ValueError(f"Unsupported morphism_kind: {self.morphism_kind!r}")
        if self.permission_tier not in PERMISSION_ORDER:
            raise ValueError(f"Unsupported permission_tier: {self.permission_tier!r}")
        if self.epistemic_status not in GENERALIZED_WORMHOLE_STATUSES:
            raise ValueError(f"Unsupported wormhole epistemic_status: {self.epistemic_status!r}")

        self.version = int(self.version)
        self.source_node_version = int(self.source_node_version)
        self.target_node_version = int(self.target_node_version)

        raw_in = deepcopy(self.input_mapping) if isinstance(self.input_mapping, dict) else {}
        role_map = {str(k): str(v) for k, v in sorted((raw_in.get("role_map") or {}).items(), key=lambda kv: str(kv[0]))}
        scales: dict[str, float] = {}
        for k, v in sorted((raw_in.get("scales") or {}).items(), key=lambda kv: str(kv[0])):
            if not _is_finite_number(v) or abs(float(v)) < 1e-12:
                raise ValueError(f"Invalid wormhole input scale for {k!r}: {v!r}")
            scales[str(k)] = float(v)
        shifts: dict[str, float] = {}
        for k, v in sorted((raw_in.get("shifts") or {}).items(), key=lambda kv: str(kv[0])):
            if not _is_finite_number(v):
                raise ValueError(f"Invalid wormhole input shift for {k!r}: {v!r}")
            shifts[str(k)] = float(v)

        raw_src_roles = raw_in.get("source_variable_roles")
        source_variable_roles: list[str] = []
        if raw_src_roles is not None:
            if not isinstance(raw_src_roles, (list, tuple)) or any(
                not isinstance(x, str) or not x.strip() for x in raw_src_roles
            ):
                raise ValueError("source_variable_roles must be a sequence of non-empty strings")
            source_variable_roles = [str(x) for x in raw_src_roles]
            if len(set(source_variable_roles)) != len(source_variable_roles):
                raise ValueError(f"Duplicate entries in source_variable_roles: {source_variable_roles!r}")

        raw_tgt_bindings = raw_in.get("target_role_bindings")
        target_role_bindings: dict[str, str] = {}
        if raw_tgt_bindings is not None:
            if isinstance(raw_tgt_bindings, dict):
                target_role_bindings = {
                    str(k): str(v) for k, v in sorted(raw_tgt_bindings.items(), key=lambda kv: str(kv[0]))
                }
            elif isinstance(raw_tgt_bindings, (list, tuple)):
                for pair in raw_tgt_bindings:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        raise ValueError(f"Invalid target_role_bindings entry: {pair!r}")
                    target_role_bindings[str(pair[0])] = str(pair[1])
                target_role_bindings = dict(sorted(target_role_bindings.items(), key=lambda kv: kv[0]))
            else:
                raise ValueError("target_role_bindings must be a mapping or sequence of pairs")
            if source_variable_roles and target_role_bindings and set(target_role_bindings.keys()) != set(source_variable_roles):
                raise ValueError(
                    f"target_role_bindings keys {sorted(target_role_bindings)!r} do not match source_variable_roles {source_variable_roles!r}"
                )

        normalized_in: dict[str, Any] = {"role_map": role_map, "scales": scales, "shifts": shifts}
        if source_variable_roles:
            normalized_in["source_variable_roles"] = source_variable_roles
        if target_role_bindings:
            normalized_in["target_role_bindings"] = target_role_bindings
        self.input_mapping = normalized_in

        raw_out = deepcopy(self.output_mapping) if isinstance(self.output_mapping, dict) else {}
        out_scale = raw_out.get("scale", 1.0)
        out_shift = raw_out.get("shift", 0.0)
        if not _is_finite_number(out_scale) or abs(float(out_scale)) < 1e-12:
            raise ValueError(f"Invalid wormhole output scale: {out_scale!r}")
        if not _is_finite_number(out_shift):
            raise ValueError(f"Invalid wormhole output shift: {out_shift!r}")
        self.output_mapping = {"scale": float(out_scale), "shift": float(out_shift)}

        self.structure_mapping = deepcopy(self.structure_mapping) if isinstance(self.structure_mapping, dict) else {}
        self.applicability_guard = [deepcopy(g) for g in (self.applicability_guard or ())]
        if isinstance(self.observation_map, ObservationMap):
            self.observation_map = self.observation_map.to_dict()
        else:
            self.observation_map = (
                deepcopy(self.observation_map)
                if isinstance(self.observation_map, dict) and self.observation_map
                else ObservationMap(raw_channel=self.target_node_id, parameter_semantics=dict(role_map)).to_dict()
            )
        if isinstance(self.scale_map, ScaleMap):
            self.scale_map = self.scale_map.to_dict()
        else:
            self.scale_map = (
                deepcopy(self.scale_map)
                if isinstance(self.scale_map, dict) and self.scale_map
                else ScaleMap(coarse_graining_op="affine_morphism", closure_scope="exact").to_dict()
            )

        raw_pres = deepcopy(self.preservation_contract) if isinstance(self.preservation_contract, dict) else {}
        hop_err = float(raw_pres.get("hop_error_budget", 0.05))
        lip_fac = float(raw_pres.get("lipschitz_factor", raw_pres.get("target_lipschitz_bound", 1.0)))
        donor_rows = int(raw_pres.get("donor_support_rows", 0))
        comm_err = float(raw_pres.get("commutativity_error_bound", hop_err))
        if not (math.isfinite(hop_err) and hop_err >= 0.0 and math.isfinite(lip_fac) and lip_fac > 0.0 and math.isfinite(comm_err) and comm_err >= 0.0):
            raise ValueError("preservation_contract numeric bounds must be finite and valid")
        self.preservation_contract = {
            **raw_pres,
            "hop_error_budget": hop_err,
            "lipschitz_factor": max(1e-6, lip_fac),
            "donor_support_rows": max(0, donor_rows),
            "commutativity_error_bound": comm_err,
        }
        self.source_evidence_ids = [str(x) for x in (self.source_evidence_ids or ())]
        self.verification_receipt_ids = [str(x) for x in (self.verification_receipt_ids or ())]
        self.composed_from_ids = [str(x) for x in (self.composed_from_ids or ())]

    @property
    def has_certified_cross_domain_transport(self) -> bool:
        """True iff this wormhole carries validated cross-domain transport guarantees (not trial-only)."""
        needs_receipt = bool(
            self.preservation_contract.get("requires_verification_receipt", False)
            or "certification_mode" in self.preservation_contract
        )
        return (
            self.epistemic_status == "validated"
            and not bool(self.structure_mapping.get("unresolved_upstream_guard", False))
            and bool(self.preservation_contract.get("guarantees_valid", True))
            and (not needs_receipt or bool(self.verification_receipt_ids))
        )

    def mdl_bits(self) -> float:
        """Incremental description length of the wormhole morphism ONLY (excluding corroborated donor AST)."""
        if self.epistemic_status == "revoked":
            return 0.25
        eff_binds = self.input_mapping.get("target_role_bindings") or self.input_mapping.get("role_map") or {}
        bits = 1.5 + float(len(eff_binds))
        for sc in (self.input_mapping.get("scales") or {}).values():
            if abs(float(sc) - 1.0) > 1e-9:
                bits += _numeric_description_bits(float(sc))
        for sh in (self.input_mapping.get("shifts") or {}).values():
            if abs(float(sh)) > 1e-9:
                bits += _numeric_description_bits(float(sh))
        sc_y = float(self.output_mapping.get("scale", 1.0))
        sh_y = float(self.output_mapping.get("shift", 0.0))
        if abs(sc_y - 1.0) > 1e-9:
            bits += _numeric_description_bits(sc_y)
        if abs(sh_y) > 1e-9:
            bits += _numeric_description_bits(sh_y)
        for rule in self.applicability_guard:
            bits += 1.0 + _expression_description_bits(str(rule.get("field", "")))
            bits += _data_description_bits(rule.get("value"))
        if self.composed_from_ids:
            bits += 0.5 * len(self.composed_from_ids)
        return bits

    def evaluate_permission(
        self,
        requested_tier: str = "local_solver_guidance",
        *,
        target_tolerance: float = 0.05,
        target_features: dict[str, Any] | None = None,
        heldout_confirmed: bool = True,
    ) -> dict[str, Any]:
        """Evaluate `.wormhole_forest` 4-tier permission gate on this `GeneralizedWormhole`."""
        if self.epistemic_status == "revoked":
            return {
                "granted": False,
                "granted_tier": None,
                "requested_tier": requested_tier,
                "reason": "wormhole_revoked",
            }
        is_certified = self.has_certified_cross_domain_transport
        eff_tier = self.permission_tier
        if not is_certified and PERMISSION_ORDER.get(eff_tier, 2) > PERMISSION_ORDER["bounded_trial"]:
            eff_tier = "bounded_trial"
        claim_contract = {
            "claim_id": f"wh_claim:{self.wormhole_id}",
            "family_plugin": "m11_generalized_wormhole",
            "preconditions": deepcopy(self.applicability_guard),
            "conclusion_or_action": {"morphism_kind": self.morphism_kind, "target_node_id": self.target_node_id},
            "protocol_spec": {"node_version": self.target_node_version},
            "tolerance": float(target_tolerance),
            "evidence_status": "SUPPORTED_IN_SCOPE" if is_certified else "candidate",
            "permission_tier": eff_tier,
        }
        wh_edge_dict = {
            "wormhole_id": self.wormhole_id,
            "hop_error_budget": float(self.preservation_contract["hop_error_budget"]),
            "lipschitz_factor": float(self.preservation_contract["lipschitz_factor"]),
            "permission_tier": eff_tier,
            "align_conditions": {"inclusion_predicates": deepcopy(self.applicability_guard), "exclusion_predicates": []},
        }
        return evaluate_permission_gate(
            requested_tier=requested_tier,
            task_view={"goal_kind": "global_dialectical_theory_prediction", "target_metric": "rmse", "tolerance": float(target_tolerance)},
            target_features=target_features or {},
            claim_contract=claim_contract,
            scale_map=self.scale_map,
            wormhole_edge=wh_edge_dict,
            heldout_confirmed=heldout_confirmed and is_certified,
            implication_verified=is_certified,
        )

    def semantic_digest(self) -> str:
        return canonical_json_hash(self.to_dict(), length=64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wormhole_id": self.wormhole_id,
            "version": int(self.version),
            "source_node_id": self.source_node_id,
            "source_node_version": int(self.source_node_version),
            "target_node_id": self.target_node_id,
            "target_node_version": int(self.target_node_version),
            "morphism_kind": self.morphism_kind,
            "input_mapping": _fast_copy_plain(self.input_mapping),
            "output_mapping": _fast_copy_plain(self.output_mapping),
            "structure_mapping": _fast_copy_plain(self.structure_mapping),
            "applicability_guard": _fast_copy_plain(self.applicability_guard),
            "observation_map": _fast_copy_plain(self.observation_map),
            "scale_map": _fast_copy_plain(self.scale_map),
            "preservation_contract": _fast_copy_plain(self.preservation_contract),
            "permission_tier": self.permission_tier,
            "epistemic_status": self.epistemic_status,
            "source_evidence_ids": list(self.source_evidence_ids),
            "verification_receipt_ids": list(self.verification_receipt_ids),
            "composed_from_ids": list(self.composed_from_ids),
        }

    def fast_clone(self) -> "GeneralizedWormhole":
        obj = GeneralizedWormhole.__new__(GeneralizedWormhole)
        obj.wormhole_id = self.wormhole_id
        obj.version = self.version
        obj.source_node_id = self.source_node_id
        obj.source_node_version = self.source_node_version
        obj.target_node_id = self.target_node_id
        obj.target_node_version = self.target_node_version
        obj.morphism_kind = self.morphism_kind
        obj.input_mapping = _fast_copy_plain(self.input_mapping)
        obj.output_mapping = _fast_copy_plain(self.output_mapping)
        obj.structure_mapping = _fast_copy_plain(self.structure_mapping)
        obj.applicability_guard = _fast_copy_plain(self.applicability_guard)
        obj.observation_map = _fast_copy_plain(self.observation_map)
        obj.scale_map = _fast_copy_plain(self.scale_map)
        obj.preservation_contract = _fast_copy_plain(self.preservation_contract)
        obj.permission_tier = self.permission_tier
        obj.epistemic_status = self.epistemic_status
        obj.source_evidence_ids = list(self.source_evidence_ids)
        obj.verification_receipt_ids = list(self.verification_receipt_ids)
        obj.composed_from_ids = list(self.composed_from_ids)
        return obj

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GeneralizedWormhole":
        return cls(
            wormhole_id=str(data["wormhole_id"]),
            version=int(data.get("version", 1)),
            source_node_id=str(data["source_node_id"]),
            source_node_version=int(data.get("source_node_version", 1)),
            target_node_id=str(data["target_node_id"]),
            target_node_version=int(data.get("target_node_version", 1)),
            morphism_kind=str(data.get("morphism_kind", "role_permutation")),
            input_mapping=deepcopy(data.get("input_mapping") or {}),
            output_mapping=deepcopy(data.get("output_mapping") or {}),
            structure_mapping=deepcopy(data.get("structure_mapping") or {}),
            applicability_guard=deepcopy(data.get("applicability_guard") or []),
            observation_map=deepcopy(data.get("observation_map") or {}),
            scale_map=deepcopy(data.get("scale_map") or {}),
            preservation_contract=deepcopy(data.get("preservation_contract") or {}),
            permission_tier=str(data.get("permission_tier", "local_solver_guidance")),
            epistemic_status=str(data.get("epistemic_status", "validated")),
            source_evidence_ids=list(data.get("source_evidence_ids") or []),
            verification_receipt_ids=list(data.get("verification_receipt_ids") or []),
            composed_from_ids=list(data.get("composed_from_ids") or []),
        )


@dataclass
class M11StepReport:
    """Structured telemetry emitted after one `hegel_step(theory, obs)` execution."""

    step_index: int
    evidence_id: str
    domain: str
    initial_rmse: float
    final_rmse: float
    chosen_action: str
    candidate_scores: dict[str, float]
    blanket_reverified_count: int
    blanket_reused_cert_count: int
    total_obligations: int
    active_node_count: int
    total_mdl_bits: float
    historical_retention_rate: float
    contradiction_resolved: bool
    certificate: dict[str, Any] | None = None
    active_queries_issued: int = 0
    elapsed_ms: float = 0.0
    query_changed_winner: bool = False
    retroactively_resolved_ids: list[str] = field(default_factory=list)
    active_query_triggered: bool = False
    winner_changed: bool = False
    queries_used: int = 0
    pre_disagreement: float = 0.0
    post_disagreement: float = 0.0
    incumbent_confirmed_alternative_refuted: bool = False
    epistemic_debt: list[dict[str, Any]] = field(default_factory=list)
    requested_operation: str = ""
    effective_operation: str = ""
    decision_transitions: list[dict[str, Any]] = field(default_factory=list)


def evaluate_donor_corruption(
    prior_donor_pass_map: dict[str, bool],
    final_donor_pass_map: dict[str, bool],
) -> dict[str, Any]:
    """Distinguish true revision-induced donor regression from pre-existing unlearned donor items (`P2-01`)."""
    prior = {str(k): bool(v) for k, v in (prior_donor_pass_map or {}).items()}
    final = {str(k): bool(v) for k, v in (final_donor_pass_map or {}).items()}
    all_keys = sorted(set(prior.keys()) | set(final.keys()))
    regressed_ids = [k for k in all_keys if prior.get(k, False) and not final.get(k, False)]
    pre_existing_unlearned_ids = [k for k in all_keys if not prior.get(k, False) and not final.get(k, False)]
    recovered_ids = [k for k in all_keys if not prior.get(k, False) and final.get(k, False)]
    retained_ids = [k for k in all_keys if prior.get(k, False) and final.get(k, False)]
    donor_corrupted = bool(regressed_ids)
    legacy_any_donor_fail = any(not final.get(k, False) for k in all_keys)
    if regressed_ids:
        status = "revision_induced_regression"
    elif pre_existing_unlearned_ids:
        status = "pre_existing_unlearned"
    else:
        status = "clean"
    return {
        "donor_corrupted": donor_corrupted,
        "status": status,
        "regressed_ids": regressed_ids,
        "pre_existing_unlearned_ids": pre_existing_unlearned_ids,
        "recovered_ids": recovered_ids,
        "retained_ids": retained_ids,
        "legacy_any_donor_fail": legacy_any_donor_fail,
    }


def classify_concept_mint_provenance(theory: Any, concept_id: str) -> str:
    """Classify `concept_id` provenance (`host_minted` | `proposer_minted` | `unknown_legacy`) from receipts (`P2-02`).

    Never classifies by concept name prefix (`c_01`, `c_sat`, etc.).
    """
    cid = str(concept_id).strip()
    if not cid:
        return "unknown_legacy"

    def _map_tag(tag: Any) -> str | None:
        if not isinstance(tag, str) or not tag.strip():
            return None
        norm = tag.strip().lower()
        if norm in {"external_proposer", "proposer", "proposer_minted", "external_patch", "external", "llm_proposer", "external_llm"}:
            return "proposer_minted"
        if norm in {"host", "host_minted", "deterministic_grammar", "internal", "host_engine", "host_grammar"}:
            return "host_minted"
        return None

    contracts = theory.all_concept_contracts() if hasattr(theory, "all_concept_contracts") else {}
    c_obj = contracts.get(cid)
    if c_obj is not None:
        direct = _map_tag(getattr(c_obj, "minted_by", ""))
        if direct is not None:
            return direct
        meta_c = getattr(c_obj, "metadata", None) or {}
        if isinstance(meta_c, dict):
            for key in ("minted_by", "origin", "proposal_source"):
                mapped = _map_tag(meta_c.get(key))
                if mapped is not None:
                    return mapped

    nid_map = theory.concept_node_id_map() if hasattr(theory, "concept_node_id_map") else {}
    c_nid = nid_map.get(cid, f"concept:{cid}")
    nodes = getattr(theory, "nodes", None) or {}
    c_node = nodes.get(c_nid)
    if c_node is not None and isinstance(getattr(c_node, "metadata", None), dict):
        nd_meta = c_node.metadata
        for key in ("minted_by", "origin", "proposal_source", "patch_source"):
            mapped = _map_tag(nd_meta.get(key))
            if mapped is not None:
                return mapped

    receipts_store = getattr(theory, "verification_receipts", None)
    events = getattr(receipts_store, "events", ()) if receipts_store is not None else ()
    for ev in events:
        if not isinstance(ev, dict):
            continue
        details = ev.get("details") or {}
        cand_id = str(ev.get("candidate_id", ""))
        ev_cid = str(details.get("concept_id", ""))
        if ev_cid != cid and cand_id not in {cid, c_nid}:
            continue
        for key in ("minted_by", "patch_source", "proposal_source"):
            mapped = _map_tag(details.get(key))
            if mapped is not None:
                return mapped
        if ev.get("kind") in {"external_patch_compiled", "external_concept_patch"} or cand_id.startswith("ext_"):
            return "proposer_minted"
        if ev.get("kind") in {"host_concept_minted", "deterministic_concept_minted"}:
            return "host_minted"

    rev_hist = getattr(theory, "revision_history", None) or ()
    for entry in rev_hist:
        if not isinstance(entry, dict):
            continue
        cand_nid = str(entry.get("candidate_node_id", ""))
        if cand_nid == c_nid or entry.get("concept_id") == cid:
            mapped = _map_tag(entry.get("minted_by") or entry.get("proposal_source"))
            if mapped is not None:
                return mapped
            if cand_nid.startswith("ext_"):
                return "proposer_minted"

    return "unknown_legacy"


def summarize_concept_mint_provenance(theory: Any) -> dict[str, Any]:
    """Summarize all concepts in `theory` by authentic host/proposer provenance (`P2-02`)."""
    contracts = theory.all_concept_contracts() if hasattr(theory, "all_concept_contracts") else {}
    by_concept: dict[str, str] = {}
    host_ids: list[str] = []
    proposer_ids: list[str] = []
    unknown_ids: list[str] = []
    for cid in sorted(contracts.keys()):
        prov = classify_concept_mint_provenance(theory, cid)
        by_concept[cid] = prov
        if prov == "host_minted":
            host_ids.append(cid)
        elif prov == "proposer_minted":
            proposer_ids.append(cid)
        else:
            unknown_ids.append(cid)
    return {
        "host_minted_concepts": host_ids,
        "proposer_minted_concepts": proposer_ids,
        "unknown_legacy_concepts": unknown_ids,
        "by_concept": by_concept,
    }


@dataclass
class RevisionDecisionView:
    """Authoritative post-intake, pre-execution decision view shared by online execution & policy training (`G6`)."""

    pre_transition_theory_sha256: str
    pre_intake_obligations_count: int
    post_intake_theory: Any
    observation: WorldObservation
    initial_obligation: ExplanationObligation
    initial_rmse: float
    diagnosis: ConflictDiagnosis
    blanket: RevisionBlanketResult
    is_contradiction: bool


@dataclass(frozen=True)
class SharedDependencyEvidence:
    """Publicly auditable cross-domain dependency contract binding shared revisions to observable evidence (`U4-A`)."""

    dependency_id: str
    source_model_version: int
    target_domain: str
    supporting_observation_ids: tuple[str, ...] = ()
    identified_parameter_directions: tuple[str, ...] = ()
    validity_scope: tuple[dict[str, Any], ...] = ()
    remaining_ambiguity: str = "none"
    epistemic_tier: str = "local_verified"

    def __post_init__(self) -> None:
        dep_id = str(self.dependency_id).strip() if isinstance(self.dependency_id, str) else ""
        if not dep_id:
            raise ValueError("SharedDependencyEvidence dependency_id must be a non-empty string")
        if isinstance(self.source_model_version, bool) or not isinstance(self.source_model_version, int) or self.source_model_version < 0:
            raise ValueError(
                f"SharedDependencyEvidence source_model_version must be int >= 0, got {self.source_model_version!r}"
            )
        tgt_dom = str(self.target_domain).strip() if isinstance(self.target_domain, str) else ""
        if not tgt_dom:
            raise ValueError("SharedDependencyEvidence target_domain must be a non-empty string")

        obs_ids = (
            _string_tuple(self.supporting_observation_ids, "supporting_observation_ids")
            if self.supporting_observation_ids
            else ()
        )
        param_dirs = (
            _string_tuple(self.identified_parameter_directions, "identified_parameter_directions")
            if self.identified_parameter_directions
            else ()
        )
        scope = _dict_records(self.validity_scope, "validity_scope") if self.validity_scope else ()

        amb = str(self.remaining_ambiguity).strip() if isinstance(self.remaining_ambiguity, str) else ""
        if amb not in SHARED_DEPENDENCY_AMBIGUITY_STATES:
            raise ValueError(
                f"Invalid remaining_ambiguity {self.remaining_ambiguity!r}; expected one of {SHARED_DEPENDENCY_AMBIGUITY_STATES}"
            )
        tier = str(self.epistemic_tier).strip() if isinstance(self.epistemic_tier, str) else ""
        if tier not in U4_EPISTEMIC_TIERS:
            raise ValueError(
                f"Invalid epistemic_tier {self.epistemic_tier!r}; expected one of {U4_EPISTEMIC_TIERS}"
            )

        object.__setattr__(self, "dependency_id", dep_id)
        object.__setattr__(self, "source_model_version", int(self.source_model_version))
        object.__setattr__(self, "target_domain", tgt_dom)
        object.__setattr__(self, "supporting_observation_ids", tuple(dict.fromkeys(obs_ids)))
        object.__setattr__(self, "identified_parameter_directions", tuple(dict.fromkeys(param_dirs)))
        object.__setattr__(self, "validity_scope", scope)
        object.__setattr__(self, "remaining_ambiguity", amb)
        object.__setattr__(self, "epistemic_tier", tier)

    def semantic_digest(self) -> str:
        return canonical_json_hash(self.to_dict(), length=64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dependency_id": self.dependency_id,
            "source_model_version": int(self.source_model_version),
            "target_domain": self.target_domain,
            "supporting_observation_ids": list(self.supporting_observation_ids),
            "identified_parameter_directions": list(self.identified_parameter_directions),
            "validity_scope": _fast_copy_plain(list(self.validity_scope)),
            "remaining_ambiguity": self.remaining_ambiguity,
            "epistemic_tier": self.epistemic_tier,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SharedDependencyEvidence":
        if not isinstance(data, dict):
            raise ValueError("SharedDependencyEvidence data must be a dict")
        return cls(
            dependency_id=data["dependency_id"],
            source_model_version=data["source_model_version"],
            target_domain=data["target_domain"],
            supporting_observation_ids=data.get("supporting_observation_ids", ()),
            identified_parameter_directions=data.get("identified_parameter_directions", ()),
            validity_scope=tuple(_fast_copy_plain(g) for g in (data.get("validity_scope") or ())),
            remaining_ambiguity=str(data.get("remaining_ambiguity", "none")),
            epistemic_tier=str(data.get("epistemic_tier", "local_verified")),
        )


@dataclass(frozen=True)
class ParameterSupportSummary:
    """Schur-complement parameter-level identifiability, gauge, and finite-sample AICc summary (`U4-D` / `Z06`)."""

    parameter_names: tuple[str, ...] = ()
    identifiability_status: dict[str, str] = field(default_factory=dict)
    jacobian_rank: int = 0
    condition_number: float = float("inf")
    schur_min_eigenvalue: float = 0.0
    schur_param_eigenvalues: dict[str, float] = field(default_factory=dict)
    gauge_anchor_domain: str = ""
    gauge_ambiguity_detected: bool = False
    unique_support_rows: int = 0
    effective_dof: int = 0
    n_observations: int = 0
    aicc_status: str = "not_applicable"
    aicc_value: float | None = None

    def __post_init__(self) -> None:
        p_names = _string_tuple(self.parameter_names, "parameter_names", unique=True) if self.parameter_names else ()
        if not isinstance(self.identifiability_status, dict):
            raise ValueError("identifiability_status must be a dict[str, str]")
        norm_status: dict[str, str] = {}
        for k, v in sorted(self.identifiability_status.items(), key=lambda kv: str(kv[0])):
            ks = str(k).strip()
            vs = str(v).strip()
            if not ks or vs not in PARAMETER_IDENTIFIABILITY_STATUSES:
                raise ValueError(
                    f"Invalid identifiability_status[{k!r}]={v!r}; expected one of {sorted(PARAMETER_IDENTIFIABILITY_STATUSES)}"
                )
            if p_names and ks not in p_names:
                raise ValueError(f"identifiability_status key {ks!r} is not in parameter_names {p_names!r}")
            norm_status[ks] = vs

        if isinstance(self.jacobian_rank, bool) or not isinstance(self.jacobian_rank, (int, np.integer)) or int(self.jacobian_rank) < 0:
            raise ValueError(f"jacobian_rank must be int >= 0, got {self.jacobian_rank!r}")

        if isinstance(self.condition_number, bool) or not isinstance(self.condition_number, (int, float, np.integer, np.floating)):
            raise ValueError(f"condition_number must be numeric, got {self.condition_number!r}")
        cond_f = float(self.condition_number)
        if math.isnan(cond_f):
            cond_f = float("inf")
        elif cond_f < 0.0:
            raise ValueError(f"condition_number must be >= 0, got {cond_f}")

        if not _is_finite_number(self.schur_min_eigenvalue):
            raise ValueError(f"schur_min_eigenvalue must be finite, got {self.schur_min_eigenvalue!r}")
        schur_min_f = float(self.schur_min_eigenvalue)

        if not isinstance(self.schur_param_eigenvalues, dict):
            raise ValueError("schur_param_eigenvalues must be a dict[str, float]")
        norm_eigs: dict[str, float] = {}
        for k, v in sorted(self.schur_param_eigenvalues.items(), key=lambda kv: str(kv[0])):
            ks = str(k).strip()
            if not ks or not _is_finite_number(v):
                raise ValueError(f"Invalid schur_param_eigenvalues[{k!r}]={v!r}")
            if p_names and ks not in p_names:
                raise ValueError(f"schur_param_eigenvalues key {ks!r} is not in parameter_names {p_names!r}")
            norm_eigs[ks] = float(v)

        if not isinstance(self.gauge_anchor_domain, str):
            raise ValueError("gauge_anchor_domain must be a string")
        for field_name, int_val in (
            ("unique_support_rows", self.unique_support_rows),
            ("effective_dof", self.effective_dof),
            ("n_observations", self.n_observations),
        ):
            if isinstance(int_val, bool) or not isinstance(int_val, (int, np.integer)) or int(int_val) < 0:
                raise ValueError(f"{field_name} must be int >= 0, got {int_val!r}")

        u_rows = int(self.unique_support_rows)
        eff_dof = int(self.effective_dof)
        n_obs = int(self.n_observations)

        aicc_st = str(self.aicc_status).strip() if isinstance(self.aicc_status, str) else ""
        if aicc_st not in {"applicable", "not_applicable"}:
            raise ValueError(f"Invalid aicc_status {self.aicc_status!r}; expected 'applicable' or 'not_applicable'")
        if aicc_st == "applicable":
            if n_obs <= eff_dof + 1:
                raise ValueError(
                    f"aicc_status cannot be 'applicable' when n_observations ({n_obs}) <= effective_dof + 1 ({eff_dof + 1})"
                )
            if self.aicc_value is None or not _is_finite_number(self.aicc_value):
                raise ValueError("aicc_value must be a finite float when aicc_status == 'applicable'")
            aicc_val: float | None = float(self.aicc_value)
        else:
            if self.aicc_value is not None:
                raise ValueError("aicc_value must be None when aicc_status == 'not_applicable'")
            aicc_val = None

        object.__setattr__(self, "parameter_names", p_names)
        object.__setattr__(self, "identifiability_status", norm_status)
        object.__setattr__(self, "jacobian_rank", int(self.jacobian_rank))
        object.__setattr__(self, "condition_number", cond_f)
        object.__setattr__(self, "schur_min_eigenvalue", schur_min_f)
        object.__setattr__(self, "schur_param_eigenvalues", norm_eigs)
        object.__setattr__(self, "gauge_anchor_domain", self.gauge_anchor_domain.strip())
        object.__setattr__(self, "gauge_ambiguity_detected", bool(self.gauge_ambiguity_detected))
        object.__setattr__(self, "unique_support_rows", u_rows)
        object.__setattr__(self, "effective_dof", eff_dof)
        object.__setattr__(self, "n_observations", n_obs)
        object.__setattr__(self, "aicc_status", aicc_st)
        object.__setattr__(self, "aicc_value", aicc_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_names": list(self.parameter_names),
            "identifiability_status": dict(self.identifiability_status),
            "jacobian_rank": int(self.jacobian_rank),
            "condition_number": float(self.condition_number) if math.isfinite(self.condition_number) else None,
            "schur_min_eigenvalue": float(self.schur_min_eigenvalue),
            "schur_param_eigenvalues": dict(self.schur_param_eigenvalues),
            "gauge_anchor_domain": self.gauge_anchor_domain,
            "gauge_ambiguity_detected": bool(self.gauge_ambiguity_detected),
            "unique_support_rows": int(self.unique_support_rows),
            "effective_dof": int(self.effective_dof),
            "n_observations": int(self.n_observations),
            "aicc_status": self.aicc_status,
            "aicc_value": float(self.aicc_value) if self.aicc_value is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParameterSupportSummary":
        if not isinstance(data, dict):
            raise ValueError("ParameterSupportSummary data must be a dict")
        raw_cond = data.get("condition_number")
        cond = float("inf") if raw_cond is None else float(raw_cond)
        raw_aicc = data.get("aicc_value")
        return cls(
            parameter_names=tuple(str(x) for x in (data.get("parameter_names") or ())),
            identifiability_status={str(k): str(v) for k, v in (data.get("identifiability_status") or {}).items()},
            jacobian_rank=int(data.get("jacobian_rank", 0)),
            condition_number=cond,
            schur_min_eigenvalue=float(data.get("schur_min_eigenvalue", 0.0)),
            schur_param_eigenvalues={str(k): float(v) for k, v in (data.get("schur_param_eigenvalues") or {}).items()},
            gauge_anchor_domain=str(data.get("gauge_anchor_domain", "")),
            gauge_ambiguity_detected=bool(data.get("gauge_ambiguity_detected", False)),
            unique_support_rows=int(data.get("unique_support_rows", 0)),
            effective_dof=int(data.get("effective_dof", 0)),
            n_observations=int(data.get("n_observations", 0)),
            aicc_status=str(data.get("aicc_status", "not_applicable")),
            aicc_value=(float(raw_aicc) if raw_aicc is not None else None),
        )
