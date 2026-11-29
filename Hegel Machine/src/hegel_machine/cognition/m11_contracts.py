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
     `MODIFIES_BOUNDARY_OF`, and `PREDICTS_NEW_CASE`.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Callable


M11_REQUIRED_PROMOTION_RELATIONS: tuple[str, ...] = (
    "GENERALIZES",
    "REDUCES_TO_UNDER_SCOPE",
    "EXPLAINS_RESIDUAL",
    "PRESERVES_SUCCESS_CASES",
    "MODIFIES_BOUNDARY_OF",
    "PREDICTS_NEW_CASE",
)

M11_ACTION_SPACE: tuple[str, ...] = (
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

M11_ABLATION_ARMS: tuple[str, ...] = (
    "FlatArchive",   # Arm A: independent per-episode memorization / flat archive
    "GrowingTree",   # Arm B: downward specialization & local refit only (no upward abstraction)
    "FixedGraph",    # Arm C: parametric reweight on fixed topology only
    "WormholeDAG",   # Arm D: split + reweight + lateral reuse + local merge (M10-style, no upward Generalize/Reground/Collapse)
    "FullHegel",     # Arm E: full M11 dialectical engine (all operators + Dynamic Revision Blanket + GlobalConsistencyGate)
)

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
        bad = set(self.observable_context.keys()) & FORBIDDEN_OBSERVATION_KEYS
        if bad:
            raise ValueError(f"Zero-leakage violation: forbidden keys in observable_context: {sorted(bad)}")
        if len(self.x_rows) != len(self.y_values):
            raise ValueError(f"x_rows ({len(self.x_rows)}) and y_values ({len(self.y_values)}) length mismatch")
        if self.x_rows and len(self.x_rows[0]) != len(self.feature_names):
            raise ValueError("x_rows column width does not match feature_names")

    def observation_digest(self) -> str:
        return canonical_json_hash(
            {
                "evidence_id": self.evidence_id,
                "domain": self.domain,
                "feature_names": list(self.feature_names),
                "x_rows": [[float(v) for v in row] for row in self.x_rows],
                "y_values": [float(v) for v in self.y_values],
                "tolerance": float(self.tolerance),
                "is_interventional": self.is_interventional,
                "intervened_var": self.intervened_var,
            }
        )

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
            "observable_context": deepcopy(self.observable_context),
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
            observable_context=deepcopy(data.get("observable_context") or {}),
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
    epistemic_status: str = "unresolved"  # "explained" | "unresolved" | "reinterpreted" | "noisy_accepted"
    certificate_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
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
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExplanationObligation":
        return cls(
            evidence_id=str(data["evidence_id"]),
            domain=str(data["domain"]),
            observation_digest=str(data["observation_digest"]),
            observation=WorldObservation.from_dict(data["observation"]),
            tolerance=float(data["tolerance"]),
            explanation_path=list(data.get("explanation_path") or []),
            bound_node_versions={str(k): int(v) for k, v in (data.get("bound_node_versions") or {}).items()},
            bound_guard_digest=str(data.get("bound_guard_digest") or ""),
            residual_rmse=float(data.get("residual_rmse", float("inf"))),
            residual_max_abs=float(data.get("residual_max_abs", float("inf"))),
            epistemic_status=str(data.get("epistemic_status", "unresolved")),
            certificate_hash=str(data.get("certificate_hash") or ""),
        )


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

    def guard_digest(self) -> str:
        return canonical_json_hash(self.scope_guard)

    def mdl_bits(self) -> float:
        """Deterministic Minimum Description Length complexity penalty `L(node)` (blocks bloated fake generalizations)."""
        # Active nodes pay full structural cost; retired limiting_case / collapsed nodes keep archival pointer only.
        if self.epistemic_status in {"limiting_case", "collapsed", "regrounded", "deprecated"}:
            return 0.35
        term_cost = 0.0
        for t in self.basis_terms:
            # Penalize higher-order / composite terms proportionally to symbolic tokens
            ops = sum(t.count(ch) for ch in ("*", "/", "+", "-", "("))
            term_cost += 1.6 + 0.45 * ops
        guard_cost = 1.4 * len(self.scope_guard)
        node_overhead = 2.0
        return node_overhead + term_cost + guard_cost

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["causal_edges"] = [[u, v] for u, v in self.causal_edges]
        equations = out["metadata"].get("structural_equations")
        if isinstance(equations, dict):
            # JSON key sorting must not change the execution sequence. Encode old
            # weighted-basis specs as JSON strings alongside symbolic expressions.
            out["metadata"]["structural_equations"] = [
                [str(var), spec if isinstance(spec, str) else json.dumps(spec, sort_keys=True)]
                for var, spec in equations.items()
            ]
        return out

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

    def __post_init__(self) -> None:
        if not self.certificate_hash:
            self.certificate_hash = canonical_json_hash(
                {
                    "certificate_id": self.certificate_id,
                    "action": self.action,
                    "candidate_node_id": self.candidate_node_id,
                    "parent_node_ids": self.parent_node_ids,
                    "old_success_preservation": self.old_success_preservation,
                    "residual_explanation_gain": self.residual_explanation_gain,
                    "limiting_case_reduction_fidelity": self.limiting_case_reduction_fidelity,
                    "mdl_compression_delta": self.mdl_compression_delta,
                    "novel_prediction_readiness": self.novel_prediction_readiness,
                    "max_historical_regression": self.max_historical_regression,
                    "retroactive_projection_passed": self.retroactive_projection_passed,
                    "relation_types": sorted(self.relation_types),
                    "approved": self.approved,
                    "reason": self.reason,
                    "bound_node_digests": self.bound_node_digests,
                    "bound_evidence_digests": self.bound_evidence_digests,
                }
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
