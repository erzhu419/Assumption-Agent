"""Shared immutable contracts, data models, and arena protocols for the 2D Recursive Hegel Machine (RHT-2D).

Frozen interface baseline shared across all subsystems:
- Core Graph / Projections / Wormholes / 2D Blanket (`sandbox.py`, `state.py`, `wormholes.py`, `blanket.py`)
- Credit / Invention / LLM / Engine (`credit.py`, `invention.py`, `llm.py`, `engine.py`)
- Domain-Agnostic Arenas & Runner (`arenas/base.py`, `runner.py`)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, Callable, Literal

if TYPE_CHECKING:
    from rht_2d.arenas.base import ArenaSemantics


def canonical_json(obj: Any) -> str:
    """Serialize obj deterministically for content-addressed SHA-256 digests."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def canonical_sha256(obj: Any, length: int = 16) -> str:
    """Return deterministic truncated SHA-256 hex digest of any JSON-serializable payload."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:length]


class PermissionTier(IntEnum):
    """4-tier operational permission hierarchy (inherited from Hegel wormhole_forest)."""

    RETRIEVE_CANDIDATE = 1
    BOUNDED_TRIAL = 2
    LOCAL_SOLVER_GUIDANCE = 3
    VALIDATED_PRUNING = 4


class ArtifactHealthState(str, Enum):
    """Execution status for an implementation under a particular input contract."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass(frozen=True)
class ArtifactKey:
    role: str
    code_digest: str
    runtime_version: str = "v1"
    abi: str = "rht2d_v1"


@dataclass(frozen=True)
class Artifact:
    """Executable source under an interface, without any execution authority."""

    digest: str
    code: str
    role: str
    structural_scope: tuple
    parameter_contract: tuple


@dataclass
class LocalBinding:
    """Evidence and permissions for one implementation at one pair of budgets."""

    artifact_digest: str
    parameter_scope: tuple
    status: str = "candidate"
    permission_tier: int = PermissionTier.BOUNDED_TRIAL
    support_receipts: set[str] = field(default_factory=set)
    failures: set[str] = field(default_factory=set)
    node_id: str = ""
    conditional: bool = False
    # Fast, bounded attribution index. The full proof history remains above.
    recent_productions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionScope:
    """Stable input contract shared by matching episodes and source slots."""

    rep_version: int
    protocol_version: int
    input_schema_digest: str
    action_shape: tuple[int, ...]
    evidence_kind: str
    bridge_scope: str = ""

    @property
    def digest(self) -> str:
        return canonical_sha256(asdict(self))


@dataclass(frozen=True)
class ArtifactHealth:
    state: ArtifactHealthState
    failure_count: int = 0
    last_error_kind: str = ""
    last_error_detail: str = ""
    failure_receipts: tuple[str, ...] = ()
    next_eligible_exposure: int = 0
    exposure_count: int = 0
    last_known_good: str = ""
    attempted_patch_digests: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArtifactIncident:
    """An operational failure, independent of any scientific counterexample."""

    incident_id: str
    artifact_key: ArtifactKey
    scope: ExecutionScope
    episode_id: str
    receipt_id: str
    error_kind: str
    error_detail: str
    phase: str
    source_slot: str
    law_id: str = ""
    recovered_by: str = ""


@dataclass(frozen=True)
class EvidenceRef:
    receipt_id: str
    kind: str
    subject_id: str = ""
    code_digest: str = ""
    episode_id: str = ""
    scope: str = ""
    rep_version: int = 1
    protocol_version: int = 1


@dataclass(frozen=True)
class ControlObservation:
    """A visible decision paired with paid, host-recorded channel readings."""

    scope_digest: str
    episode_digest: str
    winner: tuple[str, ...]
    channel_signals: tuple[tuple[str, int], ...]
    measurement_receipts: tuple[str, ...]
    control_receipt: str


@dataclass(frozen=True)
class DecoderCandidate:
    decoder_digest: str
    parameters_digest: str
    fitted_controls: tuple[str, ...]
    frozen_at: int


@dataclass(frozen=True)
class DecodeCommitment:
    """A prospective prediction sealed before returning the read to the probe."""

    decoder_digest: str
    measured_signals: tuple[tuple[str, int], ...]
    predicted_action: tuple[str, ...]
    committed_at: int
    validation_receipt: str | None


@dataclass(frozen=True)
class CalCertificate:
    """Host evidence for the validity of a decoder in one scope."""

    decoder_digest: str
    channel_protocol: int
    candidate_space: tuple[str, ...]
    measurement_receipts: tuple[str, ...]
    distinct_controls: tuple[tuple[str, ...], ...]
    validation_receipts: tuple[str, ...]
    valid_scope: str
    ready: bool = False
    status: str = "WAITING"
    parameters_digest: str = ""

    def __post_init__(self):
        if (self.ready or self.status == "READY") and len(set(self.distinct_controls)) < 2:
            raise ValueError("Decoder readiness requires two distinct visible controls")


@dataclass(frozen=True)
class DecisionEvidence:
    """Host inputs to one decision, frozen before any production feedback."""

    law_id: str
    predicate_id: str
    probe_id: str | None
    bridge_id: str | None
    solver_digest: str
    probe_digest: str | None
    seen_receipts: tuple[str, ...]
    paid_receipts: tuple[str, ...]
    chosen_action: tuple[str, ...]
    frozen_at: int
    representation_version: int
    protocol_version: int


@dataclass(frozen=True)
class DecisionLoss:
    selector_loss: float
    routing_loss: float
    coverage_loss: float
    measurements_comparable: bool
    bridge_verified: bool
    unresolved: bool


@dataclass(frozen=True)
class AmortizationReceipt:
    """Asset used at decision time, with the final cost of the entire window."""

    episode_id: str
    executed_digest: str
    producing_claim_id: str
    representation_version: int
    origin_event: str
    origin_step: int
    ancestor_receipts: tuple[str, ...]
    llm_calls: int
    probe_cost: float
    optimal: bool


# Control validity and solver failures have independent lifetimes. In particular,
# a new solver or action budget cannot erase a deployment's negative control.
NegativeBridgeKey = tuple[str, str, int, str]
PassiveFailureKey = tuple[str, str, tuple, tuple, str]


@dataclass(frozen=True)
class PassiveCandidate:
    """A source artifact available for a trial without its original proof."""

    code_digest: str
    source_claim_id: str
    predicate_digest: str
    representation_version: int
    protocol_version: int
    source_scope: tuple
    required_capabilities: frozenset[str]


@dataclass
class PassiveRecovery:
    """Local support and repair budget for one passive input contract."""

    negative_bridge_receipt: str
    candidates: tuple[PassiveCandidate, ...]
    active_digest: str | None
    failed_digests: set[str]
    repair_attempts: int = 0
    production_support: tuple[str, ...] = ()
    last_failure: PassiveFailureKey | None = None
    # Each semantic identity is represented by the first failed receipt's
    # source digest, keeping the public failure key traceable to exact code.
    failed_by_identity: dict[str, str] = field(default_factory=dict)
    unresolved_signatures: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ShadowRepresentationCandidate:
    """Frozen proposal. Only host replays can extend its validation record."""

    candidate_id: str
    source_law_id: str
    scope_key: tuple
    predicate_code: str
    solver_code: str
    created_at_step: int
    fitted_episode_ids: frozenset[str] = frozenset()
    prospective_episode_ids: frozenset[str] = frozenset()
    distinct_winners: frozenset[tuple[str, ...]] = frozenset()
    distinguishable_count: int = 0
    failures: int = 0
    evidence_refs: tuple[str, ...] = ()
    status: Literal["shadow", "promoted", "rejected"] = "shadow"
    proposal_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PendingInquiryUpgrade:
    source_probe_digest: str
    candidate_probe_code: str
    evidence_refs: tuple[str, ...]
    scope_digest: str
    attempts: int = 0
    evidence_signature: str = ""


@dataclass(frozen=True)
class DecisionProof:
    episode_id: str
    law_id: str
    bridge_id: str
    predicate_id: str
    guard_scope: str
    rep_version: int
    protocol_version: int
    bridge_tested_this_episode: bool = False
    replica_predicted_utility: float | None = None


class EvidenceStatus(str, Enum):
    """Epistemic status of a claim, bridge, or hypothesis."""

    CANDIDATE = "candidate"
    SUPPORTED_IN_SCOPE = "supported_in_scope"
    SUSPENDED = "suspended"
    REFUTED_IN_SCOPE = "refuted_in_scope"
    UNKNOWN = "unknown"


class KleeneValue(str, Enum):
    """Strong Kleene 3-valued logic outcome (missing observable never yields false refutation)."""

    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"


class CommutativityStatus(str, Enum):
    """Four-state status for approximate commuting 2-cells D_square."""

    COMMUTES = "COMMUTES"
    VIOLATED = "VIOLATED"
    UNRESOLVED = "UNRESOLVED"
    INCOMPARABLE = "INCOMPARABLE"


class ClaimKind(str, Enum):
    """Unified epistemic node roles across both vertical and horizontal axes."""

    LAW = "law"
    PREMISE = "premise"
    PROBE = "probe"
    PREDICATE = "predicate"
    BRIDGE = "bridge"
    OPTION = "option"
    CONCEPT = "concept"


class WormholeKind(str, Enum):
    """Three-mode Wormhole Algebra: answers (H), abstraction lenses (V), inquiry options (D)."""

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    DIAGONAL = "diagonal"


@dataclass(frozen=True)
class TaskView:
    """Contract 1: External task objective, metric, tolerance, and resource budget."""

    goal_kind: str
    target_metric: str
    tolerance: float
    action_budget: int = 2
    probe_budget: float = 10.0
    llm_call_budget: int = 6
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObservationMap:
    """Contract 2: Observation channel, readout transform, protocol version, and calibration."""

    channel_id: str
    readout_transform: str = "identity"
    protocol_version: int = 1
    calibration_params: dict[str, Any] = field(default_factory=dict)
    noise_std: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScaleMap:
    """Contract 3: Representation / coarse-graining contract and closure metadata."""

    representation_version: int = 1
    coarse_op: str = "default_coarse"
    predicate_ids: tuple[str, ...] = ()
    closure_scope: str = "unknown"  # exact | steady_state_only | transient_approx | not_closed | unknown
    discarded_fields: tuple[str, ...] = ()
    error_budget: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimContract:
    """Contract 4: Explicit epistemic claim strength, preconditions, tolerance, and permission."""

    claim_id: str
    claim_kind: ClaimKind
    statement: str
    preconditions: list[dict[str, Any]] = field(default_factory=list)
    tolerance: float = 0.05
    permission_tier: PermissionTier = PermissionTier.RETRIEVE_CANDIDATE
    evidence_status: EvidenceStatus = EvidenceStatus.CANDIDATE
    node_version: int = 1
    artifact_code: str = ""
    artifact_digest: str = ""
    origin_event: str = ""
    origin_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["claim_kind"] = self.claim_kind.value
        data["permission_tier"] = int(self.permission_tier)
        data["evidence_status"] = self.evidence_status.value
        return data


@dataclass(frozen=True)
class GuardClause:
    """One atomic Kleene predicate clause."""

    field_name: str
    op: str  # "==", "!=", "<", "<=", ">", ">=", "in", "not_in"
    value: Any

    def evaluate(self, features: dict[str, Any]) -> KleeneValue:
        if self.field_name not in features or features[self.field_name] is None:
            return KleeneValue.UNKNOWN
        actual = features[self.field_name]
        if self.op == "==":
            return KleeneValue.TRUE if actual == self.value else KleeneValue.FALSE
        if self.op == "!=":
            return KleeneValue.TRUE if actual != self.value else KleeneValue.FALSE
        if self.op == "in":
            return KleeneValue.TRUE if actual in self.value else KleeneValue.FALSE
        if self.op == "not_in":
            return KleeneValue.TRUE if actual not in self.value else KleeneValue.FALSE
        if isinstance(actual, bool) or not isinstance(actual, (int, float)) or not math.isfinite(float(actual)):
            return KleeneValue.UNKNOWN
        lhs, rhs = float(actual), float(self.value)
        if self.op == "<":
            return KleeneValue.TRUE if lhs < rhs else KleeneValue.FALSE
        if self.op == "<=":
            return KleeneValue.TRUE if lhs <= rhs else KleeneValue.FALSE
        if self.op == ">":
            return KleeneValue.TRUE if lhs > rhs else KleeneValue.FALSE
        if self.op == ">=":
            return KleeneValue.TRUE if lhs >= rhs else KleeneValue.FALSE
        return KleeneValue.UNKNOWN


@dataclass
class KleeneGuard:
    """Conjunctive 3-valued guard plus ALIGN near-miss exclusions."""

    clauses: list[GuardClause] = field(default_factory=list)
    exclusions: list[GuardClause] = field(default_factory=list)

    def evaluate(self, features: dict[str, Any]) -> KleeneValue:
        # Any triggered exclusion immediately refutes applicability.
        for ex in self.exclusions:
            if ex.evaluate(features) == KleeneValue.TRUE:
                return KleeneValue.FALSE
        if not self.clauses:
            return KleeneValue.TRUE
        has_unknown = False
        for clause in self.clauses:
            res = clause.evaluate(features)
            if res == KleeneValue.FALSE:
                return KleeneValue.FALSE
            if res == KleeneValue.UNKNOWN:
                has_unknown = True
        return KleeneValue.UNKNOWN if has_unknown else KleeneValue.TRUE


@dataclass
class SupportEnvelope:
    """Dual-layer empirical support hull + explicit gray zone (max_supported < x < min_refuted)."""

    observed_numeric_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    observed_categorical_values: dict[str, set[Any]] = field(default_factory=dict)
    gray_zone_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)  # field -> (max_supported, min_refuted)
    positive_witness_digests: set[str] = field(default_factory=set)
    negative_witness_digests: set[str] = field(default_factory=set)

    def record_positive(self, features: dict[str, Any], digest: str) -> None:
        self.positive_witness_digests.add(digest)
        for key, val in features.items():
            if val is None:
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                v = float(val)
                lo, hi = self.observed_numeric_bounds.get(key, (v, v))
                self.observed_numeric_bounds[key] = (min(lo, v), max(hi, v))
            elif isinstance(val, (str, bool)):
                self.observed_categorical_values.setdefault(key, set()).add(val)

    def record_negative(self, features: dict[str, Any], digest: str) -> None:
        self.negative_witness_digests.add(digest)
        for key, val in features.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                v = float(val)
                bounds = self.observed_numeric_bounds.get(key)
                if bounds is not None and v > bounds[1]:
                    cur_max_sup, cur_min_ref = self.gray_zone_bounds.get(key, (bounds[1], v))
                    self.gray_zone_bounds[key] = (max(cur_max_sup, bounds[1]), min(cur_min_ref, v))

    def classify(self, features: dict[str, Any]) -> str:
        """Return IN_SUPPORT | UNKNOWN_GRAY_ZONE | REFUTED_OUT_OF_BOUNDS | OUT_OF_SUPPORT."""
        if not self.positive_witness_digests:
            return "OUT_OF_SUPPORT"
        in_gray = False
        out_of_support = False
        for key, (max_sup, min_ref) in self.gray_zone_bounds.items():
            raw = features.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
                v = float(raw)
                if v >= min_ref - 1e-12:
                    return "REFUTED_OUT_OF_BOUNDS"
                if v > max_sup + 1e-12:
                    in_gray = True
        if in_gray:
            return "UNKNOWN_GRAY_ZONE"
        for key, (lo, hi) in self.observed_numeric_bounds.items():
            raw = features.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
                v = float(raw)
                if v < lo - 1e-12 or v > hi + 1e-12:
                    out_of_support = True
        for key, allowed in self.observed_categorical_values.items():
            raw = features.get(key)
            if raw is not None and isinstance(raw, (str, bool)) and raw not in allowed:
                out_of_support = True
        return "OUT_OF_SUPPORT" if out_of_support else "IN_SUPPORT"


@dataclass(frozen=True)
class ExecutionReceipt:
    """Immutable content-addressed sandbox/probe/production receipt appended to L_t."""

    receipt_id: str
    kind: str  # "probe" | "predicate" | "solve" | "bridge_check" | "production" | "replay"
    episode_id: str
    input_digest: str
    code_digest: str
    passed: bool
    utility: float
    cost: float
    output: Any
    error_kind: str = "none"  # "none" | "scientific_mismatch" | "execution_error" | "timeout" | "schema_error"
    sha256: str = ""
    error_detail: str = ""
    subject_id: str = ""
    scope_digest: str = ""
    template_accesses: tuple[dict, ...] = ()
    template_access_summary: dict | None = None

    def __post_init__(self) -> None:
        # Leave legacy vars(receipt) payloads and hashes unchanged without a trace.
        for name in ("template_accesses", "template_access_summary"):
            if not getattr(self, name):
                object.__delattr__(self, name)
        if not self.sha256:
            # Empty optional fields must leave legacy receipt hashes unchanged.
            metadata = {name: getattr(self, name)
                        for name in ("error_detail", "subject_id", "scope_digest",
                                     "template_accesses", "template_access_summary")
                        if getattr(self, name)}
            digest = canonical_sha256(
                {
                    "receipt_id": self.receipt_id,
                    "kind": self.kind,
                    "episode_id": self.episode_id,
                    "input_digest": self.input_digest,
                    "code_digest": self.code_digest,
                    "passed": self.passed,
                    "utility": round(self.utility, 8),
                    "cost": round(self.cost, 8),
                    "output": self.output,
                    "error_kind": self.error_kind,
                    **metadata,
                },
                length=32,
            )
            object.__setattr__(self, "sha256", digest)


@dataclass
class CounterexampleRecord:
    """Three-layer counterexample model: Permanent Witness / Revisable Interpretation / Soft-Revocable Applicability."""

    ce_id: str
    witness: dict[str, Any]  # Immutable empirical fact + receipt_id
    conflict_assumptions: frozenset[str]  # Minimal Nogood set of node/claim IDs
    interpretation_note: str = ""
    scope_guard: KleeneGuard = field(default_factory=KleeneGuard)
    representation_version: int = 1
    protocol_version: int = 1
    active: bool = True
    withdrawal_receipt_id: str | None = None


@dataclass(frozen=True)
class WithdrawalReceipt:
    """Four-way verified withdrawal receipt (allows rho_new=None for immediate SUSPENDED state)."""

    ticket_id: str
    target_node_id: str
    rho_prior: str  # receipt_id proving historical validity
    rho_pres: str | None  # receipt_id proving preserved capabilities still healthy
    rho_fail: str  # receipt_id proving scientific failure (not infra/timeout)
    rho_new: str | None = None  # receipt_id proving replacement (None -> SUSPENDED only)
    withdrawal_kind: str = "law_replacement"
    evidence_refs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodePublicView:
    """Domain-agnostic public observation handed to the agent at episode start."""

    episode_id: str
    step_index: int
    family_tag: str  # Anonymized domain/surface token (never reveals hidden regime label!)
    context: dict[str, Any]  # Public observable metadata (e.g., deploy_mode, scale, channel_ids)
    coarse_features: dict[str, Any]  # Default ScaleMap coarse summary (may contain K_Q aliasing!)
    raw_passive_log: dict[str, Any]  # Richer passive data discarded by coarse ScaleMap (for predicate invention!)
    available_actions: tuple[str, ...]
    action_budget: int
    probe_budget: float
    task_view: TaskView


@dataclass(frozen=True)
class ProbeResult:
    """Deterministic response returned by a replica probe or bridge check."""

    ok: bool
    cost: float
    payload: dict[str, Any]
    error: str = ""


@dataclass(frozen=True)
class EpisodeOutcome:
    """Deterministic production evaluation result (ground-truth external utility)."""

    episode_id: str
    chosen_actions: tuple[str, ...]
    utility: float
    max_possible_utility: float
    optimal: bool
    passed: bool
    penalty: float = 0.0
    counterexample_witness: dict[str, Any] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplayResult:
    """Zero-LLM deterministic verification result on a historical episode."""

    episode_id: str
    passed: bool
    utility: float
    max_possible_utility: float
    error_kind: str = "none"


@dataclass
class OptionStats:
    """Cumulative host observations for one class of inquiry opportunities."""

    opportunities: int = 0
    attempts: int = 0
    successes: int = 0
    observed_utility_gain: float = 0.0
    observed_cost: float = 0.0
    downstream_uses: int = 0
    downstream_savings: float = 0.0
    last_failure_digest: str | None = None


class ReplicaSandbox(ABC):
    """Resettable interactive probe interface for an episode (billed per call)."""

    @property
    @abstractmethod
    def spent_cost(self) -> float:
        ...

    @property
    @abstractmethod
    def remaining_budget(self) -> float:
        ...

    @abstractmethod
    def reset(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def step_batch(self, actions: list[str] | tuple[str, ...]) -> ProbeResult:
        ...

    @abstractmethod
    def read_channel(self, channel_id: str) -> ProbeResult:
        ...

    @abstractmethod
    def inspect_state(self) -> dict[str, Any]:
        ...


class InteractiveArena(ABC):
    """Interactive arena protocol shared by all tracks."""

    def semantics(self) -> ArenaSemantics:
        """Keep existing arenas on the unordered contract unless they opt in."""
        from rht_2d.arenas.base import SetArenaSemantics

        return SetArenaSemantics()

    @abstractmethod
    def episode_ids(self) -> list[str]:
        ...

    @abstractmethod
    def observe_public(self, episode_id: str) -> EpisodePublicView:
        ...

    @abstractmethod
    def open_replica(self, episode_id: str) -> ReplicaSandbox:
        ...

    @abstractmethod
    def check_bridge_probe(self, episode_id: str, query: dict[str, Any]) -> ProbeResult:
        ...

    @abstractmethod
    def execute_production(self, episode_id: str, chosen_actions: list[str] | tuple[str, ...]) -> EpisodeOutcome:
        ...

    @abstractmethod
    def evaluate_solver_replay(
        self,
        episode_id: str,
        solver_fn: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], list[str]],
        extracted_features: dict[str, Any],
        probe_results: dict[str, Any],
    ) -> ReplayResult:
        ...
