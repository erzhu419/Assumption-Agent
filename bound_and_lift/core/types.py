"""Shared contracts for maximization over boxes and lift supports."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from math import fsum, isfinite
from numbers import Real
from typing import Any, Iterable, Protocol, Sequence, runtime_checkable

from numpy.random import Generator

from .interval import _down, _exact


class CertStatus(str, Enum):
    VERIFIED = "VERIFIED"
    NUMERICAL = "NUMERICAL"
    UNKNOWN = "UNKNOWN"


ARM_NAMES = (
    "B1_null_only",
    "B2_flat_joint",
    "B3_blacklist",
    "A1_bound_only",
    "A2_cert_routing",
    "M_full",
    "M_no_res_fb",
    "M_frozen_inc",
    "P_feasible_first",
    "D_domain_rival",
    "D_static",
    "A0_scheduler_only",
    "A0_cuts_only",
    "A1_bound_cuts",
    "A2_routing_cuts",
    "D_static_routed",
)

PHASE1_ARM_NAMES = (
    "A0_scheduler_only",
    "A1_bound_only",
    "A0_cuts_only",
    "A1_bound_cuts",
    "A2_cert_routing",
    "A2_routing_cuts",
    "M_no_res_fb",
    "M_full",
    "B2_flat_joint",
    "D_static",
    "D_static_routed",
)

Support = tuple[str, ...]


@dataclass
class ResourceCutRow:
    """Necessary over the named proof scope, including any support exclusions.

    The RHS bounds 1 - a0 from below. An empty support tuple denotes the null.
    """

    row_id: str
    box_id: str
    a0: float
    coeffs: dict[str, float]
    rhs: float
    status: CertStatus
    proof_method: str
    proof_sec: float
    notes: str = ""
    scope_fingerprint: str = ""
    scope_meta: dict[str, Any] = field(default_factory=dict)
    excluded_supports: tuple[Support, ...] = ()


@dataclass
class ViolationCert:
    """Only verified box-wide exclusions can remove supports. Scores are hints.

    cert_sec is incremental extraction CPU time, excluding row proofs.
    compatible_supports covers lifts. None means no restriction, () means no
    lifts survive. Excluding the null itself requires () in excluded_supports.
    """

    mode: str
    box_id: str
    support: Support
    unstable_values: tuple[complex, ...]
    ranking_scores: dict[str, float]
    compatible_supports: tuple[Support, ...] | None
    excluded_supports: tuple[Support, ...]
    resource_rows: tuple[ResourceCutRow, ...]
    status: CertStatus
    cert_sec: float
    notes: str = ""
    scope_fingerprint: str = ""


@dataclass
class CutLogEntry:
    """A box or support decision with its contemporaneous threshold and evidence.

    Verified -inf is an infeasibility proof, independent of any threshold.
    In that case -inf with no incumbent witness denotes no incumbent yet.
    """

    cut_id: str
    model_version: str
    box_id: str
    support: Support
    units: str
    upper_bound: float
    incumbent_value: float
    incumbent_witness_id: str | None
    rounding_enclosure: tuple[float, float] | None
    relaxation_residual: float | None
    status: CertStatus
    proof_method: str
    shadow_only: bool
    children: tuple[str, ...]
    timestamp_cpu_sec: float
    notes: str = ""
    scope_fingerprint: str = ""
    proof_refs: tuple[str, ...] = ()


@dataclass
class BudgetLedger:
    """Disjoint CPU charges. An indivisible call's late tail is reported separately."""

    cpu_deadline_sec: float
    relaxation_sec: float = 0.0
    eval_base_sec: float = 0.0
    cert_sec: float = 0.0
    proof_sec: float = 0.0
    eval_lift_sec: float = 0.0
    opt_overhead_sec: float = 0.0
    total_wall_sec: float = 0.0
    n_evals: int = 0
    n_base_evals: int = 0
    n_lift_evals: int = 0
    n_failures: int = 0
    n_unknowns: int = 0
    n_cuts: int = 0
    n_shadow_cuts: int = 0
    n_cuts_before_first_feasible: int = 0
    n_resource_rows: int = 0
    n_false_cut_flags: int = 0
    overrun_cpu_sec: float = 0.0
    n_rejected_foreign_rows: int = 0
    n_support_cuts: int = 0

    @property
    def total_cpu_sec(self) -> float:
        return fsum((self.relaxation_sec, self.eval_base_sec, self.cert_sec,
                     self.proof_sec, self.eval_lift_sec, self.opt_overhead_sec))


@dataclass
class Candidate:
    box_id: str
    support: Support
    x: tuple[float, ...]
    z: dict[str, float]

    @property
    def is_null(self) -> bool:
        return not self.support


def _exact_incumbent(value: object) -> Fraction:
    """Reject nonnumeric inputs before _exact can interpret them as rationals."""
    message = "a frozen witness requires a finite real value"
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
        raise ValueError(message)
    try:
        return _exact(value)
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc


def _pruning_threshold(exact: Fraction) -> float:
    threshold = _down(exact)
    if not isfinite(threshold):
        raise ValueError("a frozen witness requires a finite pruning threshold")
    return threshold


@dataclass(frozen=True)
class FrozenIncumbentWitness:
    """Keep the exact claim for certification and round down the public threshold."""

    value: float
    witness_id: str
    candidate: Candidate
    scope_fingerprint: str
    _exact_value: Fraction = field(init=False, repr=False)

    def __post_init__(self) -> None:
        exact = _exact_incumbent(self.value)
        object.__setattr__(self, "_exact_value", exact)
        object.__setattr__(self, "value", _pruning_threshold(exact))


@dataclass
class EvalResult:
    candidate_id: str
    objective: float
    gross_f: float
    lift_cost: float
    h_ok: bool
    g_ok: bool
    status: CertStatus
    violation_cert: ViolationCert | None = None
    wall_sec: float = 0.0
    cpu_sec: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.feasible and not isfinite(self.objective):
            raise ValueError("a feasible objective must be finite")

    @property
    def feasible(self) -> bool:
        return self.h_ok and self.g_ok and self.status in (
            CertStatus.VERIFIED, CertStatus.NUMERICAL
        )


@dataclass
class RefinementResult:
    """One local search endpoint, its best feasible point and any observations.

    The endpoint evaluation may already carry a violation certificate. Exhaustion
    ends restarts on this support and carries no proof of infeasibility.
    Optional CPU offsets measure observation completion since the call began.
    """

    candidate: Candidate
    eval_result: EvalResult
    best_feasible_candidate: Candidate | None = None
    best_feasible_eval: EvalResult | None = None
    observations: tuple[tuple[Candidate, EvalResult], ...] = ()
    failure_signature: tuple[Any, ...] | None = None
    active_constraints: tuple[str, ...] = ()
    derivative_cache: dict[str, Any] = field(default_factory=dict)
    cpu_sec: float = 0.0
    exhausted: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    observation_cpu_offsets: tuple[float, ...] = ()


@dataclass
class BoxSpec:
    """List every legal support, including () if the null design is legal."""

    box_id: str
    class_id: str
    initial_upper_bound: float
    upper_bound_status: CertStatus
    supports: tuple[Support, ...]
    null_feasible_possible: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    scope_fingerprint: str = ""


@dataclass(frozen=True)
class BoxBound:
    """Verified -inf certifies an empty feasible set."""

    upper_bound: float
    status: CertStatus
    proof_method: str = "box relaxation"
    rounding_enclosure: tuple[float, float] | None = None
    relaxation_residual: float | None = None
    notes: str = ""


@dataclass
class ArmRunResult:
    """Observed scores and proof bounds may come from different designs.

    best_verified_value is the strongest certified lower bound. The returned
    value and candidate describe the highest-scoring feasible evaluation.
    """

    arm: str
    instance_id: str
    seed: int
    best_verified_value: float | None
    best_verified_witness_id: str | None
    best_numerical_value: float | None
    best_numerical_candidate: Candidate | None
    returned_value: float
    feasible: bool
    ledger: BudgetLedger
    cuts: list[CutLogEntry] = field(default_factory=list)
    resource_rows: list[ResourceCutRow] = field(default_factory=list)
    pruned_box_ids: list[str] = field(default_factory=list)
    counterfactual_pruned_box_ids: list[str] = field(default_factory=list)
    first_feasible_cpu_sec: float | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    best_verified_candidate: Candidate | None = None
    returned_candidate: Candidate | None = None
    support_cuts: list[CutLogEntry] = field(default_factory=list)


@dataclass
class DelegateEvent:
    """Completed delegate work with incremental charges and cuts timed since delegation.

    For scoped boxes, standalone exclusions need a box scope unless a verified
    row in this event covers them. A witness always carries its own scope.
    """

    proof_sec: float = 0.0
    cert_sec: float = 0.0
    relaxation_sec: float = 0.0
    resource_rows: tuple[ResourceCutRow, ...] = ()
    excluded_supports: dict[str, tuple[Support, ...]] = field(default_factory=dict)
    witness_candidate: Candidate | None = None
    witness_id: str | None = None
    witness_verified_value: float | None = None
    box_cuts: tuple[CutLogEntry, ...] = ()
    support_cuts: tuple[CutLogEntry, ...] = ()
    box_scopes: dict[str, str] = field(default_factory=dict)
    witness_scope_fingerprint: str = ""


class ArenaAdapter(Protocol):
    """One immutable instance. A fresh sampler stream is supplied to each arm.

    A rival may return its complete run with measured ledger, or yield evaluated
    candidates and proof events as they finish for the runner to score and bill.
    The deadline argument is the remaining CPU time in seconds. Atomic trace
    entries use CPU time since delegation and should include the candidate for replay.
    """

    arena_id: str
    model_version: str
    units: str
    no_solution_floor: float

    def get_boxes(self) -> Sequence[BoxSpec]: ...

    def compute_box_bound(
        self, box: BoxSpec, resource_rows: Sequence[ResourceCutRow], rng: Generator
    ) -> BoxBound | tuple[float, CertStatus]: ...

    def sample_candidate(
        self, box: BoxSpec, support: Support, rng: Generator,
        ranking_hint: dict[str, float] | None = None,
    ) -> Candidate | None:
        """Return None only for an exhausted finite support."""
        ...

    def evaluate(self, candidate: Candidate, extract_cert: bool = True) -> EvalResult:
        """Extract routing information only when requested.

        A certificate may include already available rows. Use the deferred
        ResourceProofAdapter hook for expensive proofs so ablations skip them.
        Report only incremental CPU in cert_sec and row.proof_sec.
        """
        ...

    def run_feasible_first(
        self, deadline_sec: float, rng: Generator
    ) -> ArmRunResult | Iterable[tuple[Candidate, EvalResult] | DelegateEvent]: ...

    def run_domain_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float]
    ) -> ArmRunResult | Iterable[tuple[Candidate, EvalResult] | DelegateEvent]: ...


@runtime_checkable
class RefinementAdapter(Protocol):
    """Shared local search with optional extraction via ViolationCertAdapter.

    With start=None, draw a fresh start from the supplied restart stream.
    Return None for an interrupted visit. Set exhausted=True to end restarts.
    """

    def refine(
        self, box: BoxSpec, support: Support, start: Candidate | None, deadline_sec: float,
        active_constraints: Sequence[str] = (), rng: Generator | None = None,
        ranking_hint: dict[str, float] | None = None, extract_cert: bool = False,
    ) -> RefinementResult | None: ...


@runtime_checkable
class ViolationCertAdapter(Protocol):
    """Optional endpoint extraction for refiners that can reuse derivatives."""

    def extract_violation_cert(
        self, candidate: Candidate, ev: EvalResult, derivative_cache: dict[str, Any] | None = None,
    ) -> ViolationCert | None: ...


@runtime_checkable
class SupportBoundAdapter(Protocol):
    """Optional objective envelope for a single support in the given box."""

    def support_bound(
        self, box: BoxSpec, support: Support, resource_rows: Sequence[ResourceCutRow],
    ) -> BoxBound | tuple[float, CertStatus] | None: ...


@runtime_checkable
class WarmStartAdapter(Protocol):
    """Supply the same initial candidate for every full-space arm.

    Before search or delegation, run_arm() evaluates and bills the candidate
    once per arm. Only B1_null_only skips a non-null candidate. Delegates must
    never re-inject an uncharged copy.
    """

    def warm_start_candidate(self) -> Candidate | None: ...


@runtime_checkable
class StaticRivalAdapter(Protocol):
    """Optional static rival using failure-independent preprocessing."""

    def run_static_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float],
    ) -> ArmRunResult | Iterable[tuple[Candidate, EvalResult] | DelegateEvent]: ...


@runtime_checkable
class RoutedStaticRivalAdapter(Protocol):
    """Static preprocessing with live violation scores for ordering survivors."""

    def run_static_routed_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float],
    ) -> ArmRunResult | Iterable[tuple[Candidate, EvalResult] | DelegateEvent]: ...


class WitnessCertifierAdapter(Protocol):
    """Optional certification of a feasible numerical observation."""

    def certify_witness(
        self, candidate: Candidate, ev: EvalResult,
    ) -> tuple[CertStatus, float | None, float]:
        """Return status, verified objective lower bound and incremental CPU seconds."""
        ...


class ResourceProofAdapter(ArenaAdapter, Protocol):
    """Optional deferred proof step, skipped entirely for routing-only arms."""

    def prove_resource_rows(
        self, candidate: Candidate, cert: ViolationCert
    ) -> Sequence[ResourceCutRow]: ...


class OracleArenaAdapter(ArenaAdapter, Protocol):
    """Optional independent finite-grid audit interface, never used during search."""

    def oracle_best_for_box(self, box: BoxSpec) -> float: ...
