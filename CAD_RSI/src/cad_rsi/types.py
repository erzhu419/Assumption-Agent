"""Immutable shared types and strict accounting contracts for CAD-RSI Kill-Gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class BudgetExceededError(RuntimeError):
    """Raised immediately if any arm attempts to exceed its allocated budget."""


class ProvenanceViolationError(RuntimeError):
    """Raised immediately if non-empirical (theory-simulated) data enters empirical updates."""


class DataProvenance(str, Enum):
    REAL_OBSERVATION = "real_observation"
    LITERATURE_EVIDENCE = "literature_evidence"
    THEORY_SIMULATION = "theory_simulation"
    DEDUCTIVE_PREDICTION = "deductive_prediction"


class ValidityState(str, Enum):
    APPLICABLE = "applicable"
    INAPPLICABLE = "inapplicable"
    UNKNOWN = "unknown"


class PriorQuality(str, Enum):
    CORRECT_IN_SCOPE = "correct_in_scope"
    CORRECT_OUT_OF_SCOPE = "correct_out_of_scope"
    WRONG_PLAUSIBLE = "wrong_plausible"
    OUTDATED = "outdated"
    INCOMPLETE = "incomplete"


class RevisionOperator(str, Enum):
    SCOPE_RESTRICTION = "scope_restriction"
    LATENT_VAR_INTRO = "latent_var_intro"
    MECHANISM_REPLACEMENT = "mechanism_replacement"
    SYMMETRY_BREAKING = "symmetry_breaking"
    STRUCTURAL_COMPOSITION = "structural_composition"
    CROSS_DOMAIN_MAPPING = "cross_domain_mapping"
    APPROXIMATION_ELEVATION = "approximation_elevation"
    AUX_CONSTRAINT_REMOVAL = "aux_constraint_removal"


class DiagnosisCause(str, Enum):
    IMPLEMENTATION_ERROR = "implementation_error"
    ROLE_MAPPING_ERROR = "role_mapping_error"
    MEASUREMENT_BIAS = "measurement_bias"
    SCOPE_EXCEEDED = "scope_exceeded"
    TRUE_REFUTATION = "true_refutation"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ArmName(str, Enum):
    A_PURE_DATA = "A_pure_data"
    B_FORMULA_RAG = "B_formula_rag"
    C_STATIC_CONSTRAINTS = "C_static_constraints"
    D_EXPERT_GRAMMAR = "D_expert_grammar"
    E_EXPERT_TRAJECTORY = "E_expert_trajectory"
    F_FULL_BIDIRECTIONAL = "F_full_bidirectional"
    F_MINUS_TRAJECTORY = "F_minus_trajectory"
    A_FAIR_COVERAGE = "A_fair_coverage"


class GateMode(str, Enum):
    STANDARD = "standard"
    GATE_A_FORMULA_STRIPPED = "gate_a_formula_stripped"
    GATE_B_COUNTERFACTUAL_HISTORY = "gate_b_counterfactual_history"
    GATE_C_UNSEEN_COMPOSITION = "gate_c_unseen_composition"


@dataclass(frozen=True)
class ScopeRegion:
    """Explicit subdomain Omega_j inside a microworld's state/input space."""

    scope_id: str
    world_id: str
    description: str
    feature_names: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    exp_cost: float = 1.0
    is_safe: bool = True


@dataclass(frozen=True)
class InfoQualitySpec:
    """Orthogonal 3D information-quality parameterization (q_fid, q_sel, q_id)."""

    condition_id: str  # e.g., "HH", "HL", "LH", "LL"
    q_fid: float  # Measurement fidelity in [0, 1]
    q_sel: float  # Selection/optimality purity in [0, 1]
    q_id: float  # Structural identifiability / coverage in [0, 1]
    noise_std: float
    outlier_rate: float
    measurement_bias: float
    expert_fraction: float
    covered_scope_indices: tuple[int, ...]


@dataclass(frozen=True)
class ObservationPoint:
    """Single empirical or simulated datum with mandatory provenance tag."""

    x: tuple[float, ...]
    y: float
    scope_id: str
    provenance: DataProvenance
    is_outlier: bool = False
    cost: float = 1.0
    source_tag: str = "init"


def assert_real_provenance(points: list[ObservationPoint] | tuple[ObservationPoint, ...]) -> None:
    """Fail-closed guard preventing theory-simulated data from entering real evidence."""
    for pt in points:
        if pt.provenance != DataProvenance.REAL_OBSERVATION:
            raise ProvenanceViolationError(
                f"Illegal non-empirical datum (provenance={pt.provenance.value}, "
                f"source={pt.source_tag}) passed into empirical update."
            )


@dataclass(frozen=True)
class MechanismSpec:
    """Executable symbolic/mechanistic template composed of typed primitives."""

    mech_id: str
    world_id: str
    primitives: tuple[str, ...]
    param_names: tuple[str, ...]
    param_bounds: tuple[tuple[float, float], ...]
    abstract_roles: tuple[str, ...]
    is_composite_unseen: bool = False
    description: str = ""


@dataclass(frozen=True)
class FittedHypothesis:
    """A fitted candidate hypothesis (possibly piecewise across scope partitions)."""

    mech_id: str
    primitives: tuple[str, ...]
    params: tuple[float, ...]
    scope_mechanisms: dict[str, str]  # scope_id -> mech_id (supports Aufhebung split!)
    scope_params: dict[str, tuple[float, ...]]  # scope_id -> fitted params
    train_mse: float
    bic_score: float
    origin: str  # "data", "rag", "grammar", "trajectory", "b0_explore", "aufhebung"
    parent_id: str | None = None
    revision_op: RevisionOperator | None = None
    is_elevated: bool = False
    is_scope_wise: bool = False


@dataclass(frozen=True)
class PriorContract:
    """Learner-facing external human scientific prior (ZERO oracle truth fields!)."""

    prior_id: str
    world_id: str
    base_mech_id: str
    target_primitives: tuple[str, ...]
    claimed_scopes: tuple[str, ...]
    constraint_kind: str  # "conservation", "monotonicity", "linear_limit", "asymptotic", "sign_bound", "formula_lock"
    tolerance: float
    is_hard_axiom: bool
    formula_name: str  # Stripped to "" in Gate A!
    formula_text: str  # Stripped to "" in Gate A!
    abstract_signature: dict[str, Any] = field(default_factory=dict)
    # Deprecated legacy fields kept strictly neutral on learner-facing instances
    # so learners can NEVER peek at ground-truth validity or injected corruption.
    quality: PriorQuality | None = None
    true_valid_scopes: tuple[str, ...] = ()
    mapping_corrupted: bool = False


@dataclass(frozen=True)
class PriorGroundTruth:
    """Evaluator-only ground truth for a PriorContract (NEVER passed to learners!)."""

    prior_id: str
    world_id: str
    quality: PriorQuality
    true_valid_scopes: tuple[str, ...]
    mapping_corrupted: bool = False
    feature_permutation: tuple[int, ...] = ()


@dataclass(frozen=True)
class ExpertGrammar:
    """Layer 1 Expert Asset: inverse structural grammar over scientific primitives."""

    world_id: str
    primitive_weights: dict[str, float]
    pair_cooccurrence: dict[tuple[str, str], float]
    role_templates: tuple[dict[str, Any], ...]
    stripped_of_formulas: bool = False


@dataclass(frozen=True)
class HistoryTransition:
    """Layer 2 Expert Asset: a single scientific-history dialectical revision step."""

    traj_id: str
    world_id: str
    from_primitives: tuple[str, ...]
    anomaly_signature: str  # e.g., "high_scope_residual", "sign_flip", "nonlinear_growth", "saturation_mismatch"
    scope_pattern: str  # e.g., "boundary_only", "global", "low_regime_only"
    operator: RevisionOperator
    added_primitives: tuple[str, ...]
    removed_primitives: tuple[str, ...] = ()
    is_counterfactual: bool = False
    is_survivorship_biased: bool = False


@dataclass
class BudgetLedger:
    """Strict equal-budget ledger shared identically across all 7 arms.

    CRITICAL FAIRNESS RULE:
    B0 reserved budget is carved *out of* max_obs_budget / max_candidate_evals,
    NEVER added on top of total budget!
    """

    max_obs_budget: int
    max_candidate_evals: int
    max_verification_calls: int
    b0_reserved_obs: int = 0
    b0_reserved_evals: int = 0
    used_obs: int = 0
    used_evals: int = 0
    used_verifications: int = 0
    b0_used_obs: int = 0
    b0_used_evals: int = 0
    total_exp_cost: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.b0_reserved_obs > self.max_obs_budget:
            raise ValueError("b0_reserved_obs cannot exceed max_obs_budget")
        if self.b0_reserved_evals > self.max_candidate_evals:
            raise ValueError("b0_reserved_evals cannot exceed max_candidate_evals")

    @property
    def main_obs_cap(self) -> int:
        return self.max_obs_budget - self.b0_reserved_obs

    @property
    def main_eval_cap(self) -> int:
        return self.max_candidate_evals - self.b0_reserved_evals

    @property
    def main_used_obs(self) -> int:
        return self.used_obs - self.b0_used_obs

    @property
    def main_used_evals(self) -> int:
        return self.used_evals - self.b0_used_evals

    def remaining_obs(self, branch: str = "main") -> int:
        if branch == "b0":
            return max(0, self.b0_reserved_obs - self.b0_used_obs)
        return max(0, self.main_obs_cap - self.main_used_obs)

    def remaining_evals(self, branch: str = "main") -> int:
        if branch == "b0":
            return max(0, self.b0_reserved_evals - self.b0_used_evals)
        return max(0, self.main_eval_cap - self.main_used_evals)

    def remaining_verifications(self) -> int:
        return max(0, self.max_verification_calls - self.used_verifications)

    def charge_obs(self, count: int = 1, cost: float = 1.0, branch: str = "main", note: str = "") -> None:
        if count < 0:
            raise ValueError("count must be non-negative")
        if branch == "b0":
            if self.b0_used_obs + count > self.b0_reserved_obs:
                raise BudgetExceededError(f"B0 obs budget exceeded: {self.b0_used_obs}+{count} > {self.b0_reserved_obs}")
            self.b0_used_obs += count
        else:
            if self.main_used_obs + count > self.main_obs_cap:
                raise BudgetExceededError(f"Main obs budget exceeded: {self.main_used_obs}+{count} > {self.main_obs_cap}")
        if self.used_obs + count > self.max_obs_budget:
            raise BudgetExceededError(f"Total obs budget exceeded: {self.used_obs}+{count} > {self.max_obs_budget}")
        self.used_obs += count
        self.total_exp_cost += float(cost)
        self.events.append({"kind": "obs", "branch": branch, "count": count, "cost": float(cost), "note": note})

    def charge_eval(self, count: int = 1, branch: str = "main", note: str = "") -> None:
        if count < 0:
            raise ValueError("count must be non-negative")
        if branch == "b0":
            if self.b0_used_evals + count > self.b0_reserved_evals:
                raise BudgetExceededError(f"B0 eval budget exceeded: {self.b0_used_evals}+{count} > {self.b0_reserved_evals}")
            self.b0_used_evals += count
        else:
            if self.main_used_evals + count > self.main_eval_cap:
                raise BudgetExceededError(f"Main eval budget exceeded: {self.main_used_evals}+{count} > {self.main_eval_cap}")
        if self.used_evals + count > self.max_candidate_evals:
            raise BudgetExceededError(f"Total eval budget exceeded: {self.used_evals}+{count} > {self.max_candidate_evals}")
        self.used_evals += count
        self.events.append({"kind": "eval", "branch": branch, "count": count, "note": note})

    def charge_verification(self, count: int = 1, note: str = "") -> None:
        if count < 0:
            raise ValueError("count must be non-negative")
        if self.used_verifications + count > self.max_verification_calls:
            raise BudgetExceededError(
                f"Verification budget exceeded: {self.used_verifications}+{count} > {self.max_verification_calls}"
            )
        self.used_verifications += count
        self.events.append({"kind": "verify", "count": count, "note": note})

    def to_summary(self) -> dict[str, Any]:
        return {
            "max_obs_budget": self.max_obs_budget,
            "max_candidate_evals": self.max_candidate_evals,
            "max_verification_calls": self.max_verification_calls,
            "b0_reserved_obs": self.b0_reserved_obs,
            "b0_reserved_evals": self.b0_reserved_evals,
            "used_obs": self.used_obs,
            "used_evals": self.used_evals,
            "used_verifications": self.used_verifications,
            "b0_used_obs": self.b0_used_obs,
            "b0_used_evals": self.b0_used_evals,
            "total_exp_cost": round(self.total_exp_cost, 6),
        }


@dataclass(frozen=True)
class AccountMetrics:
    """Four separate guarantee accounts + core Kill-Gate metrics."""

    # 1. Retention Account
    retention_good_theory: float  # 1.0 if true/epsilon-good mechanism retained in final candidate set
    # 2. Discovery Account
    discovery_validated: float  # 1.0 if final output passes held-out ground-truth accuracy threshold
    discovery_per_unit_cost: float  # discovery_validated / max(total_exp_cost, 1.0)
    # 3. Certification Account
    certification_false_accept_rate: float  # 1.0 if certified output actually fails ground truth
    # 4. Recovery Account
    recovery_under_bad_prior: float  # discovery_validated on bad/out-of-scope/outdated prior cases (NaN if in-scope)
    # Diagnostic & Dialectical Metrics
    prior_rejection_recall: float  # Fraction of truly invalid (prior, scope) pairs rejected
    prior_adoption_precision: float  # Fraction of retained (prior, scope) pairs that are truly valid
    scope_id_accuracy: float  # Fraction of scopes whose validity state matches ground truth
    historical_preservation: float  # Held-out accuracy preserved on originally valid Omega_in scopes
    active_info_gain_total: float  # Cumulative I((M, z); Y_x | D_t)
    active_info_gain_M: float  # Cumulative I(M; Y_x | D_t)
    active_info_gain_z: float  # Cumulative I(z; Y_x | D_t)
    heldout_mse_all: float
    heldout_mse_in_scope: float
    heldout_mse_out_scope: float
    counterfactual_adapted: float  # 1.0 if adapted away from textbook history on Gate B (NaN otherwise)
    provenance_violations: int = 0


@dataclass(frozen=True)
class RunResult:
    """Complete auditable record for one (seed, world, arm, gate, prior, condition) cell."""

    seed: int
    world_id: str
    arm: ArmName
    gate_mode: GateMode
    prior_quality: PriorQuality
    info_condition: str
    metrics: AccountMetrics
    budget: dict[str, Any]
    selected_hypothesis: dict[str, Any]
    final_z_posteriors: dict[str, dict[str, float]]
    scheduler_trace: list[dict[str, Any]]
    diagnosis_trace: list[dict[str, Any]]
    q_id_level: str = "full"
    is_certified: bool = False
    scope_query_counts: dict[str, int] = field(default_factory=dict)
