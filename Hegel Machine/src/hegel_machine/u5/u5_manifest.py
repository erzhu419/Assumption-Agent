"""Frozen authoritative implementation manifest for Hegel Machine U5 (`U5_FROZEN_SPEC_v2` + R2 amendments).

Zero unresolved "or" choices: every primary likelihood constant, coding grid, Laplace fallback rule,
grammar fragment limit, resource ceiling, probe specification, interval convention, and Boolean gate
threshold is declared in ONE immutable manifest and hashed for G0 verification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any

# =====================================================================
# 1. Primary 2x2 Factorial & Secondary Arm Manifest (Reconciled P0-08)
# =====================================================================
U5_PRIMARY_ARMS: tuple[str, ...] = (
    "U5_Tree_WithPrior",
    "U5_Tree_NoPrior",
    "AdaptiveFlat_WithPrior",
    "AdaptiveFlat_NoPrior",
)
U5_SECONDARY_ARMS: tuple[str, ...] = (
    "RigidTopDown_Tree",
    "Sealed_U4_L2",
)
U5_STRESS_REGIMES: tuple[str, ...] = (
    "P1_ValidAbstractPrior",
    "P2_OutdatedPartialPrior",
    "P3_AdversarialGarbagePrior",
    "P4_PairedContamination",
)

# =====================================================================
# 2. Frozen Likelihood, Quantization & Empirical-Bayes Config (R2-P0-01, R2-P1-01, R2-P1-02)
# =====================================================================
PRIMARY_LIKELIHOOD_KIND: str = "huber_bin_cdf"  # Single frozen primary likelihood (zero "or"!)
HUBER_DELTA: float = 1.345
NOISE_SCALE_TO_TOL_RATIO: float = 0.20  # s_o = 0.20 * tol_o (exact U4 public scale)
DATA_BIN_WIDTH: float = 1e-4            # Fixed measurement precision Delta_y
DATA_BIN_CONVENTION: str = "fixed_floor_partition"

PARAM_GRID_STEP: float = 1e-3           # Quantization step Delta_theta for active params
GUARD_GRID_STEP: float = 1e-2           # Quantization step Delta_g for scope guard thresholds
PARAM_DEFAULT_BOX: tuple[float, float] = (-20.0, 20.0)

BASELINE_PRIOR_SIGMA0: float = 5.0      # Common proper baseline prior p_0(theta) = N(0, sigma0^2 I)
RHO_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
RHO_GRID_CODE_BITS: int = 3             # 3 actual prefix bits for 6 rho choices (2 unused codewords)

# Exact Laplace mode validity thresholds (R2-P1-02)
LAPLACE_MIN_EIGENVALUE: float = 1e-6
LAPLACE_MAX_COND: float = 1e8
LAPLACE_BOUNDARY_MARGIN: float = 1e-3   # Distance inside box bounds required for interior Laplace mode
LAPLACE_INVALID_FALLBACK_RHO: float = 0.0

# Regional coherence screening heuristic (R2-P1-06 / P1-06 — deliberately conservative, frozen!)
REGIONAL_MIN_POINTS: int = 4
REGIONAL_MEDIAN_TOL_MULT: float = 2.5

# =====================================================================
# 3. Grammar Proposal-Fragment Limits (R2-P1-04)
# =====================================================================
# Bounds apply to each NEW proposal fragment; complete expanded model & total fitted DoF are always
# charged in the prefix codec and recorded in execution ledgers.
GRAMMAR_PRIMITIVES_UNARY: tuple[str, ...] = ("neg", "square", "pos_part", "sin", "exp", "tanh")
GRAMMAR_PRIMITIVES_BINARY: tuple[str, ...] = ("add", "mul", "pdiv")
GRAMMAR_MAX_FRAGMENT_DEPTH: int = 4
GRAMMAR_MAX_FRAGMENT_TERMS: int = 5
GRAMMAR_MAX_NEW_PARAMS: int = 6
GRAMMAR_MAX_EXPANDED_PARAMS: int = 12   # Allows base mechanism (<=6) + local exception/gauge
GRAMMAR_QUANTILE_THRESHOLDS: tuple[float, ...] = (0.25, 0.50, 0.75)

# =====================================================================
# 4. Hard Resource Ceilings & Active Query Caps (R2-P1-05)
# =====================================================================
@dataclass(frozen=True)
class U5BudgetConfig:
    max_solves_per_event: int = 48        # Includes refits, rho-grid solves, multi-start restarts
    max_refits_per_event: int = 24        # Strict subset of solve_count (refit_count <= solve_count)
    max_candidate_evals_per_event: int = 96
    max_verifies_per_event: int = 64      # Explicit hard verification cap
    max_nfev_per_solve: int = 250
    max_active_queries_per_lineage: int = 6
    max_points_per_query_call: int = 4
    max_active_query_rows_per_lineage: int = 24  # 6 * 4 = 24 bounded info budget
    assessment_holdout_frac: float = 0.25        # Internal assessment split on batches with n >= 16
    assessment_min_batch_rows: int = 16
    exhaustion_fallback: str = "keep_best_valid_incumbent_or_abstain"

DEFAULT_U5_BUDGET = U5BudgetConfig()

# =====================================================================
# 5. Disjoint Seeds, 12-Event Stream & Probe Definitions (R2-P1-05)
# =====================================================================
U5_SUITE_SEEDS: dict[str, dict[str, int]] = {
    "dev": {"base_seed": 20610000, "stride": 1009, "n_lineages": 16},
    "confirmation": {"base_seed": 20650000, "stride": 1009, "n_lineages": 32},
}
# Sealed U4 & legacy seed ranges verified disjoint at G0:
SEALED_U4_SEED_BOUNDS: tuple[tuple[str, int, int], ...] = (
    ("m11_suites", 2000, 6_000_000),
    ("u1_u3_legacy", 20270000, 20319999),
    ("u4_sealed_all", 20400000, 20500000),
)

# Randomized latent generator ranges (zero fixed magic constants!)
U5_GENERATOR_RANGES: dict[str, tuple[float, float]] = {
    "u_c": (1.15, 2.75),
    "z_cut": (-0.20, 0.55),
    "decay": (0.12, 0.65),
    "omega": (1.10, 3.40),
    "a": (1.60, 3.10),
    "b": (0.65, 1.85),
    "gamma_a": (0.25, 0.75),
    "gamma_b": (0.30, 0.85),
    "m_a": (0.30, 0.85),
    "m_b": (0.25, 0.75),
    "delta_exc": (0.45, 1.10),
}

# Frozen probe definitions (R2-P1-05):
PROBE_POINTS_PER_DOMAIN: int = 32       # Clean latent targets (zero noise) on fixed Sobol/stratified grid
PUBLIC_TOLERANCE_BASE: float = 0.12     # Public domain accuracy tolerance tau_o
EVENT12_RETURN_ROWS_PER_DOMAIN: int = 12
CONTAMINATION_FRAC_P4: float = 0.12
CONTAMINATION_SIGMA_MULT_RANGE: tuple[float, float] = (4.0, 9.0)  # Multiples of public tau_o
CERTIFIED_CLOSURE_MIN_BASE: int = 4     # n_target >= max(k_free + 2, 4)

# =====================================================================
# 6. Frozen Statistical & Boolean Gate Manifest (R2-P1-06)
# =====================================================================
PRIMARY_EVAL_MODE: str = "mode_b_online_search"  # Mode B determines G1-G4; Mode A is diagnostic only
INTERVAL_CONVENTION: str = "two_sided_95_paired_t_lcb"  # LCB = mean(d) - t_{0.975, n-1} * sd(d)/sqrt(n)
BOOTSTRAP_RESAMPLES_DIAGNOSTIC: int = 10_000

G1_EFFECT_FLOOR: float = 0.02           # Both Delta_prior and Delta_arch point estimates >= +0.02
G2_MIN_FALSE_WORMHOLE_REVOCATION_RATE: float = 0.90  # Empirical sample rate >= 90% (+ Clopper-Pearson LCB reported)
G2_MAX_VALID_PRIOR_DESTRUCTION_RATE: float = 0.05    # Empirical sample rate <= 5%
G2_MAX_SIBLING_B_NONINTERFERENCE_VIOLATIONS: int = 0
G3_NONINFERIORITY_MARGIN: float = -0.01 # LCB_95%(Delta_cum) > -0.01 over all 12 events
G3_MAX_AGGREGATE_RESOURCE_RATIO: float = 1.15  # sum(C_Tree,Prior) <= 1.15 * sum(C_Tree,NoPrior) for solves & evals
HOLM_ALPHA: float = 0.05

# =====================================================================
# 7. Shared Resource Ledger & Prior IR Typed Contracts
# =====================================================================
@dataclass
class U5ResourceLedger:
    """Unified resource accounting shared identically by Tree and Flat arms (R2-P1-05)."""
    solve_count: int = 0
    refit_count: int = 0          # Strict subset of solve_count
    candidate_eval_count: int = 0
    optimizer_nfev_total: int = 0
    verify_count: int = 0
    retrieval_count: int = 0
    active_query_calls: int = 0
    active_query_rows: int = 0
    no_external_proposal_events: int = 0
    no_symbolic_search_events: int = 0
    no_numerical_refit_events: int = 0
    no_active_query_events: int = 0
    cpu_ms: float = 0.0
    auxiliary_eval_count: int = 0   # Model evaluations outside optimize/candidate caps
    wall_ms_total: float = 0.0      # Complete top-level event elapsed time

    def record_solve(self, *, nfev: int, is_refit: bool = False, cpu_ms: float = 0.0) -> None:
        self.solve_count += 1
        if is_refit:
            self.refit_count += 1
        self.optimizer_nfev_total += int(max(0, nfev))
        self.cpu_ms += float(max(0.0, cpu_ms))

    def assert_invariants(self, budget: U5BudgetConfig = DEFAULT_U5_BUDGET, *, per_event: bool = False) -> None:
        if self.refit_count > self.solve_count:
            raise AssertionError(f"refit_count ({self.refit_count}) > solve_count ({self.solve_count})")
        if per_event:
            if self.solve_count > budget.max_solves_per_event:
                raise AssertionError(f"solve_count {self.solve_count} > {budget.max_solves_per_event}")
            if self.refit_count > budget.max_refits_per_event:
                raise AssertionError(f"refit_count {self.refit_count} > {budget.max_refits_per_event}")
            if self.candidate_eval_count > budget.max_candidate_evals_per_event:
                raise AssertionError(f"eval_count {self.candidate_eval_count} > {budget.max_candidate_evals_per_event}")
            if self.verify_count > budget.max_verifies_per_event:
                raise AssertionError(f"verify_count {self.verify_count} > {budget.max_verifies_per_event}")
        if self.active_query_calls > budget.max_active_queries_per_lineage:
            raise AssertionError(f"active_query_calls {self.active_query_calls} > {budget.max_active_queries_per_lineage}")
        if self.active_query_rows > budget.max_active_query_rows_per_lineage:
            raise AssertionError(f"active_query_rows {self.active_query_rows} > {budget.max_active_query_rows_per_lineage}")

    def merge_from(self, other: "U5ResourceLedger") -> None:
        self.solve_count += other.solve_count
        self.refit_count += other.refit_count
        self.candidate_eval_count += other.candidate_eval_count
        self.optimizer_nfev_total += other.optimizer_nfev_total
        self.verify_count += other.verify_count
        self.retrieval_count += other.retrieval_count
        self.active_query_calls += other.active_query_calls
        self.active_query_rows += other.active_query_rows
        self.no_external_proposal_events += other.no_external_proposal_events
        self.no_symbolic_search_events += other.no_symbolic_search_events
        self.no_numerical_refit_events += other.no_numerical_refit_events
        self.no_active_query_events += other.no_active_query_events
        self.cpu_ms += other.cpu_ms
        self.auxiliary_eval_count += other.auxiliary_eval_count
        self.wall_ms_total += other.wall_ms_total

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PriorTemplateIR:
    """Executable, unparameterized external prior template shared identically by Tree and Flat."""
    template_id: str
    version: int
    input_roles: tuple[str, ...]
    body_ast: tuple[Any, ...]        # Canonical prefix-codec AST tuple
    expression: str                  # Canonical executable expression over input_roles & parameter_names
    parameter_names: tuple[str, ...]
    parameter_bounds: dict[str, tuple[float, float]]
    limiting_parent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PriorRelationIR:
    """Candidate structural analogy / wormhole hint shared identically by Tree and Flat."""
    relation_id: str
    source_template_id: str
    target_template_id: str | None
    target_domain_hint: str | None   # Neutral domain ID (never private family label!)
    morphism_kind: str               # e.g. 'affine_gauge', 'limiting_reduction', 'candidate_analogy'
    role_permutation: tuple[int, ...] = (0, 1)


@dataclass(frozen=True)
class PriorHeritagePackage:
    """Complete frozen external prior library I handed identically to U5_Tree_WithPrior and AdaptiveFlat_WithPrior."""
    package_id: str
    regime: str
    templates: tuple[PriorTemplateIR, ...]
    relations: tuple[PriorRelationIR, ...]

    def canonical_digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_dict() -> dict[str, Any]:
    return {
        "primary_arms": list(U5_PRIMARY_ARMS),
        "secondary_arms": list(U5_SECONDARY_ARMS),
        "stress_regimes": list(U5_STRESS_REGIMES),
        "primary_likelihood_kind": PRIMARY_LIKELIHOOD_KIND,
        "huber_delta": HUBER_DELTA,
        "noise_scale_to_tol_ratio": NOISE_SCALE_TO_TOL_RATIO,
        "data_bin_width": DATA_BIN_WIDTH,
        "data_bin_convention": DATA_BIN_CONVENTION,
        "param_grid_step": PARAM_GRID_STEP,
        "guard_grid_step": GUARD_GRID_STEP,
        "baseline_prior_sigma0": BASELINE_PRIOR_SIGMA0,
        "rho_grid": list(RHO_GRID),
        "rho_grid_code_bits": RHO_GRID_CODE_BITS,
        "laplace_min_eigenvalue": LAPLACE_MIN_EIGENVALUE,
        "laplace_max_cond": LAPLACE_MAX_COND,
        "laplace_boundary_margin": LAPLACE_BOUNDARY_MARGIN,
        "laplace_invalid_fallback_rho": LAPLACE_INVALID_FALLBACK_RHO,
        "regional_min_points": REGIONAL_MIN_POINTS,
        "regional_median_tol_mult": REGIONAL_MEDIAN_TOL_MULT,
        "grammar_max_fragment_depth": GRAMMAR_MAX_FRAGMENT_DEPTH,
        "grammar_max_fragment_terms": GRAMMAR_MAX_FRAGMENT_TERMS,
        "grammar_max_new_params": GRAMMAR_MAX_NEW_PARAMS,
        "grammar_max_expanded_params": GRAMMAR_MAX_EXPANDED_PARAMS,
        "budget": asdict(DEFAULT_U5_BUDGET),
        "suite_seeds": U5_SUITE_SEEDS,
        "generator_ranges": U5_GENERATOR_RANGES,
        "probe_points_per_domain": PROBE_POINTS_PER_DOMAIN,
        "public_tolerance_base": PUBLIC_TOLERANCE_BASE,
        "event12_return_rows_per_domain": EVENT12_RETURN_ROWS_PER_DOMAIN,
        "contamination_frac_p4": CONTAMINATION_FRAC_P4,
        "primary_eval_mode": PRIMARY_EVAL_MODE,
        "interval_convention": INTERVAL_CONVENTION,
        "gates": {
            "g1_effect_floor": G1_EFFECT_FLOOR,
            "g2_min_false_wormhole_revocation_rate": G2_MIN_FALSE_WORMHOLE_REVOCATION_RATE,
            "g2_max_valid_prior_destruction_rate": G2_MAX_VALID_PRIOR_DESTRUCTION_RATE,
            "g2_max_sibling_b_noninterference_violations": G2_MAX_SIBLING_B_NONINTERFERENCE_VIOLATIONS,
            "g3_noninferiority_margin": G3_NONINFERIORITY_MARGIN,
            "g3_max_aggregate_resource_ratio": G3_MAX_AGGREGATE_RESOURCE_RATIO,
            "holm_alpha": HOLM_ALPHA,
        },
    }


def manifest_sha256() -> str:
    payload = json.dumps(manifest_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
