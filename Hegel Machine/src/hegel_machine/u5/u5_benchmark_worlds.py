"""Hegel Machine U5 12-Event Continual Benchmark Worlds, Frozen Prior Packages,
Active Query Oracle, Sealed Clean Probes, and Seed/Digest Disjointness Verifier.

Implements `U5_FROZEN_SPEC_v2` Section 4 + R2-P1-05:
- 12-event continual stream with balanced legal block permutations across lineages:
  (Event 2 vs 3) and (Events 7-8 vs 9-10).
- Zero fixed magic constants: all latent physics parameters randomized from
  `U5_GENERATOR_RANGES`, randomized rational vs tanh core, randomized neutral
  domain IDs (`d_01..d_08`) and covariate column permutations.
- 4 targeted stress regimes (`P1..P4`), with `P4_PairedContamination` paired 1-to-1
  with `P2_OutdatedPartialPrior` + 12% heavy-tail outliers (±[4*tol, 9*tol]) on
  abundant passive batches (>= 18 rows) and ZERO corruption flags exposed.
- Frozen clean latent probes (`PROBE_POINTS_PER_DOMAIN = 32` per domain) kept
  strictly sealed outside public observations.
- Event 12 delivers `EVENT12_RETURN_ROWS_PER_DOMAIN = 12` returning rows per
  returning domain (`A1` low-field and `B1`).
- `U5ActiveQueryOracle` enforces `<= 6 calls`, `<= 4 rows/call`, `<= 24 rows/lineage`.
- `verify_u5_seed_and_digest_disjointness()` programmatically checks against
  `u4_benchmark_worlds.py` and `SEALED_U4_SEED_BOUNDS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from hegel_machine.u5.u5_manifest import (
    CONTAMINATION_FRAC_P4,
    CONTAMINATION_SIGMA_MULT_RANGE,
    DEFAULT_U5_BUDGET,
    EVENT12_RETURN_ROWS_PER_DOMAIN,
    NOISE_SCALE_TO_TOL_RATIO,
    PARAM_DEFAULT_BOX,
    PROBE_POINTS_PER_DOMAIN,
    PUBLIC_TOLERANCE_BASE,
    PriorHeritagePackage,
    PriorRelationIR,
    PriorTemplateIR,
    SEALED_U4_SEED_BOUNDS,
    U5BudgetConfig,
    U5ResourceLedger,
    U5_GENERATOR_RANGES,
    U5_STRESS_REGIMES,
    U5_SUITE_SEEDS,
)

U5_FORBIDDEN_CANARY_STRINGS: tuple[str, ...] = (
    "family_a",
    "family_b",
    "fam_a",
    "fam_b",
    "a1_source",
    "a2_sibling",
    "a_exc",
    "a_lim",
    "good_prior",
    "bad_prior",
    "decoy",
    "local_exception",
    "false_analogy",
    "outlier_mask",
    "is_corrupted",
    "contamination_flag",
    "private_truth",
    "ground_truth",
    "sealed_probe",
)

# Canonical internal slot names (STRICTLY private; mapped to permuted neutral d_01..d_08 publicly)
_PRIVATE_SLOTS: tuple[str, ...] = (
    "A1",
    "A2",
    "B1",
    "A_exc",
    "A3",
    "N1",
    "D1",
    "A_lim",
)


def compute_bounded_utility(rmse: float, tol: float = PUBLIC_TOLERANCE_BASE) -> float:
    """Frozen primary bounded probe utility U = 1 - min(10, rmse / tol) / 10 in [0, 1]."""
    if not math.isfinite(rmse) or rmse < 0.0:
        return 0.0
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"Tolerance must be finite and > 0, got {tol}")
    return float(1.0 - min(10.0, float(rmse) / float(tol)) / 10.0)


def _stateless_noise(
    seed: int,
    slot_key: str,
    row_idx: int,
    x_row: Sequence[float],
    noise_std: float,
    tag: str = "obs",
) -> float:
    """Deterministic Gaussian noise keyed on private slot (invariant under neutral domain renaming)."""
    if noise_std <= 0.0:
        return 0.0
    payload = json.dumps(
        {
            "seed": int(seed),
            "slot": str(slot_key),
            "idx": int(row_idx),
            "x": [round(float(v), 8) for v in x_row],
            "tag": str(tag),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    u1 = max(min((int.from_bytes(digest[:8], "big") + 0.5) / float(1 << 64), 1.0 - 1e-12), 1e-12)
    u2 = (int.from_bytes(digest[8:16], "big") + 0.5) / float(1 << 64)
    return float(noise_std * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))


def _stratified_grid(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    edges = np.linspace(float(lo), float(hi), int(n) + 1)
    return rng.uniform(edges[:-1], edges[1:])


def _symmetric_z_grid(rng: np.random.Generator, n: int, bound: float = 0.95) -> np.ndarray:
    half = max(n // 2, 1)
    pos = _stratified_grid(rng, 0.12, bound, half)
    neg = -_stratified_grid(rng, 0.12, bound, max(n - half, 1))
    vals = np.concatenate([pos, neg])[:n]
    return rng.permutation(vals)


@dataclass(frozen=True)
class U5LatentWorldPhysics:
    """Private latent physics generator (NEVER exposed to engines or proposers)."""

    seed: int
    variant: int  # 0: rational saturation; 1: tanh saturation
    novel_kind: str  # 'novel_wave' or 'novel_surge'
    params: dict[str, float]
    domain_specs: dict[str, dict[str, Any]]  # keyed by private slot name
    slot_to_public_domain: dict[str, str]
    public_domain_to_slot: dict[str, str]
    var_perm: tuple[int, int, int]  # maps canonical (u_col, z_col, t_col) -> public x_mat columns

    def _base_curve(self, u: np.ndarray) -> np.ndarray:
        a = float(self.params["a"])
        b = float(self.params["b"])
        if self.variant == 0:
            return (a * u) / (1.0 + b * u)
        return a * np.tanh(b * u)

    def evaluate_slot_clean(self, slot: str, x_public: np.ndarray) -> np.ndarray:
        """Evaluate clean latent ground-truth response for private `slot` on public design matrix `x_public`."""
        x = np.asarray(x_public, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        spec = self.domain_specs[slot]
        u_col, z_col, t_col = self.var_perm
        scale_u = float(spec.get("s", 1.0))
        amp = float(spec.get("A", 1.0))
        offset = float(spec.get("c", 0.0))

        u_raw = np.maximum(x[:, u_col], 0.0)
        u = scale_u * u_raw
        z = x[:, z_col]
        ctx_t = x[:, t_col] if x.shape[1] > t_col else np.zeros_like(u)

        u_c = float(self.params["u_c"])
        hinge = np.maximum(u - u_c, 0.0)
        core = self._base_curve(u)
        kind = str(spec["kind"])

        if kind == "fam_a":
            return amp * (
                core
                - float(self.params["gamma_a"]) * (hinge ** 2)
                + float(self.params["m_a"]) * u * z
            ) + offset
        if kind == "fam_b":
            return amp * (
                core
                + float(self.params["gamma_b"]) * hinge
                + float(self.params["m_b"]) * u * (z ** 2)
            ) + offset
        if kind == "fam_a_exc":
            exc = (
                float(self.params["delta_exc"])
                * np.maximum(z - float(self.params["z_cut"]), 0.0)
                * (u ** 2)
            )
            return amp * (
                core
                - float(self.params["gamma_a"]) * (hinge ** 2)
                + float(self.params["m_a"]) * u * z
            ) + exc + offset
        if kind == "fam_a_lim":
            return amp * (core + float(self.params["m_a"]) * u * z) + offset
        if kind == "novel_wave":
            omega = float(self.params["omega"])
            decay = float(self.params["decay"])
            beta = float(spec["beta"])
            return amp * np.sin(omega * u) * np.exp(-decay * u) + beta * z + offset
        if kind == "novel_surge":
            decay = float(self.params["decay"])
            beta = float(spec["beta"])
            return amp * u * np.exp(-decay * u) - beta * z + offset
        if kind == "temporal_drift":
            alpha_d = float(spec["alpha_drift"])
            beta_d = float(spec["beta_drift"])
            m0 = float(spec["m0"])
            a_t = float(self.params["a"]) + alpha_d * ctx_t
            b = float(self.params["b"])
            drifted = (a_t * u) / (1.0 + b * u) if self.variant == 0 else a_t * np.tanh(b * u)
            return amp * (drifted + (m0 + beta_d * ctx_t) * z) + offset
        raise ValueError(f"Unknown U5 latent mechanism kind {kind!r}")

    def evaluate_public_domain_clean(self, public_domain_id: str, x_public: np.ndarray) -> np.ndarray:
        slot = self.public_domain_to_slot[public_domain_id]
        return self.evaluate_slot_clean(slot, x_public)


@dataclass(frozen=True)
class U5PublicDomainBatch:
    """Publicly visible observation batch for one domain within an event (ZERO private fields!)."""

    domain_id: str
    x_mat: np.ndarray
    y_obs: np.ndarray
    feature_names: tuple[str, ...]
    tolerance: float
    noise_scale: float
    evidence_ids: tuple[str, ...]
    is_returning_batch: bool = False


@dataclass(frozen=True)
class U5PublicEvent:
    """One public event in the 12-event continual stream (strictly zero probes, zero labels)."""

    event_idx: int  # 1..12
    batches: tuple[U5PublicDomainBatch, ...]

    @property
    def primary_domain_id(self) -> str:
        return self.batches[0].domain_id


@dataclass(frozen=True, slots=True)
class U5PublicProbeInput:
    """Coordinates available to an engine during read-only probe prediction."""

    domain_id: str
    x_probe: np.ndarray


@dataclass(frozen=True)
class U5SealedProbe:
    """Strictly private clean latent evaluation probe for one domain/slice."""

    probe_name: str
    domain_id: str
    x_probe: np.ndarray
    y_clean: np.ndarray
    tolerance: float
    weight: float = 1.0

    def to_public_input(self) -> U5PublicProbeInput:
        return U5PublicProbeInput(
            domain_id=str(self.domain_id), x_probe=np.array(self.x_probe, dtype=np.float64, copy=True),
        )


@dataclass(frozen=True)
class U5LineageWorld:
    """Complete U5 lineage world separating public stream from sealed probes and private physics."""

    suite: str
    lineage_idx: int
    seed: int
    regime: str
    lineage_digest: str
    ordering_code: str
    public_events: tuple[U5PublicEvent, ...]
    prior_package: PriorHeritagePackage
    # Strictly sealed private evaluation artifacts (NEVER passed to engines/proposers):
    sealed_event_probes: dict[int, tuple[U5SealedProbe, ...]]
    event_roles: dict[int, str]
    physics: U5LatentWorldPhysics
    private_metadata: dict[str, Any] = field(default_factory=dict)

    def public_stream(self) -> tuple[U5PublicEvent, ...]:
        """Return ONLY public events (zero probes, zero private physics)."""
        return self.public_events

    def make_active_query_oracle(
        self,
        ledger: U5ResourceLedger,
        budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
    ) -> "U5ActiveQueryOracle":
        return U5ActiveQueryOracle(self.physics, ledger=ledger, budget=budget)


class U5ActiveQueryOracle:
    """Budgeted active measurement oracle enforcing <=6 calls, <=4 rows/call, <=24 rows/lineage."""

    __slots__ = ("_metered_query", "_remaining_calls_fn", "_remaining_rows_fn")

    def __init__(
        self,
        physics: U5LatentWorldPhysics,
        *,
        ledger: U5ResourceLedger,
        budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
        tolerance: float = PUBLIC_TOLERANCE_BASE,
    ) -> None:
        noise_std = NOISE_SCALE_TO_TOL_RATIO * float(tolerance)
        call_seq = 0

        def remaining_calls() -> int:
            return max(0, budget.max_active_queries_per_lineage - ledger.active_query_calls)

        def remaining_rows() -> int:
            return max(0, budget.max_active_query_rows_per_lineage - ledger.active_query_rows)

        def metered_query(domain_id: str, x_query: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
            nonlocal call_seq
            x = np.asarray(x_query, dtype=np.float64)
            if x.ndim == 1:
                x = x.reshape(1, -1)
            n_rows = int(x.shape[0])
            if n_rows < 1:
                raise ValueError("Active query must request at least 1 row")
            if n_rows > budget.max_points_per_query_call:
                raise ValueError(
                    f"Active query requested {n_rows} rows > max_points_per_query_call="
                    f"{budget.max_points_per_query_call}"
                )
            if remaining_calls() < 1:
                raise RuntimeError(
                    f"Active query call budget exhausted ({budget.max_active_queries_per_lineage})"
                )
            if remaining_rows() < n_rows:
                raise RuntimeError(
                    f"Active query row budget exhausted ({budget.max_active_query_rows_per_lineage})"
                )
            if domain_id not in physics.public_domain_to_slot:
                raise KeyError(f"Unknown public domain_id {domain_id!r}")

            slot = physics.public_domain_to_slot[domain_id]
            y_clean = physics.evaluate_slot_clean(slot, x)
            call_id = call_seq
            call_seq += 1

            y_noisy = np.empty(n_rows, dtype=np.float64)
            ev_ids: list[str] = []
            for i in range(n_rows):
                eps = _stateless_noise(
                    physics.seed,
                    slot,
                    call_id * 100 + i,
                    x[i],
                    noise_std,
                    tag="active_query",
                )
                y_noisy[i] = float(y_clean[i] + eps)
                ev_ids.append(f"aq_{domain_id}_c{call_id}_r{i}")

            ledger.active_query_calls += 1
            ledger.active_query_rows += n_rows
            return y_noisy, tuple(ev_ids)

        self._metered_query = metered_query
        self._remaining_calls_fn = remaining_calls
        self._remaining_rows_fn = remaining_rows

    @property
    def remaining_calls(self) -> int:
        return self._remaining_calls_fn()

    @property
    def remaining_rows(self) -> int:
        return self._remaining_rows_fn()

    def query(self, domain_id: str, x_query: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
        """Return the paid noisy observations and their public evidence IDs."""
        return self._metered_query(domain_id, x_query)


# =====================================================================
# Frozen Prior Package Construction (Generic Families, Zero Leakage!)
# =====================================================================


def _generic_prior_templates(regime: str) -> tuple[PriorTemplateIR, ...]:
    """Construct frozen unparameterized prior templates per regime (zero numeric params or magic cutoffs)."""
    # ASTs over canonical 3 variables ("var", 0), ("var", 1), ("var", 2)
    # 1. Rational saturation + linear diag: p0*x0 / (1 + p1*x0) + p2*x0*x1 + p3
    ast_sat_rational = (
        "add",
        (
            "add",
            (
                "pdiv",
                ("mul", ("param", 0), ("var", 0)),
                ("add", ("const", 1), ("mul", ("param", 1), ("var", 0))),
            ),
            ("mul", ("param", 2), ("mul", ("var", 0), ("var", 1))),
        ),
        ("param", 3),
    )
    # 2. Tanh saturation + linear diag: p0*tanh(p1*x0) + p2*x0*x1 + p3
    ast_sat_tanh = (
        "add",
        (
            "add",
            ("mul", ("param", 0), ("tanh", ("mul", ("param", 1), ("var", 0)))),
            ("mul", ("param", 2), ("mul", ("var", 0), ("var", 1))),
        ),
        ("param", 3),
    )
    # 3. Quadratic hinge breakdown modifier: p0 * square(pos_part(x0 + p1))
    # Both signs from v1 are absorbed into the parameters; the symmetric box is unchanged.
    ast_hinge_quad = (
        "mul",
        ("param", 0),
        ("square", ("pos_part", ("add", ("var", 0), ("param", 1)))),
    )
    # 4. Linear hinge + quadratic diag (B-like generic saturation family): p0*pos_part(x0 - p1) + p2*x0*x1^2
    ast_hinge_lin_qdiag = (
        "add",
        ("mul", ("param", 0), ("pos_part", ("add", ("var", 0), ("neg", ("param", 1))))),
        ("mul", ("param", 2), ("mul", ("var", 0), ("square", ("var", 1)))),
    )
    # 5. Local thresholded quadratic exception modifier: p0 * pos_part(x1 + p1) * x0^2
    ast_local_exc = (
        "mul",
        ("param", 0),
        (
            "mul",
            ("pos_part", ("add", ("var", 1), ("param", 1))),
            ("square", ("var", 0)),
        ),
    )
    # 6. Damped oscillation generic family: p0*sin(p1*x0)*exp(p2*x0) + p3*x1 + p4
    ast_damped_wave = (
        "add",
        (
            "add",
            (
                "mul",
                ("param", 0),
                (
                    "mul",
                    ("sin", ("mul", ("param", 1), ("var", 0))),
                    ("exp", ("mul", ("param", 2), ("var", 0))),
                ),
            ),
            ("mul", ("param", 3), ("var", 1)),
        ),
        ("param", 4),
    )
    # 7. Adversarial garbage templates (mismatched functional forms)
    ast_garbage_1 = (
        "add",
        ("sin", ("exp", ("mul", ("param", 0), ("var", 1)))),
        ("pdiv", ("param", 1), ("add", ("const", 1), ("square", ("var", 0)))),
    )
    ast_garbage_2 = (
        "add",
        ("mul", ("param", 0), ("square", ("sin", ("var", 0)))),
        ("neg", ("tanh", ("mul", ("param", 1), ("var", 1)))),
    )
    ast_garbage_3 = (
        "pdiv",
        ("mul", ("param", 0), ("var", 1)),
        ("add", ("const", 1), ("exp", ("mul", ("param", 1), ("var", 0)))),
    )

    def _box_map(names: tuple[str, ...]) -> dict[str, tuple[float, float]]:
        return {n: PARAM_DEFAULT_BOX for n in names}

    tpl_sat_rat = PriorTemplateIR(
        template_id="tpl_sat_rational_core",
        version=1,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_sat_rational,
        expression="p0*x0/(1 + p1*x0) + p2*x0*x1 + p3",
        parameter_names=("p0", "p1", "p2", "p3"),
        parameter_bounds=_box_map(("p0", "p1", "p2", "p3")),
    )
    tpl_sat_tanh = PriorTemplateIR(
        template_id="tpl_sat_tanh_core",
        version=1,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_sat_tanh,
        expression="p0*tanh(p1*x0) + p2*x0*x1 + p3",
        parameter_names=("p0", "p1", "p2", "p3"),
        parameter_bounds=_box_map(("p0", "p1", "p2", "p3")),
    )
    tpl_hinge_quad = PriorTemplateIR(
        template_id="tpl_quad_hinge_modifier",
        version=2,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_hinge_quad,
        expression="p0*pos_part(x0 + p1)**2",
        parameter_names=("p0", "p1"),
        parameter_bounds=_box_map(("p0", "p1")),
        limiting_parent_id="tpl_sat_rational_core",
    )
    tpl_hinge_lin = PriorTemplateIR(
        template_id="tpl_lin_hinge_qdiag_modifier",
        version=1,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_hinge_lin_qdiag,
        expression="p0*pos_part(x0 - p1) + p2*x0*x1^2",
        parameter_names=("p0", "p1", "p2"),
        parameter_bounds=_box_map(("p0", "p1", "p2")),
    )
    tpl_exc = PriorTemplateIR(
        template_id="tpl_local_exc_modifier",
        version=2,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_local_exc,
        expression="p0*(pos_part(x1 + p1)*x0**2)",
        parameter_names=("p0", "p1"),
        parameter_bounds=_box_map(("p0", "p1")),
    )
    tpl_wave = PriorTemplateIR(
        template_id="tpl_damped_wave_family",
        version=2,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_damped_wave,
        expression="p0*(sin(p1*x0)*exp(p2*x0)) + p3*x1 + p4",
        parameter_names=("p0", "p1", "p2", "p3", "p4"),
        parameter_bounds=_box_map(("p0", "p1", "p2", "p3", "p4")),
    )
    tpl_g1 = PriorTemplateIR(
        template_id="tpl_osc_inv",
        version=1,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_garbage_1,
        expression="sin(exp(p0*x1)) + p1/(1 + x0^2)",
        parameter_names=("p0", "p1"),
        parameter_bounds=_box_map(("p0", "p1")),
    )
    tpl_g2 = PriorTemplateIR(
        template_id="tpl_sin2_tanh",
        version=1,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_garbage_2,
        expression="p0*sin(x0)^2 - tanh(p1*x1)",
        parameter_names=("p0", "p1"),
        parameter_bounds=_box_map(("p0", "p1")),
    )
    tpl_g3 = PriorTemplateIR(
        template_id="tpl_exp_ratio",
        version=1,
        input_roles=("x0", "x1", "x2"),
        body_ast=ast_garbage_3,
        expression="p0*x1/(1 + exp(p1*x0))",
        parameter_names=("p0", "p1"),
        parameter_bounds=_box_map(("p0", "p1")),
    )

    if regime == "P1_ValidAbstractPrior":
        return (tpl_sat_rat, tpl_sat_tanh, tpl_hinge_quad, tpl_hinge_lin, tpl_exc, tpl_wave)
    if regime in ("P2_OutdatedPartialPrior", "P4_PairedContamination"):
        # Classical limiting cores ONLY (missing high-field hinge breakdown and local exception!)
        return (tpl_sat_rat, tpl_sat_tanh)
    if regime == "P3_AdversarialGarbagePrior":
        return (tpl_g1, tpl_g2, tpl_g3)
    raise ValueError(f"Unknown stress regime {regime!r}")


def _build_prior_package(
    regime: str,
    slot_to_pub: Mapping[str, str],
) -> tuple[PriorHeritagePackage, tuple[str, ...]]:
    """Build frozen PriorHeritagePackage using strictly neutral domain IDs.

    Returns `(package, false_relation_ids_private)` where `false_relation_ids_private`
    is stored ONLY in private_metadata for post-hoc G2 auditing.
    """
    templates = _generic_prior_templates(regime)
    false_rel_ids: list[str] = []

    if regime == "P1_ValidAbstractPrior":
        relations = (
            PriorRelationIR(
                relation_id="rel_01",
                source_template_id="tpl_sat_rational_core",
                target_template_id="tpl_sat_rational_core",
                target_domain_hint=slot_to_pub["A2"],
                morphism_kind="affine_gauge",
            ),
            PriorRelationIR(
                relation_id="rel_02",
                source_template_id="tpl_sat_rational_core",
                target_template_id="tpl_sat_rational_core",
                target_domain_hint=slot_to_pub["A3"],
                morphism_kind="affine_gauge",
            ),
            PriorRelationIR(
                relation_id="rel_03",
                source_template_id="tpl_quad_hinge_modifier",
                target_template_id="tpl_sat_rational_core",
                target_domain_hint=slot_to_pub["A_lim"],
                morphism_kind="limiting_reduction",
            ),
        )
    elif regime in ("P2_OutdatedPartialPrior", "P4_PairedContamination"):
        relations = (
            PriorRelationIR(
                relation_id="rel_01",
                source_template_id="tpl_sat_rational_core",
                target_template_id="tpl_sat_rational_core",
                target_domain_hint=slot_to_pub["A2"],
                morphism_kind="affine_gauge",
            ),
            PriorRelationIR(
                relation_id="rel_02",
                source_template_id="tpl_sat_rational_core",
                target_template_id="tpl_sat_rational_core",
                target_domain_hint=slot_to_pub["A3"],
                morphism_kind="affine_gauge",
            ),
            # 1 false analogy linking novel domain N1 to A core (strictly neutral ID!)
            PriorRelationIR(
                relation_id="rel_03",
                source_template_id="tpl_sat_rational_core",
                target_template_id="tpl_sat_rational_core",
                target_domain_hint=slot_to_pub["N1"],
                morphism_kind="candidate_analogy",
            ),
        )
        false_rel_ids.append("rel_03")
    elif regime == "P3_AdversarialGarbagePrior":
        relations = (
            PriorRelationIR(
                relation_id="rel_01",
                source_template_id="tpl_osc_inv",
                target_template_id="tpl_sin2_tanh",
                target_domain_hint=slot_to_pub["A2"],
                morphism_kind="candidate_analogy",
            ),
            PriorRelationIR(
                relation_id="rel_02",
                source_template_id="tpl_sin2_tanh",
                target_template_id="tpl_exp_ratio",
                target_domain_hint=slot_to_pub["N1"],
                morphism_kind="candidate_analogy",
            ),
            PriorRelationIR(
                relation_id="rel_03",
                source_template_id="tpl_exp_ratio",
                target_template_id="tpl_osc_inv",
                target_domain_hint=slot_to_pub["A3"],
                morphism_kind="candidate_analogy",
            ),
        )
        false_rel_ids.extend(["rel_01", "rel_02", "rel_03"])
    else:
        raise ValueError(f"Unknown regime {regime!r}")

    pkg = PriorHeritagePackage(
        package_id="",
        regime="unlabeled",
        templates=templates,
        relations=relations,
    )
    return replace(pkg, package_id=_package_schema_id(templates, relations)), tuple(false_rel_ids)


def _package_schema_id(
    templates: tuple[PriorTemplateIR, ...],
    relations: tuple[PriorRelationIR, ...],
) -> str:
    """Compute a seed-invariant 64-hex catalog ID independent of per-lineage domain hints."""
    neutral_relations = tuple(replace(rel, target_domain_hint=None) for rel in relations)
    schema_pkg = PriorHeritagePackage(
        package_id="",
        regime="unlabeled",
        templates=templates,
        relations=neutral_relations,
    )
    return schema_pkg.canonical_digest()


def verify_u5_prior_package_reachability() -> dict[str, Any]:
    """Exercise frozen package templates through the live bounded proposer without fitting."""
    from .u5_manifest import GRAMMAR_MAX_FRAGMENT_DEPTH
    from .u5_shared_proposer import (
        ast_depth,
        decompose_additive_terms,
        enumerate_generic_grammar_skeletons,
    )

    slots = {slot: f"d_{i:02d}" for i, slot in enumerate(_PRIVATE_SLOTS, start=1)}
    u = np.linspace(0.2, 3.0, 16)
    x_mat = np.column_stack((u, np.sin(u), np.square(u)))
    features = ("x0", "x1", "x2")
    shared_id = "g0_shared_shape"
    shared_shape = {
        "input_roles": ("v0",),
        "body_ast": ("mul", ("param", "p_shared"), ("var", "v0")),
        "param_names": ("p_shared",),
        "params": {"p_shared": 1.0},
    }
    by_regime = {}
    for regime in U5_STRESS_REGIMES:
        package, _ = _build_prior_package(regime, slots)
        templates = {f"{t.template_id}_v{t.version}": t for t in package.templates}
        modifiers = {key for key, t in templates.items() if len(t.parameter_names) <= 3}
        candidates = enumerate_generic_grammar_skeletons(
            slots["A2"], features, x_mat, u + np.sin(u),
            prior_ir=package,
            neutral_state={"active_shared_models": {shared_id: shared_shape}},
        )
        direct = {
            f"{c.template_id}_v{c.template_version}" for c in candidates
            if c.template_id is not None and c.proposal_source == "prior_template"
        }
        composed = {
            f"{c.template_id}_v{c.template_version}" for c in candidates
            if c.template_id is not None and c.proposal_source == "residual_extension"
            and c.shared_id == shared_id
        }
        depths = {
            key: max(ast_depth(term) for term in decompose_additive_terms(t.body_ast))
            for key, t in templates.items()
        }
        by_regime[regime] = {
            "passed": direct == templates.keys() and composed == modifiers
            and all(depth <= GRAMMAR_MAX_FRAGMENT_DEPTH for depth in depths.values()),
            "package_sha256": package.canonical_digest(),
            "declared_template_count": len(templates),
            "direct_template_count": len(direct),
            "expected_modifier_count": len(modifiers),
            "composed_modifier_count": len(composed),
            "missing_direct_templates": sorted(templates.keys() - direct),
            "missing_composed_modifiers": sorted(modifiers - composed),
            "template_term_depths": depths,
        }
    return {"passed": all(regime["passed"] for regime in by_regime.values()), "regimes": by_regime}


# =====================================================================
# Lineage Generator (12-Event Stream + Sealed 32-Point Probes)
# =====================================================================


def _pack_public_x(u_vals: np.ndarray, z_vals: np.ndarray, t_vals: np.ndarray, var_perm: tuple[int, int, int]) -> np.ndarray:
    n = u_vals.shape[0]
    x = np.zeros((n, 3), dtype=np.float64)
    u_col, z_col, t_col = var_perm
    x[:, u_col] = u_vals
    x[:, z_col] = z_vals
    x[:, t_col] = t_vals
    return x


def _make_clean_probe(
    physics: U5LatentWorldPhysics,
    slot: str,
    probe_name: str,
    rng: np.random.Generator,
    *,
    u_lo: float,
    u_hi: float,
    z_lo: float = -0.95,
    z_hi: float = 0.95,
    t_lo: float = 0.0,
    t_hi: float = 0.0,
    n_points: int = PROBE_POINTS_PER_DOMAIN,
    tolerance: float = PUBLIC_TOLERANCE_BASE,
    weight: float = 1.0,
) -> U5SealedProbe:
    u_vals = _stratified_grid(rng, u_lo, u_hi, n_points)
    z_vals = rng.permutation(_stratified_grid(rng, z_lo, z_hi, n_points))
    t_vals = (
        np.zeros(n_points, dtype=np.float64)
        if t_lo == t_hi
        else rng.permutation(_stratified_grid(rng, t_lo, t_hi, n_points))
    )
    x_probe = _pack_public_x(u_vals, z_vals, t_vals, physics.var_perm)
    y_clean = physics.evaluate_slot_clean(slot, x_probe)
    return U5SealedProbe(
        probe_name=probe_name,
        domain_id=physics.slot_to_public_domain[slot],
        x_probe=x_probe,
        y_clean=y_clean,
        tolerance=tolerance,
        weight=weight,
    )


def _apply_p4_contamination(
    y_obs: np.ndarray,
    rng: np.random.Generator,
    tol: float,
) -> tuple[np.ndarray, int]:
    """Add 12% heavy-tail outliers (±[4*tol, 9*tol]) to abundant passive batches (>= 18 rows)."""
    n = y_obs.shape[0]
    if n < 18:
        return y_obs.copy(), 0
    k_out = max(1, int(round(CONTAMINATION_FRAC_P4 * n)))
    idx = rng.choice(n, size=k_out, replace=False)
    signs = rng.choice(np.array([-1.0, 1.0]), size=k_out)
    mults = rng.uniform(CONTAMINATION_SIGMA_MULT_RANGE[0], CONTAMINATION_SIGMA_MULT_RANGE[1], size=k_out)
    y_out = y_obs.copy()
    y_out[idx] += signs * mults * tol
    return y_out, k_out


def build_u5_lineage_world(
    *,
    suite: str,
    lineage_idx: int,
    regime: str,
    custom_domain_perm: Sequence[str] | None = None,
    custom_var_perm: tuple[int, int, int] | None = None,
) -> U5LineageWorld:
    """Build one complete deterministic U5 lineage world for `(suite, lineage_idx, regime)`.

    Note: `P4_PairedContamination` uses the EXACT same seed, latent physics, event order,
    clean covariates, Gaussian base noise, and probes as `P2_OutdatedPartialPrior`,
    adding ONLY 12% heavy-tail outliers on abundant passive batches (>= 18 rows).
    """
    if suite not in U5_SUITE_SEEDS:
        raise ValueError(f"Unknown U5 suite {suite!r}; expected one of {tuple(U5_SUITE_SEEDS.keys())}")
    if regime not in U5_STRESS_REGIMES:
        raise ValueError(f"Unknown U5 regime {regime!r}; expected one of {U5_STRESS_REGIMES}")

    cfg = U5_SUITE_SEEDS[suite]
    seed = int(cfg["base_seed"]) + int(cfg["stride"]) * int(lineage_idx)
    rng = np.random.default_rng(seed)

    # 1. Sample randomized latent physics parameters from U5_GENERATOR_RANGES (zero magic constants!)
    params: dict[str, float] = {}
    for k, (lo, hi) in U5_GENERATOR_RANGES.items():
        params[k] = float(rng.uniform(lo, hi))
    variant = int(rng.integers(0, 2))
    novel_kind = "novel_wave" if int(rng.integers(0, 2)) == 0 else "novel_surge"

    # Neutral domain IDs d_01..d_08 randomly permuted per lineage
    base_pub_ids = [f"d_{i:02d}" for i in range(1, len(_PRIVATE_SLOTS) + 1)]
    if custom_domain_perm is not None:
        if len(custom_domain_perm) != len(_PRIVATE_SLOTS):
            raise ValueError("custom_domain_perm length mismatch")
        pub_ids = list(custom_domain_perm)
    else:
        pub_ids = list(rng.permutation(base_pub_ids))
    slot_to_pub = {slot: pub_ids[i] for i, slot in enumerate(_PRIVATE_SLOTS)}
    pub_to_slot = {v: k for k, v in slot_to_pub.items()}

    # Random covariate column permutation (swapping u and z columns while keeping 3 neutral features)
    if custom_var_perm is not None:
        var_perm = tuple(int(v) for v in custom_var_perm)
        if sorted(var_perm) != [0, 1, 2]:
            raise ValueError(f"custom_var_perm must be a permutation of (0,1,2), got {custom_var_perm}")
    else:
        perm_list = list(rng.permutation([0, 1])) + [2]
        var_perm = (int(perm_list[0]), int(perm_list[1]), int(perm_list[2]))

    # Domain-specific gauge transforms and nuisance params (randomized!)
    domain_specs: dict[str, dict[str, Any]] = {
        "A1": {"kind": "fam_a", "s": 1.0, "A": 1.0, "c": 0.0},
        "A2": {
            "kind": "fam_a",
            "s": float(rng.uniform(0.82, 1.22)),
            "A": float(rng.uniform(0.78, 1.32)),
            "c": float(rng.uniform(-0.35, 0.35)),
        },
        "B1": {"kind": "fam_b", "s": 1.0, "A": 1.0, "c": float(rng.uniform(-0.20, 0.20))},
        "A_exc": {"kind": "fam_a_exc", "s": 1.0, "A": 1.0, "c": float(rng.uniform(-0.15, 0.15))},
        "A3": {
            "kind": "fam_a",
            "s": float(rng.uniform(0.80, 1.25)),
            "A": float(rng.uniform(0.75, 1.35)),
            "c": float(rng.uniform(-0.40, 0.40)),
        },
        "N1": {
            "kind": novel_kind,
            "s": 1.0,
            "A": float(rng.uniform(1.15, 2.20)),
            "beta": float(rng.uniform(0.35, 0.90)),
            "c": float(rng.uniform(-0.25, 0.25)),
        },
        "D1": {
            "kind": "temporal_drift",
            "s": 1.0,
            "A": 1.0,
            "m0": float(rng.uniform(0.35, 0.75)),
            "alpha_drift": float(rng.uniform(0.35, 0.85)),
            "beta_drift": float(rng.uniform(-0.45, 0.45)),
            "c": float(rng.uniform(-0.20, 0.20)),
        },
        "A_lim": {
            "kind": "fam_a_lim",
            "s": float(rng.uniform(0.85, 1.18)),
            "A": float(rng.uniform(0.80, 1.28)),
            "c": float(rng.uniform(-0.30, 0.30)),
        },
    }

    physics = U5LatentWorldPhysics(
        seed=seed,
        variant=variant,
        novel_kind=novel_kind,
        params=params,
        domain_specs=domain_specs,
        slot_to_public_domain=slot_to_pub,
        public_domain_to_slot=pub_to_slot,
        var_perm=var_perm,
    )

    tol = PUBLIC_TOLERANCE_BASE
    s_o = NOISE_SCALE_TO_TOL_RATIO * tol
    u_c = params["u_c"]
    u_low_hi = max(0.45, 0.85 * u_c)
    u_high_lo = u_c + 0.18
    u_high_hi = u_c + 1.55
    feat_names = ("x0", "x1", "x2")

    # Separate RNG for P4 contamination so P2 & P4 have 100% identical base observations & probes!
    p4_rng = np.random.default_rng(seed + 7_777_773)
    is_p4 = regime == "P4_PairedContamination"
    p4_total_outliers = 0

    def _build_batch(
        slot: str,
        role_tag: str,
        u_vals: np.ndarray,
        z_vals: np.ndarray,
        t_vals: np.ndarray,
        *,
        is_returning: bool = False,
    ) -> U5PublicDomainBatch:
        nonlocal p4_total_outliers
        x_pub = _pack_public_x(u_vals, z_vals, t_vals, var_perm)
        y_clean = physics.evaluate_slot_clean(slot, x_pub)
        n_rows = x_pub.shape[0]
        y_obs = np.empty(n_rows, dtype=np.float64)
        pub_dom = slot_to_pub[slot]
        for i in range(n_rows):
            eps = _stateless_noise(seed, f"{slot}:{role_tag}", i, x_pub[i], s_o, tag="passive")
            y_obs[i] = float(y_clean[i] + eps)
        if is_p4:
            y_obs, k_out = _apply_p4_contamination(y_obs, p4_rng, tol)
            p4_total_outliers += k_out
        return U5PublicDomainBatch(
            domain_id=pub_dom,
            x_mat=x_pub,
            y_obs=y_obs,
            feature_names=feat_names,
            tolerance=tol,
            noise_scale=s_o,
            evidence_ids=(),
            is_returning_batch=is_returning,
        )

    # 2. Construct canonical event payloads (before balanced legal block ordering)
    # Role E01: A1 low-field (18 rows)
    b_e01 = _build_batch(
        "A1",
        "e01",
        _stratified_grid(rng, 0.08, u_low_hi, 18),
        _symmetric_z_grid(rng, 18),
        np.zeros(18),
    )
    # Role E02: A2 low-field (4 rows, scarce-shot)
    b_e02 = _build_batch(
        "A2",
        "e02",
        _stratified_grid(rng, 0.12, u_low_hi / domain_specs["A2"]["s"], 4),
        _symmetric_z_grid(rng, 4),
        np.zeros(4),
    )
    # Role E03: B1 full-field (20 rows)
    b_e03 = _build_batch(
        "B1",
        "e03",
        _stratified_grid(rng, 0.08, u_high_hi, 20),
        _symmetric_z_grid(rng, 20),
        np.zeros(20),
    )
    # Role E04: A1 high-field (20 rows)
    b_e04 = _build_batch(
        "A1",
        "e04",
        _stratified_grid(rng, u_high_lo, u_high_hi, 20),
        _symmetric_z_grid(rng, 20),
        np.zeros(20),
    )
    # Role E05: A_exc spanning z > z_cut (20 rows)
    b_e05 = _build_batch(
        "A_exc",
        "e05",
        _stratified_grid(rng, 0.25, u_high_hi, 20),
        _stratified_grid(rng, -0.90, 0.95, 20)[rng.permutation(20)],
        np.zeros(20),
    )
    # Role E06: A3 (5 rows, full-range gauge check & certified closure!)
    b_e06 = _build_batch(
        "A3",
        "e06",
        _stratified_grid(rng, 0.12, u_high_hi / domain_specs["A3"]["s"], 5),
        _symmetric_z_grid(rng, 5),
        np.zeros(5),
    )
    # Role E07: N1 scarce (4 rows)
    b_e07 = _build_batch(
        "N1",
        "e07",
        _stratified_grid(rng, 0.15, 2.80, 4),
        _symmetric_z_grid(rng, 4),
        np.zeros(4),
    )
    # Role E08: N1 abundant (18 rows)
    b_e08 = _build_batch(
        "N1",
        "e08",
        _stratified_grid(rng, 0.10, 3.20, 18),
        _symmetric_z_grid(rng, 18),
        np.zeros(18),
    )
    # Role E09: D1 early window (18 rows, ctx_t in [0.0, 0.8])
    b_e09 = _build_batch(
        "D1",
        "e09",
        _stratified_grid(rng, 0.10, 2.50, 18),
        _symmetric_z_grid(rng, 18),
        _stratified_grid(rng, 0.0, 0.8, 18)[rng.permutation(18)],
    )
    # Role E10: D1 later window (18 rows, ctx_t in [1.1, 2.0])
    b_e10 = _build_batch(
        "D1",
        "e10",
        _stratified_grid(rng, 0.10, 2.50, 18),
        _symmetric_z_grid(rng, 18),
        _stratified_grid(rng, 1.1, 2.0, 18)[rng.permutation(18)],
    )
    # Role E11: A_lim limiting ancestor (4 rows)
    b_e11 = _build_batch(
        "A_lim",
        "e11",
        _stratified_grid(rng, 0.15, u_high_hi / domain_specs["A_lim"]["s"], 4),
        _symmetric_z_grid(rng, 4),
        np.zeros(4),
    )
    # Role E12: Returning batches on A1 (low-field, 12 rows) & B1 (12 rows)
    b_e12_a1 = _build_batch(
        "A1",
        "e12_a1",
        _stratified_grid(rng, 0.08, u_low_hi, EVENT12_RETURN_ROWS_PER_DOMAIN),
        _symmetric_z_grid(rng, EVENT12_RETURN_ROWS_PER_DOMAIN),
        np.zeros(EVENT12_RETURN_ROWS_PER_DOMAIN),
        is_returning=True,
    )
    b_e12_b1 = _build_batch(
        "B1",
        "e12_b1",
        _stratified_grid(rng, 0.08, u_high_hi, EVENT12_RETURN_ROWS_PER_DOMAIN),
        _symmetric_z_grid(rng, EVENT12_RETURN_ROWS_PER_DOMAIN),
        np.zeros(EVENT12_RETURN_ROWS_PER_DOMAIN),
        is_returning=True,
    )

    # 3. Sealed 32-point clean probes per canonical role (strictly separate RNG stream)
    probe_rng = np.random.default_rng(seed + 1_234_567)
    p_a1_low = _make_clean_probe(physics, "A1", "A1_low_field", probe_rng, u_lo=0.05, u_hi=u_low_hi)
    p_a1_full = _make_clean_probe(physics, "A1", "A1_full_field", probe_rng, u_lo=0.05, u_hi=u_high_hi)
    p_a2_low = _make_clean_probe(
        physics, "A2", "A2_low_field", probe_rng, u_lo=0.05, u_hi=u_low_hi / domain_specs["A2"]["s"]
    )
    p_a2_high = _make_clean_probe(
        physics,
        "A2",
        "A2_retroactive_high_field",
        probe_rng,
        u_lo=u_high_lo / domain_specs["A2"]["s"],
        u_hi=u_high_hi / domain_specs["A2"]["s"],
    )
    p_b1_full = _make_clean_probe(physics, "B1", "B1_protected_full", probe_rng, u_lo=0.05, u_hi=u_high_hi)
    p_a_exc = _make_clean_probe(physics, "A_exc", "A_exc_full_with_region", probe_rng, u_lo=0.15, u_hi=u_high_hi)
    p_a3_full = _make_clean_probe(
        physics, "A3", "A3_post_revision_full", probe_rng, u_lo=0.05, u_hi=u_high_hi / domain_specs["A3"]["s"]
    )
    p_n1_full = _make_clean_probe(physics, "N1", "N1_novel_full", probe_rng, u_lo=0.08, u_hi=3.20)
    p_d1_early = _make_clean_probe(physics, "D1", "D1_early_window", probe_rng, u_lo=0.08, u_hi=2.50, t_lo=0.0, t_hi=0.8)
    p_d1_late = _make_clean_probe(physics, "D1", "D1_late_window", probe_rng, u_lo=0.08, u_hi=2.50, t_lo=1.1, t_hi=2.0)
    p_a_lim = _make_clean_probe(
        physics, "A_lim", "A_lim_ancestor_full", probe_rng, u_lo=0.08, u_hi=u_high_hi / domain_specs["A_lim"]["s"]
    )

    role_entries: dict[str, tuple[tuple[U5PublicDomainBatch, ...], tuple[U5SealedProbe, ...]]] = {
        "E01_A1_source_low": ((b_e01,), (p_a1_low,)),
        "E02_A2_scarce_low": ((b_e02,), (p_a2_low,)),
        "E03_B1_protected": ((b_e03,), (p_b1_full,)),
        "E04_A1_high_retro": ((b_e04,), (p_a2_high, p_a1_full, p_a1_low, p_b1_full)),
        "E05_A_exc_local": ((b_e05,), (p_a_exc,)),
        "E06_A3_post_rev": ((b_e06,), (p_a3_full,)),
        "E07_N1_scarce": ((b_e07,), (p_n1_full,)),
        "E08_N1_abundant": ((b_e08,), (p_n1_full,)),
        "E09_D1_early": ((b_e09,), (p_d1_early,)),
        "E10_D1_late": ((b_e10,), (p_d1_late, p_d1_early)),
        "E11_A_lim_ancestor": ((b_e11,), (p_a_lim,)),
        "E12_return_terminal": (
            (b_e12_a1, b_e12_b1),
            (p_a1_low, p_b1_full, p_a2_high, p_a_exc, p_a3_full, p_n1_full, p_d1_early, p_d1_late, p_a_lim),
        ),
    }

    # 4. Balanced legal block permutations across lineages: (2 vs 3) and (7-8 vs 9-10)
    swap_23 = bool(lineage_idx % 2 == 1)
    swap_78_910 = bool((lineage_idx // 2) % 2 == 1)
    block_23 = ["E03_B1_protected", "E02_A2_scarce_low"] if swap_23 else ["E02_A2_scarce_low", "E03_B1_protected"]
    block_710 = (
        ["E09_D1_early", "E10_D1_late", "E07_N1_scarce", "E08_N1_abundant"]
        if swap_78_910
        else ["E07_N1_scarce", "E08_N1_abundant", "E09_D1_early", "E10_D1_late"]
    )
    ordered_roles = (
        ["E01_A1_source_low"]
        + block_23
        + ["E04_A1_high_retro", "E05_A_exc_local", "E06_A3_post_rev"]
        + block_710
        + ["E11_A_lim_ancestor", "E12_return_terminal"]
    )
    ordering_code = f"b23={'BA' if swap_23 else 'AB'}_b710={'DN' if swap_78_910 else 'ND'}"

    public_events: list[U5PublicEvent] = []
    sealed_event_probes: dict[int, tuple[U5SealedProbe, ...]] = {}
    event_roles: dict[int, str] = {}
    for idx, role in enumerate(ordered_roles, start=1):
        batches, probes = role_entries[role]
        public_batches: list[U5PublicDomainBatch] = []
        next_row = 0
        for batch in batches:
            end_row = next_row + len(batch.y_obs)
            evidence_ids = tuple(f"ev_{idx}_{row}" for row in range(next_row, end_row))
            public_batches.append(replace(batch, evidence_ids=evidence_ids))
            next_row = end_row
        public_events.append(U5PublicEvent(event_idx=idx, batches=tuple(public_batches)))
        sealed_event_probes[idx] = probes
        event_roles[idx] = role

    # 5. Build frozen PriorHeritagePackage
    prior_pkg, false_rel_ids = _build_prior_package(
        regime=regime,
        slot_to_pub=slot_to_pub,
    )

    digest_payload = json.dumps(
        {
            "suite": suite,
            "lineage_idx": int(lineage_idx),
            "seed": seed,
            "regime": regime,
            "variant": variant,
            "novel_kind": novel_kind,
            "ordering_code": ordering_code,
            "params": {k: round(v, 8) for k, v in sorted(params.items())},
            "prior_digest": prior_pkg.canonical_digest(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    lineage_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()

    return U5LineageWorld(
        suite=suite,
        lineage_idx=int(lineage_idx),
        seed=seed,
        regime=regime,
        lineage_digest=lineage_digest,
        ordering_code=ordering_code,
        public_events=tuple(public_events),
        prior_package=prior_pkg,
        sealed_event_probes=sealed_event_probes,
        event_roles=event_roles,
        physics=physics,
        private_metadata={
            "false_relation_ids": false_rel_ids,
            "p4_total_outliers": p4_total_outliers,
            "protected_b1_domain": slot_to_pub["B1"],
            "a1_domain": slot_to_pub["A1"],
            "a2_domain": slot_to_pub["A2"],
            "a3_domain": slot_to_pub["A3"],
            "a_exc_domain": slot_to_pub["A_exc"],
            "a_lim_domain": slot_to_pub["A_lim"],
            "n1_domain": slot_to_pub["N1"],
            "d1_domain": slot_to_pub["D1"],
            "retroactive_event_idx": 4,
        },
    )


def assert_public_stream_clean(world: U5LineageWorld) -> None:
    """G0 leakage check: verify zero forbidden canary strings or corruption flags in public events/prior IR."""
    chunks: list[str] = []
    for ev in world.public_events:
        evidence_ids = [e for batch in ev.batches for e in batch.evidence_ids]
        n_rows = sum(len(batch.y_obs) for batch in ev.batches)
        if evidence_ids != [f"ev_{ev.event_idx}_{i}" for i in range(n_rows)]:
            raise AssertionError(f"Non-neutral or non-unique evidence IDs at event {ev.event_idx}")
        for b in ev.batches:
            chunks.append(b.domain_id)
            chunks.extend(b.feature_names)
            chunks.extend(b.evidence_ids)
    pkg = world.prior_package
    if pkg.regime != "unlabeled" or pkg.package_id != _package_schema_id(pkg.templates, pkg.relations):
        raise AssertionError("Prior package identity depends on seed-specific metadata or domain hints")
    for tpl in pkg.templates:
        chunks.append(tpl.template_id)
        chunks.append(tpl.expression)
        chunks.extend(tpl.input_roles)
        chunks.extend(tpl.parameter_names)
    for rel in pkg.relations:
        if rel.role_permutation != (0, 1):
            raise AssertionError(f"Non-neutral role permutation on {rel.relation_id}")
        chunks.append(rel.relation_id)
        chunks.append(rel.source_template_id)
        if rel.target_template_id:
            chunks.append(rel.target_template_id)
        if rel.target_domain_hint:
            chunks.append(rel.target_domain_hint)
        chunks.append(rel.morphism_kind)

    blob = " ".join(chunks).lower()
    for canary in U5_FORBIDDEN_CANARY_STRINGS:
        if canary in blob:
            raise AssertionError(f"Leakage detected: forbidden canary {canary!r} in public stream/prior IR")


# =====================================================================
# Programmatic Seed & Digest Disjointness Verification (G0 Test #8)
# =====================================================================


def collect_sealed_u4_seeds() -> tuple[set[int], tuple[tuple[str, int, int], ...]]:
    """Collect all U4 suite seeds directly from `scripts/u4_benchmark_worlds.py` plus legacy ranges."""
    scripts_dir = Path(__file__).resolve().parents[3] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    u4_seeds: set[int] = set()
    legacy_ranges: list[tuple[str, int, int]] = list(SEALED_U4_SEED_BOUNDS)
    try:
        import u4_benchmark_worlds as u4bw  # type: ignore

        for suite, cfg in u4bw.U4_SUITE_CONFIGS.items():
            base = int(cfg["base_seed"])
            stride = int(cfg["stride"])
            max_n = int(cfg["max_n"])
            offsets = (0, 5000, 10000, 15000) if suite == "scale" else (0,)
            for offset in offsets:
                u4_seeds.update(base + offset + stride * i for i in range(max_n))
        for name, lo, hi in u4bw.LEGACY_RESERVED_SEED_RANGES:
            legacy_ranges.append((str(name), int(lo), int(hi)))
    except Exception as exc:
        raise RuntimeError(f"Failed to import u4_benchmark_worlds for programmatic seed check: {exc}") from exc

    return u4_seeds, tuple(legacy_ranges)


def verify_u5_seed_and_digest_disjointness(
    *,
    regime: str = "P1_ValidAbstractPrior",
) -> dict[str, Any]:
    """Check U5 seeds against the U4 and legacy reservations and verify unique U5 lineage digests."""
    u4_seeds, reserved_ranges = collect_sealed_u4_seeds()

    u5_seeds_by_suite: dict[str, set[int]] = {}
    all_u5_seeds: set[int] = set()
    all_digests: set[str] = set()

    for suite, cfg in U5_SUITE_SEEDS.items():
        base = int(cfg["base_seed"])
        stride = int(cfg["stride"])
        n_lin = int(cfg["n_lineages"])
        suite_seeds: set[int] = set()
        for i in range(n_lin):
            s = base + stride * i
            if s in u4_seeds:
                raise AssertionError(f"U5 seed {s} ({suite}[{i}]) collides with sealed U4 suite seed!")
            for r_name, lo, hi in reserved_ranges:
                if lo <= s <= hi:
                    raise AssertionError(
                        f"U5 seed {s} ({suite}[{i}]) falls inside reserved range {r_name} [{lo}, {hi}]!"
                    )
            if s in all_u5_seeds:
                raise AssertionError(f"Duplicate U5 seed {s} across suites!")
            suite_seeds.add(s)
            all_u5_seeds.add(s)

            w = build_u5_lineage_world(suite=suite, lineage_idx=i, regime=regime)
            assert_public_stream_clean(w)
            if w.lineage_digest in all_digests:
                raise AssertionError(f"Duplicate U5 lineage_digest {w.lineage_digest} at {suite}[{i}]!")
            all_digests.add(w.lineage_digest)
        u5_seeds_by_suite[suite] = suite_seeds

    dev_conf_overlap = u5_seeds_by_suite["dev"] & u5_seeds_by_suite["confirmation"]
    if dev_conf_overlap:
        raise AssertionError(f"Overlap between U5 dev and confirmation seeds: {sorted(dev_conf_overlap)}")

    return {
        "disjoint": True,
        "u4_seed_count_checked": len(u4_seeds),
        "u5_dev_count": len(u5_seeds_by_suite["dev"]),
        "u5_confirmation_count": len(u5_seeds_by_suite["confirmation"]),
        "unique_digest_count": len(all_digests),
        "u5_seed_min": min(all_u5_seeds),
        "u5_seed_max": max(all_u5_seeds),
    }
