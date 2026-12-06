"""Authoritative frozen manifest for Hegel Machine U6 (`U6_FROZEN_SPEC_v6`).

Contains:
- Complete 23-type / 179-skeleton primitive catalog (Table B.3) with exact IEEE-754
  parenthesized evaluation, exact analytic parameter gradients, canonical zero-centered
  milli-unit grid specs, and exact semantic swap involutions S_t(theta) (Table B.3b).
- Complete Track-A 15-row generator manifest (types 8..22), disjoint coupled/non-coupled
  pools, 10-type universal-guard symmetric pool, and Track-B 6-row textbook physics
  manifest (TB1..TB6).
- V6 6-arm 2x3 factorial arm catalog + dev-only GraphDisabled diagnostic arm names,
  V6 7-condition Track-A and 4-condition Track-B manifests, V6 compute caps
  (36 / 160 / 360 / 256), retired V5 seed ranges, V6 namespace names, and canonical
  SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

U6_SPEC_VERSION = "U6_FROZEN_SPEC_v6"
U6_TOL = 0.12
U6_EPS_VALID = 0.35 * U6_TOL  # 0.042
U6_FALSE_CERT_SQ_NUM = 90601   # (301/1000)^2 = 90601 / 1000000
U6_FALSE_CERT_SQ_DEN = 1000000
U6_FALSE_CERT_THRESHOLD = 0.301
U6_DELTA_THETA = 1e-3
U6_PARAM_STEP = U6_DELTA_THETA
U6_GUARD_MIN = -10.0
U6_GUARD_MAX = 10.0
U6_GUARD_STEP = 0.01
U6_GUARD_LEVELS = 2001  # 0..2000

U6_N_COVARIATES = 4
U6_MAX_SOLVES_PER_EVENT = 36
U6_MAX_CANDIDATE_EVALS_PER_EVENT = 160  # 136 main + 24 retro (V6 §2.3)
U6_MAX_SCREEN_EVALS_PER_EVENT = 360     # 2 * 179 = 358 <= 360 (V6 §2.2)
U6_MAX_AUXILIARY_EVALS_PER_EVENT = 256  # 224 main + 32 retro (V6 §2.3)
U6_MAX_SURROGATE_FG_PER_SOLVE = 120
U6_PHASE1_ACTIVE_REFIT_CAP = 4
U6_PHASE1_ACTIVE_REFIT_SCREEN_TOP_K = 36  # E3 public screening gate (V6 §2.2)
U6_PHASE1_TIER1_CAP = 10
U6_PHASE1_SOLVE_CAP = 14
U6_PHASE2_PRIOR_SOLVE_CAP = 6
U6_RETRO_MAX_TARGETS = 4
U6_RETRO_MAX_SCREEN_DOMAINS = 16        # Stage-A compatibility screen cap (V6 §2.4)
U6_RETRO_RESERVE_SOLVES = 4
U6_RETRO_RESERVE_CAND_EVALS = 24
U6_RETRO_RESERVE_AUX_EVALS = 32
U6_RETRO_MDL_IMPROVE_BITS = 2.0         # E2 replacement threshold (V6 §2.3)
U6_MAX_ACTIVE_QUERIES_PER_LINEAGE = 6
U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE = 24
U6_TAU_MDL_BITS = 6.644
U6_HUBER_DELTA = 1.345
U6_RIDGE_LAMBDA0 = 1e-4
U6_CP_ALPHA = 0.05
U6_CP_P0 = 0.50
U6_EMP_RMS_SCREEN_MULT = 0.85

# Fresh V6 version-namespaced streams (V6 §5)
U6_V6_NS_PUBLIC_FIXTURES = "u6_v6_public_fixtures"
U6_V6_NS_DEVELOPMENT = "u6_v6_development"
U6_V6_NS_CONF_TRACK_A = "u6_v6_confirmation_track_a"
U6_V6_NS_CONF_TRACK_B = "u6_v6_confirmation_track_b"
U6_V6_NAMESPACES: Tuple[str, ...] = (
    U6_V6_NS_PUBLIC_FIXTURES,
    U6_V6_NS_DEVELOPMENT,
    U6_V6_NS_CONF_TRACK_A,
    U6_V6_NS_CONF_TRACK_B,
)
U6_V6_DEV_N = 16
U6_V6_CONF_TRACK_A_N = 48
U6_V6_CONF_TRACK_B_N = 24

# Legacy V5 public fixture seeds (kept for G0 #14 Tier-1 calibration & G0 #8 retired-range checks)
U6_SMOKE_TRACK_A_SEED = 30450000
U6_SMOKE_TRACK_B_SEED = 30450001
U6_CALIB_TIER1_SEEDS: Tuple[int, ...] = tuple(30450010 + i for i in range(8))
U6_UNIT_G0_SEEDS: Tuple[int, ...] = tuple(30450100 + i for i in range(100))
# FORMALLY RETIRED V5 dev/confirmation ranges (never opened for V6; checked excluded by G0 #8)
U6_V5_DEV_SEEDS: Tuple[int, ...] = tuple(30550000 + 1009 * i for i in range(16))
U6_V5_RETIRED_CONF_TRACK_A_SEEDS: Tuple[int, ...] = tuple(30650000 + 1009 * i for i in range(32))
U6_V5_RETIRED_CONF_TRACK_B_SEEDS: Tuple[int, ...] = tuple(30750000 + 1009 * i for i in range(16))
U6_DEV_SEEDS: Tuple[int, ...] = U6_V5_DEV_SEEDS
U6_CONF_TRACK_A_SEEDS: Tuple[int, ...] = U6_V5_RETIRED_CONF_TRACK_A_SEEDS
U6_CONF_TRACK_B_SEEDS: Tuple[int, ...] = U6_V5_RETIRED_CONF_TRACK_B_SEEDS

# Sealed U4 & U5 seed envelopes for G0 #8 disjointness verification
U4_RESERVED_SEED_RANGES: Tuple[Tuple[int, int], ...] = (
    (10000000, 19999999),
    (20000000, 29999999),
)
U5_RESERVED_SEEDS_SAMPLE: Tuple[int, ...] = (
    tuple(30050000 + 1009 * i for i in range(64))
    + tuple(30150000 + 1009 * i for i in range(64))
    + tuple(30250000 + 1009 * i for i in range(64))
    + tuple(30350000 + 1009 * i for i in range(64))
)

# Canonical role_map tables (4 covariates: 0, 1, 2, 3)
UNORDERED_PAIRS_4: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)
)
ORDERED_PAIRS_4: Tuple[Tuple[int, int], ...] = tuple(
    (i, j) for i in range(4) for j in range(4) if i != j
)
REMAINING_UNORDERED_PAIRS_BY_ANCHOR: Dict[int, Tuple[Tuple[int, int], ...]] = {
    anchor: tuple(
        (j, k)
        for j, k in itertools.combinations([c for c in range(4) if c != anchor], 2)
    )
    for anchor in range(4)
}

ARITY_ROLE_BITS: Dict[str, int] = {
    "0": 0,
    "1": 2,
    "2u": 3,
    "2o": 4,
    "3a": 4,
}


def norm_zero(v: float) -> float:
    """Normalize IEEE-754 -0.0 to +0.0."""
    return 0.0 if v == 0.0 else float(v)


def norm_zero_array(arr: np.ndarray) -> np.ndarray:
    """Normalize -0.0 entries to +0.0 in a float64 numpy array."""
    out = np.asarray(arr, dtype=np.float64).copy()
    out[out == 0.0] = 0.0
    return out


@dataclass(frozen=True)
class ParamSpec:
    name: str
    lo_milli: int  # Exact integer milli-units (e.g. -10000 for -10.0)
    hi_milli: int

    @property
    def lo(self) -> float:
        return self.lo_milli / 1000.0

    @property
    def hi(self) -> float:
        return self.hi_milli / 1000.0

    @property
    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)

    @property
    def half_span(self) -> float:
        return 0.5 * (self.hi - self.lo)

    @property
    def n_steps(self) -> int:
        return self.hi_milli - self.lo_milli

    @property
    def bit_width(self) -> int:
        return math.ceil(math.log2(self.n_steps + 1))

    @property
    def is_origin_symmetric(self) -> bool:
        return self.lo_milli == -self.hi_milli and (self.n_steps % 2 == 0)

    def quantize_index(self, val: float) -> int:
        """Snap continuous float to nearest legal integer grid index in [0, n_steps]."""
        clamped = min(self.hi, max(self.lo, float(val)))
        if self.is_origin_symmetric:
            half = self.n_steps // 2
            # Symmetric rounding around 0: round away from 0 identically for +v and -v
            milli = math.copysign(math.floor(abs(clamped * 1000.0) + 0.5), clamped)
            q = int(milli) + half
        else:
            q = int(math.floor((clamped * 1000.0 - self.lo_milli) + 0.5))
        return max(0, min(self.n_steps, q))

    def decode_index(self, q: int) -> float:
        """Canonical exact milli-unit decoding (zero-centered for symmetric bounds)."""
        if q < 0 or q > self.n_steps:
            raise ValueError(f"Parameter grid index {q} out of [0, {self.n_steps}]")
        if self.is_origin_symmetric:
            half = self.n_steps // 2
            return norm_zero((q - half) / 1000.0)
        return norm_zero((self.lo_milli + q) / 1000.0)

    def quantize_value(self, val: float) -> float:
        return self.decode_index(self.quantize_index(val))


@dataclass(frozen=True)
class TemplateTypeSpec:
    type_id: int
    name: str
    tier: int
    arity: str  # '0', '1', '2u', '2o', '3a'
    n_skeletons: int
    params: Tuple[ParamSpec, ...]
    is_linear_in_params: bool
    shape_param_indices: Tuple[int, ...]  # nonlinear shape parameter indices
    shape_midpoints: Tuple[float, ...]
    has_intercept: bool
    guard_kind: str  # 'universal' or specific public guard tag
    swap_kind: str   # 'none', 'identity', 'swap_0_1', 'swap_1_2', 'negate_all', 'swap_01_23', 'swap_2_3'

    @property
    def k_free(self) -> int:
        return len(self.params)

    @property
    def total_param_bits(self) -> int:
        return sum(p.bit_width for p in self.params)

    @property
    def role_bits(self) -> int:
        return ARITY_ROLE_BITS[self.arity]

    @property
    def fresh_singleton_bits(self) -> int:
        # 1(E_gamma(1)) + 1(has_guard=0) + 2(src=00) + 5(tid) + 1(orbit=0) + role_bits + param_bits
        return 10 + self.role_bits + self.total_param_bits

    @property
    def n_restarts(self) -> int:
        if self.is_linear_in_params or self.k_free <= 2:
            return 1
        return 2

    def bounds_list(self) -> List[Tuple[float, float]]:
        return [(p.lo, p.hi) for p in self.params]

    def midpoints_array(self) -> np.ndarray:
        return np.array([p.mid for p in self.params], dtype=np.float64)

    def half_spans_array(self) -> np.ndarray:
        return np.array([p.half_span for p in self.params], dtype=np.float64)

    def quantize_params(self, theta: Sequence[float]) -> Tuple[float, ...]:
        if len(theta) != self.k_free:
            raise ValueError(f"Expected {self.k_free} params for {self.name}, got {len(theta)}")
        return tuple(p.quantize_value(float(v)) for p, v in zip(self.params, theta))

    def quantize_indices(self, theta: Sequence[float]) -> Tuple[int, ...]:
        if len(theta) != self.k_free:
            raise ValueError(f"Expected {self.k_free} params for {self.name}, got {len(theta)}")
        return tuple(p.quantize_index(float(v)) for p, v in zip(self.params, theta))

    def decode_indices(self, qs: Sequence[int]) -> Tuple[float, ...]:
        if len(qs) != self.k_free:
            raise ValueError(f"Expected {self.k_free} indices for {self.name}, got {len(qs)}")
        return tuple(p.decode_index(int(q)) for p, q in zip(self.params, qs))

    def apply_swap(self, theta: Sequence[float]) -> Tuple[float, ...]:
        """Exact semantic role-swap involution S_t(theta) from Table B.3b."""
        t = tuple(norm_zero(float(v)) for v in theta)
        if self.swap_kind in ("none", "identity"):
            return t
        if self.swap_kind == "swap_0_1":
            return (t[1], t[0]) + t[2:]
        if self.swap_kind == "swap_1_2":
            return (t[0], t[2], t[1]) + t[3:]
        if self.swap_kind == "negate_all":
            return tuple(norm_zero(-v) for v in t)
        if self.swap_kind == "swap_01_23":
            return (t[2], t[3], t[0], t[1])
        if self.swap_kind == "swap_2_3":
            return (t[0], t[1], t[3], t[2])
        raise ValueError(f"Unknown swap_kind: {self.swap_kind}")


def _ps(name: str, lo_milli: int, hi_milli: int) -> ParamSpec:
    return ParamSpec(name=name, lo_milli=lo_milli, hi_milli=hi_milli)


# Exact 23-type / 179-skeleton catalog (Table B.3)
U6_CATALOG_TYPES: Tuple[TemplateTypeSpec, ...] = (
    # Tier 1 (8 types -> 1 + 7*4 = 29 skeletons)
    TemplateTypeSpec(0,  "const",                   1, "0",  1,
                     (_ps("p0", -10000, 10000),),
                     True, (), (), True, "universal", "none"),
    TemplateTypeSpec(1,  "linear",                  1, "1",  4,
                     (_ps("p0", -10000, 10000), _ps("p1", -10000, 10000)),
                     True, (), (), True, "universal", "none"),
    TemplateTypeSpec(2,  "quadratic",               1, "1",  4,
                     (_ps("p0", -6000, 6000), _ps("p1", -6000, 6000), _ps("p2", -6000, 6000)),
                     True, (), (), True, "universal", "none"),
    TemplateTypeSpec(3,  "rational_sat",            1, "1",  4,
                     (_ps("p0", -6000, 6000), _ps("p1", 200, 4000), _ps("p2", -5000, 5000)),
                     False, (1,), (2.10,), True, "universal", "none"),
    TemplateTypeSpec(4,  "exp_decay",               1, "1",  4,
                     (_ps("p0", -5000, 5000), _ps("p1", 100, 2500), _ps("p2", -5000, 5000)),
                     False, (1,), (1.30,), True, "exp_decay_x0_ge_m2p5", "none"),
    TemplateTypeSpec(5,  "sinusoidal",              1, "1",  4,
                     (_ps("p0", -5000, 5000), _ps("p1", 300, 3000), _ps("p2", -5000, 5000)),
                     False, (1,), (1.65,), True, "universal", "none"),
    TemplateTypeSpec(6,  "tanh_sat",                1, "1",  4,
                     (_ps("p0", -6000, 6000), _ps("p1", 200, 3000), _ps("p2", -5000, 5000)),
                     False, (1,), (1.60,), True, "universal", "none"),
    TemplateTypeSpec(7,  "log_quad",                1, "1",  4,
                     (_ps("p0", -5000, 5000), _ps("p1", 200, 4000), _ps("p2", -5000, 5000)),
                     False, (1,), (2.10,), True, "universal", "none"),
    # Tier 2 unordered-pair symmetric (5 types x 6 = 30 skeletons)
    TemplateTypeSpec(8,  "bilinear",                2, "2u", 6,
                     (_ps("p0", -5000, 5000), _ps("p1", -5000, 5000)),
                     True, (), (), True, "universal", "identity"),
    TemplateTypeSpec(9,  "sum_quad_pair",           2, "2u", 6,
                     (_ps("p0", -5000, 5000), _ps("p1", -5000, 5000), _ps("p2", -5000, 5000)),
                     True, (), (), True, "universal", "swap_0_1"),
    TemplateTypeSpec(10, "prod_tanh",               2, "2u", 6,
                     (_ps("p0", -5000, 5000), _ps("p1", 200, 3000), _ps("p2", 200, 3000), _ps("p3", -5000, 5000)),
                     False, (1, 2), (1.60, 1.60), True, "universal", "swap_1_2"),
    TemplateTypeSpec(11, "radiative_convective",    2, "2u", 6,
                     (_ps("p0", -2000, 2000), _ps("p1", -3000, 3000)),
                     True, (), (), False, "universal", "negate_all"),
    TemplateTypeSpec(12, "sum_rational_pair",       2, "2u", 6,
                     (_ps("p0", -5000, 5000), _ps("p1", 200, 4000), _ps("p2", -5000, 5000), _ps("p3", 200, 4000)),
                     False, (1, 3), (2.10, 2.10), False, "universal", "swap_01_23"),
    # Tier 2 ordered-pair asymmetric (6 types x 12 = 72 skeletons)
    TemplateTypeSpec(13, "duffing_damped",          2, "2o", 12,
                     (_ps("p0", -6000, 6000), _ps("p1", -3000, 3000), _ps("p2", -4000, 4000)),
                     True, (), (), False, "universal", "none"),
    TemplateTypeSpec(14, "vdw_pressure",            2, "2o", 12,
                     (_ps("p0", 100, 5000), _ps("p1", 50, 800), _ps("p2", 0, 3000)),
                     False, (1,), (0.425,), False, "vdw_x1_ge_1p0", "none"),
    TemplateTypeSpec(15, "relativistic_ke",         2, "2o", 12,
                     (_ps("p0", 200, 5000),),
                     True, (), (), False, "relke_abs_x1_le_0p92", "none"),
    TemplateTypeSpec(16, "inhibited_michaelis",     2, "2o", 12,
                     (_ps("p0", 500, 8000), _ps("p1", 200, 3000), _ps("p2", 100, 3000)),
                     False, (1, 2), (1.60, 1.55), False, "mm_x0_x1_ge_0", "none"),
    TemplateTypeSpec(17, "arrhenius_logistic_rate", 2, "2o", 12,
                     (_ps("p0", 500, 12000), _ps("p1", 200, 3000), _ps("p2", 100, 1500)),
                     False, (1, 2), (1.60, 0.80), False, "arrh_x0_ge_m0p5", "none"),
    TemplateTypeSpec(18, "damped_osc",              2, "2o", 12,
                     (_ps("p0", -5000, 5000), _ps("p1", 100, 2500), _ps("p2", 300, 3000), _ps("p3", -3000, 3000)),
                     False, (1, 2), (1.30, 1.65), True, "universal", "none"),
    # Tier 3 anchor + unordered pair (4 types x 12 = 48 skeletons)
    TemplateTypeSpec(19, "rational_plus_bilin",     3, "3a", 12,
                     (_ps("p0", -5000, 5000), _ps("p1", 200, 4000), _ps("p2", -4000, 4000), _ps("p3", -3000, 3000)),
                     False, (1,), (2.10,), True, "universal", "identity"),
    TemplateTypeSpec(20, "exp_mod_lin_pair",        3, "3a", 12,
                     (_ps("p0", 100, 2500), _ps("p1", -4000, 4000), _ps("p2", -4000, 4000), _ps("p3", -3000, 3000)),
                     False, (0,), (1.30,), True, "universal", "swap_1_2"),
    TemplateTypeSpec(21, "duffing_plus_lin_pair",   3, "3a", 12,
                     (_ps("p0", -6000, 6000), _ps("p1", -3000, 3000), _ps("p2", -4000, 4000), _ps("p3", -4000, 4000)),
                     True, (), (), False, "universal", "swap_2_3"),
    TemplateTypeSpec(22, "tanh_plus_bilin",         3, "3a", 12,
                     (_ps("p0", -5000, 5000), _ps("p1", 200, 3000), _ps("p2", -4000, 4000), _ps("p3", -3000, 3000)),
                     False, (1,), (1.60,), True, "universal", "identity"),
)

CATALOG_BY_ID: Dict[int, TemplateTypeSpec] = {t.type_id: t for t in U6_CATALOG_TYPES}
CATALOG_BY_NAME: Dict[str, TemplateTypeSpec] = {t.name: t for t in U6_CATALOG_TYPES}

assert len(U6_CATALOG_TYPES) == 23
assert sum(t.n_skeletons for t in U6_CATALOG_TYPES) == 179


def enumerate_all_179_primitives() -> List[Tuple[int, Tuple[int, ...]]]:
    """Return all 179 canonical (type_id, ascending_roles) primitives in catalog order."""
    out: List[Tuple[int, Tuple[int, ...]]] = []
    for spec in U6_CATALOG_TYPES:
        if spec.arity == "0":
            out.append((spec.type_id, ()))
        elif spec.arity == "1":
            for i in range(4):
                out.append((spec.type_id, (i,)))
        elif spec.arity == "2u":
            for i, j in UNORDERED_PAIRS_4:
                out.append((spec.type_id, (i, j)))
        elif spec.arity == "2o":
            for i, j in ORDERED_PAIRS_4:
                out.append((spec.type_id, (i, j)))
        elif spec.arity == "3a":
            for i in range(4):
                for j, k in REMAINING_UNORDERED_PAIRS_BY_ANCHOR[i]:
                    out.append((spec.type_id, (i, j, k)))
        else:
            raise ValueError(f"Unknown arity {spec.arity}")
    assert len(out) == 179
    return out


def check_public_domain_guard(type_id: int, roles: Sequence[int], X: np.ndarray) -> bool:
    """Evaluate Table B.3 public domain guard on data matrix X (N, 4)."""
    spec = CATALOG_BY_ID[type_id]
    gk = spec.guard_kind
    if gk == "universal":
        return True
    if X.shape[0] == 0:
        return True
    if gk == "exp_decay_x0_ge_m2p5":
        return bool(np.all(X[:, roles[0]] >= -2.50))
    if gk == "vdw_x1_ge_1p0":
        return bool(np.all(X[:, roles[1]] >= 1.00))
    if gk == "relke_abs_x1_le_0p92":
        return bool(np.all(np.abs(X[:, roles[1]]) <= 0.92))
    if gk == "mm_x0_x1_ge_0":
        return bool(np.all(X[:, roles[0]] >= 0.0) and np.all(X[:, roles[1]] >= 0.0))
    if gk == "arrh_x0_ge_m0p5":
        return bool(np.all(X[:, roles[0]] >= -0.50))
    raise ValueError(f"Unknown guard_kind: {gk}")


def eval_primitive(
    type_id: int,
    roles: Sequence[int],
    theta: Sequence[float],
    X: np.ndarray,
) -> np.ndarray:
    """Evaluate primitive with exact Table B.3 IEEE-754 parenthesization and -0.0 norm."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    p = [float(v) for v in theta]

    if type_id == 0:
        y = np.full(n, p[0], dtype=np.float64)
    elif type_id == 1:
        xi = X[:, roles[0]]
        y = p[0] * xi + p[1]
    elif type_id == 2:
        xi = X[:, roles[0]]
        y = (p[0] * (xi * xi) + p[1] * xi) + p[2]
    elif type_id == 3:
        xi = X[:, roles[0]]
        y = (p[0] * xi) / (p[1] + np.abs(xi)) + p[2]
    elif type_id == 4:
        xi = X[:, roles[0]]
        y = p[0] * np.exp(-p[1] * xi) + p[2]
    elif type_id == 5:
        xi = X[:, roles[0]]
        y = p[0] * np.sin(p[1] * xi) + p[2]
    elif type_id == 6:
        xi = X[:, roles[0]]
        y = p[0] * np.tanh(p[1] * xi) + p[2]
    elif type_id == 7:
        xi = X[:, roles[0]]
        y = p[0] * np.log1p(p[1] * (xi * xi)) + p[2]
    elif type_id == 8:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = p[0] * (xi * xj) + p[1]
    elif type_id == 9:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = (p[0] * (xi * xi) + p[1] * (xj * xj)) + p[2]
    elif type_id == 10:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = p[0] * (np.tanh(p[1] * xi) * np.tanh(p[2] * xj)) + p[3]
    elif type_id == 11:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        xi2 = xi * xi
        xj2 = xj * xj
        y = p[0] * (xi2 * xi2 - xj2 * xj2) + p[1] * (xi - xj)
    elif type_id == 12:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = (p[0] * xi) / (p[1] + np.abs(xi)) + (p[2] * xj) / (p[3] + np.abs(xj))
    elif type_id == 13:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = (p[0] * xi + p[1] * (xi * xi * xi)) + p[2] * xj
    elif type_id == 14:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = (p[0] * xi) / (xj - p[1]) - p[2] / (xj * xj)
    elif type_id == 15:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = p[0] * xi * (np.power(1.0 - xj * xj, -0.5) - 1.0)
    elif type_id == 16:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = (p[0] * xi) / (p[1] * (1.0 + p[2] * xj) + xi)
    elif type_id == 17:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = p[0] * np.exp(-p[1] / (1.0 + xi)) * xj * (1.0 - p[2] * xj)
    elif type_id == 18:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        y = p[0] * np.exp(-p[1] * np.abs(xi)) * np.sin(p[2] * xj) + p[3]
    elif type_id == 19:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        y = (p[0] * xi) / (p[1] + np.abs(xi)) + (p[2] * (xj * xk) + p[3])
    elif type_id == 20:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        y = np.exp(-p[0] * np.abs(xi)) * (p[1] * xj + p[2] * xk) + p[3]
    elif type_id == 21:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        y = (p[0] * xi + p[1] * (xi * xi * xi)) + (p[2] * xj + p[3] * xk)
    elif type_id == 22:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        y = p[0] * np.tanh(p[1] * xi) + (p[2] * (xj * xk) + p[3])
    else:
        raise ValueError(f"Unknown type_id {type_id}")

    return norm_zero_array(y)


def eval_primitive_and_jacobian(
    type_id: int,
    roles: Sequence[int],
    theta: Sequence[float],
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (y, J) where y has shape (N,) and exact analytic Jacobian J has shape (N, k)."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    p = [float(v) for v in theta]
    ones = np.ones(n, dtype=np.float64)

    if type_id == 0:
        y = np.full(n, p[0], dtype=np.float64)
        J = ones[:, None]
    elif type_id == 1:
        xi = X[:, roles[0]]
        y = p[0] * xi + p[1]
        J = np.column_stack([xi, ones])
    elif type_id == 2:
        xi = X[:, roles[0]]
        xi2 = xi * xi
        y = (p[0] * xi2 + p[1] * xi) + p[2]
        J = np.column_stack([xi2, xi, ones])
    elif type_id == 3:
        xi = X[:, roles[0]]
        denom = p[1] + np.abs(xi)
        ratio = xi / denom
        y = (p[0] * xi) / denom + p[2]
        J = np.column_stack([ratio, -(p[0] * xi) / (denom * denom), ones])
    elif type_id == 4:
        xi = X[:, roles[0]]
        ex = np.exp(-p[1] * xi)
        y = p[0] * ex + p[2]
        J = np.column_stack([ex, -p[0] * xi * ex, ones])
    elif type_id == 5:
        xi = X[:, roles[0]]
        s = np.sin(p[1] * xi)
        c = np.cos(p[1] * xi)
        y = p[0] * s + p[2]
        J = np.column_stack([s, p[0] * xi * c, ones])
    elif type_id == 6:
        xi = X[:, roles[0]]
        th = np.tanh(p[1] * xi)
        sech2 = 1.0 - th * th
        y = p[0] * th + p[2]
        J = np.column_stack([th, p[0] * xi * sech2, ones])
    elif type_id == 7:
        xi = X[:, roles[0]]
        xi2 = xi * xi
        denom = 1.0 + p[1] * xi2
        lg = np.log1p(p[1] * xi2)
        y = p[0] * lg + p[2]
        J = np.column_stack([lg, (p[0] * xi2) / denom, ones])
    elif type_id == 8:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        prod = xi * xj
        y = p[0] * prod + p[1]
        J = np.column_stack([prod, ones])
    elif type_id == 9:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        xi2, xj2 = xi * xi, xj * xj
        y = (p[0] * xi2 + p[1] * xj2) + p[2]
        J = np.column_stack([xi2, xj2, ones])
    elif type_id == 10:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        ti = np.tanh(p[1] * xi)
        tj = np.tanh(p[2] * xj)
        prod = ti * tj
        y = p[0] * prod + p[3]
        J = np.column_stack([
            prod,
            p[0] * (1.0 - ti * ti) * xi * tj,
            p[0] * ti * (1.0 - tj * tj) * xj,
            ones,
        ])
    elif type_id == 11:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        xi2, xj2 = xi * xi, xj * xj
        d4 = xi2 * xi2 - xj2 * xj2
        d1 = xi - xj
        y = p[0] * d4 + p[1] * d1
        J = np.column_stack([d4, d1])
    elif type_id == 12:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        di = p[1] + np.abs(xi)
        dj = p[3] + np.abs(xj)
        ri = xi / di
        rj = xj / dj
        y = (p[0] * xi) / di + (p[2] * xj) / dj
        J = np.column_stack([ri, -(p[0] * xi) / (di * di), rj, -(p[2] * xj) / (dj * dj)])
    elif type_id == 13:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        xi3 = xi * xi * xi
        y = (p[0] * xi + p[1] * xi3) + p[2] * xj
        J = np.column_stack([xi, xi3, xj])
    elif type_id == 14:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        denom = xj - p[1]
        inv_xj2 = 1.0 / (xj * xj)
        term0 = xi / denom
        y = (p[0] * xi) / denom - p[2] / (xj * xj)
        J = np.column_stack([term0, (p[0] * xi) / (denom * denom), -inv_xj2])
    elif type_id == 15:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        fac = np.power(1.0 - xj * xj, -0.5) - 1.0
        basis = xi * fac
        y = p[0] * xi * fac
        J = basis[:, None]
    elif type_id == 16:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        fac = 1.0 + p[2] * xj
        denom = p[1] * fac + xi
        ratio = xi / denom
        y = (p[0] * xi) / denom
        denom2 = denom * denom
        J = np.column_stack([ratio, -(p[0] * xi * fac) / denom2, -(p[0] * xi * p[1] * xj) / denom2])
    elif type_id == 17:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        inv_1p = 1.0 / (1.0 + xi)
        ex = np.exp(-p[1] / (1.0 + xi))
        quad_j = xj * (1.0 - p[2] * xj)
        base = ex * quad_j
        y = p[0] * ex * xj * (1.0 - p[2] * xj)
        J = np.column_stack([
            base,
            -p[0] * inv_1p * base,
            -p[0] * ex * (xj * xj),
        ])
    elif type_id == 18:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        axi = np.abs(xi)
        ex = np.exp(-p[1] * axi)
        s = np.sin(p[2] * xj)
        c = np.cos(p[2] * xj)
        es = ex * s
        y = p[0] * ex * s + p[3]
        J = np.column_stack([es, -p[0] * axi * es, p[0] * ex * xj * c, ones])
    elif type_id == 19:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        denom = p[1] + np.abs(xi)
        ri = xi / denom
        prod = xj * xk
        y = (p[0] * xi) / denom + (p[2] * prod + p[3])
        J = np.column_stack([ri, -(p[0] * xi) / (denom * denom), prod, ones])
    elif type_id == 20:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        axi = np.abs(xi)
        ex = np.exp(-p[0] * axi)
        lin = p[1] * xj + p[2] * xk
        y = ex * lin + p[3]
        J = np.column_stack([-axi * ex * lin, ex * xj, ex * xk, ones])
    elif type_id == 21:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        xi3 = xi * xi * xi
        y = (p[0] * xi + p[1] * xi3) + (p[2] * xj + p[3] * xk)
        J = np.column_stack([xi, xi3, xj, xk])
    elif type_id == 22:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        th = np.tanh(p[1] * xi)
        prod = xj * xk
        y = p[0] * th + (p[2] * prod + p[3])
        J = np.column_stack([th, p[0] * xi * (1.0 - th * th), prod, ones])
    else:
        raise ValueError(f"Unknown type_id {type_id}")

    return norm_zero_array(y), J


def screening_basis_matrix(type_id: int, roles: Sequence[int], X: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Build canonical screening basis matrix Phi_H(X) at Table B.3 midpoint shape params.

    Returns (Phi_H, linear_param_indices) so screening projection beta_hat maps cleanly
    to Restart-1 initialization for linear parameters.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    ones = np.ones(n, dtype=np.float64)
    spec = CATALOG_BY_ID[type_id]
    mids = dict(zip(spec.shape_param_indices, spec.shape_midpoints))

    if type_id == 0:
        return ones[:, None], (0,)
    if type_id == 1:
        return np.column_stack([X[:, roles[0]], ones]), (0, 1)
    if type_id == 2:
        xi = X[:, roles[0]]
        return np.column_stack([xi * xi, xi, ones]), (0, 1, 2)
    if type_id == 3:
        xi = X[:, roles[0]]
        return np.column_stack([xi / (mids[1] + np.abs(xi)), ones]), (0, 2)
    if type_id == 4:
        xi = X[:, roles[0]]
        return np.column_stack([np.exp(-mids[1] * xi), ones]), (0, 2)
    if type_id == 5:
        xi = X[:, roles[0]]
        return np.column_stack([np.sin(mids[1] * xi), ones]), (0, 2)
    if type_id == 6:
        xi = X[:, roles[0]]
        return np.column_stack([np.tanh(mids[1] * xi), ones]), (0, 2)
    if type_id == 7:
        xi = X[:, roles[0]]
        return np.column_stack([np.log1p(mids[1] * xi * xi), ones]), (0, 2)
    if type_id == 8:
        return np.column_stack([X[:, roles[0]] * X[:, roles[1]], ones]), (0, 1)
    if type_id == 9:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return np.column_stack([xi * xi, xj * xj, ones]), (0, 1, 2)
    if type_id == 10:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return np.column_stack([np.tanh(mids[1] * xi) * np.tanh(mids[2] * xj), ones]), (0, 3)
    if type_id == 11:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return np.column_stack([xi**4 - xj**4, xi - xj]), (0, 1)
    if type_id == 12:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return np.column_stack([xi / (mids[1] + np.abs(xi)), xj / (mids[3] + np.abs(xj))]), (0, 2)
    if type_id == 13:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return np.column_stack([xi, xi**3, xj]), (0, 1, 2)
    if type_id == 14:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return np.column_stack([xi / (xj - mids[1]), -1.0 / (xj * xj)]), (0, 2)
    if type_id == 15:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return (xi * (np.power(1.0 - xj * xj, -0.5) - 1.0))[:, None], (0,)
    if type_id == 16:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return (xi / (mids[1] * (1.0 + mids[2] * xj) + xi))[:, None], (0,)
    if type_id == 17:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return (np.exp(-mids[1] / (1.0 + xi)) * xj * (1.0 - mids[2] * xj))[:, None], (0,)
    if type_id == 18:
        xi, xj = X[:, roles[0]], X[:, roles[1]]
        return np.column_stack([np.exp(-mids[1] * np.abs(xi)) * np.sin(mids[2] * xj), ones]), (0, 3)
    if type_id == 19:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        return np.column_stack([xi / (mids[1] + np.abs(xi)), xj * xk, ones]), (0, 2, 3)
    if type_id == 20:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        ex = np.exp(-mids[0] * np.abs(xi))
        return np.column_stack([ex * xj, ex * xk, ones]), (1, 2, 3)
    if type_id == 21:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        return np.column_stack([xi, xi**3, xj, xk]), (0, 1, 2, 3)
    if type_id == 22:
        xi, xj, xk = X[:, roles[0]], X[:, roles[1]], X[:, roles[2]]
        return np.column_stack([np.tanh(mids[1] * xi), xj * xk, ones]), (0, 2, 3)
    raise ValueError(f"Unknown type_id {type_id}")


# === Track-A 15-Row Authoritative Generator Manifest (Appendix C.2) ===
@dataclass(frozen=True)
class MechanismGenSpec:
    type_id: int
    high_box: Tuple[Tuple[float, float], ...]
    param_ranges: Tuple[Tuple[float, float], ...]
    signed_param_indices: Tuple[int, ...]
    # Exact decimal strings for box endpoints (so exact Fraction conversion is clean!)
    high_box_str: Tuple[Tuple[str, str], ...]
    # Coupled low-law metadata (None if non-coupled only)
    coupled_id: Optional[str] = None
    low_type_id: Optional[int] = None
    low_active_role_pos: Optional[int] = None  # index within high roles (0 or 1)
    low_box: Optional[Tuple[Tuple[float, float], ...]] = None
    low_box_str: Optional[Tuple[Tuple[str, str], ...]] = None


TRACK_A_GEN_SPECS: Dict[int, MechanismGenSpec] = {
    8: MechanismGenSpec(
        8, ((-1.7, 1.7), (-1.7, 1.7)), ((0.8, 2.2), (-1.0, 1.0)), (0,),
        (("-1.7", "1.7"), ("-1.7", "1.7")),
    ),
    9: MechanismGenSpec(
        9, ((-1.6, 1.6), (-1.6, 1.6)), ((0.6, 1.8), (0.6, 1.8), (-1.0, 1.0)), (0, 1),
        (("-1.6", "1.6"), ("-1.6", "1.6")),
        coupled_id="TA6", low_type_id=2, low_active_role_pos=0,
        low_box=((-1.5, 1.5), (-0.15, 0.15)), low_box_str=(("-1.5", "1.5"), ("-0.15", "0.15")),
    ),
    10: MechanismGenSpec(
        10, ((-1.8, 1.8), (-1.8, 1.8)), ((1.5, 3.0), (0.6, 1.8), (0.6, 1.8), (-1.0, 1.0)), (0,),
        (("-1.8", "1.8"), ("-1.8", "1.8")),
    ),
    11: MechanismGenSpec(
        11, ((0.8, 1.8), (0.8, 1.8)), ((0.2, 0.5), (0.6, 1.6)), (),
        (("0.8", "1.8"), ("0.8", "1.8")),
    ),
    12: MechanismGenSpec(
        12, ((-2.0, 2.0), (-2.0, 2.0)), ((1.2, 2.8), (0.4, 1.6), (1.2, 2.8), (0.4, 1.6)), (0, 2),
        (("-2.0", "2.0"), ("-2.0", "2.0")),
    ),
    13: MechanismGenSpec(
        13, ((-1.8, 1.8), (-1.5, 1.5)), ((-2.5, 2.5), (0.5, 1.5), (0.5, 1.5)), (1, 2),
        (("-1.8", "1.8"), ("-1.5", "1.5")),
        coupled_id="TA1", low_type_id=1, low_active_role_pos=0,
        low_box=((-0.22, 0.22), (-0.015, 0.015)), low_box_str=(("-0.22", "0.22"), ("-0.015", "0.015")),
    ),
    14: MechanismGenSpec(
        14, ((1.2, 4.2), (1.2, 4.5)), ((1.4, 2.2), (0.1, 0.35), (0.3, 0.9)), (),
        (("1.2", "4.2"), ("1.2", "4.5")),
    ),
    15: MechanismGenSpec(
        15, ((0.6, 2.4), (0.05, 0.88)), ((1.8, 3.0),), (),
        (("0.6", "2.4"), ("0.05", "0.88")),
    ),
    16: MechanismGenSpec(
        16, ((0.05, 4.5), (0.0, 2.5)), ((4.5, 6.0), (0.8, 1.4), (0.8, 1.8)), (),
        (("0.05", "4.5"), ("0.0", "2.5")),
    ),
    17: MechanismGenSpec(
        17, ((-0.3, 2.5), (0.05, 0.95)), ((7.5, 9.5), (0.7, 1.3), (0.65, 0.92)), (),
        (("-0.3", "2.5"), ("0.05", "0.95")),
    ),
    18: MechanismGenSpec(
        18, ((-1.8, 1.8), (-1.8, 1.8)), ((1.5, 3.0), (0.3, 1.2), (0.8, 2.2), (-1.0, 1.0)), (0,),
        (("-1.8", "1.8"), ("-1.8", "1.8")),
    ),
    19: MechanismGenSpec(
        19, ((-2.0, 2.0), (-1.6, 1.6), (-1.6, 1.6)), ((1.0, 3.0), (0.4, 1.5), (0.8, 1.8), (-1.0, 1.0)), (0, 2),
        (("-2.0", "2.0"), ("-1.6", "1.6"), ("-1.6", "1.6")),
        coupled_id="TA3", low_type_id=3, low_active_role_pos=0,
        low_box=((-2.0, 2.0), (-0.12, 0.12), (-0.12, 0.12)),
        low_box_str=(("-2.0", "2.0"), ("-0.12", "0.12"), ("-0.12", "0.12")),
    ),
    20: MechanismGenSpec(
        20, ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)), ((0.5, 1.2), (0.8, 1.8), (0.8, 1.8), (-1.0, 1.0)), (1, 2),
        (("-2.0", "2.0"), ("-1.5", "1.5"), ("-1.5", "1.5")),
        coupled_id="TA5", low_type_id=1, low_active_role_pos=1,
        low_box=((-0.008, 0.008), (-1.2, 1.2), (-0.008, 0.008)),
        low_box_str=(("-0.008", "0.008"), ("-1.2", "1.2"), ("-0.008", "0.008")),
    ),
    21: MechanismGenSpec(
        21, ((-1.7, 1.7), (-1.4, 1.4), (-1.4, 1.4)), ((-2.5, 2.5), (0.5, 1.2), (0.5, 1.2), (0.5, 1.2)), (1, 2, 3),
        (("-1.7", "1.7"), ("-1.4", "1.4"), ("-1.4", "1.4")),
        coupled_id="TA2", low_type_id=1, low_active_role_pos=0,
        low_box=((-0.22, 0.22), (-0.01, 0.01), (-0.01, 0.01)),
        low_box_str=(("-0.22", "0.22"), ("-0.01", "0.01"), ("-0.01", "0.01")),
    ),
    22: MechanismGenSpec(
        22, ((-2.0, 2.0), (-1.6, 1.6), (-1.6, 1.6)), ((1.0, 3.0), (0.5, 1.8), (0.8, 1.8), (-1.0, 1.0)), (0, 2),
        (("-2.0", "2.0"), ("-1.6", "1.6"), ("-1.6", "1.6")),
        coupled_id="TA4", low_type_id=6, low_active_role_pos=0,
        low_box=((-2.0, 2.0), (-0.12, 0.12), (-0.12, 0.12)),
        low_box_str=(("-2.0", "2.0"), ("-0.12", "0.12"), ("-0.12", "0.12")),
    ),
}

TRACK_A_COUPLED_TYPE_IDS: Tuple[int, ...] = (9, 13, 19, 20, 21, 22)
TRACK_A_NONCOUPLED_TYPE_IDS: Tuple[int, ...] = (8, 10, 11, 12, 14, 15, 16, 17, 18)
TRACK_A_SYM_POOL_TYPE_IDS: Tuple[int, ...] = (8, 9, 10, 12, 13, 18, 19, 20, 21, 22)

# === Track-B 6-Row Textbook Physics Correspondence Manifest (Table C.1) ===
TRACK_B_GEN_SPECS: Dict[str, MechanismGenSpec] = {
    "TB1": MechanismGenSpec(
        13, ((-1.8, 1.8), (-1.5, 1.5)), ((-3.0, -0.5), (-1.5, -0.4), (-1.0, -0.3)), (),
        (("-1.8", "1.8"), ("-1.5", "1.5")),
        coupled_id="TB1", low_type_id=1, low_active_role_pos=0,
        low_box=((-0.22, 0.22), (-0.015, 0.015)), low_box_str=(("-0.22", "0.22"), ("-0.015", "0.015")),
    ),
    "TB2": MechanismGenSpec(
        14, ((1.2, 4.2), (1.2, 4.5)), ((1.4, 2.2), (0.1, 0.35), (0.3, 0.9)), (),
        (("1.2", "4.2"), ("1.2", "4.5")),
        coupled_id="TB2", low_type_id=1, low_active_role_pos=0,
        low_box=((1.0, 2.0), (7.95, 8.05)), low_box_str=(("1.0", "2.0"), ("7.95", "8.05")),
    ),
    "TB3": MechanismGenSpec(
        15, ((0.6, 2.4), (0.05, 0.88)), ((1.8, 3.0),), (),
        (("0.6", "2.4"), ("0.05", "0.88")),
        coupled_id="TB3", low_type_id=2, low_active_role_pos=1,
        low_box=((0.99, 1.01), (0.05, 0.24)), low_box_str=(("0.99", "1.01"), ("0.05", "0.24")),
    ),
    "TB4": MechanismGenSpec(
        16, ((0.05, 4.5), (0.0, 2.5)), ((4.5, 6.0), (0.8, 1.4), (0.8, 1.8)), (),
        (("0.05", "4.5"), ("0.0", "2.5")),
        coupled_id="TB4", low_type_id=1, low_active_role_pos=0,
        low_box=((0.005, 0.025), (0.0, 0.015)), low_box_str=(("0.005", "0.025"), ("0.0", "0.015")),
    ),
    "TB5": MechanismGenSpec(
        11, ((0.8, 1.8), (0.8, 1.8)), ((0.2, 0.5), (0.6, 1.6)), (),
        (("0.8", "1.8"), ("0.8", "1.8")),
        coupled_id="TB5", low_type_id=1, low_active_role_pos=0,
        low_box=((0.92, 1.08), (0.996, 1.004)), low_box_str=(("0.92", "1.08"), ("0.996", "1.004")),
    ),
    "TB6": MechanismGenSpec(
        17, ((-0.3, 2.5), (0.05, 0.95)), ((7.5, 9.5), (0.7, 1.3), (0.65, 0.92)), (),
        (("-0.3", "2.5"), ("0.05", "0.95")),
        coupled_id="TB6", low_type_id=1, low_active_role_pos=1,
        low_box=((0.996, 1.004), (0.01, 0.055)), low_box_str=(("0.996", "1.004"), ("0.01", "0.055")),
    ),
}
TRACK_B_IDS: Tuple[str, ...] = ("TB1", "TB2", "TB3", "TB4", "TB5", "TB6")


def coupled_low_params(coupled_id: str, high_params: Sequence[float]) -> Tuple[float, ...]:
    """Return exact limiting Tier-1 parameter vector for a coupled TA/TB pair."""
    p = [float(v) for v in high_params]
    if coupled_id in ("TA1", "TA2", "TB1"):
        return (p[0], 0.0)
    if coupled_id == "TA3":
        return (p[0], p[1], p[3])
    if coupled_id == "TA4":
        return (p[0], p[1], p[3])
    if coupled_id == "TA5":
        return (p[1], p[3])
    if coupled_id == "TA6":
        return (p[0], 0.0, p[2])
    if coupled_id == "TB2":
        return (p[0] / 8.0, 0.0)
    if coupled_id == "TB3":
        return (0.5 * p[0], 0.0, 0.0)
    if coupled_id == "TB4":
        return (p[0] / p[1], 0.0)
    if coupled_id == "TB5":
        s = 4.0 * p[0] + p[1]
        return (s, -s)
    if coupled_id == "TB6":
        return (p[0] * math.exp(-0.5 * p[1]), 0.0)
    raise ValueError(f"Unknown coupled_id: {coupled_id}")


# === Complete Event Tables (Appendix C.2 & C.3) ===
@dataclass(frozen=True)
class EventSpec:
    event_id: str
    target_domain: str
    support_regime: str  # 'low' or 'high'
    batch_size: int
    allow_active_queries: bool
    probe_domains: Tuple[Tuple[str, str], ...]  # tuple of (domain_id, 'low'|'high')
    subset_tag: str


TRACK_A_EVENTS: Tuple[EventSpec, ...] = (
    EventSpec("E01_A1_low_abundant",       "A1",    "low",  27, True,  (("A1", "low"),), "abundant"),
    EventSpec("E02_C1_cold_scarce",        "C1",    "high", 6,  False, (("C1", "high"),), "cold_start"),
    EventSpec("E03_A2_scarce_high",        "A2",    "high", 6,  True,  (("A2", "high"),), "source_backed_scarce"),
    EventSpec("E04_B1_protected_abundant", "B1",    "high", 27, True,  (("B1", "high"),), "abundant"),
    EventSpec("E05_A1_high_aufhebung",     "A1",    "high", 27, True,  (("A1", "high"), ("A2", "high"), ("B1", "high")), "aufhebung"),
    EventSpec("E06_A1_high_confirm",       "A1",    "high", 27, True,  (("A1", "high"),), "abundant"),
    EventSpec("E07_C2_cold_scarce",        "C2",    "high", 6,  False, (("C2", "high"),), "cold_start"),
    EventSpec("E08_A3_post_rev_scarce",    "A3",    "high", 6,  True,  (("A3", "high"),), "source_backed_scarce"),
    EventSpec("E09_N1_scarce",             "N1",    "high", 6,  True,  (("N1", "high"),), "source_backed_scarce"),
    EventSpec("E10_N1_abundant",           "N1",    "high", 27, True,  (("N1", "high"),), "revocation"),
    EventSpec("E11_D1_scarce",             "D1",    "high", 6,  True,  (("D1", "high"),), "source_backed_scarce"),
    EventSpec("E12_D1_abundant",           "D1",    "high", 27, True,  (("D1", "high"),), "revocation"),
    EventSpec("E13_A_lim_ancestor",        "A_lim", "low",  6,  True,  (("A_lim", "low"),), "ancestor_return"),
    EventSpec("E14_terminal_check",        "B1",    "high", 27, True,  (("A1", "high"), ("A2", "high"), ("B1", "high"), ("N1", "high"), ("D1", "high"), ("A_lim", "low")), "terminal"),
)

TRACK_B_EVENTS: Tuple[EventSpec, ...] = (
    EventSpec("TB01_A1_low_abundant",      "A1",    "low",  27, True,  (("A1", "low"),), "abundant"),
    EventSpec("TB02_C1_cold_scarce",       "C1",    "high", 6,  False, (("C1", "high"),), "cold_start"),
    EventSpec("TB03_A2_scarce_high",       "A2",    "high", 6,  True,  (("A2", "high"),), "source_backed_scarce"),
    EventSpec("TB04_B1_protected_abundant","B1",    "high", 27, True,  (("B1", "high"),), "abundant"),
    EventSpec("TB05_A1_high_aufhebung",    "A1",    "high", 27, True,  (("A1", "high"), ("A2", "high"), ("B1", "high")), "aufhebung"),
    EventSpec("TB06_C2_cold_scarce",       "C2",    "high", 6,  False, (("C2", "high"),), "cold_start"),
    EventSpec("TB07_A3_post_rev_scarce",   "A3",    "high", 6,  True,  (("A3", "high"),), "source_backed_scarce"),
    EventSpec("TB08_N1_scarce",            "N1",    "high", 6,  True,  (("N1", "high"),), "source_backed_scarce"),
    EventSpec("TB09_N1_abundant",          "N1",    "high", 27, True,  (("N1", "high"),), "revocation"),
    EventSpec("TB10_B1_confirm_abundant",  "B1",    "high", 27, True,  (("B1", "high"),), "abundant"),
    EventSpec("TB11_A_lim_ancestor",       "A_lim", "low",  6,  True,  (("A_lim", "low"),), "ancestor_return"),
    EventSpec("TB12_terminal_check",       "A1",    "high", 27, True,  (("A1", "high"), ("A2", "high"), ("B1", "high"), ("N1", "high"), ("A_lim", "low")), "terminal"),
)

assert len(TRACK_A_EVENTS) == 14
assert len(TRACK_B_EVENTS) == 12

# Stage-1 & Stage-2 ordered universal-guard false-prior pools (Appendix C.2)
FALSE_STAGE1_LINEAR_TYPES: Tuple[int, ...] = (8, 11, 9, 13)
FALSE_STAGE2_UNIVERSAL_12_TYPES: Tuple[int, ...] = (8, 11, 9, 13, 10, 12, 18, 2, 3, 5, 6, 7, 1)
POLYNOMIAL_TRUTH_TYPES: Tuple[int, ...] = (8, 9, 11, 13, 21)

# Complete 6-arm 2x3 factorial arm list + dev-only GraphDisabled diagnostic arms (V6 §0.3)
U6_PRIMARY_ARMS: Tuple[str, ...] = (
    "U6_Tree_NoPrior",
    "U6_Tree_WithPrior",
    "AdaptiveFlat_NoPrior",
    "AdaptiveFlat_WithPrior",
)
U6_MATCHED_ARMS: Tuple[str, ...] = (
    "AdaptiveFlat_NoPrior_MatchedRevision",
    "AdaptiveFlat_WithPrior_MatchedRevision",
)
U6_ALL_ARMS: Tuple[str, ...] = U6_PRIMARY_ARMS + U6_MATCHED_ARMS
U6_V6_DEV_DIAG_ARMS: Tuple[str, ...] = (
    "U6_Tree_NoPrior_GraphDisabled_Diag",
    "U6_Tree_WithPrior_GraphDisabled_Diag",
)
U6_TRACK_A_REGIMES: Tuple[str, ...] = ("P1", "P2", "P3", "P4")
U6_TRACK_B_REGIMES: Tuple[str, ...] = ("P1", "P2", "P3")
U6_V6_TRACK_A_CONDITIONS: Tuple[str, ...] = ("DH_P1", "DH_P2", "DH_P3", "DH_P4", "DL_P1", "EL_P1", "EH_P1")
U6_V6_TRACK_B_CONDITIONS: Tuple[str, ...] = ("TB_DH_P1", "TB_DH_P2", "TB_DH_P3", "TB_EL_P1")
U6_V6_DEV_DIAG_CONDITIONS: Tuple[str, ...] = ("DH_P1", "DH_P2")


_TRACK_A_V6_CORE_EVENTS: Tuple[Tuple[str, str, str, int, bool, str, int], ...] = (
    ("E01_A1_low_abundant", "A1", "low", 27, True, "abundant", 0),
    ("E02_C1_cold_scarce", "C1", "high", 6, False, "cold_start", 0),
    ("E04_B1_protected_abundant", "B1", "high", 27, True, "abundant", 0),
    ("E05_A1_high_aufhebung", "A1", "high", 27, True, "aufhebung", 1),
    ("E06_A1_high_confirm", "A1", "high", 27, True, "abundant", 2),
    ("E07_C2_cold_scarce", "C2", "high", 6, False, "cold_start", 0),
    ("E08_A_post_scarce", "A_post", "high", 6, True, "source_backed_scarce", 0),
    ("E09_N1_scarce", "N1", "high", 6, True, "source_backed_scarce", 0),
    ("E10_N1_abundant", "N1", "high", 27, True, "revocation", 1),
    ("E11_D1_scarce", "D1", "high", 6, True, "source_backed_scarce", 0),
    ("E12_D1_abundant", "D1", "high", 27, True, "revocation", 1),
    ("E13_A_lim_ancestor", "A_lim", "low", 6, True, "ancestor_return", 0),
    ("E14_terminal_check", "B1", "high", 27, True, "terminal", 1),
)

_TRACK_B_V6_CORE_EVENTS: Tuple[Tuple[str, str, str, int, bool, str, int], ...] = (
    ("TB01_A1_low_abundant", "A1", "low", 27, True, "abundant", 0),
    ("TB02_C1_cold_scarce", "C1", "high", 6, False, "cold_start", 0),
    ("TB04_B1_protected_abundant", "B1", "high", 27, True, "abundant", 0),
    ("TB05_A1_high_aufhebung", "A1", "high", 27, True, "aufhebung", 1),
    ("TB06_C2_cold_scarce", "C2", "high", 6, False, "cold_start", 0),
    ("TB07_A_post_scarce", "A_post", "high", 6, True, "source_backed_scarce", 0),
    ("TB08_N1_scarce", "N1", "high", 6, True, "source_backed_scarce", 0),
    ("TB09_N1_abundant", "N1", "high", 27, True, "revocation", 1),
    ("TB10_B1_confirm_abundant", "B1", "high", 27, True, "abundant", 1),
    ("TB11_A_lim_ancestor", "A_lim", "low", 6, True, "ancestor_return", 0),
    ("TB12_terminal_check", "A1", "high", 27, True, "terminal", 2),
)

_TRACK_A_SPECIAL_PROBES: Dict[str, List[Tuple[str, str]]] = {
    "E05_A1_high_aufhebung": [("A1", "high"), ("__SIBLINGS__", "high"), ("B1", "high")],
    "E14_terminal_check": [
        ("A1", "high"),
        ("__SIBLINGS__", "high"),
        ("B1", "high"),
        ("N1", "high"),
        ("D1", "high"),
        ("A_lim", "low"),
    ],
}

_TRACK_B_SPECIAL_PROBES: Dict[str, List[Tuple[str, str]]] = {
    "TB05_A1_high_aufhebung": [("A1", "high"), ("__SIBLINGS__", "high"), ("B1", "high")],
    "TB12_terminal_check": [
        ("A1", "high"),
        ("__SIBLINGS__", "high"),
        ("B1", "high"),
        ("N1", "high"),
        ("A_lim", "low"),
    ],
}

U6_V6_SCHEDULES: Dict[str, Dict[str, object]] = {
    "track_a_high": {
        "load_tag": "high",
        "k_sib": 3,
        "k_dist": 8,
        "pool_phase_a_batch": 6,
        "pool_phase_b_batch": 8,
        "prior_release_events": {"initial": 0, "phase_b_early_oracle": 13, "aufhebung_delayed": 25},
        "core_events": list(_TRACK_A_V6_CORE_EVENTS),
        "special_event_probes": {k: list(v) for k, v in _TRACK_A_SPECIAL_PROBES.items()},
    },
    "track_a_low": {
        "load_tag": "low",
        "k_sib": 1,
        "k_dist": 1,
        "pool_phase_a_batch": 6,
        "pool_phase_b_batch": 8,
        "prior_release_events": {"initial": 0, "phase_b_early_oracle": 4, "aufhebung_delayed": 7},
        "core_events": list(_TRACK_A_V6_CORE_EVENTS),
        "special_event_probes": {k: list(v) for k, v in _TRACK_A_SPECIAL_PROBES.items()},
    },
    "track_b_high": {
        "load_tag": "high",
        "k_sib": 3,
        "k_dist": 5,
        "pool_phase_a_batch": 6,
        "pool_phase_b_batch": 8,
        "prior_release_events": {"initial": 0, "phase_b_early_oracle": 10, "aufhebung_delayed": 19},
        "core_events": list(_TRACK_B_V6_CORE_EVENTS),
        "special_event_probes": {k: list(v) for k, v in _TRACK_B_SPECIAL_PROBES.items()},
    },
    "track_b_low": {
        "load_tag": "low",
        "k_sib": 1,
        "k_dist": 1,
        "pool_phase_a_batch": 6,
        "pool_phase_b_batch": 8,
        "prior_release_events": {"initial": 0, "phase_b_early_oracle": 4, "aufhebung_delayed": 7},
        "core_events": list(_TRACK_B_V6_CORE_EVENTS),
        "special_event_probes": {k: list(v) for k, v in _TRACK_B_SPECIAL_PROBES.items()},
    },
}


def manifest_dict() -> Dict[str, object]:
    """Return complete canonical JSON-serializable manifest representation covering ALL
    frozen protocol constants, 23-type catalog, Track-A/B generators, full event schedules,
    and disjoint seed schedules."""
    def _ser_gen(g: MechanismGenSpec) -> Dict[str, object]:
        return {
            "type_id": g.type_id,
            "high_box": [list(b) for b in g.high_box],
            "high_box_str": [list(b) for b in g.high_box_str],
            "param_ranges": [list(r) for r in g.param_ranges],
            "signed_param_indices": list(g.signed_param_indices),
            "coupled_id": g.coupled_id,
            "low_type_id": g.low_type_id,
            "low_active_role_pos": g.low_active_role_pos,
            "low_box": [list(b) for b in g.low_box] if g.low_box is not None else None,
            "low_box_str": [list(b) for b in g.low_box_str] if g.low_box_str is not None else None,
        }

    def _ser_event(e: EventSpec) -> Dict[str, object]:
        return {
            "event_id": e.event_id,
            "target_domain": e.target_domain,
            "support_regime": e.support_regime,
            "batch_size": e.batch_size,
            "allow_active_queries": e.allow_active_queries,
            "probe_domains": [list(p) for p in e.probe_domains],
            "subset_tag": e.subset_tag,
        }

    return {
        "spec_version": U6_SPEC_VERSION,
        "constants": {
            "tol": U6_TOL,
            "eps_valid": U6_EPS_VALID,
            "false_cert_sq": [U6_FALSE_CERT_SQ_NUM, U6_FALSE_CERT_SQ_DEN],
            "huber_delta": U6_HUBER_DELTA,
            "tau_mdl_bits": U6_TAU_MDL_BITS,
            "cp_alpha": U6_CP_ALPHA,
            "cp_p0": U6_CP_P0,
            "emp_rms_screen_mult": U6_EMP_RMS_SCREEN_MULT,
            "ridge_lambda0": U6_RIDGE_LAMBDA0,
            "guard_min": U6_GUARD_MIN,
            "guard_max": U6_GUARD_MAX,
            "guard_step": U6_GUARD_STEP,
            "guard_levels": U6_GUARD_LEVELS,
            "param_step": U6_PARAM_STEP,
        },
        "budgets": {
            "max_solves": U6_MAX_SOLVES_PER_EVENT,
            "max_candidate_evals": U6_MAX_CANDIDATE_EVALS_PER_EVENT,
            "max_screen_evals": U6_MAX_SCREEN_EVALS_PER_EVENT,
            "max_auxiliary_evals": U6_MAX_AUXILIARY_EVALS_PER_EVENT,
            "max_surrogate_fg_per_solve": U6_MAX_SURROGATE_FG_PER_SOLVE,
            "phase1_active_refit_cap": U6_PHASE1_ACTIVE_REFIT_CAP,
            "phase1_active_refit_screen_top_k": U6_PHASE1_ACTIVE_REFIT_SCREEN_TOP_K,
            "phase1_tier1_cap": U6_PHASE1_TIER1_CAP,
            "phase1_cap": U6_PHASE1_SOLVE_CAP,
            "phase2_prior_cap": U6_PHASE2_PRIOR_SOLVE_CAP,
            "retro_reserve": [U6_RETRO_RESERVE_SOLVES, U6_RETRO_RESERVE_CAND_EVALS, U6_RETRO_RESERVE_AUX_EVALS],
            "retro_max_targets": U6_RETRO_MAX_TARGETS,
            "retro_max_screen_domains": U6_RETRO_MAX_SCREEN_DOMAINS,
            "retro_mdl_improve_bits": U6_RETRO_MDL_IMPROVE_BITS,
            "max_active_queries": U6_MAX_ACTIVE_QUERIES_PER_LINEAGE,
            "max_active_query_rows": U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE,
        },
        "arms": {
            "primary_arms": list(U6_PRIMARY_ARMS),
            "matched_arms": list(U6_MATCHED_ARMS),
            "all_6_arms": list(U6_ALL_ARMS),
            "dev_diag_arms": list(U6_V6_DEV_DIAG_ARMS),
        },
        "v6_conditions": {
            "track_a": list(U6_V6_TRACK_A_CONDITIONS),
            "track_b": list(U6_V6_TRACK_B_CONDITIONS),
            "dev_diag": list(U6_V6_DEV_DIAG_CONDITIONS),
            "dev_n": U6_V6_DEV_N,
            "conf_track_a_n": U6_V6_CONF_TRACK_A_N,
            "conf_track_b_n": U6_V6_CONF_TRACK_B_N,
            "namespaces": list(U6_V6_NAMESPACES),
        },
        "v6_schedules": U6_V6_SCHEDULES,
        "catalog": [
            {
                "id": t.type_id,
                "name": t.name,
                "tier": t.tier,
                "arity": t.arity,
                "n_skel": t.n_skeletons,
                "params": [(p.name, p.lo_milli, p.hi_milli, p.bit_width) for p in t.params],
                "guard": t.guard_kind,
                "swap": t.swap_kind,
                "n_restarts": t.n_restarts,
                "shape_indices": list(t.shape_param_indices),
                "fresh_L": t.fresh_singleton_bits,
            }
            for t in U6_CATALOG_TYPES
        ],
        "track_a_gen_specs": {str(tid): _ser_gen(TRACK_A_GEN_SPECS[tid]) for tid in sorted(TRACK_A_GEN_SPECS)},
        "track_a_coupled_type_ids": list(TRACK_A_COUPLED_TYPE_IDS),
        "track_a_noncoupled_type_ids": list(TRACK_A_NONCOUPLED_TYPE_IDS),
        "track_a_sym_pool_type_ids": list(TRACK_A_SYM_POOL_TYPE_IDS),
        "track_b_gen_specs": {tb_id: _ser_gen(TRACK_B_GEN_SPECS[tb_id]) for tb_id in TRACK_B_IDS},
        "legacy_v5_track_a_events": [_ser_event(e) for e in TRACK_A_EVENTS],
        "legacy_v5_track_b_events": [_ser_event(e) for e in TRACK_B_EVENTS],
        "false_pools": {
            "stage1_linear": list(FALSE_STAGE1_LINEAR_TYPES),
            "stage2_universal": list(FALSE_STAGE2_UNIVERSAL_12_TYPES),
            "polynomial_truths": list(POLYNOMIAL_TRUTH_TYPES),
        },
        "seeds": {
            "smoke_a": U6_SMOKE_TRACK_A_SEED,
            "smoke_b": U6_SMOKE_TRACK_B_SEED,
            "calib_t1": list(U6_CALIB_TIER1_SEEDS),
            "unit_g0": list(U6_UNIT_G0_SEEDS),
            "retired_v5_dev": list(U6_V5_DEV_SEEDS),
            "retired_v5_conf_a": list(U6_V5_RETIRED_CONF_TRACK_A_SEEDS),
            "retired_v5_conf_b": list(U6_V5_RETIRED_CONF_TRACK_B_SEEDS),
        },
    }


def manifest_sha256() -> str:
    payload = json.dumps(manifest_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
