"""Two Genuinely Distinct, 100% Actual-Contract-Sound Continual Hegel Task Families (C0 + C3).

Both families plug cleanly into the SAME `CertifiedRefutationScreener` interface with ZERO RBF heuristics,
ZERO floating-point proxy bounds, ZERO ill-typed syntax junk, and independently checkable proof witnesses:

  1. Family 1 (`ScientificInvariantHegel`, 4D real-valued symbolic scientific revision):
       - 48 well-formed 4D symbolic templates (`x0, x1, x2, x3`) x 4 Hegel operators = 192 actions/step.
       - Actual contract V_{Gamma_t}: requires BOTH `train_rmse <= tol` on `X_contract` AND
         `holdout_rmse <= tol` on unseen `X_holdout` AND hard `GlobalConsistencyGate` historical
         obligation retention (`RMSE <= tol_ob` on ALL affected obligations, 0 violations permitted!).
       - Sound Proof Providers (ZERO RBF, dimension-agnostic):
           * `InvariantProjectionProvider`: Exact orthogonal projection lower bound
             `L_T(y) = (1/n) ||P_{row(M_T)} y||_2^2 > (tol + eps_fp)^2` for exact AST linear
             identities `M_T z = 0` (mirror symmetry, variable independence, 2x2 factorial additivity)
             evaluated strictly on actual contract / historical obligation matrices!
           * `ObligationTriangleProvider`: Exact Euclidean triangle inequality on shared contract
             points between current batch and affected historical obligations `omega in Omega_val`
             (refutes single-law `LocalRefit` / `GlobalReplace` when `||y_new - y_ob||_2 > tol_new*sqrt(n_new) + tol_ob*sqrt(n_ob)`!).

  2. Family 2 (`TypedEffectProgramHegel`, 100% discrete non-numeric typed/effect program revision):
       - 48 syntactically & base-type valid 2-stage integer dataflow pipelines x 4 Hegel operators = 192 actions/step.
       - ZERO floats, ZERO 2D/4D coordinates, ZERO RBF!
       - Actual contract V_{Gamma_t}: concrete I/O tests (`contract_io` + unseen `holdout_io`),
         allowed effect set `allowed_effects`, and hard `GlobalConsistencyGate` regression retention
         across all affected historical obligations!
       - Sound Proof Providers:
           * `EffectAndAbstractDomainProvider`: Exact static effect-set inclusion, global range bounds,
             non-negativity, exact integer parity, and monotonicity abstract interpretation (NEVER runs
             concrete `P(x)` on test inputs — pure O(1) symbolic abstract semantics!).
           * `ProgramObligationConflictProvider`: Exact deterministic input-output point contradiction
             `(x0 -> y0)` vs `(x0 -> y1)` with `y0 != y1` between current contract and affected
             historical obligations (refutes unguarded `LocalPatch` / `GlobalRefactor`!).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import math
import struct
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from .certified_refutation_screen import (
    CHECKER_SEMANTIC_VERSION,
    CertifiedRefutationScreener,
    RefutationVerdict,
)


# ===========================================================================
# SHARED STRUCTURAL ACTION & GATE RESULT CONTRACTS
# ===========================================================================

@dataclass(frozen=True)
class CertifiedAction:
    operator: str
    template_id: str

    @property
    def action_key(self) -> Tuple[str, str]:
        return (self.operator, self.template_id)

    @property
    def digest(self) -> str:
        return f"{self.operator}:{self.template_id}"


@dataclass
class CertifiedGateResult:
    action: CertifiedAction
    gate_passed: bool
    fail_reason: str            # "ok", "ineligible", "contract_fail", "holdout_fail", "retention_gate_fail"
    new_batch_error: float      # RMSE for Family 1, fail-fraction for Family 2
    objective_j: float
    verify_calls: int           # exact count of contract/holdout + historical obligation checks
    proposed_state: Optional[Any]


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ===========================================================================
# TASK FAMILY 1: ScientificInvariantHegel (4D Real-Valued Symbolic Physics, ZERO RBF!)
# ===========================================================================

@dataclass(frozen=True)
class SciTemplate4D:
    template_id: str
    basis_names: Tuple[str, ...]
    # Exact symbolic algebraic invariants over ALL (x0, x1, x2, x3) in R^4 & ALL theta in R^k:
    is_even_all: bool     # f(-x) == +f(x)
    is_odd_all: bool      # f(-x) == -f(x)
    is_even_x0: bool      # f(-x0, x1, x2, x3) == +f(x)
    is_odd_x0: bool       # f(-x0, x1, x2, x3) == -f(x)
    indep_x1: bool        # independent of x1
    indep_x2: bool        # independent of x2
    indep_x3: bool        # independent of x3
    additive_x0_x1: bool  # f(x0, x1, x2, x3) == g(x0, x2, x3) + h(x1, x2, x3)
    family_tag: str       # "poly", "trig", "sat", "exp"
    complexity_k: int

    def eval_design(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        x0, x1, x2, x3 = X64[:, 0], X64[:, 1], X64[:, 2], X64[:, 3]
        cols: List[np.ndarray] = []
        for b in self.basis_names:
            if b == "1":
                cols.append(np.ones_like(x0))
            elif b == "x0":
                cols.append(x0)
            elif b == "x1":
                cols.append(x1)
            elif b == "x2":
                cols.append(x2)
            elif b == "x3":
                cols.append(x3)
            elif b == "x0^2":
                cols.append(x0 * x0)
            elif b == "x1^2":
                cols.append(x1 * x1)
            elif b == "x2^2":
                cols.append(x2 * x2)
            elif b == "x3^2":
                cols.append(x3 * x3)
            elif b == "x0^3":
                cols.append(x0 * x0 * x0)
            elif b == "x0*x1":
                cols.append(x0 * x1)
            elif b == "x0*x2":
                cols.append(x0 * x2)
            elif b == "x1*x3":
                cols.append(x1 * x3)
            elif b == "x0*x1*x2":
                cols.append(x0 * x1 * x2)
            elif b == "tanh(x0)":
                cols.append(np.tanh(x0))
            elif b == "tanh(x0)*x1":
                cols.append(np.tanh(x0) * x1)
            elif b == "sin(2*x0)":
                cols.append(np.sin(2.0 * x0))
            elif b == "cos(2*x0)":
                cols.append(np.cos(2.0 * x0))
            elif b == "sin(2*x0)*x1":
                cols.append(np.sin(2.0 * x0) * x1)
            elif b == "cos(2*x0)*x1":
                cols.append(np.cos(2.0 * x0) * x1)
            elif b == "exp(-x0^2)":
                cols.append(np.exp(-(x0 * x0)))
            elif b == "x0*exp(-0.5*x0^2)":
                cols.append(x0 * np.exp(-0.5 * x0 * x0))
            elif b == "exp(-x0^2)*x1":
                cols.append(np.exp(-(x0 * x0)) * x1)
            elif b == "exp(-x0^2)*x2":
                cols.append(np.exp(-(x0 * x0)) * x2)
            elif b == "1/(1+x0^2)":
                cols.append(1.0 / (1.0 + x0 * x0))
            elif b == "x0/(1+x0^2)":
                cols.append(x0 / (1.0 + x0 * x0))
            else:
                raise ValueError(f"Unknown 4D basis {b}")
        return np.column_stack(cols).astype(np.float64)


# Exact analytical algebraic properties of every 4D basis term over ALL (x0, x1, x2, x3) in R^4:
# (even_all, odd_all, even_x0, odd_x0, indep_x1, indep_x2, indep_x3, additive_x0_x1)
_SCI4D_BASIS_PROPS: Dict[str, Tuple[bool, bool, bool, bool, bool, bool, bool, bool]] = {
    "1":                 (True,  False, True,  False, True,  True,  True,  True),
    "x0":                (False, True,  False, True,  True,  True,  True,  True),
    "x1":                (False, True,  True,  False, False, True,  True,  True),
    "x2":                (False, True,  True,  False, True,  False, True,  True),
    "x3":                (False, True,  True,  False, True,  True,  False, True),
    "x0^2":              (True,  False, True,  False, True,  True,  True,  True),
    "x1^2":              (True,  False, True,  False, False, True,  True,  True),
    "x2^2":              (True,  False, True,  False, True,  False, True,  True),
    "x3^2":              (True,  False, True,  False, True,  True,  False, True),
    "x0^3":              (False, True,  False, True,  True,  True,  True,  True),
    "x0*x1":             (True,  False, False, True,  False, True,  True,  False),
    "x0*x2":             (True,  False, False, True,  True,  False, True,  True),
    "x1*x3":             (True,  False, True,  False, False, True,  False, True),
    "x0*x1*x2":          (False, True,  False, True,  False, False, True,  False),
    "tanh(x0)":          (False, True,  False, True,  True,  True,  True,  True),
    "tanh(x0)*x1":       (True,  False, False, True,  False, True,  True,  False),
    "sin(2*x0)":         (False, True,  False, True,  True,  True,  True,  True),
    "cos(2*x0)":         (True,  False, True,  False, True,  True,  True,  True),
    "sin(2*x0)*x1":      (True,  False, False, True,  False, True,  True,  False),
    "cos(2*x0)*x1":      (False, True,  True,  False, False, True,  True,  False),
    "exp(-x0^2)":        (True,  False, True,  False, True,  True,  True,  True),
    "x0*exp(-0.5*x0^2)": (False, True,  False, True,  True,  True,  True,  True),
    "exp(-x0^2)*x1":     (False, True,  True,  False, False, True,  True,  False),
    "exp(-x0^2)*x2":     (False, True,  True,  False, True,  False, True,  True),
    "1/(1+x0^2)":        (True,  False, True,  False, True,  True,  True,  True),
    "x0/(1+x0^2)":       (False, True,  False, True,  True,  True,  True,  True),
}


def _build_sci4d_catalog() -> List[SciTemplate4D]:
    specs: List[Tuple[str, Tuple[str, ...], str]] = [
        # --- Poly 4D (12) ---
        ("p4_odd_x0", ("x0", "x0^3"), "poly"),
        ("p4_even_x0", ("1", "x0^2"), "poly"),
        ("p4_odd_add_x1", ("x0", "x1", "x0^3"), "poly"),
        ("p4_even_add_x1", ("1", "x0^2", "x1^2"), "poly"),
        ("p4_odd_add_x2", ("x0", "x2"), "poly"),
        ("p4_even_add_x2", ("1", "x0^2", "x2^2"), "poly"),
        ("p4_odd_add_x3", ("x0", "x3"), "poly"),
        ("p4_even_add_x3", ("1", "x0^2", "x3^2"), "poly"),
        ("p4_bilin_01", ("x0*x1", "x0^2"), "poly"),
        ("p4_bilin_01_odd", ("x0", "x0*x1"), "poly"),
        ("p4_trilin_012", ("x0", "x0*x1*x2"), "poly"),
        ("p4_mix_0123", ("1", "x0", "x1", "x2", "x3"), "poly"),
        # --- Sat 4D (12) ---
        ("s4_odd_x0", ("tanh(x0)",), "sat"),
        ("s4_odd_rat", ("x0/(1+x0^2)",), "sat"),
        ("s4_even_x0", ("1", "1/(1+x0^2)"), "sat"),
        ("s4_odd_add_x1", ("tanh(x0)", "x1"), "sat"),
        ("s4_even_add_x1", ("1/(1+x0^2)", "x1^2"), "sat"),
        ("s4_odd_add_x2", ("tanh(x0)", "x2"), "sat"),
        ("s4_even_add_x2", ("1/(1+x0^2)", "x2^2"), "sat"),
        ("s4_odd_add_x3", ("tanh(x0)", "x3"), "sat"),
        ("s4_even_add_x3", ("1/(1+x0^2)", "x3^2"), "sat"),
        ("s4_bilin_01", ("tanh(x0)*x1", "1/(1+x0^2)"), "sat"),
        ("s4_bilin_01_x0", ("tanh(x0)", "tanh(x0)*x1"), "sat"),
        ("s4_mix_023", ("1", "tanh(x0)", "x0*x2", "x1*x3"), "sat"),
        # --- Trig 4D (12) ---
        ("t4_odd_x0", ("sin(2*x0)",), "trig"),
        ("t4_even_x0", ("1", "cos(2*x0)"), "trig"),
        ("t4_odd_add_x1", ("sin(2*x0)", "x1"), "trig"),
        ("t4_even_add_x1", ("cos(2*x0)", "x1^2"), "trig"),
        ("t4_odd_add_x2", ("sin(2*x0)", "x2"), "trig"),
        ("t4_even_add_x2", ("cos(2*x0)", "x2^2"), "trig"),
        ("t4_odd_add_x3", ("sin(2*x0)", "x3"), "trig"),
        ("t4_even_add_x3", ("cos(2*x0)", "x3^2"), "trig"),
        ("t4_bilin_sin01", ("sin(2*x0)*x1", "cos(2*x0)"), "trig"),
        ("t4_bilin_cos01", ("cos(2*x0)*x1", "sin(2*x0)"), "trig"),
        ("t4_mix_01", ("1", "sin(2*x0)", "cos(2*x0)", "x1"), "trig"),
        ("t4_mix_023", ("sin(2*x0)", "x0*x2", "x3"), "trig"),
        # --- Exp 4D (12) ---
        ("e4_odd_x0", ("x0*exp(-0.5*x0^2)",), "exp"),
        ("e4_even_x0", ("exp(-x0^2)",), "exp"),
        ("e4_even_c_x0", ("1", "exp(-x0^2)"), "exp"),
        ("e4_odd_add_x1", ("x0*exp(-0.5*x0^2)", "x1"), "exp"),
        ("e4_even_add_x1", ("exp(-x0^2)", "x1^2"), "exp"),
        ("e4_odd_add_x2", ("x0*exp(-0.5*x0^2)", "x2"), "exp"),
        ("e4_even_add_x2", ("exp(-x0^2)", "x2^2"), "exp"),
        ("e4_odd_add_x3", ("x0*exp(-0.5*x0^2)", "x3"), "exp"),
        ("e4_even_add_x3", ("exp(-x0^2)", "x3^2"), "exp"),
        ("e4_bilin_01", ("exp(-x0^2)*x1", "x0*exp(-0.5*x0^2)"), "exp"),
        ("e4_bilin_02", ("exp(-x0^2)*x2", "x0"), "exp"),
        ("e4_mix_012", ("1", "exp(-x0^2)", "x0*x1", "x2"), "exp"),
    ]
    out: List[SciTemplate4D] = []
    for tid, basis, fam in specs:
        ps = [_SCI4D_BASIS_PROPS[b] for b in basis]
        out.append(
            SciTemplate4D(
                template_id=tid,
                basis_names=basis,
                is_even_all=all(p[0] for p in ps),
                is_odd_all=all(p[1] for p in ps),
                is_even_x0=all(p[2] for p in ps),
                is_odd_x0=all(p[3] for p in ps),
                indep_x1=all(p[4] for p in ps),
                indep_x2=all(p[5] for p in ps),
                indep_x3=all(p[6] for p in ps),
                additive_x0_x1=all(p[7] for p in ps),
                family_tag=fam,
                complexity_k=len(basis),
            )
        )
    return out


SCI4D_CATALOG: List[SciTemplate4D] = _build_sci4d_catalog()
SCI4D_BY_ID: Dict[str, SciTemplate4D] = {t.template_id: t for t in SCI4D_CATALOG}
SCI4D_OPS: Tuple[str, ...] = ("LocalRefit", "GlobalReplace", "AufhebungSplit", "CrossDomainUnify")
SCI4D_ACTIONS: List[CertifiedAction] = [
    CertifiedAction(op, t.template_id) for op in SCI4D_OPS for t in SCI4D_CATALOG
]


@dataclass
class SciFittedLaw:
    template_id: str
    weights: np.ndarray
    scope_guard: str = "global"

    def predict(self, X: np.ndarray) -> np.ndarray:
        return SCI4D_BY_ID[self.template_id].eval_design(X) @ self.weights

    def mdl_bits(self) -> float:
        return 6.0 + 4.5 * len(self.weights) + (2.0 if self.scope_guard != "global" else 0.0)


@dataclass
class SciDomainModel:
    domain_id: str
    ancestor_group: str
    base_law: SciFittedLaw
    high_field_law: Optional[SciFittedLaw] = None
    split_threshold: float = 1.10

    def predict(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        if self.high_field_law is None:
            return self.base_law.predict(X64)
        m_hi = np.abs(X64[:, 0]) > float(self.split_threshold)
        out = self.base_law.predict(X64)
        if np.any(m_hi):
            out[m_hi] = self.high_field_law.predict(X64[m_hi])
        return out

    def mdl_bits(self) -> float:
        return self.base_law.mdl_bits() + (self.high_field_law.mdl_bits() if self.high_field_law is not None else 0.0)


@dataclass
class SciPairedIndexMap:
    """Exact disjoint point-index pairs inside a contract matrix X (verified by exact coordinate equality!)."""
    mirror_all: Tuple[Tuple[int, int], ...]    # X[j] == -X[i]
    mirror_x0: Tuple[Tuple[int, int], ...]     # X[j] == (-x0, x1, x2, x3)
    ctrl_x1: Tuple[Tuple[int, int], ...]       # differs ONLY in x1
    ctrl_x2: Tuple[Tuple[int, int], ...]       # differs ONLY in x2
    ctrl_x3: Tuple[Tuple[int, int], ...]       # differs ONLY in x3
    rect_01: Tuple[Tuple[int, int, int, int], ...]  # exact 2x2 rectangle in (x0, x1) at fixed (x2, x3)


def discover_exact_pairs(X: np.ndarray) -> SciPairedIndexMap:
    """Discover disjoint exact algebraic probe pairs purely from coordinates of X (zero target/label access!)."""
    n = len(X)
    # Use rounded exact bit-key for fast O(n) exact matching, then verify exact floating equality `np.array_equal`!
    def _k(row: np.ndarray) -> Tuple[float, float, float, float]:
        return (float(row[0]), float(row[1]), float(row[2]), float(row[3]))

    # Mirror all: X[j] == -X[i]
    used_m = set()
    mirror_all: List[Tuple[int, int]] = []
    pos_map: Dict[Tuple[float, float, float, float], List[int]] = {}
    for i in range(n):
        pos_map.setdefault(_k(X[i]), []).append(i)
    for i in range(n):
        if i in used_m:
            continue
        neg_k = _k(-X[i])
        for j in pos_map.get(neg_k, ()):
            if j > i and j not in used_m and np.array_equal(X[j], -X[i]):
                mirror_all.append((i, j))
                used_m.add(i); used_m.add(j)
                break

    # Mirror x0: X[j] == (-x0, x1, x2, x3)
    used_mx0 = set()
    mirror_x0: List[Tuple[int, int]] = []
    for i in range(n):
        if i in used_mx0:
            continue
        alt = X[i].copy(); alt[0] = -alt[0]
        for j in pos_map.get(_k(alt), ()):
            if j > i and j not in used_mx0 and np.array_equal(X[j], alt):
                mirror_x0.append((i, j))
                used_mx0.add(i); used_mx0.add(j)
                break

    # Controlled single-variable pairs for x1, x2, x3
    ctrls: Dict[int, List[Tuple[int, int]]] = {1: [], 2: [], 3: []}
    for v in (1, 2, 3):
        by_fixed: Dict[Tuple[float, float, float], List[int]] = {}
        for i in range(n):
            fk = tuple(float(X[i, c]) for c in range(4) if c != v)
            by_fixed.setdefault(fk, []).append(i)
        used_v = set()
        for idxs in by_fixed.values():
            if len(idxs) < 2:
                continue
            for a_i in range(len(idxs)):
                i = idxs[a_i]
                if i in used_v:
                    continue
                for b_i in range(a_i + 1, len(idxs)):
                    j = idxs[b_i]
                    if j not in used_v and X[i, v] != X[j, v]:
                        ctrls[v].append((i, j))
                        used_v.add(i); used_v.add(j)
                        break

    # Exact 2x2 rectangles in (x0, x1) at identical (x2, x3)
    by_23: Dict[Tuple[float, float], List[int]] = {}
    for i in range(n):
        by_23.setdefault((float(X[i, 2]), float(X[i, 3])), []).append(i)
    used_r = set()
    rect_01: List[Tuple[int, int, int, int]] = []
    for idxs in by_23.values():
        if len(idxs) < 4:
            continue
        pt_map = {(float(X[i, 0]), float(X[i, 1])): i for i in idxs}
        xs0 = sorted({float(X[i, 0]) for i in idxs})
        xs1 = sorted({float(X[i, 1]) for i in idxs})
        for ia in range(len(xs0)):
            for ib in range(ia + 1, len(xs0)):
                for ja in range(len(xs1)):
                    for jb in range(ja + 1, len(xs1)):
                        p00 = pt_map.get((xs0[ia], xs1[ja]))
                        p11 = pt_map.get((xs0[ib], xs1[jb]))
                        p01 = pt_map.get((xs0[ia], xs1[jb]))
                        p10 = pt_map.get((xs0[ib], xs1[ja]))
                        if None not in (p00, p11, p01, p10):
                            quad = (p00, p11, p01, p10)
                            if len(set(quad)) == 4 and not any(q in used_r for q in quad):
                                rect_01.append(quad)
                                used_r.update(quad)

    return SciPairedIndexMap(
        mirror_all=tuple(mirror_all),
        mirror_x0=tuple(mirror_x0),
        ctrl_x1=tuple(ctrls[1]),
        ctrl_x2=tuple(ctrls[2]),
        ctrl_x3=tuple(ctrls[3]),
        rect_01=tuple(rect_01),
    )


@dataclass
class SciObligation:
    obs_id: str
    domain_id: str
    ancestor_group: str
    X_contract: np.ndarray
    y_contract: np.ndarray
    X_holdout: np.ndarray
    y_holdout: np.ndarray
    tol_rmse: float
    pairs: SciPairedIndexMap
    is_low_field: bool


@dataclass
class SciTheoryState:
    domains: Dict[str, SciDomainModel] = field(default_factory=dict)
    obligations: List[SciObligation] = field(default_factory=list)
    version: int = 0

    def clone(self) -> "SciTheoryState":
        return deepcopy(self)

    def predict(self, domain_id: str, X: np.ndarray) -> Optional[np.ndarray]:
        dm = self.domains.get(domain_id)
        return None if dm is None else dm.predict(X)

    def domain_obligations(self, domain_id: str) -> List[SciObligation]:
        return [ob for ob in self.obligations if ob.domain_id == domain_id]

    def group_obligations(self, ancestor_group: str) -> List[SciObligation]:
        return [ob for ob in self.obligations if ob.ancestor_group == ancestor_group]

    def total_mdl_bits(self) -> float:
        seen = set()
        bits = 0.0
        for dm in self.domains.values():
            bits += dm.mdl_bits()
            if dm.ancestor_group in seen:
                bits -= 4.0
            seen.add(dm.ancestor_group)
        return max(0.0, bits)


@dataclass
class SciContractBatch:
    obs_id: str
    step_index: int
    domain_id: str
    ancestor_group: str
    X_contract: np.ndarray      # actual contract training + necessary verification points!
    y_contract: np.ndarray
    X_holdout: np.ndarray       # unseen validation holdout points (never read by screener/policy!)
    y_holdout: np.ndarray
    tol_rmse: float
    split_threshold: float
    is_scarce: bool
    is_high_field_shift: bool
    pairs_global: SciPairedIndexMap
    pairs_hi: SciPairedIndexMap
    hi_indices: np.ndarray      # indices in X_contract with |x0| > split_threshold
    contract_version: str


@dataclass
class SciProbe:
    probe_id: str
    domain_id: str
    X: np.ndarray
    y_true: np.ndarray
    tol_rmse: float
    is_limiting_case: bool


@dataclass
class SciWorld:
    world_id: str
    regime: str
    seed: int
    batches: List[SciContractBatch]
    probes: List[SciProbe]


def _fit_sci4d_ridge(
    tid: str, X: np.ndarray, y: np.ndarray, *, l2: float = 1e-3, scope_guard: str = "global",
    prior_weights: Optional[np.ndarray] = None, prior_l2: float = 0.0,
) -> SciFittedLaw:
    Phi = SCI4D_BY_ID[tid].eval_design(X)
    k = Phi.shape[1]
    A = Phi.T @ Phi + (l2 + prior_l2) * np.eye(k)
    b = Phi.T @ y
    if prior_weights is not None and len(prior_weights) == k and prior_l2 > 0.0:
        b = b + prior_l2 * prior_weights
    w = np.linalg.solve(A, b)
    return SciFittedLaw(template_id=tid, weights=w, scope_guard=scope_guard)


def _sci_hi_indices(X: np.ndarray, split_threshold: float) -> np.ndarray:
    """Derive exact high-field indices strictly in binary64 from (X, float(split_threshold))."""
    if len(X) == 0:
        return np.zeros((0,), dtype=np.int64)
    X64 = np.asarray(X, dtype=np.float64)
    return np.where(np.abs(X64[:, 0]) > float(split_threshold))[0]


def _sci_overwritten_obligations(state: SciTheoryState, domain_id: str, ancestor_group: str, op: str) -> List[SciObligation]:
    """Exact set of historical obligations whose domain model is completely replaced by a single global base_law."""
    if op == "GlobalReplace":
        overwritten = {domain_id} | {did for did, d in state.domains.items() if d.ancestor_group == ancestor_group}
        return [ob for ob in state.obligations if ob.domain_id in overwritten]
    if op in ("LocalRefit", "CrossDomainUnify"):
        return [ob for ob in state.obligations if ob.domain_id == domain_id]
    return []


def sci4d_is_eligible(state: SciTheoryState, batch: SciContractBatch, action: CertifiedAction) -> bool:
    existing = state.domains.get(batch.domain_id)
    siblings = [d for did, d in state.domains.items() if did != batch.domain_id and d.ancestor_group == batch.ancestor_group]
    tmpl = SCI4D_BY_ID[action.template_id]
    if action.operator == "AufhebungSplit":
        hi_idx = _sci_hi_indices(batch.X_contract, batch.split_threshold)
        return existing is not None and len(hi_idx) >= max(3, tmpl.complexity_k)
    if action.operator == "CrossDomainUnify":
        return any(s.base_law.template_id == action.template_id for s in siblings)
    if action.operator == "GlobalReplace":
        return bool(siblings or existing is not None)
    return True


def sci4d_evaluate_gate(state: SciTheoryState, batch: SciContractBatch, action: CertifiedAction) -> CertifiedGateResult:
    """Actual expensive verifier V_{Gamma_t} for Family 1:
      1. Fit on X_contract (for AufhebungSplit: fit hi_law on X_contract[hi_indices], keep existing.base_law),
      2. Check ACTUAL CONTRACT RMSE on X_contract <= tol_rmse,
      3. Check unseen X_holdout RMSE <= tol_rmse,
      4. Check HARD GlobalConsistencyGate on ALL affected historical obligations (BOTH X_contract & X_holdout <= tol_ob)!
    """
    dom, grp, op, tid = batch.domain_id, batch.ancestor_group, action.operator, action.template_id
    existing = state.domains.get(dom)
    siblings = [d for did, d in state.domains.items() if did != dom and d.ancestor_group == grp]
    if not sci4d_is_eligible(state, batch, action):
        return CertifiedGateResult(action, False, "ineligible", 99.0, 99.0, 1, None)

    cand_state = state.clone()
    verif_calls = 1
    if op == "LocalRefit":
        l2 = 2e-2 if batch.is_scarce else 1e-3
        law = _fit_sci4d_ridge(tid, batch.X_contract, batch.y_contract, l2=l2)
        cand_state.domains[dom] = SciDomainModel(dom, grp, base_law=law, split_threshold=batch.split_threshold)
        affected = _sci_overwritten_obligations(state, dom, grp, op)
    elif op == "GlobalReplace":
        l2 = 1e-2 if batch.is_scarce else 1e-3
        law = _fit_sci4d_ridge(tid, batch.X_contract, batch.y_contract, l2=l2)
        cand_state.domains[dom] = SciDomainModel(dom, grp, base_law=law, split_threshold=batch.split_threshold)
        for sib in siblings:
            cand_state.domains[sib.domain_id] = SciDomainModel(sib.domain_id, grp, base_law=law, split_threshold=batch.split_threshold)
        affected = _sci_overwritten_obligations(state, dom, grp, op)
    elif op == "AufhebungSplit":
        assert existing is not None
        hi_idx = _sci_hi_indices(batch.X_contract, batch.split_threshold)
        hi_law = _fit_sci4d_ridge(
            tid, batch.X_contract[hi_idx], batch.y_contract[hi_idx],
            l2=2e-3, scope_guard="high_field",
        )
        cand_state.domains[dom] = SciDomainModel(
            dom, grp, base_law=deepcopy(existing.base_law), high_field_law=hi_law, split_threshold=batch.split_threshold,
        )
        affected = state.domain_obligations(dom)
    elif op == "CrossDomainUnify":
        donor = [s.base_law for s in siblings if s.base_law.template_id == tid][0]
        law = _fit_sci4d_ridge(tid, batch.X_contract, batch.y_contract, l2=1e-3, prior_weights=donor.weights, prior_l2=0.35)
        cand_state.domains[dom] = SciDomainModel(dom, grp, base_law=law, split_threshold=batch.split_threshold)
        affected = _sci_overwritten_obligations(state, dom, grp, op)
    else:
        raise ValueError(op)

    # 1. Actual contract fit verification on X_contract (necessary condition of V_{Gamma_t}!)
    c_rmse = _rmse(batch.y_contract, cand_state.domains[dom].predict(batch.X_contract))
    if not np.isfinite(c_rmse) or c_rmse > batch.tol_rmse:
        return CertifiedGateResult(action, False, "contract_fail", c_rmse, 99.0, verif_calls, None)

    # 2. Unseen internal holdout verification
    h_rmse = _rmse(batch.y_holdout, cand_state.domains[dom].predict(batch.X_holdout))
    if not np.isfinite(h_rmse) or h_rmse > batch.tol_rmse:
        return CertifiedGateResult(action, False, "holdout_fail", h_rmse, 99.0, verif_calls, None)

    # 3. HARD GlobalConsistencyGate historical retention across all affected obligations
    for ob in affected:
        verif_calls += 1
        dm_ob = cand_state.domains[ob.domain_id]
        r_c = _rmse(ob.y_contract, dm_ob.predict(ob.X_contract))
        r_h = _rmse(ob.y_holdout, dm_ob.predict(ob.X_holdout))
        if (not np.isfinite(r_c)) or (not np.isfinite(r_h)) or r_c > ob.tol_rmse or r_h > ob.tol_rmse:
            return CertifiedGateResult(action, False, "retention_gate_fail", h_rmse, 99.0, verif_calls, None)

    cand_state.obligations.append(
        SciObligation(
            obs_id=batch.obs_id,
            domain_id=dom,
            ancestor_group=grp,
            X_contract=batch.X_contract.copy(),
            y_contract=batch.y_contract.copy(),
            X_holdout=batch.X_holdout.copy(),
            y_holdout=batch.y_holdout.copy(),
            tol_rmse=batch.tol_rmse,
            pairs=batch.pairs_global,
            is_low_field=not batch.is_high_field_shift,
        )
    )
    cand_state.version += 1
    obj_j = 0.5 * (c_rmse + h_rmse) + 0.0018 * cand_state.total_mdl_bits()
    return CertifiedGateResult(action, True, "ok", h_rmse, obj_j, verif_calls, cand_state)


# ---- Family 1 Sound Proof Providers (ZERO RBF, 100% Actual-Contract Sound!) ----

# Conservative proved numerical envelope (eliminates floating-point cancellation & mixed-dtype false refutations!):
# Outside float64, |X| <= 20.0 (so |x0^3| <= 8000), |y| <= 1e4, |donor_w| <= 1e4, or non-finite values -> UNKNOWN!
_SCI_MAX_ABS_X: float = 20.0
_SCI_MAX_ABS_Y: float = 1e4
_SCI_MAX_ABS_DONOR_W: float = 1e4
_SCI_ABS_EPS: float = 1e-5
_SCI_REL_EPS: float = 1e-7


def _strict_int(v: Any) -> Optional[int]:
    """Accept ONLY true integer types (rejects bool, float, str without raising!)."""
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return int(v)
    return None


def _is_binary64_scalar(v: Any) -> bool:
    return isinstance(v, (int, float, np.float64, np.integer)) and not isinstance(v, bool) and math.isfinite(float(v))


def _sci_in_sound_envelope(X: np.ndarray, y: np.ndarray) -> Tuple[bool, float]:
    """Return (in_envelope, y_scale). Outside strict binary64 finite bounded envelope -> fail-safe UNKNOWN."""
    if not (isinstance(X, np.ndarray) and isinstance(y, np.ndarray)):
        return False, 1.0
    if X.dtype != np.float64 or y.dtype != np.float64:
        return False, 1.0
    if X.ndim != 2 or X.shape[1] != 4 or y.ndim != 1 or len(y) == 0 or len(X) != len(y):
        return False, 1.0
    if (not np.all(np.isfinite(X))) or (not np.all(np.isfinite(y))):
        return False, 1.0
    max_x = float(np.max(np.abs(X)))
    max_y = float(np.max(np.abs(y)))
    if max_x > _SCI_MAX_ABS_X or max_y > _SCI_MAX_ABS_Y:
        return False, max_y
    return True, max(1.0, max_y)


def _sci_donors_in_envelope(state: SciTheoryState, contract: SciContractBatch, op: str) -> bool:
    """For CrossDomainUnify, verify sibling donor weights lie within the proved finite envelope."""
    if op != "CrossDomainUnify":
        return True
    for did, dm in state.domains.items():
        if did != contract.domain_id and dm.ancestor_group == contract.ancestor_group:
            w = dm.base_law.weights
            if (not isinstance(w, np.ndarray)) or w.dtype != np.float64 or (not np.all(np.isfinite(w))):
                return False
            if len(w) > 0 and float(np.max(np.abs(w))) > _SCI_MAX_ABS_DONOR_W:
                return False
    return True


def _sci_proj_tol_sq_thresh(tol_rmse: float, y_scale: float) -> float:
    return (float(tol_rmse) + _SCI_ABS_EPS + _SCI_REL_EPS * y_scale) ** 2


def _exact_diff_sq(a: float, b: float) -> float:
    d = math.fsum((a, -b))
    return d * d


def _exact_sum_sq(a: float, b: float) -> float:
    d = math.fsum((a, b))
    return d * d


def _exact_rect_sq(a: float, b: float, c: float, d: float) -> float:
    # Shewchuk exact summation via math.fsum: zero catastrophic cancellation, 20x faster than Decimal!
    r = math.fsum((a, b, -c, -d))
    return r * r


def _sci_batch_content_digest(batch: SciContractBatch) -> str:
    """Lossless bit-exact digest of ALL public premises of a SciContractBatch (includes dtype & scalar type!)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(batch.obs_id.encode("utf-8"))
    h.update(b"|")
    h.update(batch.domain_id.encode("utf-8"))
    h.update(b"|")
    h.update(batch.ancestor_group.encode("utf-8"))
    h.update(b"|")
    X = batch.X_contract
    y = batch.y_contract
    h.update(f"{X.dtype.str}|{X.shape}|{y.dtype.str}|{y.shape}|".encode("utf-8"))
    h.update(f"{type(batch.tol_rmse).__name__}:{repr(batch.tol_rmse)}|{type(batch.split_threshold).__name__}:{repr(batch.split_threshold)}|".encode("utf-8"))
    h.update(struct.pack("<dd", float(batch.tol_rmse), float(batch.split_threshold)))
    h.update(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    h.update(batch.contract_version.encode("utf-8"))
    return h.hexdigest()


def _sci_ob_content_digest(ob: SciObligation) -> str:
    """Lossless bit-exact digest of a SciObligation (includes dtype & scalar type!)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(ob.obs_id.encode("utf-8"))
    h.update(b"|")
    h.update(ob.domain_id.encode("utf-8"))
    h.update(b"|")
    h.update(ob.ancestor_group.encode("utf-8"))
    h.update(b"|")
    X = ob.X_contract
    y = ob.y_contract
    h.update(f"{X.dtype.str}|{X.shape}|{y.dtype.str}|{y.shape}|".encode("utf-8"))
    h.update(f"{type(ob.tol_rmse).__name__}:{repr(ob.tol_rmse)}|".encode("utf-8"))
    h.update(struct.pack("<d", float(ob.tol_rmse)))
    h.update(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()


def _sci_donor_digest(state: SciTheoryState, contract: SciContractBatch) -> str:
    h = hashlib.blake2b(digest_size=12)
    for did in sorted(state.domains.keys()):
        dm = state.domains[did]
        if did != contract.domain_id and dm.ancestor_group == contract.ancestor_group:
            w = dm.base_law.weights
            h.update(f"{did}:{dm.base_law.template_id}:{w.dtype.str}:{w.shape}:".encode("utf-8"))
            h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


def _precompute_proj_lbs(
    X: np.ndarray, y: np.ndarray, n_total: int, pairs: SciPairedIndexMap
) -> Tuple[bool, float, Dict[str, Tuple[float, Tuple[Any, ...]]]]:
    ok, y_scale = _sci_in_sound_envelope(X, y)
    if not ok or n_total <= 0:
        return False, y_scale, {}
    out: Dict[str, Tuple[float, Tuple[Any, ...]]] = {}
    if pairs.mirror_all:
        s_e = math.fsum(_exact_diff_sq(float(y[i]), float(y[j])) for i, j in pairs.mirror_all)
        s_o = math.fsum(_exact_sum_sq(float(y[i]), float(y[j])) for i, j in pairs.mirror_all)
        out["proj_even_all"] = (s_e / (2.0 * n_total), pairs.mirror_all)
        out["proj_odd_all"] = (s_o / (2.0 * n_total), pairs.mirror_all)
    if pairs.mirror_x0:
        s_e = math.fsum(_exact_diff_sq(float(y[i]), float(y[j])) for i, j in pairs.mirror_x0)
        s_o = math.fsum(_exact_sum_sq(float(y[i]), float(y[j])) for i, j in pairs.mirror_x0)
        out["proj_even_x0"] = (s_e / (2.0 * n_total), pairs.mirror_x0)
        out["proj_odd_x0"] = (s_o / (2.0 * n_total), pairs.mirror_x0)
    if pairs.ctrl_x1:
        s = math.fsum(_exact_diff_sq(float(y[i]), float(y[j])) for i, j in pairs.ctrl_x1)
        out["proj_indep_x1"] = (s / (2.0 * n_total), pairs.ctrl_x1)
    if pairs.ctrl_x2:
        s = math.fsum(_exact_diff_sq(float(y[i]), float(y[j])) for i, j in pairs.ctrl_x2)
        out["proj_indep_x2"] = (s / (2.0 * n_total), pairs.ctrl_x2)
    if pairs.ctrl_x3:
        s = math.fsum(_exact_diff_sq(float(y[i]), float(y[j])) for i, j in pairs.ctrl_x3)
        out["proj_indep_x3"] = (s / (2.0 * n_total), pairs.ctrl_x3)
    if pairs.rect_01:
        s = math.fsum(_exact_rect_sq(float(y[i]), float(y[j]), float(y[k]), float(y[l])) for i, j, k, l in pairs.rect_01)
        out["proj_add_01"] = (s / (4.0 * n_total), pairs.rect_01)
    return True, y_scale, out


def _best_proj_from_lbs(
    lbs: Dict[str, Tuple[float, Tuple[Any, ...]]], n_total: int, tmpl: SciTemplate4D
) -> Tuple[float, str, Dict[str, Any]]:
    best_lb = 0.0
    best_kind = ""
    best_idx: Tuple[Any, ...] = ()
    checks = (
        (tmpl.is_even_all, "proj_even_all"),
        (tmpl.is_odd_all, "proj_odd_all"),
        (tmpl.is_even_x0, "proj_even_x0"),
        (tmpl.is_odd_x0, "proj_odd_x0"),
        (tmpl.indep_x1, "proj_indep_x1"),
        (tmpl.indep_x2, "proj_indep_x2"),
        (tmpl.indep_x3, "proj_indep_x3"),
        (tmpl.additive_x0_x1, "proj_add_01"),
    )
    for flag, k in checks:
        if flag and k in lbs:
            lb, idx_tup = lbs[k]
            if lb > best_lb:
                best_lb = lb
                best_kind = k
                best_idx = idx_tup
    wit = {"kind": best_kind, "lb_sq": best_lb, "n_pairs": len(best_idx), "n_total": n_total, "indices": best_idx} if best_kind else {}
    return best_lb, best_kind, wit


def _verify_proj_witness_independently(
    X: np.ndarray,
    y: np.ndarray,
    n_total: int,
    tol_rmse: float,
    tmpl: SciTemplate4D,
    kind: str,
    indices: Any,
    *,
    require_hi_threshold: Optional[float] = None,
) -> bool:
    """100% independent geometric + exact-fsum proof checker: strict integer indices, strict float64 envelope!"""
    if not _is_binary64_scalar(tol_rmse):
        return False
    if require_hi_threshold is not None and not _is_binary64_scalar(require_hi_threshold):
        return False
    ok_env, y_scale = _sci_in_sound_envelope(X, y)
    if (not ok_env) or n_total <= 0 or (not isinstance(indices, (tuple, list))) or len(indices) == 0:
        return False
    n = len(X)
    thr64 = None if require_hi_threshold is None else float(require_hi_threshold)
    used = set()
    terms: List[float] = []

    if kind in ("proj_even_all", "proj_odd_all"):
        if (kind == "proj_even_all" and not tmpl.is_even_all) or (kind == "proj_odd_all" and not tmpl.is_odd_all):
            return False
        for item in indices:
            if not (isinstance(item, (tuple, list)) and len(item) == 2):
                return False
            i, j = _strict_int(item[0]), _strict_int(item[1])
            if i is None or j is None or i == j or i in used or j in used or not (0 <= i < n and 0 <= j < n):
                return False
            if thr64 is not None and not (abs(float(X[i, 0])) > thr64 and abs(float(X[j, 0])) > thr64):
                return False
            if not np.array_equal(X[j], -X[i]):
                return False
            used.add(i); used.add(j)
            terms.append(_exact_diff_sq(float(y[i]), float(y[j])) if kind == "proj_even_all" else _exact_sum_sq(float(y[i]), float(y[j])))
        lb_sq = math.fsum(terms) / (2.0 * n_total)
        return lb_sq > _sci_proj_tol_sq_thresh(float(tol_rmse), y_scale)

    if kind in ("proj_even_x0", "proj_odd_x0"):
        if (kind == "proj_even_x0" and not tmpl.is_even_x0) or (kind == "proj_odd_x0" and not tmpl.is_odd_x0):
            return False
        for item in indices:
            if not (isinstance(item, (tuple, list)) and len(item) == 2):
                return False
            i, j = _strict_int(item[0]), _strict_int(item[1])
            if i is None or j is None or i == j or i in used or j in used or not (0 <= i < n and 0 <= j < n):
                return False
            if thr64 is not None and not (abs(float(X[i, 0])) > thr64 and abs(float(X[j, 0])) > thr64):
                return False
            alt = X[i].copy(); alt[0] = -alt[0]
            if not np.array_equal(X[j], alt):
                return False
            used.add(i); used.add(j)
            terms.append(_exact_diff_sq(float(y[i]), float(y[j])) if kind == "proj_even_x0" else _exact_sum_sq(float(y[i]), float(y[j])))
        lb_sq = math.fsum(terms) / (2.0 * n_total)
        return lb_sq > _sci_proj_tol_sq_thresh(float(tol_rmse), y_scale)

    if kind in ("proj_indep_x1", "proj_indep_x2", "proj_indep_x3"):
        v = {"proj_indep_x1": 1, "proj_indep_x2": 2, "proj_indep_x3": 3}[kind]
        flag = {1: tmpl.indep_x1, 2: tmpl.indep_x2, 3: tmpl.indep_x3}[v]
        if not flag:
            return False
        for item in indices:
            if not (isinstance(item, (tuple, list)) and len(item) == 2):
                return False
            i, j = _strict_int(item[0]), _strict_int(item[1])
            if i is None or j is None or i == j or i in used or j in used or not (0 <= i < n and 0 <= j < n):
                return False
            if thr64 is not None and not (abs(float(X[i, 0])) > thr64 and abs(float(X[j, 0])) > thr64):
                return False
            if any(X[i, c] != X[j, c] for c in range(4) if c != v):
                return False
            used.add(i); used.add(j)
            terms.append(_exact_diff_sq(float(y[i]), float(y[j])))
        lb_sq = math.fsum(terms) / (2.0 * n_total)
        return lb_sq > _sci_proj_tol_sq_thresh(float(tol_rmse), y_scale)

    if kind == "proj_add_01":
        if not tmpl.additive_x0_x1:
            return False
        for item in indices:
            if not (isinstance(item, (tuple, list)) and len(item) == 4):
                return False
            p00, p11, p01, p10 = _strict_int(item[0]), _strict_int(item[1]), _strict_int(item[2]), _strict_int(item[3])
            if None in (p00, p11, p01, p10):
                return False
            quad = (p00, p11, p01, p10)
            if len(set(quad)) != 4 or any(q in used or not (0 <= q < n) for q in quad):
                return False
            if thr64 is not None and any(abs(float(X[q, 0])) <= thr64 for q in quad):
                return False
            if not (
                X[p00, 0] == X[p01, 0] and X[p11, 0] == X[p10, 0]
                and X[p00, 1] == X[p10, 1] and X[p11, 1] == X[p01, 1]
                and X[p00, 2] == X[p11, 2] == X[p01, 2] == X[p10, 2]
                and X[p00, 3] == X[p11, 3] == X[p01, 3] == X[p10, 3]
            ):
                return False
            used.update(quad)
            terms.append(_exact_rect_sq(float(y[p00]), float(y[p11]), float(y[p01]), float(y[p10])))
        lb_sq = math.fsum(terms) / (4.0 * n_total)
        return lb_sq > _sci_proj_tol_sq_thresh(float(tol_rmse), y_scale)

    return False


def _scope_matches_exact(verdict_scope: str, canonical_composites: Tuple[str, ...], expected_scope: str) -> bool:
    """Accept ONLY the exact provider scope or the exact canonical screener composite scope (never arbitrary tokens!)."""
    return verdict_scope == expected_scope or verdict_scope in canonical_composites


class SciInvariantProjectionProvider:
    """Provider 1A: Exact M z = 0 orthogonal projection lower bound on actual contract & overwritten obligations."""

    provider_id: str = "sci_proj"

    def __init__(self) -> None:
        self._ob_lbs_cache: Dict[str, Tuple[bool, float, Dict[str, Tuple[float, Tuple[Any, ...]]]]] = {}

    def prepare_step(self, state: SciTheoryState, contract: SciContractBatch) -> Dict[str, Any]:
        b_dig = _sci_batch_content_digest(contract)
        scalars_ok = _is_binary64_scalar(contract.tol_rmse) and _is_binary64_scalar(contract.split_threshold)
        donors_ok = _sci_donors_in_envelope(state, contract, "CrossDomainUnify")
        donor_dig = _sci_donor_digest(state, contract)
        n_all = len(contract.y_contract)
        if scalars_ok:
            pairs_all = discover_exact_pairs(contract.X_contract)
            ok_all, y_scale_all, lbs_all = _precompute_proj_lbs(contract.X_contract, contract.y_contract, n_all, pairs_all)
            hi_idx = _sci_hi_indices(contract.X_contract, float(contract.split_threshold))
            if len(hi_idx):
                X_hi, y_hi = contract.X_contract[hi_idx], contract.y_contract[hi_idx]
                pairs_hi = discover_exact_pairs(X_hi)
                ok_hi, y_scale_hi, lbs_hi = _precompute_proj_lbs(X_hi, y_hi, n_all, pairs_hi)
            else:
                ok_hi, y_scale_hi, lbs_hi = False, 1.0, {}
        else:
            ok_all, y_scale_all, lbs_all = False, 1.0, {}
            ok_hi, y_scale_hi, lbs_hi = False, 1.0, {}

        dom_obs = _sci_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, "LocalRefit")
        grp_obs = _sci_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, "GlobalReplace")
        ob_info: Dict[int, Tuple[str, str, float, int, bool, float, Dict[str, Tuple[float, Tuple[Any, ...]]]]] = {}
        for ob in dom_obs + grp_obs:
            oid = id(ob)
            if oid not in ob_info:
                ob_dig = _sci_ob_content_digest(ob)
                cached = self._ob_lbs_cache.get(ob_dig)
                if cached is None:
                    if _is_binary64_scalar(ob.tol_rmse):
                        ob_pairs = discover_exact_pairs(ob.X_contract)
                        cached = _precompute_proj_lbs(ob.X_contract, ob.y_contract, len(ob.y_contract), ob_pairs)
                    else:
                        cached = (False, 1.0, {})
                    if len(self._ob_lbs_cache) > 512:
                        self._ob_lbs_cache.clear()
                    self._ob_lbs_cache[ob_dig] = cached
                ok_ob, ys_ob, lbs_ob = cached
                ob_info[oid] = (ob.obs_id, ob_dig, float(ob.tol_rmse), len(ob.y_contract), ok_ob, ys_ob, lbs_ob)
        dom_toks = tuple(f"ob={ob_info[id(ob)][0]}:{ob_info[id(ob)][1]}" for ob in dom_obs)
        grp_toks = tuple(f"ob={ob_info[id(ob)][0]}:{ob_info[id(ob)][1]}" for ob in grp_obs)
        base_deps = (f"batch={b_dig}", f"cver={contract.contract_version}")
        return {
            "contract": contract,
            "b_dig": b_dig,
            "scalars_ok": scalars_ok,
            "donors_ok": donors_ok,
            "donor_tok": (f"donors={donor_dig}",),
            "n_all": n_all,
            "ok_all": ok_all,
            "tol_sq_all": _sci_proj_tol_sq_thresh(float(contract.tol_rmse), y_scale_all) if scalars_ok else 0.0,
            "lbs_all": lbs_all,
            "ok_hi": ok_hi,
            "tol_sq_hi": _sci_proj_tol_sq_thresh(float(contract.tol_rmse), y_scale_hi) if scalars_ok else 0.0,
            "lbs_hi": lbs_hi,
            "base_deps": base_deps,
            "dom_toks": dom_toks,
            "grp_toks": grp_toks,
            "dom_infos": [ob_info[id(ob)] for ob in dom_obs],
            "grp_infos": [ob_info[id(ob)] for ob in grp_obs],
        }

    def dependency_digest_fast(self, sctx: Dict[str, Any], candidate: CertifiedAction) -> Tuple[str, Tuple[str, ...]]:
        op = candidate.operator
        contract = sctx["contract"]
        if op == "GlobalReplace":
            obs_toks = sctx["grp_toks"]
        elif op == "LocalRefit":
            obs_toks = sctx["dom_toks"]
        elif op == "CrossDomainUnify":
            obs_toks = sctx["dom_toks"] + sctx["donor_tok"]
        else:
            obs_toks = ()
        return f"{contract.domain_id}:{op}", sctx["base_deps"] + obs_toks

    def dependency_digest(self, state: SciTheoryState, contract: SciContractBatch, candidate: CertifiedAction) -> Tuple[str, Tuple[str, ...]]:
        op = candidate.operator
        affected = _sci_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, op)
        obs_toks = tuple(f"ob={ob.obs_id}:{_sci_ob_content_digest(ob)}" for ob in affected)
        if op == "CrossDomainUnify":
            obs_toks = obs_toks + (f"donors={_sci_donor_digest(state, contract)}",)
        scope = f"{contract.domain_id}:{op}"
        deps = (f"batch={_sci_batch_content_digest(contract)}", f"cver={contract.contract_version}") + obs_toks
        return scope, deps

    def screen_fast(self, sctx: Dict[str, Any], candidate: CertifiedAction) -> RefutationVerdict:
        tmpl = SCI4D_BY_ID[candidate.template_id]
        op = candidate.operator
        contract = sctx["contract"]
        if (not sctx["scalars_ok"]) or (op == "CrossDomainUnify" and not sctx["donors_ok"]):
            return RefutationVerdict("UNKNOWN", "none", {}, (), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)
        ok_cur = sctx["ok_hi"] if op == "AufhebungSplit" else sctx["ok_all"]
        if ok_cur:
            lbs = sctx["lbs_hi"] if op == "AufhebungSplit" else sctx["lbs_all"]
            thresh = sctx["tol_sq_hi"] if op == "AufhebungSplit" else sctx["tol_sq_all"]
            lb_sq, kind, wit = _best_proj_from_lbs(lbs, sctx["n_all"], tmpl)
            if lb_sq > thresh:
                wit["target"] = "current_batch"
                wit["tol_rmse"] = float(contract.tol_rmse)
                wit["batch_digest"] = sctx["b_dig"]
                wit["contract_version"] = contract.contract_version
                return RefutationVerdict(
                    status="REFUTED", proof_kind=kind, witness=wit,
                    dependencies=(contract.obs_id,), scope_key=f"{contract.domain_id}:{op}",
                    semantic_version=CHECKER_SEMANTIC_VERSION,
                )
        if op in ("LocalRefit", "GlobalReplace", "CrossDomainUnify"):
            infos = sctx["grp_infos"] if op == "GlobalReplace" else sctx["dom_infos"]
            for obs_id, ob_dig, ob_tol, ob_n, ok_ob, ys_ob, ob_lbs in infos:
                if not ok_ob:
                    continue
                lb_ob, kind_ob, wit_ob = _best_proj_from_lbs(ob_lbs, ob_n, tmpl)
                if lb_ob > _sci_proj_tol_sq_thresh(ob_tol, ys_ob):
                    wit_ob["target"] = "obligation"
                    wit_ob["obs_id"] = obs_id
                    wit_ob["ob_digest"] = ob_dig
                    wit_ob["tol_rmse"] = ob_tol
                    wit_ob["batch_digest"] = sctx["b_dig"]
                    wit_ob["contract_version"] = contract.contract_version
                    return RefutationVerdict(
                        status="REFUTED", proof_kind=f"ob_{kind_ob}", witness=wit_ob,
                        dependencies=(contract.obs_id, obs_id), scope_key=f"{contract.domain_id}:{op}",
                        semantic_version=CHECKER_SEMANTIC_VERSION,
                    )
        return RefutationVerdict("UNKNOWN", "none", {}, (), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)

    def screen(self, state: SciTheoryState, contract: SciContractBatch, candidate: CertifiedAction) -> RefutationVerdict:
        sctx = self.prepare_step(state, contract)
        return self.screen_fast(sctx, candidate)

    def verify_proof(self, state: SciTheoryState, contract: SciContractBatch, candidate: CertifiedAction, verdict: RefutationVerdict) -> bool:
        expected_scope = f"{contract.domain_id}:{candidate.operator}"
        canonical_scopes = (f"sci_tri:{expected_scope}|sci_proj:{expected_scope}",)
        if (
            not verdict.is_refuted
            or verdict.semantic_version != CHECKER_SEMANTIC_VERSION
            or not _scope_matches_exact(verdict.scope_key, canonical_scopes, expected_scope)
            or not _is_binary64_scalar(contract.tol_rmse)
            or not _is_binary64_scalar(contract.split_threshold)
            or not _sci_donors_in_envelope(state, contract, candidate.operator)
        ):
            return False
        wit = verdict.witness
        if not isinstance(wit, dict):
            return False
        if wit.get("contract_version") != contract.contract_version or wit.get("batch_digest") != _sci_batch_content_digest(contract):
            return False
        tmpl = SCI4D_BY_ID[candidate.template_id]
        kind = str(wit.get("kind", ""))
        indices = wit.get("indices")
        target = wit.get("target")
        if target == "current_batch":
            if verdict.proof_kind != kind:
                return False
            if candidate.operator == "AufhebungSplit":
                hi_idx = _sci_hi_indices(contract.X_contract, float(contract.split_threshold))
                if len(hi_idx) == 0:
                    return False
                return _verify_proj_witness_independently(
                    contract.X_contract[hi_idx], contract.y_contract[hi_idx],
                    len(contract.y_contract), float(contract.tol_rmse), tmpl, kind, indices,
                    require_hi_threshold=float(contract.split_threshold),
                )
            return _verify_proj_witness_independently(
                contract.X_contract, contract.y_contract,
                len(contract.y_contract), float(contract.tol_rmse), tmpl, kind, indices,
            )
        if target == "obligation":
            if candidate.operator not in ("LocalRefit", "GlobalReplace", "CrossDomainUnify"):
                return False
            if verdict.proof_kind != f"ob_{kind}":
                return False
            ob_id = wit.get("obs_id")
            ob_dig = wit.get("ob_digest")
            if not ob_dig:
                return False
            obs_pool = _sci_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, candidate.operator)
            for ob in obs_pool:
                if ob.obs_id == ob_id and _sci_ob_content_digest(ob) == ob_dig:
                    return _verify_proj_witness_independently(
                        ob.X_contract, ob.y_contract, len(ob.y_contract), ob.tol_rmse, tmpl, kind, indices,
                    )
        return False


class SciObligationTriangleProvider:
    """Provider 1B: Exact Euclidean Triangle Inequality on shared exact inputs between current contract
    and overwritten historical obligations (refutes single global law LocalRefit / GlobalReplace!)."""

    provider_id: str = "sci_tri"

    @staticmethod
    def _shared_point_l2_diff(X_a: np.ndarray, y_a: np.ndarray, X_b: np.ndarray, y_b: np.ndarray) -> Tuple[float, Tuple[Tuple[int, int], ...]]:
        idx_b: Dict[Tuple[float, float, float, float], int] = {}
        for j in range(len(X_b)):
            k = (float(X_b[j, 0]), float(X_b[j, 1]), float(X_b[j, 2]), float(X_b[j, 3]))
            if k not in idx_b:
                idx_b[k] = j
        terms: List[float] = []
        pairs: List[Tuple[int, int]] = []
        used_b = set()
        for i in range(len(X_a)):
            k = (float(X_a[i, 0]), float(X_a[i, 1]), float(X_a[i, 2]), float(X_a[i, 3]))
            j = idx_b.get(k)
            if j is not None and j not in used_b and np.array_equal(X_a[i], X_b[j]):
                terms.append(_exact_diff_sq(float(y_a[i]), float(y_b[j])))
                pairs.append((i, j))
                used_b.add(j)
        return math.sqrt(math.fsum(terms)), tuple(pairs)

    def prepare_step(self, state: SciTheoryState, contract: SciContractBatch) -> Dict[str, Any]:
        b_dig = _sci_batch_content_digest(contract)
        scalars_ok = _is_binary64_scalar(contract.tol_rmse) and _is_binary64_scalar(contract.split_threshold)
        donors_ok = _sci_donors_in_envelope(state, contract, "CrossDomainUnify")
        donor_dig = _sci_donor_digest(state, contract)
        ok_cur, ys_cur = _sci_in_sound_envelope(contract.X_contract, contract.y_contract) if scalars_ok else (False, 1.0)
        dom_obs = _sci_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, "LocalRefit")
        grp_obs = _sci_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, "GlobalReplace")
        rhs_new = float(contract.tol_rmse) * math.sqrt(len(contract.y_contract)) if scalars_ok else 0.0
        ob_digs: Dict[int, str] = {}
        dom_hit: Optional[Dict[str, Any]] = None
        grp_hit: Optional[Dict[str, Any]] = None
        dom_set = {id(ob) for ob in dom_obs}
        grp_set = {id(ob) for ob in grp_obs}
        for ob in dom_obs + grp_obs:
            oid = id(ob)
            if oid in ob_digs:
                continue
            od = _sci_ob_content_digest(ob)
            ob_digs[oid] = od
            if not ok_cur:
                continue
            need_grp = oid in grp_set and grp_hit is None
            need_dom = oid in dom_set and dom_hit is None
            if need_grp or need_dom:
                if not _is_binary64_scalar(ob.tol_rmse):
                    continue
                ok_ob, ys_ob = _sci_in_sound_envelope(ob.X_contract, ob.y_contract)
                if not ok_ob:
                    continue
                l2_diff, pairs = self._shared_point_l2_diff(contract.X_contract, contract.y_contract, ob.X_contract, ob.y_contract)
                if pairs:
                    rhs_tot = rhs_new + float(ob.tol_rmse) * math.sqrt(len(ob.y_contract))
                    margin = _SCI_ABS_EPS + _SCI_REL_EPS * max(ys_cur, ys_ob) * math.sqrt(len(pairs))
                    if l2_diff > rhs_tot + margin:
                        wit = {
                            "obs_id": ob.obs_id, "ob_digest": od, "l2_diff": l2_diff, "rhs_tot": rhs_tot,
                            "n_shared": len(pairs), "shared_pairs": pairs,
                            "batch_digest": b_dig, "contract_version": contract.contract_version,
                        }
                        if need_grp:
                            grp_hit = wit
                        if need_dom:
                            dom_hit = wit
        base_deps = (f"batch={b_dig}", f"cver={contract.contract_version}")
        dom_toks = tuple(f"ob={ob.obs_id}:{ob_digs[id(ob)]}" for ob in dom_obs)
        grp_toks = tuple(f"ob={ob.obs_id}:{ob_digs[id(ob)]}" for ob in grp_obs)
        return {
            "contract": contract,
            "donors_ok": donors_ok,
            "donor_tok": (f"donors={donor_dig}",),
            "base_deps": base_deps,
            "dom_toks": dom_toks,
            "grp_toks": grp_toks,
            "dom_hit": dom_hit,
            "grp_hit": grp_hit,
        }

    def dependency_digest_fast(self, sctx: Dict[str, Any], candidate: CertifiedAction) -> Tuple[str, Tuple[str, ...]]:
        op = candidate.operator
        contract = sctx["contract"]
        if op == "GlobalReplace":
            obs_toks = sctx["grp_toks"]
        elif op == "LocalRefit":
            obs_toks = sctx["dom_toks"]
        elif op == "CrossDomainUnify":
            obs_toks = sctx["dom_toks"] + sctx["donor_tok"]
        else:
            obs_toks = ()
        return f"{contract.domain_id}:{op}", sctx["base_deps"] + obs_toks

    def dependency_digest(self, state: SciTheoryState, contract: SciContractBatch, candidate: CertifiedAction) -> Tuple[str, Tuple[str, ...]]:
        op = candidate.operator
        affected = _sci_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, op)
        obs_toks = tuple(f"ob={ob.obs_id}:{_sci_ob_content_digest(ob)}" for ob in affected)
        if op == "CrossDomainUnify":
            obs_toks = obs_toks + (f"donors={_sci_donor_digest(state, contract)}",)
        return f"{contract.domain_id}:{op}", (
            f"batch={_sci_batch_content_digest(contract)}",
            f"cver={contract.contract_version}",
        ) + obs_toks

    def screen_fast(self, sctx: Dict[str, Any], candidate: CertifiedAction) -> RefutationVerdict:
        op = candidate.operator
        contract = sctx["contract"]
        if op not in ("LocalRefit", "GlobalReplace", "CrossDomainUnify") or (op == "CrossDomainUnify" and not sctx["donors_ok"]):
            return RefutationVerdict("UNKNOWN", "none", {}, (), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)
        hit = sctx["grp_hit"] if op == "GlobalReplace" else sctx["dom_hit"]
        if hit is not None:
            return RefutationVerdict(
                status="REFUTED",
                proof_kind="triangle_shared_obligation_conflict",
                witness=dict(hit),
                dependencies=(contract.obs_id, hit["obs_id"]),
                scope_key=f"{contract.domain_id}:{op}",
                semantic_version=CHECKER_SEMANTIC_VERSION,
            )
        return RefutationVerdict("UNKNOWN", "none", {}, (), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)

    def screen(self, state: SciTheoryState, contract: SciContractBatch, candidate: CertifiedAction) -> RefutationVerdict:
        sctx = self.prepare_step(state, contract)
        return self.screen_fast(sctx, candidate)

    def verify_proof(self, state: SciTheoryState, contract: SciContractBatch, candidate: CertifiedAction, verdict: RefutationVerdict) -> bool:
        expected_scope = f"{contract.domain_id}:{candidate.operator}"
        canonical_scopes = (f"sci_tri:{expected_scope}|sci_proj:{expected_scope}",)
        if (
            not verdict.is_refuted
            or verdict.semantic_version != CHECKER_SEMANTIC_VERSION
            or verdict.proof_kind != "triangle_shared_obligation_conflict"
            or not _scope_matches_exact(verdict.scope_key, canonical_scopes, expected_scope)
            or candidate.operator not in ("LocalRefit", "GlobalReplace", "CrossDomainUnify")
            or not _is_binary64_scalar(contract.tol_rmse)
            or not _is_binary64_scalar(contract.split_threshold)
            or not _sci_donors_in_envelope(state, contract, candidate.operator)
        ):
            return False
        ok_cur, ys_cur = _sci_in_sound_envelope(contract.X_contract, contract.y_contract)
        if not ok_cur:
            return False
        wit = verdict.witness
        if not isinstance(wit, dict):
            return False
        if wit.get("contract_version") != contract.contract_version or wit.get("batch_digest") != _sci_batch_content_digest(contract):
            return False
        ob_id = wit.get("obs_id")
        ob_dig = wit.get("ob_digest")
        pairs = wit.get("shared_pairs")
        if not ob_dig or not isinstance(pairs, (tuple, list)) or len(pairs) == 0:
            return False
        affected = _sci_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, candidate.operator)
        for ob in affected:
            if ob.obs_id == ob_id and _sci_ob_content_digest(ob) == ob_dig:
                if not _is_binary64_scalar(ob.tol_rmse):
                    return False
                ok_ob, ys_ob = _sci_in_sound_envelope(ob.X_contract, ob.y_contract)
                if not ok_ob:
                    return False
                seen_i, seen_j = set(), set()
                terms: List[float] = []
                for item in pairs:
                    if not (isinstance(item, (tuple, list)) and len(item) == 2):
                        return False
                    i, j = _strict_int(item[0]), _strict_int(item[1])
                    if i is None or j is None or i in seen_i or j in seen_j or not (0 <= i < len(contract.X_contract)) or not (0 <= j < len(ob.X_contract)):
                        return False
                    if not np.array_equal(contract.X_contract[i], ob.X_contract[j]):
                        return False
                    seen_i.add(i); seen_j.add(j)
                    terms.append(_exact_diff_sq(float(contract.y_contract[i]), float(ob.y_contract[j])))
                l2_diff = math.sqrt(math.fsum(terms))
                rhs_tot = float(contract.tol_rmse) * math.sqrt(len(contract.y_contract)) + float(ob.tol_rmse) * math.sqrt(len(ob.y_contract))
                margin = _SCI_ABS_EPS + _SCI_REL_EPS * max(ys_cur, ys_ob) * math.sqrt(len(pairs))
                return l2_diff > rhs_tot + margin
        return False


def build_sci4d_screener() -> CertifiedRefutationScreener:
    return CertifiedRefutationScreener(
        providers=(SciObligationTriangleProvider(), SciInvariantProjectionProvider()),
        verify_every_refutation=True,
        enable_cache=True,
    )


# ---- Family 1 World Generator (6 Regimes including R2 premise invalidation & R4 unseen compositions!) ----

def _eval_sci4d_true(
    tid: str, w: np.ndarray, X: np.ndarray,
    hi_spec: Optional[Tuple[str, np.ndarray]] = None, split_threshold: float = 1.10,
) -> np.ndarray:
    y = SCI4D_BY_ID[tid].eval_design(X) @ w
    if hi_spec is not None:
        htid, hw = hi_spec
        m = np.abs(X[:, 0]) > split_threshold
        if np.any(m):
            y[m] = SCI4D_BY_ID[htid].eval_design(X[m]) @ hw
    return y


def _make_structured_4d_points(
    rng: np.random.Generator, x0_lo: float, x0_hi: float, *,
    is_high_field: bool = False, split_threshold: float = 1.10, is_scarce: bool = False,
    anchor_shared_X: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate realistic controlled experimental design in R^4 with exact mirror, single-variable,
    and 2x2 factorial probes alongside random points (100% public X geometry!)."""
    rows: List[np.ndarray] = []
    if is_scarce:
        # 8-row scarce sibling batch: includes 2 exact mirror pairs + 4 random rows
        for _ in range(2):
            p = np.array([rng.uniform(0.3, 1.5), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)])
            rows.append(p)
            rows.append(-p)
        for _ in range(4):
            rows.append(np.array([rng.uniform(x0_lo, x0_hi), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]))
        if anchor_shared_X is not None and len(anchor_shared_X) >= 4:
            # Share 4 exact low-field calibration points with sibling!
            rows[:4] = [anchor_shared_X[i].copy() for i in range(4)]
        return np.vstack(rows).astype(np.float64)

    def _draw_x0(hi_only: bool) -> float:
        if hi_only:
            return float(rng.uniform(split_threshold + 0.12, split_threshold + 1.05))
        return float(rng.uniform(0.25, x0_hi))

    # 1. Exact shared low-field anchor points (if high-field split batch, include 6 points from prior obligation!)
    if is_high_field and anchor_shared_X is not None:
        m_lo = np.abs(anchor_shared_X[:, 0]) <= split_threshold
        lo_pts = anchor_shared_X[m_lo]
        for i in range(min(6, len(lo_pts))):
            rows.append(lo_pts[i].copy())

    # 2. Exact mirror_all pairs (4 pairs = 8 pts)
    for _ in range(4):
        p = np.array([_draw_x0(is_high_field), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)])
        rows.append(p); rows.append(-p)

    # 3. Exact mirror_x0 pairs (3 pairs = 6 pts)
    for _ in range(3):
        p = np.array([_draw_x0(is_high_field), rng.uniform(0.3, 1.0) * rng.choice([-1.0, 1.0]), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)])
        q = p.copy(); q[0] = -q[0]
        rows.append(p); rows.append(q)

    # 4. Controlled single-variable pairs for x1, x2, x3 (2 pairs each = 12 pts)
    for v in (1, 2, 3):
        for _ in range(2):
            p = np.array([_draw_x0(is_high_field) * rng.choice([-1.0, 1.0]), rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)])
            q = p.copy()
            q[v] = -p[v] if abs(p[v]) > 0.35 else (p[v] + 0.85)
            rows.append(p); rows.append(q)

    # 5. Exact 2x2 factorial rectangles in (x0, x1) at fixed (x2, x3) (2 rectangles = 8 pts)
    for _ in range(2):
        a0 = _draw_x0(is_high_field)
        a1 = -a0 if not is_high_field else float(rng.uniform(split_threshold + 0.15, split_threshold + 1.05))
        if abs(a1 - a0) < 0.25:
            a1 = -a0
        b0 = float(rng.uniform(-0.95, -0.35))
        b1 = float(rng.uniform(0.35, 0.95))
        c2, c3 = float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.8, 0.8))
        rows.extend([
            np.array([a0, b0, c2, c3]), np.array([a1, b1, c2, c3]),
            np.array([a0, b1, c2, c3]), np.array([a1, b0, c2, c3]),
        ])

    return np.vstack(rows).astype(np.float64)


def generate_sci4d_world(
    seed: int, *, regime: str, is_offline_source: bool = False, shift_phase: bool = False
) -> SciWorld:
    rng = np.random.default_rng(seed)
    batches: List[SciContractBatch] = []
    probes: List[SciProbe] = []
    step = 0

    def _rw(tid: str, scale: float = 1.25) -> np.ndarray:
        k = SCI4D_BY_ID[tid].complexity_k
        return rng.uniform(0.75, 1.35, size=k) * rng.choice([-1.0, 1.0], size=k) * scale

    all_tids = [t.template_id for t in SCI4D_CATALOG]
    r2_off_tids = [t.template_id for t in SCI4D_CATALOG if t.family_tag in ("trig", "poly")]
    r2_on_tids = [t.template_id for t in SCI4D_CATALOG if t.family_tag in ("sat", "exp")]
    # R4_UnseenCompOOD: 100% DISJOINT ground-truth composition pools (verified by assertion!)
    r4_off_tids = [t.template_id for t in SCI4D_CATALOG if t.indep_x2 and t.indep_x3 and t.additive_x0_x1]
    r4_on_tids = [t.template_id for t in SCI4D_CATALOG if not (t.indep_x2 and t.indep_x3 and t.additive_x0_x1)]
    assert set(r4_off_tids).isdisjoint(r4_on_tids) and len(r4_off_tids) >= 6 and len(r4_on_tids) >= 12

    def _pick(pool: List[str], exclude: Optional[str] = None) -> str:
        cands = [x for x in pool if x != exclude]
        return str(cands[int(rng.integers(0, len(cands)))])

    if regime == "R2_ShiftAndPremiseInv" and is_offline_source:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc = r2_off_tids, r2_off_tids, 4, True, True
        split_thr = 1.10
    elif regime == "R2_ShiftAndPremiseInv" and not is_offline_source:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc = r2_on_tids, r2_on_tids, 4, True, True
        # Live within-stream premise shift: worlds 0..2 use thr=1.10, worlds 3..5 shift to thr=1.25 on the SAME live cache!
        split_thr = 1.25 if shift_phase else 1.10
    elif regime == "R4_UnseenCompOOD" and is_offline_source:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc = r4_off_tids, r4_off_tids, 3, False, False
        split_thr = 1.10
    elif regime == "R4_UnseenCompOOD" and not is_offline_source:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc = r4_on_tids, r4_on_tids, 5, True, True
        split_thr = 1.10
    else:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc = all_tids, all_tids, 4, True, True
        split_thr = 1.10

    for g in range(n_groups):
        grp = f"G{g}"
        base_tid = _pick(base_pool)
        hi_tid = _pick(hi_pool, exclude=base_tid)
        base_w = _rw(base_tid, scale=1.2)
        d0 = f"{grp}_dom0"

        # Step A: Low-field contract batch on dom0
        X_a = _make_structured_4d_points(rng, -split_thr + 0.05, split_thr - 0.05, is_high_field=False, split_threshold=split_thr)
        y_a = _eval_sci4d_true(base_tid, base_w, X_a, split_threshold=split_thr) + rng.normal(0.0, 0.015, size=len(X_a))
        X_ah = rng.uniform(-1.0, 1.0, size=(20, 4))
        X_ah[:, 0] *= (split_thr - 0.08)
        y_ah = _eval_sci4d_true(base_tid, base_w, X_ah, split_threshold=split_thr) + rng.normal(0.0, 0.015, size=len(X_ah))
        hi_idx_a = np.where(np.abs(X_a[:, 0]) > split_thr)[0]
        batches.append(
            SciContractBatch(
                obs_id=f"s{step}_{d0}_lo", step_index=step, domain_id=d0, ancestor_group=grp,
                X_contract=X_a, y_contract=y_a, X_holdout=X_ah, y_holdout=y_ah,
                tol_rmse=0.09, split_threshold=split_thr, is_scarce=False, is_high_field_shift=False,
                pairs_global=discover_exact_pairs(X_a),
                pairs_hi=discover_exact_pairs(X_a[hi_idx_a]) if len(hi_idx_a) else discover_exact_pairs(np.zeros((0, 4))),
                hi_indices=hi_idx_a, contract_version=f"sci4d_thr{split_thr:.2f}",
            )
        )
        step += 1

        hi_spec: Optional[Tuple[str, np.ndarray]] = None
        if inc_hi:
            # Step B: High-field contradiction on dom0 (shares 6 exact low-field points with Step A -> exact triangle refutation!)
            hi_w = _rw(hi_tid, scale=1.45)
            hi_spec = (hi_tid, hi_w)
            X_b = _make_structured_4d_points(
                rng, -split_thr - 1.0, split_thr + 1.0, is_high_field=True, split_threshold=split_thr, anchor_shared_X=X_a
            )
            y_b = _eval_sci4d_true(base_tid, base_w, X_b, hi_spec=hi_spec, split_threshold=split_thr) + rng.normal(0.0, 0.015, size=len(X_b))
            # Holdout has both low-field & high-field points
            X_bh_lo = rng.uniform(-1.0, 1.0, size=(8, 4)); X_bh_lo[:, 0] *= (split_thr - 0.1)
            X_bh_hi = rng.uniform(-1.0, 1.0, size=(16, 4))
            X_bh_hi[:8, 0] = rng.uniform(split_thr + 0.1, split_thr + 1.0, size=8)
            X_bh_hi[8:, 0] = rng.uniform(-split_thr - 1.0, -split_thr - 0.1, size=8)
            X_bh = np.vstack([X_bh_lo, X_bh_hi])
            y_bh = _eval_sci4d_true(base_tid, base_w, X_bh, hi_spec=hi_spec, split_threshold=split_thr) + rng.normal(0.0, 0.015, size=len(X_bh))
            hi_idx_b = np.where(np.abs(X_b[:, 0]) > split_thr)[0]
            batches.append(
                SciContractBatch(
                    obs_id=f"s{step}_{d0}_hi", step_index=step, domain_id=d0, ancestor_group=grp,
                    X_contract=X_b, y_contract=y_b, X_holdout=X_bh, y_holdout=y_bh,
                    tol_rmse=0.10, split_threshold=split_thr, is_scarce=False, is_high_field_shift=True,
                    pairs_global=discover_exact_pairs(X_b),
                    pairs_hi=discover_exact_pairs(X_b[hi_idx_b]),
                    hi_indices=hi_idx_b, contract_version=f"sci4d_thr{split_thr:.2f}",
                )
            )
            step += 1

        Xp_lo = rng.uniform(-1.0, 1.0, size=(28, 4)); Xp_lo[:, 0] *= (split_thr - 0.08)
        probes.append(SciProbe(f"p_{d0}_lim", d0, Xp_lo, _eval_sci4d_true(base_tid, base_w, Xp_lo, split_threshold=split_thr), 0.10, True))
        if hi_spec is not None:
            Xp_hi = rng.uniform(-1.0, 1.0, size=(28, 4))
            Xp_hi[:14, 0] = rng.uniform(split_thr + 0.1, split_thr + 0.95, size=14)
            Xp_hi[14:, 0] = rng.uniform(-split_thr - 0.95, -split_thr - 0.1, size=14)
            probes.append(SciProbe(f"p_{d0}_hi", d0, Xp_hi, _eval_sci4d_true(base_tid, base_w, Xp_hi, hi_spec=hi_spec, split_threshold=split_thr), 0.11, False))

        if inc_sc:
            # Step C: Scarce sibling domain dom1 (shares base_tid with slight gauge shift; shares 4 exact points with dom0 -> if gauge differs strongly, GlobalReplace is triangle-refuted!)
            d1 = f"{grp}_dom1_scarce"
            sib_w = base_w * rng.uniform(0.88, 1.12, size=len(base_w))
            X_c = _make_structured_4d_points(rng, -1.5, 1.5, is_scarce=True, split_threshold=split_thr, anchor_shared_X=X_a)
            y_c = _eval_sci4d_true(base_tid, sib_w, X_c, split_threshold=split_thr) + rng.normal(0.0, 0.015, size=len(X_c))
            X_ch = rng.uniform(-1.0, 1.0, size=(20, 4)); X_ch[:, 0] *= 1.5
            y_ch = _eval_sci4d_true(base_tid, sib_w, X_ch, split_threshold=split_thr) + rng.normal(0.0, 0.015, size=len(X_ch))
            hi_idx_c = np.where(np.abs(X_c[:, 0]) > split_thr)[0]
            batches.append(
                SciContractBatch(
                    obs_id=f"s{step}_{d1}", step_index=step, domain_id=d1, ancestor_group=grp,
                    X_contract=X_c, y_contract=y_c, X_holdout=X_ch, y_holdout=y_ch,
                    tol_rmse=0.11, split_threshold=split_thr, is_scarce=True, is_high_field_shift=False,
                    pairs_global=discover_exact_pairs(X_c),
                    pairs_hi=discover_exact_pairs(X_c[hi_idx_c]) if len(hi_idx_c) else discover_exact_pairs(np.zeros((0, 4))),
                    hi_indices=hi_idx_c, contract_version=f"sci4d_thr{split_thr:.2f}",
                )
            )
            step += 1
            Xp_s = rng.uniform(-1.0, 1.0, size=(28, 4)); Xp_s[:, 0] *= 1.5
            probes.append(SciProbe(f"p_{d1}", d1, Xp_s, _eval_sci4d_true(base_tid, sib_w, Xp_s, split_threshold=split_thr), 0.11, False))

    return SciWorld(world_id=f"sci4d_{regime}_{'off' if is_offline_source else 'on'}_s{seed}", regime=regime, seed=seed, batches=batches, probes=probes)


def sci4d_extract_public_context(state: SciTheoryState, batch: SciContractBatch) -> Dict[str, Any]:
    """Strictly public context signature for Family 1 (zero holdout/probe/oracle peek!)."""
    existing = state.domains.get(batch.domain_id)
    siblings = [d for did, d in state.domains.items() if did != batch.domain_id and d.ancestor_group == batch.ancestor_group]
    X, y = batch.X_contract, batch.y_contract
    low_ok_high_bad = False
    if existing is not None:
        m_lo = np.abs(X[:, 0]) <= batch.split_threshold
        m_hi = np.abs(X[:, 0]) > batch.split_threshold
        if np.sum(m_lo) >= 2 and np.sum(m_hi) >= 3:
            if _rmse(y[m_lo], existing.predict(X[m_lo])) <= batch.tol_rmse * 1.15 and _rmse(y[m_hi], existing.predict(X[m_hi])) > batch.tol_rmse * 1.5:
                low_ok_high_bad = True

    # Observable pair-level empirical statistics (strictly public on X_contract!)
    pairs = batch.pairs_hi if (low_ok_high_bad and len(batch.hi_indices) >= 8) else batch.pairs_global
    y_sub = y[batch.hi_indices] if (low_ok_high_bad and len(batch.hi_indices) >= 8) else y
    n_sub = max(1, len(y_sub))
    odd_e = math.sqrt(sum((float(y_sub[i]) - float(y_sub[j])) ** 2 for i, j in pairs.mirror_all) / (2.0 * n_sub)) if pairs.mirror_all else 0.0
    even_e = math.sqrt(sum((float(y_sub[i]) + float(y_sub[j])) ** 2 for i, j in pairs.mirror_all) / (2.0 * n_sub)) if pairs.mirror_all else 0.0
    emp_parity = "odd" if (odd_e > 2.0 * even_e and odd_e > batch.tol_rmse) else ("even" if (even_e > 2.0 * odd_e and even_e > batch.tol_rmse) else "mixed")
    dx1 = math.sqrt(sum((float(y_sub[i]) - float(y_sub[j])) ** 2 for i, j in pairs.ctrl_x1) / (2.0 * n_sub)) if pairs.ctrl_x1 else 0.0
    dx2 = math.sqrt(sum((float(y_sub[i]) - float(y_sub[j])) ** 2 for i, j in pairs.ctrl_x2) / (2.0 * n_sub)) if pairs.ctrl_x2 else 0.0
    dx3 = math.sqrt(sum((float(y_sub[i]) - float(y_sub[j])) ** 2 for i, j in pairs.ctrl_x3) / (2.0 * n_sub)) if pairs.ctrl_x3 else 0.0
    dadd = math.sqrt(sum((float(y_sub[i]) + float(y_sub[j]) - float(y_sub[k]) - float(y_sub[l])) ** 2 for i, j, k, l in pairs.rect_01) / (4.0 * n_sub)) if pairs.rect_01 else 0.0

    return {
        "emp_parity": emp_parity,
        "has_x1": bool(dx1 > batch.tol_rmse),
        "has_x2": bool(dx2 > batch.tol_rmse),
        "has_x3": bool(dx3 > batch.tol_rmse),
        "has_inter01": bool(dadd > batch.tol_rmse),
        "has_existing": existing is not None,
        "has_siblings": len(siblings) > 0,
        "low_ok_high_bad": low_ok_high_bad,
        "is_scarce": batch.is_scarce,
        "dom_obs_count": len(state.domain_obligations(batch.domain_id)),
        "grp_obs_count": len(state.group_obligations(batch.ancestor_group)),
    }


def sci4d_base_features(ctx: Dict[str, Any], action: CertifiedAction) -> np.ndarray:
    tmpl = SCI4D_BY_ID[action.template_id]
    f: List[float] = [1.0]
    for op in SCI4D_OPS:
        f.append(1.0 if action.operator == op else 0.0)
    for fam in ("poly", "sat", "trig", "exp"):
        f.append(1.0 if tmpl.family_tag == fam else 0.0)
    f.extend([
        1.0 if tmpl.is_even_all else 0.0,
        1.0 if tmpl.is_odd_all else 0.0,
        1.0 if tmpl.is_even_x0 else 0.0,
        1.0 if tmpl.is_odd_x0 else 0.0,
        1.0 if tmpl.indep_x1 else 0.0,
        1.0 if tmpl.indep_x2 else 0.0,
        1.0 if tmpl.indep_x3 else 0.0,
        1.0 if tmpl.additive_x0_x1 else 0.0,
        tmpl.complexity_k / 5.0,
    ])
    # Public context x candidate compatibility interactions
    for ep in ("even", "odd", "mixed"):
        f.append(1.0 if (ctx["emp_parity"] == ep and tmpl.is_even_all) else 0.0)
        f.append(1.0 if (ctx["emp_parity"] == ep and tmpl.is_odd_all) else 0.0)
    for cname, tflag in (("has_x1", tmpl.indep_x1), ("has_x2", tmpl.indep_x2), ("has_x3", tmpl.indep_x3), ("has_inter01", tmpl.additive_x0_x1)):
        f.append(1.0 if (ctx[cname] and tflag) else 0.0)
        f.append(1.0 if (ctx[cname] and not tflag) else 0.0)
        f.append(1.0 if ((not ctx[cname]) and tflag) else 0.0)
    flags = (ctx["low_ok_high_bad"], ctx["has_existing"], ctx["has_siblings"], ctx["is_scarce"], ctx["dom_obs_count"] >= 1)
    for op in SCI4D_OPS:
        is_op = action.operator == op
        for fl in flags:
            f.append(1.0 if (is_op and fl) else 0.0)
    return np.asarray(f, dtype=np.float64)


# ===========================================================================
# TASK FAMILY 2: TypedEffectProgramHegel (100% Discrete Non-Numeric Program Revision!)
# ===========================================================================

EFFECT_PURE: FrozenSet[str] = frozenset()
EFFECT_READ: FrozenSet[str] = frozenset({"READ_CACHE"})
EFFECT_LOG: FrozenSet[str] = frozenset({"WRITE_LOG"})
EFFECT_MUT: FrozenSet[str] = frozenset({"MUTATE_STATE"})


@dataclass(frozen=True)
class ProgramTemplate:
    template_id: str
    stage1: str
    stage2: str
    effects: FrozenSet[str]
    # Exact sound global abstract invariants (provably true for ALL x in Z!):
    always_nonneg: bool
    always_even: bool
    always_odd: bool
    monotone_nondec: bool
    monotone_noninc: bool
    global_min: Optional[int]   # provable global lower bound over all x in Z
    global_max: Optional[int]   # provable global upper bound over all x in Z
    complexity_k: int

    def eval_int(self, x: int) -> int:
        # Stage 1 (12 integer primitives — 100% syntactically & type-valid!)
        if self.stage1 == "id":
            u = x
        elif self.stage1 == "neg":
            u = -x
        elif self.stage1 == "abs":
            u = abs(x)
        elif self.stage1 == "sq":
            u = x * x
        elif self.stage1 == "dbl":
            u = 2 * x
        elif self.stage1 == "tri":
            u = 3 * x
        elif self.stage1 == "inc":
            u = x + 1
        elif self.stage1 == "dec":
            u = x - 1
        elif self.stage1 == "clip4":
            u = max(-4, min(4, x))
        elif self.stage1 == "clip6":
            u = max(-6, min(6, x))
        elif self.stage1 == "relu":
            u = max(0, x)
        elif self.stage1 == "nrelu":
            u = min(0, x)
        else:
            raise ValueError(self.stage1)

        # Stage 2 (8 post-transform / effect wrappers — 100% syntactically & type-valid!)
        if self.stage2 == "pure_id":
            return u
        elif self.stage2 == "pure_dbl":
            return 2 * u
        elif self.stage2 == "pure_inc":
            return u + 1
        elif self.stage2 == "pure_dec":
            return u - 1
        elif self.stage2 == "read_clip6":
            return max(-6, min(6, u))
        elif self.stage2 == "read_shift2":
            return u + 2
        elif self.stage2 == "log_abs":
            return abs(u)
        elif self.stage2 == "mut_shift3":
            return u + 3
        else:
            raise ValueError(self.stage2)

    def abstract_interval(self, x_lo: int, x_hi: int) -> Tuple[int, int]:
        """100% sound interval abstract transformer over integer interval [x_lo, x_hi] (ZERO concrete test execution!)."""
        if self.stage1 == "id":
            a, b = x_lo, x_hi
        elif self.stage1 == "neg":
            a, b = -x_hi, -x_lo
        elif self.stage1 == "abs":
            if x_lo <= 0 <= x_hi:
                a, b = 0, max(abs(x_lo), abs(x_hi))
            else:
                v1, v2 = abs(x_lo), abs(x_hi)
                a, b = min(v1, v2), max(v1, v2)
        elif self.stage1 == "sq":
            if x_lo <= 0 <= x_hi:
                a, b = 0, max(x_lo * x_lo, x_hi * x_hi)
            else:
                v1, v2 = x_lo * x_lo, x_hi * x_hi
                a, b = min(v1, v2), max(v1, v2)
        elif self.stage1 == "dbl":
            a, b = 2 * x_lo, 2 * x_hi
        elif self.stage1 == "tri":
            a, b = 3 * x_lo, 3 * x_hi
        elif self.stage1 == "inc":
            a, b = x_lo + 1, x_hi + 1
        elif self.stage1 == "dec":
            a, b = x_lo - 1, x_hi - 1
        elif self.stage1 == "clip4":
            a, b = max(-4, min(4, x_lo)), max(-4, min(4, x_hi))
        elif self.stage1 == "clip6":
            a, b = max(-6, min(6, x_lo)), max(-6, min(6, x_hi))
        elif self.stage1 == "relu":
            a, b = max(0, x_lo), max(0, x_hi)
        elif self.stage1 == "nrelu":
            a, b = min(0, x_lo), min(0, x_hi)
        else:
            raise ValueError(self.stage1)

        if self.stage2 == "pure_id":
            return a, b
        elif self.stage2 == "pure_dbl":
            return 2 * a, 2 * b
        elif self.stage2 == "pure_inc":
            return a + 1, b + 1
        elif self.stage2 == "pure_dec":
            return a - 1, b - 1
        elif self.stage2 == "read_clip6":
            return max(-6, min(6, a)), max(-6, min(6, b))
        elif self.stage2 == "read_shift2":
            return a + 2, b + 2
        elif self.stage2 == "log_abs":
            if a <= 0 <= b:
                return 0, max(abs(a), abs(b))
            v1, v2 = abs(a), abs(b)
            return min(v1, v2), max(v1, v2)
        elif self.stage2 == "mut_shift3":
            return a + 3, b + 3
        raise ValueError(self.stage2)


def _build_prog_catalog() -> List[ProgramTemplate]:
    s1_specs = [
        # (name, nonneg, even, odd, nondec, noninc, gmin, gmax, k)
        ("id",    False, False, False, True,  False, None, None, 1),
        ("neg",   False, False, False, False, True,  None, None, 1),
        ("abs",   True,  False, False, False, False, 0,    None, 2),
        ("sq",    True,  False, False, False, False, 0,    None, 2),
        ("dbl",   False, True,  False, True,  False, None, None, 2),
        ("tri",   False, False, False, True,  False, None, None, 2),
        ("inc",   False, False, False, True,  False, None, None, 1),
        ("dec",   False, False, False, True,  False, None, None, 1),
        ("clip4", False, False, False, True,  False, -4,   4,    2),
        ("clip6", False, False, False, True,  False, -6,   6,    2),
        ("relu",  True,  False, False, True,  False, 0,    None, 2),
        ("nrelu", False, False, False, True,  False, None, 0,    2),
    ]
    s2_specs = [
        # (name, effects, k)
        ("pure_id",     EFFECT_PURE, 0),
        ("pure_dbl",    EFFECT_PURE, 1),
        ("pure_inc",    EFFECT_PURE, 1),
        ("pure_dec",    EFFECT_PURE, 1),
        ("read_clip6",  EFFECT_READ, 1),
        ("read_shift2", EFFECT_READ, 1),
        ("log_abs",     EFFECT_LOG,  1),
        ("mut_shift3",  EFFECT_MUT,  1),
    ]
    out: List[ProgramTemplate] = []
    for n1, nn1, ev1, od1, nd1, ni1, mn1, mx1, k1 in s1_specs:
        for n2, eff2, k2 in s2_specs:
            if n2 == "pure_id":
                nn, ev, od, nd, ni, mn, mx = nn1, ev1, od1, nd1, ni1, mn1, mx1
            elif n2 == "pure_dbl":
                nn, ev, od, nd, ni = nn1, True, False, nd1, ni1
                mn = None if mn1 is None else 2 * mn1
                mx = None if mx1 is None else 2 * mx1
            elif n2 == "pure_inc":
                nn = nn1
                ev, od = od1, ev1
                nd, ni = nd1, ni1
                mn = None if mn1 is None else mn1 + 1
                mx = None if mx1 is None else mx1 + 1
            elif n2 == "pure_dec":
                nn = False
                ev, od = od1, ev1
                nd, ni = nd1, ni1
                mn = None if mn1 is None else mn1 - 1
                mx = None if mx1 is None else mx1 - 1
            elif n2 == "read_clip6":
                nn = nn1
                ev, od = False, False
                nd, ni = nd1, ni1
                mn = max(-6, mn1) if mn1 is not None else -6
                mx = min(6, mx1) if mx1 is not None else 6
            elif n2 == "read_shift2":
                nn = nn1
                ev, od = ev1, od1
                nd, ni = nd1, ni1
                mn = None if mn1 is None else mn1 + 2
                mx = None if mx1 is None else mx1 + 2
            elif n2 == "log_abs":
                nn = True
                ev, od = ev1, od1
                nd = nd1 and nn1
                ni = ni1 and nn1
                mn = 0
                mx = max(abs(mn1), abs(mx1)) if (mn1 is not None and mx1 is not None) else None
            elif n2 == "mut_shift3":
                nn = nn1
                ev, od = od1, ev1
                nd, ni = nd1, ni1
                mn = None if mn1 is None else mn1 + 3
                mx = None if mx1 is None else mx1 + 3
            else:
                raise ValueError(n2)
            out.append(
                ProgramTemplate(
                    template_id=f"{n1}__{n2}",
                    stage1=n1,
                    stage2=n2,
                    effects=eff2,
                    always_nonneg=nn,
                    always_even=ev,
                    always_odd=od,
                    monotone_nondec=nd,
                    monotone_noninc=ni,
                    global_min=mn,
                    global_max=mx,
                    complexity_k=k1 + k2,
                )
            )
    return out


PROG_CATALOG: List[ProgramTemplate] = _build_prog_catalog()
PROG_BY_ID: Dict[str, ProgramTemplate] = {p.template_id: p for p in PROG_CATALOG}
PROG_OPS: Tuple[str, ...] = ("LocalPatch", "GlobalRefactor", "ScopeGuardSplit", "CrossModuleUnify")
PROG_ACTIONS: List[CertifiedAction] = [
    CertifiedAction(op, p.template_id) for op in PROG_OPS for p in PROG_CATALOG
]


@dataclass
class ProgModuleModel:
    domain_id: str
    ancestor_group: str
    base_tid: str
    guard_tid: Optional[str] = None
    guard_threshold: int = 4  # ScopeGuardSplit applies guard_tid when |x| >= guard_threshold

    def eval_int(self, x: int) -> int:
        if self.guard_tid is not None and abs(x) >= self.guard_threshold:
            return PROG_BY_ID[self.guard_tid].eval_int(x)
        return PROG_BY_ID[self.base_tid].eval_int(x)

    def effects_at(self, x: int) -> FrozenSet[str]:
        if self.guard_tid is not None and abs(x) >= self.guard_threshold:
            return PROG_BY_ID[self.guard_tid].effects
        return PROG_BY_ID[self.base_tid].effects

    def mdl_bits(self) -> float:
        b = 5.0 + 3.0 * PROG_BY_ID[self.base_tid].complexity_k
        if self.guard_tid is not None:
            b += 6.0 + 3.0 * PROG_BY_ID[self.guard_tid].complexity_k
        return b


@dataclass
class ProgObligation:
    obs_id: str
    domain_id: str
    ancestor_group: str
    contract_io: Tuple[Tuple[int, int], ...]
    holdout_io: Tuple[Tuple[int, int], ...]
    allowed_effects: FrozenSet[str]
    is_low_field: bool


@dataclass
class ProgTheoryState:
    domains: Dict[str, ProgModuleModel] = field(default_factory=dict)
    obligations: List[ProgObligation] = field(default_factory=list)
    version: int = 0

    def clone(self) -> "ProgTheoryState":
        return deepcopy(self)

    def domain_obligations(self, domain_id: str) -> List[ProgObligation]:
        return [ob for ob in self.obligations if ob.domain_id == domain_id]

    def group_obligations(self, ancestor_group: str) -> List[ProgObligation]:
        return [ob for ob in self.obligations if ob.ancestor_group == ancestor_group]

    def total_mdl_bits(self) -> float:
        seen = set()
        bits = 0.0
        for dm in self.domains.values():
            bits += dm.mdl_bits()
            if dm.ancestor_group in seen:
                bits -= 4.0
            seen.add(dm.ancestor_group)
        return max(0.0, bits)


@dataclass
class ProgContractBatch:
    obs_id: str
    step_index: int
    domain_id: str
    ancestor_group: str
    contract_io: Tuple[Tuple[int, int], ...]    # public I/O contract cases
    holdout_io: Tuple[Tuple[int, int], ...]     # unseen validation I/O cases
    allowed_effects: FrozenSet[str]
    guard_threshold: int
    is_scarce: bool
    is_high_field_shift: bool
    contract_version: str


@dataclass
class ProgProbe:
    probe_id: str
    domain_id: str
    io_cases: Tuple[Tuple[int, int], ...]
    allowed_effects: FrozenSet[str]
    is_limiting_case: bool


@dataclass
class ProgWorld:
    world_id: str
    regime: str
    seed: int
    batches: List[ProgContractBatch]
    probes: List[ProgProbe]


def prog_is_eligible(state: ProgTheoryState, batch: ProgContractBatch, action: CertifiedAction) -> bool:
    existing = state.domains.get(batch.domain_id)
    siblings = [d for did, d in state.domains.items() if did != batch.domain_id and d.ancestor_group == batch.ancestor_group]
    if action.operator == "ScopeGuardSplit":
        return existing is not None and any(abs(x) >= batch.guard_threshold for x, _ in batch.contract_io)
    if action.operator == "CrossModuleUnify":
        return any(s.base_tid == action.template_id for s in siblings)
    if action.operator == "GlobalRefactor":
        return bool(siblings or existing is not None)
    return True


def _check_prog_io(mod: ProgModuleModel, io_cases: Sequence[Tuple[int, int]], allowed_effects: FrozenSet[str]) -> bool:
    for x, y in io_cases:
        if not (mod.effects_at(x) <= allowed_effects):
            return False
        if mod.eval_int(x) != y:
            return False
    return True


def _prog_overwritten_obligations(state: ProgTheoryState, domain_id: str, ancestor_group: str, op: str) -> List[ProgObligation]:
    """Exact set of historical obligations whose module is completely replaced by an unguarded base program."""
    if op == "GlobalRefactor":
        overwritten = {domain_id} | {did for did, d in state.domains.items() if d.ancestor_group == ancestor_group}
        return [ob for ob in state.obligations if ob.domain_id in overwritten]
    if op in ("LocalPatch", "CrossModuleUnify"):
        return [ob for ob in state.obligations if ob.domain_id == domain_id]
    return []


def prog_evaluate_gate(state: ProgTheoryState, batch: ProgContractBatch, action: CertifiedAction) -> CertifiedGateResult:
    dom, grp, op, tid = batch.domain_id, batch.ancestor_group, action.operator, action.template_id
    existing = state.domains.get(dom)
    siblings = [d for did, d in state.domains.items() if did != dom and d.ancestor_group == grp]
    if not prog_is_eligible(state, batch, action):
        return CertifiedGateResult(action, False, "ineligible", 1.0, 99.0, 1, None)

    cand_state = state.clone()
    verif_calls = 1
    if op == "LocalPatch" or op == "CrossModuleUnify":
        cand_state.domains[dom] = ProgModuleModel(dom, grp, base_tid=tid, guard_threshold=batch.guard_threshold)
        affected = _prog_overwritten_obligations(state, dom, grp, op)
    elif op == "GlobalRefactor":
        cand_state.domains[dom] = ProgModuleModel(dom, grp, base_tid=tid, guard_threshold=batch.guard_threshold)
        for sib in siblings:
            cand_state.domains[sib.domain_id] = ProgModuleModel(sib.domain_id, grp, base_tid=tid, guard_threshold=batch.guard_threshold)
        affected = _prog_overwritten_obligations(state, dom, grp, op)
    elif op == "ScopeGuardSplit":
        assert existing is not None
        cand_state.domains[dom] = ProgModuleModel(
            dom, grp, base_tid=existing.base_tid, guard_tid=tid, guard_threshold=batch.guard_threshold
        )
        affected = state.domain_obligations(dom)
    else:
        raise ValueError(op)

    # 1. Public contract_io + allowed_effects
    if not _check_prog_io(cand_state.domains[dom], batch.contract_io, batch.allowed_effects):
        return CertifiedGateResult(action, False, "contract_fail", 1.0, 99.0, verif_calls, None)

    # 2. Unseen internal holdout_io + allowed_effects
    if not _check_prog_io(cand_state.domains[dom], batch.holdout_io, batch.allowed_effects):
        return CertifiedGateResult(action, False, "holdout_fail", 1.0, 99.0, verif_calls, None)

    # 3. HARD GlobalConsistencyGate regression check on all affected obligations
    for ob in affected:
        verif_calls += 1
        dm_ob = cand_state.domains[ob.domain_id]
        if (not _check_prog_io(dm_ob, ob.contract_io, ob.allowed_effects)) or (not _check_prog_io(dm_ob, ob.holdout_io, ob.allowed_effects)):
            return CertifiedGateResult(action, False, "retention_gate_fail", 1.0, 99.0, verif_calls, None)

    cand_state.obligations.append(
        ProgObligation(
            obs_id=batch.obs_id, domain_id=dom, ancestor_group=grp,
            contract_io=batch.contract_io, holdout_io=batch.holdout_io,
            allowed_effects=batch.allowed_effects, is_low_field=not batch.is_high_field_shift,
        )
    )
    cand_state.version += 1
    obj_j = 0.002 * cand_state.total_mdl_bits()
    return CertifiedGateResult(action, True, "ok", 0.0, obj_j, verif_calls, cand_state)


# ---- Family 2 Sound Proof Providers (100% Discrete, ZERO concrete test execution, ZERO RBF!) ----

def _abstract_refute_io(tmpl: ProgramTemplate, io_cases: Sequence[Tuple[int, int]], allowed_effects: FrozenSet[str]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """100% sound symbolic abstract-interpretation refutation over (io_cases, allowed_effects).
    NEVER calls tmpl.eval_int(x)!"""
    if not io_cases:
        return None
    # 1. Exact static effect violation
    if not (tmpl.effects <= allowed_effects):
        return "effect_violation", {"prog_effects": sorted(tmpl.effects), "allowed": sorted(allowed_effects)}

    xs = [x for x, _ in io_cases]
    ys = [y for _, y in io_cases]
    x_lo, x_hi = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # 2. Sound interval abstract image over coarse box [x_lo, x_hi] (only when box has >= 2 distinct inputs!)
    if x_hi > x_lo:
        img_lo, img_hi = tmpl.abstract_interval(x_lo, x_hi)
        if y_min < img_lo or y_max > img_hi:
            return "interval_abstract_refutation", {"x_box": [x_lo, x_hi], "img": [img_lo, img_hi], "y_obs": [y_min, y_max]}

    # 3. Exact global bounds / non-negativity
    if tmpl.always_nonneg and y_min < 0:
        return "sign_nonneg_violation", {"y_min": y_min}
    if tmpl.global_min is not None and y_min < tmpl.global_min:
        return "global_min_violation", {"y_min": y_min, "global_min": tmpl.global_min}
    if tmpl.global_max is not None and y_max > tmpl.global_max:
        return "global_max_violation", {"y_max": y_max, "global_max": tmpl.global_max}

    # 4. Exact integer parity invariant
    if tmpl.always_even and any((y % 2) != 0 for y in ys):
        return "parity_even_violation", {"odd_y": next(y for y in ys if (y % 2) != 0)}
    if tmpl.always_odd and any((y % 2) == 0 for y in ys):
        return "parity_odd_violation", {"even_y": next(y for y in ys if (y % 2) == 0)}

    # 5. Exact relational monotonicity invariant
    if tmpl.monotone_nondec:
        for i in range(len(io_cases)):
            for j in range(len(io_cases)):
                if io_cases[i][0] < io_cases[j][0] and io_cases[i][1] > io_cases[j][1]:
                    return "monotone_nondec_violation", {"p1": io_cases[i], "p2": io_cases[j]}
    if tmpl.monotone_noninc:
        for i in range(len(io_cases)):
            for j in range(len(io_cases)):
                if io_cases[i][0] < io_cases[j][0] and io_cases[i][1] < io_cases[j][1]:
                    return "monotone_noninc_violation", {"p1": io_cases[i], "p2": io_cases[j]}
    return None


def _prog_batch_content_digest(batch: ProgContractBatch) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{batch.obs_id}|{batch.domain_id}|{batch.ancestor_group}|{batch.contract_io}|{sorted(batch.allowed_effects)}|{batch.guard_threshold}|{batch.contract_version}".encode("utf-8"))
    return h.hexdigest()


def _prog_ob_content_digest(ob: ProgObligation) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{ob.obs_id}|{ob.domain_id}|{ob.ancestor_group}|{ob.contract_io}|{sorted(ob.allowed_effects)}".encode("utf-8"))
    return h.hexdigest()


def _summarize_prog_io(io_cases: Sequence[Tuple[int, int]], allowed_effects: FrozenSet[str]) -> Optional[Dict[str, Any]]:
    if not io_cases:
        return None
    xs = [x for x, _ in io_cases]
    ys = [y for _, y in io_cases]
    odd_y = next((y for y in ys if (y % 2) != 0), None)
    even_y = next((y for y in ys if (y % 2) == 0), None)
    nd_pair = None
    ni_pair = None
    n = len(io_cases)
    for i in range(n):
        xi, yi = io_cases[i]
        for j in range(n):
            xj, yj = io_cases[j]
            if xi < xj:
                if nd_pair is None and yi > yj:
                    nd_pair = (i, j)
                if ni_pair is None and yi < yj:
                    ni_pair = (i, j)
    return {
        "allowed": allowed_effects,
        "x_lo": min(xs),
        "x_hi": max(xs),
        "y_min": min(ys),
        "y_max": max(ys),
        "odd_y": odd_y,
        "even_y": even_y,
        "nd_pair": nd_pair,
        "ni_pair": ni_pair,
    }


def _abstract_refute_from_summary(tmpl: ProgramTemplate, sm: Optional[Dict[str, Any]]) -> Optional[Tuple[str, Dict[str, Any]]]:
    if sm is None:
        return None
    allowed = sm["allowed"]
    if not (tmpl.effects <= allowed):
        return "effect_violation", {"kind": "effect_violation"}
    if sm["x_hi"] > sm["x_lo"]:
        img_lo, img_hi = tmpl.abstract_interval(sm["x_lo"], sm["x_hi"])
        if sm["y_min"] < img_lo or sm["y_max"] > img_hi:
            return "interval_abstract_refutation", {"kind": "interval_abstract_refutation"}
    if tmpl.always_nonneg and sm["y_min"] < 0:
        return "sign_nonneg_violation", {"kind": "sign_nonneg_violation"}
    if tmpl.global_min is not None and sm["y_min"] < tmpl.global_min:
        return "global_min_violation", {"kind": "global_min_violation"}
    if tmpl.global_max is not None and sm["y_max"] > tmpl.global_max:
        return "global_max_violation", {"kind": "global_max_violation"}
    if tmpl.always_even and sm["odd_y"] is not None:
        return "parity_even_violation", {"kind": "parity_even_violation"}
    if tmpl.always_odd and sm["even_y"] is not None:
        return "parity_odd_violation", {"kind": "parity_odd_violation"}
    if tmpl.monotone_nondec and sm["nd_pair"] is not None:
        return "monotone_nondec_violation", {"kind": "monotone_nondec_violation", "pair_idx": sm["nd_pair"]}
    if tmpl.monotone_noninc and sm["ni_pair"] is not None:
        return "monotone_noninc_violation", {"kind": "monotone_noninc_violation", "pair_idx": sm["ni_pair"]}
    return None


def _verify_prog_abs_witness(
    tmpl: ProgramTemplate, io_cases: Sequence[Tuple[int, int]], allowed_effects: FrozenSet[str], wit: Dict[str, Any]
) -> bool:
    if not io_cases:
        return False
    kind = str(wit.get("kind", ""))
    if kind == "effect_violation":
        return not (tmpl.effects <= allowed_effects)
    if kind == "interval_abstract_refutation":
        xs = [x for x, _ in io_cases]
        ys = [y for _, y in io_cases]
        x_lo, x_hi = min(xs), max(xs)
        if x_hi <= x_lo:
            return False
        lo, hi = tmpl.abstract_interval(x_lo, x_hi)
        return min(ys) < lo or max(ys) > hi
    if kind == "sign_nonneg_violation":
        return tmpl.always_nonneg and min(y for _, y in io_cases) < 0
    if kind == "global_min_violation":
        return tmpl.global_min is not None and min(y for _, y in io_cases) < tmpl.global_min
    if kind == "global_max_violation":
        return tmpl.global_max is not None and max(y for _, y in io_cases) > tmpl.global_max
    if kind == "parity_even_violation":
        return tmpl.always_even and any((y % 2) != 0 for _, y in io_cases)
    if kind == "parity_odd_violation":
        return tmpl.always_odd and any((y % 2) == 0 for _, y in io_cases)
    if kind == "monotone_nondec_violation":
        pi = wit.get("pair_idx")
        if not (isinstance(pi, (tuple, list)) and len(pi) == 2 and tmpl.monotone_nondec):
            return False
        i, j = _strict_int(pi[0]), _strict_int(pi[1])
        if i is None or j is None:
            return False
        return 0 <= i < len(io_cases) and 0 <= j < len(io_cases) and io_cases[i][0] < io_cases[j][0] and io_cases[i][1] > io_cases[j][1]
    if kind == "monotone_noninc_violation":
        pi = wit.get("pair_idx")
        if not (isinstance(pi, (tuple, list)) and len(pi) == 2 and tmpl.monotone_noninc):
            return False
        i, j = _strict_int(pi[0]), _strict_int(pi[1])
        if i is None or j is None:
            return False
        return 0 <= i < len(io_cases) and 0 <= j < len(io_cases) and io_cases[i][0] < io_cases[j][0] and io_cases[i][1] < io_cases[j][1]
    return False


class ProgAbstractDomainProvider:
    """Provider 2A: Sound Effect + Interval + Parity + Monotonicity Abstract Interpreter."""

    provider_id: str = "prog_abs"

    def prepare_step(self, state: ProgTheoryState, contract: ProgContractBatch) -> Dict[str, Any]:
        b_dig = _prog_batch_content_digest(contract)
        hi_io = tuple((x, y) for x, y in contract.contract_io if abs(x) >= contract.guard_threshold)
        sm_all = _summarize_prog_io(contract.contract_io, contract.allowed_effects)
        sm_hi = _summarize_prog_io(hi_io, contract.allowed_effects)
        dom_obs = _prog_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, "LocalPatch")
        grp_obs = _prog_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, "GlobalRefactor")
        ob_info: Dict[int, Tuple[str, str, Optional[Dict[str, Any]]]] = {}
        for ob in dom_obs + grp_obs:
            oid = id(ob)
            if oid not in ob_info:
                ob_info[oid] = (ob.obs_id, _prog_ob_content_digest(ob), _summarize_prog_io(ob.contract_io, ob.allowed_effects))
        base_deps = (
            f"batch={b_dig}",
            f"thr={contract.guard_threshold}",
            f"eff={sorted(contract.allowed_effects)}",
            f"cver={contract.contract_version}",
        )
        return {
            "contract": contract,
            "b_dig": b_dig,
            "sm_all": sm_all,
            "sm_hi": sm_hi,
            "base_deps": base_deps,
            "dom_toks": tuple(f"ob={ob_info[id(ob)][0]}:{ob_info[id(ob)][1]}" for ob in dom_obs),
            "grp_toks": tuple(f"ob={ob_info[id(ob)][0]}:{ob_info[id(ob)][1]}" for ob in grp_obs),
            "dom_infos": [ob_info[id(ob)] for ob in dom_obs],
            "grp_infos": [ob_info[id(ob)] for ob in grp_obs],
        }

    def dependency_digest_fast(self, sctx: Dict[str, Any], candidate: CertifiedAction) -> Tuple[str, Tuple[str, ...]]:
        op = candidate.operator
        contract = sctx["contract"]
        if op == "GlobalRefactor":
            obs_toks = sctx["grp_toks"]
        elif op in ("LocalPatch", "CrossModuleUnify"):
            obs_toks = sctx["dom_toks"]
        else:
            obs_toks = ()
        return f"{contract.domain_id}:{op}", sctx["base_deps"] + obs_toks

    def dependency_digest(self, state: ProgTheoryState, contract: ProgContractBatch, candidate: CertifiedAction) -> Tuple[str, Tuple[str, ...]]:
        op = candidate.operator
        affected = _prog_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, op)
        obs_toks = tuple(f"ob={ob.obs_id}:{_prog_ob_content_digest(ob)}" for ob in affected)
        scope = f"{contract.domain_id}:{op}"
        deps = (
            f"batch={_prog_batch_content_digest(contract)}",
            f"thr={contract.guard_threshold}",
            f"eff={sorted(contract.allowed_effects)}",
            f"cver={contract.contract_version}",
        ) + obs_toks
        return scope, deps

    def screen_fast(self, sctx: Dict[str, Any], candidate: CertifiedAction) -> RefutationVerdict:
        tmpl = PROG_BY_ID[candidate.template_id]
        op = candidate.operator
        contract = sctx["contract"]
        hit = _abstract_refute_from_summary(tmpl, sctx["sm_hi"] if op == "ScopeGuardSplit" else sctx["sm_all"])
        if hit is not None:
            kind, wit = hit
            wit["target"] = "current_batch"
            wit["batch_digest"] = sctx["b_dig"]
            wit["contract_version"] = contract.contract_version
            return RefutationVerdict("REFUTED", kind, wit, (contract.obs_id,), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)
        if op in ("LocalPatch", "GlobalRefactor", "CrossModuleUnify"):
            infos = sctx["grp_infos"] if op == "GlobalRefactor" else sctx["dom_infos"]
            for obs_id, ob_dig, sm_ob in infos:
                hit_ob = _abstract_refute_from_summary(tmpl, sm_ob)
                if hit_ob is not None:
                    kind, wit = hit_ob
                    wit["target"] = "obligation"
                    wit["obs_id"] = obs_id
                    wit["ob_digest"] = ob_dig
                    wit["batch_digest"] = sctx["b_dig"]
                    wit["contract_version"] = contract.contract_version
                    return RefutationVerdict("REFUTED", f"ob_{kind}", wit, (contract.obs_id, obs_id), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)
        return RefutationVerdict("UNKNOWN", "none", {}, (), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)

    def screen(self, state: ProgTheoryState, contract: ProgContractBatch, candidate: CertifiedAction) -> RefutationVerdict:
        sctx = self.prepare_step(state, contract)
        return self.screen_fast(sctx, candidate)

    def verify_proof(self, state: ProgTheoryState, contract: ProgContractBatch, candidate: CertifiedAction, verdict: RefutationVerdict) -> bool:
        expected_scope = f"{contract.domain_id}:{candidate.operator}"
        canonical_scopes = (f"prog_conf:{expected_scope}|prog_abs:{expected_scope}",)
        if (
            not verdict.is_refuted
            or verdict.semantic_version != CHECKER_SEMANTIC_VERSION
            or not _scope_matches_exact(verdict.scope_key, canonical_scopes, expected_scope)
        ):
            return False
        wit = verdict.witness
        if not isinstance(wit, dict):
            return False
        if wit.get("contract_version") != contract.contract_version or wit.get("batch_digest") != _prog_batch_content_digest(contract):
            return False
        tmpl = PROG_BY_ID[candidate.template_id]
        kind = str(wit.get("kind", ""))
        target = wit.get("target")
        if target == "current_batch":
            if verdict.proof_kind != kind:
                return False
            io = tuple((x, y) for x, y in contract.contract_io if abs(x) >= contract.guard_threshold) if candidate.operator == "ScopeGuardSplit" else contract.contract_io
            return _verify_prog_abs_witness(tmpl, io, contract.allowed_effects, wit)
        if target == "obligation":
            if candidate.operator not in ("LocalPatch", "GlobalRefactor", "CrossModuleUnify"):
                return False
            if verdict.proof_kind != f"ob_{kind}":
                return False
            ob_id = wit.get("obs_id")
            ob_dig = wit.get("ob_digest")
            if not ob_dig:
                return False
            pool = _prog_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, candidate.operator)
            for ob in pool:
                if ob.obs_id == ob_id and _prog_ob_content_digest(ob) == ob_dig:
                    return _verify_prog_abs_witness(tmpl, ob.contract_io, ob.allowed_effects, wit)
        return False


class ProgObligationConflictProvider:
    """Provider 2B: Exact Deterministic Input-Output Contradiction (x0 -> y0 != y1) across overwritten obligations."""

    provider_id: str = "prog_conf"

    def prepare_step(self, state: ProgTheoryState, contract: ProgContractBatch) -> Dict[str, Any]:
        b_dig = _prog_batch_content_digest(contract)
        dom_obs = _prog_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, "LocalPatch")
        grp_obs = _prog_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, "GlobalRefactor")
        cur_vals: Dict[int, List[int]] = {}
        for x, y in contract.contract_io:
            cur_vals.setdefault(x, []).append(y)
        dom_set = {id(ob) for ob in dom_obs}
        grp_set = {id(ob) for ob in grp_obs}
        ob_digs: Dict[int, str] = {}
        dom_hit = grp_hit = None
        for ob in dom_obs + grp_obs:
            oid = id(ob)
            if oid in ob_digs:
                continue
            od = _prog_ob_content_digest(ob)
            ob_digs[oid] = od
            need_grp = oid in grp_set and grp_hit is None
            need_dom = oid in dom_set and dom_hit is None
            if need_grp or need_dom:
                found = None
                for x, y_ob in ob.contract_io:
                    if x in cur_vals:
                        for y_cur in cur_vals[x]:
                            if y_cur != y_ob:
                                found = {
                                    "obs_id": ob.obs_id, "ob_digest": od, "x": x, "y_cur": y_cur, "y_ob": y_ob,
                                    "batch_digest": b_dig, "contract_version": contract.contract_version,
                                }
                                break
                    if found is not None:
                        break
                if found is not None:
                    if need_grp:
                        grp_hit = found
                    if need_dom:
                        dom_hit = found
        return {
            "contract": contract,
            "base_deps": (f"batch={b_dig}", f"cver={contract.contract_version}"),
            "dom_toks": tuple(f"ob={ob.obs_id}:{ob_digs[id(ob)]}" for ob in dom_obs),
            "grp_toks": tuple(f"ob={ob.obs_id}:{ob_digs[id(ob)]}" for ob in grp_obs),
            "dom_hit": dom_hit,
            "grp_hit": grp_hit,
        }

    def dependency_digest_fast(self, sctx: Dict[str, Any], candidate: CertifiedAction) -> Tuple[str, Tuple[str, ...]]:
        op = candidate.operator
        contract = sctx["contract"]
        if op == "GlobalRefactor":
            obs_toks = sctx["grp_toks"]
        elif op in ("LocalPatch", "CrossModuleUnify"):
            obs_toks = sctx["dom_toks"]
        else:
            obs_toks = ()
        return f"{contract.domain_id}:{op}", sctx["base_deps"] + obs_toks

    def dependency_digest(self, state: ProgTheoryState, contract: ProgContractBatch, candidate: CertifiedAction) -> Tuple[str, Tuple[str, ...]]:
        op = candidate.operator
        affected = _prog_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, op)
        obs_toks = tuple(f"ob={ob.obs_id}:{_prog_ob_content_digest(ob)}" for ob in affected)
        return f"{contract.domain_id}:{op}", (
            f"batch={_prog_batch_content_digest(contract)}",
            f"cver={contract.contract_version}",
        ) + obs_toks

    def screen_fast(self, sctx: Dict[str, Any], candidate: CertifiedAction) -> RefutationVerdict:
        op = candidate.operator
        contract = sctx["contract"]
        if op not in ("LocalPatch", "GlobalRefactor", "CrossModuleUnify"):
            return RefutationVerdict("UNKNOWN", "none", {}, (), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)
        hit = sctx["grp_hit"] if op == "GlobalRefactor" else sctx["dom_hit"]
        if hit is not None:
            return RefutationVerdict(
                "REFUTED", "deterministic_io_contradiction", dict(hit),
                (contract.obs_id, hit["obs_id"]), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION,
            )
        return RefutationVerdict("UNKNOWN", "none", {}, (), f"{contract.domain_id}:{op}", CHECKER_SEMANTIC_VERSION)

    def screen(self, state: ProgTheoryState, contract: ProgContractBatch, candidate: CertifiedAction) -> RefutationVerdict:
        sctx = self.prepare_step(state, contract)
        return self.screen_fast(sctx, candidate)

    def verify_proof(self, state: ProgTheoryState, contract: ProgContractBatch, candidate: CertifiedAction, verdict: RefutationVerdict) -> bool:
        expected_scope = f"{contract.domain_id}:{candidate.operator}"
        canonical_scopes = (f"prog_conf:{expected_scope}|prog_abs:{expected_scope}",)
        if (
            not verdict.is_refuted
            or verdict.semantic_version != CHECKER_SEMANTIC_VERSION
            or verdict.proof_kind != "deterministic_io_contradiction"
            or not _scope_matches_exact(verdict.scope_key, canonical_scopes, expected_scope)
            or candidate.operator not in ("LocalPatch", "GlobalRefactor", "CrossModuleUnify")
        ):
            return False
        wit = verdict.witness
        if not isinstance(wit, dict):
            return False
        if wit.get("contract_version") != contract.contract_version or wit.get("batch_digest") != _prog_batch_content_digest(contract):
            return False
        ob_id = wit.get("obs_id")
        ob_dig = wit.get("ob_digest")
        x = _strict_int(wit.get("x"))
        if not ob_dig or x is None:
            return False
        cur_ys = [y for kx, y in contract.contract_io if kx == x]
        if not cur_ys:
            return False
        affected = _prog_overwritten_obligations(state, contract.domain_id, contract.ancestor_group, candidate.operator)
        for ob in affected:
            if ob.obs_id == ob_id and _prog_ob_content_digest(ob) == ob_dig:
                for ox, oy in ob.contract_io:
                    if ox == x and any(cy != oy for cy in cur_ys):
                        return True
        return False


def build_prog_screener() -> CertifiedRefutationScreener:
    return CertifiedRefutationScreener(
        providers=(ProgObligationConflictProvider(), ProgAbstractDomainProvider()),
        verify_every_refutation=True,
        enable_cache=True,
    )


def generate_prog_world(
    seed: int, *, regime: str, is_offline_source: bool = False, shift_phase: bool = False
) -> ProgWorld:
    rng = np.random.default_rng(seed)
    batches: List[ProgContractBatch] = []
    probes: List[ProgProbe] = []
    step = 0

    all_tids = [p.template_id for p in PROG_CATALOG]
    r2_off_tids = [p.template_id for p in PROG_CATALOG if p.stage2 in ("pure_id", "pure_dbl", "pure_inc", "pure_dec")]
    r2_on_tids = [p.template_id for p in PROG_CATALOG if p.stage2 in ("read_clip6", "read_shift2", "log_abs", "mut_shift3")]
    r4_off_tids = [p.template_id for p in PROG_CATALOG if p.effects == EFFECT_PURE and p.monotone_nondec]
    r4_on_tids = [p.template_id for p in PROG_CATALOG if not (p.effects == EFFECT_PURE and p.monotone_nondec)]
    assert set(r4_off_tids).isdisjoint(r4_on_tids) and len(r4_off_tids) >= 12 and len(r4_on_tids) >= 24

    def _pick(pool: List[str], exclude: Optional[str] = None) -> str:
        cands = [x for x in pool if x != exclude]
        return str(cands[int(rng.integers(0, len(cands)))])

    if regime == "R2_ShiftAndPremiseInv" and is_offline_source:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc, g_thr = r2_off_tids, r2_off_tids, 4, True, True, 9
    elif regime == "R2_ShiftAndPremiseInv" and not is_offline_source:
        # Live within-stream premise shift: worlds 0..2 use g_thr=9, worlds 3..5 shift live to g_thr=11 on SAME cache!
        base_pool, hi_pool, n_groups, inc_hi, inc_sc, g_thr = r2_on_tids, r2_on_tids, 4, True, True, (11 if shift_phase else 9)
    elif regime == "R4_UnseenCompOOD" and is_offline_source:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc, g_thr = r4_off_tids, r4_off_tids, 3, False, False, 9
    elif regime == "R4_UnseenCompOOD" and not is_offline_source:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc, g_thr = r4_on_tids, r4_on_tids, 5, True, True, 9
    else:
        base_pool, hi_pool, n_groups, inc_hi, inc_sc, g_thr = all_tids, all_tids, 4, True, True, 9

    for g in range(n_groups):
        grp = f"G{g}"
        base_tid = _pick(base_pool)
        hi_tid = _pick(hi_pool, exclude=base_tid)
        for _ in range(16):
            if any(PROG_BY_ID[hi_tid].eval_int(x) != PROG_BY_ID[base_tid].eval_int(x) for x in (-16, -g_thr, g_thr, 16)):
                break
            hi_tid = _pick(hi_pool, exclude=base_tid)
        d0 = f"{grp}_mod0"
        base_eff = PROG_BY_ID[base_tid].effects
        hi_eff = PROG_BY_ID[hi_tid].effects

        # High-entropy strictly disjoint partitions (>= 17 ints -> >294M distinct observations, zero cross-role collisions!)
        lo_domain = list(range(-(g_thr - 1), g_thr))
        lo_perm = [int(x) for x in rng.permutation(lo_domain)]
        lo_xs = sorted(lo_perm[:5])
        lo_h_xs = sorted(lo_perm[5:9])
        lo_probe_xs = sorted(lo_perm[9:13])
        assert set(lo_xs).isdisjoint(lo_h_xs) and set(lo_probe_xs).isdisjoint(set(lo_xs) | set(lo_h_xs))

        c_io_a = tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_xs)
        h_io_a = tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_h_xs)
        allow_a = frozenset(base_eff | (EFFECT_READ if rng.random() < 0.35 else EFFECT_PURE))
        batches.append(
            ProgContractBatch(
                obs_id=f"s{step}_{d0}_lo", step_index=step, domain_id=d0, ancestor_group=grp,
                contract_io=c_io_a, holdout_io=h_io_a, allowed_effects=allow_a,
                guard_threshold=g_thr, is_scarce=False, is_high_field_shift=False,
                contract_version=f"prog_gthr{g_thr}",
            )
        )
        step += 1

        if inc_hi:
            hi_domain = list(range(-22, -g_thr + 1)) + list(range(g_thr, 23))
            hi_perm = [int(x) for x in rng.permutation(hi_domain)]
            hi_xs = sorted(hi_perm[:6])
            hi_h_xs = sorted(hi_perm[6:11])
            hi_probe_xs = sorted(hi_perm[11:17])
            assert set(hi_xs).isdisjoint(hi_h_xs) and set(hi_probe_xs).isdisjoint(set(hi_xs) | set(hi_h_xs))

            c_io_b = tuple(
                [(x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_xs[:2]]
                + [(x, PROG_BY_ID[hi_tid].eval_int(x)) for x in hi_xs]
            )
            h_io_b = tuple(
                [(x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_h_xs[:2]]
                + [(x, PROG_BY_ID[hi_tid].eval_int(x)) for x in hi_h_xs]
            )
            allow_b = frozenset(base_eff | hi_eff)
            batches.append(
                ProgContractBatch(
                    obs_id=f"s{step}_{d0}_hi", step_index=step, domain_id=d0, ancestor_group=grp,
                    contract_io=c_io_b, holdout_io=h_io_b, allowed_effects=allow_b,
                    guard_threshold=g_thr, is_scarce=False, is_high_field_shift=True,
                    contract_version=f"prog_gthr{g_thr}",
                )
            )
            step += 1

        probes.append(ProgProbe(f"p_{d0}_lim", d0, tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_probe_xs), allow_a, True))
        if inc_hi:
            probes.append(ProgProbe(f"p_{d0}_hi", d0, tuple((x, PROG_BY_ID[hi_tid].eval_int(x)) for x in hi_probe_xs), frozenset(base_eff | hi_eff), False))

        if inc_sc:
            # High-entropy strictly disjoint scarce sibling partition (24 ints -> >698M distinct scarce observations!)
            d1 = f"{grp}_mod1_scarce"
            sc_domain = list(range(-12, 0)) + list(range(1, 13))
            sc_perm = [int(x) for x in rng.permutation(sc_domain)]
            sc_xs = sorted(sc_perm[:2])
            sc_h_xs = sorted(sc_perm[2:7])
            sc_probe_xs = sorted(sc_perm[7:13])
            assert set(sc_probe_xs).isdisjoint(set(sc_xs) | set(sc_h_xs))
            batches.append(
                ProgContractBatch(
                    obs_id=f"s{step}_{d1}", step_index=step, domain_id=d1, ancestor_group=grp,
                    contract_io=tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in sc_xs),
                    holdout_io=tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in sc_h_xs),
                    allowed_effects=allow_a, guard_threshold=g_thr, is_scarce=True, is_high_field_shift=False,
                    contract_version=f"prog_gthr{g_thr}",
                )
            )
            step += 1
            probes.append(ProgProbe(f"p_{d1}", d1, tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in sc_probe_xs), allow_a, False))

    seen_by_dom: Dict[str, set[int]] = {}
    for b in batches:
        s = seen_by_dom.setdefault(b.domain_id, set())
        s.update(x for x, _ in b.contract_io)
        s.update(x for x, _ in b.holdout_io)
    for pr in probes:
        p_xs = {x for x, _ in pr.io_cases}
        assert p_xs.isdisjoint(seen_by_dom.get(pr.domain_id, set())), f"Probe input overlap on {pr.domain_id}"

    return ProgWorld(world_id=f"prog_{regime}_{'off' if is_offline_source else 'on'}_s{seed}", regime=regime, seed=seed, batches=batches, probes=probes)


def prog_extract_public_context(state: ProgTheoryState, batch: ProgContractBatch) -> Dict[str, Any]:
    existing = state.domains.get(batch.domain_id)
    siblings = [d for did, d in state.domains.items() if did != batch.domain_id and d.ancestor_group == batch.ancestor_group]
    low_ok_high_bad = False
    if existing is not None:
        lo = [(x, y) for x, y in batch.contract_io if abs(x) < batch.guard_threshold]
        hi = [(x, y) for x, y in batch.contract_io if abs(x) >= batch.guard_threshold]
        if lo and hi and _check_prog_io(existing, lo, batch.allowed_effects) and (not _check_prog_io(existing, hi, batch.allowed_effects)):
            low_ok_high_bad = True
    io_sub = [(x, y) for x, y in batch.contract_io if abs(x) >= batch.guard_threshold] if low_ok_high_bad else list(batch.contract_io)
    ys = [y for _, y in io_sub] or [0]
    has_neg_y = any(y < 0 for y in ys)
    all_even_y = all((y % 2) == 0 for y in ys)
    all_odd_y = all((y % 2) != 0 for y in ys)
    nondec_viol = any(io_sub[i][0] < io_sub[j][0] and io_sub[i][1] > io_sub[j][1] for i in range(len(io_sub)) for j in range(len(io_sub)))
    noninc_viol = any(io_sub[i][0] < io_sub[j][0] and io_sub[i][1] < io_sub[j][1] for i in range(len(io_sub)) for j in range(len(io_sub)))
    return {
        "has_neg_y": has_neg_y,
        "all_even_y": all_even_y,
        "all_odd_y": all_odd_y,
        "nondec_viol": nondec_viol,
        "noninc_viol": noninc_viol,
        "allow_read": "READ_CACHE" in batch.allowed_effects,
        "allow_log": "WRITE_LOG" in batch.allowed_effects,
        "allow_mut": "MUTATE_STATE" in batch.allowed_effects,
        "has_existing": existing is not None,
        "has_siblings": len(siblings) > 0,
        "low_ok_high_bad": low_ok_high_bad,
        "is_scarce": batch.is_scarce,
        "dom_obs_count": len(state.domain_obligations(batch.domain_id)),
        "grp_obs_count": len(state.group_obligations(batch.ancestor_group)),
    }


def prog_base_features(ctx: Dict[str, Any], action: CertifiedAction) -> np.ndarray:
    tmpl = PROG_BY_ID[action.template_id]
    f: List[float] = [1.0]
    for op in PROG_OPS:
        f.append(1.0 if action.operator == op else 0.0)
    for s1 in ("id", "neg", "abs", "sq", "dbl", "tri", "inc", "dec", "clip4", "clip6", "relu", "nrelu"):
        f.append(1.0 if tmpl.stage1 == s1 else 0.0)
    for s2 in ("pure_id", "pure_dbl", "pure_inc", "pure_dec", "read_clip6", "read_shift2", "log_abs", "mut_shift3"):
        f.append(1.0 if tmpl.stage2 == s2 else 0.0)
    f.extend([
        1.0 if tmpl.always_nonneg else 0.0,
        1.0 if tmpl.always_even else 0.0,
        1.0 if tmpl.always_odd else 0.0,
        1.0 if tmpl.monotone_nondec else 0.0,
        1.0 if tmpl.monotone_noninc else 0.0,
        1.0 if ("READ_CACHE" in tmpl.effects) else 0.0,
        1.0 if ("WRITE_LOG" in tmpl.effects) else 0.0,
        1.0 if ("MUTATE_STATE" in tmpl.effects) else 0.0,
        tmpl.complexity_k / 4.0,
    ])
    # Public context x program semantic compatibility terms
    f.extend([
        1.0 if (ctx["has_neg_y"] and tmpl.always_nonneg) else 0.0,
        1.0 if ((not ctx["all_even_y"]) and tmpl.always_even) else 0.0,
        1.0 if ((not ctx["all_odd_y"]) and tmpl.always_odd) else 0.0,
        1.0 if (ctx["nondec_viol"] and tmpl.monotone_nondec) else 0.0,
        1.0 if (ctx["noninc_viol"] and tmpl.monotone_noninc) else 0.0,
        1.0 if ((not ctx["allow_read"]) and ("READ_CACHE" in tmpl.effects)) else 0.0,
        1.0 if ((not ctx["allow_log"]) and ("WRITE_LOG" in tmpl.effects)) else 0.0,
        1.0 if ((not ctx["allow_mut"]) and ("MUTATE_STATE" in tmpl.effects)) else 0.0,
    ])
    flags = (ctx["low_ok_high_bad"], ctx["has_existing"], ctx["has_siblings"], ctx["is_scarce"], ctx["dom_obs_count"] >= 1)
    for op in PROG_OPS:
        is_op = action.operator == op
        for fl in flags:
            f.append(1.0 if (is_op and fl) else 0.0)
    return np.asarray(f, dtype=np.float64)
