"""ALDD-v2 Exact Finite Reference Kernel (Gate 0.5).

Implements the frozen zero-P0 mathematical specification in `Hegel Machine/ALDD_V2_SPEC.md`:
  1. Immutable EvidenceLedger with exact `evidence_id` deduplication (zero double-counting;
     exact 0.0 direct main-likelihood gradient & Fisher info on R=1).
  2. SemanticAbstraction & FeasibilityEnvelope with compositional projections
     (phi_u = pi_{v->u} o phi_v), concretization monotonicity, and 3-valued logic
     (PROVED / REFUTED / UNKNOWN).
  3. ProofCarryingAuthStore & MinimalLaminarCover (statistical routing NEVER authorizes hard
     pruning or promotion; formal coverage promotion; SoundnessViolationError halt; O(h)
     unique minimum-cardinality subtree cover M(A)).
  4. Exact Gaussian groupwise shared-vs-private deviation Bayes Factor + 3-valued statistical
     states (SHARED_SUPPORTED / PRIVATE_SUPPORTED / UNRESOLVED) + exact Selective-Sharing
     Pythagoras Risk Identity.
  5. BirthTimeSpecialistAggregator (reserved Root prior mass rho_0 = rho > 0, summable future
     birth slots rho_j = (1 - rho) / (j * (j + 1)), immutable birth IDs, specialist abstention,
     exact predictive mixture, and exact Gaussian mixture moments preserving between-component
     covariance).
  6. ALDDGraph(topology="dag"|"tree") and representation-parity FlatDynamicScopedBank (K2).
"""

from __future__ import annotations

import builtins
import dis
import hashlib
import hmac
import json
import math
import operator
import struct
import weakref
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from threading import RLock
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import wraps
from types import CellType, CodeType, FunctionType, MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.linalg import solve_triangular


# ---------------------------------------------------------------------------
# 1. Immutable Evidence Ledger (Exact Deduplication & R=0 Nullity Discipline)
# ---------------------------------------------------------------------------

class SoundnessViolationError(RuntimeError):
    """Raised immediately when a verified positive contradicts a certified scope."""


class _EvidenceFeatures:
    """A required dataclass field with immutable bytes and a fresh NumPy header on read."""

    def __set__(self, record, x: np.ndarray) -> None:
        arr = np.array(x, dtype=np.float64, order="C", copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Evidence x must be finite")
        arr[arr == 0.0] = 0.0
        object.__setattr__(record, "_feature_shape", arr.shape)
        object.__setattr__(record, "_feature_bytes", arr.tobytes())

    def __get__(self, record, owner=None) -> np.ndarray:
        if record is None:
            raise AttributeError("x")
        return np.ndarray(record._feature_shape, dtype=np.float64, buffer=record._feature_bytes)


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    task_id: str
    scope_id: str
    contract_version: str
    x: np.ndarray = _EvidenceFeatures()
    r: int  # 0 = unrefuted, 1 = certified refuted
    y: float
    sigma2: float = 1.0
    proof_witness: Optional[str] = None
    content_digest: Optional[str] = None
    canonical_digest: str = field(init=False)

    def __post_init__(self) -> None:
        digest = _compute_record_system_digest(self)
        object.__setattr__(self, "r", int(self.r))
        object.__setattr__(self, "y", 0.0 if self.y == 0.0 else float(self.y))
        object.__setattr__(self, "sigma2", float(self.sigma2))
        object.__setattr__(self, "canonical_digest", digest)


def _compute_record_system_digest(rec: EvidenceRecord) -> str:
    identifiers = (rec.evidence_id, rec.task_id, rec.scope_id, rec.contract_version)
    if any(type(s) is not str for s in identifiers):
        raise TypeError("Evidence identifiers and contract version must be strings")
    if any(s is not None and type(s) is not str for s in (rec.proof_witness, rec.content_digest)):
        raise TypeError("Evidence proof_witness and content_digest must be strings or None")
    if rec.r not in (0, 1):
        raise ValueError(f"r must be 0 or 1, got {rec.r}")
    if rec.sigma2 <= 0.0 or not math.isfinite(rec.sigma2):
        raise ValueError(f"sigma2 must be positive finite, got {rec.sigma2}")
    if not math.isfinite(rec.y):
        raise ValueError("Evidence y must be finite")
    # Each string is a sequence of Python codepoints, including lone surrogates.
    # The optional caller digest is an independent ledger binding.
    strings = [None if s is None else ["str", list(map(ord, s))]
               for s in (*identifiers, rec.proof_witness)]
    arr = rec.x
    metadata = (arr.shape, int(rec.r), strings)
    digest = hashlib.sha256(json.dumps(metadata, separators=(",", ":")).encode("ascii"))
    digest.update(arr.astype(">f8", copy=False).tobytes())
    digest.update(struct.pack("!dd", 0.0 if rec.y == 0.0 else rec.y, rec.sigma2))
    return digest.hexdigest()


class EvidenceLedger:
    """Append-only global store guaranteeing zero double-counting by evidence_id."""

    # Serialize the short publication step. Prediction and scoring run outside it.
    _lock = RLock()

    def __init__(self) -> None:
        self._records: Dict[str, EvidenceRecord] = {}
        self._observe_depth: int = 0
        self._observe_owner: Optional[object] = None
        self._observe_tainted: bool = False

    def validate_can_add(self, rec: EvidenceRecord) -> None:
        rec_type = type(rec)
        if rec_type is not EvidenceRecord:
            if issubclass(rec_type, EvidenceRecord):
                raise ValueError("EvidenceLedger requires exact EvidenceRecord (unverified subclass canonical_digest)")
            raise TypeError("EvidenceLedger requires an EvidenceRecord")
        digest = _compute_record_system_digest(rec)
        cached = getattr(rec, "canonical_digest", None)
        if type(cached) is not str or cached != digest:
            raise ValueError("Cached canonical_digest disagrees with the system digest")
        existing = self._records.get(rec.evidence_id)
        if existing is not None and (
            _compute_record_system_digest(existing) != digest or existing.content_digest != rec.content_digest
        ):
            raise ValueError(f"Conflicting duplicate evidence_id={rec.evidence_id!r}")

    def _add_committed(self, rec: EvidenceRecord, *, owner: Optional[object] = None) -> str:
        with self._lock:
            if self._observe_depth != 1 or owner is None or self._observe_owner is not owner:
                if self._observe_depth > 0:
                    self._observe_tainted = True
                raise RuntimeError("Committed ledger write requires the active top-level causal observer")
            self.validate_can_add(rec)
            self._records.setdefault(rec.evidence_id, rec)
        return rec.evidence_id

    def add(self, rec: EvidenceRecord) -> str:
        with self._lock:
            if self._observe_depth > 0:
                self._observe_tainted = True
                raise RuntimeError("Reentrant ledger write forbidden during observe_and_update_causal")
            self.validate_can_add(rec)
            self._records.setdefault(rec.evidence_id, rec)
        return rec.evidence_id

    def get(self, evidence_id: str) -> EvidenceRecord:
        return self._records[evidence_id]

    def __len__(self) -> int:
        return len(self._records)

    def deduplicated_records(self, evidence_ids: Iterable[str]) -> List[EvidenceRecord]:
        unique_ids = sorted(set(evidence_ids))
        return [self._records[eid] for eid in unique_ids]

    def deduplicated_unrefuted(self, evidence_ids: Iterable[str]) -> List[EvidenceRecord]:
        return [rec for rec in self.deduplicated_records(evidence_ids) if rec.r == 0]


def _decimal_solve(matrix: List[List[Decimal]], rhs: List[List[Decimal]]) -> List[List[Decimal]]:
    """Solve a dense multi-right-hand-side system using partial pivoting."""
    n = len(matrix)
    a = [row + values for row, values in zip(matrix, rhs)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(a[i][col]))
        if not a[pivot][col]:
            raise np.linalg.LinAlgError("Singular Gaussian precision")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [v / scale for v in a[col]]
        for i, row in enumerate(a):
            if i != col and row[col]:
                factor = row[col]
                a[i] = [v - factor * p for v, p in zip(row, a[col])]
    return [row[n:] for row in a]


def _fit_stiff_gaussian(
    rows: np.ndarray, y: np.ndarray, variances: np.ndarray, prior_mu: np.ndarray, target_dim: int,
    prior_precision: Optional[float | np.ndarray], prior_covariance: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Form the precision from original (x, y, sigma²) at high precision."""
    n = len(prior_mu)
    identity = [[Decimal(int(i == j)) for j in range(n)] for i in range(n)]
    dec = Decimal.from_float
    with localcontext() as ctx:
        # Budget for both Gram products and signed natural-parameter products.
        # A small label or prior contribution must survive cancellation of two
        # very large terms even when all rows have the same variance.
        scales = [0]
        prior = prior_covariance if prior_covariance is not None else prior_precision
        prior_exps = [dec(float(v)).adjusted() for v in np.asarray(prior).flat if v]
        mu_exps = [dec(v).adjusted() for v in prior_mu if v]
        scales.extend(prior_exps)
        scales.extend(mu_exps)
        if prior_covariance is not None:
            prior_exps = [-e for e in prior_exps]
            scales.extend(prior_exps)
        if prior_exps and mu_exps:
            scales.extend((min(prior_exps) + min(mu_exps), max(prior_exps) + max(mu_exps)))
        for row, obs, variance in zip(rows, y, variances):
            v_exp = dec(variance).adjusted()
            x_exps = [dec(x).adjusted() for x in row if x]
            scales.append(v_exp)
            scales.extend(x_exps)
            scales.extend(2 * e - v_exp for e in x_exps)
            if obs:
                y_exp = dec(obs).adjusted()
                scales.append(y_exp)
                scales.extend(e + y_exp - v_exp for e in x_exps)
        max_exp_span = max(scales) - min(scales)
        ctx.prec = max(120, 2 * max_exp_span + 100)
        if prior_covariance is not None:
            cov = [[dec(v) for v in row] for row in prior_covariance]
            precision = _decimal_solve(cov, identity)
        elif np.isscalar(prior_precision):
            precision = [[dec(prior_precision) * v for v in row] for row in identity]
        else:
            precision = [[dec(v) for v in row] for row in prior_precision]
        mu = [dec(v) for v in prior_mu]
        natural_terms = [[p * m for p, m in zip(row, mu) if p and m] for row in precision]
        for row, obs, sigma2 in zip(rows, y, variances):
            inv_s2 = 1 / dec(sigma2)
            x = [(i, dec(v)) for i, v in enumerate(row) if v]
            for i, xi in x:
                weighted_x = xi * inv_s2
                natural_terms[i].append(weighted_x * dec(obs))
                for j, xj in x:
                    precision[i][j] += weighted_x * xj
        # Only the target covariance columns and the posterior mean are needed.
        natural = [sum(sorted(terms, key=abs), Decimal(0)) for terms in natural_terms]
        rhs = [[g] + row[-target_dim:] for g, row in zip(natural, identity)]
        fitted = _decimal_solve(precision, rhs)[-target_dim:]
        cov = [row[1:] for row in fitted]
        marginal = precision
        if n != target_dim:
            marginal = _decimal_solve(cov, [row[-target_dim:] for row in identity[-target_dim:]])
        return (np.array([row[0] for row in fitted], dtype=float),
                np.array(cov, dtype=float), np.array(marginal, dtype=float))


def _has_cancellation(term_scale: np.ndarray, survived: np.ndarray, factor: float = 1e-3) -> bool:
    """True iff any coordinate lost > ~3 decimal digits (survived < factor * term_scale), overflow-free."""
    if not (np.all(np.isfinite(term_scale)) and np.all(np.isfinite(survived))):
        return True
    big = term_scale >= 1e-200
    if np.any(big) and np.any(survived[big] < term_scale[big] * factor):
        return True
    small = (~big) & (term_scale > 0.0)
    if np.any(small):
        inv_factor = 1.0 / factor
        s_small = survived[small]
        t_small = term_scale[small]
        need_check = s_small < 1e-200
        if np.any(need_check) and np.any(t_small[need_check] > s_small[need_check] * inv_factor):
            return True
    return False


def _fit_whitened_gaussian(
    rows: np.ndarray,
    y: np.ndarray,
    variances: np.ndarray,
    prior_rows: np.ndarray,
    prior_mu: np.ndarray,
    target_dim: int,
    *,
    prior_precision: Optional[float | np.ndarray] = None,
    prior_covariance: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """QR of the full whitened design, with private columns before target columns.

    Integrating the private variables removes the leading triangular block. The
    trailing block is the square root of marginal precision on the target.
    """
    # Put high-precision observations before the prior so Householder reduction
    # acts on the leading data scale directly even when sigma is tiny.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            sigma = np.sqrt(variances)
            design = np.vstack((rows / sigma[:, None], prior_rows))
            rhs = np.concatenate((y / sigma, prior_rows @ prior_mu))
            q, r = np.linalg.qr(design, mode="reduced")
            diag = np.abs(r.diagonal())
            cond_est = float(np.linalg.cond(r))
            if diag.min() <= 0.0 or not math.isfinite(cond_est) or cond_est > 1e4:
                return _fit_stiff_gaussian(rows, y, variances, prior_mu, target_dim,
                                           prior_precision, prior_covariance)
            target_r = r[-target_dim:, -target_dim:]
            q_target = q[:, -target_dim:]
            q_t_rhs = q_target.T @ rhs
            # Componentwise cancellation guard on orthogonal projection q_target.T @ rhs.
            term_abs = np.abs(q_target) * np.abs(rhs)[:, None]
            comp_max = np.max(term_abs, axis=0) if term_abs.size else np.zeros(target_dim, dtype=np.float64)
            comp_net = np.abs(q_t_rhs)
            if _has_cancellation(comp_max, comp_net, 1e-3):
                return _fit_stiff_gaussian(rows, y, variances, prior_mu, target_dim,
                                           prior_precision, prior_covariance)
            mu = solve_triangular(target_r, q_t_rhs)
            # Componentwise cancellation guard on triangular back-substitution:
            # r_ii * mu_i = q_t_rhs_i - sum_{j>i} r_ij * mu_j, plus global Householder cross-talk guard.
            diag_term = np.abs(np.diag(target_r)) * np.abs(mu)
            abs_r_abs_mu = np.abs(target_r) @ np.abs(mu)
            back_scale = np.maximum(comp_net, abs_r_abs_mu)
            max_global_scale = max(
                float(np.max(np.abs(rhs))) if rhs.size else 0.0,
                float(np.max(abs_r_abs_mu)) if abs_r_abs_mu.size else 0.0,
            )
            if (
                not np.all(np.isfinite(mu))
                or _has_cancellation(back_scale, diag_term, 1e-3)
                or _has_cancellation(np.full(target_dim, max_global_scale, dtype=np.float64), diag_term, 1e-4)
            ):
                return _fit_stiff_gaussian(rows, y, variances, prior_mu, target_dim,
                                           prior_precision, prior_covariance)
            r_inv = solve_triangular(target_r, np.eye(target_dim))
            cov = r_inv @ r_inv.T
            prec = target_r.T @ target_r
            if not (np.all(np.isfinite(cov)) and np.all(np.isfinite(prec))):
                return _fit_stiff_gaussian(rows, y, variances, prior_mu, target_dim,
                                           prior_precision, prior_covariance)
            return mu, cov, prec
    except (FloatingPointError, np.linalg.LinAlgError):
        return _fit_stiff_gaussian(rows, y, variances, prior_mu, target_dim,
                                   prior_precision, prior_covariance)


def _record_arrays(
    records: Sequence[EvidenceRecord], dim: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.array([rec.x for rec in records]).reshape(len(records), dim),
            np.array([rec.y for rec in records], dtype=float),
            np.array([rec.sigma2 for rec in records], dtype=float))


def fit_deduplicated_gaussian_posterior(
    ledger: EvidenceLedger,
    evidence_ids: Iterable[str],
    prior_mu: np.ndarray,
    prior_prec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Condition on deduplicated R=0 observations. R=1 gradient and Fisher are zero."""
    prior_mu = np.asarray(prior_mu, dtype=np.float64)
    prior_prec = np.asarray(prior_prec, dtype=np.float64)
    diag = np.diag(prior_prec)
    if np.array_equal(prior_prec, np.diag(diag)) and np.all(diag >= 0):
        prior_rows = np.diag(np.sqrt(diag))
    else:
        try:
            prior_rows = np.linalg.cholesky(prior_prec).T
        except np.linalg.LinAlgError:
            # A semidefinite prior may still have a proper posterior after observations.
            eigvals, eigvecs = np.linalg.eigh(prior_prec)
            tol = len(diag) * np.finfo(np.float64).eps * np.max(np.abs(eigvals))
            if eigvals[0] < -tol:
                raise
            prior_rows = np.sqrt(np.maximum(eigvals, 0.0))[:, None] * eigvecs.T
    d = len(prior_mu)
    obs = _record_arrays(ledger.deduplicated_unrefuted(evidence_ids), d)
    mu, cov, prec = _fit_whitened_gaussian(*obs, prior_rows, prior_mu, d, prior_precision=prior_prec)
    return mu, cov, prec, 0.0, 0.0


def fit_shared_private_lca_posterior(
    ledger: EvidenceLedger,
    evidence_ids: Iterable[str],
    sharing_mask: FrozenSet[int],
    group_dims: Tuple[int, ...],
    tau_0: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Pool shared coordinates and marginalize one private vector per task by QR."""
    mu, cov, _, g_ref, f_ref = fit_full_joint_node_posterior(
        ledger, (), sharing_mask, [(evidence_ids, sharing_mask)], group_dims, tau_0
    )
    return mu, cov, g_ref, f_ref


def fit_full_joint_node_posterior(
    ledger: EvidenceLedger,
    node_evidence_ids: Iterable[str],
    node_sharing_mask: FrozenSet[int],
    parent_specs: Sequence[Tuple[Iterable[str], FrozenSet[int]]],
    group_dims: Tuple[int, ...],
    tau_0: float,
    *,
    shared_extra_var: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit the local adjacent-evidence model over target and task-private coordinates.

    Each unrefuted row contributes once. Own rows measure the target directly.
    For a parent-only row the union of its parents' covered groups selects the
    target coordinates, and the other coordinates measure that task's nuisances.
    """
    d = sum(group_dims)
    node_ids = set(node_evidence_ids)
    own_rows, own_y, own_var = _record_arrays(ledger.deduplicated_unrefuted(node_ids), d)

    shared_groups: Dict[str, Set[int]] = {}
    for parent_ids, parent_mask in parent_specs:
        shared = parent_mask & node_sharing_mask
        if shared:
            for eid in set(parent_ids) - node_ids:
                shared_groups.setdefault(eid, set()).update(shared)

    # For each task, a private coordinate denotes the same parameter on every row
    # where that coordinate is not shared, including rows from overlapping parents.
    groups = np.repeat(np.arange(len(group_dims)), group_dims)
    private_slots: Dict[Tuple[str, int], int] = {}
    covered = np.zeros(d, dtype=bool)
    ancestor_data = []
    for rec in ledger.deduplicated_unrefuted(shared_groups):
        shared_cols = np.array([g in shared_groups[rec.evidence_id] for g in groups])
        covered |= shared_cols
        slots = [private_slots.setdefault((rec.task_id, int(c)), len(private_slots))
                 for c in np.flatnonzero(~shared_cols)]
        ancestor_data.append((rec, shared_cols, slots))

    n_private = len(private_slots)
    joint_dim = n_private + d
    ancestor_rows = np.zeros((len(ancestor_data), joint_dim))
    ancestor_y = np.empty(len(ancestor_data))
    ancestor_var = np.empty(len(ancestor_data))
    for i, (rec, shared_cols, slots) in enumerate(ancestor_data):
        ancestor_rows[i, n_private:][shared_cols] = rec.x[shared_cols]
        ancestor_rows[i, slots] = rec.x[~shared_cols]
        ancestor_y[i] = rec.y
        ancestor_var[i] = rec.sigma2

    prior_rows = math.sqrt(tau_0) * np.eye(joint_dim)
    prior_mu = np.zeros(joint_dim)
    prior_cov = None
    if shared_extra_var > 0.0 and np.any(covered):
        if shared_extra_var * tau_0 < 1e-8:
            # Squared QR condition threshold. A stiff cavity's small eigenvalue
            # and its drift can both disappear when its covariance is rounded to
            # binary64. Keep the base and drifted target in one Decimal system.
            covered_cols = np.flatnonzero(covered)
            k = len(covered_cols)
            target_start = n_private + k
            target_cols = target_start + covered_cols
            joint = np.pad(ancestor_rows, ((0, 0), (k, 0)))
            joint[:, :k] = joint[:, target_cols]
            joint[:, target_cols] = 0.
            # base - target ~ N(0, shared_extra_var) per covered coordinate
            coupling = np.zeros((k, joint.shape[1]))
            coupling[:, :k] = np.eye(k)
            coupling[np.arange(k), target_cols] = -1.
            observations = np.vstack((joint, coupling, np.pad(own_rows, ((0, 0), (target_start, 0)))))
            outcomes = np.concatenate((ancestor_y, np.zeros(k), own_y))
            variances = np.concatenate((ancestor_var, np.full(k, shared_extra_var), own_var))
            # The Gaussian prior belongs to the base. Its conditional density
            # supplies the entire prior on each drifted target coordinate.
            diagonal = np.full(joint.shape[1], tau_0, dtype=float)
            diagonal[target_cols] = 0.
            mu, cov, prec = _fit_stiff_gaussian(observations, outcomes, variances, np.zeros(len(diagonal)),
                                                d, np.diag(diagonal), None)
            return mu, cov, prec, 0.0, 0.0
        prior_mu, prior_cov, _ = _fit_whitened_gaussian(
            ancestor_rows, ancestor_y, ancestor_var, prior_rows, prior_mu, d, prior_precision=tau_0
        )
        prior_cov[covered, covered] += shared_extra_var
        prior_rows = solve_triangular(np.linalg.cholesky(prior_cov), np.eye(d), lower=True)
        obs_rows, obs_y, obs_var = own_rows, own_y, own_var
    else:
        own_joint = np.pad(own_rows, ((0, 0), (n_private, 0)))
        obs_rows = np.vstack((ancestor_rows, own_joint))
        obs_y = np.concatenate((ancestor_y, own_y))
        obs_var = np.concatenate((ancestor_var, own_var))
    mu, cov, prec = _fit_whitened_gaussian(obs_rows, obs_y, obs_var, prior_rows, prior_mu, d,
                                           prior_precision=tau_0, prior_covariance=prior_cov)
    return mu, cov, prec, 0.0, 0.0


# ---------------------------------------------------------------------------
# 2. Semantic Abstraction & Bidirectional Feasibility Envelopes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SemanticAbstraction:
    """Explicit abstraction morphism phi_u : X -> Z_u over coordinate groups."""

    group_mask: FrozenSet[int]
    group_dims: Tuple[int, ...]

    def __post_init__(self) -> None:
        g_count = len(self.group_dims)
        for g in self.group_mask:
            if g < 0 or g >= g_count:
                raise ValueError(f"Group index {g} out of range [0, {g_count})")

    @property
    def total_dim(self) -> int:
        return int(sum(self.group_dims))

    def group_slice(self, g: int) -> slice:
        start = int(sum(self.group_dims[:g]))
        return slice(start, start + int(self.group_dims[g]))

    def kept_indices(self) -> np.ndarray:
        idx: List[int] = []
        for g in sorted(self.group_mask):
            sl = self.group_slice(g)
            idx.extend(range(sl.start, sl.stop))
        return np.asarray(idx, dtype=np.int64)

    def project(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        idx = self.kept_indices()
        if idx.size == 0:
            return np.zeros(0, dtype=np.float64)
        return x_arr[idx].copy()

    def is_coarser_than(self, finer: "SemanticAbstraction") -> bool:
        return self.group_dims == finer.group_dims and self.group_mask <= finer.group_mask

    def compose_from_finer(self, finer: "SemanticAbstraction", z_fine: np.ndarray) -> np.ndarray:
        """Exact morphism pi_{v->u}(z_v) satisfying phi_u(x) == pi_{v->u}(phi_v(x))."""
        if not self.is_coarser_than(finer):
            raise ValueError(
                f"Cannot project from {sorted(finer.group_mask)} to non-subset {sorted(self.group_mask)}"
            )
        z_fine_arr = np.asarray(z_fine, dtype=np.float64)
        pos = 0
        out_slices: List[np.ndarray] = []
        for g in sorted(finer.group_mask):
            gd = int(self.group_dims[g])
            if g in self.group_mask:
                out_slices.append(z_fine_arr[pos : pos + gd])
            pos += gd
        if not out_slices:
            return np.zeros(0, dtype=np.float64)
        return np.concatenate(out_slices)

    def concretization_indices(
        self, z: np.ndarray, discrete_universe: np.ndarray, atol: float = 1e-12
    ) -> FrozenSet[int]:
        """Exact finite concretization Gamma_u(z) = {i : phi_u(x_i) == z}."""
        z_arr = np.asarray(z, dtype=np.float64)
        matched: Set[int] = set()
        for i in range(discrete_universe.shape[0]):
            proj = self.project(discrete_universe[i])
            if proj.shape == z_arr.shape and np.allclose(proj, z_arr, atol=atol, rtol=0.0):
                matched.add(i)
        return frozenset(matched)


@dataclass
class FeasibilityEnvelope:
    """Certified 3-valued bidirectional feasibility bounds [f_low, f_high]."""

    f_low: int = 0
    f_high: int = 1
    seen_positive: bool = False
    seen_negative: bool = False

    def __post_init__(self) -> None:
        if self.f_low not in (0, 1) or self.f_high not in (0, 1) or self.f_low > self.f_high:
            raise ValueError(f"Invalid envelope bounds ({self.f_low}, {self.f_high})")

    @property
    def status(self) -> str:
        if self.f_low == 1 and self.f_high == 1:
            return "PROVED"
        if self.f_low == 0 and self.f_high == 0:
            return "REFUTED"
        return "UNKNOWN"

    @property
    def width(self) -> int:
        return int(self.f_high - self.f_low)

    def observe_positive_witness(self) -> None:
        """A verified positive proves F_high == 1 (non-empty feasible set)."""
        if self.f_high == 0:
            raise SoundnessViolationError(
                "Positive witness observed inside an envelope previously certified REFUTED (f_high=0)."
            )
        self.seen_positive = True
        self.f_high = 1

    def observe_negative_witness(self) -> None:
        """A single negative proves F_low == 0 ONLY; NEVER sets F_high == 0."""
        if self.f_low == 1:
            raise SoundnessViolationError(
                "Negative witness observed inside an envelope previously certified PROVED (f_low=1)."
            )
        self.seen_negative = True
        self.f_low = 0

    def certify_refuted(self, *, has_formal_proof: bool) -> None:
        if not has_formal_proof:
            raise PermissionError("Cannot certify REFUTED (f_high=0) without a formal proof.")
        if self.seen_positive:
            raise SoundnessViolationError(
                "Cannot certify REFUTED on an envelope with an existing verified positive witness."
            )
        self.f_low = 0
        self.f_high = 0

    def certify_proved(self, *, has_formal_proof: bool) -> None:
        if not has_formal_proof:
            raise PermissionError("Cannot certify PROVED (f_low=1) without a formal proof.")
        if self.seen_negative:
            raise SoundnessViolationError(
                "Cannot certify PROVED on an envelope with an existing negative witness."
            )
        self.f_low = 1
        self.f_high = 1

    @staticmethod
    def exact_from_concretization(
        concretization_idx: FrozenSet[int], true_feasibility: Sequence[int]
    ) -> "FeasibilityEnvelope":
        if not concretization_idx:
            raise ValueError("Concretization set must be non-empty.")
        vals = [int(true_feasibility[i]) for i in concretization_idx]
        return FeasibilityEnvelope(f_low=min(vals), f_high=max(vals))


# ---------------------------------------------------------------------------
# 3. Proof-Carrying Authorization Store & Exact Minimal Laminar Subtree Cover
# ---------------------------------------------------------------------------

def _typed_value(value: Any) -> Any:
    """Type-preserving JSON payload for immutable predicate data."""
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return [kind.__name__, value]
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("Predicate numbers must be finite.")
        return ["float", value.hex()]
    if kind is bytes:
        return ["bytes", value.hex()]
    if kind is tuple:
        return ["tuple", [_typed_value(v) for v in value]]
    if kind is frozenset:
        members = sorted((_typed_value(v) for v in value), key=json.dumps)
        return ["frozenset", members]
    raise TypeError(f"Unsupported or mutable predicate value: {kind.__name__}")


def _predicate_digest(payload: Any) -> str:
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(data).hexdigest()


_COMPARISONS = MappingProxyType({
    "eq": operator.eq, "neq": operator.ne, "lt": operator.lt,
    "le": operator.le, "gt": operator.gt, "ge": operator.ge,
})


@dataclass(frozen=True, slots=True)
class CanonicalPredicate:
    operator: str
    params: Tuple[Any, ...] = ()
    checker_version: str = "c0_v1"
    contract_digest: str = ""
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        if any(type(s) is not str for s in
               (self.operator, self.checker_version, self.contract_digest, self.schema_version)):
            raise TypeError("Predicate metadata must be strings.")
        if type(self.params) is not tuple:
            raise TypeError("Predicate params must be a tuple.")
        op, args = self.operator, self.params
        if op in ("not", "and", "or"):
            if op == "not" and len(args) != 1:
                raise ValueError("not requires exactly one operand.")
            if any(type(arg) is not CanonicalPredicate for arg in args):
                raise TypeError("Boolean operands must be canonical predicates.")
            return
        _typed_value(args)
        if op in _COMPARISONS or op == "in_set":
            arity = 1
        elif op in ("bit_eq", "bit_neq", "mod_eq"):
            arity = 2
        elif op in ("always_false", "always_true"):
            arity = 0
        elif op == "native_c0_refuted_set":
            arity = 3
        else:
            raise ValueError(f"Unknown canonical predicate operator: {op!r}")
        if len(args) != arity:
            raise ValueError(f"{op} requires {arity} parameters.")
        if op == "in_set" and type(args[0]) is not frozenset:
            raise TypeError("in_set requires a frozenset.")
        if op in ("bit_eq", "bit_neq") and type(args[0]) is not int:
            raise TypeError("Bit index must be an integer.")
        if op == "mod_eq" and (type(args[0]) not in (int, float) or args[0] == 0):
            raise ValueError("mod_eq requires a nonzero numeric divisor.")
        if op == "native_c0_refuted_set":
            contract, obligation, keys = args
            if any(type(s) is not str or not s for s in (contract, obligation)):
                raise ValueError("Native refutations require contract and obligation digests.")
            if self.contract_digest and self.contract_digest != contract:
                raise ValueError("Native refutation contract digest mismatch.")
            if type(keys) is not frozenset:
                raise TypeError("Native refuted keys must be a frozenset.")

    def canonical_digest(self) -> str:
        if self.operator in ("not", "and", "or"):
            params = ["operands", [arg.canonical_digest() for arg in self.params]]
        else:
            params = _typed_value(self.params)
        return _predicate_digest([self.operator, params, self.checker_version,
                                  self.contract_digest, self.schema_version])


def _check_predicate_version(pred: CanonicalPredicate) -> None:
    if type(pred) is not CanonicalPredicate:
        raise TypeError("Expected an immutable canonical predicate.")
    if (pred.checker_version, pred.schema_version) != ("c0_v1", "1.0"):
        raise ValueError("Unsupported canonical predicate checker or schema version.")
    if pred.operator in ("not", "and", "or"):
        for operand in pred.params:
            _check_predicate_version(operand)


def evaluate_canonical_predicate(pred: CanonicalPredicate, candidate: Any) -> bool:
    _check_predicate_version(pred)
    op, args = pred.operator, pred.params
    if op in _COMPARISONS:
        return bool(_COMPARISONS[op](candidate, args[0]))
    if op == "in_set":
        return candidate in args[0]
    if op in ("bit_eq", "bit_neq"):
        if isinstance(candidate, dict) and "sym" in candidate:
            symbols = candidate["sym"]
        else:
            symbols = getattr(candidate, "sym", candidate)
        same = bool(symbols[args[0]] == args[1])
        return same if op == "bit_eq" else not same
    if op == "mod_eq":
        return bool(candidate % args[0] == args[1])
    if op == "not":
        return not evaluate_canonical_predicate(args[0], candidate)
    if op == "and":
        return all(evaluate_canonical_predicate(arg, candidate) for arg in args)
    if op == "or":
        return any(evaluate_canonical_predicate(arg, candidate) for arg in args)
    if op in ("always_true", "always_false"):
        return op == "always_true"
    if op == "native_c0_refuted_set":
        # The native verifier supplies candidate keys under this contract and obligation.
        contract, obligation, keys = args
        if isinstance(candidate, dict):
            if (candidate.get("contract_digest", contract) != contract
                    or candidate.get("obligation_digest", obligation) != obligation):
                return False
            candidate = candidate["candidate_key"]
        identity = _typed_value(candidate)
        if candidate not in keys:
            return False
        # A proof naming integer 1 cannot authorize the distinct boolean or float key.
        return any(candidate == key and identity == _typed_value(key) for key in keys)
    raise ValueError(f"Unknown canonical predicate operator: {op!r}")


def _freeze_legacy_rule(rule_fn: Callable[[Any], bool]) -> FunctionType:
    """Copy immutable bindings so rebinding a Python name cannot change registered authority."""
    if type(rule_fn) is not FunctionType:
        raise TypeError("Legacy rules must be Python functions with immutable inputs.")
    defaults = rule_fn.__defaults__
    kwdefaults = rule_fn.__kwdefaults__ or {}
    cells = tuple(cell.cell_contents for cell in (rule_fn.__closure__ or ()))
    _typed_value((defaults, tuple(kwdefaults.items()), cells))
    # Legacy rules support immutable globals and a small set of pure builtins.
    # Reject nested code and dynamic lookup rather than propagating uninspectable state.
    code = rule_fn.__code__
    writes_external = {"STORE_DEREF", "DELETE_DEREF", "STORE_GLOBAL", "DELETE_GLOBAL", "IMPORT_NAME"}
    if any(op.opname in writes_external for op in dis.get_instructions(code)):
        raise ValueError("Legacy predicates cannot modify external bindings or import state.")
    if any(isinstance(c, CodeType) for c in code.co_consts):
        raise ValueError("Nested executable code in legacy predicates is unsupported.")
    pure_builtins = ("abs", "all", "any", "bool", "bytes", "float", "frozenset",
                     "int", "len", "max", "min", "round", "str", "sum", "tuple")
    globals_copy: Dict[str, Any] = {"__builtins__": {}}
    for name in code.co_names:
        if name in rule_fn.__globals__:
            value = rule_fn.__globals__[name]
            _typed_value(value)
            globals_copy[name] = value
        elif name in rule_fn.__builtins__:
            if name not in pure_builtins or rule_fn.__builtins__[name] is not getattr(builtins, name):
                raise ValueError(f"Unsupported builtin in legacy predicate: {name}")
            globals_copy["__builtins__"][name] = rule_fn.__builtins__[name]
    closure = tuple(CellType(v) for v in cells) if cells else None
    frozen = FunctionType(code, globals_copy, rule_fn.__name__, defaults, closure)
    frozen.__kwdefaults__ = dict(kwdefaults)
    return frozen


def _canonical_predicate_fingerprint(
    rule_fn: Callable[[Any], bool],
    *,
    canonical_predicate_hash: str = "",
    checker_version: str = "c0_v1",
) -> str:
    fn = _freeze_legacy_rule(rule_fn)
    code = fn.__code__
    globals_used = tuple((name, fn.__globals__[name]) for name in code.co_names
                         if name in fn.__globals__)
    identity = (code.co_code, code.co_consts, code.co_names, code.co_varnames,
                code.co_freevars, code.co_cellvars, code.co_argcount,
                code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags,
                getattr(code, "co_exceptiontable", b""), fn.__defaults__,
                tuple(sorted(fn.__kwdefaults__.items())),
                tuple(c.cell_contents for c in (fn.__closure__ or ())), globals_used)
    return _predicate_digest(["legacy", checker_version, canonical_predicate_hash,
                              _typed_value(identity)])


def _frozen_proof_ids(values: Iterable[str]) -> FrozenSet[str]:
    ids = tuple(value for value in values)
    if any(type(value) is not str for value in ids):
        raise TypeError("Proof scope and dependency IDs must be plain strings.")
    return frozenset(ids)


@dataclass(frozen=True, slots=True)
class ProofCertificate:
    cert_id: str
    rule_id: str
    scope_ids: FrozenSet[str]
    contract_version: str
    rule_fn: Optional[Callable[[Any], bool]] = None
    proof_provenance: str = ""
    canonical_predicate_hash: str = ""
    checker_version: str = "c0_v1"
    dependency_cert_ids: FrozenSet[str] = frozenset()
    predicate: Optional[CanonicalPredicate] = None
    trusted_proof_token: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if any(type(s) is not str for s in (self.cert_id, self.rule_id, self.contract_version,
                                            self.proof_provenance, self.canonical_predicate_hash, self.checker_version)):
            raise TypeError("Certificate identifiers and metadata must be plain strings.")
        object.__setattr__(self, "scope_ids", _frozen_proof_ids(self.scope_ids))
        object.__setattr__(self, "dependency_cert_ids", _frozen_proof_ids(self.dependency_cert_ids))

    def _predicate_fingerprint(self) -> str:
        if self.predicate is not None:
            _check_predicate_version(self.predicate)
            if self.checker_version != self.predicate.checker_version:
                raise ValueError("Certificate and predicate checker versions differ.")
            digest = self.predicate.canonical_digest()
            if self.canonical_predicate_hash:
                return _predicate_digest([digest, self.canonical_predicate_hash])
            return digest
        if self.rule_fn is None:
            raise ValueError("Certificate lacks a predicate.")
        return _canonical_predicate_fingerprint(
            self.rule_fn, canonical_predicate_hash=self.canonical_predicate_hash,
            checker_version=self.checker_version,
        )

    def verifier_payload(self) -> bytes:
        """Canonical message authenticated by the native verifier's HMAC-SHA256 token."""
        fields = ("aldd-c0-certificate-v1", self.cert_id, self.rule_id, self.scope_ids,
                  self.contract_version, self._predicate_fingerprint(), self.proof_provenance,
                  self.dependency_cert_ids)
        return _predicate_digest(_typed_value(fields)).encode("ascii")


class ProofCarryingAuthStore:
    """Strictly separates logical hard-pruning authority from statistical routing.

    Enforces:
      - Immutable cert_id registration (no silent overwrites).
      - Canonical semantic predicate identity per rule_id (rejects same rule_id with
        different predicates or checker versions!).
      - Transitive dependency validity: revoking ANY base certificate immediately
        invalidates all derived/promoted certificates depending on it.
    """

    def __init__(
        self, *, require_canonical_predicate: bool = False,
        require_verified_token: bool = False, trusted_proof_token: Optional[str] = None,
    ) -> None:
        self._require_canonical_predicate = require_canonical_predicate
        self._require_verified_token = require_verified_token
        self._trusted_proof_token = trusted_proof_token
        self._certs: Dict[str, ProofCertificate] = {}
        self._rule_fingerprints: Dict[str, str] = {}
        self._revoked_versions: Set[str] = set()
        self._revoked_cert_ids: Set[str] = set()
        self.auth_check_ops: int = 0

    def _verifier_payload(self, cert: ProofCertificate) -> bytes:
        return cert.verifier_payload()

    def register(self, cert: ProofCertificate) -> None:
        if type(cert) is not ProofCertificate:
            raise TypeError("Expected an immutable proof certificate.")
        if self._require_canonical_predicate and cert.predicate is None:
            raise PermissionError("Canonical predicates are required for native proof authority.")
        if self._require_verified_token:
            key, token = self._trusted_proof_token, cert.trusted_proof_token
            if type(key) is not str or not key or type(token) is not str:
                raise PermissionError("Certificate lacks a trusted verifier token.")
            expected = hmac.digest(key.encode(), self._verifier_payload(cert), "sha256").hex()
            if not hmac.compare_digest(expected.encode(), token.encode()):
                raise PermissionError("Invalid verifier token for this certificate.")
        self._register_checked(cert)

    def _register_checked(self, cert: ProofCertificate) -> None:
        if cert.cert_id in self._certs:
            raise ValueError(f"Duplicate cert_id={cert.cert_id!r}: overwriting certificates is forbidden.")
        if cert.predicate is not None:
            cert = replace(cert, rule_fn=None, trusted_proof_token=None)
        elif cert.rule_fn is not None:
            cert = replace(cert, rule_fn=_freeze_legacy_rule(cert.rule_fn), trusted_proof_token=None)
        fp = cert._predicate_fingerprint()
        prev_fp = self._rule_fingerprints.get(cert.rule_id)
        if prev_fp is not None and prev_fp != fp:
            raise ValueError(
                f"Conflicting predicate semantics for rule_id={cert.rule_id!r}: "
                f"cannot bind two distinct predicates under one rule_id."
            )
        for dep_id in cert.dependency_cert_ids:
            if dep_id not in self._certs:
                raise ValueError(f"Unknown dependency cert_id={dep_id!r} for cert={cert.cert_id!r}")
        self._rule_fingerprints[cert.rule_id] = fp
        self._certs[cert.cert_id] = cert

    def revoke_contract_version(self, contract_version: str) -> None:
        self._revoked_versions.add(contract_version)

    def revoke_certificate(self, cert_id: str) -> None:
        self._revoked_cert_ids.add(cert_id)

    def is_valid_cert(
        self,
        cert: ProofCertificate,
        contract_version: str,
        *,
        _visited: Optional[Set[str]] = None,
    ) -> bool:
        if cert.cert_id in self._revoked_cert_ids:
            return False
        if cert.contract_version in self._revoked_versions:
            return False
        if cert.contract_version != contract_version:
            return False
        if not cert.dependency_cert_ids:
            return True
        seen = set() if _visited is None else set(_visited)
        if cert.cert_id in seen:
            return False
        seen.add(cert.cert_id)
        for dep_id in cert.dependency_cert_ids:
            dep = self._certs.get(dep_id)
            if dep is None or not self.is_valid_cert(dep, contract_version, _visited=seen):
                return False
        return True

    def is_hard_refuted(
        self,
        scope_id: str,
        contract_version: str,
        candidate: Any,
        *,
        candidate_cert_ids: Optional[Iterable[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Hard pruning allowed ONLY when scope_id in S_c, contract & all deps valid, and rule fires."""
        if type(scope_id) is not str or type(contract_version) is not str:
            raise TypeError("Proof scope and contract version must be plain strings.")
        certs_to_check = (
            [self._certs[cid] for cid in candidate_cert_ids if cid in self._certs]
            if candidate_cert_ids is not None
            else list(self._certs.values())
        )
        for cert in certs_to_check:
            self.auth_check_ops += 1
            if not self.is_valid_cert(cert, contract_version):
                continue
            if scope_id not in cert.scope_ids:
                continue
            if cert.predicate is not None:
                fires = evaluate_canonical_predicate(cert.predicate, candidate)
            else:
                assert cert.rule_fn is not None
                fires = bool(cert.rule_fn(candidate))
            if fires:
                return True, cert.cert_id
        return False, None

    def verify_positive_soundness(
        self, scope_id: str, contract_version: str, candidate: Any
    ) -> None:
        refuted, cid = self.is_hard_refuted(scope_id, contract_version, candidate)
        if refuted:
            raise SoundnessViolationError(
                f"Verified positive refuted inside certified scope={scope_id!r}, "
                f"contract={contract_version!r} by cert_id={cid!r}!"
            )

    def promote_by_coverage(
        self,
        new_cert_id: str,
        target_scope_ids: FrozenSet[str],
        covering_cert_ids: Sequence[str],
        contract_version: str,
    ) -> ProofCertificate:
        """Promote certificate to target_scope_ids ONLY via formal coverage B <= union_i B_i
        over currently valid certificates sharing the EXACT SAME canonical predicate identity,
        binding explicit transitive `dependency_cert_ids`!
        """
        clean_parent_scopes = _frozen_proof_ids(target_scope_ids)
        dependencies = _frozen_proof_ids(covering_cert_ids)
        if not dependencies:
            raise PermissionError("Promotion denied: no formal covering certificates provided.")
        covered: Set[str] = set()
        base: Optional[ProofCertificate] = None

        for cid in sorted(dependencies):
            if cid not in self._certs:
                raise PermissionError(f"Promotion denied: unknown cert_id={cid!r}")
            c = self._certs[cid]
            if not self.is_valid_cert(c, contract_version):
                raise PermissionError(
                    f"Promotion denied: cert_id={cid!r} invalid/revoked for contract={contract_version!r}"
                )
            if base is None:
                base = c
            elif c.rule_id != base.rule_id:
                raise PermissionError("Promotion denied: covering certificates require one rule_id.")
            # Registration binds each rule_id to exactly one frozen predicate.
            covered.update(c.scope_ids)

        if not clean_parent_scopes <= covered:
            raise PermissionError(
                f"Promotion denied: target scopes {sorted(clean_parent_scopes - covered)} lack formal proof coverage!"
            )
        assert base is not None
        promoted = replace(
            base, cert_id=new_cert_id, scope_ids=clean_parent_scopes,
            proof_provenance=f"coverage_union({','.join(sorted(dependencies))})",
            dependency_cert_ids=dependencies,
            rule_fn=_freeze_legacy_rule(base.rule_fn) if base.rule_fn is not None else None,
        )
        # All leaves passed the verifier gate and the subset proof was checked above.
        # The derived certificate inherits those dependencies, never the verifier secret.
        self._register_checked(promoted)
        return promoted


class MinimalLaminarCover:
    """Canonical maximal certified subtree cover M(A) with O(h) ancestor-counter maintenance.

    - M(A) is always the unique canonical maximal certified subtree cover of A.
    - Whenever `not self.has_unary_nodes()`, M(A) is ALSO the unique minimum-cardinality
      exact subtree cover of A.
    - Counter updates (`certify_leaf`, `revoke_leaf`) take strictly O(h) operations
      (`last_op_count`), reported separately from explicit cover materialization
      (`last_materialize_ops`).
    """

    def __init__(self, root_id: str, children_map: Dict[str, Tuple[str, ...]]) -> None:
        self.root_id = root_id
        self.children_map: Dict[str, Tuple[str, ...]] = {
            k: tuple(v) for k, v in children_map.items()
        }
        self.parent_map: Dict[str, Optional[str]] = {root_id: None}
        for p, chs in list(self.children_map.items()):
            for ch in chs:
                if ch in self.parent_map and self.parent_map[ch] is not None:
                    raise ValueError(f"Non-laminar duplicate parent for {ch!r}")
                self.parent_map[ch] = p
                self.children_map.setdefault(ch, ())

        self.leaf_ids: FrozenSet[str] = frozenset(
            nid for nid, chs in self.children_map.items() if len(chs) == 0
        )
        self.total_leaves: Dict[str, int] = {}
        self.certified_leaves: Dict[str, int] = {}
        self._certified_set: Set[str] = set()
        self.last_op_count: int = 0
        self.total_op_count: int = 0
        self.last_materialize_ops: int = 0
        self._init_counts(root_id)

    def has_unary_nodes(self) -> bool:
        return any(len(chs) == 1 for chs in self.children_map.values())

    def _init_counts(self, nid: str) -> int:
        chs = self.children_map.get(nid, ())
        if not chs:
            self.total_leaves[nid] = 1
            self.certified_leaves[nid] = 0
            return 1
        tot = sum(self._init_counts(ch) for ch in chs)
        self.total_leaves[nid] = tot
        self.certified_leaves[nid] = 0
        return tot

    def leaf_descendants(self, nid: str) -> FrozenSet[str]:
        chs = self.children_map.get(nid, ())
        if not chs:
            return frozenset([nid])
        out: Set[str] = set()
        for ch in chs:
            out.update(self.leaf_descendants(ch))
        return frozenset(out)

    def certify_leaf(self, leaf_id: str) -> int:
        if leaf_id not in self.leaf_ids:
            raise ValueError(f"{leaf_id!r} is not a leaf")
        if leaf_id in self._certified_set:
            self.last_op_count = 0
            return 0
        self._certified_set.add(leaf_id)
        ops = 0
        cur: Optional[str] = leaf_id
        while cur is not None:
            self.certified_leaves[cur] += 1
            ops += 1
            cur = self.parent_map[cur]
        self.last_op_count = ops
        self.total_op_count += ops
        return ops

    def revoke_leaf(self, leaf_id: str) -> int:
        if leaf_id not in self.leaf_ids:
            raise ValueError(f"{leaf_id!r} is not a leaf")
        if leaf_id not in self._certified_set:
            self.last_op_count = 0
            return 0
        self._certified_set.remove(leaf_id)
        ops = 0
        cur: Optional[str] = leaf_id
        while cur is not None:
            self.certified_leaves[cur] -= 1
            ops += 1
            cur = self.parent_map[cur]
        self.last_op_count = ops
        self.total_op_count += ops
        return ops

    def minimal_cover(self) -> FrozenSet[str]:
        """Return unique canonical maximal certified subtree cover M(A)."""
        out: Set[str] = set()
        visited = 0

        def _walk(nid: str) -> None:
            nonlocal visited
            visited += 1
            if self.certified_leaves[nid] == 0:
                return
            if self.certified_leaves[nid] == self.total_leaves[nid]:
                out.add(nid)
                return
            for ch in self.children_map[nid]:
                _walk(ch)

        _walk(self.root_id)
        self.last_materialize_ops = visited
        return frozenset(out)

    def is_leaf_covered(self, leaf_id: str) -> Tuple[bool, int]:
        """O(h) lookup up ancestor chain."""
        ops = 0
        cur: Optional[str] = leaf_id
        while cur is not None:
            ops += 1
            if self.certified_leaves[cur] == self.total_leaves[cur]:
                return True, ops
            cur = self.parent_map[cur]
        return False, ops


# ---------------------------------------------------------------------------
# 4. Exact Gaussian Groupwise Shared-vs-Private BF & Pythagoras Risk Identity
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GroupBFResult:
    log_bf_local_over_share: float
    status: str  # "PRIVATE_SUPPORTED" | "SHARED_SUPPORTED" | "UNRESOLVED"
    prob_local: float
    V_share: np.ndarray
    V_local: np.ndarray


def exact_gaussian_group_bf(
    m_s: np.ndarray,
    V_s: np.ndarray,
    z_t: np.ndarray,
    V_t: np.ndarray,
    Q_share: np.ndarray,
    Q_local: np.ndarray,
    *,
    gamma: float = 1.0,
    prior_prob_local: float = 0.5,
) -> GroupBFResult:
    """Exact marginal likelihood ratio log p(z_t | local) - log p(z_t | share)."""
    m_s = np.asarray(m_s, dtype=np.float64)
    z_t = np.asarray(z_t, dtype=np.float64)
    V_share = np.asarray(V_t, dtype=np.float64) + np.asarray(V_s, dtype=np.float64) + np.asarray(Q_share, dtype=np.float64)
    V_local = np.asarray(V_t, dtype=np.float64) + np.asarray(V_s, dtype=np.float64) + np.asarray(Q_local, dtype=np.float64)
    V_share = 0.5 * (V_share + V_share.T)
    V_local = 0.5 * (V_local + V_local.T)

    s_sh, ld_sh = np.linalg.slogdet(V_share)
    s_lo, ld_lo = np.linalg.slogdet(V_local)
    if s_sh <= 0 or s_lo <= 0:
        raise ValueError("Covariance matrices in exact_gaussian_group_bf must be SPD.")

    diff = z_t - m_s
    q_sh = float(diff @ np.linalg.solve(V_share, diff))
    q_lo = float(diff @ np.linalg.solve(V_local, diff))
    log_bf = 0.5 * (ld_sh - ld_lo) + 0.5 * (q_sh - q_lo)

    prior_logit = math.log(prior_prob_local / (1.0 - prior_prob_local))
    post_logit = max(-60.0, min(60.0, log_bf + prior_logit))
    prob_local = 1.0 / (1.0 + math.exp(-post_logit))

    if log_bf > gamma:
        status = "PRIVATE_SUPPORTED"
    elif log_bf < -gamma:
        status = "SHARED_SUPPORTED"
    else:
        status = "UNRESOLVED"
    return GroupBFResult(
        log_bf_local_over_share=float(log_bf),
        status=status,
        prob_local=float(prob_local),
        V_share=V_share,
        V_local=V_local,
    )


def _mvn_logpdf_diag_shift(
    y: np.ndarray, mean: np.ndarray, cov: np.ndarray
) -> float:
    """Exact multivariate Gaussian log-density log N(y | mean, cov)."""
    cov_s = 0.5 * (cov + cov.T)
    sign, logdet = np.linalg.slogdet(cov_s)
    if sign <= 0:
        raise ValueError("Predictive covariance matrix must be SPD.")
    diff = y - mean
    quad = float(diff @ np.linalg.solve(cov_s, diff))
    n = int(y.shape[0])
    return -0.5 * (n * math.log(2.0 * math.pi) + float(logdet) + quad)


def exact_predictive_group_bf(
    prior_mu: np.ndarray,
    prior_cov: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    group_slice: slice,
    *,
    tau_0: float = 0.25,
    sigma2: float = 0.25,
    gamma: float = 0.75,
    prior_prob_local: float = 0.5,
) -> GroupBFResult:
    """Exact any-t marginal-likelihood Bayes Factor for releasing coordinate group g.

    Works cleanly for ANY sample size t >= 1 (including t << d where joint OLS is
    rank-deficient!). Compares exact marginal evidence:
      H0 (share g):  y ~ N(X mu_0, sigma^2 I + X cov_0 X^T)
      H1 (local g):  replace group g block of (mu_0, cov_0) with diffuse (0, tau_0^-1 I)
                     y ~ N(X mu_1, sigma^2 I + X cov_1 X^T)
    """
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    n = int(ys_arr.shape[0])
    if n == 0:
        return GroupBFResult(
            log_bf_local_over_share=0.0,
            status="UNRESOLVED",
            prob_local=float(prior_prob_local),
            V_share=np.zeros((0, 0), dtype=np.float64),
            V_local=np.zeros((0, 0), dtype=np.float64),
        )

    mu0 = np.asarray(prior_mu, dtype=np.float64)
    cov0 = np.asarray(prior_cov, dtype=np.float64)
    mu1 = mu0.copy()
    cov1 = cov0.copy()
    gd = int(group_slice.stop - group_slice.start)
    mu1[group_slice] = 0.0
    cov1[group_slice, :] = 0.0
    cov1[:, group_slice] = 0.0
    cov1[group_slice, group_slice] = (1.0 / tau_0) * np.eye(gd, dtype=np.float64)

    eye_n = sigma2 * np.eye(n, dtype=np.float64)
    v_sh = eye_n + xs_arr @ cov0 @ xs_arr.T
    v_lo = eye_n + xs_arr @ cov1 @ xs_arr.T
    ll0 = _mvn_logpdf_diag_shift(ys_arr, xs_arr @ mu0, v_sh)
    ll1 = _mvn_logpdf_diag_shift(ys_arr, xs_arr @ mu1, v_lo)
    log_bf = float(ll1 - ll0)

    prior_logit = math.log(prior_prob_local / (1.0 - prior_prob_local))
    post_logit = max(-60.0, min(60.0, log_bf + prior_logit))
    prob_local = 1.0 / (1.0 + math.exp(-post_logit))

    if log_bf > gamma:
        status = "PRIVATE_SUPPORTED"
    elif log_bf < -gamma:
        status = "SHARED_SUPPORTED"
    else:
        status = "UNRESOLVED"
    return GroupBFResult(
        log_bf_local_over_share=log_bf,
        status=status,
        prob_local=float(prob_local),
        V_share=v_sh,
        V_local=v_lo,
    )


def sequential_group_strip_bf(
    source_mu: np.ndarray,
    source_cov: np.ndarray,
    candidate_groups: Iterable[int],
    group_slices: Sequence[slice],
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    tau_0: float = 0.25,
    sigma2: float = 0.25,
    gamma: float = 0.75,
    shared_extra_var: float = 0.02,
    prior_prob_local: float = 0.5,
) -> Tuple[FrozenSet[int], Dict[int, GroupBFResult], int]:
    """Select shared groups by conditional marginal likelihood, starting from a diffuse prior.

    The forward pass locks the best remaining group while its local-over-shared
    log Bayes factor is at most gamma. Backward verification retests each retained
    group conditional on the other retained groups and removes private-supported
    groups until none remain. This stopping condition applies to the observed prefix.
    """
    d = int(source_mu.shape[0])
    remaining: Set[int] = set(candidate_groups)
    kept: Set[int] = set()
    ops = 0

    # Current baseline prior: starts completely diffuse (Root)!
    cur_mu = np.zeros(d, dtype=np.float64)
    cur_cov = (1.0 / tau_0) * np.eye(d, dtype=np.float64)

    last_bfs: Dict[int, GroupBFResult] = {}
    if xs.shape[0] == 0:
        for g in sorted(remaining):
            last_bfs[g] = GroupBFResult(0.0, "UNRESOLVED", prior_prob_local, np.zeros((0, 0)), np.zeros((0, 0)))
        return frozenset(), last_bfs, ops

    while remaining:
        pass_bfs: Dict[int, GroupBFResult] = {}
        best_g: Optional[int] = None
        best_lbf = 1e18  # most negative log_bf_local_over_share == strongest SHARED support!
        for g in sorted(remaining):
            ops += 1
            sl = group_slices[g]
            gd = int(sl.stop - sl.start)
            test_mu = cur_mu.copy()
            test_cov = cur_cov.copy()
            test_mu[sl] = source_mu[sl]
            test_cov[sl, :] = 0.0
            test_cov[:, sl] = 0.0
            test_cov[sl, sl] = source_cov[sl, sl] + shared_extra_var * np.eye(gd, dtype=np.float64)
            bf = exact_predictive_group_bf(
                test_mu, test_cov, xs, ys, sl,
                tau_0=tau_0, sigma2=sigma2, gamma=gamma, prior_prob_local=prior_prob_local,
            )
            pass_bfs[g] = bf
            if bf.log_bf_local_over_share < best_lbf:
                best_lbf = bf.log_bf_local_over_share
                best_g = g
        last_bfs.update(pass_bfs)
        if best_g is not None and best_lbf <= gamma:
            # Group best_g is SHARED_SUPPORTED or UNRESOLVED -> keep anchored at source!
            remaining.remove(best_g)
            kept.add(best_g)
            sl = group_slices[best_g]
            gd = int(sl.stop - sl.start)
            cur_mu[sl] = source_mu[sl]
            cur_cov[sl, :] = 0.0
            cur_cov[:, sl] = 0.0
            cur_cov[sl, sl] = source_cov[sl, sl] + shared_extra_var * np.eye(gd, dtype=np.float64)
        else:
            # All remaining groups have log_bf > gamma (PRIVATE_SUPPORTED!) -> strip them!
            break

    # Backward self-consistency verification pass: ensure NO retained group in `kept`
    # ends with log_bf_local_over_share > gamma (PRIVATE_SUPPORTED)!
    while kept:
        worst_g: Optional[int] = None
        worst_lbf = -1e18
        for g in sorted(kept):
            ops += 1
            bf_k = exact_predictive_group_bf(
                cur_mu, cur_cov, xs, ys, group_slices[g],
                tau_0=tau_0, sigma2=sigma2, gamma=gamma, prior_prob_local=prior_prob_local,
            )
            last_bfs[g] = bf_k
            if bf_k.log_bf_local_over_share > worst_lbf:
                worst_lbf = bf_k.log_bf_local_over_share
                worst_g = g
        if worst_g is not None and worst_lbf > gamma:
            kept.remove(worst_g)
            remaining.add(worst_g)
            sl = group_slices[worst_g]
            gd = int(sl.stop - sl.start)
            cur_mu[sl] = 0.0
            cur_cov[sl, :] = 0.0
            cur_cov[:, sl] = 0.0
            cur_cov[sl, sl] = (1.0 / tau_0) * np.eye(gd, dtype=np.float64)
        else:
            break

    # Final leave-one-out BF for remaining (stripped) groups against final `kept` mask
    for g in sorted(remaining):
        ops += 1
        sl = group_slices[g]
        gd = int(sl.stop - sl.start)
        test_mu = cur_mu.copy()
        test_cov = cur_cov.copy()
        test_mu[sl] = source_mu[sl]
        test_cov[sl, :] = 0.0
        test_cov[:, sl] = 0.0
        test_cov[sl, sl] = source_cov[sl, sl] + shared_extra_var * np.eye(gd, dtype=np.float64)
        last_bfs[g] = exact_predictive_group_bf(
            test_mu, test_cov, xs, ys, sl,
            tau_0=tau_0, sigma2=sigma2, gamma=gamma, prior_prob_local=prior_prob_local,
        )

    return frozenset(remaining), last_bfs, ops


def selective_sharing_risk_decomposition(
    A_g: Sequence[float], C_g: Sequence[float]
) -> Dict[str, Any]:
    """Verify exact Lemma 2 Pythagoras identity:
       R_global* - R_selective* == sum_g (A_g + C_g) * (w* - w_g*)^2.
    """
    A = np.asarray(A_g, dtype=np.float64)
    C = np.asarray(C_g, dtype=np.float64)
    if np.any(A <= 0.0) or np.any(C < 0.0):
        raise ValueError("Require A_g > 0 and C_g >= 0")
    w_g_star = A / (A + C)
    w_global_star = float(np.sum(A) / np.sum(A + C))
    r_selective = float(np.sum(A * (1.0 - w_g_star) ** 2 + C * w_g_star**2))
    r_global = float(np.sum(A * (1.0 - w_global_star) ** 2 + C * w_global_star**2))
    pythagoras_rhs = float(np.sum((A + C) * (w_global_star - w_g_star) ** 2))
    return {
        "w_g_star": w_g_star,
        "w_global_star": w_global_star,
        "r_selective_star": r_selective,
        "r_global_star": r_global,
        "gap_lhs": r_global - r_selective,
        "pythagoras_rhs": pythagoras_rhs,
        "residual": abs((r_global - r_selective) - pythagoras_rhs),
    }


# ---------------------------------------------------------------------------
# 5. Birth-Time Specialist Aggregator & Exact Gaussian Mixture Moments
# ---------------------------------------------------------------------------

def _logsumexp(vals: Sequence[float]) -> float:
    mx = max(vals)
    if mx == -math.inf:
        return mx
    return float(mx + math.log(sum(math.exp(v - mx) for v in vals)))


_TWO_PI_DEC = Decimal("6.283185307179586476925286766559005768394338798750211641949889184615632812572417997")


def _logsumexp_dec(vals: Sequence[Decimal]) -> Decimal:
    peak = max(vals)
    return peak + sum((value - peak).exp() for value in vals).ln()


def bernoulli_log_loss(p: float, y: float, eps: float = 1e-12) -> float:
    pc = min(1.0 - eps, max(eps, float(p))) if eps > 0.0 else float(p)
    yf = float(y)
    return -(yf * math.log(pc) + (1.0 - yf) * math.log(1.0 - pc))


def brier_loss(p: float, y: float) -> float:
    return float((float(p) - float(y)) ** 2)


def gaussian_nll(mean: float, var: float, y: float, *, min_var: float = 0.0) -> float:
    """Exact Gaussian negative log-likelihood -log N(y | mean, var).
    1-exp-concave (eta = 1.0) under the predictive density mixture p_t(y) = sum_u pi_t(u) p_{u,t}(y)!
    """
    if not all(math.isfinite(v) for v in (mean, var, y, min_var)) or var <= 0 or min_var < 0:
        raise ValueError("Gaussian inputs must be finite, variance positive and min_var nonnegative")
    v = max(float(var), float(min_var))
    sigma = math.sqrt(v)
    diff = float(y) - float(mean)
    z = diff / sigma if math.isfinite(diff) else float(y) / sigma - float(mean) / sigma
    return 0.5 * (math.log(2.0 * math.pi) + math.log(v)) + (0.5 * z) * z


def _probit_probability(mean: float, var: float) -> float:
    if not (math.isfinite(mean) and math.isfinite(var)):
        raise FloatingPointError("Non-finite Gaussian predictive moments")
    z = mean / math.sqrt(max(1e-12, var))
    # Exact probit Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))
    p = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return min(1.0 - 1e-9, max(1e-9, p))


def gaussian_mixture_nll(
    weights: Sequence[float], means: Sequence[float], vars_: Sequence[float], y: float
) -> float:
    """Exact negative log-likelihood of the Gaussian predictive density mixture."""
    log_terms = []
    for w, m, v in zip(weights, means, vars_):
        if not math.isfinite(w):
            raise ValueError("Gaussian mixture weights must be finite")
        if w <= 0.0:
            continue
        log_terms.append(math.log(w) - gaussian_nll(m, v, y))
    return -_logsumexp(log_terms)


def gaussian_mixture_moments(
    weights: Sequence[float],
    mus: Sequence[np.ndarray],
    covs: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact mixture mean & covariance preserving between-component disagreement."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(np.sum(w))
    mu_arr = [np.asarray(m, dtype=np.float64) for m in mus]
    cov_arr = [np.asarray(c, dtype=np.float64) for c in covs]
    mu_bar = np.zeros_like(mu_arr[0])
    for wi, mi in zip(w, mu_arr):
        mu_bar += wi * mi
    sigma_bar = np.zeros_like(cov_arr[0])
    for wi, mi, ci in zip(w, mu_arr, cov_arr):
        diff = mi - mu_bar
        sigma_bar += wi * (ci + np.outer(diff, diff))
    sigma_bar = 0.5 * (sigma_bar + sigma_bar.T)
    return mu_bar, sigma_bar


_AGGREGATOR_LEDGER: "weakref.WeakKeyDictionary[BirthTimeSpecialistAggregator, EvidenceLedger]" = weakref.WeakKeyDictionary()
_STAGED_OBSERVE_IDS: Set[int] = set()


def _check_mutation_allowed(owner) -> None:
    if id(owner) in _STAGED_OBSERVE_IDS:
        return
    ledger = getattr(owner, "ledger", None)
    if ledger is None:
        ledger = _AGGREGATOR_LEDGER.get(owner)
    ledger_active = ledger is not None and getattr(ledger, "_observe_depth", 0) > 0
    if owner._in_observe or ledger_active:
        if owner._in_observe and hasattr(owner, "_observe_tainted"):
            owner._observe_tainted = True
        if ledger_active:
            ledger._observe_tainted = True
        raise RuntimeError("Reentrant mutation forbidden during observe_and_update_causal")


class BirthTimeSpecialistAggregator:
    """Predictable birth-time specialist aggregation with reserved Root mass rho_0 = rho.

    - Root (birth_id=0) has immutable prior mass rho_0 = rho > 0 (never diluted!).
    - Standard mode (role_budgets=None): future experts j = 1, 2, ... receive immutable
      pre-allocated slot mass rho_j = (1 - rho) / (j * (j + 1)), summing to 1 - rho.
    - Role-reserved mode (role_budgets={r: pi_r}, sum pi_r == 1): each role r has its
      own independent counter j_r = 1, 2, ... with immutable mass
        rho_{r, j_r} = (1 - rho) * pi_r / (j_r * (j_r + 1)),
      still summing identically to 1 - rho while preventing LCA births from diluting
      specialized leaf slot masses!
    - Scores the Gaussian density mixture in decimal log space and clips Bernoulli
      components before mixing. The log-loss regret bound applies for 0 < eta <= 1.
    - Strictly rejects past-step queries (t < current_step) and supports zero-weight-change
      clock advancement on R=1 refuted observations (`step_abstain_all`).
    """

    def __init__(
        self,
        rho_root: float = 0.25,
        root_birth_time: int = 0,
        *,
        role_budgets: Optional[Dict[str, float]] = None,
    ) -> None:
        if not (0.0 < rho_root < 1.0):
            raise ValueError(f"rho_root must be in (0, 1), got {rho_root}")
        self.rho_root: float = float(rho_root)
        if role_budgets is not None:
            if not role_budgets or any(not math.isfinite(v) or v <= 0.0 for v in role_budgets.values()):
                raise ValueError("All role_budgets values must be strictly positive.")
            tot_rb = math.fsum(role_budgets.values())
            if tot_rb != 1.0:
                raise ValueError(f"role_budgets must sum to 1.0, got {tot_rb}")
            self.role_budgets: Optional[Dict[str, float]] = {k: float(v) for k, v in role_budgets.items()}
            self._role_next_idx: Dict[str, int] = {k: 1 for k in role_budgets}
        else:
            self.role_budgets = None
            self._role_next_idx = {}
        self.birth_time: Dict[int, int] = {0: int(root_birth_time)}
        self.expert_role: Dict[int, str] = {0: "root"}
        self.prior_mass: Dict[int, float] = {0: self.rho_root}
        # Shift every log weight by the same cumulative aggregate loss. Sleeping
        # slots then retain their excess weight, including slots awaiting birth.
        with localcontext() as ctx:
            ctx.prec = 80
            self._log_weight_dec: Dict[int, Decimal] = {0: Decimal.from_float(self.rho_root).ln()}
        self.log_weight: Dict[int, float] = {0: float(self._log_weight_dec[0])}
        self._cum_regret_dec: Dict[int, Decimal] = {0: Decimal(0)}
        self.cum_loss_agg_on_active: Dict[int, float] = {0: 0.0}
        self.cum_loss_exp_on_active: Dict[int, float] = {0: 0.0}
        self.cum_regret_on_active: Dict[int, float] = {0: 0.0}
        self.active_steps: Dict[int, int] = {0: 0}
        self.total_agg_loss: float = 0.0
        self.next_birth_id: int = 1
        self.current_step: int = 0
        self._mutation_seq: int = 0
        self._in_observe: bool = False
        self._observe_tainted: bool = False

    def __getstate__(self) -> Tuple[Dict[str, Any], Optional[EvidenceLedger]]:
        return dict(self.__dict__), _AGGREGATOR_LEDGER.get(self)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[0], dict):
            attrs, ledger = state
            self.__dict__.update(attrs)
            if ledger is not None:
                _AGGREGATOR_LEDGER[self] = ledger
        elif isinstance(state, dict):
            self.__dict__.update(state)

    def slot_prior_mass(self, birth_id: int, role: str = "default") -> float:
        if birth_id == 0:
            return self.rho_root
        if self.role_budgets is None:
            return (1.0 - self.rho_root) / float(birth_id * (birth_id + 1))
        if role not in self.role_budgets:
            raise ValueError(f"Unknown role={role!r}; allowed={sorted(self.role_budgets.keys())}")
        jr = self._role_next_idx[role]
        return (1.0 - self.rho_root) * self.role_budgets[role] / float(jr * (jr + 1))

    def unallocated_mass(self) -> float:
        """The remaining budget, including all reserved future birth slots."""
        return 1.0 - math.fsum(self.prior_mass.values())

    def total_initial_mass_check(self) -> float:
        allocated = sum(map(Fraction.from_float, self.prior_mass.values()))
        if allocated > 1:
            raise ValueError("Expert allocation exceeds the total prior mass budget")
        return float(allocated) + self.unallocated_mass()

    def register_expert(self, birth_time: int, *, role: str = "default") -> int:
        _check_mutation_allowed(self)
        rho_j = self.slot_prior_mass(self.next_birth_id, role)
        j = self._register_prior_slot(birth_time, rho_j, role)
        if self.role_budgets is not None:
            self._role_next_idx[role] += 1
        return j

    def register_fixed_prior_expert(self, birth_time: int, prior_mass: float, *, role: str = "fixed") -> int:
        """Register a pre-allocated fixed-mass expert (e.g. permutation-invariant K4 masks)."""
        return self._register_prior_slot(birth_time, prior_mass, role)

    def _register_prior_slot(self, birth_time: int, prior_mass: float, role: str) -> int:
        _check_mutation_allowed(self)
        if birth_time < self.current_step:
            raise ValueError(
                f"Causal violation: registering expert with birth_time={birth_time} < current_step={self.current_step}"
            )
        if not math.isfinite(prior_mass) or prior_mass <= 0.0:
            raise ValueError("prior_mass must be finite and strictly positive")
        prior_mass = float(prior_mass)
        if sum(map(Fraction.from_float, self.prior_mass.values())) + Fraction.from_float(prior_mass) > 1:
            raise ValueError("Expert allocation exceeds the total prior mass budget")
        j = self.next_birth_id
        self.next_birth_id += 1
        self.birth_time[j] = int(birth_time)
        self.expert_role[j] = role
        self.prior_mass[j] = float(prior_mass)
        with localcontext() as ctx:
            ctx.prec = 80
            self._log_weight_dec[j] = Decimal.from_float(prior_mass).ln()
        self.log_weight[j] = float(self._log_weight_dec[j])
        self._cum_regret_dec[j] = Decimal(0)
        self.cum_loss_agg_on_active[j] = 0.0
        self.cum_loss_exp_on_active[j] = 0.0
        self.cum_regret_on_active[j] = 0.0
        self.active_steps[j] = 0
        self._mutation_seq += 1
        return j

    def _validate_awake_ids(self, awake_ids: Iterable[int], t: int) -> List[int]:
        if t < self.current_step:
            raise ValueError(
                f"Causal violation: querying past step t={t} < current_step={self.current_step}"
            )
        ids = sorted(set(awake_ids))
        if not ids:
            raise ValueError("At least one awake expert (e.g. Root=0) is required.")
        for j in ids:
            if j not in self.birth_time:
                raise KeyError(f"Unknown expert birth_id={j}")
            if t < self.birth_time[j]:
                raise ValueError(
                    f"Causal birth violation: expert {j} born at {self.birth_time[j]} queried at t={t}"
                )
        return ids

    def _centered_log_weights(self, ids: Iterable[int]) -> Dict[int, float]:
        logs = {j: self._log_weight_dec[j] for j in ids}
        peak = max(logs.values())
        with localcontext() as ctx:
            ctx.prec = 80
            return {j: float(value - peak) for j, value in logs.items()}

    def awake_normalized_weights(self, awake_ids: Iterable[int], t: int) -> Dict[int, float]:
        ids = self._validate_awake_ids(awake_ids, t)
        raw = {j: math.exp(v) for j, v in self._centered_log_weights(ids).items()}
        total = sum(raw.values())
        return {j: v / total for j, v in raw.items()}

    def predict(
        self,
        awake_preds: Dict[int, float],
        t: int,
        *,
        clip_prob_eps: Optional[float] = None,
    ) -> Tuple[float, Dict[int, float]]:
        p_t, weights, _ = self._mix_predictions(awake_preds, t, clip_prob_eps)
        return p_t, weights

    def _mix_predictions(
        self, awake_preds: Dict[int, float], t: int, clip_prob_eps: Optional[float]
    ) -> Tuple[float, Dict[int, float], Dict[int, float]]:
        weights = self.awake_normalized_weights(awake_preds.keys(), t)
        if clip_prob_eps is None or clip_prob_eps <= 0.0:
            p_t = float(sum(weights[j] * float(awake_preds[j]) for j in weights))
            return p_t, weights, awake_preds
        if any(not math.isfinite(p) for p in awake_preds.values()):
            raise ValueError("Bernoulli component predictions must be finite")
        components = {
            j: min(1.0 - clip_prob_eps, max(clip_prob_eps, float(p)))
            for j, p in awake_preds.items()
        }
        p_t = float(sum(weights[j] * float(components[j]) for j in weights))
        p_t = min(max(components.values()), max(min(components.values()), p_t))
        return p_t, weights, components

    def _apply_awake_losses(
        self, loss_agg: float, losses: Dict[int, float], step_diffs: Dict[int, Decimal], eta: Decimal
    ) -> None:
        total = self.total_agg_loss + loss_agg
        if not math.isfinite(total) or not all(map(math.isfinite, losses.values())):
            raise ValueError("Losses must be finite")
        updates = {}
        for j, diff in step_diffs.items():
            lw = self._log_weight_dec[j] + eta * diff
            regret = self._cum_regret_dec[j] + diff
            agg_sum = self.cum_loss_agg_on_active[j] + loss_agg
            exp_sum = self.cum_loss_exp_on_active[j] + losses[j]
            if not all(map(math.isfinite, (float(lw), float(regret), agg_sum, exp_sum))):
                raise ValueError("Updated log weights, regret and losses must be finite")
            updates[j] = (lw, regret, agg_sum, exp_sum)
        self.total_agg_loss = total
        for j, (lw, regret, agg_sum, exp_sum) in updates.items():
            self._log_weight_dec[j] = lw
            self.log_weight[j] = float(lw)
            self._cum_regret_dec[j] = regret
            self.cum_regret_on_active[j] = float(regret)
            self.cum_loss_agg_on_active[j] = agg_sum
            self.cum_loss_exp_on_active[j] = exp_sum
            self.active_steps[j] += 1
        self.current_step += 1
        self._mutation_seq += 1

    def step_abstain_all(self, t: int) -> None:
        """Advance causal clock on R=1 refuted rows with exact 0.0 weight/loss mutation."""
        _check_mutation_allowed(self)
        if t != self.current_step:
            raise ValueError(f"Expected causal step t={self.current_step}, got t={t}")
        self.current_step += 1
        self._mutation_seq += 1

    def update(
        self,
        awake_preds: Dict[int, float],
        y: float,
        t: int,
        *,
        loss_fn: Callable[[float, float], float] = bernoulli_log_loss,
        eta: float = 1.0,
    ) -> Tuple[float, Dict[int, float]]:
        """Strictly causal step: compute p_t BEFORE using y, then update weights.

        For `bernoulli_log_loss`, clips component predictions ONCE to [1e-12, 1-1e-12]
        BEFORE mixing so p_t is an exact convex combination of scored predictions and
        Theorem 1 regret holds unconditionally even at boundary probabilities!
        """
        _check_mutation_allowed(self)
        if t != self.current_step:
            raise ValueError(f"Expected causal step t={self.current_step}, got t={t}")
        eps = 1e-12 if loss_fn is bernoulli_log_loss else None
        if not math.isfinite(eta) or eta <= 0 or not math.isfinite(y):
            raise ValueError("eta must be positive and finite, and y must be finite")
        if eps is not None and not 0 <= y <= 1:
            raise ValueError("Bernoulli y must be in [0, 1]")
        if not all(map(math.isfinite, awake_preds.values())):
            raise ValueError("Predictions must be finite")
        p_t, weights, components = self._mix_predictions(awake_preds, t, eps)
        if loss_fn is bernoulli_log_loss:
            log_weights = self._centered_log_weights(weights)
            log_z_prior = _logsumexp(list(log_weights.values()))
            log_p = {j: math.log(p) for j, p in components.items()}
            log_1m_p = {j: math.log1p(-p) for j, p in components.items()}

            def mixture_log_probability(log_probs: Dict[int, float]) -> float:
                log_mix = _logsumexp([log_weights[j] + log_probs[j] for j in weights]) - log_z_prior
                # The log of a mixture also lies in the component log-probability
                # range. Enforce its exact value when all experts agree.
                return min(max(log_probs.values()), max(min(log_probs.values()), log_mix))

            log_p_mix = mixture_log_probability(log_p)
            log_1m_p_mix = mixture_log_probability(log_1m_p)
            loss_agg = -(y * log_p_mix + (1.0 - y) * log_1m_p_mix)
            losses = {j: -(y * log_p[j] + (1.0 - y) * log_1m_p[j]) for j in weights}
        else:
            loss_agg = float(loss_fn(p_t, y))
            losses = {j: float(loss_fn(float(components[j]), y)) for j in weights}
        if not math.isfinite(loss_agg) or not all(map(math.isfinite, losses.values())):
            raise ValueError("Losses must be finite")
        with localcontext() as ctx:
            d_agg = Decimal.from_float(loss_agg)
            d_losses = {j: Decimal.from_float(lj) for j, lj in losses.items()}
            magnitude = max(v.adjusted() for v in (
                d_agg, *d_losses.values(), *(self._log_weight_dec[j] for j in weights),
                *(self._cum_regret_dec[j] for j in weights)))
            ctx.prec = max(80, magnitude + 64)
            self._apply_awake_losses(loss_agg, losses, {j: d_agg - v for j, v in d_losses.items()},
                                     Decimal.from_float(float(eta)))
        return p_t, weights

    def update_gaussian_mixture(
        self,
        awake_gaussians: Dict[int, Tuple[float, float]],
        y: float,
        t: int,
        *,
        eta: float = 1.0,
    ) -> Tuple[float, float, Dict[int, float]]:
        """Score the Gaussian density mixture. eta scales each expert's excess loss."""
        _check_mutation_allowed(self)
        if t != self.current_step:
            raise ValueError(f"Expected causal step t={self.current_step}, got t={t}")
        if not math.isfinite(y) or not math.isfinite(eta) or eta <= 0:
            raise ValueError("y must be finite and eta must be positive and finite")
        if any(not (math.isfinite(m) and math.isfinite(v) and v > 0) for m, v in awake_gaussians.values()):
            raise ValueError("Gaussian means must be finite and variances positive and finite")
        weights = self.awake_normalized_weights(awake_gaussians.keys(), t)
        mix_mean = math.fsum(weights[j] * float(awake_gaussians[j][0]) for j in weights)
        dec = Decimal.from_float
        dy = dec(float(y))
        components = {j: (dec(float(m)), dec(float(v))) for j, (m, v) in awake_gaussians.items()}
        with localcontext() as ctx:
            # Keep 80 digits for the finite-world scales. Enormous residuals or
            # inherited weights need extra integer digits to retain that offset.
            magnitude = max(2 * (1 + max(m.adjusted(), dy.adjusted())) - v.adjusted()
                            for m, v in components.values())
            ctx.prec = max(80, magnitude + 48,
                           max(self._log_weight_dec[j].adjusted() for j in weights) + 64,
                           max(self._cum_regret_dec[j].adjusted() for j in weights) + 64)
            log_norm = {v: (_TWO_PI_DEC * v).ln() for v in {v for _, v in components.values()}}
            nlls = {j: (log_norm[v] + (dy - m) ** 2 / v) / 2 for j, (m, v) in components.items()}
            best = min(nlls.values())
            deltas = {j: value - best for j, value in nlls.items()}
            prior = _logsumexp_dec([self._log_weight_dec[j] for j in weights])
            posterior = _logsumexp_dec([self._log_weight_dec[j] - deltas[j] for j in weights])
            relative_loss = prior - posterior
            loss_agg = float(best + relative_loss)
            self._apply_awake_losses(loss_agg, {j: float(v) for j, v in nlls.items()},
                                     {j: relative_loss - delta for j, delta in deltas.items()},
                                     dec(float(eta)))
        return mix_mean, loss_agg, weights

    def active_regret(self, birth_id: int) -> float:
        return self.cum_regret_on_active[birth_id]

    def theoretical_regret_bound(self, birth_id: int, eta: float) -> float:
        return float(-math.log(self.prior_mass[birth_id]) / eta)


# ---------------------------------------------------------------------------
# 6. ALDD-v2 Graph (DAG & Laminar Tree) + Exact Parity FlatDynamicScopedBank
# ---------------------------------------------------------------------------

def _guard_online_observation(observe):
    """Protect graph/bank, aggregator, and shared ledger handles while the caller's loss callback runs."""
    @wraps(observe)
    def guarded(self, *args, **kwargs):
        with self.ledger._lock:
            if self.ledger._observe_depth > 0:
                self.ledger._observe_tainted = True
                raise RuntimeError("Reentrant causal observation forbidden during observe_and_update_causal")
            _check_mutation_allowed(self)
            _check_mutation_allowed(self.aggregator)
            self._in_observe = self.aggregator._in_observe = True
            self.aggregator._observe_tainted = False
            self.ledger._observe_depth += 1
            self.ledger._observe_owner = self
            self.ledger._observe_tainted = False
        try:
            return observe(self, *args, **kwargs)
        finally:
            with self.ledger._lock:
                self.ledger._observe_depth -= 1
                if self.ledger._observe_depth == 0:
                    self.ledger._observe_owner = None
                    self.ledger._observe_tainted = False
                self._in_observe = self.aggregator._in_observe = False
                self.aggregator._observe_tainted = False
    return guarded


def _validate_online_observation(
    agg: BirthTimeSpecialistAggregator, t: int, ledger: EvidenceLedger, seen: Set[str],
    rec: Optional[EvidenceRecord], r: int, y: float, loss_fn: Callable[[float, float], float],
) -> None:
    if t != agg.current_step:
        raise ValueError(f"Expected observation at step {agg.current_step}, got {t}")
    if rec is not None:
        ledger.validate_can_add(rec)
        if rec.evidence_id in seen:
            raise ValueError(f"Duplicate online observation event evidence_id={rec.evidence_id!r}")
    if r not in (0, 1) or not math.isfinite(y):
        raise ValueError("An observation requires a binary refutation indicator and a finite label")
    if r == 0 and loss_fn is bernoulli_log_loss and not 0 <= y <= 1:
        raise ValueError("Bernoulli labels must lie in [0, 1]")


def _stage_online_score(
    agg: BirthTimeSpecialistAggregator, predictions: Dict[int, float], r: int, y: float,
    t: int, loss_fn: Callable[[float, float], float], eta: float,
) -> Tuple[BirthTimeSpecialistAggregator, float, Dict[int, float]]:
    # The aggregator's maps contain immutable numeric values and role names.
    staged = copy(agg)
    _AGGREGATOR_LEDGER.pop(staged, None)
    vars(staged).update({k: v.copy() for k, v in vars(agg).items() if isinstance(v, dict)})
    staged._in_observe = False
    staged._observe_tainted = False
    if not all(math.isfinite(p) for p in predictions.values()):
        raise ValueError("Online predictions must be finite")
    if r == 0:
        p_t, weights = staged.update(predictions, y, t, loss_fn=loss_fn, eta=eta)
    else:
        p_t, weights = staged.predict(predictions, t)
        staged.step_abstain_all(t)
    if not math.isfinite(p_t):
        raise ValueError("Online mixture prediction must be finite")
    return staged, p_t, weights


def _commit_online_score(
    agg: BirthTimeSpecialistAggregator, staged: BirthTimeSpecialistAggregator, t: int,
    ledger: EvidenceLedger, seen: Set[str], rec: Optional[EvidenceRecord],
    expected_mutation_seq: int, expected_next_birth_id: int,
    *, owner: Optional[object] = None,
) -> None:
    # Called under the shared ledger lock. A competing writer or a reentrant
    # callback may have committed an observation while this score was staged.
    if agg.current_step != t:
        raise ValueError(f"Expected observation at step {agg.current_step}, got {t}")
    if agg._mutation_seq != expected_mutation_seq or agg.next_birth_id != expected_next_birth_id:
        raise RuntimeError("Aggregator mutated while staging observe_and_update_causal")
    if ledger._observe_tainted or agg._observe_tainted:
        raise RuntimeError("Reentrant mutation or ledger write attempted during observe_and_update_causal")
    if rec is not None:
        ledger._add_committed(rec, owner=owner)
        seen.add(rec.evidence_id)
    staged._in_observe = agg._in_observe
    vars(agg).update(vars(staged))


_PosteriorDependencies = Tuple[
    FrozenSet[str], FrozenSet[int], float, Tuple[Tuple[str, FrozenSet[str], FrozenSet[int]], ...]
]


@dataclass
class ALDDNode:
    node_id: str
    birth_id: int
    birth_time: int
    scope_id: str
    abstraction: SemanticAbstraction
    sharing_mask: FrozenSet[int]
    envelope: FeasibilityEnvelope = field(default_factory=FeasibilityEnvelope)
    evidence_ids: Set[str] = field(default_factory=set)
    posterior_mu: Optional[np.ndarray] = None
    posterior_cov: Optional[np.ndarray] = None
    group_status: Dict[int, str] = field(default_factory=dict)
    cert_ids: Set[str] = field(default_factory=set)
    parents: Set[str] = field(default_factory=set)
    children: Set[str] = field(default_factory=set)
    version: int = 1
    creation_reason: str = "root"
    max_grad_refuted_norm: float = 0.0
    max_fisher_refuted_norm: float = 0.0
    shared_extra_var: float = 0.0
    _fitted_dep_digest: Optional[_PosteriorDependencies] = field(default=None, repr=False)


class ALDDGraph:
    """Dynamic Lift-Dock-Descend Semantic Abstraction Poset (DAG or strict laminar Tree).

    All nodes share identical conditional likelihood semantics on deduplicated R=0 evidence.
    The executed predictor is the exact BirthTimeSpecialistAggregator predictive mixture.
    """

    def __init__(
        self,
        group_dims: Tuple[int, ...],
        *,
        topology: str = "dag",
        tau_0: float = 0.25,
        rho_root: float = 0.25,
        ledger: Optional[EvidenceLedger] = None,
        auth_store: Optional[ProofCarryingAuthStore] = None,
    ) -> None:
        if topology not in ("dag", "tree"):
            raise ValueError(f"topology must be 'dag' or 'tree', got {topology!r}")
        self.group_dims: Tuple[int, ...] = tuple(int(g) for g in group_dims)
        self.n_groups: int = len(self.group_dims)
        self.total_dim: int = int(sum(self.group_dims))
        self.topology: str = topology
        self.tau_0: float = float(tau_0)
        self.ledger: EvidenceLedger = ledger if ledger is not None else EvidenceLedger()
        self._observed_online_eids: Set[str] = set()
        self._in_observe: bool = False
        self.auth_store: ProofCarryingAuthStore = (
            auth_store if auth_store is not None else ProofCarryingAuthStore()
        )
        self.aggregator = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
        _AGGREGATOR_LEDGER[self.aggregator] = self.ledger
        self.nodes: Dict[str, ALDDNode] = {}
        self.birth_to_node: Dict[int, str] = {}
        self.struct_ops: int = 0
        self.c_fit: int = 0
        self._node_counter: int = 0

        # Always create Root node u0 (birth_id = 0, empty sharing mask = diffuse prior)
        root_abs = SemanticAbstraction(frozenset(), self.group_dims)
        root_mu = np.zeros(self.total_dim, dtype=np.float64)
        root_cov = (1.0 / self.tau_0) * np.eye(self.total_dim, dtype=np.float64)
        root = ALDDNode(
            node_id="u0_root",
            birth_id=0,
            birth_time=0,
            scope_id="GLOBAL_ROOT",
            abstraction=root_abs,
            sharing_mask=frozenset(),
            posterior_mu=root_mu,
            posterior_cov=root_cov,
            group_status={g: "UNRESOLVED" for g in range(self.n_groups)},
            creation_reason="root",
        )
        self.nodes["u0_root"] = root
        self.birth_to_node[0] = "u0_root"
        root._fitted_dep_digest = self._node_dependency_digest(root)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name in ("aggregator", "ledger"):
            agg = self.__dict__.get("aggregator")
            ledger = self.__dict__.get("ledger")
            if agg is not None and ledger is not None:
                _AGGREGATOR_LEDGER[agg] = ledger

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        agg = self.__dict__.get("aggregator")
        ledger = self.__dict__.get("ledger")
        if agg is not None and ledger is not None:
            _AGGREGATOR_LEDGER[agg] = ledger

    def _node_dependency_digest(
        self, node: ALDDNode, parent_ids: Optional[Iterable[str]] = None,
        shared_extra_var: Optional[float] = None,
    ) -> _PosteriorDependencies:
        parents = node.parents if parent_ids is None else parent_ids
        deps = tuple(
            (pid, frozenset(self.nodes[pid].evidence_ids), frozenset(self.nodes[pid].sharing_mask))
            for pid in sorted(parents) if pid != "u0_root"
        )
        extra = node.shared_extra_var if shared_extra_var is None else shared_extra_var
        return frozenset(node.evidence_ids), frozenset(node.sharing_mask), extra, deps

    def _prior_from_ancestor_and_mask(
        self,
        ancestor_id: Optional[str],
        sharing_mask: FrozenSet[int],
        *,
        shared_extra_var: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Construct prior (mu_0, prec_0): inherit ancestor posterior ONLY on g in sharing_mask."""
        mu0 = np.zeros(self.total_dim, dtype=np.float64)
        prec0 = self.tau_0 * np.eye(self.total_dim, dtype=np.float64)
        if ancestor_id is None or not sharing_mask:
            return mu0, prec0
        anc = self.nodes[ancestor_id]
        assert anc.posterior_mu is not None and anc.posterior_cov is not None
        for g in sorted(sharing_mask):
            sl = anc.abstraction.group_slice(g)
            mu0[sl] = anc.posterior_mu[sl]
            cov_g = anc.posterior_cov[sl, sl] + shared_extra_var * np.eye(
                self.group_dims[g], dtype=np.float64
            )
            prec0[sl, sl] = np.linalg.solve(
                0.5 * (cov_g + cov_g.T), np.eye(self.group_dims[g], dtype=np.float64)
            )
        return mu0, prec0

    def _cavity_prior_from_parents(
        self,
        node: ALDDNode,
        parent_ids: Iterable[str],
        *,
        shared_extra_var: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact deduplicated cavity prior from one (Tree) or multiple (DAG) parents.

        For each group g in `node.sharing_mask` covered by parent(s) P_g:
          - Collects deduplicated cavity evidence E_cav = (union_{p in P_g} p.evidence_ids) - node.evidence_ids.
          - Because E_cav is strictly disjoint from `node.evidence_ids`, NO evidence_id is EVER
            double-counted AND `node` retains 100% of its own data on ALL dimensions!
          - Fits a shared-private QR posterior on E_cav so opposing
            private regimes inside ancestor pools never corrupt shared dimensions.
        """
        mu0 = np.zeros(self.total_dim, dtype=np.float64)
        prec0 = self.tau_0 * np.eye(self.total_dim, dtype=np.float64)
        pids = [pid for pid in parent_ids if pid is not None and pid in self.nodes and pid != "u0_root"]
        if not pids or not node.sharing_mask:
            return mu0, prec0

        # Group coordinate blocks sharing identical deduplicated cavity evidence set
        cav_blocks: Dict[FrozenSet[str], Set[int]] = {}
        for g in sorted(node.sharing_mask):
            covering_eids: Set[str] = set()
            for pid in pids:
                pnode = self.nodes[pid]
                if g in pnode.sharing_mask:
                    covering_eids.update(pnode.evidence_ids)
            cav_eids = frozenset(covering_eids - node.evidence_ids)
            if cav_eids:
                cav_blocks.setdefault(cav_eids, set()).add(g)

        for cav_eids, gset in cav_blocks.items():
            mask_blk = frozenset(gset)
            cav_mu, cav_cov, _, _ = fit_shared_private_lca_posterior(
                self.ledger, cav_eids, mask_blk, self.group_dims, self.tau_0
            )
            for g in sorted(gset):
                sl = node.abstraction.group_slice(g)
                gd = int(self.group_dims[g])
                mu0[sl] = cav_mu[sl]
                cov_g = cav_cov[sl, sl] + shared_extra_var * np.eye(gd, dtype=np.float64)
                prec0[sl, sl] = np.linalg.solve(0.5 * (cov_g + cov_g.T), np.eye(gd, dtype=np.float64))
        return mu0, prec0

    def _refit_node(
        self,
        node: ALDDNode,
        *,
        prior_ancestor_id: Optional[str] = None,
        prior_ancestor_ids: Optional[Iterable[str]] = None,
        shared_extra_var: Optional[float] = None,
    ) -> None:
        if shared_extra_var is None:
            shared_extra_var = node.shared_extra_var
        if prior_ancestor_ids is not None:
            parents = prior_ancestor_ids
        elif prior_ancestor_id is not None:
            parents = (prior_ancestor_id,)
        else:
            parents = node.parents
        digest = self._node_dependency_digest(node, parents, shared_extra_var)
        parent_specs = [(eids, mask) for _, eids, mask in digest[3]]
        if node.creation_reason.startswith("lca") and not parent_specs:
            post_mu, post_cov, g_ref, f_ref = fit_shared_private_lca_posterior(
                self.ledger, node.evidence_ids, node.sharing_mask, self.group_dims, self.tau_0
            )
        else:
            post_mu, post_cov, _, g_ref, f_ref = fit_full_joint_node_posterior(
                self.ledger, node.evidence_ids, node.sharing_mask, parent_specs,
                self.group_dims, self.tau_0, shared_extra_var=shared_extra_var,
            )
        node.shared_extra_var = shared_extra_var
        node.posterior_mu = post_mu
        node.posterior_cov = post_cov
        node.max_grad_refuted_norm = max(node.max_grad_refuted_norm, g_ref)
        node.max_fisher_refuted_norm = max(node.max_fisher_refuted_norm, f_ref)
        node._fitted_dep_digest = digest
        self.c_fit += 1

    def _available_node_id(self, base: str) -> str:
        nid = base
        suffix = 0
        while nid in self.nodes:
            suffix += 1
            nid = f"{base}_{suffix}"
        return nid

    def add_specialized_node(
        self,
        *,
        scope_id: str,
        sharing_mask: FrozenSet[int],
        parent_id: str = "u0_root",
        evidence_ids: Iterable[str] = (),
        birth_time: Optional[int] = None,
        creation_reason: str = "descend",
        shared_extra_var: float = 0.0,
        node_id: Optional[str] = None,
    ) -> ALDDNode:
        _check_mutation_allowed(self)
        bt = self.aggregator.current_step if birth_time is None else int(birth_time)
        bid = self.aggregator.next_birth_id
        nid = node_id if node_id is not None else self._available_node_id(f"u{bid}_{scope_id}")
        if nid in self.nodes:
            raise ValueError(f"Duplicate node_id={nid!r}")
        parent = self.nodes[parent_id]
        if not (parent.sharing_mask <= sharing_mask):
            raise ValueError(
                f"Mask inclusion violated: parent {sorted(parent.sharing_mask)} not <= {sorted(sharing_mask)}"
            )
        node = ALDDNode(
            node_id=nid,
            birth_id=bid,
            birth_time=bt,
            scope_id=scope_id,
            abstraction=SemanticAbstraction(frozenset(sharing_mask), self.group_dims),
            sharing_mask=frozenset(sharing_mask),
            evidence_ids=set(evidence_ids),
            parents={parent_id},
            group_status={
                g: ("SHARED_SUPPORTED" if g in sharing_mask else "UNRESOLVED")
                for g in range(self.n_groups)
            },
            creation_reason=creation_reason,
        )
        self._refit_node(node, prior_ancestor_id=parent_id, shared_extra_var=shared_extra_var)
        self.aggregator.register_expert(bt)
        self._node_counter += 1
        self.nodes[nid] = node
        self.birth_to_node[bid] = nid
        parent.children.add(nid)
        self.struct_ops += 1
        return node

    def lift_strip_and_split(
        self,
        *,
        source_node_id: str,
        stripped_groups: FrozenSet[int],
        new_scope_id: str,
        new_evidence_ids: Iterable[str] = (),
        birth_time: Optional[int] = None,
        shared_extra_var: float = 0.0,
        secondary_parents: Sequence[Tuple[str, FrozenSet[int]]] = (),
    ) -> Tuple[ALDDNode, ALDDNode]:
        r"""Dynamic LIFT + LCA promotion + sibling DESCEND respecting DAG or strict laminar Tree!

        - Preserves original `source_node_id` immutable birth_id and evidence!
        - Computes stripped mask `I_lca = I(source) \ stripped_groups`.
        - In `topology='dag'`: connects `u_lca` above `source` and supports optional
          `secondary_parents = [(other_source_id, complementary_mask), ...]` for true
          multi-parent cross-cutting docking (e.g. W7 `{0,1}` from A + `{4,5}` from B!).
        - In `topology='tree'`: enforces strict single-parent laminar nesting (forbids
          multi-parent secondary docking).
        - Fits the shared-private model with one likelihood factor per evidence ID.
        """
        _check_mutation_allowed(self)
        if secondary_parents and self.topology != "dag":
            raise ValueError("Multi-parent secondary docking is forbidden in strict laminar topology='tree'.")

        src = self.nodes[source_node_id]
        bt = self.aggregator.current_step if birth_time is None else int(birth_time)
        if bt < self.aggregator.current_step:
            raise ValueError(f"Cannot register a split in the past at step {bt}")
        for sec_id, sec_mask in secondary_parents:
            sec_anchor = self.nodes[sec_id]
            if not (frozenset(sec_mask) <= sec_anchor.sharing_mask):
                raise ValueError(
                    f"Invalid DAG secondary docking: sec_mask {sorted(sec_mask)} is not a subset of "
                    f"anchor {sec_id!r} mask {sorted(sec_anchor.sharing_mask)}"
                )
        if not frozenset(stripped_groups) <= src.sharing_mask:
            raise ValueError("Cannot strip groups outside the source sharing mask")
        lca_mask = frozenset(src.sharing_mask - frozenset(stripped_groups))
        new_eids_set = set(new_evidence_ids)
        for eid in new_eids_set:
            if self.ledger.get(eid).x.shape != (self.total_dim,):
                raise ValueError(f"Evidence {eid!r} must have {self.total_dim} features")
        if not math.isfinite(shared_extra_var) or shared_extra_var < 0:
            raise ValueError("shared_extra_var must be finite and nonnegative")

        # Fit against a private topology so a later QR or birth-budget failure
        # cannot expose an earlier LCA. The ledger and existing posteriors are shared
        # read-only; copy only the nodes whose edges, evidence or fits will change.
        staged = copy(self)
        staged.nodes = self.nodes.copy()
        staged.birth_to_node = self.birth_to_node.copy()
        staged.aggregator = deepcopy(self.aggregator)
        edited: Dict[str, ALDDNode] = {}

        def editable(nid: str) -> ALDDNode:
            if nid in self.nodes and nid not in edited:
                old = self.nodes[nid]
                edited[nid] = staged.nodes[nid] = replace(
                    old, parents=set(old.parents), children=set(old.children),
                    evidence_ids=set(old.evidence_ids),
                )
            return staged.nodes[nid]

        def _ensure_lca(anchor: ALDDNode, mask: FrozenSet[int], stripped_for_anchor: FrozenSet[int]) -> ALDDNode:
            if len(mask) == 0:
                return editable("u0_root")
            anchor = editable(anchor.node_id)
            strict_sub = [n for n in staged.nodes.values() if n.sharing_mask < mask]
            maximal_parents = [
                n for n in strict_sub
                if not any(other.node_id != n.node_id and n.sharing_mask < other.sharing_mask for other in strict_sub)
            ]
            if staged.topology == "tree":
                chosen_parent = max(maximal_parents, key=lambda n: (len(n.sharing_mask), -n.birth_id))
                lca_parents = {chosen_parent.node_id}
            else:
                lca_parents = {n.node_id for n in maximal_parents}

            existing_same = [
                n for n in staged.nodes.values()
                if n.sharing_mask == mask and n.creation_reason.startswith("lca") and anchor.node_id in n.children
            ]
            if staged.topology == "dag" and existing_same:
                ln = editable(existing_same[0].node_id)
                ln.evidence_ids.update(anchor.evidence_ids)
                ln.evidence_ids.update(new_eids_set)
                ln.children.add(anchor.node_id)
                anchor.parents.add(ln.node_id)
                ln.version += 1
                staged._refit_node(ln, shared_extra_var=0.0)
                for cid in sorted(ln.children):
                    child = editable(cid)
                    extra = shared_extra_var if cid == anchor.node_id else child.shared_extra_var
                    staged._refit_node(child, shared_extra_var=extra)
                anchor.version += 1
                return ln

            bid_lca = staged.aggregator.register_expert(bt)
            staged._node_counter += 1
            lca_id = staged._available_node_id(f"u{bid_lca}_lca_{len(mask)}g")
            lca_eids = set(anchor.evidence_ids) | new_eids_set
            ln = ALDDNode(
                node_id=lca_id,
                birth_id=bid_lca,
                birth_time=bt,
                scope_id=f"LCA({anchor.scope_id},{new_scope_id})",
                abstraction=SemanticAbstraction(mask, staged.group_dims),
                sharing_mask=mask,
                evidence_ids=lca_eids,
                parents=set(lca_parents),
                children={anchor.node_id},
                group_status={
                    g: (
                        "SHARED_SUPPORTED"
                        if g in mask
                        else ("PRIVATE_SUPPORTED" if g in stripped_for_anchor else "UNRESOLVED")
                    )
                    for g in range(staged.n_groups)
                },
                creation_reason=f"lca_strip({sorted(stripped_for_anchor)})",
            )
            staged.nodes[lca_id] = ln
            staged.birth_to_node[bid_lca] = lca_id
            for pid in lca_parents:
                editable(pid).children.add(lca_id)
            if staged.topology == "tree":
                for old_p in list(anchor.parents):
                    editable(old_p).children.discard(anchor.node_id)
                anchor.parents = {lca_id}
            else:
                anchor.parents.add(lca_id)
                for pid in list(anchor.parents):
                    if pid != lca_id and staged.nodes[pid].sharing_mask < mask:
                        editable(pid).children.discard(anchor.node_id)
                        anchor.parents.discard(pid)
            staged._refit_node(ln, shared_extra_var=0.0)
            staged._refit_node(anchor, shared_extra_var=shared_extra_var)
            anchor.version += 1
            staged.struct_ops += 1
            return ln

        lca_node = _ensure_lca(src, lca_mask, frozenset(stripped_groups))

        child_parents: Set[str] = {lca_node.node_id}
        if staged.topology == "dag" and secondary_parents:
            covered = set(lca_mask)
            for sec_id, sec_mask in secondary_parents:
                comp = frozenset(set(sec_mask) - covered)
                if not comp:
                    continue
                sec_anchor = staged.nodes[sec_id]
                sec_lca = _ensure_lca(sec_anchor, comp, frozenset(sec_anchor.sharing_mask - comp))
                child_parents.add(sec_lca.node_id)
                covered.update(comp)
            if len(child_parents) > 1 and "u0_root" in child_parents:
                child_parents.discard("u0_root")

        # Spawn specialized sibling child under parent(s) with full mask (free on uncovered dims)
        child_mask = frozenset(range(staged.n_groups))
        primary_pid = lca_node.node_id if lca_node.node_id in child_parents else next(iter(child_parents))
        child_node = staged.add_specialized_node(
            scope_id=new_scope_id,
            sharing_mask=child_mask,
            parent_id=primary_pid,
            evidence_ids=new_eids_set,
            birth_time=bt,
            creation_reason=f"descend_from({lca_node.node_id})",
            shared_extra_var=shared_extra_var,
        )
        if len(child_parents) > 1:
            for pid in child_parents:
                if pid != primary_pid:
                    child_node.parents.add(pid)
                    editable(pid).children.add(child_node.node_id)
            staged._refit_node(child_node, prior_ancestor_ids=child_node.parents, shared_extra_var=shared_extra_var)
        # All fits and slot allocations succeeded. Keep the caller's graph, node
        # and aggregator handles live, including handles to a reused LCA.
        for bid in range(self.aggregator.next_birth_id, staged.aggregator.next_birth_id):
            self.aggregator.register_expert(bt)
            nid = staged.birth_to_node[bid]
            self.nodes[nid] = staged.nodes[nid]
            self.birth_to_node[bid] = nid
        for nid, updated in edited.items():
            vars(self.nodes[nid]).update(vars(updated))
        self.struct_ops = staged.struct_ops
        self.c_fit = staged.c_fit
        self._node_counter = staged._node_counter
        return self.nodes[lca_node.node_id], child_node

    def node_linear_predictive(self, node_id: str, x: np.ndarray, obs_sigma2: float = 1.0) -> Tuple[float, float]:
        """Exact Gaussian predictive mean and variance for node u at feature vector x."""
        _check_mutation_allowed(self)
        node = self.nodes[node_id]
        if node._fitted_dep_digest != self._node_dependency_digest(node):
            self._refit_node(node)
        assert node.posterior_mu is not None and node.posterior_cov is not None
        x_arr = np.asarray(x, dtype=np.float64)
        mean = float(x_arr @ node.posterior_mu)
        var = float(obs_sigma2 + x_arr @ node.posterior_cov @ x_arr)
        return mean, var

    def node_prob_predictive(self, node_id: str, x: np.ndarray, probit_scale: float = 1.0) -> float:
        """Calibrated probit-approximated Bernoulli predictive probability P(Y=1|x, R=0, u)."""
        mean, var = self.node_linear_predictive(node_id, x, obs_sigma2=probit_scale**2)
        return _probit_probability(mean, var)

    def predict_awake_mixture(
        self,
        x: np.ndarray,
        t: int,
        *,
        awake_node_ids: Optional[Iterable[str]] = None,
        mode: str = "prob",
        obs_sigma2: float = 1.0,
    ) -> Tuple[float, Dict[int, float], Dict[int, float]]:
        """Execute the ACTUAL predictive mixture over awake nodes (Theorem 1 coherent!)."""
        _check_mutation_allowed(self)
        nids = (
            list(awake_node_ids)
            if awake_node_ids is not None
            else [nid for nid, n in self.nodes.items() if t >= n.birth_time]
        )
        awake_preds: Dict[int, float] = {}
        for nid in nids:
            n = self.nodes[nid]
            if mode == "prob":
                awake_preds[n.birth_id] = self.node_prob_predictive(nid, x)
            else:
                awake_preds[n.birth_id] = self.node_linear_predictive(nid, x, obs_sigma2=obs_sigma2)[0]
        p_t, weights = self.aggregator.predict(awake_preds, t)
        self.struct_ops += len(nids)
        return p_t, weights, awake_preds

    @_guard_online_observation
    def observe_and_update_causal(
        self,
        rec: EvidenceRecord,
        t: int,
        *,
        awake_node_ids: Optional[Iterable[str]] = None,
        mode: str = "prob",
        loss_fn: Callable[[float, float], float] = bernoulli_log_loss,
        eta: float = 1.0,
        obs_sigma2: float = 1.0,
    ) -> Tuple[float, Dict[int, float]]:
        """Score one evidence event and publish its fit, weights and costs together."""
        mutation_seq = self.aggregator._mutation_seq
        next_birth_id = self.aggregator.next_birth_id
        self.ledger.validate_can_add(rec)
        _validate_online_observation(
            self.aggregator, t, self.ledger, self._observed_online_eids, rec, rec.r, rec.y, loss_fn
        )
        # A prediction can refresh a stale posterior. Keep that refresh private
        # until the loss callback and every score have succeeded.
        staged = copy(self)
        staged._in_observe = False
        staged.nodes = {nid: copy(node) for nid, node in self.nodes.items()}
        staged.struct_ops = staged.c_fit = 0
        _STAGED_OBSERVE_IDS.add(id(staged))
        try:
            _, _, awake_preds = staged.predict_awake_mixture(
                rec.x, t, awake_node_ids=awake_node_ids, mode=mode, obs_sigma2=obs_sigma2
            )
        finally:
            _STAGED_OBSERVE_IDS.discard(id(staged))
        next_agg, p_t, weights = _stage_online_score(self.aggregator, awake_preds, rec.r, rec.y, t, loss_fn, eta)
        with self.ledger._lock:
            _commit_online_score(self.aggregator, next_agg, t, self.ledger, self._observed_online_eids,
                                 rec, mutation_seq, next_birth_id, owner=self)
            if staged.c_fit:
                for nid, node in staged.nodes.items():
                    if node.posterior_mu is not self.nodes[nid].posterior_mu:
                        vars(self.nodes[nid]).update(vars(node))
            self.struct_ops += staged.struct_ops
            self.c_fit += staged.c_fit
        return p_t, weights


class FlatDynamicScopedBank:
    """Killer Control K2 (`K2_IndependentFlatReplay`): Flat representation independently
    reconstructing posteriors & predictions from structural events + EvidenceLedger ONLY.

    NEVER copies posterior_mu / posterior_cov or predicted values from ALDDGraph during
    independent replay (`on_node_birth`, `on_evidence_attach`, `on_reparent`). Must match
    ALDDGraph predictions to <= 1e-10 (ALDD-T8, ALDD-T16).
    """

    def __init__(
        self,
        group_dims: Tuple[int, ...],
        *,
        tau_0: float = 0.25,
        rho_root: float = 0.25,
        ledger: EvidenceLedger,
        auth_store: ProofCarryingAuthStore,
        role_budgets: Optional[Dict[str, float]] = None,
    ) -> None:
        self.group_dims = tuple(int(g) for g in group_dims)
        self.total_dim = int(sum(self.group_dims))
        self.tau_0 = float(tau_0)
        self.ledger = ledger
        self._observed_online_eids: Set[str] = set()
        self._in_observe: bool = False
        self.auth_store = auth_store
        self.aggregator = BirthTimeSpecialistAggregator(
            rho_root=rho_root, root_birth_time=0, role_budgets=role_budgets
        )
        _AGGREGATOR_LEDGER[self.aggregator] = self.ledger
        self.entries: Dict[int, Dict[str, Any]] = {}
        self.node_id_to_bid: Dict[str, int] = {}
        self.flat_ops: int = 0
        self.c_fit: int = 0
        self.c_pred: int = 0
        self.c_graph: int = 0

        # Always initialize Root entry (birth_id=0) independently
        self.entries[0] = {
            "node_id": "u0_root",
            "scope_id": "GLOBAL_ROOT",
            "birth_time": 0,
            "role": "root",
            "is_lca": False,
            "sharing_mask": frozenset(),
            "parent_node_ids": set(),
            "evidence_ids": set(),
            "mu": np.zeros(self.total_dim, dtype=np.float64),
            "cov": (1.0 / self.tau_0) * np.eye(self.total_dim, dtype=np.float64),
            "cert_ids": set(),
            "shared_extra_var": 0.0,
        }
        self.node_id_to_bid["u0_root"] = 0
        self.entries[0]["_fitted_dep_digest"] = self._entry_dependency_digest(0)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name in ("aggregator", "ledger"):
            agg = self.__dict__.get("aggregator")
            ledger = self.__dict__.get("ledger")
            if agg is not None and ledger is not None:
                _AGGREGATOR_LEDGER[agg] = ledger

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        agg = self.__dict__.get("aggregator")
        ledger = self.__dict__.get("ledger")
        if agg is not None and ledger is not None:
            _AGGREGATOR_LEDGER[agg] = ledger

    def _entry_dependency_digest(self, bid: int) -> _PosteriorDependencies:
        entry = self.entries[bid]
        parents = []
        for pid in sorted(entry["parent_node_ids"]):
            if pid != "u0_root":
                p = self.entries[self.node_id_to_bid[pid]]
                parents.append((pid, frozenset(p["evidence_ids"]), frozenset(p["sharing_mask"])))
        return (frozenset(entry["evidence_ids"]), frozenset(entry["sharing_mask"]),
                entry["shared_extra_var"], tuple(parents))

    def _refit_flat_entry(self, bid: int) -> None:
        e = self.entries[bid]
        digest = self._entry_dependency_digest(bid)
        parent_specs = [(eids, mask) for _, eids, mask in digest[3]]
        if e["is_lca"] and not parent_specs:
            mu, cov, _, _ = fit_shared_private_lca_posterior(
                self.ledger, e["evidence_ids"], e["sharing_mask"], self.group_dims, self.tau_0
            )
        else:
            mu, cov, _, _, _ = fit_full_joint_node_posterior(
                self.ledger, e["evidence_ids"], e["sharing_mask"], parent_specs,
                self.group_dims, self.tau_0, shared_extra_var=float(e["shared_extra_var"]),
            )
        e["mu"] = mu
        e["cov"] = cov
        e["_fitted_dep_digest"] = digest
        self.c_fit += 1

    def _refresh_direct_children(self, node_id: str) -> None:
        for bid, entry in self.entries.items():
            if node_id in entry["parent_node_ids"] and entry["_fitted_dep_digest"] != self._entry_dependency_digest(bid):
                self._refit_flat_entry(bid)

    def on_node_birth(
        self,
        *,
        node_id: str,
        birth_id: int,
        birth_time: int,
        scope_id: str,
        sharing_mask: FrozenSet[int],
        parent_node_ids: Iterable[str],
        evidence_ids: Iterable[str],
        is_lca: bool = False,
        role: str = "default",
        shared_extra_var: float = 0.0,
    ) -> None:
        """Independent structural birth event replay (ZERO parameter copying!)."""
        _check_mutation_allowed(self)
        if birth_id not in self.aggregator.birth_time:
            reg_bid = self.aggregator.register_expert(birth_time, role=role)
            if reg_bid != birth_id:
                raise ValueError(f"Birth ID mismatch in K2 replay: {reg_bid} != {birth_id}")
        self.node_id_to_bid[node_id] = birth_id
        self.entries[birth_id] = {
            "node_id": node_id,
            "scope_id": scope_id,
            "birth_time": int(birth_time),
            "role": role,
            "is_lca": bool(is_lca),
            "sharing_mask": frozenset(sharing_mask),
            "parent_node_ids": set(parent_node_ids),
            "evidence_ids": set(evidence_ids),
            "mu": None,
            "cov": None,
            "cert_ids": set(),
            "shared_extra_var": float(shared_extra_var),
        }
        self.c_graph += len(self.entries)
        self.flat_ops += len(self.entries)
        self._refit_flat_entry(birth_id)

    def on_evidence_attach(
        self,
        node_id: str,
        new_evidence_ids: Iterable[str],
        *,
        shared_extra_var: Optional[float] = None,
    ) -> None:
        """Independent evidence attachment replay (refits strictly from flat store + ledger!)."""
        _check_mutation_allowed(self)
        bid = self.node_id_to_bid[node_id]
        e = self.entries[bid]
        e["evidence_ids"].update(new_evidence_ids)
        if shared_extra_var is not None:
            e["shared_extra_var"] = float(shared_extra_var)
        self.c_graph += 1
        self._refit_flat_entry(bid)
        self._refresh_direct_children(node_id)

    def on_reparent(
        self,
        node_id: str,
        new_parent_node_ids: Iterable[str],
        *,
        refit: bool = True,
        shared_extra_var: Optional[float] = None,
    ) -> None:
        _check_mutation_allowed(self)
        bid = self.node_id_to_bid[node_id]
        self.entries[bid]["parent_node_ids"] = set(new_parent_node_ids)
        if shared_extra_var is not None:
            self.entries[bid]["shared_extra_var"] = float(shared_extra_var)
        self.c_graph += len(self.entries)
        if refit:
            self._refit_flat_entry(bid)
        self._refresh_direct_children(node_id)

    def node_linear_predictive(
        self, node_id: str, x: np.ndarray, obs_sigma2: float = 1.0
    ) -> Tuple[float, float]:
        _check_mutation_allowed(self)
        bid = self.node_id_to_bid[node_id]
        e = self.entries[bid]
        if e["_fitted_dep_digest"] != self._entry_dependency_digest(bid):
            self._refit_flat_entry(bid)
        self.c_pred += 1
        self.flat_ops += 1
        x_arr = np.asarray(x, dtype=np.float64)
        mean = float(x_arr @ e["mu"])
        var = float(obs_sigma2 + x_arr @ e["cov"] @ x_arr)
        return mean, var

    def node_prob_predictive(
        self, node_id: str, x: np.ndarray, probit_scale: float = 1.0
    ) -> float:
        mean, var = self.node_linear_predictive(node_id, x, obs_sigma2=probit_scale**2)
        return _probit_probability(mean, var)

    def sync_entry_from_node(self, node: ALDDNode) -> None:
        """Backward-compatible event sync (delegates to independent replay from ledger!)."""
        _check_mutation_allowed(self)
        if node.birth_id == 0:
            self.entries[0]["cert_ids"] = set(node.cert_ids)
            return
        if node.birth_id not in self.entries:
            self.on_node_birth(
                node_id=node.node_id,
                birth_id=node.birth_id,
                birth_time=node.birth_time,
                scope_id=node.scope_id,
                sharing_mask=node.sharing_mask,
                parent_node_ids=node.parents,
                evidence_ids=node.evidence_ids,
                is_lca=node.creation_reason.startswith("lca"),
                shared_extra_var=node.shared_extra_var,
            )
        else:
            e = self.entries[node.birth_id]
            e["parent_node_ids"] = set(node.parents)
            e["evidence_ids"] = set(node.evidence_ids)
            e["sharing_mask"] = frozenset(node.sharing_mask)
            e["shared_extra_var"] = node.shared_extra_var
            e["cert_ids"] = set(node.cert_ids)
            self._refit_flat_entry(node.birth_id)
            self._refresh_direct_children(node.node_id)

    @_guard_online_observation
    def predict_and_update_causal(
        self,
        x: np.ndarray,
        y: float,
        r: int,
        t: int,
        *,
        awake_birth_ids: Optional[Iterable[int]] = None,
        mode: str = "prob",
        loss_fn: Callable[[float, float], float] = bernoulli_log_loss,
        eta: float = 1.0,
    ) -> Tuple[float, Dict[int, float]]:
        """Score an anonymous replay step. For a ledger event use observe_and_update_causal."""
        return self._update_online(
            x, y, r, t, awake_birth_ids, mode, loss_fn, eta, rec=None,
        )

    @_guard_online_observation
    def observe_and_update_causal(
        self, rec: EvidenceRecord, t: int, *, awake_birth_ids: Optional[Iterable[int]] = None,
        mode: str = "prob", loss_fn: Callable[[float, float], float] = bernoulli_log_loss,
        eta: float = 1.0,
    ) -> Tuple[float, Dict[int, float]]:
        """Replay one identified ledger event at most once in this flat bank."""
        self.ledger.validate_can_add(rec)
        return self._update_online(
            rec.x, rec.y, rec.r, t, awake_birth_ids, mode, loss_fn, eta, rec=rec,
        )

    def _update_online(
        self, x: np.ndarray, y: float, r: int, t: int, awake_birth_ids: Optional[Iterable[int]],
        mode: str, loss_fn: Callable[[float, float], float], eta: float, *, rec: Optional[EvidenceRecord],
    ) -> Tuple[float, Dict[int, float]]:
        mutation_seq = self.aggregator._mutation_seq
        next_birth_id = self.aggregator.next_birth_id
        _validate_online_observation(
            self.aggregator, t, self.ledger, self._observed_online_eids, rec, r, y, loss_fn
        )
        bids = (
            list(awake_birth_ids)
            if awake_birth_ids is not None
            else [bid for bid, e in self.entries.items() if t >= e["birth_time"]]
        )
        staged = copy(self)
        staged._in_observe = False
        staged.entries = self.entries.copy()
        staged.flat_ops = staged.c_pred = staged.c_fit = 0
        awake_preds = {}
        _STAGED_OBSERVE_IDS.add(id(staged))
        try:
            for bid in bids:
                entry = staged.entries[bid] = self.entries[bid].copy()
                nid = entry["node_id"]
                if mode == "prob":
                    awake_preds[bid] = staged.node_prob_predictive(nid, x)
                else:
                    awake_preds[bid] = staged.node_linear_predictive(nid, x)[0]
        finally:
            _STAGED_OBSERVE_IDS.discard(id(staged))
        next_agg, p_t, weights = _stage_online_score(self.aggregator, awake_preds, r, y, t, loss_fn, eta)
        with self.ledger._lock:
            _commit_online_score(self.aggregator, next_agg, t, self.ledger, self._observed_online_eids,
                                 rec, mutation_seq, next_birth_id, owner=self)
            if staged.c_fit:
                for bid in bids:
                    self.entries[bid].update(staged.entries[bid])
            self.flat_ops += staged.flat_ops
            self.c_pred += staged.c_pred
            self.c_fit += staged.c_fit
        return p_t, weights
