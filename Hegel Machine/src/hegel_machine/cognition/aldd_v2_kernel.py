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

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Immutable Evidence Ledger (Exact Deduplication & R=0 Nullity Discipline)
# ---------------------------------------------------------------------------

class SoundnessViolationError(RuntimeError):
    """Raised immediately when a verified positive contradicts a certified scope."""


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    task_id: str
    scope_id: str
    contract_version: str
    x: np.ndarray
    r: int  # 0 = unrefuted, 1 = certified refuted
    y: float
    sigma2: float = 1.0
    proof_witness: Optional[str] = None

    def __post_init__(self) -> None:
        if self.r not in (0, 1):
            raise ValueError(f"r must be 0 or 1, got {self.r}")
        if self.sigma2 <= 0.0 or not math.isfinite(self.sigma2):
            raise ValueError(f"sigma2 must be positive finite, got {self.sigma2}")
        arr = np.asarray(self.x, dtype=np.float64).copy()
        arr.setflags(write=False)
        object.__setattr__(self, "x", arr)


class EvidenceLedger:
    """Append-only global store guaranteeing zero double-counting by evidence_id."""

    def __init__(self) -> None:
        self._records: Dict[str, EvidenceRecord] = {}

    def add(self, rec: EvidenceRecord) -> str:
        existing = self._records.get(rec.evidence_id)
        if existing is not None:
            if (
                existing.task_id != rec.task_id
                or existing.scope_id != rec.scope_id
                or existing.contract_version != rec.contract_version
                or existing.r != rec.r
                or abs(existing.y - rec.y) > 1e-12
                or abs(existing.sigma2 - rec.sigma2) > 1e-12
                or existing.proof_witness != rec.proof_witness
                or not np.allclose(existing.x, rec.x, atol=1e-12, rtol=0.0)
            ):
                raise ValueError(
                    f"Conflicting duplicate evidence_id={rec.evidence_id!r}"
                )
            return rec.evidence_id
        self._records[rec.evidence_id] = rec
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


def fit_deduplicated_gaussian_posterior(
    ledger: EvidenceLedger,
    evidence_ids: Iterable[str],
    prior_mu: np.ndarray,
    prior_prec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact conjugate Gaussian linear regression posterior strictly on deduplicated R=0 rows.

    Returns:
      (post_mu, post_cov, post_prec, max_grad_main_on_refuted_norm, max_fisher_refuted_norm)
    Because R=1 rows are excluded by hard gate from main likelihood, their direct main
    gradient and Fisher information norms are mathematically and numerically 0.0.
    """
    prior_mu = np.asarray(prior_mu, dtype=np.float64)
    prior_prec = np.asarray(prior_prec, dtype=np.float64)
    d = prior_mu.shape[0]
    prec = prior_prec.copy()
    rhs = prior_prec @ prior_mu

    all_recs = ledger.deduplicated_records(evidence_ids)
    max_grad_ref = 0.0
    max_fisher_ref = 0.0

    for rec in all_recs:
        if rec.r == 1:
            # Main conditional likelihood is gated by (1 - R) == 0 -> exact 0 grad & Fisher
            grad_ref = 0.0 * rec.x
            fisher_ref = 0.0 * np.outer(rec.x, rec.x)
            max_grad_ref = max(max_grad_ref, float(np.linalg.norm(grad_ref)))
            max_fisher_ref = max(max_fisher_ref, float(np.linalg.norm(fisher_ref)))
            continue
        inv_s2 = 1.0 / rec.sigma2
        prec += inv_s2 * np.outer(rec.x, rec.x)
        rhs += inv_s2 * rec.y * rec.x

    # Symmetrize for numerical stability
    prec = 0.5 * (prec + prec.T)
    post_cov = np.linalg.solve(prec, np.eye(d, dtype=np.float64))
    post_cov = 0.5 * (post_cov + post_cov.T)
    post_mu = post_cov @ rhs
    return post_mu, post_cov, prec, max_grad_ref, max_fisher_ref


def fit_shared_private_lca_posterior(
    ledger: EvidenceLedger,
    evidence_ids: Iterable[str],
    sharing_mask: FrozenSet[int],
    group_dims: Tuple[int, ...],
    tau_0: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Exact Schur-complement Bayesian marginal posterior for an LCA node.

    - Deduplicates all `evidence_id`s globally via `ledger` (ZERO double-counting!).
    - Excludes `R=1` rows with exact `0.0` direct main gradient & Fisher norm.
    - Gives each distinct `task_id` its OWN private parameter vector on stripped
      groups g not in `sharing_mask`, while pooling the shared parameter vector on
      g in `sharing_mask`. Marginalizes out each task's private parameters exactly
      via Schur complement so opposing shifted regimes (e.g. +m vs -m in W3) NEVER
      contaminate shared coordinates or artificially shrink shared covariance!
    - For K=1 single task, mathematically identical to the exact marginal block of
      `fit_deduplicated_gaussian_posterior` to machine precision (<= 1e-14).
    - Stripped coordinates g not in `sharing_mask` are kept cleanly at diffuse prior (0, tau_0^-1 I).
    """
    total_dim = int(sum(group_dims))
    post_mu = np.zeros(total_dim, dtype=np.float64)
    post_cov = (1.0 / tau_0) * np.eye(total_dim, dtype=np.float64)

    all_recs = ledger.deduplicated_records(evidence_ids)
    max_grad_ref = 0.0
    max_fisher_ref = 0.0

    by_task: Dict[str, List[EvidenceRecord]] = {}
    for rec in all_recs:
        if rec.r == 1:
            max_grad_ref = max(max_grad_ref, float(np.linalg.norm(0.0 * rec.x)))
            max_fisher_ref = max(max_fisher_ref, float(np.linalg.norm(0.0 * np.outer(rec.x, rec.x))))
            continue
        by_task.setdefault(rec.task_id, []).append(rec)

    if not sharing_mask or not by_task:
        return post_mu, post_cov, max_grad_ref, max_fisher_ref

    s_idx_list: List[int] = []
    p_idx_list: List[int] = []
    offset = 0
    for g, gd in enumerate(group_dims):
        rng_idx = list(range(offset, offset + gd))
        if g in sharing_mask:
            s_idx_list.extend(rng_idx)
        else:
            p_idx_list.extend(rng_idx)
        offset += gd

    s_idx = np.asarray(s_idx_list, dtype=np.int64)
    p_idx = np.asarray(p_idx_list, dtype=np.int64)
    d_s = int(s_idx.size)
    d_p = int(p_idx.size)

    lam_ss = tau_0 * np.eye(d_s, dtype=np.float64)
    eta_s = np.zeros(d_s, dtype=np.float64)

    for recs_k in by_task.values():
        h_ss = np.zeros((d_s, d_s), dtype=np.float64)
        b_s = np.zeros(d_s, dtype=np.float64)
        if d_p > 0:
            h_sp = np.zeros((d_s, d_p), dtype=np.float64)
            h_pp = tau_0 * np.eye(d_p, dtype=np.float64)
            b_p = np.zeros(d_p, dtype=np.float64)
            for rec in recs_k:
                inv_s2 = 1.0 / rec.sigma2
                xs = rec.x[s_idx]
                xp = rec.x[p_idx]
                h_ss += inv_s2 * np.outer(xs, xs)
                h_sp += inv_s2 * np.outer(xs, xp)
                h_pp += inv_s2 * np.outer(xp, xp)
                b_s += inv_s2 * rec.y * xs
                b_p += inv_s2 * rec.y * xp
            h_pp = 0.5 * (h_pp + h_pp.T)
            # Exact Schur complement eliminating private beta_{k, P}
            sol_ps = np.linalg.solve(h_pp, h_sp.T)
            sol_bp = np.linalg.solve(h_pp, b_p)
            lam_ss += h_ss - h_sp @ sol_ps
            eta_s += b_s - h_sp @ sol_bp
        else:
            for rec in recs_k:
                inv_s2 = 1.0 / rec.sigma2
                xs = rec.x[s_idx]
                h_ss += inv_s2 * np.outer(xs, xs)
                b_s += inv_s2 * rec.y * xs
            lam_ss += h_ss
            eta_s += b_s

    lam_ss = 0.5 * (lam_ss + lam_ss.T)
    cov_s = np.linalg.solve(lam_ss, np.eye(d_s, dtype=np.float64))
    cov_s = 0.5 * (cov_s + cov_s.T)
    mu_s = cov_s @ eta_s

    post_mu[s_idx] = mu_s
    post_cov[np.ix_(s_idx, s_idx)] = cov_s
    post_cov = 0.5 * (post_cov + post_cov.T)
    return post_mu, post_cov, max_grad_ref, max_fisher_ref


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
    """Exact full-joint linear-Gaussian shared-private posterior for a graph/flat node.

    - Globally deduplicates every `evidence_id` across `node` and ALL parents so every
      likelihood factor enters the joint model AT MOST ONCE (zero double-counting even
      across overlapping multi-parent DAGs!).
    - Preserves FULL d x d off-diagonal cross-group covariance (never drops off-diagonal
      blocks when passing ancestor cavity information to children!).
    - Marginalizes out each ancestor task's private nuisance coordinates via exact Schur
      complement, matching an independent full-joint solver over (beta_target, {beta_priv,k})
      to <= 1e-13 when shared_extra_var == 0.0.
    - Excludes R=1 rows with exact 0.0 direct main gradient and Fisher information.
    """
    total_dim = int(sum(group_dims))
    g_slices: List[slice] = []
    off = 0
    for gd in group_dims:
        g_slices.append(slice(off, off + int(gd)))
        off += int(gd)

    node_eid_set: Set[str] = set(node_evidence_ids)
    norm_parents: List[Tuple[Set[str], FrozenSet[int]]] = [
        (set(peids), frozenset(pmask)) for peids, pmask in parent_specs if pmask
    ]

    # Collect strictly ancestor-only deduplicated evidence IDs
    anc_eid_set: Set[str] = set()
    for peids, _ in norm_parents:
        anc_eid_set.update(peids)
    anc_eid_set -= node_eid_set

    anc_recs = ledger.deduplicated_records(anc_eid_set)
    node_recs = ledger.deduplicated_records(node_eid_set)

    max_grad_ref = 0.0
    max_fisher_ref = 0.0

    # Map each ancestor R=0 record to its exact shared coordinate groups S(r)
    by_task: Dict[str, List[Tuple[EvidenceRecord, FrozenSet[int]]]] = {}
    covered_dims_set: Set[int] = set()
    for rec in anc_recs:
        if rec.r == 1:
            max_grad_ref = max(max_grad_ref, float(np.linalg.norm(0.0 * rec.x)))
            max_fisher_ref = max(max_fisher_ref, float(np.linalg.norm(0.0 * np.outer(rec.x, rec.x))))
            continue
        shared_g: Set[int] = set()
        for peids, pmask in norm_parents:
            if rec.evidence_id in peids:
                shared_g.update(pmask & node_sharing_mask)
        if not shared_g:
            continue
        for g in shared_g:
            sl = g_slices[g]
            covered_dims_set.update(range(sl.start, sl.stop))
        by_task.setdefault(rec.task_id, []).append((rec, frozenset(shared_g)))

    lam_cav = tau_0 * np.eye(total_dim, dtype=np.float64)
    eta_cav = np.zeros(total_dim, dtype=np.float64)

    for task_items in by_task.values():
        # Identify all private coordinate indices active in this ancestor task
        priv_cols_set: Set[int] = set()
        for rec, sg in task_items:
            for g in range(len(group_dims)):
                if g not in sg:
                    sl = g_slices[g]
                    priv_cols_set.update(range(sl.start, sl.stop))
        priv_cols = sorted(priv_cols_set)
        col_to_pidx = {c: idx for idx, c in enumerate(priv_cols)}
        d_p = len(priv_cols)

        h_tt = np.zeros((total_dim, total_dim), dtype=np.float64)
        b_t = np.zeros(total_dim, dtype=np.float64)
        if d_p > 0:
            h_tp = np.zeros((total_dim, d_p), dtype=np.float64)
            h_pp = tau_0 * np.eye(d_p, dtype=np.float64)
            b_p = np.zeros(d_p, dtype=np.float64)
            for rec, sg in task_items:
                inv_s2 = 1.0 / rec.sigma2
                xt = np.zeros(total_dim, dtype=np.float64)
                xp = np.zeros(d_p, dtype=np.float64)
                for g in range(len(group_dims)):
                    sl = g_slices[g]
                    if g in sg:
                        xt[sl] = rec.x[sl]
                    else:
                        for c in range(sl.start, sl.stop):
                            xp[col_to_pidx[c]] = rec.x[c]
                h_tt += inv_s2 * np.outer(xt, xt)
                h_tp += inv_s2 * np.outer(xt, xp)
                h_pp += inv_s2 * np.outer(xp, xp)
                b_t += inv_s2 * rec.y * xt
                b_p += inv_s2 * rec.y * xp
            h_pp = 0.5 * (h_pp + h_pp.T)
            sol_pt = np.linalg.solve(h_pp, h_tp.T)
            sol_bp = np.linalg.solve(h_pp, b_p)
            lam_cav += h_tt - h_tp @ sol_pt
            eta_cav += b_t - h_tp @ sol_bp
        else:
            for rec, _ in task_items:
                inv_s2 = 1.0 / rec.sigma2
                h_tt += inv_s2 * np.outer(rec.x, rec.x)
                b_t += inv_s2 * rec.y * rec.x
            lam_cav += h_tt
            eta_cav += b_t

    lam_cav = 0.5 * (lam_cav + lam_cav.T)
    if shared_extra_var > 0.0 and covered_dims_set:
        cov_cav = np.linalg.solve(lam_cav, np.eye(total_dim, dtype=np.float64))
        cov_cav = 0.5 * (cov_cav + cov_cav.T)
        mu_cav = cov_cav @ eta_cav
        cov_prior = cov_cav.copy()
        for c in covered_dims_set:
            cov_prior[c, c] += float(shared_extra_var)
        cov_prior = 0.5 * (cov_prior + cov_prior.T)
        lam_prior = np.linalg.solve(cov_prior, np.eye(total_dim, dtype=np.float64))
        lam_prior = 0.5 * (lam_prior + lam_prior.T)
        eta_prior = lam_prior @ mu_cav
    else:
        lam_prior = lam_cav
        eta_prior = eta_cav

    # Condition full prior on ALL of node's own disjoint R=0 observations!
    prec = lam_prior.copy()
    rhs = eta_prior.copy()
    for rec in node_recs:
        if rec.r == 1:
            max_grad_ref = max(max_grad_ref, float(np.linalg.norm(0.0 * rec.x)))
            max_fisher_ref = max(max_fisher_ref, float(np.linalg.norm(0.0 * np.outer(rec.x, rec.x))))
            continue
        inv_s2 = 1.0 / rec.sigma2
        prec += inv_s2 * np.outer(rec.x, rec.x)
        rhs += inv_s2 * rec.y * rec.x

    prec = 0.5 * (prec + prec.T)
    post_cov = np.linalg.solve(prec, np.eye(total_dim, dtype=np.float64))
    post_cov = 0.5 * (post_cov + post_cov.T)
    post_mu = post_cov @ rhs
    return post_mu, post_cov, prec, max_grad_ref, max_fisher_ref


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

def _canonical_predicate_fingerprint(
    rule_fn: Callable[[Any], bool],
    *,
    canonical_predicate_hash: str = "",
    checker_version: str = "c0_v1",
) -> str:
    """Compute immutable semantic predicate fingerprint combining explicit hash + bytecode/closure."""
    h = hashlib.sha256()
    h.update(checker_version.encode("utf-8"))
    h.update(b"|")
    h.update(canonical_predicate_hash.encode("utf-8"))
    h.update(b"|")
    code = getattr(rule_fn, "__code__", None)
    if code is not None:
        h.update(code.co_code)
        h.update(b"|")
        h.update(repr(code.co_consts).encode("utf-8"))
        h.update(b"|")
        h.update(repr(code.co_names).encode("utf-8"))
        closure = getattr(rule_fn, "__closure__", None) or ()
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                val = "<empty_cell>"
            h.update(b"|")
            h.update(repr(val).encode("utf-8"))
    else:
        h.update(f"callable_obj:{type(rule_fn).__qualname__}:{id(rule_fn)}".encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class ProofCertificate:
    cert_id: str
    rule_id: str
    scope_ids: FrozenSet[str]
    contract_version: str
    rule_fn: Callable[[Any], bool]
    proof_provenance: str
    canonical_predicate_hash: str = ""
    checker_version: str = "c0_v1"
    dependency_cert_ids: FrozenSet[str] = frozenset()


class ProofCarryingAuthStore:
    """Strictly separates logical hard-pruning authority from statistical routing.

    Enforces:
      - Immutable cert_id registration (no silent overwrites).
      - Canonical semantic predicate identity per rule_id (rejects same rule_id with
        different predicates or checker versions!).
      - Transitive dependency validity: revoking ANY base certificate immediately
        invalidates all derived/promoted certificates depending on it.
    """

    def __init__(self) -> None:
        self._certs: Dict[str, ProofCertificate] = {}
        self._rule_fingerprints: Dict[str, str] = {}
        self._revoked_versions: Set[str] = set()
        self._revoked_cert_ids: Set[str] = set()
        self.auth_check_ops: int = 0

    def register(self, cert: ProofCertificate) -> None:
        if cert.cert_id in self._certs:
            raise ValueError(f"Duplicate cert_id={cert.cert_id!r}: overwriting certificates is forbidden.")
        fp = _canonical_predicate_fingerprint(
            cert.rule_fn,
            canonical_predicate_hash=cert.canonical_predicate_hash,
            checker_version=cert.checker_version,
        )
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
            if bool(cert.rule_fn(candidate)):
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
        if not covering_cert_ids:
            raise PermissionError("Promotion denied: no formal covering certificates provided.")
        covered: Set[str] = set()
        rule_id: Optional[str] = None
        rule_fn: Optional[Callable[[Any], bool]] = None
        pred_hash: str = ""
        checker_ver: str = "c0_v1"
        base_fp: Optional[str] = None

        for cid in covering_cert_ids:
            if cid not in self._certs:
                raise PermissionError(f"Promotion denied: unknown cert_id={cid!r}")
            c = self._certs[cid]
            if not self.is_valid_cert(c, contract_version):
                raise PermissionError(
                    f"Promotion denied: cert_id={cid!r} invalid/revoked for contract={contract_version!r}"
                )
            fp_c = _canonical_predicate_fingerprint(
                c.rule_fn,
                canonical_predicate_hash=c.canonical_predicate_hash,
                checker_version=c.checker_version,
            )
            if rule_id is None:
                rule_id = c.rule_id
                rule_fn = c.rule_fn
                pred_hash = c.canonical_predicate_hash
                checker_ver = c.checker_version
                base_fp = fp_c
            else:
                if c.rule_id != rule_id:
                    raise PermissionError(
                        f"Promotion denied: mismatched rule_id {c.rule_id!r} != {rule_id!r}"
                    )
                if fp_c != base_fp:
                    raise PermissionError(
                        f"Promotion denied: predicate semantic mismatch for rule_id={rule_id!r}"
                    )
            covered.update(c.scope_ids)

        missing = target_scope_ids - covered
        if missing:
            raise PermissionError(
                f"Promotion denied: target scopes {sorted(missing)} lack formal proof coverage!"
            )
        assert rule_id is not None and rule_fn is not None
        promoted = ProofCertificate(
            cert_id=new_cert_id,
            rule_id=rule_id,
            scope_ids=frozenset(target_scope_ids),
            contract_version=contract_version,
            rule_fn=rule_fn,
            proof_provenance=f"coverage_union({','.join(sorted(covering_cert_ids))})",
            canonical_predicate_hash=pred_hash,
            checker_version=checker_ver,
            dependency_cert_ids=frozenset(covering_cert_ids),
        )
        self.register(promoted)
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
    """Top-down exact conditional marginal-likelihood group selection (diffuse-Root upward!).

    WHY TOP-DOWN FROM DIFFUSE ROOT (NOT BACKWARD FROM ALL-CLAMPED):
    If >= 2 groups shifted strongly, testing backward from an all-clamped source prior
    causes massive residual misspecification from the OTHER shifted groups to contaminate
    the Bayes factor of a true shared group. Evaluating top-down starting from diffuse
    (0, tau_0^-1 I) ensures unconfirmed shifted groups NEVER poison true shared groups:
      1. Start with `kept = empty` (all groups at diffuse `(0, tau_0^-1 I)`).
      2. At each pass, for each `g in remaining`, test locking `g` to `(source_mu[g], source_cov[g])`
         while `kept` stays locked and `remaining \\ {g}` stays diffuse.
         Note: `log_bf_local_over_share < 0` means locking `g` to source IMPROVES marginal evidence!
      3. Greedily absorb the best group `g*` as long as `log_bf_local_over_share <= gamma`
         (i.e. NOT `PRIVATE_SUPPORTED`: strictly preserves 3-valued UNRESOLVED conservatism on
         sparse null streams like W0 while immediately isolating every genuinely shifted group!).
      4. Groups never absorbed (`log_bf_local_over_share > gamma`) are returned as `stripped`.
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
    return float(mx + math.log(sum(math.exp(v - mx) for v in vals)))


def bernoulli_log_loss(p: float, y: float, eps: float = 1e-12) -> float:
    pc = min(1.0 - eps, max(eps, float(p))) if eps > 0.0 else float(p)
    yf = float(y)
    return -(yf * math.log(pc) + (1.0 - yf) * math.log(1.0 - pc))


def brier_loss(p: float, y: float) -> float:
    return float((float(p) - float(y)) ** 2)


def gaussian_nll(mean: float, var: float, y: float) -> float:
    """Exact Gaussian negative log-likelihood -log N(y | mean, var).
    1-exp-concave (eta = 1.0) under the predictive density mixture p_t(y) = sum_u pi_t(u) p_{u,t}(y)!
    """
    v = max(1e-6, float(var))
    diff = float(y) - float(mean)
    return 0.5 * (math.log(2.0 * math.pi * v) + (diff * diff) / v)


def gaussian_mixture_nll(
    weights: Sequence[float], means: Sequence[float], vars_: Sequence[float], y: float
) -> float:
    """Exact negative log-likelihood of the Gaussian predictive density mixture."""
    log_terms = []
    for w, m, v in zip(weights, means, vars_):
        if w <= 0.0:
            continue
        log_terms.append(math.log(w) - gaussian_nll(m, v, y))
    mx = max(log_terms)
    return -(mx + math.log(sum(math.exp(lt - mx) for lt in log_terms)))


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
    - Uses exact log-space Gaussian predictive-density scoring (zero IEEE-754 underflow)
      and consistent pre-mix Bernoulli component clipping so Theorem 1 regret holds
      unconditionally for all finite inputs.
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
            if not role_budgets or any(v <= 0.0 for v in role_budgets.values()):
                raise ValueError("All role_budgets values must be strictly positive.")
            tot_rb = float(sum(role_budgets.values()))
            if abs(tot_rb - 1.0) > 1e-9:
                raise ValueError(f"role_budgets must sum to 1.0, got {tot_rb}")
            self.role_budgets: Optional[Dict[str, float]] = {k: float(v) for k, v in role_budgets.items()}
            self._role_next_idx: Dict[str, int] = {k: 1 for k in role_budgets}
        else:
            self.role_budgets = None
            self._role_next_idx = {}
        self.birth_time: Dict[int, int] = {0: int(root_birth_time)}
        self.expert_role: Dict[int, str] = {0: "root"}
        self.prior_mass: Dict[int, float] = {0: self.rho_root}
        self.log_weight: Dict[int, float] = {0: math.log(self.rho_root)}
        self.cum_loss_agg_on_active: Dict[int, float] = {0: 0.0}
        self.cum_loss_exp_on_active: Dict[int, float] = {0: 0.0}
        self.active_steps: Dict[int, int] = {0: 0}
        self.total_agg_loss: float = 0.0
        self._cum_eta_agg_loss: float = 0.0
        self.next_birth_id: int = 1
        self.current_step: int = 0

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
        """Exact tail sum of unallocated future slots across all roles."""
        if self.role_budgets is None:
            return (1.0 - self.rho_root) / float(self.next_birth_id)
        return float(
            sum(
                (1.0 - self.rho_root) * pi_r / float(self._role_next_idx[r])
                for r, pi_r in self.role_budgets.items()
            )
        )

    def total_initial_mass_check(self) -> float:
        return float(sum(self.prior_mass.values()) + self.unallocated_mass())

    def register_expert(self, birth_time: int, *, role: str = "default") -> int:
        if birth_time < self.current_step:
            raise ValueError(
                f"Causal violation: registering expert with birth_time={birth_time} < current_step={self.current_step}"
            )
        j = self.next_birth_id
        if self.role_budgets is not None:
            if role not in self.role_budgets:
                raise ValueError(f"Unknown role={role!r}; allowed={sorted(self.role_budgets.keys())}")
            jr = self._role_next_idx[role]
            rho_j = (1.0 - self.rho_root) * self.role_budgets[role] / float(jr * (jr + 1))
            self._role_next_idx[role] = jr + 1
        else:
            rho_j = (1.0 - self.rho_root) / float(j * (j + 1))
        self.next_birth_id += 1
        self.birth_time[j] = int(birth_time)
        self.expert_role[j] = role
        self.prior_mass[j] = rho_j
        self.log_weight[j] = math.log(rho_j) - self._cum_eta_agg_loss
        self.cum_loss_agg_on_active[j] = 0.0
        self.cum_loss_exp_on_active[j] = 0.0
        self.active_steps[j] = 0
        return j

    def register_fixed_prior_expert(self, birth_time: int, prior_mass: float, *, role: str = "fixed") -> int:
        """Register a pre-allocated fixed-mass expert (e.g. permutation-invariant K4 masks)."""
        if birth_time < self.current_step:
            raise ValueError(
                f"Causal violation: registering expert with birth_time={birth_time} < current_step={self.current_step}"
            )
        if prior_mass <= 0.0:
            raise ValueError("prior_mass must be strictly positive")
        j = self.next_birth_id
        self.next_birth_id += 1
        self.birth_time[j] = int(birth_time)
        self.expert_role[j] = role
        self.prior_mass[j] = float(prior_mass)
        self.log_weight[j] = math.log(float(prior_mass)) - self._cum_eta_agg_loss
        self.cum_loss_agg_on_active[j] = 0.0
        self.cum_loss_exp_on_active[j] = 0.0
        self.active_steps[j] = 0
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

    def awake_normalized_weights(self, awake_ids: Iterable[int], t: int) -> Dict[int, float]:
        ids = self._validate_awake_ids(awake_ids, t)
        log_z = _logsumexp([self.log_weight[j] for j in ids])
        return {j: math.exp(self.log_weight[j] - log_z) for j in ids}

    def predict(
        self,
        awake_preds: Dict[int, float],
        t: int,
        *,
        clip_prob_eps: Optional[float] = None,
    ) -> Tuple[float, Dict[int, float]]:
        weights = self.awake_normalized_weights(awake_preds.keys(), t)
        if clip_prob_eps is not None and clip_prob_eps > 0.0:
            p_t = float(
                sum(
                    weights[j] * min(1.0 - clip_prob_eps, max(clip_prob_eps, float(awake_preds[j])))
                    for j in weights
                )
            )
        else:
            p_t = float(sum(weights[j] * float(awake_preds[j]) for j in weights))
        return p_t, weights

    def step_abstain_all(self, t: int) -> None:
        """Advance causal clock on R=1 refuted rows with exact 0.0 weight/loss mutation."""
        if t != self.current_step:
            raise ValueError(f"Expected causal step t={self.current_step}, got t={t}")
        self.current_step += 1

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
        if t != self.current_step:
            raise ValueError(f"Expected causal step t={self.current_step}, got t={t}")
        is_bern = loss_fn is bernoulli_log_loss
        eps_c = 1e-12 if is_bern else None
        p_t, weights = self.predict(awake_preds, t, clip_prob_eps=eps_c)
        if is_bern:
            loss_agg = bernoulli_log_loss(p_t, y, eps=0.0)
        else:
            loss_agg = float(loss_fn(p_t, y))
        self.total_agg_loss += loss_agg
        self._cum_eta_agg_loss += eta * loss_agg

        awake_set = set(awake_preds.keys())
        for j in list(self.log_weight.keys()):
            if j in awake_set:
                pj = float(awake_preds[j])
                if is_bern:
                    pj_c = min(1.0 - 1e-12, max(1e-12, pj))
                    lj = bernoulli_log_loss(pj_c, y, eps=0.0)
                else:
                    lj = float(loss_fn(pj, y))
                self.log_weight[j] -= eta * lj
                self.cum_loss_agg_on_active[j] += loss_agg
                self.cum_loss_exp_on_active[j] += lj
                self.active_steps[j] += 1
            else:
                self.log_weight[j] -= eta * loss_agg

        self.current_step += 1
        return p_t, weights

    def update_gaussian_mixture(
        self,
        awake_gaussians: Dict[int, Tuple[float, float]],
        y: float,
        t: int,
        *,
        eta: float = 1.0,
    ) -> Tuple[float, float, Dict[int, float]]:
        """Exact log-space Bayes / log-loss update (eta=1.0) over awake Gaussian predictive densities.

        Computes log mixture density directly in log-space via log-sum-exp over
        `log_weight[j] - gaussian_nll(m_j, v_j, y)` so IEEE-754 weight underflow NEVER
        erases a component that dominates the observed outcome! Guarantees unconditional
        Theorem 1 log-loss regret <= log(1/rho_j)/eta for ALL finite inputs.
        """
        if t != self.current_step:
            raise ValueError(f"Expected causal step t={self.current_step}, got t={t}")
        ids = self._validate_awake_ids(awake_gaussians.keys(), t)
        log_z_prior = _logsumexp([self.log_weight[j] for j in ids])
        weights = {j: math.exp(self.log_weight[j] - log_z_prior) for j in ids}
        mix_mean = float(sum(weights[j] * float(awake_gaussians[j][0]) for j in ids))

        nlls = {j: gaussian_nll(awake_gaussians[j][0], awake_gaussians[j][1], y) for j in ids}
        log_z_joint = _logsumexp([self.log_weight[j] - nlls[j] for j in ids])
        loss_agg = float(-(log_z_joint - log_z_prior))

        self.total_agg_loss += loss_agg
        self._cum_eta_agg_loss += eta * loss_agg

        awake_set = set(ids)
        for j in list(self.log_weight.keys()):
            if j in awake_set:
                lj = nlls[j]
                self.log_weight[j] -= eta * lj
                self.cum_loss_agg_on_active[j] += loss_agg
                self.cum_loss_exp_on_active[j] += lj
                self.active_steps[j] += 1
            else:
                self.log_weight[j] -= eta * loss_agg

        self.current_step += 1
        return mix_mean, loss_agg, weights

    def active_regret(self, birth_id: int) -> float:
        return float(
            self.cum_loss_agg_on_active[birth_id] - self.cum_loss_exp_on_active[birth_id]
        )

    def theoretical_regret_bound(self, birth_id: int, eta: float) -> float:
        return float(math.log(1.0 / self.prior_mass[birth_id]) / eta)


# ---------------------------------------------------------------------------
# 6. ALDD-v2 Graph (DAG & Laminar Tree) + Exact Parity FlatDynamicScopedBank
# ---------------------------------------------------------------------------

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
        self.auth_store: ProofCarryingAuthStore = (
            auth_store if auth_store is not None else ProofCarryingAuthStore()
        )
        self.aggregator = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
        self.nodes: Dict[str, ALDDNode] = {}
        self.birth_to_node: Dict[int, str] = {}
        self.struct_ops: int = 0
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
          - Fits exact Schur-complement shared-private posterior on E_cav so opposing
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
        shared_extra_var: float = 0.0,
    ) -> None:
        if node.creation_reason.startswith("lca"):
            post_mu, post_cov, g_ref, f_ref = fit_shared_private_lca_posterior(
                self.ledger, node.evidence_ids, node.sharing_mask, self.group_dims, self.tau_0
            )
            node.posterior_mu = post_mu
            node.posterior_cov = post_cov
            node.max_grad_refuted_norm = max(node.max_grad_refuted_norm, g_ref)
            node.max_fisher_refuted_norm = max(node.max_fisher_refuted_norm, f_ref)
            return

        if prior_ancestor_ids is not None:
            pids = [pid for pid in prior_ancestor_ids if pid is not None and pid in self.nodes and pid != "u0_root"]
        elif prior_ancestor_id is not None:
            pids = [prior_ancestor_id] if (prior_ancestor_id in self.nodes and prior_ancestor_id != "u0_root") else []
        else:
            pids = [pid for pid in node.parents if pid in self.nodes and pid != "u0_root"]

        parent_specs = [
            (self.nodes[pid].evidence_ids, self.nodes[pid].sharing_mask)
            for pid in pids
        ]
        post_mu, post_cov, _, g_ref, f_ref = fit_full_joint_node_posterior(
            self.ledger,
            node.evidence_ids,
            node.sharing_mask,
            parent_specs,
            self.group_dims,
            self.tau_0,
            shared_extra_var=shared_extra_var,
        )
        node.posterior_mu = post_mu
        node.posterior_cov = post_cov
        node.max_grad_refuted_norm = max(node.max_grad_refuted_norm, g_ref)
        node.max_fisher_refuted_norm = max(node.max_fisher_refuted_norm, f_ref)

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
        bt = self.aggregator.current_step if birth_time is None else int(birth_time)
        bid = self.aggregator.register_expert(bt)
        self._node_counter += 1
        nid = node_id if node_id is not None else f"u{bid}_{scope_id}"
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
        self.nodes[nid] = node
        self.birth_to_node[bid] = nid
        parent.children.add(nid)
        self._refit_node(node, prior_ancestor_id=parent_id, shared_extra_var=shared_extra_var)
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
        - Uses exact Schur-complement shared-private LCA fitting + cavity priors so ZERO
          evidence_ids are double-counted AND child retains 100% of its own data!
        """
        if secondary_parents and self.topology != "dag":
            raise ValueError("Multi-parent secondary docking is forbidden in strict laminar topology='tree'.")

        src = self.nodes[source_node_id]
        bt = self.aggregator.current_step if birth_time is None else int(birth_time)
        lca_mask = frozenset(src.sharing_mask - frozenset(stripped_groups))
        new_eids_set = set(new_evidence_ids)

        def _ensure_lca(anchor: ALDDNode, mask: FrozenSet[int], stripped_for_anchor: FrozenSet[int]) -> ALDDNode:
            if len(mask) == 0:
                return self.nodes["u0_root"]
            strict_sub = [n for n in self.nodes.values() if n.sharing_mask < mask]
            maximal_parents = [
                n for n in strict_sub
                if not any(other.node_id != n.node_id and n.sharing_mask < other.sharing_mask for other in strict_sub)
            ]
            if self.topology == "tree":
                chosen_parent = max(maximal_parents, key=lambda n: (len(n.sharing_mask), -n.birth_id))
                lca_parents = {chosen_parent.node_id}
            else:
                lca_parents = {n.node_id for n in maximal_parents}

            existing_same = [
                n for n in self.nodes.values()
                if n.sharing_mask == mask and n.creation_reason.startswith("lca") and anchor.node_id in n.children
            ]
            if self.topology == "dag" and existing_same:
                ln = existing_same[0]
                ln.evidence_ids.update(anchor.evidence_ids)
                ln.evidence_ids.update(new_eids_set)
                ln.children.add(anchor.node_id)
                anchor.parents.add(ln.node_id)
                ln.version += 1
                self._refit_node(ln, prior_ancestor_ids=())
                return ln

            bid_lca = self.aggregator.register_expert(bt)
            self._node_counter += 1
            lca_id = f"u{bid_lca}_lca_{len(mask)}g"
            lca_eids = set(anchor.evidence_ids) | new_eids_set
            ln = ALDDNode(
                node_id=lca_id,
                birth_id=bid_lca,
                birth_time=bt,
                scope_id=f"LCA({anchor.scope_id},{new_scope_id})",
                abstraction=SemanticAbstraction(mask, self.group_dims),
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
                    for g in range(self.n_groups)
                },
                creation_reason=f"lca_strip({sorted(stripped_for_anchor)})",
            )
            self.nodes[lca_id] = ln
            self.birth_to_node[bid_lca] = lca_id
            for pid in lca_parents:
                self.nodes[pid].children.add(lca_id)
            if self.topology == "tree":
                for old_p in list(anchor.parents):
                    self.nodes[old_p].children.discard(anchor.node_id)
                anchor.parents = {lca_id}
            else:
                anchor.parents.add(lca_id)
                for pid in list(anchor.parents):
                    if pid != lca_id and self.nodes[pid].sharing_mask < mask:
                        self.nodes[pid].children.discard(anchor.node_id)
                        anchor.parents.discard(pid)
            self._refit_node(ln, prior_ancestor_ids=())
            self.struct_ops += 1
            return ln

        lca_node = _ensure_lca(src, lca_mask, frozenset(stripped_groups))

        child_parents: Set[str] = {lca_node.node_id}
        if self.topology == "dag" and secondary_parents:
            # Strict secondary-mask guard: every secondary mask MUST be a subset of its anchor's mask!
            for sec_id, sec_mask in secondary_parents:
                if sec_id not in self.nodes:
                    raise KeyError(f"Unknown secondary parent anchor={sec_id!r}")
                sec_anchor = self.nodes[sec_id]
                if not (frozenset(sec_mask) <= sec_anchor.sharing_mask):
                    raise ValueError(
                        f"Invalid DAG secondary docking: sec_mask {sorted(sec_mask)} is not a subset of "
                        f"anchor {sec_id!r} mask {sorted(sec_anchor.sharing_mask)}"
                    )
            covered = set(lca_mask)
            for sec_id, sec_mask in secondary_parents:
                comp = frozenset(set(sec_mask) - covered)
                if not comp:
                    continue
                sec_anchor = self.nodes[sec_id]
                sec_lca = _ensure_lca(sec_anchor, comp, frozenset(sec_anchor.sharing_mask - comp))
                child_parents.add(sec_lca.node_id)
                covered.update(comp)
            if len(child_parents) > 1 and "u0_root" in child_parents:
                child_parents.discard("u0_root")

        # Spawn specialized sibling child under parent(s) with full mask (free on uncovered dims)
        child_mask = frozenset(range(self.n_groups))
        primary_pid = lca_node.node_id if lca_node.node_id in child_parents else next(iter(child_parents))
        child_node = self.add_specialized_node(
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
                    self.nodes[pid].children.add(child_node.node_id)
            self._refit_node(child_node, prior_ancestor_ids=child_node.parents, shared_extra_var=shared_extra_var)
        return lca_node, child_node

    def node_linear_predictive(self, node_id: str, x: np.ndarray, obs_sigma2: float = 1.0) -> Tuple[float, float]:
        """Exact Gaussian predictive mean and variance for node u at feature vector x."""
        node = self.nodes[node_id]
        assert node.posterior_mu is not None and node.posterior_cov is not None
        x_arr = np.asarray(x, dtype=np.float64)
        mean = float(x_arr @ node.posterior_mu)
        var = float(obs_sigma2 + x_arr @ node.posterior_cov @ x_arr)
        return mean, var

    def node_prob_predictive(self, node_id: str, x: np.ndarray, probit_scale: float = 1.0) -> float:
        """Calibrated probit-approximated Bernoulli predictive probability P(Y=1|x, R=0, u)."""
        mean, var = self.node_linear_predictive(node_id, x, obs_sigma2=probit_scale**2)
        z = mean / math.sqrt(max(1e-12, var))
        # Exact probit Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))
        p = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        return min(1.0 - 1e-9, max(1e-9, p))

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
        nids = (
            list(awake_node_ids)
            if awake_node_ids is not None
            else [nid for nid, n in self.nodes.items() if t >= n.birth_time]
        )
        awake_preds: Dict[int, float] = {}
        for nid in nids:
            n = self.nodes[nid]
            self.struct_ops += 1
            if mode == "prob":
                awake_preds[n.birth_id] = self.node_prob_predictive(nid, x)
            else:
                awake_preds[n.birth_id] = self.node_linear_predictive(nid, x, obs_sigma2=obs_sigma2)[0]
        p_t, weights = self.aggregator.predict(awake_preds, t)
        return p_t, weights, awake_preds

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
        """Strictly causal predict-before-label, then update aggregator and ledger."""
        p_t, _, awake_preds = self.predict_awake_mixture(
            rec.x, t, awake_node_ids=awake_node_ids, mode=mode, obs_sigma2=obs_sigma2
        )
        self.ledger.add(rec)
        if rec.r == 0:
            p_t, weights = self.aggregator.update(awake_preds, rec.y, t, loss_fn=loss_fn, eta=eta)
        else:
            # R=1 certified refuted row: zero update to main conditional predictor, advance causal clock!
            weights = self.aggregator.awake_normalized_weights(awake_preds.keys(), t)
            self.aggregator.step_abstain_all(t)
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
        self.auth_store = auth_store
        self.aggregator = BirthTimeSpecialistAggregator(
            rho_root=rho_root, root_birth_time=0, role_budgets=role_budgets
        )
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

    def _refit_flat_entry(self, bid: int) -> None:
        e = self.entries[bid]
        self.c_fit += 1
        if bid == 0:
            e["mu"] = np.zeros(self.total_dim, dtype=np.float64)
            e["cov"] = (1.0 / self.tau_0) * np.eye(self.total_dim, dtype=np.float64)
            return
        if e["is_lca"]:
            mu, cov, _, _ = fit_shared_private_lca_posterior(
                self.ledger, e["evidence_ids"], e["sharing_mask"], self.group_dims, self.tau_0
            )
            e["mu"] = mu
            e["cov"] = cov
            return
        parent_specs = []
        for pid in sorted(e["parent_node_ids"]):
            if pid == "u0_root" or pid not in self.node_id_to_bid:
                continue
            pe = self.entries[self.node_id_to_bid[pid]]
            parent_specs.append((pe["evidence_ids"], pe["sharing_mask"]))
        mu, cov, _, _, _ = fit_full_joint_node_posterior(
            self.ledger,
            e["evidence_ids"],
            e["sharing_mask"],
            parent_specs,
            self.group_dims,
            self.tau_0,
            shared_extra_var=float(e["shared_extra_var"]),
        )
        e["mu"] = mu
        e["cov"] = cov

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
        bid = self.node_id_to_bid[node_id]
        e = self.entries[bid]
        e["evidence_ids"].update(new_evidence_ids)
        if shared_extra_var is not None:
            e["shared_extra_var"] = float(shared_extra_var)
        self.c_graph += 1
        self._refit_flat_entry(bid)

    def on_reparent(
        self,
        node_id: str,
        new_parent_node_ids: Iterable[str],
        *,
        refit: bool = False,
    ) -> None:
        bid = self.node_id_to_bid[node_id]
        self.entries[bid]["parent_node_ids"] = set(new_parent_node_ids)
        self.c_graph += len(self.entries)
        if refit:
            self._refit_flat_entry(bid)

    def node_linear_predictive(
        self, node_id: str, x: np.ndarray, obs_sigma2: float = 1.0
    ) -> Tuple[float, float]:
        bid = self.node_id_to_bid[node_id]
        e = self.entries[bid]
        self.c_pred += 1
        self.flat_ops += 1
        x_arr = np.asarray(x, dtype=np.float64)
        mean = float(x_arr @ e["mu"])
        var = max(1e-6, float(obs_sigma2 + x_arr @ e["cov"] @ x_arr))
        return mean, var

    def node_prob_predictive(
        self, node_id: str, x: np.ndarray, probit_scale: float = 1.0
    ) -> float:
        mean, var = self.node_linear_predictive(node_id, x, obs_sigma2=probit_scale**2)
        z = mean / math.sqrt(max(1e-12, var))
        p = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        return min(1.0 - 1e-9, max(1e-9, p))

    def sync_entry_from_node(self, node: ALDDNode) -> None:
        """Backward-compatible event sync (delegates to independent replay from ledger!)."""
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
            )
        else:
            e = self.entries[node.birth_id]
            e["parent_node_ids"] = set(node.parents)
            e["evidence_ids"] = set(node.evidence_ids)
            e["cert_ids"] = set(node.cert_ids)
            self._refit_flat_entry(node.birth_id)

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
        bids = (
            list(awake_birth_ids)
            if awake_birth_ids is not None
            else [bid for bid, e in self.entries.items() if t >= e["birth_time"]]
        )
        awake_preds: Dict[int, float] = {}
        x_arr = np.asarray(x, dtype=np.float64)
        for bid in bids:
            self.c_pred += 1
            self.flat_ops += 1
            e = self.entries[bid]
            mean = float(x_arr @ e["mu"])
            if mode == "prob":
                var = float(1.0 + x_arr @ e["cov"] @ x_arr)
                z = mean / math.sqrt(max(1e-12, var))
                p = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
                awake_preds[bid] = min(1.0 - 1e-9, max(1e-9, p))
            else:
                awake_preds[bid] = mean
        if r == 0:
            return self.aggregator.update(awake_preds, y, t, loss_fn=loss_fn, eta=eta)
        p_t, w = self.aggregator.predict(awake_preds, t)
        self.aggregator.step_abstain_all(t)
        return p_t, w
