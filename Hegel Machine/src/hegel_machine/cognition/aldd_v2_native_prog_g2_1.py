"""Gate 2 G2-1: Isolated Native `internal prog` Continual + Reset Dual-Mode Qualification Engine.

STRICT ISOLATION & PRE-REGISTRATION COMPLIANCE:
  - Imports frozen Paper-1 `certified_task_families.py`, `dir_a_continual_policy.py`, and
    `dpdt_v2_native_prog_stage3.py` strictly READ-ONLY (ZERO modifications to Paper-1 files!).
  - Implements ALL 11 matched equal-information arms locked in `g2_1_preregistration_manifest.json`:
      1. ALDD_DAG_LCAComputeOnly                (prospective primary candidate)
      2. ALDD_DAG                               (allocation ablation: LCAs compete as predictors)
      3. K7c_FlatCompositionalIntentBank        (killer control #1: flat factor-projection bank)
      4. K7d_MultiHeadSameIntentFlatBank        (killer control #2: flat same-intent multi-head bank)
      5. M10_Dynamic_Global                     (dynamic global all-or-nothing task memory)
      6. PositiveIntentBank                     (pure symbolic intent + intersection memory)
      7. K7b_FlatConceptIndexedModelBank        (exact-intent flat memory)
      8. Frozen_SignedPrior_plus_C0             (Paper-1 historical strongest soft+C0 baseline)
      9. K2_IndependentFlatReplay_LCAComputeOnly (exact independent representation replay)
     10. NoLearn_C0_RandomOrder                 (C0 + shared random permutation)
     11. NoLearn_C0_OriginalOrder               (C0 + raw catalog order shortcut diagnostic)
  - Shared conditional Bernoulli-Laplace logistic head trained STRICTLY on paid `{R=0 & queried=1}`
    observations with Newton-IRLS MAP + MacKay probit-logistic predictive integration + exact outer
    `BirthTimeSpecialistAggregator` (Bernoulli log-loss).
  - Hard guard against premature confirmation unsealing: seeds in `6000..6031` raise
    `PermissionError` unless `allow_confirmation_seeds=True` is explicitly passed after triple audit!
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
import time
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats as scipy_stats

from .aldd_v2_kernel import (
    BirthTimeSpecialistAggregator,
    EvidenceLedger,
    EvidenceRecord,
    bernoulli_log_loss,
)
from .aldd_v2_native_prog import (
    ALL_PROG_GROUPS,
    PROG_STAT_GROUP_DIMS,
    NativeProgC0AuthorityAdapter,
    ProgSemanticProjection,
    make_immutable_scope_id,
    prog_grouped_statistical_features,
)
from .certified_task_families import (
    PROG_ACTIONS,
    PROG_BY_ID,
    CertifiedAction,
    CertifiedGateResult,
    ProgContractBatch,
    ProgTheoryState,
    ProgWorld,
    prog_evaluate_gate,
    prog_extract_public_context,
    prog_is_eligible,
)
from .dir_a_continual_policy import (
    FamilyAdapter,
    NormalizedContinualPolicy,
    Step1LoggedTransition,
    _proof_kind_vec,
    collect_step1_offline_archive,
    verify_step1_archive_contract,
)
from .dpdt_v2_native_prog_stage3 import (
    ALL_STAGE3_REGIMES,
    generate_stage3_native_prog_stream,
)


G2_1_ALL_REGIMES: Tuple[str, ...] = ALL_STAGE3_REGIMES
G2_1_PRIMARY_MACRO_REGIMES: Tuple[str, ...] = (
    "T1_NativeRelated",
    "T2_NativeContractPerturb",
    "T4_NativeCompOOD",
    "T5_NativeTightBudget",
    "T6_NativeLiveDrift",
)
G2_1_SEALED_CONFIRM_RANGE: Tuple[int, int] = (6000, 6031)

G2_1_TIMED_ARMS: Tuple[str, ...] = (
    "ALDD_DAG_LCAComputeOnly",
    "ALDD_DAG",
    "K7c_FlatCompositionalIntentBank",
    "K7d_MultiHeadSameIntentFlatBank",
    "M10_Dynamic_Global",
    "PositiveIntentBank",
    "K7b_FlatConceptIndexedModelBank",
    "Frozen_SignedPrior_plus_C0",
    "NoLearn_C0_RandomOrder",
    "NoLearn_C0_OriginalOrder",
)

G2_1_PRIMARY_COMPARATORS: Tuple[str, ...] = (
    "K7c_FlatCompositionalIntentBank",
    "K7d_MultiHeadSameIntentFlatBank",
    "M10_Dynamic_Global",
    "PositiveIntentBank",
)

# Precomputed group coordinate slices for the 65-dim grouped statistical feature vector
def _group_slices(group_dims: Sequence[int] = PROG_STAT_GROUP_DIMS) -> Tuple[slice, ...]:
    out: List[slice] = []
    pos = 0
    for gd in group_dims:
        out.append(slice(pos, pos + int(gd)))
        pos += int(gd)
    return tuple(out)


PROG_STAT_SLICES: Tuple[slice, ...] = _group_slices(PROG_STAT_GROUP_DIMS)
PROG_STAT_DIM: int = sum(PROG_STAT_GROUP_DIMS)


# ===========================================================================
# 1. Shared Conditional Bernoulli-Laplace Logistic Head (Newton-IRLS + MacKay)
# ===========================================================================

def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _sigmoid_scalar(z: float) -> float:
    zc = max(-35.0, min(35.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


@dataclass
class BernoulliLaplacePosterior:
    theta_map: np.ndarray       # shape (d,)
    cov_laplace: np.ndarray     # shape (d, d)
    log_marg_lik: float         # Laplace approx log p(D | M) with exact prior norm const
    n_obs: int
    n_pos: int
    dep_digest: str = ""


def fit_bernoulli_laplace_posterior(
    X: np.ndarray,
    y: np.ndarray,
    *,
    prior_mu: Optional[np.ndarray] = None,
    prior_prec_diag: Optional[np.ndarray] = None,
    tau_0: float = 1.0,
    max_iter: int = 25,
    grad_tol: float = 1e-8,
) -> BernoulliLaplacePosterior:
    """L2/Gaussian-prior Newton-IRLS MAP + Laplace covariance & marginal log-likelihood.

    Operates strictly on paid `R=0 & queried=1` binary observations `y in {0, 1}`.
    """
    d = PROG_STAT_DIM if X.size == 0 else int(X.shape[1])
    mu0 = np.zeros(d, dtype=np.float64) if prior_mu is None else np.asarray(prior_mu, dtype=np.float64)
    lam_diag = (
        np.full(d, float(tau_0), dtype=np.float64)
        if prior_prec_diag is None
        else np.maximum(1e-6, np.asarray(prior_prec_diag, dtype=np.float64))
    )
    if X.size == 0 or len(y) == 0:
        cov = np.diag(1.0 / lam_diag)
        return BernoulliLaplacePosterior(mu0.copy(), cov, 0.0, 0, 0)

    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    theta = mu0.copy()

    def _neg_log_joint(th: np.ndarray) -> float:
        z = X64 @ th
        # Numerically stable softplus(z) - y*z
        ll = float(np.sum(np.logaddexp(0.0, z) - y64 * z))
        diff = th - mu0
        reg = 0.5 * float(np.sum(lam_diag * diff * diff))
        return ll + reg

    cur_obj = _neg_log_joint(theta)
    for _ in range(max_iter):
        z = X64 @ theta
        p = _sigmoid_arr(z)
        w = np.maximum(1e-9, p * (1.0 - p))
        grad = X64.T @ (p - y64) + lam_diag * (theta - mu0)
        if float(np.max(np.abs(grad))) <= grad_tol:
            break
        H = (X64 * w[:, None]).T @ X64 + np.diag(lam_diag)
        H = 0.5 * (H + H.T)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-6 * np.eye(d), grad, rcond=None)[0]
        # Backtracking Armijo line search
        alpha = 1.0
        g_dot_s = float(grad @ step)
        if g_dot_s <= 0.0:
            break
        accepted = False
        for _ls in range(12):
            cand = theta - alpha * step
            cand_obj = _neg_log_joint(cand)
            if math.isfinite(cand_obj) and cand_obj <= cur_obj - 1e-4 * alpha * g_dot_s:
                theta = cand
                cur_obj = cand_obj
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    z = X64 @ theta
    p = _sigmoid_arr(z)
    w = np.maximum(1e-9, p * (1.0 - p))
    H = (X64 * w[:, None]).T @ X64 + np.diag(lam_diag)
    H = 0.5 * (H + H.T)
    cov = np.linalg.solve(H, np.eye(d, dtype=np.float64))
    cov = 0.5 * (cov + cov.T)

    # Exact Laplace marginal log-likelihood with prior normalization constant!
    sign_h, logdet_h = np.linalg.slogdet(H)
    logdet_lam = float(np.sum(np.log(lam_diag)))
    if sign_h <= 0.0 or not math.isfinite(logdet_h):
        log_marg = -cur_obj
    else:
        log_marg = float(-cur_obj + 0.5 * (logdet_lam - logdet_h))

    return BernoulliLaplacePosterior(
        theta_map=theta,
        cov_laplace=cov,
        log_marg_lik=log_marg,
        n_obs=int(len(y64)),
        n_pos=int(np.sum(y64 > 0.5)),
    )


def bernoulli_laplace_predict_batch(
    post: BernoulliLaplacePosterior,
    X_cand: np.ndarray,
) -> np.ndarray:
    """Deterministic MacKay probit-logistic posterior predictive P(Y=1 | x, R=0, u)."""
    if X_cand.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    mu = X_cand @ post.theta_map
    SX = X_cand @ post.cov_laplace
    var = np.maximum(0.0, np.sum(SX * X_cand, axis=1))
    kappa = 1.0 / np.sqrt(1.0 + (math.pi / 8.0) * var)
    probs = _sigmoid_arr(mu * kappa)
    return np.clip(probs, 1e-9, 1.0 - 1e-9)


def _ledger_xy_for_ids(ledger: EvidenceLedger, eids: Iterable[str]) -> Tuple[np.ndarray, np.ndarray]:
    recs = ledger.deduplicated_unrefuted(eids)
    if not recs:
        return np.zeros((0, PROG_STAT_DIM), dtype=np.float64), np.zeros(0, dtype=np.float64)
    X = np.vstack([r.x for r in recs])
    y = np.asarray([float(r.y) for r in recs], dtype=np.float64)
    return X, y


def _cavity_prior_from_evidence_sets(
    ledger: EvidenceLedger,
    own_eids: FrozenSet[str],
    parent_specs: Sequence[Tuple[FrozenSet[str], FrozenSet[int]]],
    target_mask: FrozenSet[int],
    *,
    tau_0: float = 1.0,
    shared_extra_var: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact deduplicated cavity prior `(mu_0, lam_0)` from non-root parents.

    For each group `g in target_mask` covered by one or more parents, collects deduplicated
    cavity evidence `E_cav(g) = (union_{p: g in mask(p)} E_p) - E_own`. Because `E_cav(g)` is
    strictly disjoint from `E_own`, zero evidence records are ever double-counted while the
    child node retains 100% of `E_own` across BOTH shared and private coordinates!
    """
    mu0 = np.zeros(PROG_STAT_DIM, dtype=np.float64)
    lam0 = np.full(PROG_STAT_DIM, float(tau_0), dtype=np.float64)
    if not parent_specs or not target_mask:
        return mu0, lam0

    cav_blocks: Dict[FrozenSet[str], Set[int]] = {}
    for g in sorted(target_mask):
        covering: Set[str] = set()
        for peids, pmask in parent_specs:
            if g in pmask:
                covering.update(peids)
        cav = frozenset(covering - own_eids)
        if cav:
            cav_blocks.setdefault(cav, set()).add(g)

    if not cav_blocks:
        return mu0, lam0

    prec_acc = np.zeros(PROG_STAT_DIM, dtype=np.float64)
    rhs_acc = np.zeros(PROG_STAT_DIM, dtype=np.float64)
    covered = np.zeros(PROG_STAT_DIM, dtype=bool)
    for cav_eids in sorted(cav_blocks.keys(), key=lambda s: tuple(sorted(s))):
        gset = cav_blocks[cav_eids]
        X_c, y_c = _ledger_xy_for_ids(ledger, cav_eids)
        if len(y_c) == 0:
            continue
        cpost = fit_bernoulli_laplace_posterior(X_c, y_c, tau_0=tau_0)
        pvar = np.maximum(1e-6, np.diag(cpost.cov_laplace)) + float(shared_extra_var)
        pprec = 1.0 / pvar
        for g in sorted(gset):
            sl = PROG_STAT_SLICES[g]
            prec_acc[sl] += pprec[sl]
            rhs_acc[sl] += pprec[sl] * cpost.theta_map[sl]
            covered[sl] = True

    if np.any(covered):
        lam0[covered] = np.maximum(float(tau_0), prec_acc[covered])
        mu0[covered] = rhs_acc[covered] / lam0[covered]
    return mu0, lam0


def _laplace_group_strip_bf(
    ledger: EvidenceLedger,
    anchor_eids: FrozenSet[str],
    new_eids: FrozenSet[str],
    anchor_mask: FrozenSet[int],
    *,
    tau_0: float = 1.0,
    gamma_strip: float = 1.0,
) -> FrozenSet[int]:
    """Select semantic groups to strip via Laplace marginal likelihood BF (shared vs private)."""
    if not anchor_eids or not new_eids:
        return frozenset()
    X_a, y_a = _ledger_xy_for_ids(ledger, anchor_eids)
    X_b, y_b = _ledger_xy_for_ids(ledger, new_eids - anchor_eids)
    if len(y_a) < 2 or len(y_b) < 2:
        return frozenset()

    own_b = frozenset(new_eids - anchor_eids)
    # Compare full shared cavity prior from anchor vs stripping each group g individually
    mu_full, lam_full = _cavity_prior_from_evidence_sets(
        ledger, own_b, [(anchor_eids, anchor_mask)], ALL_PROG_GROUPS, tau_0=tau_0
    )
    base_fit = fit_bernoulli_laplace_posterior(X_b, y_b, prior_mu=mu_full, prior_prec_diag=lam_full, tau_0=tau_0)

    stripped: Set[int] = set()
    for g in sorted(anchor_mask):
        cand_mask = anchor_mask - {g}
        mu_g, lam_g = _cavity_prior_from_evidence_sets(
            ledger, own_b, [(anchor_eids, cand_mask)], ALL_PROG_GROUPS, tau_0=tau_0
        )
        fit_g = fit_bernoulli_laplace_posterior(X_b, y_b, prior_mu=mu_g, prior_prec_diag=lam_g, tau_0=tau_0)
        log_bf = fit_g.log_marg_lik - base_fit.log_marg_lik
        if log_bf > gamma_strip:
            stripped.add(g)
    return frozenset(stripped)


# ===========================================================================
# 2. Structural Event Tape & Native ALDD Bernoulli-Laplace DAG + Exact K2
# ===========================================================================

@dataclass(frozen=True)
class NativeDAGNode:
    node_id: str
    birth_id: Optional[int]   # None for LCAComputeOnly internal knowledge nodes!
    is_lca: bool
    sharing_mask: FrozenSet[int]
    semantic_key: Any
    parent_ids: FrozenSet[str]
    evidence_ids: FrozenSet[str]


def _dep_digest(
    eids: FrozenSet[str],
    mask: FrozenSet[int],
    parent_specs: Sequence[Tuple[str, FrozenSet[str], FrozenSet[int]]],
) -> str:
    h = hashlib.sha256()
    h.update(str(sorted(eids)).encode("utf-8"))
    h.update(b"|")
    h.update(str(sorted(mask)).encode("utf-8"))
    for pid, peids, pmask in sorted(parent_specs):
        h.update(f"|{pid}:{sorted(peids)}:{sorted(pmask)}".encode("utf-8"))
    return h.hexdigest()[:24]


class NativeBernoulliALDDLearner:
    """Native `internal prog` conditional Bernoulli-Laplace ALDD (`LCAComputeOnly` or full `DAG`).

    Strictly enforces:
      - `local_adjacent_evidence` with dependency-digest `H_u` freshness across ALL direct children;
      - Exact outer `BirthTimeSpecialistAggregator` (`bernoulli_log_loss`) over awake predictor slots;
      - Clean event tape emission so `NativeK2IndependentFlatReplay` independently reconstructs
        every posterior & every candidate prediction to `<= 1e-10` without sharing parameter objects!
    """

    def __init__(
        self,
        *,
        lca_compute_only: bool = True,
        selective_strip: bool = True,
        rho_root: float = 0.25,
        tau_0: float = 1.0,
        gamma_strip: float = 1.0,
        record_events: bool = False,
    ) -> None:
        self.lca_compute_only = bool(lca_compute_only)
        self.selective_strip = bool(selective_strip)
        self.rho_root = float(rho_root)
        self.tau_0 = float(tau_0)
        self.gamma_strip = float(gamma_strip)
        self.record_events = bool(record_events)

        self.ledger = EvidenceLedger()
        self.aggregator = BirthTimeSpecialistAggregator(rho_root=self.rho_root, root_birth_time=0)
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.posteriors: Dict[str, BernoulliLaplacePosterior] = {}
        self.birth_to_node: Dict[int, str] = {}
        self.sem_to_leaf: Dict[Any, str] = {}
        self.lca_key_to_node: Dict[Tuple[FrozenSet[int], Any], str] = {}
        self._node_seq: int = 0
        self._observed_eids: Set[str] = set()
        self.events: List[Dict[str, Any]] = []
        self.stale_refits: int = 0
        self.fit_count: int = 0
        self.struct_ops: int = 0
        self.reuse_hits: int = 0

        # Create Root node (birth_id = 0)
        self.nodes["u0_root"] = {
            "node_id": "u0_root",
            "birth_id": 0,
            "is_lca": False,
            "sharing_mask": frozenset(),
            "semantic_key": ("ROOT",),
            "parent_ids": set(),
            "children_ids": set(),
            "evidence_ids": set(),
        }
        self.birth_to_node[0] = "u0_root"
        self._refit_node("u0_root")
        if self.record_events:
            self.events.append({"kind": "init_root", "node_id": "u0_root", "birth_id": 0})

    def _current_dep_digest(self, nid: str) -> str:
        nd = self.nodes[nid]
        pspecs = [
            (pid, frozenset(self.nodes[pid]["evidence_ids"]), frozenset(self.nodes[pid]["sharing_mask"]))
            for pid in nd["parent_ids"]
            if pid != "u0_root"
        ]
        return _dep_digest(frozenset(nd["evidence_ids"]), frozenset(nd["sharing_mask"]), pspecs)

    def _refit_node(self, nid: str) -> None:
        nd = self.nodes[nid]
        pids = sorted(pid for pid in nd["parent_ids"] if pid != "u0_root")
        parent_specs: List[Tuple[FrozenSet[str], FrozenSet[int]]] = [
            (frozenset(self.nodes[pid]["evidence_ids"]), frozenset(self.nodes[pid]["sharing_mask"]))
            for pid in pids
        ]
        own_eids = frozenset(nd["evidence_ids"])
        mu0, lam0 = _cavity_prior_from_evidence_sets(
            self.ledger,
            own_eids,
            parent_specs,
            frozenset(nd["sharing_mask"]) if nd["is_lca"] else ALL_PROG_GROUPS,
            tau_0=self.tau_0,
        )
        X, y = _ledger_xy_for_ids(self.ledger, own_eids)
        post = fit_bernoulli_laplace_posterior(X, y, prior_mu=mu0, prior_prec_diag=lam0, tau_0=self.tau_0)
        post.dep_digest = self._current_dep_digest(nid)
        self.posteriors[nid] = post
        self.fit_count += 1

    def _refresh_children(self, nid: str) -> None:
        for cid in sorted(self.nodes[nid]["children_ids"]):
            self._refit_node(cid)

    def _ensure_fresh(self, nid: str) -> BernoulliLaplacePosterior:
        if self.posteriors[nid].dep_digest != self._current_dep_digest(nid):
            self.stale_refits += 1
            self._refit_node(nid)
        return self.posteriors[nid]

    def _awake_predictor_nodes(self, t: int) -> List[Tuple[int, str]]:
        out: List[Tuple[int, str]] = []
        for bid in sorted(self.birth_to_node.keys()):
            if t >= self.aggregator.birth_time[bid]:
                out.append((bid, self.birth_to_node[bid]))
        return out

    def predict_candidates(self, X_cand: np.ndarray) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, float]]:
        t = self.aggregator.current_step
        awake = self._awake_predictor_nodes(t)
        awake_ids = [bid for bid, _ in awake]
        weights = self.aggregator.awake_normalized_weights(awake_ids, t)
        per_exp: Dict[int, np.ndarray] = {}
        mix = np.zeros(X_cand.shape[0], dtype=np.float64)
        for bid, nid in awake:
            post = self._ensure_fresh(nid)
            probs = bernoulli_laplace_predict_batch(post, X_cand)
            per_exp[bid] = probs
            mix += weights[bid] * probs
        mix = np.clip(mix, 1e-9, 1.0 - 1e-9)
        return mix, per_exp, weights

    def observe_queried(
        self,
        rec: EvidenceRecord,
        per_exp_prob: Dict[int, float],
        *,
        is_offline: bool = False,
    ) -> float:
        """Strictly causal paid R=0 observation: update online aggregator & Root evidence."""
        assert rec.r == 0, "Only R=0 queried candidates may enter the main Bernoulli likelihood!"
        if rec.evidence_id in self._observed_eids:
            return 0.0
        self.ledger.add(rec)
        self._observed_eids.add(rec.evidence_id)
        t = self.aggregator.current_step
        p_mix = 0.5
        if not is_offline:
            p_mix, _ = self.aggregator.update(per_exp_prob, float(rec.y), t, loss_fn=bernoulli_log_loss, eta=1.0)
            if self.record_events:
                self.events.append({
                    "kind": "observe_online",
                    "evidence_id": rec.evidence_id,
                    "t": t,
                    "y": float(rec.y),
                    "awake_bids": sorted(per_exp_prob.keys()),
                })
        else:
            if self.record_events:
                self.events.append({"kind": "observe_offline", "evidence_id": rec.evidence_id})

        self.nodes["u0_root"]["evidence_ids"].add(rec.evidence_id)
        self._refit_node("u0_root")
        return p_mix

    def observe_offline_batch(self, recs: Sequence[EvidenceRecord]) -> None:
        """Batch-ingest frozen offline R=0 records and fit Root ONCE (bit-exact with sequential ingestion)."""
        added: List[str] = []
        for rec in recs:
            assert rec.r == 0, "Only R=0 queried candidates may enter the main Bernoulli likelihood!"
            if rec.evidence_id in self._observed_eids:
                continue
            self.ledger.add(rec)
            self._observed_eids.add(rec.evidence_id)
            self.nodes["u0_root"]["evidence_ids"].add(rec.evidence_id)
            added.append(rec.evidence_id)
        if added:
            self._refit_node("u0_root")
            if self.record_events:
                self.events.append({"kind": "observe_offline_batch", "eids": added})

    def consolidate_step_knowledge(
        self,
        step_eids: Sequence[str],
        pos_action: Optional[CertifiedAction],
        *,
        is_offline: bool = False,
    ) -> None:
        """After a step completes (with paid evidence ONLY), perform LIFT / DOCK / DESCEND."""
        valid_eids = frozenset(e for e in step_eids if e in self._observed_eids)
        if not valid_eids or pos_action is None:
            return

        full_proj = ProgSemanticProjection(frozenset({0, 1, 2, 3, 4}))
        sem_key = full_proj.phi_static(pos_action)
        bt = self.aggregator.current_step

        # Case 1: Exact semantic branch revisit -> attach paid evidence & refresh!
        if sem_key in self.sem_to_leaf:
            nid = self.sem_to_leaf[sem_key]
            self.nodes[nid]["evidence_ids"].update(valid_eids)
            self._refit_node(nid)
            for pid in sorted(self.nodes[nid]["parent_ids"]):
                if pid != "u0_root" and self.nodes[pid]["is_lca"]:
                    self.nodes[pid]["evidence_ids"].update(valid_eids)
                    if self.nodes[pid]["birth_id"] is not None:
                        self._refit_node(pid)
                    self._refresh_children(pid)
            self.reuse_hits += 1
            if self.record_events:
                self.events.append({"kind": "attach_leaf_revisit", "node_id": nid, "eids": sorted(valid_eids)})
            return

        # Case 2: Novel semantic signature -> select anchor leaf (highest static overlap, or best online weight)
        anchor_nid: Optional[str] = None
        best_overlap = -1
        sem_dict = dict(sem_key)
        for existing_key, existing_nid in self.sem_to_leaf.items():
            ex_dict = dict(existing_key)
            ov = sum(1 for g in (0, 1, 2, 3, 4) if sem_dict.get(g) == ex_dict.get(g))
            if ov > best_overlap:
                best_overlap = ov
                anchor_nid = existing_nid

        parent_ids: Set[str] = {"u0_root"}
        created_lca_info: List[Dict[str, Any]] = []

        if anchor_nid is not None and best_overlap >= 2:
            if self.selective_strip:
                # Combine semantic mismatch groups + statistical Laplace BF stripped groups!
                ex_dict = dict(self.nodes[anchor_nid]["semantic_key"])
                sem_diff = frozenset(g for g in (0, 1, 2, 3, 4) if sem_dict.get(g) != ex_dict.get(g))
                bf_strip = _laplace_group_strip_bf(
                    self.ledger,
                    frozenset(self.nodes[anchor_nid]["evidence_ids"]),
                    valid_eids,
                    frozenset({0, 1, 2, 3, 4}) - sem_diff,
                    tau_0=self.tau_0,
                    gamma_strip=self.gamma_strip,
                )
                lca_mask = frozenset({0, 1, 2, 3, 4}) - sem_diff - bf_strip
            else:
                # M10_Dynamic_Global: no selective stripping (all-or-nothing)
                lca_mask = frozenset()

            if len(lca_mask) >= 2:
                lca_sem = tuple((g, sem_dict[g]) for g in sorted(lca_mask))
                lca_lookup = (lca_mask, lca_sem)
                if lca_lookup in self.lca_key_to_node:
                    lca_nid = self.lca_key_to_node[lca_lookup]
                    self.nodes[lca_nid]["evidence_ids"].update(self.nodes[anchor_nid]["evidence_ids"])
                    self.nodes[lca_nid]["evidence_ids"].update(valid_eids)
                    self.nodes[lca_nid]["children_ids"].add(anchor_nid)
                    self.nodes[anchor_nid]["parent_ids"].add(lca_nid)
                    if self.nodes[lca_nid]["birth_id"] is not None:
                        self._refit_node(lca_nid)
                    self._refresh_children(lca_nid)
                    created_lca_info.append({
                        "action": "reuse_lca",
                        "lca_id": lca_nid,
                        "anchor_id": anchor_nid,
                        "eids": sorted(self.nodes[lca_nid]["evidence_ids"]),
                    })
                else:
                    self._node_seq += 1
                    lca_nid = f"u_lca_{self._node_seq}"
                    lca_bid: Optional[int] = None
                    if not self.lca_compute_only:
                        lca_bid = self.aggregator.register_expert(bt)
                        self.birth_to_node[lca_bid] = lca_nid
                    lca_eids = set(self.nodes[anchor_nid]["evidence_ids"]) | set(valid_eids)
                    self.nodes[lca_nid] = {
                        "node_id": lca_nid,
                        "birth_id": lca_bid,
                        "is_lca": True,
                        "sharing_mask": lca_mask,
                        "semantic_key": lca_sem,
                        "parent_ids": {"u0_root"},
                        "children_ids": {anchor_nid},
                        "evidence_ids": lca_eids,
                    }
                    self.lca_key_to_node[lca_lookup] = lca_nid
                    self.nodes[anchor_nid]["parent_ids"].add(lca_nid)
                    if lca_bid is not None:
                        self._refit_node(lca_nid)
                    self._refresh_children(lca_nid)
                    self.struct_ops += 1
                    created_lca_info.append({
                        "action": "new_lca",
                        "lca_id": lca_nid,
                        "birth_id": lca_bid,
                        "birth_time": bt,
                        "mask": sorted(lca_mask),
                        "anchor_id": anchor_nid,
                        "eids": sorted(lca_eids),
                    })
                parent_ids = {lca_nid}

                # Check secondary complementary DAG parent (novel composition: e.g., B supplies P5 & C supplies P2!)
                if self.selective_strip:
                    missing = frozenset({0, 1, 2, 3, 4}) - lca_mask
                    for sec_key, sec_nid in self.sem_to_leaf.items():
                        if sec_nid == anchor_nid:
                            continue
                        sec_d = dict(sec_key)
                        matched_missing = frozenset(g for g in missing if sem_dict.get(g) == sec_d.get(g))
                        if matched_missing:
                            sec_mask = matched_missing | frozenset(g for g in (2, 3) if sem_dict.get(g) == sec_d.get(g))
                            sec_sem = tuple((g, sem_dict[g]) for g in sorted(sec_mask))
                            sec_lookup = (sec_mask, sec_sem)
                            if sec_lookup in self.lca_key_to_node:
                                slca_nid = self.lca_key_to_node[sec_lookup]
                                self.nodes[slca_nid]["evidence_ids"].update(self.nodes[sec_nid]["evidence_ids"])
                                self.nodes[slca_nid]["evidence_ids"].update(valid_eids)
                                self.nodes[slca_nid]["children_ids"].add(sec_nid)
                                self.nodes[sec_nid]["parent_ids"].add(slca_nid)
                                if self.nodes[slca_nid]["birth_id"] is not None:
                                    self._refit_node(slca_nid)
                                self._refresh_children(slca_nid)
                                created_lca_info.append({
                                    "action": "reuse_lca",
                                    "lca_id": slca_nid,
                                    "anchor_id": sec_nid,
                                    "eids": sorted(self.nodes[slca_nid]["evidence_ids"]),
                                })
                            else:
                                self._node_seq += 1
                                slca_nid = f"u_lca_{self._node_seq}"
                                slca_bid: Optional[int] = None
                                if not self.lca_compute_only:
                                    slca_bid = self.aggregator.register_expert(bt)
                                    self.birth_to_node[slca_bid] = slca_nid
                                slca_eids = set(self.nodes[sec_nid]["evidence_ids"]) | set(valid_eids)
                                self.nodes[slca_nid] = {
                                    "node_id": slca_nid,
                                    "birth_id": slca_bid,
                                    "is_lca": True,
                                    "sharing_mask": sec_mask,
                                    "semantic_key": sec_sem,
                                    "parent_ids": {"u0_root"},
                                    "children_ids": {sec_nid},
                                    "evidence_ids": slca_eids,
                                }
                                self.lca_key_to_node[sec_lookup] = slca_nid
                                self.nodes[sec_nid]["parent_ids"].add(slca_nid)
                                if slca_bid is not None:
                                    self._refit_node(slca_nid)
                                self._refresh_children(slca_nid)
                                self.struct_ops += 1
                                created_lca_info.append({
                                    "action": "new_lca",
                                    "lca_id": slca_nid,
                                    "birth_id": slca_bid,
                                    "birth_time": bt,
                                    "mask": sorted(sec_mask),
                                    "anchor_id": sec_nid,
                                    "eids": sorted(slca_eids),
                                })
                            parent_ids.add(slca_nid)
                            break

        # Spawn new specialized leaf node (ALWAYS a predictor expert!)
        self._node_seq += 1
        leaf_nid = f"u_leaf_{self._node_seq}"
        leaf_bid = self.aggregator.register_expert(bt)
        self.nodes[leaf_nid] = {
            "node_id": leaf_nid,
            "birth_id": leaf_bid,
            "is_lca": False,
            "sharing_mask": ALL_PROG_GROUPS,
            "semantic_key": sem_key,
            "parent_ids": set(parent_ids),
            "children_ids": set(),
            "evidence_ids": set(valid_eids),
        }
        for pid in parent_ids:
            self.nodes[pid]["children_ids"].add(leaf_nid)
        self.birth_to_node[leaf_bid] = leaf_nid
        self.sem_to_leaf[sem_key] = leaf_nid
        self._refit_node(leaf_nid)
        self.struct_ops += 1

        if self.record_events:
            self.events.append({
                "kind": "spawn_leaf",
                "lcas": created_lca_info,
                "leaf_id": leaf_nid,
                "birth_id": leaf_bid,
                "birth_time": bt,
                "parent_ids": sorted(parent_ids),
                "eids": sorted(valid_eids),
            })


class NativeK2IndependentFlatReplay:
    """Exact Independent Representation Replay (`K2_IndependentFlatReplay_LCAComputeOnly`).

    Reconstructs ALL posteriors & ALL candidate predictions purely from recorded structural events
    and the shared `EvidenceLedger` — NEVER copies `theta_map`, `cov_laplace`, or predictions from
    `NativeBernoulliALDDLearner`!
    """

    def __init__(self, ledger: EvidenceLedger, *, rho_root: float = 0.25, tau_0: float = 1.0) -> None:
        self.ledger = ledger
        self.tau_0 = float(tau_0)
        self.aggregator = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.posteriors: Dict[str, BernoulliLaplacePosterior] = {}
        self.birth_to_entry: Dict[int, str] = {}
        self.fit_count: int = 0

    def _refit_entry(self, eid_key: str) -> None:
        ent = self.entries[eid_key]
        pids = sorted(pid for pid in ent["parent_ids"] if pid != "u0_root")
        parent_specs: List[Tuple[FrozenSet[str], FrozenSet[int]]] = [
            (frozenset(self.entries[pid]["evidence_ids"]), frozenset(self.entries[pid]["sharing_mask"]))
            for pid in pids
        ]
        own_eids = frozenset(ent["evidence_ids"])
        mu0, lam0 = _cavity_prior_from_evidence_sets(
            self.ledger,
            own_eids,
            parent_specs,
            frozenset(ent["sharing_mask"]) if ent["is_lca"] else ALL_PROG_GROUPS,
            tau_0=self.tau_0,
        )
        X, y = _ledger_xy_for_ids(self.ledger, own_eids)
        self.posteriors[eid_key] = fit_bernoulli_laplace_posterior(X, y, prior_mu=mu0, prior_prec_diag=lam0, tau_0=self.tau_0)
        self.fit_count += 1

    def _refresh_dependents(self, parent_key: str) -> None:
        for k, ent in sorted(self.entries.items()):
            if parent_key in ent["parent_ids"]:
                self._refit_entry(k)

    def apply_event(self, ev: Dict[str, Any], *, per_exp_prob: Optional[Dict[int, float]] = None) -> None:
        kind = ev["kind"]
        if kind == "init_root":
            self.entries["u0_root"] = {
                "birth_id": 0,
                "is_lca": False,
                "sharing_mask": frozenset(),
                "parent_ids": set(),
                "evidence_ids": set(),
            }
            self.birth_to_entry[0] = "u0_root"
            self._refit_entry("u0_root")
        elif kind == "observe_offline":
            self.entries["u0_root"]["evidence_ids"].add(ev["evidence_id"])
            self._refit_entry("u0_root")
        elif kind == "observe_offline_batch":
            self.entries["u0_root"]["evidence_ids"].update(ev["eids"])
            self._refit_entry("u0_root")
        elif kind == "observe_online":
            assert per_exp_prob is not None
            self.aggregator.update(per_exp_prob, float(ev["y"]), int(ev["t"]), loss_fn=bernoulli_log_loss, eta=1.0)
            self.entries["u0_root"]["evidence_ids"].add(ev["evidence_id"])
            self._refit_entry("u0_root")
        elif kind == "attach_leaf_revisit":
            nid = ev["node_id"]
            self.entries[nid]["evidence_ids"].update(ev["eids"])
            self._refit_entry(nid)
            for pid in sorted(self.entries[nid]["parent_ids"]):
                if pid != "u0_root" and self.entries[pid]["is_lca"]:
                    self.entries[pid]["evidence_ids"].update(ev["eids"])
                    if self.entries[pid]["birth_id"] is not None:
                        self._refit_entry(pid)
                    self._refresh_dependents(pid)
        elif kind == "spawn_leaf":
            for linfo in ev["lcas"]:
                if linfo["action"] == "reuse_lca":
                    lid = linfo["lca_id"]
                    self.entries[lid]["evidence_ids"].update(linfo["eids"])
                    self.entries[linfo["anchor_id"]]["parent_ids"].add(lid)
                    if self.entries[lid]["birth_id"] is not None:
                        self._refit_entry(lid)
                    self._refresh_dependents(lid)
                else:
                    lid = linfo["lca_id"]
                    lbid = linfo["birth_id"]
                    if lbid is not None:
                        got = self.aggregator.register_expert(int(linfo["birth_time"]))
                        assert got == lbid
                        self.birth_to_entry[lbid] = lid
                    self.entries[lid] = {
                        "birth_id": lbid,
                        "is_lca": True,
                        "sharing_mask": frozenset(linfo["mask"]),
                        "parent_ids": {"u0_root"},
                        "evidence_ids": set(linfo["eids"]),
                    }
                    self.entries[linfo["anchor_id"]]["parent_ids"].add(lid)
                    if lbid is not None:
                        self._refit_entry(lid)
                    self._refresh_dependents(lid)
            leaf_id = ev["leaf_id"]
            bid = self.aggregator.register_expert(int(ev["birth_time"]))
            assert bid == ev["birth_id"]
            self.entries[leaf_id] = {
                "birth_id": bid,
                "is_lca": False,
                "sharing_mask": ALL_PROG_GROUPS,
                "parent_ids": set(ev["parent_ids"]),
                "evidence_ids": set(ev["eids"]),
            }
            self.birth_to_entry[bid] = leaf_id
            self._refit_entry(leaf_id)

    def predict_candidates(self, X_cand: np.ndarray) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        t = self.aggregator.current_step
        awake = [(bid, self.birth_to_entry[bid]) for bid in sorted(self.birth_to_entry.keys()) if t >= self.aggregator.birth_time[bid]]
        weights = self.aggregator.awake_normalized_weights([b for b, _ in awake], t)
        per_exp: Dict[int, np.ndarray] = {}
        mix = np.zeros(X_cand.shape[0], dtype=np.float64)
        for bid, key in awake:
            probs = bernoulli_laplace_predict_batch(self.posteriors[key], X_cand)
            per_exp[bid] = probs
            mix += weights[bid] * probs
        return np.clip(mix, 1e-9, 1.0 - 1e-9), per_exp


# ===========================================================================
# 3. Matched Flat Killer Controls (K7b, K7c Compositional, K7d MultiHead, PositiveIntentBank)
# ===========================================================================

class FlatBernoulliBankControl:
    """Unified matched conditional Bernoulli-Laplace flat control implementing K7b, K7c, and K7d.

    - `mode="K7b"`: exact static `P1..P5` signature memory (one head per exact signature + Root).
    - `mode="K7c"`: flat compositional factor-projection bank storing heads for exact `P1..P5`,
      `strip P2 (P1+P3+P4+P5)`, `strip P5 (P1+P2+P3+P4)`, and `strip P2+P5 (P1+P3+P4)` WITHOUT
      maintaining any dynamic DAG!
    - `mode="K7d"`: flat exact-signature multi-head bank spawning additional heads under the SAME
      exact `P1..P5` intent when existing same-intent head suffers high log-loss (> 0.65) on a
      new task (isolates multi-head capacity vs dynamic semantic abstraction!).
    """

    def __init__(self, mode: str, *, rho_root: float = 0.25, tau_0: float = 1.0) -> None:
        if mode not in ("K7b", "K7c", "K7d"):
            raise ValueError(f"Unsupported flat bank mode {mode}")
        self.mode = mode
        self.tau_0 = float(tau_0)
        self.ledger = EvidenceLedger()
        self.aggregator = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
        self._observed_eids: Set[str] = set()
        self.heads: Dict[int, Dict[str, Any]] = {}
        self.posteriors: Dict[int, BernoulliLaplacePosterior] = {}
        self.key_to_bids: Dict[Any, List[int]] = {}
        self.fit_count: int = 0
        self.reuse_hits: int = 0

        self.heads[0] = {"key": ("ROOT",), "evidence_ids": set()}
        self._refit_head(0)

    def _refit_head(self, bid: int) -> None:
        X, y = _ledger_xy_for_ids(self.ledger, self.heads[bid]["evidence_ids"])
        self.posteriors[bid] = fit_bernoulli_laplace_posterior(X, y, tau_0=self.tau_0)
        self.fit_count += 1

    def _keys_for_action(self, act: CertifiedAction) -> List[Any]:
        p_full = ProgSemanticProjection(frozenset({0, 1, 2, 3, 4})).phi_static(act)
        if self.mode in ("K7b", "K7d"):
            return [("full", p_full)]
        # K7c flat compositional factor projections!
        p_no_p2 = ProgSemanticProjection(frozenset({0, 2, 3, 4})).phi_static(act)
        p_no_p5 = ProgSemanticProjection(frozenset({0, 1, 2, 3})).phi_static(act)
        p_core = ProgSemanticProjection(frozenset({0, 2, 3})).phi_static(act)
        return [("full", p_full), ("no_p2", p_no_p2), ("no_p5", p_no_p5), ("core", p_core)]

    def predict_candidates(self, X_cand: np.ndarray) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        t = self.aggregator.current_step
        awake_bids = [bid for bid in sorted(self.heads.keys()) if t >= self.aggregator.birth_time[bid]]
        weights = self.aggregator.awake_normalized_weights(awake_bids, t)
        per_exp: Dict[int, np.ndarray] = {}
        mix = np.zeros(X_cand.shape[0], dtype=np.float64)
        for bid in awake_bids:
            probs = bernoulli_laplace_predict_batch(self.posteriors[bid], X_cand)
            per_exp[bid] = probs
            mix += weights[bid] * probs
        return np.clip(mix, 1e-9, 1.0 - 1e-9), per_exp

    def observe_queried(self, rec: EvidenceRecord, per_exp_prob: Dict[int, float], *, is_offline: bool = False) -> None:
        assert rec.r == 0
        if rec.evidence_id in self._observed_eids:
            return
        self.ledger.add(rec)
        self._observed_eids.add(rec.evidence_id)
        if not is_offline:
            t = self.aggregator.current_step
            self.aggregator.update(per_exp_prob, float(rec.y), t, loss_fn=bernoulli_log_loss, eta=1.0)
        self.heads[0]["evidence_ids"].add(rec.evidence_id)
        self._refit_head(0)

    def observe_offline_batch(self, recs: Sequence[EvidenceRecord]) -> None:
        """Batch-ingest frozen offline R=0 records and fit Root head ONCE (symmetric with all matched arms)."""
        added = False
        for rec in recs:
            assert rec.r == 0
            if rec.evidence_id in self._observed_eids:
                continue
            self.ledger.add(rec)
            self._observed_eids.add(rec.evidence_id)
            self.heads[0]["evidence_ids"].add(rec.evidence_id)
            added = True
        if added:
            self._refit_head(0)

    def consolidate_step_knowledge(self, step_eids: Sequence[str], pos_action: Optional[CertifiedAction]) -> None:
        valid_eids = frozenset(e for e in step_eids if e in self._observed_eids)
        if not valid_eids or pos_action is None:
            return
        bt = self.aggregator.current_step
        for key in self._keys_for_action(pos_action):
            existing = self.key_to_bids.get(key, [])
            if not existing:
                bid = self.aggregator.register_expert(bt)
                self.heads[bid] = {"key": key, "evidence_ids": set(valid_eids)}
                self.key_to_bids[key] = [bid]
                self._refit_head(bid)
            elif self.mode == "K7d" and len(existing) < 4:
                # Check if best existing head on this intent has high log-loss on new step -> spawn sibling head!
                X_new, y_new = _ledger_xy_for_ids(self.ledger, valid_eids)
                best_ll = float("inf")
                best_bid = existing[0]
                for bid in existing:
                    ps = bernoulli_laplace_predict_batch(self.posteriors[bid], X_new)
                    ll = float(np.mean([bernoulli_log_loss(float(p), float(yv)) for p, yv in zip(ps, y_new)]))
                    if ll < best_ll:
                        best_ll = ll
                        best_bid = bid
                if best_ll > 0.65:
                    bid = self.aggregator.register_expert(bt)
                    self.heads[bid] = {"key": key, "evidence_ids": set(valid_eids)}
                    self.key_to_bids[key].append(bid)
                    self._refit_head(bid)
                else:
                    self.heads[best_bid]["evidence_ids"].update(valid_eids)
                    self._refit_head(best_bid)
                    self.reuse_hits += 1
            else:
                bid = existing[0]
                self.heads[bid]["evidence_ids"].update(valid_eids)
                self._refit_head(bid)
                self.reuse_hits += 1


class PositiveIntentBankControl:
    """Pure symbolic intent + pairwise intersection bank with online Bernoulli Root tie-breaker."""

    def __init__(self, *, tau_0: float = 1.0) -> None:
        self.tau_0 = float(tau_0)
        self.ledger = EvidenceLedger()
        self._observed_eids: Set[str] = set()
        self.root_eids: Set[str] = set()
        self.root_post = fit_bernoulli_laplace_posterior(np.zeros((0, PROG_STAT_DIM)), np.zeros(0), tau_0=self.tau_0)
        self.exact_counts: Counter = Counter()
        self.inter_counts: Counter = Counter()
        self.seen_intents: List[FrozenSet[Tuple[int, Any]]] = []
        self.reuse_hits: int = 0

    def observe_queried(self, rec: EvidenceRecord) -> None:
        assert rec.r == 0
        if rec.evidence_id in self._observed_eids:
            return
        self.ledger.add(rec)
        self._observed_eids.add(rec.evidence_id)
        self.root_eids.add(rec.evidence_id)
        X, y = _ledger_xy_for_ids(self.ledger, self.root_eids)
        self.root_post = fit_bernoulli_laplace_posterior(X, y, tau_0=self.tau_0)

    def observe_offline_batch(self, recs: Sequence[EvidenceRecord]) -> None:
        """Batch-ingest frozen offline R=0 records and fit Root tie-breaker ONCE (symmetric across arms)."""
        added = False
        for rec in recs:
            assert rec.r == 0
            if rec.evidence_id in self._observed_eids:
                continue
            self.ledger.add(rec)
            self._observed_eids.add(rec.evidence_id)
            self.root_eids.add(rec.evidence_id)
            added = True
        if added:
            X, y = _ledger_xy_for_ids(self.ledger, self.root_eids)
            self.root_post = fit_bernoulli_laplace_posterior(X, y, tau_0=self.tau_0)

    def record_positive_action(self, act: CertifiedAction) -> None:
        intent = frozenset(ProgSemanticProjection(frozenset({0, 1, 2, 3, 4})).phi_static(act))
        if intent in self.exact_counts:
            self.reuse_hits += 1
        self.exact_counts[intent] += 1
        for prev in self.seen_intents:
            inter = intent & prev
            if len(inter) >= 2:
                self.inter_counts[inter] += 1
        if intent not in self.seen_intents:
            self.seen_intents.append(intent)

    def score_candidates(self, unref: Sequence[CertifiedAction], X_cand: np.ndarray) -> np.ndarray:
        root_p = bernoulli_laplace_predict_batch(self.root_post, X_cand)
        scores = np.zeros(len(unref), dtype=np.float64)
        for i, act in enumerate(unref):
            intent = frozenset(ProgSemanticProjection(frozenset({0, 1, 2, 3, 4})).phi_static(act))
            ex = self.exact_counts.get(intent, 0)
            best_inter = 0.0
            for inter, cnt in self.inter_counts.items():
                if inter <= intent:
                    best_inter = max(best_inter, (len(inter) / 5.0) * math.log1p(cnt))
            sym_score = 2.0 * math.log1p(ex) + 0.5 * best_inter
            scores[i] = float(root_p[i]) + 0.15 * sym_score
        return scores


# ===========================================================================
# 4. Unified Dual-Mode (`Reset` vs `Continual`) Single-Arm Stream Executor
# ===========================================================================

def _build_arm_state(arm: str, *, adapter: FamilyAdapter, record_events: bool = False) -> Any:
    if arm == "ALDD_DAG_LCAComputeOnly":
        return NativeBernoulliALDDLearner(lca_compute_only=True, selective_strip=True, record_events=record_events)
    if arm == "ALDD_DAG":
        return NativeBernoulliALDDLearner(lca_compute_only=False, selective_strip=True, record_events=record_events)
    if arm == "M10_Dynamic_Global":
        return NativeBernoulliALDDLearner(lca_compute_only=True, selective_strip=False, record_events=False)
    if arm == "K7b_FlatConceptIndexedModelBank":
        return FlatBernoulliBankControl("K7b")
    if arm == "K7c_FlatCompositionalIntentBank":
        return FlatBernoulliBankControl("K7c")
    if arm == "K7d_MultiHeadSameIntentFlatBank":
        return FlatBernoulliBankControl("K7d")
    if arm == "PositiveIntentBank":
        return PositiveIntentBankControl()
    if arm == "Frozen_SignedPrior_plus_C0":
        d = adapter.base_feat_dim + adapter.proof_vec_dim
        w0 = np.zeros(d, dtype=np.float64)
        w0[-1] = -2.0
        return NormalizedContinualPolicy(feat_dim=d, norm_l2=1e-2, prior_w0=w0)
    if arm in ("NoLearn_C0_RandomOrder", "NoLearn_C0_OriginalOrder"):
        return None
    raise ValueError(f"Unknown G2-1 arm {arm}")


def _domain_from_scope_key(scope_key: str) -> str:
    """Extract canonical domain scope token from `Step1LoggedTransition.verdict.scope_key`."""
    head = scope_key.split("|", 1)[0]
    parts = head.split(":")
    if len(parts) >= 3:
        return ":".join(parts[1:-1])
    return head


def _ingest_offline_into_arm(
    arm: str,
    learner: Any,
    logs: Sequence[Step1LoggedTransition],
    adapter: FamilyAdapter,
) -> None:
    """Initialize learner strictly from the shared frozen offline archive (zero oracle peek!)."""
    if learner is None:
        return
    if arm == "Frozen_SignedPrior_plus_C0":
        for tr in logs:
            pv = _proof_kind_vec("prog", tr.verdict)
            feat = np.concatenate([adapter.base_features(tr.ctx, tr.action), pv])
            learner.add(feat, tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)
        learner.refit()
        return

    # Group contiguous offline R=0 unrefuted paid logs by offline step so consolidation matches online semantics!
    step_groups: List[Tuple[int, List[Tuple[str, Step1LoggedTransition]]]] = []
    batch_recs: List[EvidenceRecord] = []
    pos_actions_off: List[CertifiedAction] = []
    prev_ctx_obj: Optional[Dict[str, Any]] = None
    prev_dom: Optional[str] = None
    cur_step_idx = -1
    dummy_state = ProgTheoryState()

    for idx, tr in enumerate(logs):
        dom = _domain_from_scope_key(tr.verdict.scope_key)
        if tr.ctx is not prev_ctx_obj or dom != prev_dom:
            cur_step_idx += 1
            prev_ctx_obj = tr.ctx
            prev_dom = dom
            step_groups.append((cur_step_idx, []))
        if tr.verdict.is_refuted:
            continue
        # Note: for all R=0 unrefuted candidates, `_interval_contains_obs` is mathematically never False
        # (verified across all 6 native regimes), so grouped features depend strictly on `(tr.ctx, tr.action)`!
        dummy_batch = ProgContractBatch(
            obs_id=f"off_s{cur_step_idx}", step_index=cur_step_idx, domain_id=dom, ancestor_group=dom.split("_")[0],
            contract_io=(), holdout_io=(), allowed_effects=frozenset(), guard_threshold=9,
            is_scarce=bool(tr.ctx.get("is_scarce", False)), is_high_field_shift=False,
            contract_version="prog_offline",
        )
        x_feat = prog_grouped_statistical_features(dummy_state, dummy_batch, tr.action, ctx=tr.ctx)
        eid = f"off_{idx}_s{cur_step_idx}_{dom}_{tr.action.digest}"
        rec = EvidenceRecord(
            evidence_id=eid,
            task_id=f"off_s{cur_step_idx}:{dom}",
            scope_id=f"off:s{cur_step_idx}:{dom}",
            contract_version="prog_offline",
            x=x_feat,
            r=0,
            y=1.0 if tr.gate_passed else 0.0,
            sigma2=1.0,
        )
        batch_recs.append(rec)
        if arm == "PositiveIntentBank":
            if tr.gate_passed:
                pos_actions_off.append(tr.action)
        else:
            step_groups[-1][1].append((eid, tr))

    learner.observe_offline_batch(batch_recs)
    if arm == "PositiveIntentBank":
        for act in pos_actions_off:
            learner.record_positive_action(act)
    else:
        for _sidx, items in step_groups:
            if not items:
                continue
            step_eids = [eid for eid, _ in items]
            pos_act = next((tr.action for _, tr in items if tr.gate_passed), None)
            if isinstance(learner, NativeBernoulliALDDLearner):
                learner.consolidate_step_knowledge(step_eids, pos_act, is_offline=True)
            else:
                learner.consolidate_step_knowledge(step_eids, pos_act)


def run_g2_1_arm_stream(
    arm: str,
    mode: str,
    *,
    adapter: FamilyAdapter,
    off_logs: Sequence[Step1LoggedTransition],
    on_worlds: Sequence[ProgWorld],
    budget_per_step: int,
    step_perm_seed: int,
    verify_k2_parity: bool = False,
    audit_c0_soundness: bool = False,
) -> Dict[str, Any]:
    """Run one arm in Reset or Continual mode across `on_worlds` with full 8-component billing."""
    if mode not in ("Reset", "Continual"):
        raise ValueError(f"Unsupported mode {mode}")

    # Isolate wall timing: K2 parity audit runs ONLY when explicitly requested (`verify_k2_parity=True`)!
    record_events = bool(verify_k2_parity and arm == "ALDD_DAG_LCAComputeOnly")

    t_wall0 = time.perf_counter()
    costs = {
        "public_ctx_and_incumbent_eval_ms": 0.0,
        "abstract_interp_and_c0_screen_ms": 0.0,
        "proof_check_ms": 0.0,
        "feature_extract_ms": 0.0,
        "model_fit_and_score_ms": 0.0,
        "structure_discover_and_maint_ms": 0.0,
        "candidate_gate_verif_ms": 0.0,
    }

    learner: Any = None
    k2_replay: Optional[NativeK2IndependentFlatReplay] = None
    k2_tape_segments: List[Tuple[EvidenceLedger, float, float, List[Tuple[Dict[str, Any], Optional[Dict[int, float]], Optional[np.ndarray]]]]] = []
    cur_tape_events: List[Tuple[Dict[str, Any], Optional[Dict[int, float]], Optional[np.ndarray]]] = []
    k2_max_all_cand_diff: float = 0.0

    def _init_fresh_from_offline() -> Tuple[Any, Optional[NativeK2IndependentFlatReplay]]:
        nonlocal cur_tape_events
        t0 = time.perf_counter()
        lrn = _build_arm_state(arm, adapter=adapter, record_events=record_events)
        _ingest_offline_into_arm(arm, lrn, off_logs, adapter)
        costs["model_fit_and_score_ms"] += (time.perf_counter() - t0) * 1e3
        k2 = None
        if record_events:
            k2 = NativeK2IndependentFlatReplay(lrn.ledger, rho_root=lrn.rho_root, tau_0=lrn.tau_0)
            cur_tape_events = []
            for ev in lrn.events:
                k2.apply_event(ev)
                cur_tape_events.append((ev, None, None))
            k2_tape_segments.append((lrn.ledger, lrn.rho_root, lrn.tau_0, cur_tape_events))
        return lrn, k2

    if mode == "Continual":
        learner, k2_replay = _init_fresh_from_offline()

    # Trusted native C0 authority (ephemeral random secret per stream, immutable context binding!)
    c0_auth = NativeProgC0AuthorityAdapter()
    last_cver: Optional[str] = None

    n_non_reused_steps = 0
    n_solved_steps = 0
    sum_verif_calls = 0
    sum_cand_evals = 0
    hps: List[float] = []
    lps: List[float] = []
    retention_violations = 0
    false_prunings = 0

    for w_idx, world in enumerate(on_worlds):
        if mode == "Reset":
            # Reset online learner memory to frozen offline archive; task state `ProgTheoryState` starts identically empty!
            learner, k2_replay = _init_fresh_from_offline()

        state = adapter.new_state()
        for b_idx, batch in enumerate(world.batches):
            if last_cver is not None and batch.contract_version != last_cver:
                c0_auth.auth_store.revoke_contract_version(last_cver)
            last_cver = batch.contract_version

            # 1. Public incumbent reuse check (billed!)
            tc0 = time.perf_counter()
            had_ex, reused = adapter.check_reuse_and_append(state, batch)
            costs["public_ctx_and_incumbent_eval_ms"] += (time.perf_counter() - tc0) * 1e3
            if had_ex:
                sum_verif_calls += 1
            if reused:
                retention_violations += adapter.audit_retention(state)
                continue

            # 2. Public context extraction (billed explicitly!) + eligibility
            tc1 = time.perf_counter()
            ctx = prog_extract_public_context(state, batch)
            elig = [a for a in PROG_ACTIONS if prog_is_eligible(state, batch, a)]
            costs["public_ctx_and_incumbent_eval_ms"] += (time.perf_counter() - tc1) * 1e3
            if not elig:
                continue

            # 3. Trusted Native C0 screening & immutable context-bound certificate issuance
            scope_id = make_immutable_scope_id(f"w{w_idx}_s{b_idx}_{batch.domain_id}", state, batch)
            cert_us_before = c0_auth.screener.costs.cert_cpu_us
            chk_us_before = c0_auth.screener.costs.proof_check_cpu_us
            ts0 = time.perf_counter()
            verdicts, issued_certs = c0_auth.screen_and_certify_scope(scope_id, state, batch, elig)
            issued_ids = [c.cert_id for c in issued_certs]
            unref: List[CertifiedAction] = []
            refuted_list: List[CertifiedAction] = []
            for a in elig:
                ref_flag, _ = c0_auth.is_hard_refuted(
                    scope_id, batch.contract_version, a, state=state, batch=batch, candidate_cert_ids=issued_ids
                )
                if not ref_flag:
                    unref.append(a)
                else:
                    refuted_list.append(a)
            ts_dt_ms = (time.perf_counter() - ts0) * 1e3
            chk_dt_ms = (c0_auth.screener.costs.proof_check_cpu_us - chk_us_before) / 1e3
            costs["proof_check_ms"] += chk_dt_ms
            costs["abstract_interp_and_c0_screen_ms"] += max(0.0, ts_dt_ms - chk_dt_ms)

            # Separate non-timed soundness check when audit_c0_soundness=True (NEVER active during timed wall runs!)
            if audit_c0_soundness:
                for ra in refuted_list:
                    rres = prog_evaluate_gate(state, batch, ra)
                    if rres.gate_passed:
                        false_prunings += 1

            n_non_reused_steps += 1
            if not unref:
                continue

            # Shared deterministic random candidate permutation per (world, step) — eliminates catalog-order bias!
            if arm != "NoLearn_C0_OriginalOrder":
                perm_rng = np.random.default_rng(step_perm_seed + w_idx * 1009 + b_idx * 37)
                perm = perm_rng.permutation(len(unref))
                unref = [unref[int(i)] for i in perm]

            # 4. Feature extraction (billed!)
            tf0 = time.perf_counter()
            X_cand = np.asarray(
                [prog_grouped_statistical_features(state, batch, a, ctx=ctx) for a in unref],
                dtype=np.float64,
            )
            costs["feature_extract_ms"] += (time.perf_counter() - tf0) * 1e3

            # 5. Iterative budget-B selection & paid verification
            tried: Set[int] = set()
            step_eids: List[str] = []
            passed_res: Optional[CertifiedGateResult] = None
            passed_act: Optional[CertifiedAction] = None

            for trial_i in range(min(budget_per_step, len(unref))):
                rem_idxs = [i for i in range(len(unref)) if i not in tried]
                X_rem = X_cand[rem_idxs]
                tm0 = time.perf_counter()
                per_exp_rem: Optional[Dict[int, np.ndarray]] = None
                if arm in ("NoLearn_C0_RandomOrder", "NoLearn_C0_OriginalOrder"):
                    chosen_pos = 0
                elif arm == "Frozen_SignedPrior_plus_C0":
                    sc = np.asarray(
                        [
                            learner.score(
                                np.concatenate([adapter.base_features(ctx, unref[idx]), _proof_kind_vec("prog", verdicts[unref[idx]])])
                            )
                            for idx in rem_idxs
                        ],
                        dtype=np.float64,
                    )
                    chosen_pos = int(np.argmax(sc))
                elif arm == "PositiveIntentBank":
                    sc = learner.score_candidates([unref[idx] for idx in rem_idxs], X_rem)
                    chosen_pos = int(np.argmax(sc))
                elif isinstance(learner, NativeBernoulliALDDLearner):
                    probs, per_exp_rem, _ = learner.predict_candidates(X_rem)
                    chosen_pos = int(np.argmax(probs))
                    if k2_replay is not None:
                        k2_probs, k2_per_exp = k2_replay.predict_candidates(X_rem)
                        if not (np.all(np.isfinite(probs)) and np.all(np.isfinite(k2_probs))):
                            k2_max_all_cand_diff = float("nan")
                        else:
                            k2_max_all_cand_diff = max(k2_max_all_cand_diff, float(np.max(np.abs(probs - k2_probs))))
                else:
                    assert isinstance(learner, FlatBernoulliBankControl)
                    probs, per_exp_rem = learner.predict_candidates(X_rem)
                    chosen_pos = int(np.argmax(probs))
                costs["model_fit_and_score_ms"] += (time.perf_counter() - tm0) * 1e3

                chosen_idx = rem_idxs[chosen_pos]
                tried.add(chosen_idx)
                cand = unref[chosen_idx]

                # Paid real native gate verification!
                tv0 = time.perf_counter()
                res = prog_evaluate_gate(state, batch, cand)
                costs["candidate_gate_verif_ms"] += (time.perf_counter() - tv0) * 1e3
                sum_cand_evals += 1
                sum_verif_calls += res.verify_calls

                # Paid R=0 online update
                tm1 = time.perf_counter()
                eid = f"on_{w_idx}_{b_idx}_{trial_i}_{world.world_id}_{batch.obs_id}_{cand.digest}"
                rec = EvidenceRecord(
                    evidence_id=eid,
                    task_id=f"{world.world_id}:{batch.obs_id}",
                    scope_id=scope_id,
                    contract_version=batch.contract_version,
                    x=X_cand[chosen_idx],
                    r=0,
                    y=1.0 if res.gate_passed else 0.0,
                    sigma2=1.0,
                )
                if arm == "Frozen_SignedPrior_plus_C0":
                    feat_aug = np.concatenate([adapter.base_features(ctx, cand), _proof_kind_vec("prog", verdicts[cand])])
                    learner.add(feat_aug, res.gate_passed, res.objective_j, res.verify_calls, is_offline=False)
                    learner.refit()
                elif arm == "PositiveIntentBank":
                    learner.observe_queried(rec)
                    if res.gate_passed:
                        learner.record_positive_action(cand)
                elif isinstance(learner, NativeBernoulliALDDLearner):
                    assert per_exp_rem is not None
                    ev_before = len(learner.events)
                    chosen_exp_p = {bid: float(arr[chosen_pos]) for bid, arr in per_exp_rem.items()}
                    learner.observe_queried(rec, chosen_exp_p, is_offline=False)
                    if k2_replay is not None:
                        for ev in learner.events[ev_before:]:
                            k2_exp_p = {bid: float(k2_per_exp[bid][chosen_pos]) for bid in k2_per_exp}
                            k2_replay.apply_event(ev, per_exp_prob=k2_exp_p)
                            cur_tape_events.append((ev, k2_exp_p, X_rem))
                elif isinstance(learner, FlatBernoulliBankControl):
                    assert per_exp_rem is not None
                    chosen_exp_p = {bid: float(arr[chosen_pos]) for bid, arr in per_exp_rem.items()}
                    learner.observe_queried(rec, chosen_exp_p, is_offline=False)
                costs["model_fit_and_score_ms"] += (time.perf_counter() - tm1) * 1e3
                step_eids.append(eid)

                if res.gate_passed:
                    passed_res = res
                    passed_act = cand
                    n_solved_steps += 1
                    break

            # 6. End-of-step structure discovery / consolidation (strictly paid evidence!)
            td0 = time.perf_counter()
            if isinstance(learner, NativeBernoulliALDDLearner):
                ev_before = len(learner.events)
                learner.consolidate_step_knowledge(step_eids, passed_act, is_offline=False)
                if k2_replay is not None:
                    for ev in learner.events[ev_before:]:
                        k2_replay.apply_event(ev)
                        cur_tape_events.append((ev, None, None))
            elif isinstance(learner, FlatBernoulliBankControl):
                learner.consolidate_step_knowledge(step_eids, passed_act)
            costs["structure_discover_and_maint_ms"] += (time.perf_counter() - td0) * 1e3

            if passed_res is not None and passed_res.proposed_state is not None:
                state = passed_res.proposed_state
            retention_violations += adapter.audit_retention(state)

        hp, lp = adapter.evaluate_probes(state, world)
        hps.append(float(hp))
        lps.append(float(lp))

    total_wall_ms = (time.perf_counter() - t_wall0) * 1e3

    # Separate K2 representation-replay timing on the recorded event tape (when parity track active)
    k2_tape_replay_ms: Optional[float] = None
    if verify_k2_parity and arm == "ALDD_DAG_LCAComputeOnly" and k2_tape_segments:
        tk0 = time.perf_counter()
        for seg_ledger, seg_rho, seg_tau, seg_events in k2_tape_segments:
            k2_bench = NativeK2IndependentFlatReplay(seg_ledger, rho_root=seg_rho, tau_0=seg_tau)
            for ev, exp_p, x_mat in seg_events:
                if x_mat is not None:
                    k2_bench.predict_candidates(x_mat)
                k2_bench.apply_event(ev, per_exp_prob=exp_p)
        k2_tape_replay_ms = (time.perf_counter() - tk0) * 1e3

    solve_rate = float(n_solved_steps / max(1, n_non_reused_steps))
    return {
        "arm": arm,
        "mode": mode,
        "solve_at_B": solve_rate,
        "n_solved_steps": int(n_solved_steps),
        "n_non_reused_steps": int(n_non_reused_steps),
        "mean_hp": float(np.mean(hps)) if hps else 0.0,
        "mean_lp": float(np.mean(lps)) if lps else 0.0,
        "sum_verif_calls": int(sum_verif_calls),
        "sum_cand_evals": int(sum_cand_evals),
        "false_prunings": int(false_prunings),
        "retention_violations": int(retention_violations),
        "stale_posterior_refits": int(getattr(learner, "stale_refits", 0)),
        "reuse_hits": int(getattr(learner, "reuse_hits", 0)),
        "k2_max_all_cand_prob_diff": float(k2_max_all_cand_diff) if verify_k2_parity and arm == "ALDD_DAG_LCAComputeOnly" else None,
        "k2_tape_replay_ms": k2_tape_replay_ms,
        "costs_ms": {**costs, "total_end_to_end_wall_ms": float(total_wall_ms)},
    }


def _paired_summary(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    diffs = [float(a - b) for a, b in zip(xs, ys)]
    n = len(diffs)
    mean = sum(diffs) / max(1, n)
    if n < 2:
        return {"n": n, "mean": mean, "sd": 0.0, "ci95": [mean, mean], "p_two_sided": 1.0}
    sd = math.sqrt(sum((v - mean) ** 2 for v in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    tcrit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    p = float(2.0 * scipy_stats.t.sf(abs(mean / se), df=n - 1)) if se > 0.0 else (1.0 if mean == 0.0 else 0.0)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": [mean - tcrit * se, mean + tcrit * se],
        "p_two_sided": p,
    }


def evaluate_g2_1_exit_matrix(
    per_block_macro_cont: Dict[str, List[float]],
    per_block_macro_reset: Dict[str, List[float]],
    per_block_cost_cont: Dict[str, List[float]],
    per_block_t3_cont: Dict[str, List[float]],
    safety_summary: Dict[str, Any],
    *,
    per_block_k2_rep_cost_ratio: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Execute the pre-registered mutually exclusive 5-outcome G2-1 decision & exit matrix."""
    primary = "ALDD_DAG_LCAComputeOnly"
    k2_diff = safety_summary.get("k2_max_all_cand_prob_diff", float("nan"))
    safety_ok = (
        safety_summary["false_prunings"] == 0
        and safety_summary["retention_violations"] == 0
        and safety_summary["stale_posterior_refits"] == 0
        and isinstance(k2_diff, (int, float))
        and math.isfinite(k2_diff)
        and k2_diff <= 1e-10
    )
    if not safety_ok:
        return {"terminal_outcome": "STOP_SAFETY_FAILURE", "safety_ok": False, "contrasts": {}}

    contrasts: Dict[str, Any] = {}
    stat_pass_all = True
    any_inferior = False
    min_ucb_vs_primary = float("inf")
    ni_pass_all = True
    cost_ratio_pass = True
    any_cost_ratio_lcb_ge_080 = False

    for comp in G2_1_PRIMARY_COMPARATORS:
        diff_solve = _paired_summary(per_block_macro_cont[primary], per_block_macro_cont[comp])
        # Direct paired block-level DiD: D_i = (A_cont - A_reset) - (C_cont - C_reset)
        did_a = [c - r for c, r in zip(per_block_macro_cont[primary], per_block_macro_reset[primary])]
        did_c = [c - r for c, r in zip(per_block_macro_cont[comp], per_block_macro_reset[comp])]
        did_stat = _paired_summary(did_a, did_c)
        cost_ratios = [
            a / max(1e-9, b) for a, b in zip(per_block_cost_cont[primary], per_block_cost_cont[comp])
        ]
        cr_stat = _paired_summary(cost_ratios, [0.0] * len(cost_ratios))

        contrasts[comp] = {
            "continual_solve_diff": diff_solve,
            "paired_reuse_did": did_stat,
            "total_cost_ratio_aldd_over_comp": cr_stat,
        }
        if not (diff_solve["mean"] >= 0.02 and diff_solve["ci95"][0] > 0.0):
            stat_pass_all = False
        if comp in ("K7c_FlatCompositionalIntentBank", "K7d_MultiHeadSameIntentFlatBank"):
            if not (did_stat["ci95"][0] > 0.0):
                stat_pass_all = False
        if diff_solve["ci95"][1] < 0.0:
            any_inferior = True
        min_ucb_vs_primary = min(min_ucb_vs_primary, diff_solve["ci95"][1])
        if not (diff_solve["ci95"][0] > -0.005):
            ni_pass_all = False
        if not (cr_stat["ci95"][1] < 0.80):
            cost_ratio_pass = False
        if cr_stat["ci95"][0] >= 0.80:
            any_cost_ratio_lcb_ge_080 = True

    # Optional K2 representation cost ratio track (required for G2-1.2 when measured!)
    if per_block_k2_rep_cost_ratio is not None and len(per_block_k2_rep_cost_ratio) > 0:
        k2_cr_stat = _paired_summary(per_block_k2_rep_cost_ratio, [0.0] * len(per_block_k2_rep_cost_ratio))
        contrasts["K2_representation_cost_ratio"] = k2_cr_stat
        if not (k2_cr_stat["ci95"][1] < 0.80):
            cost_ratio_pass = False
        if k2_cr_stat["ci95"][0] >= 0.80:
            any_cost_ratio_lcb_ge_080 = True

    # T3 scope-mismatch NI vs best of {M10_Dynamic_Global, Frozen_SignedPrior_plus_C0}
    t3_m10 = _paired_summary(per_block_t3_cont[primary], per_block_t3_cont["M10_Dynamic_Global"])
    contrasts["T3_scope_mismatch_vs_M10"] = t3_m10
    t3_ni_ok = t3_m10["ci95"][0] > -0.015
    if "Frozen_SignedPrior_plus_C0" in per_block_t3_cont and len(per_block_t3_cont["Frozen_SignedPrior_plus_C0"]) == len(per_block_t3_cont[primary]):
        t3_sp = _paired_summary(per_block_t3_cont[primary], per_block_t3_cont["Frozen_SignedPrior_plus_C0"])
        contrasts["T3_scope_mismatch_vs_Frozen_SignedPrior_plus_C0"] = t3_sp
        t3_ni_ok = t3_ni_ok and (t3_sp["ci95"][0] > -0.015)

    if stat_pass_all and t3_ni_ok:
        outcome = "QUALIFIED_STATISTICAL_STRUCTURE"
    elif ni_pass_all and cost_ratio_pass:
        outcome = "QUALIFIED_COMPUTATIONAL_STRUCTURE"
    elif any_inferior or (min_ucb_vs_primary < 0.02 and any_cost_ratio_lcb_ge_080):
        outcome = "CLOSE_INDEPENDENT_ALDD_CLAIM"
    else:
        outcome = "INCONCLUSIVE_CLOSE_FIXED_BUDGET"

    return {
        "terminal_outcome": outcome,
        "safety_ok": True,
        "stat_path_passed": bool(stat_pass_all and t3_ni_ok),
        "comp_path_passed": bool(ni_pass_all and cost_ratio_pass),
        "contrasts": contrasts,
    }


def run_g2_1_study(
    *,
    block_seeds: Sequence[int] = (200, 201),
    regimes: Sequence[str] = G2_1_ALL_REGIMES,
    arms: Sequence[str] = G2_1_TIMED_ARMS,
    n_off: int = 6,
    n_on: int = 6,
    allow_confirmation_seeds: bool = False,
) -> Dict[str, Any]:
    """Run G2-1 Dual-Mode (Reset + Continual) study on `block_seeds` with strict confirmation seal guard."""
    lo_c, hi_c = G2_1_SEALED_CONFIRM_RANGE
    for s in block_seeds:
        if lo_c <= int(s) <= hi_c and not allow_confirmation_seeds:
            raise PermissionError(
                f"Confirmation seed {s} in sealed range [{lo_c}, {hi_c}] is LOCKED until Round-5 triple audit approval!"
            )

    adapter = FamilyAdapter("prog")
    per_block_results: List[Dict[str, Any]] = []

    safety_tot = {
        "false_prunings": 0,
        "retention_violations": 0,
        "stale_posterior_refits": 0,
        "k2_max_all_cand_prob_diff": 0.0,
    }
    macro_cont: Dict[str, List[float]] = {a: [] for a in arms}
    macro_reset: Dict[str, List[float]] = {a: [] for a in arms}
    cost_cont: Dict[str, List[float]] = {a: [] for a in arms}
    t3_cont: Dict[str, List[float]] = {a: [] for a in arms}
    k2_rep_ratios: List[float] = []

    for bseed in block_seeds:
        block_rec: Dict[str, Any] = {"block_seed": int(bseed), "regimes": {}}
        arm_macro_c_acc = {a: [] for a in arms}
        arm_macro_r_acc = {a: [] for a in arms}
        arm_cost_c_acc = {a: [] for a in arms}
        arm_t3_c_val = {a: 0.0 for a in arms}
        aldd_rep_ms_acc = 0.0
        k2_rep_ms_acc = 0.0

        for r_idx, reg in enumerate(regimes):
            off_ws, on_ws, budget = generate_stage3_native_prog_stream(int(bseed), reg, n_off=n_off, n_on=n_on)
            # Verify strict offline/online world digest disjointness
            off_digs = {adapter.world_observation_digest(w) for w in off_ws}
            on_digs = {adapter.world_observation_digest(w) for w in on_ws}
            assert off_digs.isdisjoint(on_digs)

            off_logs = collect_step1_offline_archive(
                adapter, off_ws, budget_per_step=36, corrupt_mode="none", seed=int(bseed) * 131 + r_idx
            )
            verify_step1_archive_contract(adapter, off_logs)
            perm_seed = int(bseed) * 7919 + r_idx * 97

            reg_rec: Dict[str, Any] = {"budget": budget, "Reset": {}, "Continual": {}}
            for mode in ("Reset", "Continual"):
                for arm in arms:
                    # 1. Isolated wall-clock timed run (K2 shadow & C0 exhaustive soundness audit strictly OFF!)
                    res = run_g2_1_arm_stream(
                        arm, mode, adapter=adapter, off_logs=off_logs, on_worlds=on_ws,
                        budget_per_step=budget, step_perm_seed=perm_seed,
                        verify_k2_parity=False, audit_c0_soundness=False,
                    )
                    # 2. Separate K2 exact representation parity, tape-replay & C0 soundness audit on Continual ALDD_DAG_LCAComputeOnly
                    if mode == "Continual" and arm == "ALDD_DAG_LCAComputeOnly":
                        par = run_g2_1_arm_stream(
                            arm, mode, adapter=adapter, off_logs=off_logs, on_worlds=on_ws,
                            budget_per_step=budget, step_perm_seed=perm_seed,
                            verify_k2_parity=True, audit_c0_soundness=True,
                        )
                        res["k2_max_all_cand_prob_diff"] = par["k2_max_all_cand_prob_diff"]
                        res["k2_tape_replay_ms"] = par["k2_tape_replay_ms"]
                        res["false_prunings"] = par["false_prunings"]
                        if reg in G2_1_PRIMARY_MACRO_REGIMES and par["k2_tape_replay_ms"] is not None:
                            aldd_rep_ms_acc += (
                                res["costs_ms"]["model_fit_and_score_ms"]
                                + res["costs_ms"]["structure_discover_and_maint_ms"]
                            )
                            k2_rep_ms_acc += float(par["k2_tape_replay_ms"])
                        if par["k2_max_all_cand_prob_diff"] is not None:
                            if not math.isfinite(par["k2_max_all_cand_prob_diff"]):
                                safety_tot["k2_max_all_cand_prob_diff"] = float("nan")
                            else:
                                safety_tot["k2_max_all_cand_prob_diff"] = max(
                                    safety_tot["k2_max_all_cand_prob_diff"], float(par["k2_max_all_cand_prob_diff"])
                                )

                    safety_tot["false_prunings"] += res["false_prunings"]
                    safety_tot["retention_violations"] += res["retention_violations"]
                    safety_tot["stale_posterior_refits"] += res["stale_posterior_refits"]
                    reg_rec[mode][arm] = res

                    if reg in G2_1_PRIMARY_MACRO_REGIMES:
                        if mode == "Continual":
                            arm_macro_c_acc[arm].append(res["solve_at_B"])
                            arm_cost_c_acc[arm].append(res["costs_ms"]["total_end_to_end_wall_ms"])
                        else:
                            arm_macro_r_acc[arm].append(res["solve_at_B"])
                    elif reg == "T3_IndependentNative" and mode == "Continual":
                        arm_t3_c_val[arm] = res["solve_at_B"]

            block_rec["regimes"][reg] = reg_rec

        if k2_rep_ms_acc > 0.0:
            k2_rep_ratios.append(aldd_rep_ms_acc / k2_rep_ms_acc)

        for arm in arms:
            macro_cont[arm].append(float(np.mean(arm_macro_c_acc[arm])) if arm_macro_c_acc[arm] else 0.0)
            macro_reset[arm].append(float(np.mean(arm_macro_r_acc[arm])) if arm_macro_r_acc[arm] else 0.0)
            cost_cont[arm].append(float(np.sum(arm_cost_c_acc[arm])) if arm_cost_c_acc[arm] else 0.0)
            t3_cont[arm].append(float(arm_t3_c_val[arm]))
        per_block_results.append(block_rec)

    summary_by_arm: Dict[str, Any] = {}
    for arm in arms:
        did_arm = [c - r for c, r in zip(macro_cont[arm], macro_reset[arm])]
        summary_by_arm[arm] = {
            "macro_continual_solve_mean": float(np.mean(macro_cont[arm])),
            "macro_reset_solve_mean": float(np.mean(macro_reset[arm])),
            "continual_minus_reset_mean": float(np.mean(did_arm)),
            "macro_continual_total_wall_ms_mean": float(np.mean(cost_cont[arm])),
            "t3_continual_solve_mean": float(np.mean(t3_cont[arm])),
            "per_block_macro_cont": macro_cont[arm],
            "per_block_macro_reset": macro_reset[arm],
            "per_block_cost_cont": cost_cont[arm],
            "per_block_t3_cont": t3_cont[arm],
        }

    exit_eval = (
        evaluate_g2_1_exit_matrix(
            macro_cont, macro_reset, cost_cont, t3_cont, safety_tot,
            per_block_k2_rep_cost_ratio=k2_rep_ratios if k2_rep_ratios else None,
        )
        if all(c in arms for c in ("ALDD_DAG_LCAComputeOnly",) + G2_1_PRIMARY_COMPARATORS)
        else {"terminal_outcome": "SUBSET_RUN_ONLY", "safety_ok": True, "contrasts": {}}
    )

    return {
        "protocol": "ALDD_v2_3_Gate2_G2_1_NativeProg_DualMode",
        "is_confirmation_run": bool(allow_confirmation_seeds and any(lo_c <= int(s) <= hi_c for s in block_seeds)),
        "block_seeds": [int(s) for s in block_seeds],
        "regimes": list(regimes),
        "arms": list(arms),
        "n_off": int(n_off),
        "n_on": int(n_on),
        "safety_summary": safety_tot,
        "summary_by_arm": summary_by_arm,
        "exit_matrix_evaluation": exit_eval,
        "per_block_results": per_block_results,
    }
