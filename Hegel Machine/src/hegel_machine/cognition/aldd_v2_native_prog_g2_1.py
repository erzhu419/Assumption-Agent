"""Gate 2 G2-1: Isolated Native `internal prog` Continual + Reset Dual-Mode Qualification Engine.

STRICT ISOLATION & PRE-REGISTRATION COMPLIANCE:
  - Imports frozen Paper-1 `certified_task_families.py`, `dir_a_continual_policy.py`, and
    `dpdt_v2_native_prog_stage3.py` strictly READ-ONLY (ZERO modifications to Paper-1 files!).
  - Implements ALL 11 matched equal-information arms locked in `aldd_v2_g2_1_manifest.json`:
      1. ALDD_DAG_LCAComputeOnly                (prospective primary candidate)
      2. ALDD_DAG                               (allocation ablation: LCAs compete as predictors)
      3. K7c_FlatCompositionalIntentBank        (killer control #1: flat factor-projection bank)
      4. K7d_MultiHeadSameIntentFlatBank        (killer control #2: flat same-intent multi-head bank)
      5. M10_Dynamic_Global                     (dynamic global all-or-nothing task memory)
      6. PositiveIntentBank                     (pure symbolic intent + intersection memory)
      7. K7b_FlatConceptIndexedModelBank        (exact-intent flat memory)
      8. Frozen_SignedPrior_plus_C0             (frozen signed prior with native online refits)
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
from dataclasses import asdict, dataclass, field
import hashlib
import json
from numbers import Integral
from pathlib import Path
import math
import statistics
import time
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats as scipy_stats

from .aldd_v2_kernel import (
    BirthTimeSpecialistAggregator,
    EvidenceLedger,
    EvidenceRecord,
    _compute_record_system_digest,
    _stage_online_score,
    bernoulli_log_loss,
    evaluate_canonical_predicate,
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
    generate_stage3_native_prog_stream,
)


from types import MappingProxyType

def _freeze_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze_json(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_freeze_json(v) for v in obj)
    return obj


_MANIFEST_PATH = Path(__file__).with_name("aldd_v2_g2_1_manifest.json")
_MANIFEST_BYTES = _MANIFEST_PATH.read_bytes()
G2_1_MANIFEST = _freeze_json(json.loads(_MANIFEST_BYTES))
G2_1_MANIFEST_SHA256 = hashlib.sha256(_MANIFEST_BYTES).hexdigest()
_BENCHMARK = G2_1_MANIFEST["benchmark_regimes"]
_CONFIRMATION = G2_1_MANIFEST["seed_namespaces_and_sample_size"]["g2_1_confirmation_seeds_SEALED"]
G2_1_ALL_REGIMES = tuple(_BENCHMARK["all_regimes"])
G2_1_PRIMARY_MACRO_REGIMES = tuple(_BENCHMARK["primary_macro_regimes"])
G2_1_SEALED_CONFIRM_RANGE = (_CONFIRMATION["start"], _CONFIRMATION["end_inclusive"])
G2_1_PRIMARY_COMPARATORS = tuple(G2_1_MANIFEST["primary_scientific_comparators"])
G2_1_TIMED_ARMS = (
    G2_1_MANIFEST["primary_candidate"],
    G2_1_MANIFEST["allocation_ablation"],
    *G2_1_PRIMARY_COMPARATORS,
    *G2_1_MANIFEST["secondary_and_historical_controls"],
)

_ORIGINAL_ACTION_RANK = {action: i for i, action in enumerate(PROG_ACTIONS)}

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
    """Diagonal empirical-Bayes cavity prior `(mu_0, lam_0)` from non-root parents.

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


def _safe_bounded_finite_float(val: Any, *, lo: float = 0.0, hi: Optional[float] = None) -> Optional[float]:
    """Validate real numeric bounds BEFORE binary64 conversion (blocks longdouble rounding & int overflow)."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    if isinstance(val, (float, np.floating)) and not bool(np.isfinite(val)):
        return None
    if val < lo or (hi is not None and val > hi):
        return None
    try:
        f = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(f) or f < lo or (hi is not None and f > hi):
        return None
    return f


class _QueriedBernoulliRoot:
    """Validate paid evidence, stage the online score and root fit, then publish together."""

    def _ingest_paid_rows(
        self, recs: Sequence[EvidenceRecord], per_exp_prob: Optional[Dict[int, float]],
        *, is_offline: bool, batch: bool = False,
    ) -> float:
        with self.ledger._lock:
            if not is_offline and per_exp_prob is not None:
                if not isinstance(per_exp_prob, dict) or not all(
                    _safe_bounded_finite_float(v, lo=0.0, hi=1.0) is not None
                    for v in per_exp_prob.values()
                ):
                    raise ValueError("Online expert probabilities must be finite numbers in [0, 1]")
            pending: Dict[str, EvidenceRecord] = {}
            for rec in recs:
                self.ledger.validate_can_add(rec)
                if rec.r != 0 or rec.y not in (0.0, 1.0) or rec.x.shape != (PROG_STAT_DIM,):
                    raise ValueError("Expected a queried R=0 binary observation with native features")
                if rec.evidence_id in self._observed_eids:
                    continue
                earlier = pending.get(rec.evidence_id)
                if earlier is None:
                    pending[rec.evidence_id] = rec
                elif (_compute_record_system_digest(rec) != _compute_record_system_digest(earlier)
                      or rec.content_digest != earlier.content_digest):
                    raise ValueError(f"Conflicting duplicate evidence_id={rec.evidence_id!r}")
            if not pending:
                return 0.0

            t = self.aggregator.current_step
            p_mix = 0.5
            staged_agg = None
            prev_in_observe = self.aggregator._in_observe
            self.aggregator._in_observe = True
            try:
                if not is_offline:
                    rec = recs[0]
                    if per_exp_prob is None:
                        # The symbolic control uses its one Bernoulli root for probability scoring.
                        if not isinstance(self, PositiveIntentBankControl):
                            raise ValueError("Online updates require the awake expert probabilities")
                        per_exp_prob = {0: float(bernoulli_laplace_predict_batch(self.root_post, rec.x[None])[0])}
                    staged_agg, p_mix, _ = _stage_online_score(
                        self.aggregator, per_exp_prob, 0, float(rec.y), t, bernoulli_log_loss, 1.0,
                    )

                all_ids = self._observed_eids.union(pending)
                rows = [pending[e] if e in pending else self.ledger.get(e) for e in sorted(all_ids)]
                X = np.vstack([row.x for row in rows])
                y = np.asarray([row.y for row in rows], dtype=np.float64)
                # Use the same diffuse-root precision as the representation's normal refit path.
                dag_root = isinstance(self, NativeBernoulliALDDLearner)
                prior_diag = np.full(PROG_STAT_DIM, self.tau_0) if dag_root else None
                post = fit_bernoulli_laplace_posterior(X, y, prior_prec_diag=prior_diag, tau_0=self.tau_0)
                if not (np.all(np.isfinite(post.theta_map)) and np.all(np.isfinite(post.cov_laplace))
                        and math.isfinite(post.log_marg_lik)):
                    raise ValueError("Bernoulli root fit must have finite parameters, covariance and marginal likelihood")
                if dag_root:
                    post.dep_digest = _dep_digest(frozenset(all_ids), frozenset(), ())

                event = None
                if getattr(self, "record_events", False):
                    if batch:
                        event = {"kind": "observe_offline_batch", "eids": list(pending)}
                    elif is_offline:
                        event = {"kind": "observe_offline", "evidence_id": recs[0].evidence_id}
                    else:
                        event = {"kind": "observe_online", "evidence_id": recs[0].evidence_id,
                                 "t": t, "y": recs[0].y, "awake_bids": sorted(per_exp_prob)}

                for rec in pending.values():
                    self.ledger.add(rec)
                self._observed_eids.update(pending)
                if staged_agg is not None:
                    staged_agg._in_observe = prev_in_observe
                    vars(self.aggregator).update(vars(staged_agg))
                self._publish_root(pending, post)
                if event is not None:
                    self.events.append(event)
                return p_mix
            finally:
                self.aggregator._in_observe = prev_in_observe

    def observe_offline_batch(self, recs: Sequence[EvidenceRecord]) -> None:
        self._ingest_paid_rows(recs, None, is_offline=True, batch=True)


class NativeBernoulliALDDLearner(_QueriedBernoulliRoot):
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
        selective_strip: Optional[bool] = None,
        sharing_mode: str = "selective",
        rho_root: float = 0.25,
        tau_0: float = 1.0,
        gamma_strip: float = 1.0,
        record_events: bool = False,
        replay_ledger: Optional[EvidenceLedger] = None,
    ) -> None:
        self.lca_compute_only = bool(lca_compute_only)
        if sharing_mode not in ("selective", "global_all_or_nothing", "none"):
            raise ValueError(f"Unknown sharing mode {sharing_mode}")
        # Preserve the legacy False behavior (root-only parents) for callers of the old API.
        if sharing_mode == "selective" and selective_strip is False:
            sharing_mode = "none"
        self.sharing_mode = sharing_mode
        self.selective_strip = sharing_mode == "selective"
        self.rho_root = float(rho_root)
        self.tau_0 = float(tau_0)
        self.gamma_strip = float(gamma_strip)
        self.record_events = bool(record_events)

        self.ledger = EvidenceLedger() if replay_ledger is None else replay_ledger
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
        if replay_ledger is None:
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
        return self._ingest_paid_rows((rec,), per_exp_prob, is_offline=is_offline)

    def _publish_root(self, eids: Iterable[str], post: BernoulliLaplacePosterior) -> None:
        self.nodes["u0_root"]["evidence_ids"].update(eids)
        self.posteriors["u0_root"] = post
        self.fit_count += 1

    def _primary_sharing(
        self, anchor_id: str, eids: FrozenSet[str], sem: Dict[int, Any], overlap: int,
    ) -> Tuple[FrozenSet[int], Any]:
        anchor = self.nodes[anchor_id]
        anchor_eids = frozenset(anchor["evidence_ids"])
        if self.sharing_mode == "global_all_or_nothing":
            # Compare both models on identical branch observations with disjoint cavity evidence.
            X, y = _ledger_xy_for_ids(self.ledger, eids)
            mu, lam = _cavity_prior_from_evidence_sets(
                self.ledger, eids, [(anchor_eids, ALL_PROG_GROUPS)], ALL_PROG_GROUPS, tau_0=self.tau_0,
            )
            fit_all = fit_bernoulli_laplace_posterior(X, y, prior_mu=mu, prior_prec_diag=lam, tau_0=self.tau_0)
            iso_mu, iso_lam = _cavity_prior_from_evidence_sets(
                self.ledger, eids, [(anchor_eids, frozenset())], ALL_PROG_GROUPS, tau_0=self.tau_0,
            )
            fit_iso = fit_bernoulli_laplace_posterior(X, y, prior_mu=iso_mu, prior_prec_diag=iso_lam, tau_0=self.tau_0)
            log_bf = fit_iso.log_marg_lik - fit_all.log_marg_lik
            if not math.isfinite(log_bf):
                raise ValueError("Non-finite global sharing log Bayes factor")
            if log_bf > self.gamma_strip:
                return frozenset(), None
            parents = sorted(pid for pid in anchor["parent_ids"] if pid != "u0_root")
            group = self.nodes[parents[0]]["semantic_key"] if parents else ("GLOBAL_ALL", anchor_id)
            return ALL_PROG_GROUPS, group

        if self.sharing_mode == "none" or overlap < 2:
            return frozenset(), None
        anchor_sem = dict(anchor["semantic_key"])
        common = frozenset(g for g in sem if sem[g] == anchor_sem.get(g))
        stripped = _laplace_group_strip_bf(
            self.ledger, anchor_eids, eids, common, tau_0=self.tau_0, gamma_strip=self.gamma_strip,
        )
        mask = common - stripped
        return mask, tuple((g, sem[g]) for g in sorted(mask))

    def _dock_anchor(
        self, anchor_id: str, mask: FrozenSet[int], sem_key: Any, valid_eids: FrozenSet[str],
    ) -> Dict[str, Any]:
        """Choose the LCA identity once and record the exact edit for both replay engines."""
        eids = self.nodes[anchor_id]["evidence_ids"] | valid_eids
        lca_id = self.lca_key_to_node.get((mask, sem_key))
        if lca_id is None:
            info = {
                "action": "new_lca", "lca_id": f"u_lca_{self._node_seq + 1}",
                "birth_id": None if self.lca_compute_only else self.aggregator.next_birth_id,
                "birth_time": self.aggregator.current_step, "mask": sorted(mask),
                "semantic_key": sem_key, "anchor_id": anchor_id, "eids": sorted(eids),
            }
        else:
            info = {
                "action": "reuse_lca", "lca_id": lca_id, "anchor_id": anchor_id,
                "eids": sorted(self.nodes[lca_id]["evidence_ids"] | eids),
            }
        self._apply_lca_edit(info)
        return info

    def _register_recorded_birth(self, node_id: str, birth_id: int, birth_time: int) -> None:
        if self.aggregator.next_birth_id != birth_id:
            raise ValueError("Structural tape birth ID disagrees with the learner")
        self.aggregator.register_expert(birth_time)
        self.birth_to_node[birth_id] = node_id

    def _apply_lca_edit(self, info: Dict[str, Any]) -> None:
        lid, anchor = info["lca_id"], info["anchor_id"]
        if info["action"] == "new_lca":
            self._node_seq += 1
            bid = info["birth_id"]
            if bid is not None:
                self._register_recorded_birth(lid, bid, info["birth_time"])
            mask = frozenset(info["mask"])
            self.nodes[lid] = {
                "node_id": lid, "birth_id": bid, "is_lca": True, "sharing_mask": mask,
                "semantic_key": info["semantic_key"], "parent_ids": {"u0_root"},
                "children_ids": set(), "evidence_ids": set(),
            }
            self.lca_key_to_node[(mask, info["semantic_key"])] = lid
            self.struct_ops += 1
        elif info["action"] != "reuse_lca":
            raise ValueError(f"Unknown LCA edit {info['action']}")
        node = self.nodes[lid]
        node["children_ids"].add(anchor)
        node["evidence_ids"].update(info["eids"])
        self.nodes[anchor]["parent_ids"].add(lid)
        if node["birth_id"] is not None:
            self._refit_node(lid)
        self._refresh_children(lid)

    def _apply_leaf_birth(self, ev: Dict[str, Any]) -> None:
        nid, bid = ev["leaf_id"], ev["birth_id"]
        self._register_recorded_birth(nid, bid, ev["birth_time"])
        self._node_seq += 1
        self.nodes[nid] = {
            "node_id": nid, "birth_id": bid, "is_lca": False, "sharing_mask": ALL_PROG_GROUPS,
            "semantic_key": ev["semantic_key"], "parent_ids": set(ev["parent_ids"]),
            "children_ids": set(), "evidence_ids": set(ev["eids"]),
        }
        for pid in ev["parent_ids"]:
            self.nodes[pid]["children_ids"].add(nid)
        self.sem_to_leaf[ev["semantic_key"]] = nid
        self._refit_node(nid)
        self.struct_ops += 1

    def _apply_revisit(self, ev: Dict[str, Any]) -> None:
        nid = ev["node_id"]
        self.nodes[nid]["evidence_ids"].update(ev["eids"])
        self._refit_node(nid)
        for pid in sorted(self.nodes[nid]["parent_ids"] - {"u0_root"}):
            self.nodes[pid]["evidence_ids"].update(ev["eids"])
            if self.nodes[pid]["birth_id"] is not None:
                self._refit_node(pid)
            self._refresh_children(pid)
        self.reuse_hits += 1

    def consolidate_step_knowledge(
        self, step_eids: Sequence[str], pos_action: Optional[CertifiedAction], *, is_offline: bool = False,
    ) -> None:
        """Discover structural edits from paid evidence, then apply them to the DAG."""
        eids = frozenset(e for e in step_eids if e in self._observed_eids)
        if not eids or pos_action is None:
            return
        sem_key = ProgSemanticProjection(frozenset({0, 1, 2, 3, 4})).phi_static(pos_action)
        if sem_key in self.sem_to_leaf:
            ev = {"kind": "attach_leaf_revisit", "node_id": self.sem_to_leaf[sem_key], "eids": sorted(eids)}
            self._apply_revisit(ev)
        else:
            sem = dict(sem_key)
            parents = {"u0_root"}
            lcas = []
            if self.sem_to_leaf:
                # max preserves insertion order for equal overlap, as in the discovery protocol.
                anchor_sem = max(self.sem_to_leaf, key=lambda key: len(set(key).intersection(sem_key)))
                anchor = self.sem_to_leaf[anchor_sem]
                overlap = len(set(anchor_sem).intersection(sem_key))
                mask, lca_sem = self._primary_sharing(anchor, eids, sem, overlap)
                if len(mask) >= 2:
                    primary = self._dock_anchor(anchor, mask, lca_sem, eids)
                    lcas.append(primary)
                    parents = {primary["lca_id"]}
                    # A complementary selective parent can supply groups outside the first mask.
                    if self.sharing_mode == "selective":
                        missing = sem.keys() - mask
                        for sec_key, sec_id in self.sem_to_leaf.items():
                            if sec_id == anchor:
                                continue
                            sec = dict(sec_key)
                            matched = frozenset(g for g in missing if sem[g] == sec.get(g))
                            if matched:
                                sec_mask = matched | frozenset(g for g in (2, 3) if sem[g] == sec.get(g))
                                sec_sem = tuple((g, sem[g]) for g in sorted(sec_mask))
                                secondary = self._dock_anchor(sec_id, sec_mask, sec_sem, eids)
                                parents.add(secondary["lca_id"])
                                lcas.append(secondary)
                                break
            ev = {
                "kind": "spawn_leaf", "lcas": lcas, "leaf_id": f"u_leaf_{self._node_seq + 1}",
                "birth_id": self.aggregator.next_birth_id, "birth_time": self.aggregator.current_step,
                "semantic_key": sem_key, "parent_ids": sorted(parents), "eids": sorted(eids),
            }
            self._apply_leaf_birth(ev)
        if self.record_events:
            self.events.append(ev)

    def apply_event(self, ev: Dict[str, Any], *, per_exp_prob: Optional[Dict[int, float]] = None) -> None:
        """Apply a frozen event using DAG adjacency and the shared immutable evidence rows."""
        kind = ev["kind"]
        if kind == "init_root":
            self._refit_node("u0_root")
        elif kind in ("observe_online", "observe_offline", "observe_offline_batch"):
            if kind == "observe_online":
                if per_exp_prob is None:
                    raise ValueError("Online replay requires expert probabilities")
                self.aggregator.update(per_exp_prob, ev["y"], ev["t"], loss_fn=bernoulli_log_loss, eta=1.0)
            eids = ev["eids"] if kind == "observe_offline_batch" else (ev["evidence_id"],)
            self.nodes["u0_root"]["evidence_ids"].update(eids)
            self._observed_eids.update(eids)
            self._refit_node("u0_root")
        elif kind == "attach_leaf_revisit":
            self._apply_revisit(ev)
        elif kind == "spawn_leaf":
            for info in ev["lcas"]:
                self._apply_lca_edit(info)
            self._apply_leaf_birth(ev)
        else:
            raise ValueError(f"Unknown structural event {kind}")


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

class FlatBernoulliBankControl(_QueriedBernoulliRoot):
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
        self._ingest_paid_rows((rec,), per_exp_prob, is_offline=is_offline)

    def _publish_root(self, eids: Iterable[str], post: BernoulliLaplacePosterior) -> None:
        self.heads[0]["evidence_ids"].update(eids)
        self.posteriors[0] = post
        self.fit_count += 1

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


class PositiveIntentBankControl(_QueriedBernoulliRoot):
    """Pure symbolic intent + pairwise intersection bank with online Bernoulli Root tie-breaker."""

    def __init__(self, *, tau_0: float = 1.0) -> None:
        self.tau_0 = float(tau_0)
        self.ledger = EvidenceLedger()
        self.aggregator = BirthTimeSpecialistAggregator(root_birth_time=0)
        self._observed_eids: Set[str] = set()
        self.root_eids: Set[str] = set()
        self.root_post = fit_bernoulli_laplace_posterior(np.zeros((0, PROG_STAT_DIM)), np.zeros(0), tau_0=self.tau_0)
        self.exact_counts: Counter = Counter()
        self.inter_counts: Counter = Counter()
        self.seen_intents: List[FrozenSet[Tuple[int, Any]]] = []
        self.reuse_hits: int = 0

    def observe_queried(
        self, rec: EvidenceRecord, per_exp_prob: Optional[Dict[int, float]] = None,
        *, is_offline: bool = False,
    ) -> None:
        self._ingest_paid_rows((rec,), per_exp_prob, is_offline=is_offline)

    def _publish_root(self, eids: Iterable[str], post: BernoulliLaplacePosterior) -> None:
        self.root_eids.update(eids)
        self.root_post = post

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
        return NativeBernoulliALDDLearner(lca_compute_only=True, sharing_mode="global_all_or_nothing", record_events=record_events)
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


def _paired_candidate_priorities(
    worlds: Sequence[ProgWorld], step_perm_seed: int,
) -> Dict[Tuple[int, int], Tuple[CertifiedAction, ...]]:
    priorities = {}
    for w_idx, world in enumerate(worlds):
        for b_idx in range(len(world.batches)):
            rng = np.random.default_rng(step_perm_seed + w_idx * 1009 + b_idx * 37)
            priorities[w_idx, b_idx] = tuple(PROG_ACTIONS[i] for i in rng.permutation(len(PROG_ACTIONS)))
    return priorities


def _audit_c0_refutations(
    state: ProgTheoryState, batch: ProgContractBatch, refuted: Sequence[CertifiedAction],
    cache: Dict[Tuple[str, str, str], bool],
) -> int:
    if not refuted:
        return 0

    def gate_digest(value: Any) -> str:
        # The real gate also reads holdouts, obligations and installed module implementations.
        payload = json.dumps(asdict(value), sort_keys=True, default=sorted, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    batch_digest, state_digest = gate_digest(batch), gate_digest(state)
    failures = 0
    for action in refuted:
        key = (batch_digest, state_digest, action.digest)
        if key not in cache:
            cache[key] = prog_evaluate_gate(state, batch, action).gate_passed
        failures += int(cache[key])
    return failures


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
    c0_gate_cache: Optional[Dict[Tuple[str, str, str], bool]] = None,
    candidate_priorities: Optional[Dict[Tuple[int, int], Tuple[CertifiedAction, ...]]] = None,
) -> Dict[str, Any]:
    """Run one arm in Reset or Continual mode across `on_worlds` with full 8-component billing."""
    if mode not in ("Reset", "Continual"):
        raise ValueError(f"Unsupported mode {mode}")

    # Isolate wall timing: K2 parity audit runs ONLY when explicitly requested (`verify_k2_parity=True`)!
    record_events = bool(verify_k2_parity and arm == "ALDD_DAG_LCAComputeOnly")

    if candidate_priorities is None:
        candidate_priorities = _paired_candidate_priorities(on_worlds, step_perm_seed)
    if c0_gate_cache is None:
        c0_gate_cache = {}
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
    k2_tape_segments = []
    cur_tape_events: List[Tuple[Dict[str, Any], Optional[int], Optional[np.ndarray]]] = []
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
    c0_auth = NativeProgC0AuthorityAdapter() if mode == "Continual" else None
    last_cver: Optional[str] = None

    n_non_reused_steps = 0
    n_solved_steps = 0
    sum_verif_calls = 0
    sum_cand_evals = 0
    hps: List[float] = []
    lps: List[float] = []
    retention_violations = 0
    false_prunings = 0

    unauthorized_prunings = 0
    future_leakage = 0
    audited_prunings = 0
    total_stale_refits = 0
    total_reuse_hits = 0
    total_exogenous_steps = 0
    reused_steps = 0
    parity_candidates = 0
    expected_clock = 0
    for w_idx, world in enumerate(on_worlds):
        if mode == "Reset":
            total_stale_refits += getattr(learner, "stale_refits", 0)
            total_reuse_hits += getattr(learner, "reuse_hits", 0)
            c0_auth = NativeProgC0AuthorityAdapter()
            last_cver = None
            expected_clock = 0
            # Reset online learner memory to frozen offline archive; task state `ProgTheoryState` starts identically empty!
            learner, k2_replay = _init_fresh_from_offline()

        state = adapter.new_state()
        previous_step = None
        for b_idx, batch in enumerate(world.batches):
            total_exogenous_steps += 1
            if previous_step is not None and batch.step_index <= previous_step:
                future_leakage += 1
            previous_step = batch.step_index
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
                reused_steps += 1
                retention_violations += adapter.audit_retention(state)
                continue

            # 2. Public context extraction (billed explicitly!) + eligibility
            tc1 = time.perf_counter()
            ctx = prog_extract_public_context(state, batch)
            elig = [a for a in PROG_ACTIONS if prog_is_eligible(state, batch, a)]
            costs["public_ctx_and_incumbent_eval_ms"] += (time.perf_counter() - tc1) * 1e3
            n_non_reused_steps += 1
            if not elig:
                continue

            # 3. Trusted Native C0 screening & immutable context-bound certificate issuance
            scope_id = make_immutable_scope_id(f"w{w_idx}_s{b_idx}_{batch.domain_id}", state, batch)
            chk_us_before = c0_auth.screener.costs.proof_check_cpu_us
            ts0 = time.perf_counter()
            verdicts, issued_certs = c0_auth.screen_and_certify_scope(scope_id, state, batch, elig)
            issued = {c.cert_id: c for c in issued_certs}
            unref: List[CertifiedAction] = []
            refuted_list: List[CertifiedAction] = []
            for a in elig:
                ref_flag, cert_id = c0_auth.is_hard_refuted(
                    scope_id, batch.contract_version, a, state=state, batch=batch, candidate_cert_ids=issued
                )
                if not ref_flag:
                    unref.append(a)
                else:
                    refuted_list.append(a)
                    cert = issued.get(cert_id)
                    if (
                        cert_id is None or cert is None or scope_id not in cert.scope_ids
                        or cert.contract_version != batch.contract_version or cert.predicate is None
                        or not evaluate_canonical_predicate(cert.predicate, a.digest)
                    ):
                        unauthorized_prunings += 1
                    elif audit_c0_soundness:
                        verified, verified_id = c0_auth.auth_store.is_hard_refuted(
                            scope_id, batch.contract_version, a.digest, state=state, batch=batch,
                            candidate_cert_ids=(cert_id,),
                        )
                        unauthorized_prunings += int(not verified or verified_id != cert_id)
            ts_dt_ms = (time.perf_counter() - ts0) * 1e3
            chk_dt_ms = (c0_auth.screener.costs.proof_check_cpu_us - chk_us_before) / 1e3
            costs["proof_check_ms"] += chk_dt_ms
            costs["abstract_interp_and_c0_screen_ms"] += max(0.0, ts_dt_ms - chk_dt_ms)

            # Separate non-timed soundness check when audit_c0_soundness=True (NEVER active during timed wall runs!)
            if audit_c0_soundness:
                audited_prunings += len(refuted_list)
                false_prunings += _audit_c0_refutations(state, batch, refuted_list, c0_gate_cache)

            if not unref:
                continue

            unref_set = set(unref)
            unref = [a for a in candidate_priorities[w_idx, b_idx] if a in unref_set]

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
                if arm == "NoLearn_C0_RandomOrder":
                    chosen_pos = 0
                elif arm == "NoLearn_C0_OriginalOrder":
                    chosen_pos = min(range(len(rem_idxs)), key=lambda j: _ORIGINAL_ACTION_RANK[unref[rem_idxs[j]]])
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
                        parity_candidates += len(X_rem)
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
                agg = getattr(learner, "aggregator", None)
                if agg is not None and agg.current_step != expected_clock:
                    future_leakage += 1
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
                            cur_tape_events.append((ev, chosen_pos, X_rem))
                elif isinstance(learner, FlatBernoulliBankControl):
                    assert per_exp_rem is not None
                    chosen_exp_p = {bid: float(arr[chosen_pos]) for bid, arr in per_exp_rem.items()}
                    learner.observe_queried(rec, chosen_exp_p, is_offline=False)
                costs["model_fit_and_score_ms"] += (time.perf_counter() - tm1) * 1e3
                expected_clock += 1
                if agg is not None and agg.current_step != expected_clock:
                    future_leakage += 1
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

        agg = getattr(learner, "aggregator", None)
        if agg is not None and agg.current_step != expected_clock:
            future_leakage += 1
        hp, lp = adapter.evaluate_probes(state, world)
        hps.append(float(hp))
        lps.append(float(lp))

    total_wall_ms = (time.perf_counter() - t_wall0) * 1e3

    # Both representations reconstruct their own weights and posteriors from the same
    # event IDs, query positions and candidate matrices. Neither performs BF discovery.
    def time_tape_replay(native_dag: bool) -> float:
        start = time.perf_counter()
        for ledger, rho, tau, events in k2_tape_segments:
            if native_dag:
                replay = NativeBernoulliALDDLearner(replay_ledger=ledger, rho_root=rho, tau_0=tau)
            else:
                replay = NativeK2IndependentFlatReplay(ledger, rho_root=rho, tau_0=tau)
            for ev, chosen_pos, x_mat in events:
                exp_p = None
                if x_mat is not None:
                    per_exp = replay.predict_candidates(x_mat)[1]
                    exp_p = {bid: float(ps[chosen_pos]) for bid, ps in per_exp.items()}
                replay.apply_event(ev, per_exp_prob=exp_p)
        return (time.perf_counter() - start) * 1e3

    aldd_tape_replay_ms = time_tape_replay(True) if k2_tape_segments else None
    k2_tape_replay_ms = time_tape_replay(False) if k2_tape_segments else None
    solve_rate = float(n_solved_steps / max(1, n_non_reused_steps))
    return {
        "arm": arm,
        "mode": mode,
        "solve_at_B": solve_rate,
        "total_exogenous_steps": total_exogenous_steps,
        "reused_steps": reused_steps,
        "reuse_rate": reused_steps / total_exogenous_steps if total_exogenous_steps else None,
        "J_all": (reused_steps + n_solved_steps) / total_exogenous_steps if total_exogenous_steps else None,
        "n_solved_steps": int(n_solved_steps),
        "n_non_reused_steps": int(n_non_reused_steps),
        "mean_hp": float(np.mean(hps)) if hps else 0.0,
        "mean_lp": float(np.mean(lps)) if lps else 0.0,
        "sum_verif_calls": int(sum_verif_calls),
        "sum_cand_evals": int(sum_cand_evals),
        "false_prunings": false_prunings if audit_c0_soundness else None,
        "audited_prunings": audited_prunings,
        "unauthorized_prunings": unauthorized_prunings,
        "future_leakage": future_leakage,
        "retention_violations": int(retention_violations),
        "stale_posterior_refits": total_stale_refits + getattr(learner, "stale_refits", 0),
        "reuse_hits": total_reuse_hits + getattr(learner, "reuse_hits", 0),
        "k2_max_all_cand_prob_diff": float(k2_max_all_cand_diff) if parity_candidates else None,
        "aldd_tape_replay_ms": aldd_tape_replay_ms,
        "k2_tape_replay_ms": k2_tape_replay_ms,
        "costs_ms": {**costs, "total_end_to_end_wall_ms": float(total_wall_ms)},
    }


def _paired_summary(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    diffs = [float(a) - float(b) for a, b in zip(xs, ys)]
    if not all(math.isfinite(value) for value in diffs):
        raise ValueError("Paired differences must be finite")
    n = len(diffs)
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    tcrit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    ci = [mean - tcrit * se, mean + tcrit * se]
    if not all(math.isfinite(bound) for bound in ci):
        raise ValueError("Paired confidence bounds must be finite")
    p = float(2.0 * scipy_stats.t.sf(abs(mean / se), df=n - 1)) if se else float(mean == 0.0)
    return {"n": n, "mean": mean, "sd": sd, "ci95": ci, "p_two_sided": p}


def _valid_block_series(values: Any, n: int, *, positive: bool = False) -> bool:
    if isinstance(values, np.ndarray) and values.ndim != 1:
        return False
    return (
        isinstance(values, (list, tuple, np.ndarray))
        and len(values) == n
        and all(isinstance(v, (float, np.floating)) and math.isfinite(v)
                and (not positive or v > 0.0) for v in values)
    )


def evaluate_g2_1_exit_matrix(
    per_block_macro_cont: Optional[Dict[str, List[float]]] = None,
    per_block_macro_reset: Optional[Dict[str, List[float]]] = None,
    per_block_cost_cont: Optional[Dict[str, List[float]]] = None,
    per_block_t3_cont: Optional[Dict[str, List[float]]] = None,
    safety_summary: Optional[Dict[str, Any]] = None,
    *,
    per_block_k2_rep_cost_ratio: Optional[List[float]] = None,
    confirmatory: bool = False,
    block_seeds: Optional[Sequence[int]] = None,
    regimes: Optional[Sequence[str]] = None,
    arms: Optional[Sequence[str]] = None,
    n_off: Optional[int] = None,
    n_on: Optional[int] = None,
    manifest_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply the frozen paired-block gates only to a complete, verified set of tracks."""
    primary = "ALDD_DAG_LCAComputeOnly"
    frozen = "Frozen_SignedPrior_plus_C0"
    gates = G2_1_MANIFEST["pre_registered_confirmatory_decision_and_exit_matrix"]
    safety_gate = gates["gate_G2_1_0_safety_and_parity"]
    stat_gate = gates["gate_G2_1_1_statistical_structure_path"]
    comp_gate = gates["gate_G2_1_2_computational_structure_path"]
    close_gate = gates["close_independent_aldd_claim"]
    cohort = G2_1_MANIFEST["seed_namespaces_and_sample_size"]["g2_1_confirmation_seeds_SEALED"]
    counters = ("false_prunings", "unauthorized_prunings", "future_leakage",
                "retention_violations", "stale_posterior_refits")
    k2_diff = _safe_bounded_finite_float(
        safety_summary.get("k2_max_all_cand_prob_diff") if isinstance(safety_summary, dict) else None,
        lo=0.0,
        hi=float(safety_gate["k2_max_all_candidate_prob_diff_max"]),
    )
    if not (
        isinstance(safety_summary, dict)
        and all(type(safety_summary.get(k)) is int and safety_summary[k] == 0 for k in counters)
        and k2_diff is not None
    ):
        return {"terminal_outcome": "STOP_SAFETY_FAILURE", "safety_ok": False, "contrasts": {}}

    invalid = {"terminal_outcome": "INVALID_OR_INCOMPLETE_INPUT", "safety_ok": True, "contrasts": {}}
    if confirmatory:
        lo_c, hi_c = int(cohort["start"]), int(cohort["end_inclusive"])
        if (
            not isinstance(block_seeds, (list, tuple))
            or any(isinstance(s, bool) or not isinstance(s, Integral) for s in block_seeds)
            or len(block_seeds) != cohort["planned_n_blocks"]
            or len(set(int(s) for s in block_seeds)) != cohort["planned_n_blocks"]
            or tuple(sorted(int(s) for s in block_seeds)) != tuple(range(lo_c, hi_c + 1))
            or not isinstance(regimes, (list, tuple))
            or any(type(r) is not str for r in regimes)
            or len(regimes) != len(G2_1_ALL_REGIMES)
            or tuple(regimes) != G2_1_ALL_REGIMES
            or not isinstance(arms, (list, tuple))
            or any(type(a) is not str for a in arms)
            or len(arms) != len(G2_1_TIMED_ARMS)
            or len(set(arms)) != len(G2_1_TIMED_ARMS)
            or set(arms) != set(G2_1_TIMED_ARMS)
            or type(n_off) is not int or type(n_on) is not int
            or (n_off, n_on) != (_BENCHMARK["worlds_per_block"]["n_off"], _BENCHMARK["worlds_per_block"]["n_on"])
            or manifest_sha256 != G2_1_MANIFEST_SHA256
        ):
            return invalid
    if not isinstance(per_block_macro_cont, dict):
        return invalid
    primary_scores = per_block_macro_cont.get(primary)
    if not isinstance(primary_scores, (list, tuple, np.ndarray)) or (
        isinstance(primary_scores, np.ndarray) and primary_scores.ndim != 1
    ):
        return invalid
    n = len(primary_scores)
    if (n < 2 or (confirmatory and n != cohort["planned_n_blocks"])
            or not _valid_block_series(per_block_k2_rep_cost_ratio, n, positive=True)):
        return invalid
    primary_arms = {primary, *G2_1_PRIMARY_COMPARATORS}
    allowed_track_arms = set(G2_1_TIMED_ARMS)
    for track, required_arms, positive in (
        (per_block_macro_cont, primary_arms, False),
        (per_block_macro_reset, primary_arms, False),
        (per_block_cost_cont, primary_arms, True),
        (per_block_t3_cont, primary_arms | {frozen}, False),
    ):
        if (not isinstance(track, dict) or not required_arms.issubset(track)
                or (confirmatory and not set(track).issubset(allowed_track_arms))
                or not all(_valid_block_series(values, n, positive=positive) for values in track.values())):
            return invalid

    def continual_gain(arm: str) -> List[float]:
        return [float(c) - float(r) for c, r in zip(per_block_macro_cont[arm], per_block_macro_reset[arm])]

    contrasts: Dict[str, Any] = {}
    aldd_gain = continual_gain(primary)
    zeros = [0.0] * n
    try:
        for comp in G2_1_PRIMARY_COMPARATORS:
            ratios = [float(a) / float(b) for a, b in zip(per_block_cost_cont[primary], per_block_cost_cont[comp])]
            contrasts[comp] = {
                "continual_solve_diff": _paired_summary(primary_scores, per_block_macro_cont[comp]),
                "paired_reuse_did": _paired_summary(aldd_gain, continual_gain(comp)),
                "total_cost_ratio_aldd_over_comp": _paired_summary(ratios, zeros),
            }
        k2_cost = _paired_summary(per_block_k2_rep_cost_ratio, zeros)
        contrasts["K2_representation_cost_ratio"] = k2_cost
        t3_m10 = _paired_summary(per_block_t3_cont[primary], per_block_t3_cont["M10_Dynamic_Global"])
        t3_frozen = _paired_summary(per_block_t3_cont[primary], per_block_t3_cont[frozen])
    except (OverflowError, ValueError):
        # Even finite inputs can produce a non-representable paired ratio or confidence bound.
        return invalid
    contrasts["T3_scope_mismatch_vs_M10"] = t3_m10
    contrasts["T3_scope_mismatch_vs_Frozen_SignedPrior_plus_C0"] = t3_frozen
    t3_lcb = min(t3_m10["ci95"][0], t3_frozen["ci95"][0])

    # Holm's step-down adjustment for the four individual continual Solve@B claims.
    comparators = G2_1_PRIMARY_COMPARATORS
    ordered = sorted(comparators, key=lambda c: contrasts[c]["continual_solve_diff"]["p_two_sided"])
    adjusted = 0.0
    for rank, comp in enumerate(ordered):
        raw_p = contrasts[comp]["continual_solve_diff"]["p_two_sided"]
        adjusted = max(adjusted, min(1.0, (len(ordered) - rank) * raw_p))
        contrasts[comp]["p_holm_4"] = adjusted

    solves = [contrasts[c]["continual_solve_diff"] for c in comparators]
    costs = [contrasts[c]["total_cost_ratio_aldd_over_comp"] for c in comparators]
    stat_pass_all = (
        t3_lcb > stat_gate["require_scope_mismatch_T3_ni_lcb_gt_pp"] / 100.0
        and all(s["mean"] >= stat_gate["min_point_gain_solve_pp"] / 100.0 and s["ci95"][0] > 0.0
                for s in solves)
        and all(contrasts[c]["paired_reuse_did"]["ci95"][0] > 0.0
                for c in stat_gate["require_continual_reuse_did_lcb_gt_zero_vs"])
    )
    ni_pass_all = (
        t3_lcb > comp_gate["require_scope_mismatch_T3_ni_lcb_gt_pp_vs_M10_and_Frozen_SignedPrior"] / 100.0
        and all(s["ci95"][0] > comp_gate["require_solve_ni_one_sided_lcb_gt_pp_vs_all_primary"] / 100.0
                for s in solves)
    )
    comp_pass = (
        ni_pass_all and all(s["ci95"][1] < comp_gate["require_total_cost_ratio_ucb_lt"] for s in costs)
        and k2_cost["ci95"][1] < comp_gate["require_k2_representation_cost_ratio_ucb_lt"]
    )
    best_primary_comp = max(comparators, key=lambda c: float(np.mean(per_block_macro_cont[c])))
    best_comp_ucb = contrasts[best_primary_comp]["continual_solve_diff"]["ci95"][1]
    any_inferior = any(s["ci95"][1] < close_gate["any_primary_inferiority_diff_ucb_lt"] for s in solves)
    total_cost_lcb_ge_080 = any(s["ci95"][0] >= close_gate["any_primary_total_wall_cost_ratio_lcb_ge"]
                                for s in costs)

    if stat_pass_all:
        outcome = "QUALIFIED_STATISTICAL_STRUCTURE"
    elif comp_pass:
        outcome = "QUALIFIED_COMPUTATIONAL_STRUCTURE"
    elif (any_inferior or best_comp_ucb < close_gate["best_primary_solve_diff_ucb_lt"]) and total_cost_lcb_ge_080:
        outcome = "CLOSE_INDEPENDENT_ALDD_CLAIM"
    else:
        outcome = "INCONCLUSIVE_CLOSE_FIXED_BUDGET"
    return {
        "terminal_outcome": outcome,
        "safety_ok": True,
        "stat_path_passed": stat_pass_all,
        "comp_path_passed": comp_pass,
        "best_primary_comp": best_primary_comp,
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
    block_seeds, regimes, arms = tuple(block_seeds), tuple(regimes), tuple(arms)
    if not block_seeds or any(isinstance(s, bool) or not isinstance(s, Integral) for s in block_seeds):
        raise ValueError("block_seeds must be a nonempty sequence of integer seeds")
    block_seeds = tuple(int(s) for s in block_seeds)
    lo_c, hi_c = G2_1_SEALED_CONFIRM_RANGE
    is_confirmation_run = any(lo_c <= s <= hi_c for s in block_seeds)
    if is_confirmation_run and allow_confirmation_seeds is not True:
        raise PermissionError(f"Confirmation seeds [{lo_c}, {hi_c}] are LOCKED")
    if len(set(block_seeds)) != len(block_seeds):
        raise ValueError("Repeated block seeds cannot count as independent blocks")
    if not regimes or len(set(regimes)) != len(regimes) or set(regimes) - set(G2_1_ALL_REGIMES):
        raise ValueError("Expected distinct native G2-1 regimes")
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(G2_1_TIMED_ARMS):
        raise ValueError("Expected distinct native G2-1 timed arms")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in (n_off, n_on)):
        raise ValueError("World counts must be nonnegative integers")
    if is_confirmation_run and (
        tuple(sorted(block_seeds)) != tuple(range(lo_c, hi_c + 1))
        or regimes != G2_1_ALL_REGIMES
        or not set(G2_1_TIMED_ARMS) <= set(arms)
        or (n_off, n_on) != (_BENCHMARK["worlds_per_block"]["n_off"], _BENCHMARK["worlds_per_block"]["n_on"])
    ):
        raise ValueError("Confirmation requires the complete frozen cohort, regimes, arms and world counts")

    adapter = FamilyAdapter("prog")
    primary = G2_1_MANIFEST["primary_candidate"]
    per_block_results: List[Dict[str, Any]] = []
    safety_tot = {
        "false_prunings": 0,
        "unauthorized_prunings": 0,
        "future_leakage": 0,
        "retention_violations": 0,
        "stale_posterior_refits": 0,
    }
    parity_diffs = []
    macro_cont: Dict[str, List[float]] = {a: [] for a in arms}
    macro_reset: Dict[str, List[float]] = {a: [] for a in arms}
    cost_cont: Dict[str, List[float]] = {a: [] for a in arms}
    t3_cont: Dict[str, List[float]] = {a: [] for a in arms}
    k2_rep_ratios: List[float] = []
    discovery_ratios: List[float] = []
    all_off_world_digs: Set[str] = set()
    all_on_world_digs: Set[str] = set()
    all_off_batch_digs: Set[str] = set()
    all_on_batch_digs: Set[str] = set()
    world_to_batch_digs: Dict[str, Set[str]] = {}

    for bseed in block_seeds:
        block_rec: Dict[str, Any] = {"block_seed": bseed, "regimes": {}}
        gate_cache: Dict[Tuple[str, str, str], bool] = {}
        aldd_rep_ms = k2_rep_ms = discovery_ms = 0.0
        valid_replay_cells = 0

        for r_idx, reg in enumerate(regimes):
            off_ws, on_ws, budget = generate_stage3_native_prog_stream(bseed, reg, n_off=n_off, n_on=n_on)
            for w in off_ws:
                wd = adapter.world_observation_digest(w)
                bds = set(adapter.world_batch_digests(w))
                all_off_world_digs.add(wd)
                all_off_batch_digs.update(bds)
                world_to_batch_digs.setdefault(wd, set()).update(bds)
            for w in on_ws:
                wd = adapter.world_observation_digest(w)
                bds = set(adapter.world_batch_digests(w))
                all_on_world_digs.add(wd)
                all_on_batch_digs.update(bds)
                world_to_batch_digs.setdefault(wd, set()).update(bds)
            off_logs = collect_step1_offline_archive(
                adapter, off_ws, budget_per_step=36, corrupt_mode="none", seed=bseed * 131 + r_idx
            )
            verify_step1_archive_contract(adapter, off_logs)
            perm_seed = bseed * 7919 + r_idx * 97
            stream_args = dict(
                adapter=adapter, off_logs=off_logs, on_worlds=on_ws, budget_per_step=budget,
                step_perm_seed=perm_seed, candidate_priorities=_paired_candidate_priorities(on_ws, perm_seed),
            )

            reg_rec: Dict[str, Any] = {"budget": budget, "Reset": {}, "Continual": {}}
            for mode in ("Reset", "Continual"):
                for arm in arms:
                    res = run_g2_1_arm_stream(
                        arm, mode, **stream_args, verify_k2_parity=False, audit_c0_soundness=False,
                    )
                    # Re-execute this deterministic trajectory outside the billed run. Only this
                    # verifier sees gate outcomes for unqueried candidates, cached per exact context.
                    audit = run_g2_1_arm_stream(
                        arm, mode, **stream_args, verify_k2_parity=(arm == primary),
                        audit_c0_soundness=True, c0_gate_cache=gate_cache,
                    )
                    res["false_prunings"] = audit.get("false_prunings")
                    res["audited_prunings"] = audit.get("audited_prunings")
                    for field in ("false_prunings", "unauthorized_prunings", "future_leakage",
                                  "retention_violations", "stale_posterior_refits"):
                        rv = res.get(field)
                        av = audit.get(field)
                        if field == "false_prunings":
                            valid_cell = type(av) is int and av >= 0
                            if not valid_cell:
                                res[field] = None
                                safety_tot[field] = None
                            elif safety_tot[field] is not None:
                                safety_tot[field] += av
                        else:
                            valid_cell = type(rv) is int and rv >= 0 and type(av) is int and av >= 0
                            if not valid_cell:
                                res[field] = None
                                safety_tot[field] = None
                            else:
                                merged = max(rv, av)
                                res[field] = merged
                                if safety_tot[field] is not None:
                                    safety_tot[field] += merged

                    if arm == primary:
                        for field in ("k2_max_all_cand_prob_diff", "aldd_tape_replay_ms", "k2_tape_replay_ms"):
                            res[field] = audit.get(field)
                        parity_diffs.append(audit.get("k2_max_all_cand_prob_diff"))
                        aldd_time = _safe_bounded_finite_float(audit.get("aldd_tape_replay_ms"), lo=0.0)
                        k2_time = _safe_bounded_finite_float(audit.get("k2_tape_replay_ms"), lo=0.0)
                        live_fit_ms = res["costs_ms"]["model_fit_and_score_ms"] + res["costs_ms"]["structure_discover_and_maint_ms"]
                        if aldd_time is not None and k2_time is not None and aldd_time > 0.0 and k2_time > 0.0:
                            res["aldd_discovery_plus_fit_over_k2_replay"] = live_fit_ms / k2_time
                            if reg in G2_1_PRIMARY_MACRO_REGIMES and mode == "Continual":
                                valid_replay_cells += 1
                                aldd_rep_ms += aldd_time
                                k2_rep_ms += k2_time
                                discovery_ms += live_fit_ms
                    reg_rec[mode][arm] = res
            block_rec["regimes"][reg] = reg_rec

        block_rec["unique_c0_gate_audits"] = len(gate_cache)
        if valid_replay_cells == len(set(regimes).intersection(G2_1_PRIMARY_MACRO_REGIMES)) and k2_rep_ms > 0:
            k2_rep_ratios.append(aldd_rep_ms / k2_rep_ms)
            discovery_ratios.append(discovery_ms / k2_rep_ms)
        for arm in arms:
            primary_cells = [block_rec["regimes"][r] for r in regimes if r in G2_1_PRIMARY_MACRO_REGIMES]
            if primary_cells:
                macro_cont[arm].append(float(np.mean([c["Continual"][arm]["solve_at_B"] for c in primary_cells])))
                macro_reset[arm].append(float(np.mean([c["Reset"][arm]["solve_at_B"] for c in primary_cells])))
                cost_cont[arm].append(sum(c["Continual"][arm]["costs_ms"]["total_end_to_end_wall_ms"] for c in primary_cells))
            t3 = block_rec["regimes"].get(_BENCHMARK["scope_mismatch_noninferiority_regime"])
            if t3 is not None:
                t3_cont[arm].append(t3["Continual"][arm]["solve_at_B"])
        per_block_results.append(block_rec)

    overlap_world_digs = all_off_world_digs & all_on_world_digs
    overlap_batch_digs = all_off_batch_digs & all_on_batch_digs
    unrepresented_overlap_worlds = sum(
        1 for wd in overlap_world_digs if not (world_to_batch_digs.get(wd, set()) & overlap_batch_digs)
    )
    cross_stream_overlaps = len(overlap_batch_digs) + unrepresented_overlap_worlds
    if safety_tot["future_leakage"] is not None:
        safety_tot["future_leakage"] += cross_stream_overlaps

    k2_tol = float(
        G2_1_MANIFEST["pre_registered_confirmatory_decision_and_exit_matrix"][
            "gate_G2_1_0_safety_and_parity"
        ]["k2_max_all_candidate_prob_diff_max"]
    )
    parsed_parity: List[Optional[float]] = []
    for d in parity_diffs:
        v = _safe_bounded_finite_float(d, lo=0.0)
        if v is not None and d > k2_tol and v <= k2_tol:
            v = math.nextafter(k2_tol, math.inf)
        parsed_parity.append(v)
    if parsed_parity and all(v is not None for v in parsed_parity):
        safety_tot["k2_max_all_cand_prob_diff"] = float(max(parsed_parity))
    else:
        safety_tot["k2_max_all_cand_prob_diff"] = None

    def mean_or_none(values: Sequence[float]) -> Optional[float]:
        return float(np.mean(values)) if values else None

    summary_by_arm: Dict[str, Any] = {}
    for arm in arms:
        did_arm = [c - r for c, r in zip(macro_cont[arm], macro_reset[arm])]
        summary = {
            "macro_continual_solve_mean": mean_or_none(macro_cont[arm]),
            "macro_reset_solve_mean": mean_or_none(macro_reset[arm]),
            "continual_minus_reset_mean": mean_or_none(did_arm),
            "macro_continual_total_wall_ms_mean": mean_or_none(cost_cont[arm]),
            "t3_continual_solve_mean": mean_or_none(t3_cont[arm]),
            "per_block_macro_cont": macro_cont[arm],
            "per_block_macro_reset": macro_reset[arm],
            "per_block_cost_cont": cost_cont[arm],
            "per_block_t3_cont": t3_cont[arm],
        }
        for mode in ("Reset", "Continual"):
            cells = [
                data[mode][arm] for block in per_block_results for reg, data in block["regimes"].items()
                if reg in G2_1_PRIMARY_MACRO_REGIMES
            ]
            total = sum(c["total_exogenous_steps"] for c in cells)
            reused = sum(c["reused_steps"] for c in cells)
            solved = sum(c["n_solved_steps"] for c in cells)
            rates_defined = bool(cells) and all(c["total_exogenous_steps"] > 0 for c in cells)
            summary["macro_" + mode.lower()] = {
                "total_exogenous_steps": total,
                "reused_steps": reused,
                "n_solved_steps": solved,
                "reuse_rate": reused / total if total else None,
                "J_all": (reused + solved) / total if total else None,
                "equal_regime_mean_reuse_rate": float(np.mean([c["reuse_rate"] for c in cells])) if rates_defined else None,
                "equal_regime_mean_J_all": float(np.mean([c["J_all"] for c in cells])) if rates_defined else None,
            }
        summary_by_arm[arm] = summary

    exit_eval = evaluate_g2_1_exit_matrix(
        macro_cont, macro_reset, cost_cont, t3_cont, safety_tot,
        per_block_k2_rep_cost_ratio=k2_rep_ratios,
        confirmatory=is_confirmation_run,
        block_seeds=block_seeds,
        regimes=regimes,
        arms=arms,
        n_off=int(n_off),
        n_on=int(n_on),
        manifest_sha256=G2_1_MANIFEST_SHA256,
    )
    return {
        "protocol": "ALDD_v2_4_Gate2_G2_1_NativeProg_DualMode",
        "manifest_sha256": G2_1_MANIFEST_SHA256,
        "is_confirmation_run": is_confirmation_run,
        "terminal_outcome": exit_eval["terminal_outcome"] if is_confirmation_run else "DEV_NONCONFIRMATORY_ONLY",
        ("exit_matrix_evaluation" if is_confirmation_run else "dev_diagnostic_exit_preview"): exit_eval,
        "block_seeds": list(block_seeds),
        "regimes": list(regimes),
        "arms": list(arms),
        "n_off": int(n_off),
        "n_on": int(n_on),
        "safety_summary": safety_tot,
        "summary_by_arm": summary_by_arm,
        "per_block_k2_rep_cost_ratio": k2_rep_ratios,
        "aldd_discovery_plus_fit_over_k2_replay": discovery_ratios,
        "per_block_results": per_block_results,
    }
