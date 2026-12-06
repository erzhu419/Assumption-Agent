"""DPDT v2 Kernel — Scoped Bidirectional Knowledge Transport for Hegel Machine.

Implements the frozen DPDT v2 contract (`docs/DPDT_V2_SCOPED_TRANSPORT_SPEC.md`) satisfying:
  - G0-1: Exact joint positive + negative CNF version-space inference (zero 3-list information loss).
  - G0-2: Strict label-target & evidence-quantifier separation (execution failure != candidate infeasibility).
  - G0-3: Strictly directional Positive Transport (F_s(x) <= F_t(T_e(x))) vs Negative Transport
          (F_t(T_e(x)) <= F_s(x)), verified and invalidated independently.
  - G0-4: Explicit MODEL_INADEQUATE / CONTRADICTORY_EVIDENCE state on empty VS; proposed_guards never auto-lock.
  - G0-5: Global unique `evidence_id` deduplication (zero likelihood double-counting across citing nodes).
  - G0-6: Transitive version & dependency invalidation before pruning commit.
  - G0-7: Proof-Preservation Firewall separating empirical relaxations/beliefs from Tier-4 C0 CertifiedJudgment
          and ScaleMap.verified_scale_discards.
  - G0-8: Exact step-by-step prediction & acquisition equivalence between ScopedTransportGraph (`Tree`)
          and `FlatEquivalentEngine` (`Flat-Equivalent`), isolating incremental-maintenance cost cleanly.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import heapq
import itertools
import json
import math
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from .certified_refutation_screen import (
    CHECKER_SEMANTIC_VERSION,
    CertifiedRefutationScreener,
    ProofProvider,
    RefutationVerdict,
)

# ---------------------------------------------------------------------------
# §2.1 Typed Label Targets & Evidence Quantifiers (G0-2)
# ---------------------------------------------------------------------------

LabelTarget = Literal[
    "fixed_execution_success",
    "candidate_exists_success",
    "policy_success_probability",
]

EvidenceKind = Literal[
    "positive_execution_witness",
    "negative_execution_witness",
    "exhaustive_candidate_failure",
    "checked_universal_refutation",
    "checked_region_implication",
]

TransportStatus = Literal[
    "UNVERIFIED",
    "EMPIRICALLY_SUPPORTED",
    "CERTIFIED",
    "REFUTED",
    "STALE",
]

ContradictionState = Literal[
    "OK",
    "MODEL_INADEQUATE",
    "CONTRADICTORY_EVIDENCE",
]


def _canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


# ---------------------------------------------------------------------------
# §2.2 Five Core Schema Objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvidenceRecord:
    """Global deduplicated evidence record (G0-2, G0-5)."""

    evidence_id: str
    source_group_id: str
    scope_key: str
    contract_digest: str
    observation_digest: str
    basis_version: int
    learning_target: LabelTarget
    evidence_kind: EvidenceKind
    x_key: Tuple[Any, ...]
    predicate_values: Tuple[Tuple[str, Optional[bool]], ...]
    observed_result: int  # 1 or 0
    proof_ref: Optional[str] = None
    dependency_refs: Tuple[str, ...] = ()

    def predicate_dict(self) -> Dict[str, Optional[bool]]:
        return dict(self.predicate_values)

    def is_valid_candidate_feasibility_label(self) -> bool:
        """Return True iff this record legally establishes candidate-level F(s, C, a) in {0, 1}.

        G0-2 invariant:
          - Positive execution witness at any theta_0 establishes existential F = 1.
          - Single negative_execution_witness at theta_0 NEVER establishes all-theta F = 0!
          - Only exhaustive_candidate_failure or checked_universal_refutation establishes F = 0.
        """
        if self.learning_target == "fixed_execution_success":
            return True
        if self.observed_result == 1:
            return self.evidence_kind in {
                "positive_execution_witness",
                "checked_region_implication",
            }
        # observed_result == 0 for candidate_exists_success:
        return self.evidence_kind in {
            "exhaustive_candidate_failure",
            "checked_universal_refutation",
            "checked_region_implication",
        }


@dataclass(frozen=True)
class CertifiedJudgment:
    """Layer-1 safety judgment; ONLY minted by verified C0 checkers (G0-6, G0-7)."""

    proposition: str
    quantifier: Literal["pointwise_candidate_all_theta", "universal_region_implication"]
    actual_contract_digest: str
    candidate_digest: str
    parameter_domain_digest: str
    scope_key: str
    proof_ref: str
    transitive_dependency_refs: Tuple[str, ...]
    authorization_epoch: int
    verdict_status: Literal["REFUTED", "CERTIFIED_IMPLICATION"] = "REFUTED"


@dataclass
class TransportRelation:
    """Strictly directional cross-scope transport relation (G0-3).

    Positive Transport: forall x in D_e, F_s(x) <= F_t(T_e(x))
    Negative Transport: forall x in D_e, F_t(T_e(x)) <= F_s(x)
    """

    relation_id: str
    source_scope: str
    target_scope: str
    semantic_map_name: str
    applicability_scope: str
    observation_compatibility: bool = True
    contract_compatibility: bool = True
    positive_transport_status: TransportStatus = "UNVERIFIED"
    negative_transport_status: TransportStatus = "UNVERIFIED"
    positive_witness_refs: List[str] = field(default_factory=list)
    negative_witness_refs: List[str] = field(default_factory=list)
    positive_refutation_refs: List[str] = field(default_factory=list)
    negative_refutation_refs: List[str] = field(default_factory=list)
    checked_positive_implication_ref: Optional[str] = None
    checked_negative_implication_ref: Optional[str] = None
    transitive_dependencies: Tuple[Tuple[str, int], ...] = ()  # ((scope_or_contract_id, epoch), ...)
    revision_epoch: int = 1

    def observe_transport_pivot(
        self,
        *,
        y_source: int,
        y_target: int,
        witness_ref: str,
        target_labels_valid: bool = True,
    ) -> Dict[str, str]:
        """Update directional transport statuses according to §3.2 truth table.

        (1, 1): local support for Positive Transport (does NOT certify!)
        (0, 0): local support for Negative Transport (does NOT certify!)
        (1, 0): refutes Positive Transport ONLY (never validates Negative Transport!)
        (0, 1): refutes Negative Transport ONLY (never validates Positive Transport!)
        """
        if not target_labels_valid or not self.observation_compatibility or not self.contract_compatibility:
            return {"positive": "ignored_incompatible", "negative": "ignored_incompatible"}

        effects: Dict[str, str] = {"positive": "unchanged", "negative": "unchanged"}
        if y_source == 1 and y_target == 1:
            if witness_ref not in self.positive_witness_refs:
                self.positive_witness_refs.append(witness_ref)
            if self.positive_transport_status == "UNVERIFIED":
                self.positive_transport_status = "EMPIRICALLY_SUPPORTED"
                effects["positive"] = "supported"
        elif y_source == 0 and y_target == 0:
            if witness_ref not in self.negative_witness_refs:
                self.negative_witness_refs.append(witness_ref)
            if self.negative_transport_status == "UNVERIFIED":
                self.negative_transport_status = "EMPIRICALLY_SUPPORTED"
                effects["negative"] = "supported"
        elif y_source == 1 and y_target == 0:
            if witness_ref not in self.positive_refutation_refs:
                self.positive_refutation_refs.append(witness_ref)
            self.positive_transport_status = "REFUTED"
            self.checked_positive_implication_ref = None
            effects["positive"] = "refuted"
        elif y_source == 0 and y_target == 1:
            if witness_ref not in self.negative_refutation_refs:
                self.negative_refutation_refs.append(witness_ref)
            self.negative_transport_status = "REFUTED"
            self.checked_negative_implication_ref = None
            effects["negative"] = "refuted"
        return effects

    def mark_stale_if_dependency_changed(self, live_epochs: Dict[str, int]) -> bool:
        """Invalidate directional statuses & checked refs if ANY transitive dependency mutated (G0-6)."""
        for dep_id, pinned_epoch in self.transitive_dependencies:
            if live_epochs.get(dep_id) != pinned_epoch:
                if self.positive_transport_status != "STALE":
                    self.positive_transport_status = "STALE"
                if self.negative_transport_status != "STALE":
                    self.negative_transport_status = "STALE"
                self.checked_positive_implication_ref = None
                self.checked_negative_implication_ref = None
                self.revision_epoch += 1
                return True
        return False


@dataclass(frozen=True)
class ProbeObligation:
    """Explicit active probing or challenge obligation."""

    obligation_id: str
    scope_key: str
    probe_key: Tuple[Any, ...]
    mode: Literal["utility", "explore", "challenge", "bald"]
    challenged_claim_or_relation: str
    competing_explanations: Tuple[str, ...]
    expected_usage_risk_reduction: float
    generation_cost: float
    verification_cost: float
    reachable: bool
    unresolved_reason: Optional[str] = None

    @property
    def total_cost(self) -> float:
        return self.generation_cost + self.verification_cost


@dataclass
class ScopeKnowledgeState:
    """Empirical/version-space knowledge state for a scope node (G0-1, G0-4, G0-7)."""

    node_id: str
    scope_key: str
    predicates: Tuple[str, ...]
    model_epoch: int = 1
    hypothesis_family: str = "monotone_conjunction"
    inference_exactness: Literal["exact", "bounded_committee"] = "exact"
    positive_constraints: Optional[Set[str]] = None  # B_t (None until first positive anchor)
    negative_joint_clauses: List[FrozenSet[str]] = field(default_factory=list)  # CNF clauses E_i
    evidence_refs: List[str] = field(default_factory=list)
    proposed_guards: List[Dict[str, Any]] = field(default_factory=list)
    contradiction_state: ContradictionState = "OK"
    empirical_relaxations: Set[str] = field(default_factory=set)
    # Strictly separated from empirical_relaxations (G0-7): NEVER auto-populated by positive stripping!
    verified_scale_discards: Set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# Global Deduplicated Evidence Ledger (G0-2, G0-5)
# ---------------------------------------------------------------------------

class TypedEvidenceLedger:
    """Stores globally unique EvidenceRecords and enforces quantifier & deduplication invariants."""

    def __init__(self) -> None:
        self._records: Dict[str, EvidenceRecord] = {}
        self._order: List[str] = []

    def add(self, rec: EvidenceRecord) -> bool:
        """Add record if unseen; returns True iff newly added (idempotent on identical evidence_id)."""
        if rec.evidence_id in self._records:
            existing = self._records[rec.evidence_id]
            if existing != rec:
                raise ValueError(f"Conflicting payload for existing evidence_id={rec.evidence_id!r}")
            return False
        self._records[rec.evidence_id] = rec
        self._order.append(rec.evidence_id)
        return True

    def get(self, evidence_id: str) -> EvidenceRecord:
        return self._records[evidence_id]

    def unique_records(self, evidence_ids: Iterable[str]) -> List[EvidenceRecord]:
        """Return deduplicated records in deterministic insertion order (G0-5)."""
        seen: Set[str] = set()
        out: List[EvidenceRecord] = []
        for eid in evidence_ids:
            if eid not in seen and eid in self._records:
                seen.add(eid)
                out.append(self._records[eid])
        return out

    def all_records(self) -> List[EvidenceRecord]:
        return [self._records[eid] for eid in self._order]


# ---------------------------------------------------------------------------
# §3.1 Exact Joint Conjunction Version Space (G0-1, G0-4)
# ---------------------------------------------------------------------------

class ExactConjunctionVersionSpace:
    """Exact noiseless monotone-conjunction version space with joint negative CNF clauses.

    Represents V_t = { R subseteq B_t : forall i, R cap E_i != empty } losslessly.
    Three-list summaries (locked, unpivoted, stripped) are strictly derived views!
    """

    def __init__(self, predicates: Sequence[str]) -> None:
        self.predicates: Tuple[str, ...] = tuple(predicates)
        self.pred_set: FrozenSet[str] = frozenset(self.predicates)
        self.positive_constraints: Optional[Set[str]] = None  # B_t
        self.raw_neg_false_sets: List[FrozenSet[str]] = []
        self.negative_joint_clauses: List[FrozenSet[str]] = []  # E_i = B_t cap false(x_i), minimized
        self.seen_evidence_ids: Set[str] = set()
        self.contradiction_state: ContradictionState = "OK"
        self.proposed_guards: List[Dict[str, Any]] = []
        self.empirical_relaxations: Set[str] = set()
        # Strictly NEVER modified by positive stripping (G0-7)!
        self.verified_scale_discards: Set[str] = set()
        self.model_epoch: int = 1

    def _minimize_clauses(self) -> None:
        """Compute minimal non-dominated negative CNF clauses E_i = B_t cap false(x_i)."""
        universe = self.positive_constraints if self.positive_constraints is not None else set(self.pred_set)
        clauses: List[FrozenSet[str]] = []
        for fset in self.raw_neg_false_sets:
            eff = frozenset(fset & universe)
            if len(eff) == 0:
                self.contradiction_state = "MODEL_INADEQUATE"
                self.negative_joint_clauses = [frozenset()]
                return
            clauses.append(eff)
        # Deduplicate and drop logically dominated supersets (if E_a subseteq E_b, E_b is redundant)
        unique = sorted(set(clauses), key=lambda s: (len(s), sorted(s)))
        minimal: List[FrozenSet[str]] = []
        for c in unique:
            if not any(m.issubset(c) for m in minimal):
                minimal.append(c)
        self.negative_joint_clauses = minimal
        self.contradiction_state = "OK"

    def observe(self, rec: EvidenceRecord) -> bool:
        """Ingest one typed EvidenceRecord; returns True if it updated state."""
        if rec.evidence_id in self.seen_evidence_ids:
            return False  # G0-5 deduplication
        if not rec.is_valid_candidate_feasibility_label():
            return False  # G0-2 quantifier protection: single failed execution cannot falsify candidate!

        pdict = rec.predicate_dict()
        if any(pdict.get(p) is None for p in self.predicates):
            # Exact conjunction VS requires complete observations on tracked basis (partial handled by bounds)
            return False

        self.seen_evidence_ids.add(rec.evidence_id)
        true_set = {p for p in self.predicates if pdict[p] is True}
        false_set = frozenset(p for p in self.predicates if pdict[p] is False)

        if rec.observed_result == 1:
            if self.positive_constraints is None:
                self.positive_constraints = set(true_set)
            else:
                dropped = self.positive_constraints - true_set
                self.empirical_relaxations.update(dropped)
                self.positive_constraints &= true_set
        else:
            self.raw_neg_false_sets.append(false_set)

        self._minimize_clauses()
        return True

    def propose_guard(self, guard_name: str, reason: str, evidence_id: str) -> Dict[str, Any]:
        """Record a Regime-II proposed guard WITHOUT auto-locking it (G0-4)."""
        self.model_epoch += 1
        proposal = {
            "guard_name": guard_name,
            "status": "PROPOSED_UNVALIDATED",
            "reason": reason,
            "trigger_evidence_id": evidence_id,
            "proposed_at_epoch": self.model_epoch,
            "locked": False,
        }
        self.proposed_guards.append(proposal)
        return deepcopy(proposal)

    def is_consistent_conjunction(self, R: FrozenSet[str]) -> bool:
        if self.contradiction_state != "OK":
            return False
        if self.positive_constraints is not None and not R.issubset(self.positive_constraints):
            return False
        return all(len(R & clause) > 0 for clause in self.negative_joint_clauses)

    def in_inner_core_S(self, x: Dict[str, Optional[bool]]) -> Optional[bool]:
        """Exact S_t(x) = bigwedge_{j in B_t} phi_j(x) (None if MODEL_INADEQUATE or no positive anchor)."""
        if self.contradiction_state != "OK" or self.positive_constraints is None:
            return None
        vals = [x.get(p) for p in self.positive_constraints]
        if any(v is False for v in vals):
            return False
        if any(v is None for v in vals):
            return None
        return True

    def in_outer_envelope_G(self, x: Dict[str, Optional[bool]]) -> Optional[bool]:
        """Exact G_t(x) = bigwedge_i (bigvee_{j in E_i} phi_j(x)) (CNF of negative clauses!)."""
        if self.contradiction_state != "OK":
            return None
        has_unknown = False
        for clause in self.negative_joint_clauses:
            cvals = [x.get(p) for p in clause]
            if any(v is True for v in cvals):
                continue
            if any(v is None for v in cvals):
                has_unknown = True
            else:
                return False
        return None if has_unknown else True

    def derived_predicate_status(self) -> Dict[str, FrozenSet[str]]:
        """Derived read-only summary ONLY (never the full inferential state!)."""
        if self.contradiction_state != "OK":
            return {"locked": frozenset(), "unpivoted": frozenset(), "stripped": frozenset()}
        locked = frozenset(next(iter(c)) for c in self.negative_joint_clauses if len(c) == 1)
        if self.positive_constraints is None:
            stripped: FrozenSet[str] = frozenset()
            unpivoted = self.pred_set - locked
        else:
            stripped = self.pred_set - frozenset(self.positive_constraints)
            unpivoted = frozenset(self.positive_constraints) - locked
        return {"locked": locked, "unpivoted": unpivoted, "stripped": stripped}

    def enumerate_version_space(self) -> List[FrozenSet[str]]:
        """Brute-force exact version space for small d (used for G0-1 verification)."""
        if self.contradiction_state != "OK":
            return []
        universe = sorted(self.positive_constraints if self.positive_constraints is not None else self.pred_set)
        out: List[FrozenSet[str]] = []
        for k in range(len(universe) + 1):
            for comb in itertools.combinations(universe, k):
                R = frozenset(comb)
                if all(len(R & clause) > 0 for clause in self.negative_joint_clauses):
                    out.append(R)
        return out


# ---------------------------------------------------------------------------
# §3.1–3.4 Exact Finite Joint Hypothesis Committee (Handles W3, W4, W5 & Noise)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Hypothesis:
    hyp_id: str
    description: str
    eval_fn: Callable[[Dict[str, bool]], int]  # returns 0 or 1 on complete assignment


class JointCommitteeBelief:
    """Exact joint posterior over a finite hypothesis class H (noise-free eta=0 or noisy eta>0).

    Supports:
      - Exact deduplicated Bayesian updating (G0-5),
      - Exact noiseless S_t, G_t and 3-valued UNKNOWN bounds (q^-, q^+),
      - Exact BALD mutual information & Expected Usage-Risk Reduction (`PivotScore_v2`),
      - Usage-Domain Relative Decision Ambiguity A_v & UNIDENTIFIABLE_UNDER_CURRENT_ACCESS (W5),
      - Non-starving 3-mode probing: Utility + Explore + Challenge.
    """

    def __init__(
        self,
        hypotheses: Sequence[Hypothesis],
        *,
        priors: Optional[Dict[str, float]] = None,
        noise_eta: float = 0.0,
    ) -> None:
        if not (0.0 <= noise_eta < 0.5):
            raise ValueError(f"noise_eta must be in [0, 0.5), got {noise_eta}")
        self.hypotheses: Tuple[Hypothesis, ...] = tuple(hypotheses)
        self.hyp_by_id: Dict[str, Hypothesis] = {h.hyp_id: h for h in self.hypotheses}
        self.noise_eta: float = float(noise_eta)
        if priors is None:
            u = 1.0 / len(self.hypotheses)
            self.weights: Dict[str, float] = {h.hyp_id: u for h in self.hypotheses}
        else:
            tot = sum(priors[h.hyp_id] for h in self.hypotheses)
            self.weights = {h.hyp_id: priors[h.hyp_id] / tot for h in self.hypotheses}
        self.seen_evidence_ids: Set[str] = set()
        self.observed_keys: Set[Tuple[Any, ...]] = set()
        self.contradiction_state: ContradictionState = "OK"

    def clone(self) -> "JointCommitteeBelief":
        cp = JointCommitteeBelief(self.hypotheses, priors=dict(self.weights), noise_eta=self.noise_eta)
        cp.seen_evidence_ids = set(self.seen_evidence_ids)
        cp.observed_keys = set(self.observed_keys)
        cp.contradiction_state = self.contradiction_state
        return cp

    def _likelihood(self, h: Hypothesis, x: Dict[str, bool], y: int) -> float:
        pred = h.eval_fn(x)
        if self.noise_eta == 0.0:
            return 1.0 if pred == y else 0.0
        return (1.0 - self.noise_eta) if pred == y else self.noise_eta

    def observe(self, rec: EvidenceRecord) -> Tuple[bool, float]:
        """Condition posterior on unique EvidenceRecord. Returns (updated, exact_kl_nats)."""
        if rec.evidence_id in self.seen_evidence_ids:
            return False, 0.0  # G0-5
        if not rec.is_valid_candidate_feasibility_label():
            return False, 0.0  # G0-2
        pdict = rec.predicate_dict()
        if any(v is None for v in pdict.values()):
            return False, 0.0
        x_bool = {k: bool(v) for k, v in pdict.items()}
        y = int(rec.observed_result)

        self.seen_evidence_ids.add(rec.evidence_id)
        self.observed_keys.add(rec.x_key)

        unnorm: Dict[str, float] = {}
        z_sum = 0.0
        for h in self.hypotheses:
            w_old = self.weights[h.hyp_id]
            lk = self._likelihood(h, x_bool, y)
            w_new = w_old * lk
            unnorm[h.hyp_id] = w_new
            z_sum += w_new

        if z_sum <= 0.0:
            self.contradiction_state = "MODEL_INADEQUATE"
            for hid in self.weights:
                self.weights[hid] = 0.0
            return True, math.inf

        new_w = {hid: val / z_sum for hid, val in unnorm.items()}
        # Exact KL(pi_{t+1} || pi_t) = E_{pi_{t+1}}[log L_y(H)] - log E_{pi_t}[L_y(H)]
        kl = 0.0
        for h in self.hypotheses:
            wn = new_w[h.hyp_id]
            if wn > 0.0:
                kl += wn * math.log(self._likelihood(h, x_bool, y))
        kl -= math.log(z_sum)
        self.weights = new_w
        self.contradiction_state = "OK"
        return True, max(0.0, kl)

    def surviving_hypotheses(self) -> List[Hypothesis]:
        return [h for h in self.hypotheses if self.weights[h.hyp_id] > 0.0]

    def predict_clean_prob(self, x: Dict[str, bool]) -> float:
        """Clean feasibility probability q_t(x) = P_{pi_t}(f_H(x) = 1)."""
        return sum(self.weights[h.hyp_id] for h in self.hypotheses if h.eval_fn(x) == 1)

    def predict_observed_prob(self, x: Dict[str, bool]) -> float:
        """Observed label probability P(Y=1 | x, D_t) = eta + (1 - 2*eta) * q_t(x)."""
        q = self.predict_clean_prob(x)
        return self.noise_eta + (1.0 - 2.0 * self.noise_eta) * q

    def predict_bounds(self, x_partial: Dict[str, Optional[bool]]) -> Tuple[float, float]:
        """Conservative completion bounds (q^-(x), q^+(x)) over UNKNOWN predicate completions."""
        unknown_keys = [k for k, v in x_partial.items() if v is None]
        if not unknown_keys:
            q = self.predict_clean_prob({k: bool(v) for k, v in x_partial.items()})
            return q, q
        q_min, q_max = 1.0, 0.0
        base = {k: bool(v) for k, v in x_partial.items() if v is not None}
        for bits in itertools.product((False, True), repeat=len(unknown_keys)):
            comp = dict(base)
            for k, b in zip(unknown_keys, bits):
                comp[k] = b
            q = self.predict_clean_prob(comp)
            q_min = min(q_min, q)
            q_max = max(q_max, q)
        return q_min, q_max

    def bald_mi(self, x: Dict[str, bool]) -> float:
        """Exact BALD I(H; Y | x, D_t) = H_2(eta + (1-2*eta) q_t(x)) - H_2(eta)."""
        if self.contradiction_state != "OK":
            return 0.0
        p_obs = self.predict_observed_prob(x)
        return max(0.0, _binary_entropy(p_obs) - _binary_entropy(self.noise_eta))

    def decision_usage_risk(
        self,
        use_domain: Sequence[Tuple[Dict[str, bool], float]],
        *,
        c_fp: float = 1.0,
        c_fn: float = 1.0,
        risk_kind: Literal["brier", "log", "zero_one"] = "brier",
    ) -> float:
        """Strictly proper Usage Risk L(Pi) over deployment distribution (default: Brier).

        Using strictly concave Brier risk q(1-q) (or log-loss H_2(q)) eliminates the
        myopic 1-step VoI zero-gradient flat-spot of piecewise-linear 0-1 Bayes risk!
        """
        if self.contradiction_state != "OK":
            return 1.0
        total = 0.0
        asym = 0.5 * (c_fp + c_fn)
        for x, weight in use_domain:
            q = self.predict_clean_prob(x)
            if risk_kind == "brier":
                total += weight * asym * (q * (1.0 - q))
            elif risk_kind == "log":
                total += weight * asym * _binary_entropy(q)
            else:
                total += weight * min(c_fp * (1.0 - q), c_fn * q)
        return total

    def expected_usage_risk_reduction(
        self,
        x_probe: Dict[str, bool],
        use_domain: Sequence[Tuple[Dict[str, bool], float]],
        *,
        c_fp: float = 1.0,
        c_fn: float = 1.0,
        risk_kind: Literal["brier", "log", "zero_one"] = "brier",
    ) -> float:
        """Numerator of PivotScore_v2: L(Pi_t) - E_{Y}[L(Pi_{t+1}^Y)]."""
        if self.contradiction_state != "OK":
            return 0.0
        cur_risk = self.decision_usage_risk(use_domain, c_fp=c_fp, c_fn=c_fn, risk_kind=risk_kind)
        p1 = self.predict_observed_prob(x_probe)
        p0 = 1.0 - p1
        exp_next = 0.0
        for y, py in ((1, p1), (0, p0)):
            if py <= 1e-15:
                continue
            nxt = self.clone()
            dummy_rec = EvidenceRecord(
                evidence_id=f"__hypothetical_{y}_{id(x_probe)}",
                source_group_id="__hyp",
                scope_key="__hyp",
                contract_digest="__hyp",
                observation_digest="__hyp",
                basis_version=1,
                learning_target="candidate_exists_success",
                evidence_kind="positive_execution_witness" if y == 1 else "exhaustive_candidate_failure",
                x_key=("__hyp",),
                predicate_values=tuple(sorted(x_probe.items())),
                observed_result=y,
            )
            nxt.observe(dummy_rec)
            exp_next += py * nxt.decision_usage_risk(use_domain, c_fp=c_fp, c_fn=c_fn, risk_kind=risk_kind)
        return max(0.0, cur_risk - exp_next)

    def decision_ambiguity(
        self,
        use_domain: Sequence[Tuple[Dict[str, bool], float]],
        *,
        soft_delta: float = 0.0,
    ) -> float:
        """Usage-domain relative decision ambiguity A_v (§3.3).

        At eta=0 / soft_delta=0: exact fraction of use_domain where surviving hypotheses disagree.
        Monotone non-increasing as version space shrinks!
        """
        if self.contradiction_state != "OK":
            return 1.0
        surv = self.surviving_hypotheses()
        tot = 0.0
        for x, weight in use_domain:
            if self.noise_eta == 0.0 and soft_delta == 0.0:
                vals = {h.eval_fn(x) for h in surv}
                if len(vals) > 1:
                    tot += weight
            else:
                q = self.predict_clean_prob(x)
                if soft_delta < q < 1.0 - soft_delta:
                    tot += weight
        return tot

    def check_access_identifiability(
        self,
        reachable_probes: Sequence[Dict[str, bool]],
        use_domain: Sequence[Tuple[Dict[str, bool], float]],
    ) -> Dict[str, Any]:
        """Detect UNIDENTIFIABLE_UNDER_CURRENT_ACCESS (W5 / §3.3)."""
        surv = self.surviving_hypotheses()
        if len(surv) == 0:
            return {"status": "MODEL_INADEQUATE", "ambiguous_pairs": []}
        ambiguous_pairs: List[Tuple[str, str]] = []
        for i in range(len(surv)):
            for j in range(i + 1, len(surv)):
                hi, hj = surv[i], surv[j]
                diff_on_use = any(hi.eval_fn(x) != hj.eval_fn(x) for x, w in use_domain if w > 0.0)
                if not diff_on_use:
                    continue
                diff_on_probes = any(hi.eval_fn(q) != hj.eval_fn(q) for q in reachable_probes)
                if not diff_on_probes:
                    ambiguous_pairs.append((hi.hyp_id, hj.hyp_id))
        if ambiguous_pairs:
            return {
                "status": "UNIDENTIFIABLE_UNDER_CURRENT_ACCESS",
                "ambiguous_pairs": ambiguous_pairs,
                "decision_ambiguity": self.decision_ambiguity(use_domain),
            }
        return {
            "status": "IDENTIFIABLE_UNDER_CURRENT_ACCESS",
            "ambiguous_pairs": [],
            "decision_ambiguity": self.decision_ambiguity(use_domain),
        }


# ---------------------------------------------------------------------------
# §3.4 Executable Probe Graph (W4)
# ---------------------------------------------------------------------------

class ExecutableProbeGraph:
    """Weighted directed graph G_s = (X_s, E_s) computing exact shortest-path probe cost C_s(x_0, x)."""

    def __init__(self) -> None:
        self._adj: Dict[Tuple[Any, ...], List[Tuple[Tuple[Any, ...], float]]] = {}

    def add_node(self, node_key: Tuple[Any, ...]) -> None:
        self._adj.setdefault(node_key, [])

    def add_edge(self, src: Tuple[Any, ...], dst: Tuple[Any, ...], cost: float, *, bidirectional: bool = False) -> None:
        if cost < 0.0:
            raise ValueError("Edge cost must be non-negative")
        self._adj.setdefault(src, []).append((dst, float(cost)))
        self._adj.setdefault(dst, [])
        if bidirectional:
            self._adj[dst].append((src, float(cost)))

    def shortest_path_costs(self, start: Tuple[Any, ...]) -> Dict[Tuple[Any, ...], float]:
        dist: Dict[Tuple[Any, ...], float] = {start: 0.0}
        pq: List[Tuple[float, Tuple[Any, ...]]] = [(0.0, start)]
        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist.get(u, math.inf):
                continue
            for v, w in self._adj.get(u, ()):
                nd = d_u + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist


# ---------------------------------------------------------------------------
# §3.2 Exact Cross-Task Hierarchical Sharing Model (Z, M, U) — W1, W2 & Transfer
# ---------------------------------------------------------------------------

class HierarchicalCrossTaskSharingModel:
    """Exact joint Bayesian inference over shared Z in {0,1}^d and task-specific N_s in {0,1}^{d+k}.

    For each scope s in scopes:
      - Shared predicates j in 0..d-1: N_{s,j} = Z_j if M_{s,j}=1 else U_{s,j},
        where P(M_{s,j}=1) = p_share, P(Z_j=1) = p_z, P(U_{s,j}=1) = p_u.
      - Private predicates r in 0..k-1: N_{s, d+r} ~ Bernoulli(p_priv).
    Tasks are conditionally independent given Z, while EVERY negative/positive observation
    inside each task is handled EXACTLY via joint enumeration over N_s in {0,1}^{d+k}
    (zero factorized-marginal information loss!).
    """

    def __init__(
        self,
        scope_keys: Sequence[str],
        shared_predicates: Sequence[str],
        private_predicates: Sequence[str] = (),
        *,
        p_share: float = 0.85,
        p_z: float = 0.5,
        p_u: float = 0.5,
        p_priv: float = 0.5,
        noise_eta: float = 0.0,
        enable_sharing: bool = True,
    ) -> None:
        self.scope_keys: Tuple[str, ...] = tuple(scope_keys)
        self.shared_predicates: Tuple[str, ...] = tuple(shared_predicates)
        self.private_predicates: Tuple[str, ...] = tuple(private_predicates)
        self.all_predicates: Tuple[str, ...] = self.shared_predicates + self.private_predicates
        self.d: int = len(self.shared_predicates)
        self.k: int = len(self.private_predicates)
        self.p_share: float = float(p_share if enable_sharing else 0.0)
        self.p_z: float = float(p_z)
        self.p_u: float = float(p_u)
        self.p_priv: float = float(p_priv)
        self.noise_eta: float = float(noise_eta)
        self.enable_sharing: bool = bool(enable_sharing)

        self._n_z = 1 << self.d
        self._n_ns = 1 << (self.d + self.k)

        # Precompute P(Z) for z in 0..2^d - 1
        self._prior_z: List[float] = []
        for z in range(self._n_z):
            pr = 1.0
            for j in range(self.d):
                bit = (z >> j) & 1
                pr *= self.p_z if bit else (1.0 - self.p_z)
            self._prior_z.append(pr)

        # Precompute P(N_s | Z) for each (z, n_s) — exact marginalizing over M_{sj}, U_{sj}
        # For shared bit j:
        #   if n_bit == z_bit: P = p_share + (1 - p_share) * P(U=n_bit)
        #   if n_bit != z_bit: P = (1 - p_share) * P(U=n_bit)
        self._p_ns_given_z: List[List[float]] = []
        for z in range(self._n_z):
            row: List[float] = []
            for ns in range(self._n_ns):
                pr = 1.0
                for j in range(self.d):
                    zb = (z >> j) & 1
                    nb = (ns >> j) & 1
                    pu_nb = self.p_u if nb else (1.0 - self.p_u)
                    pr *= (self.p_share + (1.0 - self.p_share) * pu_nb) if nb == zb else ((1.0 - self.p_share) * pu_nb)
                for r in range(self.k):
                    pb = (ns >> (self.d + r)) & 1
                    pr *= self.p_priv if pb else (1.0 - self.p_priv)
                row.append(pr)
            self._p_ns_given_z.append(row)

        # Per-scope exact task likelihood L_s(N_s) = prod_{i in E_s} p(y_i | x_i, N_s)
        self._task_lik: Dict[str, List[float]] = {s: [1.0] * self._n_ns for s in self.scope_keys}
        self._seen_eids_global: Set[str] = set()
        self._scope_eids: Dict[str, List[str]] = {s: [] for s in self.scope_keys}
        self._scope_obs_masks: Dict[str, Set[int]] = {s: set() for s in self.scope_keys}
        self.recompute_ops: int = 0

    def clone(self) -> "HierarchicalCrossTaskSharingModel":
        cp = HierarchicalCrossTaskSharingModel(
            self.scope_keys,
            self.shared_predicates,
            self.private_predicates,
            p_share=self.p_share,
            p_z=self.p_z,
            p_u=self.p_u,
            p_priv=self.p_priv,
            noise_eta=self.noise_eta,
            enable_sharing=self.enable_sharing,
        )
        cp._task_lik = {s: list(vals) for s, vals in self._task_lik.items()}
        cp._seen_eids_global = set(self._seen_eids_global)
        cp._scope_eids = {s: list(v) for s, v in self._scope_eids.items()}
        cp._scope_obs_masks = {s: set(v) for s, v in self._scope_obs_masks.items()}
        return cp

    def encode_x_mask(self, x: Dict[str, bool]) -> int:
        mask = 0
        for idx, p in enumerate(self.all_predicates):
            if x[p]:
                mask |= (1 << idx)
        return mask

    @staticmethod
    def _eval_conjunction(ns_mask: int, x_mask: int) -> int:
        # Conjunction N_s holds on x iff every required bit in ns_mask is 1 in x_mask
        return 1 if (ns_mask & x_mask) == ns_mask else 0

    def observe(self, rec: EvidenceRecord) -> bool:
        """Ingest globally unique EvidenceRecord into its scope (G0-2, G0-5)."""
        if rec.evidence_id in self._seen_eids_global:
            return False
        if not rec.is_valid_candidate_feasibility_label():
            return False
        if rec.scope_key not in self._task_lik:
            raise ValueError(f"Unknown scope_key={rec.scope_key!r}")
        pdict = rec.predicate_dict()
        if any(pdict.get(p) is None for p in self.all_predicates):
            return False

        self._seen_eids_global.add(rec.evidence_id)
        self._scope_eids[rec.scope_key].append(rec.evidence_id)
        x_mask = self.encode_x_mask({p: bool(pdict[p]) for p in self.all_predicates})
        self._scope_obs_masks[rec.scope_key].add(x_mask)
        y = int(rec.observed_result)

        liks = self._task_lik[rec.scope_key]
        eta = self.noise_eta
        for ns in range(self._n_ns):
            if liks[ns] == 0.0:
                continue
            pred = self._eval_conjunction(ns, x_mask)
            if eta == 0.0:
                if pred != y:
                    liks[ns] = 0.0
            else:
                liks[ns] *= (1.0 - eta) if pred == y else eta
        self.recompute_ops += self._n_ns
        return True

    def _compute_z_posterior(self) -> Tuple[List[float], Dict[str, List[float]]]:
        """Exact posterior P(Z | E_all) and per-scope evidence Z-tables P(E_s | Z)."""
        # E_s_given_z[s][z] = sum_{ns} P(ns | z) * L_s(ns)
        e_given_z: Dict[str, List[float]] = {}
        for s in self.scope_keys:
            liks = self._task_lik[s]
            tbl = []
            for z in range(self._n_z):
                p_row = self._p_ns_given_z[z]
                tbl.append(sum(p_row[ns] * liks[ns] for ns in range(self._n_ns)))
            e_given_z[s] = tbl

        post_z = []
        tot = 0.0
        for z in range(self._n_z):
            val = self._prior_z[z]
            for s in self.scope_keys:
                val *= e_given_z[s][z]
            post_z.append(val)
            tot += val
        if tot <= 0.0:
            return [0.0] * self._n_z, e_given_z
        return [v / tot for v in post_z], e_given_z

    def scope_posterior(self, scope_key: str) -> List[float]:
        """Exact marginal posterior P(N_s | E_all) over all 2^{d+k} conjunctions."""
        post_z, e_given_z = self._compute_z_posterior()
        liks = self._task_lik[scope_key]
        if not self.enable_sharing:
            # Independent task posterior
            unnorm = [self._p_ns_given_z[0][ns] * liks[ns] for ns in range(self._n_ns)]
            tot = sum(unnorm)
            return [v / tot for v in unnorm] if tot > 0.0 else [0.0] * self._n_ns

        # Exact P(N_s | E_all) = sum_z P(Z=z | E_all) * P(N_s | Z=z, E_s)
        out = [0.0] * self._n_ns
        for z in range(self._n_z):
            pz = post_z[z]
            if pz <= 0.0:
                continue
            denom = e_given_z[scope_key][z]
            if denom <= 0.0:
                continue
            p_row = self._p_ns_given_z[z]
            scale = pz / denom
            for ns in range(self._n_ns):
                if liks[ns] > 0.0:
                    out[ns] += scale * p_row[ns] * liks[ns]
        tot = sum(out)
        return [v / tot for v in out] if tot > 0.0 else out

    def posterior_z_marginals(self) -> Dict[str, float]:
        post_z, _ = self._compute_z_posterior()
        out: Dict[str, float] = {}
        for j, name in enumerate(self.shared_predicates):
            out[name] = sum(post_z[z] for z in range(self._n_z) if (z >> j) & 1)
        return out

    def posterior_sharing_prob(self, scope_key: str, shared_pred_idx: int) -> float:
        """Exact posterior P(M_{s,j} = 1 | E_all) — detects local exceptions in W2!"""
        if not self.enable_sharing:
            return 0.0
        post_z, e_given_z = self._compute_z_posterior()
        liks = self._task_lik[scope_key]
        j = shared_pred_idx
        p_m1 = 0.0
        for z in range(self._n_z):
            pz = post_z[z]
            if pz <= 0.0:
                continue
            denom = e_given_z[scope_key][z]
            if denom <= 0.0:
                continue
            zb = (z >> j) & 1
            pu_zb = self.p_u if zb else (1.0 - self.p_u)
            # Given Z_j = zb and N_{sj} = zb, P(M_{sj}=1 | N_{sj}=Z_j) = p_share / (p_share + (1-p_share)*P(U=zb))
            cond_m1_if_match = self.p_share / (self.p_share + (1.0 - self.p_share) * pu_zb)
            p_row = self._p_ns_given_z[z]
            scale = pz / denom
            for ns in range(self._n_ns):
                if liks[ns] > 0.0 and ((ns >> j) & 1) == zb:
                    p_m1 += scale * p_row[ns] * liks[ns] * cond_m1_if_match
        return p_m1

    def predict_clean_prob(self, scope_key: str, x: Dict[str, bool]) -> float:
        post_ns = self.scope_posterior(scope_key)
        x_mask = self.encode_x_mask(x)
        return sum(post_ns[ns] for ns in range(self._n_ns) if self._eval_conjunction(ns, x_mask) == 1)

    def scope_usage_risk(
        self,
        scope_key: str,
        use_domain: Sequence[Tuple[Dict[str, bool], float]],
        *,
        c_fp: float = 1.0,
        c_fn: float = 1.0,
        risk_kind: Literal["brier", "log", "zero_one"] = "brier",
    ) -> float:
        post_ns = self.scope_posterior(scope_key)
        tot = 0.0
        asym = 0.5 * (c_fp + c_fn)
        for x, w in use_domain:
            x_mask = self.encode_x_mask(x)
            q = sum(post_ns[ns] for ns in range(self._n_ns) if self._eval_conjunction(ns, x_mask) == 1)
            if risk_kind == "brier":
                tot += w * asym * (q * (1.0 - q))
            elif risk_kind == "log":
                tot += w * asym * _binary_entropy(q)
            else:
                tot += w * min(c_fp * (1.0 - q), c_fn * q)
        return tot

    def multi_scope_usage_risk(
        self,
        scope_weights: Dict[str, float],
        use_domains: Dict[str, Sequence[Tuple[Dict[str, bool], float]]],
        *,
        c_fp: float = 1.0,
        c_fn: float = 1.0,
        risk_kind: Literal["brier", "log", "zero_one"] = "brier",
    ) -> float:
        return sum(
            w_s * self.scope_usage_risk(s, use_domains[s], c_fp=c_fp, c_fn=c_fn, risk_kind=risk_kind)
            for s, w_s in scope_weights.items()
            if w_s > 0.0
        )

    def score_probe(
        self,
        scope_key: str,
        x_probe: Dict[str, bool],
        *,
        scope_weights: Dict[str, float],
        use_domains: Dict[str, Sequence[Tuple[Dict[str, bool], float]]],
        cost: float = 1.0,
        mode: Literal["utility", "local_utility", "bald"] = "utility",
        c_fp: float = 1.0,
        c_fn: float = 1.0,
        risk_kind: Literal["brier", "log", "zero_one"] = "brier",
    ) -> float:
        if cost <= 0.0 or not math.isfinite(cost):
            return 0.0
        q_clean = self.predict_clean_prob(scope_key, x_probe)
        p1 = self.noise_eta + (1.0 - 2.0 * self.noise_eta) * q_clean
        p0 = 1.0 - p1
        if mode == "bald":
            return max(0.0, _binary_entropy(p1) - _binary_entropy(self.noise_eta)) / cost

        eff_weights = scope_weights if mode == "utility" else {scope_key: 1.0}
        cur_risk = self.multi_scope_usage_risk(eff_weights, use_domains, c_fp=c_fp, c_fn=c_fn, risk_kind=risk_kind)
        exp_next = 0.0
        for y, py in ((1, p1), (0, p0)):
            if py <= 1e-15:
                continue
            nxt = self.clone()
            dummy = EvidenceRecord(
                evidence_id=f"__sim_{scope_key}_{y}_{id(x_probe)}",
                source_group_id="__sim",
                scope_key=scope_key,
                contract_digest="__sim",
                observation_digest="__sim",
                basis_version=1,
                learning_target="candidate_exists_success",
                evidence_kind="positive_execution_witness" if y == 1 else "exhaustive_candidate_failure",
                x_key=("__sim",),
                predicate_values=tuple(sorted(x_probe.items())),
                observed_result=y,
            )
            nxt.observe(dummy)
            exp_next += py * nxt.multi_scope_usage_risk(
                eff_weights, use_domains, c_fp=c_fp, c_fn=c_fn, risk_kind=risk_kind
            )
        return max(0.0, cur_risk - exp_next) / cost

    def select_probe_3mode(
        self,
        scope_key: str,
        candidates: Sequence[Tuple[Tuple[Any, ...], Dict[str, bool], float]],
        *,
        scope_weights: Dict[str, float],
        use_domains: Dict[str, Sequence[Tuple[Dict[str, bool], float]]],
        certified_refuted_keys: Set[Tuple[Any, ...]],
        mode: Literal["utility", "local_utility", "bald"] = "utility",
        force_challenge: bool = False,
        risk_kind: Literal["brier", "log", "zero_one"] = "brier",
    ) -> Optional[ProbeObligation]:
        """Deterministic non-starving 3-mode probe selector (Utility + Explore + Challenge).

        - Never masks candidates by a posterior credible threshold (fixes p_j=0.999 starvation!).
        - Challenge is a clean scheduled/fallback mode targeting confident-yet-unresolved
          extrapolations (0 < q < 1, unvisited in scope), NEVER hijacking active utility refinement
          or probing deterministically fixed q in {0, 1} points.
        """
        eligible = [
            (key, x, cost)
            for key, x, cost in candidates
            if key not in certified_refuted_keys and math.isfinite(cost) and cost > 0.0
        ]
        if not eligible:
            return None

        obs_masks = self._scope_obs_masks[scope_key]
        scored: List[Tuple[float, float, Tuple[Any, ...], Dict[str, bool], float, float]] = []
        for key, x, cost in sorted(eligible, key=lambda item: item[0]):
            base_val = self.score_probe(
                scope_key,
                x,
                scope_weights=scope_weights,
                use_domains=use_domains,
                cost=cost,
                mode=mode,
                risk_kind=risk_kind,
            )
            q = self.predict_clean_prob(scope_key, x)
            x_mask = self.encode_x_mask(x)
            # Challenge targets confident-but-not-deterministically-settled (0 < q < 1) unvisited points
            # maximizing potential surprise under high confidence: |2q - 1| while strictly unresolved!
            is_unresolved = (1e-12 < q < 1.0 - 1e-12) and (x_mask not in obs_masks)
            chal_val = (abs(2.0 * q - 1.0) / cost) if is_unresolved else -1.0
            scored.append((base_val, chal_val, key, x, cost, q))

        max_base = max(item[0] for item in scored)
        use_challenge = (force_challenge or max_base <= 1e-12) and any(item[1] > 0.0 for item in scored)

        if use_challenge:
            best = max(scored, key=lambda item: (item[1], item[0]))
            chosen_mode = "challenge"
        elif max_base > 1e-12:
            best = max(scored, key=lambda item: item[0])
            chosen_mode = mode
        else:
            # Non-starving Explore fallback: pick cheapest unvisited unrefuted probe
            unvisited = [item for item in scored if self.encode_x_mask(item[3]) not in obs_masks]
            pool = unvisited if unvisited else scored
            best = min(pool, key=lambda item: (item[4], item[2]))
            chosen_mode = "explore"

        base_val, _, key, _, cost, _ = best
        return ProbeObligation(
            obligation_id=f"probe:{scope_key}:{key}",
            scope_key=scope_key,
            probe_key=key,
            mode=chosen_mode,  # type: ignore[arg-type]
            challenged_claim_or_relation=f"scope:{scope_key}",
            competing_explanations=("shared_mechanism", "local_exception"),
            expected_usage_risk_reduction=base_val * cost,
            generation_cost=max(0.0, cost - 1.0),
            verification_cost=min(1.0, cost),
            reachable=True,
        )


# ---------------------------------------------------------------------------
# §3.5 Proof-Preservation Firewall + Tree vs Flat-Equivalent Engines (G0-6, G0-7, G0-8)
# ---------------------------------------------------------------------------

class ProofPreservationFirewall:
    """Enforces G0-6 & G0-7: ONLY verified C0 proofs can mint CertifiedJudgment / Tier-4 skip."""

    def __init__(self, screener: CertifiedRefutationScreener) -> None:
        self.screener = screener
        self.authorization_epoch: int = 1
        self._dependency_epochs: Dict[str, int] = {}
        self._issued_judgments: Dict[str, CertifiedJudgment] = {}

    def bump_dependency(self, dep_id: str) -> int:
        new_ep = self._dependency_epochs.get(dep_id, 0) + 1
        self._dependency_epochs[dep_id] = new_ep
        self.authorization_epoch += 1
        return new_ep

    def current_dependency_epoch(self, dep_id: str) -> int:
        return self._dependency_epochs.get(dep_id, 0)

    def authorize_certified_skip(
        self,
        *,
        state: Any,
        contract: Any,
        candidate: Any,
        candidate_digest: str,
        contract_version: str,
        parameter_domain_digest: str,
        transitive_dep_ids: Sequence[str] = (),
    ) -> Tuple[bool, Optional[CertifiedJudgment], RefutationVerdict]:
        """Run C0 screener against current actual contract & mint CertifiedJudgment iff REFUTED."""
        dep_tokens = tuple(f"{d}:ep{self.current_dependency_epoch(d)}" for d in sorted(set(transitive_dep_ids)))
        effective_cver = f"{contract_version}|deps:{'|'.join(dep_tokens)}"
        verdict = self.screener.screen_candidate(
            state,
            contract,
            candidate,
            candidate_digest=candidate_digest,
            contract_version=effective_cver,
        )
        if not verdict.is_refuted:
            return False, None, verdict

        judgment = CertifiedJudgment(
            proposition=f"forall theta in Theta({candidate_digest}): V_{contract_version}(state, Exec) == 0",
            quantifier="pointwise_candidate_all_theta",
            actual_contract_digest=contract_version,
            candidate_digest=candidate_digest,
            parameter_domain_digest=parameter_domain_digest,
            scope_key=verdict.scope_key,
            proof_ref=f"{verdict.proof_kind}:{_canonical_hash(verdict.witness)}",
            transitive_dependency_refs=dep_tokens,
            authorization_epoch=self.authorization_epoch,
            verdict_status="REFUTED",
        )
        self._issued_judgments[f"{candidate_digest}|{verdict.scope_key}"] = judgment
        return True, judgment, verdict

    def is_judgment_still_valid(
        self,
        judgment: CertifiedJudgment,
        *,
        current_contract_digest: str,
    ) -> bool:
        """Commit-time check (G0-6): reject any judgment whose contract or transitive dep changed."""
        if judgment.actual_contract_digest != current_contract_digest:
            return False
        for tok in judgment.transitive_dependency_refs:
            dep_id, ep_str = tok.rsplit(":ep", 1)
            if self.current_dependency_epoch(dep_id) != int(ep_str):
                return False
        return True


class ScopedTransportGraph:
    """Tree/DAG knowledge manager with localized dependency invalidation & incremental recompute."""

    def __init__(
        self,
        scope_keys: Sequence[str],
        shared_predicates: Sequence[str],
        private_predicates: Sequence[str] = (),
        *,
        p_share: float = 0.85,
        noise_eta: float = 0.0,
        enable_sharing: bool = True,
    ) -> None:
        self.ledger = TypedEvidenceLedger()
        self.model = HierarchicalCrossTaskSharingModel(
            scope_keys,
            shared_predicates,
            private_predicates,
            p_share=p_share,
            noise_eta=noise_eta,
            enable_sharing=enable_sharing,
        )
        self.relations: Dict[str, TransportRelation] = {}
        self.scope_epochs: Dict[str, int] = {s: 1 for s in scope_keys}
        self._cached_posteriors: Dict[str, List[float]] = {}
        self._dirty_scopes: Set[str] = set(scope_keys)
        self.incremental_recompute_scopes: int = 0

    def add_relation(self, rel: TransportRelation) -> None:
        self.relations[rel.relation_id] = rel

    def ingest_evidence(self, rec: EvidenceRecord) -> bool:
        added = self.ledger.add(rec)
        if not added:
            return False
        updated = self.model.observe(rec)
        if updated:
            if self.model.enable_sharing:
                self._dirty_scopes.update(self.model.scope_keys)
            else:
                # Localized dependency: only rec.scope_key invalidated!
                self._dirty_scopes.add(rec.scope_key)
        return updated

    def bump_scope_contract(self, scope_key: str) -> List[str]:
        self.scope_epochs[scope_key] = self.scope_epochs.get(scope_key, 1) + 1
        self._dirty_scopes.add(scope_key)
        staled: List[str] = []
        for rid, rel in self.relations.items():
            if rel.mark_stale_if_dependency_changed(self.scope_epochs):
                staled.append(rid)
        return staled

    def predict(self, scope_key: str, x: Dict[str, bool]) -> float:
        if scope_key in self._dirty_scopes or scope_key not in self._cached_posteriors:
            self._cached_posteriors[scope_key] = self.model.scope_posterior(scope_key)
            self._dirty_scopes.discard(scope_key)
            self.incremental_recompute_scopes += 1
        post_ns = self._cached_posteriors[scope_key]
        x_mask = self.model.encode_x_mask(x)
        return sum(post_ns[ns] for ns in range(self.model._n_ns) if self.model._eval_conjunction(ns, x_mask) == 1)

    def select_probe(
        self,
        scope_key: str,
        candidates: Sequence[Tuple[Tuple[Any, ...], Dict[str, bool], float]],
        *,
        scope_weights: Dict[str, float],
        use_domains: Dict[str, Sequence[Tuple[Dict[str, bool], float]]],
        certified_refuted_keys: Set[Tuple[Any, ...]],
        mode: Literal["utility", "local_utility", "bald"] = "utility",
        force_challenge: bool = False,
    ) -> Optional[ProbeObligation]:
        return self.model.select_probe_3mode(
            scope_key,
            candidates,
            scope_weights=scope_weights,
            use_domains=use_domains,
            certified_refuted_keys=certified_refuted_keys,
            mode=mode,
            force_challenge=force_challenge,
        )


class FlatEquivalentEngine:
    """Matched Flat-Equivalent baseline for G0-8 replay identity & recompute-cost audit.

    Uses the EXACT same deduplicated ledger, hierarchical joint model, and tie-breaking,
    but recomputes all scopes globally on every query without localized dirty-scope caching.
    """

    def __init__(
        self,
        scope_keys: Sequence[str],
        shared_predicates: Sequence[str],
        private_predicates: Sequence[str] = (),
        *,
        p_share: float = 0.85,
        noise_eta: float = 0.0,
        enable_sharing: bool = True,
    ) -> None:
        self.ledger = TypedEvidenceLedger()
        self.model = HierarchicalCrossTaskSharingModel(
            scope_keys,
            shared_predicates,
            private_predicates,
            p_share=p_share,
            noise_eta=noise_eta,
            enable_sharing=enable_sharing,
        )
        self.global_recompute_scopes: int = 0

    def ingest_evidence(self, rec: EvidenceRecord) -> bool:
        added = self.ledger.add(rec)
        if not added:
            return False
        return self.model.observe(rec)

    def predict(self, scope_key: str, x: Dict[str, bool]) -> float:
        # Global recompute across all scopes on every refresh (matches Flat without dependency caching)
        post_all = {s: self.model.scope_posterior(s) for s in self.model.scope_keys}
        self.global_recompute_scopes += len(self.model.scope_keys)
        post_ns = post_all[scope_key]
        x_mask = self.model.encode_x_mask(x)
        return sum(post_ns[ns] for ns in range(self.model._n_ns) if self.model._eval_conjunction(ns, x_mask) == 1)

    def select_probe(
        self,
        scope_key: str,
        candidates: Sequence[Tuple[Tuple[Any, ...], Dict[str, bool], float]],
        *,
        scope_weights: Dict[str, float],
        use_domains: Dict[str, Sequence[Tuple[Dict[str, bool], float]]],
        certified_refuted_keys: Set[Tuple[Any, ...]],
        mode: Literal["utility", "local_utility", "bald"] = "utility",
        force_challenge: bool = False,
    ) -> Optional[ProbeObligation]:
        return self.model.select_probe_3mode(
            scope_key,
            candidates,
            scope_weights=scope_weights,
            use_domains=use_domains,
            certified_refuted_keys=certified_refuted_keys,
            mode=mode,
            force_challenge=force_challenge,
        )


# ---------------------------------------------------------------------------
# W6: Real `prog`-Style Integer/Parity/Nonneg ProofProvider for CertifiedRefutationScreener
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IntProgramCandidate:
    """Affine integer transformation f(x; theta) = a * x + b + theta, theta in [theta_min, theta_max]."""

    cand_id: str
    coeff_a: int
    offset_b: int
    theta_min: int = 0
    theta_max: int = 0

    def execute(self, x: int, theta: int) -> int:
        return self.coeff_a * x + self.offset_b + theta


@dataclass(frozen=True)
class IntContractSpec:
    """Exact integer obligation contract supporting weak/strict nesting & drift (W6)."""

    contract_id: str
    contract_version: str
    input_domain: Tuple[int, ...]
    require_even: bool = False
    require_nonneg: bool = False
    min_output: Optional[int] = None

    def verify_execution(self, cand: IntProgramCandidate, theta: int) -> bool:
        if not (cand.theta_min <= theta <= cand.theta_max):
            return False
        for x in self.input_domain:
            out = cand.execute(x, theta)
            if self.require_even and (out % 2 != 0):
                return False
            if self.require_nonneg and out < 0:
                return False
            if self.min_output is not None and out < self.min_output:
                return False
        return True

    def exists_valid_theta(self, cand: IntProgramCandidate) -> bool:
        return any(self.verify_execution(cand, th) for th in range(cand.theta_min, cand.theta_max + 1))


class IntContractSoundProofProvider:
    """100%-sound C0 ProofProvider over IntProgramCandidate & IntContractSpec."""

    provider_id: str = "int_prog_abstract_sound_v1"

    def dependency_digest(self, state: Any, contract: IntContractSpec, candidate: IntProgramCandidate) -> Tuple[str, Tuple[str, ...]]:
        deps = (
            f"cid:{contract.contract_id}",
            f"cver:{contract.contract_version}",
            f"dom:{contract.input_domain}",
            f"even:{contract.require_even}",
            f"nonneg:{contract.require_nonneg}",
            f"min:{contract.min_output}",
            f"cand:{candidate.cand_id}:{candidate.coeff_a}:{candidate.offset_b}:{candidate.theta_min}:{candidate.theta_max}",
        )
        return contract.contract_id, deps

    def screen(self, state: Any, contract: IntContractSpec, candidate: IntProgramCandidate) -> RefutationVerdict:
        scope_key, deps = self.dependency_digest(state, contract, candidate)
        # 1. Sound parity abstract refutation (when theta is fixed or all thetas share parity!)
        if contract.require_even:
            parities_theta = {th % 2 for th in range(candidate.theta_min, candidate.theta_max + 1)}
            if len(parities_theta) == 1:
                p_th = next(iter(parities_theta))
                for x in contract.input_domain:
                    if ((candidate.coeff_a * x + candidate.offset_b + p_th) % 2) != 0:
                        return RefutationVerdict(
                            status="REFUTED",
                            proof_kind="parity_all_theta_violation",
                            witness={"x": x, "theta_parity": p_th, "coeff_a": candidate.coeff_a, "offset_b": candidate.offset_b},
                            dependencies=deps,
                            scope_key=scope_key,
                            semantic_version=CHECKER_SEMANTIC_VERSION,
                        )
        # 2. Sound upper-bound nonneg / min_output refutation (even at max theta, output < bound!)
        lower_req: Optional[int] = None
        if contract.require_nonneg:
            lower_req = 0
        if contract.min_output is not None:
            lower_req = contract.min_output if lower_req is None else max(lower_req, contract.min_output)
        if lower_req is not None:
            for x in contract.input_domain:
                max_possible = candidate.coeff_a * x + candidate.offset_b + candidate.theta_max
                if max_possible < lower_req:
                    return RefutationVerdict(
                        status="REFUTED",
                        proof_kind="interval_upper_bound_violation",
                        witness={"x": x, "max_possible": max_possible, "lower_req": lower_req},
                        dependencies=deps,
                        scope_key=scope_key,
                        semantic_version=CHECKER_SEMANTIC_VERSION,
                    )
        return RefutationVerdict(
            status="UNKNOWN",
            proof_kind="none",
            witness={},
            dependencies=deps,
            scope_key=scope_key,
            semantic_version=CHECKER_SEMANTIC_VERSION,
        )

    def verify_proof(
        self,
        state: Any,
        contract: IntContractSpec,
        candidate: IntProgramCandidate,
        verdict: RefutationVerdict,
    ) -> bool:
        if not verdict.is_refuted:
            return True
        w = verdict.witness
        if verdict.proof_kind == "parity_all_theta_violation":
            if not contract.require_even:
                return False
            x = int(w["x"])
            if x not in contract.input_domain:
                return False
            return all((candidate.execute(x, th) % 2) != 0 for th in range(candidate.theta_min, candidate.theta_max + 1))
        if verdict.proof_kind == "interval_upper_bound_violation":
            x = int(w["x"])
            if x not in contract.input_domain:
                return False
            lower_req = 0 if contract.require_nonneg else None
            if contract.min_output is not None:
                lower_req = contract.min_output if lower_req is None else max(lower_req, contract.min_output)
            if lower_req is None:
                return False
            return (candidate.coeff_a * x + candidate.offset_b + candidate.theta_max) < lower_req
        return False


def check_contract_transport_implication(
    src_contract: IntContractSpec,
    dst_contract: IntContractSpec,
    *,
    shift_even_2k: int = 0,
) -> Dict[str, bool]:
    """Sound syntactic checker for directional contract implication under rewrite T(f) = f + 2k.

    - Positive Transport (F_src <= F_dst): holds when dst imposes a subset of src's obligations
      on a subset of inputs AND any shift 2k preserves all dst obligations (e.g., 2k preserves parity,
      and 2k >= 0 preserves nonneg/min_output!).
    - Negative Transport (F_dst <= F_src): holds when src imposes a subset of dst's obligations
      on a subset of inputs AND inverse shift -2k preserves all src obligations!
    """
    if shift_even_2k % 2 != 0:
        return {"positive_certified": False, "negative_certified": False}

    src_dom = set(src_contract.input_domain)
    dst_dom = set(dst_contract.input_domain)

    def _eff_min(c: IntContractSpec) -> Optional[int]:
        if c.require_nonneg and c.min_output is not None:
            return max(0, c.min_output)
        if c.require_nonneg:
            return 0
        return c.min_output

    src_min = _eff_min(src_contract)
    dst_min = _eff_min(dst_contract)

    # Positive Transport: valid on src => valid after +2k on dst
    pos_dom_ok = dst_dom.issubset(src_dom)
    pos_even_ok = (not dst_contract.require_even) or src_contract.require_even
    if dst_min is None:
        pos_min_ok = True
    elif src_min is None:
        pos_min_ok = False
    else:
        pos_min_ok = (src_min + shift_even_2k) >= dst_min
    positive_certified = pos_dom_ok and pos_even_ok and pos_min_ok

    # Negative Transport: valid after +2k on dst => valid on src (contrapositive: invalid on src => invalid on dst!)
    neg_dom_ok = src_dom.issubset(dst_dom)
    neg_even_ok = (not src_contract.require_even) or dst_contract.require_even
    if src_min is None:
        neg_min_ok = True
    elif dst_min is None:
        neg_min_ok = False
    else:
        neg_min_ok = (dst_min - shift_even_2k) >= src_min
    negative_certified = neg_dom_ok and neg_even_ok and neg_min_ok

    return {
        "positive_certified": positive_certified,
        "negative_certified": negative_certified,
    }
