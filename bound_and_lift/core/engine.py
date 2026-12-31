"""Equal single-process CPU budgets for the search and comparison arms."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import time
from ast import literal_eval
from collections import deque
from dataclasses import dataclass, field, replace
from fractions import Fraction
from numbers import Real
from typing import Any, Callable, Iterable, Iterator, Literal, TypeVar

import numpy as np

from .interval import _exact
from .types import (
    ARM_NAMES, ArenaAdapter, ArmRunResult, BoxBound, BoxSpec, BudgetLedger,
    Candidate, CertStatus, CutLogEntry, DelegateEvent, EvalResult, FrozenIncumbentWitness,
    RefinementResult, ResourceCutRow, Support, ViolationCert, _exact_incumbent, _pruning_threshold,
)

_T = TypeVar("_T")
_ROLE_IDS = {"bound": 1, "scheduler": 2, "sampler": 3, "rival": 4}
_CPU_CATEGORIES = ("relaxation_sec", "eval_base_sec", "eval_lift_sec", "cert_sec", "proof_sec")


def _rng(seed: int, role: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, _ROLE_IDS[role]]))


def _stream(key: tuple[Any, ...]) -> np.random.Generator:
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


def _keyed_rng(instance_id: str, seed: int, box_id: str, support: Support,
               restart_idx: int) -> np.random.Generator:
    """Draw the same restart independently of scheduling and other supports."""
    return _stream((instance_id, int(seed), box_id, list(support), int(restart_idx)))


def _class_roster_rng(instance_id: str, seed: int) -> np.random.Generator:
    return _stream((instance_id, int(seed), "class_roster"))


def _class_order_rng(instance_id: str, seed: int, class_id: str,
                     pass_idx: int) -> np.random.Generator:
    return _stream((instance_id, int(seed), "class_order", class_id, int(pass_idx)))


def _threshold(value: float, *, allow_missing: bool = False) -> float:
    """Reuse canonical floats during search. Only an absent incumbent permits -inf."""
    if type(value) is float and (math.isfinite(value) or (allow_missing and value == -math.inf)):
        return value
    return _pruning_threshold(_exact_incumbent(value))


@dataclass(frozen=True)
class _Policy:
    bounds: bool = False
    routing: bool = False
    feedback: bool = False
    frozen: bool = False


_POLICIES = {
    "B1_null_only": _Policy(),
    "B2_flat_joint": _Policy(),
    "B3_blacklist": _Policy(),
    "A1_bound_only": _Policy(bounds=True),
    "A2_cert_routing": _Policy(routing=True),
    "M_full": _Policy(bounds=True, routing=True, feedback=True),
    "M_no_res_fb": _Policy(bounds=True, routing=True),
    "M_frozen_inc": _Policy(bounds=True, routing=True, feedback=True, frozen=True),
    "P_feasible_first": _Policy(),
    "D_domain_rival": _Policy(bounds=True),
    "D_static": _Policy(bounds=True),
    "A0_scheduler_only": _Policy(),
    "A0_cuts_only": _Policy(feedback=True),
    "A1_bound_cuts": _Policy(bounds=True, feedback=True),
    "A2_routing_cuts": _Policy(routing=True, feedback=True),
    "D_static_routed": _Policy(bounds=True),
}

_STATIC_METHODS = {
    "D_static": "run_static_rival",
    "D_static_routed": "run_static_routed_rival",
}
_DELEGATED_ARMS = ("P_feasible_first", "D_domain_rival", *_STATIC_METHODS)


def _optional_kwargs(method: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    """Pass optional policy inputs only to adapters that accept them."""
    params = inspect.signature(method).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {
        p.name: kwargs[p.name] for p in params.values()
        if p.name in kwargs and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }


class _Deadline(Exception):
    """An interrupted atomic delegate can attach its completed observations."""

    def __init__(self, result: ArmRunResult | None = None):
        super().__init__()
        self.result = result


class _Budget:
    def __init__(self, seconds: float):
        self.start = time.process_time()
        self.wall_start = time.perf_counter()
        self.ledger = BudgetLedger(seconds)
        self.event_charges: dict[str, float] = {}

    def elapsed(self) -> float:
        return time.process_time() - self.start

    def check(self) -> float:
        elapsed = self.elapsed()
        if elapsed >= self.ledger.cpu_deadline_sec:
            raise _Deadline
        return elapsed

    def call(self, category: str, func: Callable[..., _T], *args, **kwargs) -> tuple[_T, float]:
        """Bill measured CPU even if a call exhausts the budget or raises."""
        start = self.check()
        try:
            value = func(*args, **kwargs)
        finally:
            end = self.elapsed()
            cost = min(end, self.ledger.cpu_deadline_sec) - start
            setattr(self.ledger, category, getattr(self.ledger, category) + cost)
        if end > self.ledger.cpu_deadline_sec:
            raise _Deadline
        if isinstance(value, EvalResult):
            self.split_cert_cost(value, category, cost)
        elif isinstance(value, RefinementResult):
            self.split_cert_cost(value.eval_result, category, cost)
        return value, end

    def split_cert_cost(self, ev: EvalResult, category: str, elapsed: float) -> None:
        # The enclosing timer already includes all eager work. Attribute only
        # measured subintervals, even for coarse adapter timestamps.
        cert = ev.violation_cert
        if cert is None:
            return
        proof = min(elapsed, sum(max(0.0, r.proof_sec) for r in cert.resource_rows))
        extraction = min(elapsed - proof, max(0.0, cert.cert_sec))
        self.ledger.cert_sec += extraction
        self.ledger.proof_sec += proof
        remainder = getattr(self.ledger, category) - (proof + extraction)
        setattr(self.ledger, category, max(0.0, remainder))

    def charge_partial(self, inner: BudgetLedger, available: float) -> None:
        # Atomic delegates report aggregate times. Preserve their split up to
        # the available CPU, leaving overhead and the late tail to finish().
        measured = math.fsum(getattr(inner, key) for key in _CPU_CATEGORIES)
        scale = available / measured if measured > available else 1.0
        for key in _CPU_CATEGORIES:
            charge = scale * getattr(inner, key)
            setattr(self.ledger, key, getattr(self.ledger, key) + charge)

    def charge_event(self, event: DelegateEvent, start: float) -> None:
        ledger = self.ledger
        available = max(0., ledger.cpu_deadline_sec - max(start, ledger.total_cpu_sec))
        for key in ("proof_sec", "cert_sec", "relaxation_sec"):
            charge = min(available, max(0., getattr(event, key)))
            setattr(ledger, key, getattr(ledger, key) + charge)
            self.event_charges[key] = self.event_charges.get(key, 0.) + charge
            available -= charge

    def finish(self) -> None:
        ledger = self.ledger
        elapsed = self.elapsed()
        ledger.total_wall_sec = time.perf_counter() - self.wall_start
        ledger.overrun_cpu_sec = max(0.0, elapsed - ledger.cpu_deadline_sec)
        # All time outside the measured calls, including setup, candidate
        # sampling, scheduling and logging, is optimizer CPU.
        ledger.opt_overhead_sec = 0.0
        # Coarse event reports can consume time needed by later measured evaluations.
        for key, charge in self.event_charges.items():
            excess = ledger.total_cpu_sec - ledger.cpu_deadline_sec
            if excess <= 0:
                break
            setattr(ledger, key, getattr(ledger, key) - min(excess, charge))
        charged = ledger.total_cpu_sec
        available = min(elapsed, ledger.cpu_deadline_sec) - charged
        ledger.opt_overhead_sec = max(0.0, available)
        excess = ledger.total_cpu_sec - ledger.cpu_deadline_sec
        if excess > 0:
            # Rounding may put even the measured categories alone over by a ULP.
            key = "opt_overhead_sec"
            if ledger.opt_overhead_sec < excess:
                key = max(_CPU_CATEGORIES, key=lambda name: getattr(ledger, name))
            setattr(ledger, key, getattr(ledger, key) - excess)


def _score_support(arena: ArenaAdapter | None, box: BoxSpec | None, support: Support,
                   scores: dict[str, float]) -> float:
    score = getattr(arena, "score_support", None)
    if scores and box is not None and callable(score):
        return score(box, support, scores)
    return sum(scores.get(k, 0.) for k in support)


@dataclass
class _StaticRouting:
    """Rank only the static rival's survivors. Proofs stay with the rival."""

    extract: Callable[[Candidate, EvalResult], ViolationCert | None]
    scores: dict[str, dict[str, float]] = field(default_factory=dict)

    def observe(self, candidate: Candidate, ev: EvalResult, scope: str) -> DelegateEvent:
        start = time.process_time()
        cert = self.extract(candidate, ev)
        elapsed = time.process_time() - start
        if (cert is not None and cert.box_id == candidate.box_id
                and cert.support == candidate.support and cert.scope_fingerprint == scope):
            self.scores.setdefault(candidate.box_id, {}).update(cert.ranking_scores)
        return DelegateEvent(cert_sec=elapsed)

    def choose(self, box_id: str, supports: Iterable[Support], default: Support, *,
               arena: ArenaAdapter | None = None, box_spec: BoxSpec | None = None) -> Support:
        """Keep null slots and favor the original static draw on a tie."""
        scores = self.scores.get(box_id)
        if not default or not scores:
            return default
        return max((s for s in supports if s),
                   key=lambda s: (_score_support(arena, box_spec, s, scores), s == default))

    def ordered(self, box_id: str, order: list[Support]) -> Iterator[Support]:
        """Re-rank after each visit without changing the original tie order."""
        pending = dict.fromkeys(s for s in order if s)
        for slot in order:
            if not slot:
                yield slot
                continue
            support = self.choose(box_id, pending, next(iter(pending)))
            del pending[support]
            yield support


@dataclass
class _Box:
    spec: BoxSpec
    supports: list[Support]
    verified: BoxBound = BoxBound(math.inf, CertStatus.VERIFIED, "trivial envelope")
    numerical: BoxBound | None = None
    scores: dict[str, float] = field(default_factory=dict)
    rows: dict[str, ResourceCutRow] = field(default_factory=dict)
    excluded: set[Support] = field(default_factory=set)
    pruned_supports: dict[Support, float] = field(default_factory=dict)
    active_constraints: dict[Support, tuple[str, ...]] = field(default_factory=dict)
    failed_bases: list[tuple[float, ...]] = field(default_factory=list)
    banned_centers: list[tuple[float, ...]] = field(default_factory=list)
    closed: bool = False

    def update(self, bound: BoxBound) -> None:
        # A tighter estimate cannot replace an independently verified envelope.
        if bound.status == CertStatus.VERIFIED and bound.upper_bound <= self.verified.upper_bound:
            self.verified = bound
        elif bound.status == CertStatus.NUMERICAL and not math.isnan(bound.upper_bound):
            if self.numerical is None or bound.upper_bound <= self.numerical.upper_bound:
                self.numerical = bound

    @property
    def estimate(self) -> BoxBound:
        if self.numerical and self.numerical.upper_bound < self.verified.upper_bound:
            return self.numerical
        return self.verified

    def route(self, cert: ViolationCert, *, update_scores: bool = True,
              apply_exclusions: bool = True) -> tuple[Support, ...] | None:
        """Return new exclusions, or None for a foreign certificate."""
        if not self.accepts(cert):
            return None
        if update_scores:
            self.scores.update(cert.ranking_scores)
        if not apply_exclusions or cert.status != CertStatus.VERIFIED:
            return ()
        excluded = set(cert.excluded_supports)
        if cert.compatible_supports is not None:
            allowed = set(cert.compatible_supports)
            excluded.update(s for s in self.spec.supports if s and s not in allowed)
        return self.exclude(excluded)

    def exclude(self, supports: Iterable[Support]) -> tuple[Support, ...]:
        # An exhausted endpoint can still yield a proof for its original support.
        pending = set(supports) - self.excluded
        if not pending:
            return ()
        newly_excluded = tuple(s for s in self.spec.supports if s in pending)
        self.excluded.update(newly_excluded)
        self.supports = [s for s in self.supports if s not in self.excluded]
        return newly_excluded

    def accepts(self, evidence: ResourceCutRow | ViolationCert | CutLogEntry) -> bool:
        scope = self.spec.scope_fingerprint
        return (evidence.box_id == self.spec.box_id
                and (not scope or evidence.scope_fingerprint == scope))


@dataclass
class _ClassState:
    boxes: list[_Box] = field(default_factory=list)
    visits: int = 0
    cpu: float = 0.0
    gain: float = 0.0
    feas_progress: float = 0.0
    pending: dict[tuple[str, Support], _Box] = field(default_factory=dict)
    ranked_turn: bool = True
    class_id: str = ""
    pass_idx: int = 0

    @property
    def live(self) -> bool:
        return any(b.supports and not b.closed for b in self.boxes)

    @property
    def upper(self) -> float:
        return max(b.estimate.upper_bound for b in self.boxes if b.supports and not b.closed)

    def score(self, t: int, reference: float | None, bounds: bool) -> float:
        progress = self.feas_progress if reference is None else self.gain
        score = progress / max(self.cpu, 1e-6) + math.sqrt(math.log1p(t) / (1 + self.visits))
        if bounds and reference is not None:
            average = self.cpu / max(1, self.visits)
            gap_rate = max(0., self.upper - reference) / max(average, 1e-6)
            # A bounded bonus, including the limit at an infinite envelope.
            score += 1.0 - 1.0 / (1.0 + gap_rate)
        return score

    def next_pair(self, instance_id: str, seed: int, arena: ArenaAdapter | None = None,
                  *, routing: bool = True) -> tuple[_Box, Support]:
        """Alternate learned rankings with a random permutation without replacement."""
        # Stale entries must consume neither a turn nor a draw.
        live = {(b.spec.box_id, s) for b in self.boxes if not b.closed for s in b.supports}
        self.pending = {k: b for k, b in self.pending.items() if k in live}
        if not self.pending:
            # Always permute the complete immutable catalogue before applying cuts.
            pairs = [(b, s) for b in self.boxes for s in b.spec.supports]
            _class_order_rng(instance_id, seed, self.class_id, self.pass_idx).shuffle(pairs)
            self.pass_idx += 1
            self.pending = {(b.spec.box_id, s): b for b, s in pairs if (b.spec.box_id, s) in live}
            self.ranked_turn = True
        null = next(((b.spec.box_id, ()) for b in self.boxes
                     if (b.spec.box_id, ()) in self.pending), None)
        if null is not None:
            key = null
        else:
            key = next(reversed(self.pending))
            if routing and self.ranked_turn and any(b.scores for b in self.boxes):
                key = max(reversed(self.pending), key=lambda k: _score_support(
                    arena, self.pending[k].spec, k[1], self.pending[k].scores
                ))
            self.ranked_turn = not self.ranked_turn
        return self.pending.pop(key), key[1]


def _completed_stamp(elapsed: float, start: float, limit: float) -> float | None:
    """Include work completed exactly at the deadline even after rebasing."""
    if not isinstance(elapsed, Real) or not math.isfinite(elapsed) or elapsed < 0:
        return None
    stamp = limit if elapsed == limit - start else start + elapsed
    return stamp if stamp <= limit else None


def _trace_feasible(row: dict[str, Any]) -> bool:
    feasible = row.get("feasible", False)
    value = row.get("objective")
    return (row.get("status") in (CertStatus.NUMERICAL, CertStatus.VERIFIED)
            and row.get("feasible", True) and row.get("h_ok", feasible) and row.get("g_ok", feasible)
            and isinstance(value, Real) and math.isfinite(value))


def _trace_candidate(row: dict[str, Any]) -> Candidate | None:
    """Recover a recorded design without guessing coordinates from an opaque ID."""
    candidate = row.get("candidate")
    if isinstance(candidate, Candidate):
        return candidate
    data = candidate if isinstance(candidate, dict) else row
    box_id = data.get("box_id")
    support = tuple(data.get("support", ()))
    if box_id and "x" in data and ("z" in data or not support):
        return Candidate(box_id, support, tuple(data["x"]), dict(data.get("z", {})))

    # Legacy atomic traces encode box_id / coordinate tuple / sorted z pairs.
    key = row.get("candidate_id")
    if (not box_id or not isinstance(key, str)
            or not key.startswith(f"{box_id}/(") or "/[" not in key):
        return None
    try:
        coords, pairs = key[len(box_id) + 1:].split("/", 1)
        x, items = literal_eval(coords), literal_eval(pairs)
        if isinstance(x, tuple) and isinstance(items, list):
            z = dict(items)
            if all(math.isfinite(v) for v in (*x, *z.values())):
                return Candidate(box_id, support, x, z)
    except (ArithmeticError, SyntaxError, TypeError, ValueError):
        pass
    return None


def _prefix_candidate(row: dict[str, Any], output: ArmRunResult) -> Candidate | None:
    candidate = _trace_candidate(row)
    if candidate is not None:
        return candidate
    # A summary may identify a trace entry without carrying every design.
    # Never substitute a later winner on the strength of a tied score alone.
    value = row["objective"]
    if row["status"] == CertStatus.VERIFIED:
        if (value != output.best_verified_value or not row.get("candidate_id")
                or row["candidate_id"] != output.best_verified_witness_id):
            return None
        candidate = output.best_verified_candidate
    else:
        if value != output.best_numerical_value:
            return None
        if any(other is not row and other.get("status") == CertStatus.NUMERICAL
               and other.get("objective") == value and _trace_feasible(other)
               for other in output.trace):
            return None
        candidate = output.best_numerical_candidate
    if (candidate is None and value == output.returned_value
            and output.extra.get("returned_status", row["status"]) == row["status"]):
        candidate = output.returned_candidate
    if candidate is not None and (row.get("box_id", candidate.box_id) != candidate.box_id
                                  or tuple(row.get("support", candidate.support)) != candidate.support):
        return None
    return candidate


class _Search:
    def __init__(
        self, arena: ArenaAdapter, arm: str, instance_id: str, seed: int, budget: _Budget,
        frozen: FrozenIncumbentWitness | None, radius: float | None, k_ban: int,
        scheduler_mode: str,
    ):
        self.arena = arena
        self.arm = arm
        self.policy = _POLICIES[arm]
        self.budget = budget
        self.result = ArmRunResult(
            arm, instance_id, seed, None, None, None, None,
            arena.no_solution_floor, False, budget.ledger,
        )
        self.frozen = frozen if self.policy.frozen else None
        if self.policy.frozen:
            self.result.extra["frozen_threshold_mode"] = (
                "objective_pruning_disabled" if frozen is None else "external_witness"
            )
        self.radius = radius
        self.k_ban = k_ban
        self.boxes: list[_Box] = []
        self.box_by_id: dict[str, _Box] = {}
        self._visited_seen: set[tuple[str, Support]] = set()
        self._visited_list: list[list[Any]] = []
        self.pre_ff_support_cpu: dict[tuple[str, Support], float] = {}
        self._pre_ff_cpu_complete = True
        self.logged_support_cuts: set[tuple[str, Support]] = set()
        self.shadows: set[tuple[str, float, float]] = set()
        self.numerical_id: str | None = None
        # Bound solves and scheduling draws must not advance the sampler.
        self.bound_rng = _rng(seed, "bound")
        self.order_rng = _rng(seed, "scheduler")
        self.sample_rng = _rng(seed, "sampler")
        self.scheduler_mode = scheduler_mode
        self.refine = getattr(arena, "refine", None)
        self.restart_counts: dict[tuple[str, Support], int] = {}
        self.support_bounds: dict[tuple[str, Support, tuple[str, ...]], BoxBound | None] = {}
        self.seen_cert_sigs: set[tuple[Any, ...]] = set()
        self.proof_scopes: set[tuple[str, str, tuple[Any, ...]]] = set()
        self.inconclusive_scopes: set[tuple[str, str]] = set()
        self.local_eval_count = self.proof_calls = self.useful_proofs = 0
        self.local_eval_cpu_total = self.proof_cpu_total = 0.0
        self.avoided_supports_total = 0
        if self.policy.feedback:
            self.result.extra["proofs_skipped_by_gate"] = 0

    def solve_bound(self, box: _Box) -> None:
        # Recheck cached rows as well as newly submitted ones before a solve.
        for key, row in list(box.rows.items()):
            if not box.accepts(row):
                self.result.ledger.n_rejected_foreign_rows += 1
                del box.rows[key]
        bound, _ = self.budget.call(
            "relaxation_sec", self.arena.compute_box_bound,
            box.spec, tuple(box.rows.values()), self.bound_rng,
        )
        if not isinstance(bound, BoxBound):
            bound = BoxBound(*bound)
        box.update(bound)

    def log_cut(self, box: _Box, bound: BoxBound, threshold: float,
                witness: str | None, shadow: bool) -> None:
        result = self.result
        spec = box.spec
        stamp = self.budget.check()
        notes = bound.notes
        if bound.status == CertStatus.VERIFIED and bound.upper_bound == -math.inf:
            notes = f"Certified infeasible. {notes}".rstrip()
        self.add_box_cut(CutLogEntry(
            cut_id=f"{self.arm}:{len(result.cuts) + 1}",
            model_version=self.arena.model_version, box_id=spec.box_id,
            support=(), units=self.arena.units, upper_bound=bound.upper_bound,
            incumbent_value=_threshold(threshold, allow_missing=witness is None),
            incumbent_witness_id=witness,
            rounding_enclosure=bound.rounding_enclosure,
            relaxation_residual=bound.relaxation_residual,
            status=CertStatus.NUMERICAL if shadow else CertStatus.VERIFIED,
            proof_method=bound.proof_method, shadow_only=shadow,
            children=tuple(spec.metadata.get("children", ())),
            timestamp_cpu_sec=stamp, notes=notes,
            scope_fingerprint=spec.scope_fingerprint,
        ))

    def log_support_exclusion(
        self, box: _Box, supports: Iterable[Support], proof_method: str,
        stamp: float | None = None, *, notes: str = "", witness_id: str | None = None,
        threshold: float | None = None, scope_fingerprint: str | None = None,
        upper_bound: float = -math.inf, proof_refs: tuple[str, ...] = (),
        rounding_enclosure: tuple[float, float] | None = None,
        relaxation_residual: float | None = None,
    ) -> None:
        """Record a batch against the incumbent at the time the proof completed."""
        if stamp is None:
            stamp = self.budget.check()
        if threshold is None:
            threshold, witness_id = self.pruning_incumbent()
        incumbent = (-math.inf if threshold is None
                     else _threshold(threshold, allow_missing=witness_id is None))
        if upper_bound == -math.inf:
            notes = f"Certified infeasible. {notes}".rstrip()
        # Delegates can supply their own independently numbered :support: cuts.
        kind = "exclusion" if self.arm in (*_STATIC_METHODS, "D_domain_rival") else "support"
        for support in supports:
            self.add_support_cut(CutLogEntry(
                cut_id=f"{self.arm}:{kind}:{len(self.result.support_cuts) + 1}",
                model_version=self.arena.model_version, box_id=box.spec.box_id,
                support=support, units=self.arena.units, upper_bound=upper_bound,
                incumbent_value=incumbent,
                incumbent_witness_id=witness_id, rounding_enclosure=rounding_enclosure,
                relaxation_residual=relaxation_residual, status=CertStatus.VERIFIED,
                proof_method=proof_method, shadow_only=False, children=(),
                timestamp_cpu_sec=stamp, notes=notes,
                scope_fingerprint=scope_fingerprint or box.spec.scope_fingerprint,
                proof_refs=proof_refs,
            ))

    def add_box_cut(self, cut: CutLogEntry) -> None:
        result = self.result
        result.cuts.append(cut)
        if cut.shadow_only:
            result.ledger.n_shadow_cuts += 1
            return
        result.ledger.n_cuts += 1
        if cut.box_id in self.box_by_id:
            self.box_by_id[cut.box_id].closed = True
        if cut.box_id not in result.pruned_box_ids:
            result.pruned_box_ids.append(cut.box_id)

    def add_support_cut(self, cut: CutLogEntry) -> None:
        # Imported support cuts may repeat a decision already proved by a row.
        if not cut.shadow_only:
            key = (cut.box_id, cut.support)
            if key in self.logged_support_cuts:
                return
            self.logged_support_cuts.add(key)
        self.result.support_cuts.append(cut)
        self.result.ledger.n_support_cuts += int(not cut.shadow_only)
        # Keep the original dictionary format for callers inspecting extra.
        self.result.extra.setdefault("support_cuts", []).append({
            "cut_id": cut.cut_id, "box_id": cut.box_id, "support": cut.support,
            "scope_fingerprint": cut.scope_fingerprint, "upper_bound": cut.upper_bound,
            "status": cut.status, "proof_method": cut.proof_method, "row_ids": cut.proof_refs,
            "incumbent_value": None if cut.incumbent_value == -math.inf else cut.incumbent_value,
            "incumbent_witness_id": cut.incumbent_witness_id,
            "timestamp_cpu_sec": cut.timestamp_cpu_sec, "shadow_only": cut.shadow_only,
        })

    def pruning_incumbent(self) -> tuple[float | None, str | None]:
        if self.policy.frozen:
            if self.frozen is None:
                return None, None
            return _threshold(self.frozen.value), self.frozen.witness_id
        value = self.result.best_verified_value
        return (None if value is None else _threshold(value)), self.result.best_verified_witness_id

    def close_covered(self, box: _Box, notes: str = "") -> None:
        """Only a verified cover of the original support set can close the box."""
        if box.closed or not all(s in box.excluded or s in box.pruned_supports
                                 for s in box.spec.supports):
            return
        upper = max((v for s, v in box.pruned_supports.items() if s not in box.excluded),
                    default=-math.inf)
        threshold, witness = self.pruning_incumbent()
        if upper != -math.inf and (threshold is None or not upper < threshold):
            return
        method = "verified support exclusions" if upper == -math.inf else "verified support bounds"
        bound = BoxBound(upper, CertStatus.VERIFIED, method, notes=notes)
        box.update(bound)
        self.log_cut(box, bound, -math.inf if threshold is None else threshold, witness, False)

    def prune_support(self, box: _Box, support: Support) -> bool:
        solve = getattr(self.arena, "support_bound", None)
        if not self.policy.bounds or not callable(solve):
            return False
        key = (box.spec.box_id, support, tuple(sorted(box.rows)))
        if key not in self.support_bounds:
            bound, _ = self.budget.call("relaxation_sec", solve, box.spec, support,
                                        tuple(box.rows.values()))
            if bound is not None and not isinstance(bound, BoxBound):
                bound = BoxBound(*bound)
            self.support_bounds[key] = bound
        bound = self.support_bounds[key]
        if bound is None or bound.status != CertStatus.VERIFIED:
            return False
        threshold, witness = self.pruning_incumbent()
        upper = bound.upper_bound
        if upper != -math.inf and (threshold is None or not upper < threshold):
            return False
        self.log_support_exclusion(
            box, (support,), bound.proof_method, notes=bound.notes, witness_id=witness,
            threshold=threshold, upper_bound=upper, proof_refs=key[2],
            rounding_enclosure=bound.rounding_enclosure,
            relaxation_residual=bound.relaxation_residual,
        )
        box.pruned_supports[support] = upper
        box.supports.remove(support)
        self.close_covered(box)
        return True

    def compare(self, box: _Box) -> None:
        if box.closed or (not box.supports and box.verified.upper_bound != -math.inf):
            return
        result = self.result
        live = result.best_verified_value
        if live is not None:
            live = _threshold(live)
        threshold, witness = self.pruning_incumbent()
        upper = box.verified.upper_bound
        # An empty relaxation is an independent proof of infeasibility.
        # No finite bound can prune without a proof incumbent.
        if upper == -math.inf or (threshold is not None and upper < threshold):
            self.log_cut(box, box.verified, -math.inf if threshold is None else threshold,
                         witness, False)
            return
        key = box.spec.box_id
        if self.policy.frozen:
            if live is not None and upper < live and key not in result.counterfactual_pruned_box_ids:
                result.counterfactual_pruned_box_ids.append(key)
        elif result.best_numerical_value is not None and (
            live is None or result.best_numerical_value > live
        ):
            threshold = result.best_numerical_value
            witness = self.numerical_id
        estimate = box.estimate
        if threshold is not None and estimate.upper_bound < threshold:
            signature = (key, estimate.upper_bound, threshold)
            if signature not in self.shadows:
                self.shadows.add(signature)
                self.log_cut(box, estimate, threshold, witness, True)

    def promote_proof(self, value: float, witness_id: str | None,
                      candidate: Candidate | None) -> bool:
        result = self.result
        if result.best_verified_value is not None and value <= result.best_verified_value:
            return False
        result.best_verified_value = value
        result.best_verified_witness_id = witness_id
        result.best_verified_candidate = candidate
        return True

    def validate_frozen(self, witness: FrozenIncumbentWitness) -> None:
        """Recheck the external threshold without promoting it as a search result."""
        candidate = witness.candidate
        spec = next((b.spec for b in self.boxes if b.spec.box_id == candidate.box_id), None)
        if (spec is None or candidate.support not in spec.supports
                or (spec.scope_fingerprint and witness.scope_fingerprint != spec.scope_fingerprint)):
            raise ValueError("frozen witness does not match its proof scope")
        ev = self.arena.evaluate(candidate, False)
        if not ev.feasible:
            raise ValueError("frozen witness is infeasible")
        certify = getattr(self.arena, "certify_witness", None)
        if callable(certify):
            status, lower, _ = certify(candidate, ev)
        else:
            status, lower = ev.status, ev.objective
        # Check both the threshold in use and the claim before downward rounding.
        value = _exact_incumbent(witness.value)
        claim = getattr(witness, "_exact_value", value)
        if status != CertStatus.VERIFIED or max(claim, value) > _exact_incumbent(lower):
            raise ValueError("frozen witness value lacks a verified lower bound")

    def certify(self, candidate: Candidate, ev: EvalResult) -> bool:
        incumbent = self.result.best_verified_value
        if (not ev.feasible or ev.status != CertStatus.NUMERICAL
                or (incumbent is not None and ev.objective <= incumbent)):
            return False
        certify = getattr(self.arena, "certify_witness", None)
        if not callable(certify):
            return False
        (status, lower, _), _ = self.budget.call("proof_sec", certify, candidate, ev)
        if status != CertStatus.VERIFIED or lower is None or not math.isfinite(lower):
            return False
        return self.promote_proof(lower, ev.candidate_id, candidate)

    def track_visit(self, box_id: str, support: Support, cpu: float | None = None) -> None:
        """Keep first-visit order and aggregate only measured evaluation CPU."""
        key = (box_id, support)
        if key not in self._visited_seen:
            self._visited_seen.add(key)
            self._visited_list.append([box_id, list(support)])
        if cpu is not None and self.result.first_feasible_cpu_sec is None:
            self.pre_ff_support_cpu[key] = self.pre_ff_support_cpu.get(key, 0.) + max(0., cpu)

    def record(self, candidate: Candidate, ev: EvalResult, stamp: float,
               *, eval_cpu: float | None = None) -> bool:
        """Record a completed observation and report whether either best changed."""
        self.track_visit(candidate.box_id, candidate.support, eval_cpu)
        result = self.result
        ledger = result.ledger
        ledger.n_evals += 1
        ledger.n_base_evals += int(candidate.is_null)
        ledger.n_lift_evals += int(not candidate.is_null)
        result.trace.append({
            "cpu_sec": stamp, "box_id": candidate.box_id, "support": candidate.support,
            "candidate_id": ev.candidate_id, "objective": ev.objective,
            "h_ok": ev.h_ok, "g_ok": ev.g_ok, "status": ev.status,
        })
        if ev.status == CertStatus.UNKNOWN:
            ledger.n_unknowns += 1
            return False
        if not ev.feasible:
            ledger.n_failures += 1
            return False
        if result.first_feasible_cpu_sec is None:
            result.first_feasible_cpu_sec = stamp
        return self.merge_feasible(ev.status, ev.objective, ev.candidate_id, candidate)

    def merge_feasible(self, status: CertStatus, value: float, candidate_id: str | None,
                       candidate: Candidate | None) -> bool:
        """Prefer direct verification on ties, keeping observed and proof scores separate."""
        result = self.result
        if (not result.feasible or value > result.returned_value
                or (value == result.returned_value and status == CertStatus.VERIFIED
                    and result.extra["returned_status"] != CertStatus.VERIFIED)):
            result.feasible = True
            result.returned_value = value
            result.returned_candidate = candidate
            result.extra["returned_status"] = status
        if status == CertStatus.VERIFIED:
            return self.promote_proof(value, candidate_id, candidate)
        if result.best_numerical_value is not None and value <= result.best_numerical_value:
            return False
        result.best_numerical_value = value
        result.best_numerical_candidate = candidate
        self.numerical_id = candidate_id
        return True

    def proof_worthwhile(self, box: _Box) -> bool:
        if self.proof_calls < 2 or self.local_eval_count < 2:
            return True
        p_useful = (self.useful_proofs + 1.0) / (self.proof_calls + 2.0)
        n_avoided = (self.avoided_supports_total / self.useful_proofs
                     if self.useful_proofs else max(1.0, 0.25 * len(box.supports)))
        c_local = self.local_eval_cpu_total / self.local_eval_count
        c_proof = self.proof_cpu_total / self.proof_calls
        if p_useful * n_avoided * c_local <= 1.5 * c_proof:
            self.result.extra["proofs_skipped_by_gate"] += 1
            return False
        return True

    def route_certificate(self, box: _Box, cert: ViolationCert, stamp: float) -> bool:
        excluded = box.route(cert, update_scores=self.policy.routing,
                             apply_exclusions=self.policy.feedback)
        if excluded is None:
            self.result.ledger.n_rejected_foreign_rows += 1
            return False
        if excluded:
            self.log_support_exclusion(
                box, excluded, f"violation certificate ({cert.mode})", stamp,
                notes=cert.notes, scope_fingerprint=cert.scope_fingerprint,
            )
        return True

    def apply_rows(self, box: _Box, rows: Iterable[ResourceCutRow], stamp: float) -> bool:
        changed = False
        for row in rows:
            if not box.accepts(row):
                self.result.ledger.n_rejected_foreign_rows += 1
                continue
            if row.status == CertStatus.VERIFIED:
                changed |= self.apply_verified_row(box, row, stamp)
        return changed

    def apply_verified_row(self, box: _Box, row: ResourceCutRow, stamp: float) -> bool:
        if row.row_id in box.rows:
            return False
        box.rows[row.row_id] = row
        self.result.resource_rows.append(row)
        self.result.ledger.n_resource_rows += 1
        if excluded := box.exclude(row.excluded_supports):
            self.log_support_exclusion(
                box, excluded, row.proof_method, stamp,
                notes=row.notes, scope_fingerprint=row.scope_fingerprint, proof_refs=(row.row_id,),
            )
        return True

    def feedback(self, box: _Box, candidate: Candidate, cert: ViolationCert,
                 sig: tuple[Any, ...], stamp: float) -> None:
        # Applied proofs live in the box's rows and exclusions for the whole run.
        # Empty outcomes also suppress retries from different failure signatures.
        box_scope = (box.spec.scope_fingerprint or box.spec.box_id, cert.scope_fingerprint or "")
        scope = (*box_scope, sig)
        changed = self.apply_rows(box, cert.resource_rows, stamp)
        prove = getattr(self.arena, "prove_resource_rows", None)
        before = len(box.supports)
        attempted = (callable(prove) and scope not in self.proof_scopes
                     and box_scope not in self.inconclusive_scopes and self.proof_worthwhile(box))
        if attempted:
            ledger = self.result.ledger
            start = ledger.proof_sec
            rows, stamp = self.budget.call("proof_sec", prove, candidate, cert)
            self.proof_cpu_total += ledger.proof_sec - start
            self.proof_calls += 1
            self.proof_scopes.add(scope)
            if not rows:
                self.inconclusive_scopes.add(box_scope)
            # Some adapters promote a diagnostic to verified inside the proof.
            if cert.support != candidate.support or cert.box_id != candidate.box_id:
                raise ValueError("certificate does not describe the evaluated candidate")
            self.route_certificate(box, cert, stamp)
            new_rows = self.apply_rows(box, rows, stamp)
            changed |= new_rows
        if changed and self.policy.bounds:
            self.solve_bound(box)
            self.compare(box)
        if attempted:
            avoided = before if box.closed else before - len(box.supports)
            if new_rows or avoided:
                self.useful_proofs += 1
                self.avoided_supports_total += avoided

    def route_endpoint(self, box: _Box, res: RefinementResult, trace: dict[str, Any],
                       stamp: float, *, eager: bool) -> None:
        candidate, ev = res.candidate, res.eval_result
        if (not (self.policy.routing or self.policy.feedback) or box.closed
                or ev.feasible or ev.status == CertStatus.UNKNOWN):
            return
        sig = ((candidate.box_id, candidate.support, tuple(res.failure_signature))
               if res.failure_signature is not None
               else (candidate.box_id, candidate.support, ev.h_ok, ev.g_ok))
        cert = ev.violation_cert
        if cert is None and sig not in self.seen_cert_sigs:
            extract = getattr(self.arena, "extract_violation_cert", None)
            if callable(extract):
                cert, stamp = self.budget.call(
                    "cert_sec", extract, candidate, ev, res.derivative_cache,
                    **_optional_kwargs(extract, include_scores=self.policy.routing),
                )
            elif not eager:
                key = (candidate.box_id, candidate.support)
                diagnostic, stamp, cpu = self.evaluate_support(
                    key, self.arena.evaluate, candidate, extract_cert=True,
                )
                self.track_visit(*key, cpu)
                cert = diagnostic.violation_cert
        self.seen_cert_sigs.add(sig)
        if cert is None:
            return
        if cert.box_id != candidate.box_id or cert.support != candidate.support:
            raise ValueError("certificate does not describe the evaluated candidate")
        if not self.route_certificate(box, cert, stamp):
            return
        if self.policy.feedback:
            self.feedback(box, candidate, cert, sig, stamp)
        trace["excluded_supports"] = tuple(sorted(box.excluded))
        self.close_covered(box, cert.notes)

    def sweep(self, active: list[_Box]) -> Iterator[tuple[_Box, Support]]:
        """Randomize ties. Visit unranked survivors as well as preferred repairs."""
        if self.arm == "B2_flat_joint":
            pairs = [(box, s) for box in active for s in box.supports]
            self.order_rng.shuffle(pairs)
            yield from pairs
            return

        self.order_rng.shuffle(active)
        if self.policy.bounds:
            active.sort(key=lambda b: b.estimate.upper_bound, reverse=True)
        for box in active:
            if box.closed:
                continue
            if () in box.supports:
                yield box, ()
            # Read the scores and surviving supports after the null diagnostic.
            lifts = [s for s in box.supports if s]
            self.order_rng.shuffle(lifts)
            if self.policy.routing:
                lifts.sort(key=lambda s: sum(box.scores.get(j, 0.0) for j in s), reverse=True)
            for support in lifts:
                if not box.closed and support in box.supports:
                    yield box, support

    def blacklist(self, box: _Box, x: tuple[float, ...]) -> None:
        box.failed_bases.append(x)
        if self.radius is None:
            if len(box.failed_bases) >= self.k_ban:
                box.closed = True
                self.result.extra.setdefault("blacklisted_box_ids", []).append(box.spec.box_id)
        elif sum(math.dist(x, y) <= self.radius for y in box.failed_bases) >= self.k_ban:
            box.banned_centers.append(x)
            self.result.extra.setdefault("blacklisted_regions", []).append((box.spec.box_id, x))

    def search_classes(self) -> None:
        groups: dict[str, _ClassState] = {}
        for box in self.boxes:
            class_id = box.spec.class_id
            groups.setdefault(class_id, _ClassState(class_id=class_id)).boxes.append(box)
        classes = [groups[key] for key in sorted(groups)]
        _class_roster_rng(self.result.instance_id, self.result.seed).shuffle(classes)
        classes = [group for group in classes if group.live]
        if self.policy.bounds:
            classes.sort(key=lambda group: group.upper, reverse=True)
        self.result.extra["initial_class_order"] = [group.class_id for group in classes]
        warmup = deque(classes)
        rotation = deque(classes)
        cyclic_cpu = ucb_cpu = 0.0
        t = 0
        while classes := [group for group in classes if group.live]:
            start = self.budget.check()
            result = self.result
            reference = result.returned_value if result.feasible else result.best_verified_value
            warming = bool(warmup)
            cyclic = cyclic_cpu < 0.25 * (cyclic_cpu + ucb_cpu)
            if warming:
                group = warmup.popleft()
                if not group.live:
                    continue
            elif cyclic:
                while not rotation[0].live:
                    rotation.popleft()
                group = rotation[0]
                rotation.rotate(-1)
            else:
                group = max(classes, key=lambda g: g.score(t, reference, self.policy.bounds))

            # An interrupted solver still consumes the class's opportunity.
            first = len(result.trace)
            while group.live:
                self.budget.check()
                pair = group.next_pair(result.instance_id, result.seed, self.arena,
                                       routing=self.policy.routing)
                if self.visit(*pair) != "screened":
                    break
            elapsed = max(self.budget.elapsed() - start, 1e-6)
            group.cpu += elapsed
            group.visits += 1
            t += 1
            if not warming:
                if cyclic:
                    cyclic_cpu += elapsed
                else:
                    ucb_cpu += elapsed
            if reference is not None:
                group.gain += max(0., result.returned_value - reference)
            else:
                # The two required feasibility checks give a common progress
                # measure even for adapters with no continuous violation metric.
                group.feas_progress = max(group.feas_progress, max((
                    0.5 * (int(row["h_ok"]) + int(row["g_ok"]))
                    for row in result.trace[first:] if row["status"] != CertStatus.UNKNOWN
                ), default=0.))

    def observe_refinement(self, box: _Box, support: Support, res: RefinementResult,
                           stamp: float, *, eager: bool, call_start: float, eval_cpu: float) -> None:
        def validate(candidate: Candidate) -> None:
            if candidate.box_id != box.spec.box_id or candidate.support != support:
                raise ValueError("refinement changed the requested box or support")

        # A solver may include its best point and endpoint in the trace already.
        # Record the entire completed batch before any interruptible proof work.
        observations = list(res.observations)
        recorded_ids = {id(ev) for _, ev in observations}
        for candidate, ev in ((res.best_feasible_candidate, res.best_feasible_eval),
                              (res.candidate, res.eval_result)):
            if candidate is None or ev is None:
                continue
            if id(ev) in recorded_ids:
                validate(candidate)
            else:
                observations.append((candidate, ev))
                recorded_ids.add(id(ev))
        offsets = getattr(res, "observation_cpu_offsets", ())
        if len(offsets) != len(res.observations):
            offsets = ()
        # A successful observation can occur partway through a solver batch.
        # Count the prefix through that observation once, before any proof work.
        if offsets and self.result.first_feasible_cpu_sec is None:
            for (_, ev), offset in zip(res.observations, offsets):
                if ev.feasible:
                    eval_cpu = min(eval_cpu, max(0., offset))
                    break
        self.track_visit(box.spec.box_id, support, eval_cpu)
        feasible = []
        improved = False
        for i, (candidate, ev) in enumerate(observations):
            validate(candidate)
            completed = min(stamp, call_start + max(0., offsets[i])) if i < len(offsets) else stamp
            improved |= self.record(candidate, ev, completed)
            if ev is res.eval_result:
                endpoint_trace = self.result.trace[-1]
            if ev.feasible:
                feasible.append((candidate, ev))
        if self.policy.bounds:
            for candidate, ev in feasible:
                improved |= self.certify(candidate, ev)
            if improved:
                for other in self.boxes:
                    self.compare(other)
        endpoint = res.eval_result
        if (self.arm == "B3_blacklist" and not support
                and not endpoint.g_ok and endpoint.status != CertStatus.UNKNOWN):
            self.blacklist(box, res.candidate.x)
        self.route_endpoint(box, res, endpoint_trace, stamp, eager=eager)

    def evaluate_support(self, key: tuple[str, Support], func: Callable[..., _T],
                         *args, **kwargs) -> tuple[_T, float, float]:
        """Use the ledger's disjoint evaluation charge, including interrupted calls."""
        category = "eval_lift_sec" if key[1] else "eval_base_sec"
        ledger = self.result.ledger
        before = getattr(ledger, category)
        try:
            value, stamp = self.budget.call(category, func, *args, **kwargs)
        except _Deadline:
            cost = getattr(ledger, category) - before
            if cost > 0:
                self.track_visit(*key, cost)
            raise
        cost = getattr(ledger, category) - before
        if value is None:
            self.track_visit(*key, cost)
        return value, stamp, cost

    def visit(self, box: _Box, support: Support) -> Literal["screened", "interrupted", "used"]:
        """Only screening or sampler exhaustion permits an immediate retry."""
        if self.prune_support(box, support):
            return "screened"
        refining = callable(self.refine)
        legacy = self.scheduler_mode == "sweep" and not refining
        # Preserve the legacy blacklist's consecutive null retries. Refiners
        # get one quantum at a time, with bans tracked across restarts.
        attempts = self.k_ban if legacy and self.arm == "B3_blacklist" and not support else 1
        key = (box.spec.box_id, support)
        ledger = self.result.ledger
        for _ in range(attempts):
            self.budget.check()
            restart = self.restart_counts.get(key, 0)
            rng = self.sample_rng if legacy else _keyed_rng(
                self.result.instance_id, self.result.seed, box.spec.box_id, support, restart
            )
            self.restart_counts[key] = restart + 1
            hint = (box.scores.copy() or None) if self.policy.routing else None
            start = None
            # With an explicit radius, inspect the proposed start before
            # spending a quantum on a previously blacklisted neighborhood.
            if not refining or (self.radius is not None and box.banned_centers):
                start = self.arena.sample_candidate(box.spec, support, rng, ranking_hint=hint)
                self.budget.check()
                if start is None:
                    box.supports.remove(support)
                    return "screened"
                if start.box_id != box.spec.box_id or start.support != support:
                    raise ValueError("sampler changed the requested box or support")
                if self.radius is not None and any(
                    math.dist(start.x, x) <= self.radius for x in box.banned_centers
                ):
                    return "used"
            if refining:
                call_start = self.budget.check()
                remaining = ledger.cpu_deadline_sec - call_start
                quantum = min(remaining, max(0.5, ledger.cpu_deadline_sec / 12.0))
                # None requests a fresh start from this support's own stream.
                res, stamp, cost = self.evaluate_support(
                    key, self.refine, box.spec, support, start, quantum,
                    active_constraints=box.active_constraints.get(support, ()),
                    rng=rng, ranking_hint=hint, extract_cert=False,
                )
                if res is None:
                    return "interrupted"
                box.active_constraints[support] = res.active_constraints
                if isinstance(res, RefinementResult) and res.exhausted:
                    box.supports.remove(support)
            else:
                ev, stamp, cost = self.evaluate_support(
                    key, self.arena.evaluate, start,
                    extract_cert=self.policy.routing or self.policy.feedback,
                )
                call_start = stamp
                res = RefinementResult(start, ev)
            # A skipped support avoids one local solve, including its internal evaluations.
            self.local_eval_count += 1
            self.local_eval_cpu_total += cost
            self.observe_refinement(box, support, res, stamp, call_start=call_start,
                                    eager=not refining, eval_cpu=cost)
            if (box.closed or res.eval_result.g_ok or res.eval_result.status == CertStatus.UNKNOWN):
                break
        return "used"

    def merge_delegate_cuts(self, start: float, cuts: Iterable[CutLogEntry],
                            support_cuts: Iterable[CutLogEntry]) -> None:
        limit = self.result.ledger.cpu_deadline_sec
        for cut in cuts:
            stamp = _completed_stamp(cut.timestamp_cpu_sec, start, limit)
            if stamp is not None:
                self.add_box_cut(replace(cut, timestamp_cpu_sec=stamp))
        for cut in support_cuts:
            stamp = _completed_stamp(cut.timestamp_cpu_sec, start, limit)
            if stamp is not None:
                self.add_support_cut(replace(cut, timestamp_cpu_sec=stamp))
                if not cut.shadow_only and cut.box_id in self.box_by_id:
                    self.box_by_id[cut.box_id].exclude((cut.support,))

    def track_atomic_observation(self, row: dict[str, Any]) -> None:
        # Legacy delegate timestamps include overhead and cannot identify evaluation CPU.
        candidate = row.get("candidate")
        if isinstance(candidate, Candidate):
            self.track_visit(candidate.box_id, candidate.support)
        else:
            data = candidate if isinstance(candidate, dict) else row
            if data.get("box_id") and "support" in data:
                self.track_visit(data["box_id"], tuple(data["support"]))

    def recover_prefix(self, output: ArmRunResult, start: float, end: float) -> None:
        """Retain only timestamped work when an atomic delegate is interrupted."""
        result = self.result
        ledger = result.ledger
        limit = ledger.cpu_deadline_sec
        if "frontier" in output.extra:
            result.extra["frontier"] = output.extra["frontier"]
        self.budget.charge_partial(output.ledger, min(limit, end) - start)
        if result.first_feasible_cpu_sec is None:
            # There is no way to split a late aggregate charge at the deadline.
            self._pre_ff_cpu_complete = False

        best = {}
        for item in output.trace:
            stamp = _completed_stamp(item.get("cpu_sec"), start, limit)
            if stamp is None:
                continue
            self.track_atomic_observation(item)
            result.trace.append({**item, "cpu_sec": stamp})
            candidate = item.get("candidate")
            data = candidate if isinstance(candidate, dict) else item
            support = data.get("support", getattr(candidate, "support", ()))
            ledger.n_evals += 1
            ledger.n_base_evals += int(not support)
            ledger.n_lift_evals += int(bool(support))
            status = item.get("status")
            if status not in (CertStatus.NUMERICAL, CertStatus.VERIFIED):
                ledger.n_unknowns += 1
                continue
            if not _trace_feasible(item):
                ledger.n_failures += 1
                continue
            if result.first_feasible_cpu_sec is None or stamp < result.first_feasible_cpu_sec:
                result.first_feasible_cpu_sec = stamp
            if status not in best or item["objective"] > best[status]["objective"]:
                best[status] = item

        for status, row in best.items():
            self.merge_feasible(status, row["objective"], row.get("candidate_id"),
                                _prefix_candidate(row, output))
        self.merge_delegate_cuts(start, output.cuts, _support_cuts(output))

    def accept_atomic(self, output: ArmRunResult, start: float, end: float) -> None:
        """Merge a complete delegate ledger and rebase its timestamps once."""
        result = self.result
        ledger = result.ledger
        # Subtracting the pre-delegation CPU can lose a last bit. The charge
        # itself is still capped at the measured interval.
        if output.ledger.total_cpu_sec > end - start + math.ulp(end):
            raise ValueError("delegate claims more CPU than its measured runtime")
        self.budget.charge_partial(output.ledger, end - start)
        # Count imported evidence once. Older summary-only delegates may lack logs.
        derived = {"n_cuts_before_first_feasible"}
        if output.cuts:
            derived.update(("n_cuts", "n_shadow_cuts"))
        if getattr(output, "support_cuts", ()) or output.extra.get("support_cuts"):
            derived.add("n_support_cuts")
        for key, count in vars(output.ledger).items():
            if key.startswith("n_") and key not in derived:
                setattr(ledger, key, getattr(ledger, key) + count)
        for box_id, support in output.extra.get("visited_supports", ()):
            self.track_visit(box_id, tuple(support))
        if (result.first_feasible_cpu_sec is None and output.ledger.n_evals
                and "pre_ff_support_cpu" not in output.extra):
            # A legacy summary's missing per-support timings do not mean zero CPU.
            self._pre_ff_cpu_complete = False
        for box_id, support, cpu in output.extra.get("pre_ff_support_cpu", ()):
            self.track_visit(box_id, tuple(support), cpu)
        if output.first_feasible_cpu_sec is not None:
            stamp = start + output.first_feasible_cpu_sec
            if result.first_feasible_cpu_sec is None or stamp < result.first_feasible_cpu_sec:
                result.first_feasible_cpu_sec = stamp
        self.merge_delegate_cuts(start, output.cuts, _support_cuts(output, end - start))
        for row in output.trace:
            self.track_atomic_observation(row)
            if "cpu_sec" in row:
                row["cpu_sec"] += start
            if (output.best_verified_candidate is None and output.best_verified_value is not None
                    and row.get("candidate_id") == output.best_verified_witness_id
                    and row.get("objective") == output.best_verified_value
                    and row.get("status") == CertStatus.VERIFIED and _trace_feasible(row)):
                output.best_verified_candidate = _trace_candidate(row)
            if (output.best_numerical_candidate is None and output.best_numerical_value is not None
                    and row.get("objective") == output.best_numerical_value
                    and row.get("status") == CertStatus.NUMERICAL and _trace_feasible(row)):
                output.best_numerical_candidate = _trace_candidate(row)
        result.trace.extend(output.trace)
        for candidate in (output.best_verified_candidate, output.best_numerical_candidate,
                          output.returned_candidate):
            if candidate is not None:
                self.track_visit(candidate.box_id, candidate.support)
        result.resource_rows.extend(output.resource_rows)
        for box_id in output.pruned_box_ids:
            if box_id not in result.pruned_box_ids:
                result.pruned_box_ids.append(box_id)
        result.counterfactual_pruned_box_ids.extend(output.counterfactual_pruned_box_ids)
        result.extra.update({k: v for k, v in output.extra.items()
                             if not k.startswith("warm_start_")
                             and k not in ("returned_status", "support_cuts")})
        returned_status = output.extra.get("returned_status")
        if output.feasible and returned_status in (CertStatus.VERIFIED, CertStatus.NUMERICAL):
            # An atomic summary may report only the observed winner and a
            # separately certified lower bound for that same candidate.
            verified = returned_status == CertStatus.VERIFIED
            fallback = output.best_verified_candidate if verified else output.best_numerical_candidate
            self.merge_feasible(returned_status, output.returned_value,
                                output.best_verified_witness_id if verified else None,
                                output.returned_candidate or fallback)
        for status, value, witness, candidate in (
            (CertStatus.VERIFIED, output.best_verified_value, output.best_verified_witness_id,
             output.best_verified_candidate),
            (CertStatus.NUMERICAL, output.best_numerical_value, None, output.best_numerical_candidate),
        ):
            if value is None:
                continue
            if candidate is None and value == output.returned_value:
                candidate = output.returned_candidate
            if (status == CertStatus.VERIFIED and output.feasible
                    and returned_status == CertStatus.NUMERICAL and value <= output.returned_value):
                self.promote_proof(value, witness, candidate)
            else:
                self.merge_feasible(status, value, witness, candidate)

    def apply_delegate_event(self, event: DelegateEvent, origin: float, start: float,
                             end: float) -> None:
        ledger = self.result.ledger
        self.budget.charge_event(event, start)
        if end > ledger.cpu_deadline_sec:
            raise _Deadline

        # A row only vouches for the supports it proves in this event.
        accepted_row_scopes: dict[str, set[Support]] = {}
        for row in event.resource_rows:
            box = self.box_by_id.get(row.box_id)
            if box is None or not box.accepts(row) or row.status != CertStatus.VERIFIED:
                ledger.n_rejected_foreign_rows += 1
                continue
            accepted_row_scopes.setdefault(row.box_id, set()).update(row.excluded_supports)
            self.apply_verified_row(box, row, end)

        for box_id, supports in event.excluded_supports.items():
            box = self.box_by_id.get(box_id)
            if box is None:
                ledger.n_rejected_foreign_rows += 1
                continue
            scope = box.spec.scope_fingerprint
            if scope and event.box_scopes.get(box_id) != scope:
                covered = accepted_row_scopes.get(box_id, ())
                accepted = tuple(s for s in supports if s in covered)
                ledger.n_rejected_foreign_rows += len(supports) - len(accepted)
                supports = accepted
            if excluded := box.exclude(supports):
                self.log_support_exclusion(
                    box, excluded, "delegate support exclusion", end,
                    scope_fingerprint=scope or event.box_scopes.get(box_id),
                )

        value = event.witness_verified_value
        if value is not None:
            candidate = event.witness_candidate
            box = self.box_by_id.get(candidate.box_id) if candidate is not None else None
            if (candidate is None or box is None or candidate.support not in box.spec.supports
                    or not math.isfinite(value)
                    or (box.spec.scope_fingerprint
                        and event.witness_scope_fingerprint != box.spec.scope_fingerprint)):
                ledger.n_rejected_foreign_rows += 1
            else:
                self.track_visit(candidate.box_id, candidate.support)
                if self.result.first_feasible_cpu_sec is None:
                    self.result.first_feasible_cpu_sec = end
                self.merge_feasible(CertStatus.VERIFIED, value, event.witness_id, candidate)

        def scoped_cuts(cuts: Iterable[CutLogEntry]) -> Iterator[CutLogEntry]:
            for cut in cuts:
                box = self.box_by_id.get(cut.box_id)
                if box is None or not box.accepts(cut):
                    ledger.n_rejected_foreign_rows += 1
                    continue
                yield cut

        self.merge_delegate_cuts(
            origin, scoped_cuts(event.box_cuts), scoped_cuts(event.support_cuts),
        )

    def delegate(self) -> None:
        budget = self.budget
        ledger = budget.ledger
        initial = {b.spec.box_id: b.verified.upper_bound for b in self.boxes}
        rng = _rng(self.result.seed, "rival")
        if self.arm in _STATIC_METHODS:
            # Charge signature inspection before the origin of the delegate's cut timestamps.
            static = getattr(self.arena, _STATIC_METHODS[self.arm])
            kwargs = _optional_kwargs(static, instance_id=self.result.instance_id, seed=self.result.seed)
        start = budget.check()
        remaining = ledger.cpu_deadline_sec - start
        interrupted = False
        try:
            if self.arm == "P_feasible_first":
                output = self.arena.run_feasible_first(remaining, rng)
            elif self.arm in _STATIC_METHODS:
                output = static(remaining, rng, initial, **kwargs)
            else:
                output = self.arena.run_domain_rival(remaining, rng, initial)
        except _Deadline as exc:
            if not isinstance(exc.result, ArmRunResult):
                raise
            output = exc.result
            interrupted = True
        end = budget.elapsed()
        if isinstance(output, ArmRunResult):
            if interrupted or end > ledger.cpu_deadline_sec:
                self.recover_prefix(output, start, end)
                self.result.extra["timed_out"] = True
            else:
                self.accept_atomic(output, start, end)
            return

        origin = start  # Cut offsets use the whole stream, unlike per-item CPU charges.
        stream = iter(output)
        while True:
            budget.check()
            item = next(stream, None)
            end = budget.elapsed()
            if item is None:
                if end > ledger.cpu_deadline_sec:
                    raise _Deadline
                return
            if isinstance(item, DelegateEvent):
                self.apply_delegate_event(item, origin, start, end)
                start = budget.check()
                continue
            candidate, ev = item
            category = "eval_base_sec" if candidate.is_null else "eval_lift_sec"
            cost = min(end, ledger.cpu_deadline_sec) - start
            if ev.cpu_sec > 0:
                cost = min(cost, ev.cpu_sec)
            before = getattr(ledger, category)
            setattr(ledger, category, before + cost)
            if end > ledger.cpu_deadline_sec:
                self.track_visit(candidate.box_id, candidate.support, cost)
                raise _Deadline
            budget.split_cert_cost(ev, category, cost)
            self.record(candidate, ev, end, eval_cpu=getattr(ledger, category) - before)
            start = budget.check()

    def warm_start(self) -> None:
        prepare = getattr(self.arena, "warm_start_candidate", None)
        if not callable(prepare):
            return
        candidate, _ = self.budget.call("opt_overhead_sec", prepare)
        if candidate is None or (self.arm == "B1_null_only" and not candidate.is_null):
            return
        specs = (self.arena.get_boxes() if self.arm == "P_feasible_first"
                 else (box.spec for box in self.boxes))
        matches = [spec for spec in specs if spec.box_id == candidate.box_id]
        if len(matches) != 1 or candidate.support not in matches[0].supports:
            raise ValueError("warm start requires a legal box and support")
        ev, stamp, cost = self.evaluate_support(
            (candidate.box_id, candidate.support), self.arena.evaluate, candidate, extract_cert=False,
        )
        self.record(candidate, ev, stamp, eval_cpu=cost)
        self.result.extra.update(warm_start_evaluated=True, warm_start_feasible=ev.feasible)
        if self.policy.bounds:
            self.certify(candidate, ev)
            for box in self.boxes:
                self.compare(box)

    def run(self) -> ArmRunResult:
        try:
            if self.frozen is None:
                self.budget.check()
            if self.arm != "P_feasible_first":
                self.boxes = [
                    _Box(spec, [s for s in spec.supports if not s or self.arm != "B1_null_only"])
                    for spec in self.arena.get_boxes()
                ]
                self.box_by_id = {b.spec.box_id: b for b in self.boxes}
                if len(self.box_by_id) != len(self.boxes):
                    raise ValueError("box IDs must be unique")
                if self.frozen is not None:
                    # Validate even at a zero deadline. Bill this indivisible
                    # proof before any bound can use the supplied threshold.
                    start = self.budget.elapsed()
                    self.validate_frozen(self.frozen)
                    ledger = self.result.ledger
                    end = min(self.budget.elapsed(), ledger.cpu_deadline_sec)
                    ledger.proof_sec += max(0., end - start)
                    self.budget.check()
            self.warm_start()
            if self.policy.bounds:
                for box in self.boxes:
                    spec = box.spec
                    box.update(BoxBound(spec.initial_upper_bound, spec.upper_bound_status, "initial envelope"))
                    self.solve_bound(box)
                    # Static delegates may silently skip boxes the initial solve
                    # already proved infeasible, even without a warm start.
                    if self.arm != "D_domain_rival" or self.result.extra.get("warm_start_evaluated"):
                        self.compare(box)
            if self.arm in _DELEGATED_ARMS:
                self.delegate()
            elif self.scheduler_mode == "two_level" and self.arm != "B2_flat_joint":
                self.search_classes()
            else:
                while active := [b for b in self.boxes if not b.closed and b.supports]:
                    self.budget.check()
                    for box, support in self.sweep(active):
                        self.visit(box, support)
        except _Deadline:
            self.result.extra["timed_out"] = True
        result = self.result
        # All cut and feasibility timestamps now share the arm's clock.
        first = result.first_feasible_cpu_sec
        result.ledger.n_cuts_before_first_feasible = sum(
            not cut.shadow_only and (first is None or cut.timestamp_cpu_sec < first)
            for cut in result.cuts
        )
        if self.policy.feedback:
            result.extra["proof_gate_stats"] = {
                "proof_calls": self.proof_calls,
                "useful_proofs": self.useful_proofs,
                "proofs_skipped_by_gate": result.extra["proofs_skipped_by_gate"],
                "inconclusive_scopes": len(self.inconclusive_scopes),
            }
        result.extra.setdefault("timed_out", False)
        result.extra.setdefault("frontier", {
            b.spec.box_id: tuple(b.supports) for b in self.boxes if not b.closed and b.supports
        })
        result.extra.setdefault("returned_status", CertStatus.UNKNOWN)
        # Streamed observations omit interrupted work and solver time between yields.
        result.extra["support_accounting_mode"] = (
            "streamed_partial" if self.arm in _DELEGATED_ARMS else "complete"
        )
        result.extra["visited_supports"] = self._visited_list
        if self._pre_ff_cpu_complete:
            result.extra["pre_ff_support_cpu"] = [
                [box_id, list(support), cpu] for (box_id, support), cpu in self.pre_ff_support_cpu.items()
            ]
        else:
            result.extra["support_cpu_unavailable"] = True
        self.budget.finish()
        return result


def run_arm(
    arena: ArenaAdapter, arm_name: str, *, instance_id: str, seed: int,
    cpu_deadline_sec: float, initial_frozen_incumbent: FrozenIncumbentWitness | None = None,
    enable_blacklist_radius: float | None = None, k_ban: int = 2, reset_caches: bool = True,
    scheduler_mode: str = "auto",
) -> ArmRunResult:
    """Run one policy with separate bound, scheduler and conditional sampler RNGs.

    A supplied witness sets the fixed pruning threshold for M_frozen_inc only.
    It never counts as a returned design. Without it that arm disables
    objective pruning. Numerical comparisons are logged only. By default,
    clear instance-specific proof work before starting the arm's clock.
    Auto scheduling selects two-level CPU allocation for refinement adapters
    and the original sweep for sample-only adapters.
    """
    if arm_name not in ARM_NAMES:
        raise ValueError(f"unknown arm {arm_name!r}")
    method = _STATIC_METHODS.get(arm_name)
    if method and not callable(getattr(arena, method, None)):
        raise ValueError(f"{arm_name} requires the arena to implement {method}")
    if scheduler_mode not in ("auto", "two_level", "sweep"):
        raise ValueError(f"unknown scheduler mode {scheduler_mode!r}")
    if scheduler_mode == "auto":
        scheduler_mode = "two_level" if callable(getattr(arena, "refine", None)) else "sweep"
    if not math.isfinite(cpu_deadline_sec) or cpu_deadline_sec < 0:
        raise ValueError("deadline must be finite and nonnegative")
    witness = initial_frozen_incumbent
    if witness is not None:
        if (not isinstance(witness, FrozenIncumbentWitness)
                or not isinstance(witness.candidate, Candidate)):
            raise ValueError("a frozen threshold requires a FrozenIncumbentWitness")
        _threshold(witness.value)
        if not isinstance(witness.witness_id, str) or not witness.witness_id.strip():
            raise ValueError("a frozen witness requires a nonempty witness_id")
    if not isinstance(k_ban, int) or k_ban < 1:
        raise ValueError("k_ban must be a positive integer")
    if enable_blacklist_radius is not None and not 0 <= enable_blacklist_radius < math.inf:
        raise ValueError("the blacklist radius must be finite and nonnegative")
    reset = getattr(arena, "reset_proof_cache", None)
    if reset_caches and callable(reset):
        reset()
    budget = _Budget(cpu_deadline_sec)
    return _Search(
        arena, arm_name, instance_id, seed, budget, initial_frozen_incumbent,
        enable_blacklist_radius, k_ban, scheduler_mode,
    ).run()


def run_all_arms(
    arena: ArenaAdapter, *, instance_id: str, seed: int, cpu_deadline_sec: float,
    initial_frozen_incumbent: FrozenIncumbentWitness | None = None,
) -> dict[str, ArmRunResult]:
    """Run all supported arms on the same immutable instance with fresh equal budgets."""
    return {
        arm: run_arm(arena, arm, instance_id=instance_id, seed=seed,
                     cpu_deadline_sec=cpu_deadline_sec, reset_caches=True,
                     initial_frozen_incumbent=initial_frozen_incumbent)
        for arm in ARM_NAMES
        if arm not in _STATIC_METHODS or callable(getattr(arena, _STATIC_METHODS[arm], None))
    }


def _support_cuts(result: ArmRunResult, fallback_stamp: float = math.nan) -> Iterator[CutLogEntry]:
    """Replay pre-typed evidence only when there is no authoritative log."""
    typed = getattr(result, "support_cuts", ())
    if typed:
        yield from typed
        return
    for i, row in enumerate(result.extra.get("support_cuts", ()), 1):
        if not isinstance(row, dict):
            continue
        threshold = row.get("incumbent_value")
        yield CutLogEntry(
            cut_id=row.get("cut_id", f"{result.arm}:support:{i}"),
            model_version=row.get("model_version", ""), box_id=row["box_id"],
            support=tuple(row["support"]), units=row.get("units", ""),
            upper_bound=row["upper_bound"],
            incumbent_value=-math.inf if threshold is None else threshold,
            incumbent_witness_id=row.get("incumbent_witness_id"),
            rounding_enclosure=None, relaxation_residual=None,
            status=row.get("status", CertStatus.VERIFIED), proof_method=row.get("proof_method", ""),
            shadow_only=row.get("shadow_only", False), children=(),
            timestamp_cpu_sec=row.get("timestamp_cpu_sec", fallback_stamp),
            scope_fingerprint=row.get("scope_fingerprint", ""),
            proof_refs=tuple(row.get("row_ids", ())),
        )


def verify_cuts_against_oracle(
    run_result: ArmRunResult, oracle_box_values: dict[str, float],
    oracle_support_values: dict[tuple[str, Support], float] | None = None,
) -> dict[str, Any]:
    """Audit real cuts against independent optima at the time of each decision.

    Missing box optima raise KeyError. Missing support optima count as unaudited.
    Use -inf for a proven empty box or support.
    An invalid relaxation need not have discarded an improving design.
    """
    def check(cut: CutLogEntry, optimum: float, invalid: list[str], false: list[str]) -> None:
        if isinstance(optimum, Fraction):
            optimum = _exact(optimum)
        if math.isnan(optimum):
            raise ValueError(f"unresolved oracle value for {cut.box_id}")
        if not cut.upper_bound >= optimum:
            invalid.append(cut.cut_id)
        threshold = _threshold(cut.incumbent_value, allow_missing=cut.incumbent_witness_id is None)
        if optimum > threshold:
            false.append(cut.cut_id)

    invalid, false = [], []
    invalid_support, false_support = [], []
    checked = support_checked = unaudited = 0
    for cut in run_result.cuts:
        if not cut.shadow_only:
            check(cut, oracle_box_values[cut.box_id], invalid, false)
            checked += 1
    for cut in _support_cuts(run_result):
        if cut.shadow_only:
            continue
        key = (cut.box_id, tuple(cut.support))
        if oracle_support_values is None or key not in oracle_support_values:
            unaudited += 1
            continue
        check(cut, oracle_support_values[key], invalid_support, false_support)
        support_checked += 1

    invalid.extend(invalid_support)
    false.extend(false_support)
    run_result.ledger.n_false_cut_flags = len(false)
    return {
        "n_checked": checked,
        "n_support_checked": support_checked,
        "n_unaudited_support_cuts": unaudited,
        "n_invalid_bounds": len(invalid),
        "n_false_cuts": len(false),
        "invalid_bounds": invalid,
        "false_cuts": false,
        "invalid_support_bounds": invalid_support,
        "false_support_cuts": false_support,
    }
