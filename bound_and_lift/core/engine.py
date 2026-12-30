"""Equal single-process CPU budgets for the Phase-0 arms."""

from __future__ import annotations

import math
import time
from ast import literal_eval
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Real
from typing import Any, Callable, Iterator, TypeVar

import numpy as np

from .interval import _exact
from .types import (
    ARM_NAMES, ArenaAdapter, ArmRunResult, BoxBound, BoxSpec, BudgetLedger,
    Candidate, CertStatus, CutLogEntry, EvalResult, FrozenIncumbentWitness,
    ResourceCutRow, Support, ViolationCert, _exact_incumbent, _pruning_threshold,
)

_T = TypeVar("_T")
_ROLE_IDS = {"bound": 1, "scheduler": 2, "sampler": 3, "rival": 4}
_CPU_CATEGORIES = ("relaxation_sec", "eval_base_sec", "eval_lift_sec", "cert_sec", "proof_sec")


def _rng(seed: int, role: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, _ROLE_IDS[role]]))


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

    def finish(self) -> None:
        ledger = self.ledger
        elapsed = self.elapsed()
        ledger.total_wall_sec = time.perf_counter() - self.wall_start
        ledger.overrun_cpu_sec = max(0.0, elapsed - ledger.cpu_deadline_sec)
        # All time outside the measured calls, including setup, candidate
        # sampling, scheduling and logging, is optimizer CPU.
        ledger.opt_overhead_sec = 0.0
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


@dataclass
class _Box:
    spec: BoxSpec
    supports: list[Support]
    verified: BoxBound = BoxBound(math.inf, CertStatus.VERIFIED, "trivial envelope")
    numerical: BoxBound | None = None
    scores: dict[str, float] = field(default_factory=dict)
    rows: dict[str, ResourceCutRow] = field(default_factory=dict)
    excluded: set[Support] = field(default_factory=set)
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

    def route(self, cert: ViolationCert) -> bool:
        if not self.accepts(cert):
            return False
        self.scores.update(cert.ranking_scores)
        if cert.status == CertStatus.VERIFIED:
            allowed = cert.compatible_supports
            if allowed is not None:
                self.excluded.update(s for s in self.spec.supports if s and s not in allowed)
            self.exclude(cert.excluded_supports)
        return True

    def exclude(self, supports: tuple[Support, ...]) -> None:
        self.excluded.update(supports)
        self.supports = [s for s in self.supports if s not in self.excluded]

    def accepts(self, evidence: ResourceCutRow | ViolationCert) -> bool:
        scope = self.spec.scope_fingerprint
        return (evidence.box_id == self.spec.box_id
                and (not scope or evidence.scope_fingerprint == scope))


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
        self.shadows: set[tuple[str, float, float]] = set()
        self.numerical_id: str | None = None
        # Bound solves and scheduling draws must not advance the sampler.
        self.bound_rng = _rng(seed, "bound")
        self.order_rng = _rng(seed, "scheduler")
        self.sample_rng = _rng(seed, "sampler")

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
        ledger = result.ledger
        spec = box.spec
        stamp = self.budget.check()
        notes = bound.notes
        if bound.status == CertStatus.VERIFIED and bound.upper_bound == -math.inf:
            notes = f"Certified infeasible. {notes}".rstrip()
        result.cuts.append(CutLogEntry(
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
        ))
        if shadow:
            ledger.n_shadow_cuts += 1
            return
        ledger.n_cuts += 1
        if result.first_feasible_cpu_sec is None:
            ledger.n_cuts_before_first_feasible += 1
        box.closed = True
        result.pruned_box_ids.append(spec.box_id)

    def compare(self, box: _Box) -> None:
        if box.closed or (not box.supports and box.verified.upper_bound != -math.inf):
            return
        result = self.result
        live = result.best_verified_value
        if live is not None:
            live = _threshold(live)
        threshold = live
        witness = result.best_verified_witness_id
        if self.policy.frozen:
            threshold = _threshold(self.frozen.value) if self.frozen else None
            witness = self.frozen.witness_id if self.frozen else None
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

    def promote_proof(self, value: float, witness_id: str, candidate: Candidate) -> bool:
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

    def record(self, candidate: Candidate, ev: EvalResult, stamp: float) -> bool:
        """Record a completed observation and report whether either best changed."""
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
        # Report the observed objective even when certification supplies a
        # different conservative threshold. Prefer direct verification on ties.
        if (not result.feasible or ev.objective > result.returned_value
                or (ev.objective == result.returned_value and ev.status == CertStatus.VERIFIED
                    and result.extra["returned_status"] != CertStatus.VERIFIED)):
            result.feasible = True
            result.returned_value = ev.objective
            result.returned_candidate = candidate
            result.extra["returned_status"] = ev.status
        if ev.status == CertStatus.VERIFIED:
            return self.promote_proof(ev.objective, ev.candidate_id, candidate)
        if result.best_numerical_value is not None and ev.objective <= result.best_numerical_value:
            return False
        result.best_numerical_value = ev.objective
        result.best_numerical_candidate = candidate
        self.numerical_id = ev.candidate_id
        return True

    def feedback(self, box: _Box, candidate: Candidate, cert: ViolationCert) -> None:
        rows = list(cert.resource_rows)
        prove = getattr(self.arena, "prove_resource_rows", None)
        if prove is not None:
            proved, _ = self.budget.call("proof_sec", prove, candidate, cert)
            rows.extend(proved)
        changed = False
        for row in rows:
            if not box.accepts(row):
                self.result.ledger.n_rejected_foreign_rows += 1
                continue
            if row.status != CertStatus.VERIFIED or row.row_id in box.rows:
                continue
            box.rows[row.row_id] = row
            self.result.resource_rows.append(row)
            self.result.ledger.n_resource_rows += 1
            if row.excluded_supports:
                box.exclude(row.excluded_supports)
            changed = True
        if changed:
            self.result.trace[-1]["excluded_supports"] = tuple(sorted(box.excluded))
            self.solve_bound(box)
            self.compare(box)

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

    def visit(self, box: _Box, support: Support) -> None:
        # B3 retries a failed base before allowing a lift. Bans are heuristic,
        # and never enter the proof cut log.
        attempts = self.k_ban if self.arm == "B3_blacklist" and not support else 1
        for _ in range(attempts):
            self.budget.check()
            candidate = self.arena.sample_candidate(
                box.spec, support, self.sample_rng, ranking_hint=box.scores.copy() or None
            )
            self.budget.check()
            if candidate is None:
                box.supports.remove(support)
                return
            if candidate.box_id != box.spec.box_id or candidate.support != support:
                raise ValueError("sampler changed the requested box or support")
            if self.radius is not None and any(
                math.dist(candidate.x, x) <= self.radius for x in box.banned_centers
            ):
                return
            ev, stamp = self.budget.call(
                "eval_base_sec" if candidate.is_null else "eval_lift_sec",
                self.arena.evaluate, candidate, extract_cert=self.policy.routing,
            )
            improved = self.record(candidate, ev, stamp)
            if self.policy.bounds:
                # A lower-scoring observation may still improve the proof.
                if self.certify(candidate, ev) or improved:
                    for other in self.boxes:
                        self.compare(other)
            if (self.arm == "B3_blacklist" and candidate.is_null
                    and not ev.g_ok and ev.status != CertStatus.UNKNOWN):
                self.blacklist(box, candidate.x)
                if not box.closed:
                    continue
            cert = ev.violation_cert
            if self.policy.routing and cert is not None and not box.closed:
                if cert.box_id != candidate.box_id or cert.support != support:
                    raise ValueError("certificate does not describe the evaluated candidate")
                if not box.route(cert):
                    self.result.ledger.n_rejected_foreign_rows += 1
                    return
                self.result.trace[-1]["excluded_supports"] = tuple(sorted(box.excluded))
                if self.policy.feedback:
                    self.feedback(box, candidate, cert)
                # Exhausted samples alone say nothing about infeasibility.
                # Only a proof covering *every* original support closes a box.
                if not box.closed and box.excluded.issuperset(box.spec.supports):
                    box.update(BoxBound(-math.inf, CertStatus.VERIFIED,
                                        "verified support exclusions", notes=cert.notes))
                    self.compare(box)
            return

    def recover_prefix(self, output: ArmRunResult, start: float, end: float) -> None:
        """Retain only timestamped work when an atomic delegate is interrupted."""
        result = self.result
        ledger = result.ledger
        limit = ledger.cpu_deadline_sec
        if "frontier" in output.extra:
            result.extra["frontier"] = output.extra["frontier"]
        self.budget.charge_partial(output.ledger, min(limit, end) - start)

        best = {}
        for item in output.trace:
            elapsed = item.get("cpu_sec")
            if not isinstance(elapsed, Real) or not math.isfinite(elapsed) or elapsed < 0:
                continue
            stamp = limit if elapsed == limit - start else start + elapsed
            if stamp > limit:
                continue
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

        if CertStatus.VERIFIED in best:
            row = best[CertStatus.VERIFIED]
            result.best_verified_value = row["objective"]
            result.best_verified_witness_id = row.get("candidate_id")
            result.best_verified_candidate = _prefix_candidate(row, output)
        if CertStatus.NUMERICAL in best:
            row = best[CertStatus.NUMERICAL]
            result.best_numerical_value = row["objective"]
            result.best_numerical_candidate = _prefix_candidate(row, output)

    def accept_atomic(self, output: ArmRunResult, start: float, end: float) -> None:
        """Merge a complete delegate ledger and rebase its timestamps once."""
        ledger = self.budget.ledger
        if output.ledger.total_cpu_sec > end - start:
            raise ValueError("delegate claims more CPU than its measured runtime")
        output.arm = self.arm
        output.instance_id = self.result.instance_id
        output.seed = self.result.seed
        output.ledger.cpu_deadline_sec = ledger.cpu_deadline_sec
        output.ledger.relaxation_sec += ledger.relaxation_sec
        if output.first_feasible_cpu_sec is not None:
            output.first_feasible_cpu_sec += start
        for cut in output.cuts:
            cut.timestamp_cpu_sec += start
        for row in output.trace:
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
        self.result = output
        self.budget.ledger = output.ledger

    def select_atomic_winner(self) -> None:
        """Normalize the per-status summaries of an atomic rival."""
        result = self.result
        verified, numerical = result.best_verified_value, result.best_numerical_value
        if numerical is not None and (verified is None or numerical > verified):
            if result.best_numerical_candidate is None and numerical == result.returned_value:
                result.best_numerical_candidate = result.returned_candidate
            result.returned_candidate = result.best_numerical_candidate
            result.returned_value = numerical
            status = CertStatus.NUMERICAL
        elif verified is not None:
            if result.best_verified_candidate is None and verified == result.returned_value:
                result.best_verified_candidate = result.returned_candidate
            result.returned_candidate = result.best_verified_candidate
            result.returned_value = verified
            status = CertStatus.VERIFIED
        else:
            result.returned_value = self.arena.no_solution_floor
            result.returned_candidate = None
            status = CertStatus.UNKNOWN
        result.feasible = status != CertStatus.UNKNOWN
        result.extra["returned_status"] = status

    def delegate(self) -> None:
        budget = self.budget
        ledger = budget.ledger
        initial = {b.spec.box_id: b.verified.upper_bound for b in self.boxes}
        rng = _rng(self.result.seed, "rival")
        start = budget.check()
        remaining = ledger.cpu_deadline_sec - start
        interrupted = False
        try:
            if self.arm == "P_feasible_first":
                output = self.arena.run_feasible_first(remaining, rng)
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
            self.select_atomic_winner()
            return

        stream = iter(output)
        while True:
            budget.check()
            item = next(stream, None)
            end = budget.elapsed()
            if item is None:
                if end > ledger.cpu_deadline_sec:
                    raise _Deadline
                return
            candidate, ev = item
            category = "eval_base_sec" if candidate.is_null else "eval_lift_sec"
            cost = min(end, ledger.cpu_deadline_sec) - start
            if ev.cpu_sec > 0:
                cost = min(cost, ev.cpu_sec)
            setattr(ledger, category, getattr(ledger, category) + cost)
            if end > ledger.cpu_deadline_sec:
                raise _Deadline
            budget.split_cert_cost(ev, category, cost)
            self.record(candidate, ev, end)
            start = budget.check()

    def run(self) -> ArmRunResult:
        try:
            if self.frozen is None:
                self.budget.check()
            if self.arm != "P_feasible_first":
                self.boxes = [
                    _Box(spec, [s for s in spec.supports if not s or self.arm != "B1_null_only"])
                    for spec in self.arena.get_boxes()
                ]
                if len({b.spec.box_id for b in self.boxes}) != len(self.boxes):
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
            if self.policy.bounds:
                for box in self.boxes:
                    spec = box.spec
                    box.update(BoxBound(spec.initial_upper_bound, spec.upper_bound_status, "initial envelope"))
                    self.solve_bound(box)
                    if self.arm != "D_domain_rival":
                        self.compare(box)
            if self.arm in ("P_feasible_first", "D_domain_rival"):
                self.delegate()
            else:
                while active := [b for b in self.boxes if not b.closed and b.supports]:
                    self.budget.check()
                    for box, support in self.sweep(active):
                        self.visit(box, support)
        except _Deadline:
            self.result.extra["timed_out"] = True
        result = self.result
        result.extra.setdefault("timed_out", False)
        result.extra.setdefault("frontier", {
            b.spec.box_id: tuple(b.supports) for b in self.boxes if not b.closed and b.supports
        })
        result.extra.setdefault("returned_status", CertStatus.UNKNOWN)
        self.budget.finish()
        return result


def run_arm(
    arena: ArenaAdapter, arm_name: str, *, instance_id: str, seed: int,
    cpu_deadline_sec: float, initial_frozen_incumbent: FrozenIncumbentWitness | None = None,
    enable_blacklist_radius: float | None = None, k_ban: int = 2, reset_caches: bool = True,
) -> ArmRunResult:
    """Run one policy with separate bound, scheduler and conditional sampler RNGs.

    A supplied witness sets the fixed pruning threshold for M_frozen_inc only.
    It never counts as a returned design. Without it that arm disables
    objective pruning. Numerical comparisons are logged only. By default,
    clear instance-specific proof work before starting the arm's clock.
    """
    if arm_name not in ARM_NAMES:
        raise ValueError(f"unknown arm {arm_name!r}")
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
        enable_blacklist_radius, k_ban,
    ).run()


def run_all_arms(
    arena: ArenaAdapter, *, instance_id: str, seed: int, cpu_deadline_sec: float,
    initial_frozen_incumbent: FrozenIncumbentWitness | None = None,
) -> dict[str, ArmRunResult]:
    """Run all ten arms on the same immutable instance with fresh equal budgets."""
    return {
        arm: run_arm(arena, arm, instance_id=instance_id, seed=seed,
                     cpu_deadline_sec=cpu_deadline_sec, reset_caches=True,
                     initial_frozen_incumbent=initial_frozen_incumbent)
        for arm in ARM_NAMES
    }


def verify_cuts_against_oracle(
    run_result: ArmRunResult, oracle_box_values: dict[str, float],
) -> dict[str, Any]:
    """Audit real cuts against independent optima at the time of each decision.

    Missing oracle values raise KeyError. Use -inf for a proven empty box.
    An invalid relaxation need not have discarded an improving design.
    """
    invalid, false = [], []
    checked = 0
    for cut in run_result.cuts:
        if cut.shadow_only:
            continue
        optimum = oracle_box_values[cut.box_id]
        if isinstance(optimum, Fraction):
            optimum = _exact(optimum)
        if math.isnan(optimum):
            raise ValueError(f"unresolved oracle value for {cut.box_id}")
        checked += 1
        if not cut.upper_bound >= optimum:
            invalid.append(cut.cut_id)
        threshold = _threshold(cut.incumbent_value, allow_missing=cut.incumbent_witness_id is None)
        if optimum > threshold:
            false.append(cut.cut_id)
    run_result.ledger.n_false_cut_flags = len(false)
    return {
        "n_checked": checked,
        "n_invalid_bounds": len(invalid),
        "n_false_cuts": len(false),
        "invalid_bounds": invalid,
        "false_cuts": false,
    }
