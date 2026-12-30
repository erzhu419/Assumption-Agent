"""Equal single-process CPU budgets for the Phase-0 arms."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, TypeVar

import numpy as np

from .types import (
    ARM_NAMES, ArenaAdapter, ArmRunResult, BoxBound, BoxSpec, BudgetLedger,
    Candidate, CertStatus, CutLogEntry, EvalResult, ResourceCutRow, Support, ViolationCert,
)

_T = TypeVar("_T")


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
    """Internal stop signal. Never treat an interrupted search as infeasible."""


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
        if ledger.total_cpu_sec > ledger.cpu_deadline_sec:
            ledger.opt_overhead_sec = max(0.0, available - math.ulp(ledger.cpu_deadline_sec))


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

    def route(self, cert: ViolationCert) -> None:
        self.scores.update(cert.ranking_scores)
        if cert.status == CertStatus.VERIFIED:
            allowed = cert.compatible_supports
            self.excluded.update(cert.excluded_supports)
            if allowed is not None:
                self.excluded.update(s for s in self.spec.supports if s and s not in allowed)
            self.supports = [s for s in self.supports if s not in self.excluded]


class _Search:
    def __init__(
        self, arena: ArenaAdapter, arm: str, instance_id: str, seed: int, budget: _Budget,
        frozen: float | None, radius: float | None, k_ban: int, prune_shadow: bool,
    ):
        self.arena = arena
        self.arm = arm
        self.policy = _POLICIES[arm]
        self.budget = budget
        self.result = ArmRunResult(
            arm, instance_id, seed, None, None, None, None,
            arena.no_solution_floor, False, budget.ledger,
        )
        self.frozen = frozen
        self.radius = radius
        self.k_ban = k_ban
        self.prune_shadow = prune_shadow
        self.boxes: list[_Box] = []
        self.shadows: set[tuple[str, float, float]] = set()
        self.numerical_id: str | None = None
        # Bound solves and scheduling draws must not advance the sampler.
        self.bound_rng = np.random.default_rng(seed)
        self.order_rng = np.random.default_rng(seed)
        self.sample_rng = np.random.default_rng(seed)

    def solve_bound(self, box: _Box) -> None:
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
            incumbent_value=threshold, incumbent_witness_id=witness,
            rounding_enclosure=bound.rounding_enclosure,
            relaxation_residual=bound.relaxation_residual,
            status=CertStatus.NUMERICAL if shadow else CertStatus.VERIFIED,
            proof_method=bound.proof_method, shadow_only=shadow,
            children=tuple(spec.metadata.get("children", ())),
            timestamp_cpu_sec=stamp, notes=notes,
        ))
        if shadow:
            ledger.n_shadow_cuts += 1
            if not self.prune_shadow:
                return
        else:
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
        threshold = self.frozen if self.policy.frozen else live
        witness = result.best_verified_witness_id
        if self.policy.frozen:
            witness = "external:L0" if threshold is not None else None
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
        if ev.status == CertStatus.VERIFIED:
            if result.best_verified_value is not None and ev.objective <= result.best_verified_value:
                return False
            result.best_verified_value = ev.objective
            result.best_verified_witness_id = ev.candidate_id
        else:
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
            if row.status != CertStatus.VERIFIED or row.box_id != box.spec.box_id:
                continue
            if row.row_id in box.rows:
                continue
            box.rows[row.row_id] = row
            self.result.resource_rows.append(row)
            self.result.ledger.n_resource_rows += 1
            changed = True
        if changed:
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
            if self.record(candidate, ev, stamp) and self.policy.bounds:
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
                box.route(cert)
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

    def delegate(self) -> None:
        budget = self.budget
        ledger = budget.ledger
        initial = {b.spec.box_id: b.verified.upper_bound for b in self.boxes}
        start = budget.check()
        remaining = ledger.cpu_deadline_sec - start
        if self.arm == "P_feasible_first":
            output = self.arena.run_feasible_first(remaining, self.sample_rng)
        else:
            output = self.arena.run_domain_rival(remaining, self.sample_rng, initial)
        end = budget.elapsed()
        if isinstance(output, ArmRunResult):
            if end > ledger.cpu_deadline_sec:
                # An atomic result has no per-observation completion guarantee.
                # Preserve any solver frontier but never accept a late witness.
                if "frontier" in output.extra:
                    self.result.extra["frontier"] = output.extra["frontier"]
                raise _Deadline
            # The solver owns its internal split. The outer process timer also
            # includes the common initialization, bounds, and any unbilled time.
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
            self.result = output
            budget.ledger = output.ledger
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
            self.budget.check()
            if self.arm != "P_feasible_first":
                self.boxes = [
                    _Box(spec, [s for s in spec.supports if not s or self.arm != "B1_null_only"])
                    for spec in self.arena.get_boxes()
                ]
                if len({b.spec.box_id for b in self.boxes}) != len(self.boxes):
                    raise ValueError("box IDs must be unique")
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
        verified, numerical = result.best_verified_value, result.best_numerical_value
        if numerical is not None and (verified is None or numerical > verified):
            result.returned_value = numerical
            status = CertStatus.NUMERICAL
        elif verified is not None:
            result.returned_value = verified
            status = CertStatus.VERIFIED
        else:
            result.returned_value = self.arena.no_solution_floor
            status = CertStatus.UNKNOWN
        result.feasible = status != CertStatus.UNKNOWN
        result.extra["returned_status"] = status
        self.budget.finish()
        return result


def run_arm(
    arena: ArenaAdapter, arm_name: str, *, instance_id: str, seed: int,
    cpu_deadline_sec: float, initial_frozen_incumbent: float | None = None,
    enable_blacklist_radius: float | None = None, k_ban: int = 2,
    allow_numerical_shadow_pruning: bool = False,
) -> ArmRunResult:
    """Run one policy with separate bound, scheduler and conditional sampler RNGs.

    A supplied L0 is an externally verified threshold for M_frozen_inc only.
    It never counts as a returned design. Without L0 that arm disables objective
    pruning. Enabling shadow pruning explicitly opts out of lossless search.
    """
    if arm_name not in ARM_NAMES:
        raise ValueError(f"unknown arm {arm_name!r}")
    if not math.isfinite(cpu_deadline_sec) or cpu_deadline_sec < 0:
        raise ValueError("deadline must be finite and nonnegative")
    if initial_frozen_incumbent is not None and not math.isfinite(initial_frozen_incumbent):
        raise ValueError("external threshold must be finite")
    if not isinstance(k_ban, int) or k_ban < 1:
        raise ValueError("k_ban must be a positive integer")
    if enable_blacklist_radius is not None and not 0 <= enable_blacklist_radius < math.inf:
        raise ValueError("the blacklist radius must be finite and nonnegative")
    budget = _Budget(cpu_deadline_sec)
    return _Search(
        arena, arm_name, instance_id, seed, budget, initial_frozen_incumbent,
        enable_blacklist_radius, k_ban, allow_numerical_shadow_pruning,
    ).run()


def run_all_arms(
    arena: ArenaAdapter, *, instance_id: str, seed: int, cpu_deadline_sec: float,
    initial_frozen_incumbent: float | None = None,
) -> dict[str, ArmRunResult]:
    """Run all ten arms on the same immutable instance with fresh equal budgets."""
    return {
        arm: run_arm(arena, arm, instance_id=instance_id, seed=seed,
                     cpu_deadline_sec=cpu_deadline_sec,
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
        if math.isnan(optimum):
            raise ValueError(f"unresolved oracle value for {cut.box_id}")
        checked += 1
        if not cut.upper_bound >= optimum:
            invalid.append(cut.cut_id)
        if optimum > cut.incumbent_value:
            false.append(cut.cut_id)
    run_result.ledger.n_false_cut_flags = len(false)
    return {
        "n_checked": checked,
        "n_invalid_bounds": len(invalid),
        "n_false_cuts": len(false),
        "invalid_bounds": invalid,
        "false_cuts": false,
    }
