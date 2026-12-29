"""Pathwise error guards and prequential proposals. All issue ticks start at 1."""

from bisect import bisect_left, insort
from collections import defaultdict, deque
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, inf, isfinite, lcm

from .contracts import ALPHA, BETA_G, SOURCE_ROLES


Band = tuple[float, float]
Group = tuple
Edges = Callable[[Hashable, int], Iterable[tuple[float, Hashable]]]
Evidence = Callable[[Hashable, float, Hashable], bool]
ALL = ("all",)
WHOLE_SPACE = (-inf, inf)


def _band(band: Band) -> Band:
    lo, hi = map(float, band)
    if not lo <= hi:
        raise ValueError("Expected an ordered closed interval")
    return lo, hi


def _route(source_role, demand_bin):
    if source_role not in SOURCE_ROLES or demand_bin not in (0, 1):
        raise ValueError("Unknown public source or demand bin")
    return source_role, demand_bin


def _advance(debt, miss, unit, charge):
    return max(0, debt + miss * unit - charge)


def next_debt(debt: float, miss: int, alpha: float = ALPHA) -> float:
    """Scalar suffix recursion in decimal units, also for unprotected streams."""
    return float(_advance(Fraction(str(debt)), miss, 1, Fraction(str(alpha))))


@dataclass(frozen=True, slots=True)
class _Budget:
    # Integer units keep the guard's strict inequality exact at equality.
    unit: int
    charge: int
    limit: int

    @classmethod
    def from_rates(cls, alpha, beta):
        a, b = Fraction(str(alpha)), Fraction(str(beta))
        if not 0 < a < 1 or b < 0:
            raise ValueError("Expected 0 < alpha < 1 and beta >= 0")
        unit = lcm(a.denominator, b.denominator)
        return cls(unit, int(unit * a), int(unit * b))

    def critical(self, debts, groups):
        return any(debts.get(g, 0) > self.limit - self.unit + self.charge for g in groups)

    def update(self, debts, groups, miss):
        for g in groups:
            debts[g] = _advance(debts.get(g, 0), miss, self.unit, self.charge)

    def values(self, debts):
        return {g: d / self.unit for g, d in debts.items()}

    def valid(self, errors):
        # Every interval excess is the difference of two prefix sums.
        total = minimum = 0
        for e in errors:
            if e not in (0, 1):
                raise ValueError("Non-binary error")
            total += int(e) * self.unit - self.charge
            if total - minimum > self.limit:
                return False
            minimum = min(minimum, total)
        return True


def verify_interval_invariant(errors: Iterable[int], alpha=ALPHA, beta=BETA_G) -> bool:
    """Check all contiguous substreams of a single group's errors in linear time."""
    return _Budget.from_rates(alpha, beta).valid(errors)


@dataclass(frozen=True, slots=True)
class _Issue:
    tick: int
    band: Band
    groups: tuple[Group, ...]
    decisions: tuple[tuple[float, int], ...] = ()

    def error(self, target):
        if target is None:
            return int(self.band != WHOLE_SPACE)
        if self.decisions:
            return int(any(a != (target > c) for c, a in self.decisions))
        return int(not self.band[0] <= target <= self.band[1])


class OneSidedGroupLedger:
    """Universal reserve with immutable issue records and a mutable audit table.

    Use a separate instance with deployed_only=True to guard a deployment stream.
    With actions and thresholds supplied its error is any wrong issued action.
    Otherwise the interval miss is a conservative proxy for certified actions.
    A refusal advances no group of this separate ledger.
    """

    model_escape = False

    def __init__(self, alpha=ALPHA, beta=BETA_G, *, intersections=False,
                 deployed_only=False, global_only=False):
        self._budget = _Budget.from_rates(alpha, beta)
        self._intersections = intersections
        self._global_only = global_only
        self._deployed_only = deployed_only
        self._history: dict[int, _Issue] = {}
        self._labels: dict[int, float] = {}
        self._pending: deque[_Issue] = deque()
        self._checkpoint = {ALL: 0}
        self._debts = self._checkpoint.copy()

    @property
    def history(self):
        return tuple(self._history.values())

    @property
    def debts(self):
        return self._budget.values(self._debts)

    def routing_status(self, demand_bin, current_role):
        """Snapshot the three dispatch reserves and direct routing vetoes."""
        a = self._debts.get(ALL, 0)
        b = self._debts.get(("bin", demand_bin), 0)
        s = self._debts.get(("source", current_role), 0)
        unit = self._budget.unit
        critical = self._budget.limit - unit + self._budget.charge
        common = a > critical or b > critical
        direct = common or self._debts.get(("source","direct"), 0) > critical
        return (a/unit,b/unit,s/unit), common, direct

    def _groups(self, tick, demand_bin, source_role):
        if tick <= next(reversed(self._history), 0):
            raise ValueError("Issue ticks must be positive and strictly increasing")
        _route(source_role, demand_bin)
        if self._global_only:
            return (ALL,)
        groups = (ALL, ("bin", demand_bin), ("source", source_role))
        if self._intersections:
            groups += (("bin_source", demand_bin, source_role),)
        return groups

    def preview(self, tick, base, demand_bin=0, source_role="direct") -> Band:
        groups = self._groups(tick, demand_bin, source_role)
        band = _band(base)
        return WHOLE_SPACE if self._budget.critical(self._debts, groups) else band

    def is_full_cover(self, tick, band) -> bool:
        return _band(band) == WHOLE_SPACE

    def issue(self, tick, base, demand_bin=0, source_role="direct", *,
              deployed=True, actions=None, thresholds=None) -> Band:
        groups = self._groups(tick, demand_bin, source_role)
        band = _band(base)
        if self._budget.critical(self._debts, groups):
            band = WHOLE_SPACE
        decisions = ()
        if self._deployed_only:
            if not deployed or band == WHOLE_SPACE:
                groups = ()
            elif actions is not None:
                decisions = tuple((float(c), a) for c, a in
                                  zip(thresholds, actions, strict=True) if a is not None)
                if any(a not in (0, 1) or not (band[0] > c if a else band[1] <= c)
                       for c, a in decisions):
                    raise ValueError("Uncertified deployment")
                if not decisions:
                    groups = ()
        self._record(_Issue(tick, band, groups, decisions))
        return band

    def _record(self, issue):
        # The feasible ledger's universal shadow must account for the actual
        # issued band even if a universal guard would have overridden it.
        self._history[issue.tick] = issue
        self._pending.append(issue)
        self._budget.update(self._debts, issue.groups, issue.error(None))
        self._finalize()

    def _finalize(self):
        while self._pending:
            issue = self._pending[0]
            z = self._labels.get(issue.tick)
            if z is None and issue.groups and issue.band != WHOLE_SPACE:
                break
            self._budget.update(self._checkpoint, issue.groups, issue.error(z))
            self._pending.popleft()

    def audit(self, tick: int, z_clean: float) -> None:
        if tick not in self._history or tick in self._labels or not isfinite(z_clean):
            raise ValueError("Expected a fresh finite audit for an issued tick")
        self._labels[tick] = float(z_clean)
        self._finalize()
        self._debts = self._checkpoint.copy()
        for issue in self._pending:
            miss = issue.error(self._labels.get(issue.tick))
            self._budget.update(self._debts, issue.groups, miss)

    def verify_invariant(self, outcomes: Mapping[int, float] | None = None) -> bool:
        """Fill remaining audits from evaluator outcomes or pessimistic reserves."""
        labels = {} if outcomes is None else dict(outcomes)
        labels.update(self._labels)
        errors = defaultdict(list)
        for issue in self._history.values():
            miss = issue.error(labels.get(issue.tick))
            for g in issue.groups:
                errors[g].append(miss)
        return all(self._budget.valid(stream) for stream in errors.values())


class FeasibleHistoryLedger:
    """Exact dynamic program for a finite transition graph.

    edges(state, tick) must be a pure enumeration of (target, successor)
    pairs. A merged state must admit the same future continuations for every
    represented history. The checkpoint precedes all pending responses, so a
    delayed audit can exclude an incoming edge even after a state merge.
    """

    def __init__(self, states: Iterable[Hashable], edges: Edges, *,
                 alpha=ALPHA, beta=BETA_G, global_only=True, intersections=False):
        self.fallback = OneSidedGroupLedger(alpha, beta, global_only=global_only,
                                           intersections=intersections)
        self._budget = self.fallback._budget
        self._edges = edges
        self._checkpoint = {s: {ALL: 0} for s in states}
        self._frontier = self._checkpoint
        self._pending: deque[_Issue] = deque()
        self._evidence: dict[int, list[Evidence]] = defaultdict(list)
        self.model_escape = not self._frontier
        self.prior_guarantee_lost = False
        self._safe = True

    @classmethod
    def delay_alt10(cls, *, jitter=False):
        """The global-only delay cell. Gaussian sensor data exclude no phase."""
        if not jitter:
            def deterministic(phase, tick):
                z = 1.2 if (tick - 1 + phase) % 20 >= 10 else 0.6
                return ((z, phase),)

            return cls(range(20), deterministic)

        def variable(state, tick):
            high, remaining = state
            z = 1.2 if high else 0.6
            if remaining > 1:
                yield z, (high, remaining - 1)
            else:
                for duration in range(8, 13):
                    yield z, (not high, duration)

        initial = ((phase >= 10, 10 - phase % 10) for phase in range(20))
        return cls(initial, variable)

    @property
    def updates_frozen(self):
        return self.model_escape

    @property
    def history(self):
        return self.fallback.history

    @property
    def debts(self):
        return {s: self._budget.values(d) for s, d in self._frontier.items()}

    def _escape(self):
        self.model_escape = True
        self.prior_guarantee_lost = not self.fallback.verify_invariant()
        self._frontier = self._checkpoint = {}
        self._pending.clear()
        self._evidence.clear()

    def _possible(self, state, tick):
        audit = self.fallback._labels.get(tick)
        evidence = self._evidence.get(tick, ())
        for z, successor in self._edges(state, tick):
            if not isfinite(z):
                raise ValueError("Finite-state targets must be finite")
            if (audit is None or z == audit) and all(
                    check(state, z, successor) for check in evidence):
                yield z, successor

    def support(self, tick):
        return frozenset(z for s in self._frontier for z, _ in self._possible(s, tick))

    def is_full_cover(self, tick, band) -> bool:
        lo, hi = _band(band)
        support = self.support(tick)
        if len(support) <= 1:
            return (lo, hi) == WHOLE_SPACE
        return lo <= min(support) and max(support) <= hi

    def required(self, tick, demand_bin=0, source_role="direct"):
        groups = self.fallback._groups(tick, demand_bin, source_role)
        return frozenset(z for s, d in self._frontier.items()
                         if self._budget.critical(d, groups)
                         for z, _ in self._possible(s, tick))

    def preview(self, tick, base, demand_bin=0, source_role="direct") -> Band:
        if not self.support(tick):
            return self.fallback.preview(tick, base, demand_bin, source_role)
        lo, hi = _band(base)
        required = self.required(tick, demand_bin, source_role)
        return min(lo, min(required, default=lo)), max(hi, max(required, default=hi))

    def _advance(self, frontier, issue):
        result = {}
        for state, debts in frontier.items():
            for z, successor in self._possible(state, issue.tick):
                candidate = debts.copy()
                self._budget.update(candidate, issue.groups, issue.error(z))
                if successor in result:
                    merged = result[successor]
                    for g, value in candidate.items():
                        merged[g] = max(value, merged.get(g, 0))
                else:
                    result[successor] = candidate
        return result

    def trial(self, tick, base, demand_bin=0, source_role="direct"):
        """Counterfactual successor debts without protection or mutation."""
        groups = self.fallback._groups(tick, demand_bin, source_role)
        result = self._advance(self._frontier, _Issue(tick, _band(base), groups))
        return {s: self._budget.values(d) for s, d in result.items()}

    def issue(self, tick, base, demand_bin=0, source_role="direct") -> Band:
        band = self.preview(tick, base, demand_bin, source_role)
        if not self.model_escape:
            groups = self.fallback._groups(tick, demand_bin, source_role)
            issue = _Issue(tick, band, groups)
            self._frontier = self._advance(self._frontier, issue)
            if self._frontier:
                self._safe &= all(max(d.values()) <= self._budget.limit
                                  for d in self._frontier.values())
                self.fallback._record(issue)
                self._pending.append(issue)
                return band
            self._escape()
        return self.fallback.issue(tick, base, demand_bin, source_role)

    def _replay(self):
        while self._pending and self._pending[0].tick in self.fallback._labels:
            issue = self._pending.popleft()
            self._checkpoint = self._advance(self._checkpoint, issue)
            self._evidence.pop(issue.tick, None)
        self._frontier = self._checkpoint
        for issue in self._pending:
            self._frontier = self._advance(self._frontier, issue)
        # A probe at the current tick can exclude a predecessor even before
        # issue. Reapply its constraint after any older evidence is replayed.
        tick = next(reversed(self.fallback._history), 0) + 1
        if tick in self._evidence:
            self._frontier = {s: d for s, d in self._frontier.items()
                              if any(self._possible(s, tick))}
        if not self._frontier:
            self._escape()

    def observe(self, tick: int, compatible: Evidence):
        """Add a hard edge constraint before the audit finalizes this tick.

        Predicates must describe logical possibility, independent of posterior
        probability. For a full-support noise model all finite readings qualify.
        """
        if self.model_escape:
            return
        if tick in self.fallback._history:
            if not self._pending or tick < self._pending[0].tick:
                raise ValueError("Observation arrived after the audit checkpoint")
        elif tick != next(reversed(self.fallback._history), 0) + 1:
            raise ValueError("Expected a pending or current tick")
        self._evidence[tick].append(compatible)
        self._replay()

    def audit(self, tick: int, z_clean: float):
        self.fallback.audit(tick, z_clean)
        if not self.model_escape:
            self._replay()

    def verify_invariant(self, outcomes=None) -> bool:
        if self.model_escape or outcomes is not None:
            return self.fallback.verify_invariant(outcomes)
        return self._safe


class PrequentialBandProposer:
    """Last 64 audited scores per route, ordered by issue time.

    dev_pool contains normalized clean-development scores. Pooling is a
    cold-start proposal only and gives no subgroup coverage claim.
    """

    def __init__(self, dev_pool=(), *, alpha=ALPHA, cold_quantile=None):
        if not 0 < alpha < 1:
            raise ValueError("Expected 0 < alpha < 1")
        self._level = 1 - Fraction(str(alpha))
        pool = sorted(float(v) for v in dev_pool)
        if any(v < 0 or not isfinite(v) for v in pool):
            raise ValueError("Expected finite nonnegative development scores")
        if cold_quantile is not None and (pool or not 0 <= cold_quantile < inf):
            raise ValueError("supply a finite train quantile or a score pool")
        self._backoff = self._order(pool) if cold_quantile is None else float(cold_quantile)
        self._pending = {}
        self._scores = defaultdict(list)
        self._sorted = defaultdict(list)
        self._last_tick = 0

    @staticmethod
    def _scale(z_hat, sigma_z):
        if not isfinite(z_hat) or not isfinite(sigma_z) or sigma_z < 0:
            raise ValueError("Expected a finite forecast and nonnegative scale")
        return max(0.05, float(sigma_z))

    def _order(self, sorted_scores):
        n = len(sorted_scores)
        a, b = self._level.numerator, self._level.denominator
        k = (a * (n + 1) + b - 1) // b
        return sorted_scores[k - 1] if k <= n else inf

    def count(self, source_role, demand_bin):
        return len(self._scores.get(_route(source_role, demand_bin), ()))

    def quantile(self, source_role, demand_bin):
        scores = self._sorted.get(_route(source_role, demand_bin), ())
        if len(scores) < 9:
            return self._backoff
        return self._order(scores)

    def propose(self, z_hat, sigma_z, source_role, demand_bin) -> Band:
        radius = self._scale(z_hat, sigma_z) * self.quantile(source_role, demand_bin)
        return z_hat - radius, z_hat + radius

    def register(self, tick, z_hat, sigma_z, source_role, demand_bin):
        if tick <= self._last_tick:
            raise ValueError("Scores must be registered before outcomes in issue order")
        route = _route(source_role, demand_bin)
        self._pending[tick] = route, float(z_hat), self._scale(z_hat, sigma_z)
        self._last_tick = tick

    def audit(self, tick, z_clean):
        if tick not in self._pending or not isfinite(z_clean):
            raise ValueError("Expected a fresh finite audit for a registered score")
        route, pred, scale = self._pending.pop(tick)
        score = abs(float(z_clean) - pred) / scale
        scores = self._scores[route]
        ordered = self._sorted[route]
        insort(scores, (tick, score))
        insort(ordered, score)
        if len(scores) > 64:
            _, expired = scores.pop(0)
            ordered.pop(bisect_left(ordered, expired))
        return score
