"""Training-only local support and a separate, physical-first maneuver handoff."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import inf, isfinite
from numbers import Real

import numpy as np

from .contracts import Command, KnowledgeGuard, Support


def _finite(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True, slots=True)
class SupportSample:
    """A training vector in the guard's dimension order, with a frozen cluster ID."""
    root_id: str
    category: tuple[str, ...]
    region_id: str
    point: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SupportRegion(Support):
    """One ellipsoid. Covariance includes shrinkage and the diagonal floor."""
    region_id: str
    independent_roots: int
    shrinkage: float
    covariance: tuple[tuple[float, ...], ...]
    whitener: tuple[tuple[float, ...], ...] = field(init=False)

    def __post_init__(self):
        cov = np.asarray(self.covariance, dtype=float)
        dim = len(self.center)
        if (not isinstance(self.region_id, str) or not self.region_id
                or type(self.independent_roots) is not int or self.independent_roots < 1
                or not _finite(self.shrinkage) or not 0 <= self.shrinkage <= 1
                or cov.shape != (dim, dim) or not np.isfinite(cov).all()
                or not np.array_equal(cov, cov.T)):
            raise ValueError("invalid support region")
        try:
            # Sigma = L L.T, so W = inv(L) gives W.T W = inv(Sigma).
            w = np.linalg.solve(np.linalg.cholesky(cov), np.eye(dim))
        except np.linalg.LinAlgError as exc:
            raise ValueError("support covariance must be positive definite") from exc
        object.__setattr__(self, "covariance", tuple(map(tuple, cov.tolist())))
        object.__setattr__(self, "whitener", w)
        Support.__post_init__(self)


def fit_regularized_support(
    samples: Iterable[SupportSample], *, training_roots: Iterable[str],
    min_independent_roots: int | None = None, shrinkage: float = .2, epsilon: float = 1e-6,
) -> tuple[SupportRegion, ...]:
    """Fit one region per externally frozen cluster, weighting root means equally.

    Sparse cells take lambda=1 with a shared diagonal target. Pool only residuals
    around each region's own center so separation between modes adds no variance.
    If all regions are singletons only the epsilon floor is supported.
    """
    if (not _finite(shrinkage) or not 0 <= shrinkage <= 1
            or not _finite(epsilon) or epsilon <= 0):
        raise ValueError("invalid covariance regularization")
    if isinstance(training_roots, str):
        raise ValueError("expected a collection of training root IDs")
    allowed = frozenset(training_roots)
    cells = defaultdict(lambda: defaultdict(list))
    categories = {}
    dim = None
    for sample in samples:
        root, key = sample.root_id, sample.region_id
        if not isinstance(root, str) or not root.strip() or root not in allowed:
            raise ValueError("each sample must belong to a declared training root")
        if (not isinstance(key, str) or not key.strip() or type(sample.category) is not tuple
                or categories.setdefault(key, sample.category) != sample.category):
            raise ValueError("a region ID must identify exactly one category")
        point = tuple(sample.point)
        if dim is None:
            dim = len(point)
        if not dim or len(point) != dim or not all(map(_finite, point)):
            raise ValueError("expected finite training vectors of equal dimension")
        cells[key][root].append(point)
    if dim is None:
        raise ValueError("no training data")
    if min_independent_roots is None:
        min_independent_roots = 2 * dim
    if type(min_independent_roots) is not int or min_independent_roots < 2:
        raise ValueError("local covariance needs at least two independent roots")

    pooled = np.zeros(dim)
    degrees = 0
    fitted = {}
    for key, roots in sorted(cells.items()):
        means = np.array([np.mean(sorted(rows), axis=0, dtype=float)
                          for _, rows in sorted(roots.items())])
        center = means.mean(axis=0)
        residuals = means - center
        pooled += (residuals ** 2).sum(axis=0)
        degrees += len(means) - 1
        fitted[key] = center, residuals
    pooled /= max(degrees, 1)

    regions = []
    for key, (center, residuals) in fitted.items():
        n = len(residuals)
        if n < min_independent_roots:
            weight, cov = 1., np.diag(pooled)
        else:
            weight = shrinkage
            local = residuals.T @ residuals / (n - 1)
            cov = (1 - weight) * local + weight * np.diag(np.diag(local))
        regions.append(SupportRegion(categories[key], center, key, n, weight,
                                     cov + epsilon * np.eye(dim)))
    return tuple(regions)


@dataclass(frozen=True, slots=True)
class RegularizedKnowledgeGuard:
    dimensions: tuple[str, ...]
    regions: tuple[SupportRegion, ...]
    enter: float = .7
    exit: float = .9

    def __post_init__(self):
        guard = KnowledgeGuard(self.dimensions, self.regions, self.enter, self.exit)
        if len({r.region_id for r in guard.supports}) != len(guard.supports):
            raise ValueError("duplicate region ID")
        object.__setattr__(self, "dimensions", guard.dimensions)
        object.__setattr__(self, "regions", guard.supports)

    def assess(self, category: tuple[str, ...], point: Mapping[str, float | None],
               previous_active: str | None = None) -> tuple[str, str | None, float]:
        """Return active ID and distance, or nearest compatible distance if inactive.

        Carry the ID only within this frozen guard and episode. The wider exit
        threshold applies exclusively to that region. Gray extends to radius 1.
        """
        values = [point.get(name) for name in self.dimensions]
        if not all(map(_finite, values)):
            return "OUT", None, inf
        x = np.asarray(values, dtype=float)
        active = []
        nearest = inf
        for region in self.regions:
            if region.category != category:
                continue
            distance = float(np.linalg.norm(region.whitener @ (x - region.center)))
            nearest = min(nearest, distance)
            threshold = self.exit if previous_active == region.region_id else self.enter
            if distance <= threshold:
                active.append((distance, region.region_id))
        if active:
            distance, key = min(active)
            return "ACTIVE", key, distance
        return ("GRAY" if nearest <= 1 else "OUT"), None, nearest


class ManeuverPhase(str, Enum):
    BASE = "BASE"
    PREPARING = "PREPARING"
    COMMITTED = "COMMITTED"
    RECOVERING = "RECOVERING"
    PHYSICAL_FALLBACK = "PHYSICAL_FALLBACK"


@dataclass(slots=True)
class RecoveryStateMachine:
    """Per-episode handoff. The planner requests a start after its activation gates.

    Step once per tick. During recovery the executor must use the ramp below or
    another verified recovery trajectory. Physical checks cover each proposed
    control, including the ramp, and can always preempt it.
    """
    recovery_ticks: int = 3
    phase: ManeuverPhase = field(default=ManeuverPhase.BASE, init=False)
    _remaining: int = field(default=0, init=False)

    def __post_init__(self):
        if type(self.recovery_ticks) is not int or self.recovery_ticks < 1:
            raise ValueError("recovery requires at least one intermediate tick")

    def _next_recovery_ticks(self, guard_state: str, complete: bool) -> int:
        if self.phase == ManeuverPhase.RECOVERING:
            return max(0, self._remaining - 1)
        if self.phase == ManeuverPhase.PHYSICAL_FALLBACK or (
                self.phase != ManeuverPhase.BASE and (guard_state != "ACTIVE" or complete)):
            return self.recovery_ticks
        return 0

    @staticmethod
    def _ramp(last_applied: Command, base_plan: Command, remaining: int) -> float:
        return last_applied.steer + (base_plan.steer - last_applied.steer) / (remaining + 1)

    def next_recovery_steer(self, guard_state: str, last_applied: Command, base_plan: Command,
                            *, complete: bool = False) -> float | None:
        """Preview the exact ramp for this tick, including re-entry from fallback."""
        remaining = self._next_recovery_ticks(guard_state, complete)
        return self._ramp(last_applied, base_plan, remaining) if remaining else None

    def step(self, guard_state: str, physical_safe: bool, *, start: bool = False,
             commit: bool = False, complete: bool = False) -> ManeuverPhase:
        """physical_safe must cover next_recovery_steer whenever it returns a ramp."""
        remaining = self._next_recovery_ticks(guard_state, complete)
        if physical_safe is not True:
            self.phase = ManeuverPhase.PHYSICAL_FALLBACK
            self._remaining = 0
        elif remaining:
            self.phase = ManeuverPhase.RECOVERING
            self._remaining = remaining
        elif self.phase == ManeuverPhase.RECOVERING:
            self.phase = ManeuverPhase.BASE
            self._remaining = 0
        elif self.phase == ManeuverPhase.BASE:
            if start and guard_state == "ACTIVE":
                self.phase = ManeuverPhase.PREPARING
        elif commit:
            self.phase = ManeuverPhase.COMMITTED
        return self.phase

    def recovery_steer(self, last_applied: Command, base_plan: Command) -> float:
        """Linear handoff to a fixed base target, replanned from actual feedback."""
        if self.phase != ManeuverPhase.RECOVERING:
            raise ValueError("steering ramp requires recovery")
        return self._ramp(last_applied, base_plan, self._remaining)
