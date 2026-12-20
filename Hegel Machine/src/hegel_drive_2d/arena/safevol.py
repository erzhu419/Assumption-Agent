"""Reference-measure quadrature for a bank of one-dimensional arena charts."""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from typing import Callable, Sequence


@dataclass(frozen=True)
class Chart:
    """Density in physical coordinates, including the chart's mixture weight."""

    name: str
    lower: float
    upper: float
    density: Callable[[float], float]
    transform: Callable[[float], float] = float
    jacobian: Callable[[float], float] = lambda _: 1.

    def samples(self, count: int):
        """Midpoint rule for a one-to-one chart z=g(u), weighted by |g'(u)|."""
        if (not self.name or not self.lower < self.upper or type(count) is not int
                or count < 1 or not isfinite(self.upper - self.lower)):
            raise ValueError("Invalid chart or quadrature count")
        du = (self.upper - self.lower) / count
        for i in range(count):
            u = self.lower + (i + .5) * du
            z = self.transform(u)
            mass = self.density(z) * abs(self.jacobian(u)) * du
            if not isfinite(z) or not 0 <= mass < float("inf"):
                raise ValueError("Invalid chart point or mass")
            yield z, mass


@dataclass(frozen=True)
class SafetyOutcome:
    """Evaluate the same physical point under passive and responsive envelopes."""

    passive_safe: bool
    responsive_safe: bool
    cooperation_violation: bool = False


@dataclass(frozen=True)
class SafeVol:
    """Rates use the same unconditional reference mass, including failures."""

    volume: float
    r_dep: float
    r_coop: float
    r_robust_safe: float
    reference_mass: float

    @classmethod
    def integrate(cls, charts: Sequence[Chart], evaluate: Callable[[str, float], SafetyOutcome],
                  *, count: int = 1024) -> SafeVol:
        if len({c.name for c in charts}) != len(charts):
            raise ValueError("Duplicate reference chart")
        weights = []
        for chart in charts:
            for point, mass in chart.samples(count):
                outcome = evaluate(chart.name, point)
                safe = outcome.responsive_safe
                dependent = safe and not outcome.passive_safe
                robust = safe and outcome.passive_safe and not outcome.cooperation_violation
                weights.append((mass, mass * safe, mass * dependent,
                                mass * outcome.cooperation_violation, mass * robust))
        if not weights:
            raise ValueError("Missing reference measure")
        total, *numerators = map(fsum, zip(*weights))
        if not total > 0:
            raise ValueError("Zero reference mass")
        return cls(*(num / total for num in numerators), total)
