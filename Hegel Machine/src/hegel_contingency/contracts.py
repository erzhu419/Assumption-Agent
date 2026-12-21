"""Offline observation, replay and local support contracts. No simulator imports.

Times share one monotone clock in ns. Digests identify canonical bytes, not files.
The adapter must hash all causal state (including features, guards and controller
memory) and record the actual command after arbitration, clipping and overrides.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real
import re

import numpy as np


def _digest(value: str) -> None:
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")


def _time(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer nanoseconds")


@dataclass(frozen=True, slots=True)
class Packet:
    sensor: str
    capture_ns: int
    arrival_ns: int
    digest: str

    def __post_init__(self):
        if self.sensor not in ("front", "left", "right", "rear", "lidar", "imu", "gnss",
                               "speed", "route"):
            raise ValueError("undeclared observation channel")
        _time(self.capture_ns)
        _time(self.arrival_ns)
        if self.arrival_ns < self.capture_ns:
            raise ValueError("arrival precedes capture")
        _digest(self.digest)


@dataclass(frozen=True, slots=True)
class Observation:
    """New arrivals since the last tick. The policy owns its causal history."""
    decision_ns: int
    packets: tuple[Packet, ...]

    def __post_init__(self):
        _time(self.decision_ns)
        if type(self.packets) is not tuple or any(
            type(p) is not Packet or p.arrival_ns > self.decision_ns for p in self.packets
        ):
            raise ValueError("noncausal observation")


@dataclass(frozen=True, slots=True)
class Command:
    throttle: float
    steer: float
    brake: float
    hand_brake: bool = False
    reverse: bool = False
    manual_gear_shift: bool = False
    gear: int = 0

    def __post_init__(self):
        for value, low in ((self.throttle, 0), (self.steer, -1), (self.brake, 0)):
            if type(value) not in (int, float) or not low <= value <= 1:
                raise ValueError("invalid normalized control")
        if type(self.gear) is not int or any(type(x) is not bool for x in
                                            (self.hand_brake, self.reverse, self.manual_gear_shift)):
            raise ValueError("invalid discrete control")


@dataclass(frozen=True, slots=True)
class Decision:
    requested: Command
    applied: Command
    trace_digest: str

    def __post_init__(self):
        if type(self.requested) is not Command or type(self.applied) is not Command:
            raise TypeError("expected command records")
        _digest(self.trace_digest)


@dataclass(frozen=True, slots=True)
class Tick:
    observation: Observation
    decision: Decision


def replay(factory: Callable[[], Callable[[Observation], Decision]],
           packets: Sequence[Packet], times_ns: Sequence[int]) -> tuple[Tick, ...]:
    """Construct fresh policy state. Each input packet is delivered exactly once."""
    if not len(times_ns):
        raise ValueError("empty schedule")
    events = sorted(packets, key=lambda p: (p.arrival_ns, p.capture_ns, p.sensor))
    seen, result = set(), []
    step = factory()
    start = end = 0
    for t in times_ns:
        _time(t)
        if result and t <= result[-1].observation.decision_ns:
            raise ValueError("nonmonotone schedule")
        while end < len(events) and events[end].arrival_ns <= t:
            key = events[end].sensor, events[end].capture_ns
            if key in seen:
                raise ValueError("duplicate sensor capture")
            seen.add(key)
            end += 1
        obs = Observation(t, tuple(events[start:end]))
        decision = step(obs)
        if type(decision) is not Decision:
            raise TypeError("policy must return Decision")
        result.append(Tick(obs, decision))
        start = end
    return tuple(result)


def verify_prefix(run: Callable, original, mutated, through: int) -> None:
    """Run BOTH raw records with fresh state. 'through' is an inclusive tick index.

    Run must start before feature extraction. Include changed terminal metadata
    and the full suffix in each record so accidental lookahead is detectable.
    """
    left, right = run(original), run(mutated)
    if type(through) is not int or not 0 <= through < min(len(left), len(right)):
        raise ValueError("missing comparison tick")
    for i in range(through + 1):
        if left[i].observation != right[i].observation:
            raise ValueError(f"legal histories differ at tick {i}")
        if left[i].decision != right[i].decision:
            raise AssertionError(f"decision or state changed at tick {i}")


def first_applied_divergence(base: Sequence[Tick], candidate: Sequence[Tick]) -> int | None:
    """Index of the first actual override on matched prefixes, including fallback."""
    if not len(base) or not len(candidate):
        raise ValueError("empty trace")
    for i, (a, b) in enumerate(zip(base, candidate)):
        if a.observation != b.observation:
            raise ValueError(f"coupling failed at tick {i}")
        if a.decision.applied != b.decision.applied:
            return i
    if len(base) != len(candidate):
        raise ValueError("unmatched end without previous control divergence")
    return None


def verify_noop(base: Sequence[Tick], disabled: Sequence[Tick]) -> None:
    """Disable must bypass the wrapper entirely, including controller state."""
    if first_applied_divergence(base, disabled) is not None or tuple(base) != tuple(disabled):
        raise AssertionError("disabled wrapper differs from base")


@dataclass(frozen=True, slots=True)
class Support:
    """Exact category + prefit transform W, with W.T @ W = inverse covariance."""
    category: tuple[str, ...]
    center: tuple[float, ...]
    whitener: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        category = tuple(self.category)
        center = np.asarray(self.center, dtype=float)
        w = np.asarray(self.whitener, dtype=float)
        if (not category or any(type(s) is not str or not s for s in category)
                or center.ndim != 1 or not center.size or w.shape != (center.size, center.size)
                or not np.isfinite(center).all() or not np.isfinite(w).all()
                or np.linalg.matrix_rank(w) != center.size):
            raise ValueError("invalid support")
        object.__setattr__(self, "category", category)
        object.__setattr__(self, "center", tuple(center.tolist()))
        object.__setattr__(self, "whitener", tuple(map(tuple, w.tolist())))


@dataclass(frozen=True, slots=True)
class KnowledgeGuard:
    dimensions: tuple[str, ...]
    supports: tuple[Support, ...]
    enter: float = .7
    exit: float = .9

    def __post_init__(self):
        object.__setattr__(self, "dimensions", tuple(self.dimensions))
        object.__setattr__(self, "supports", tuple(self.supports))
        n = len(self.dimensions)
        if (not n or len(set(self.dimensions)) != n or not self.supports
                or any(type(k) is not str or not k for k in self.dimensions)
                or any(len(s.center) != n for s in self.supports)
                or not 0 < self.enter <= self.exit <= 1):
            raise ValueError("invalid guard")

    def assess(self, category: tuple[str, ...], point: Mapping[str, float | None],
               previous_active: int | None = None) -> tuple[str, int | None]:
        """Return state and support index. Carry index only within this frozen guard."""
        values = [point.get(k) for k in self.dimensions]
        if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in values):
            return "OUT", None
        active, gray = [], False
        for i, s in enumerate(self.supports):
            if s.category != category:
                continue
            d = np.linalg.norm(np.asarray(s.whitener) @ (np.asarray(values) - s.center))
            if d <= (self.exit if i == previous_active else self.enter):
                active.append((d, i))
            gray |= bool(d <= 1.)
        if active:
            return "ACTIVE", min(active)[1]
        return ("GRAY" if gray else "OUT"), None
