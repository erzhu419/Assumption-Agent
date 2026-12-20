"""Rear-axle motion in metres, seconds and radians. Headings remain unwrapped."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class State:
    x: float
    y: float
    theta: float
    v: float


@dataclass(frozen=True)
class Control:
    a: float
    kappa: float


@dataclass(frozen=True)
class Body:
    length: float
    width: float
    offset: float = 0.0  # signed rear-axle-to-centre distance

    def __post_init__(self):
        if not all(map(math.isfinite, (self.length, self.width, self.offset))):
            raise ValueError("nonfinite footprint")
        if self.length <= 0.0 or self.width <= 0.0:
            raise ValueError("nonpositive footprint dimensions")

    @property
    def radius(self) -> float:
        """Largest footprint-point distance from the moving reference point."""
        return math.hypot(abs(self.offset) + self.length / 2, self.width / 2)


PED = Body(0.6, 0.6)


@dataclass(frozen=True)
class Segment:
    start: State
    end: State
    control: Control
    h: float
    mode: str


def sinc(u: float) -> float:
    if abs(u) < 1e-6:
        return 1.0 + u * u * (-1.0 / 6 + u * u / 120)
    return math.sin(u) / u


def _arc(state: State, kappa: float, h: float, v_end: float) -> State:
    length = (state.v + v_end) * (0.5 * h)
    beta = kappa * length
    mid = state.theta + 0.5 * beta
    chord = length * sinc(0.5 * beta)
    return State(state.x + chord * math.cos(mid), state.y + chord * math.sin(mid),
                 state.theta + beta, v_end)


def _check_inputs(state: State, control: Control, h: float) -> None:
    if not all(map(math.isfinite, (state.x, state.y, state.theta, state.v,
                                    control.a, control.kappa, h))):
        raise ValueError("nonfinite motion")
    if h < 0 or state.v < 0:
        raise ValueError("negative duration or speed")


def segments(state: State, control: Control, h: float) -> tuple[Segment, ...]:
    """Expose both pieces of a stop. Steering is held while stationary."""
    _check_inputs(state, control, h)
    if state.v == 0 and control.a <= 0:
        return (Segment(state, state, Control(0.0, control.kappa), h, "STOP_DWELL"),)
    v1 = state.v + control.a * h
    if v1 >= 0:
        end = _arc(state, control.kappa, h, v1)
        return (Segment(state, end, control, h, "ACTIVE"),)
    stop = -state.v / control.a
    rest = _arc(state, control.kappa, stop, 0.0)
    return (Segment(state, rest, control, stop, "ACTIVE"),
            Segment(rest, rest, Control(0.0, control.kappa), h - stop, "STOP_DWELL"))


def advance(state: State, control: Control, h: float) -> State:
    """Evaluate the endpoint, avoiding segment allocations on ordinary arcs."""
    _check_inputs(state, control, h)
    v1 = state.v + control.a * h
    if v1 < 0:
        return segments(state, control, h)[-1].end
    return _arc(state, control.kappa, h, v1)


def inverse(end: State, control: Control, h: float) -> State:
    """Invert one constant arc. For a split stop, invert the pieces in reverse.

    The active duration must be supplied for braking to rest. The total elapsed
    time including a dwell does not determine a unique upstream speed.
    """
    _check_inputs(end, control, h)
    v0 = end.v - control.a * h
    if v0 < 0:
        raise ValueError("inverse requires a negative initial speed")
    return _arc(end, control.kappa, -h, v0)


def validate(state: State, control: Control, previous: Optional[Control], h: float,
             dt: float = 0.1, v_max: float = 16.0, ped: bool = False) -> None:
    """Test a command over its full active interval and any stationary tail.

    Command rates use the controller period, independent of integration splits.
    A stationary tail has zero physical acceleration and lateral force.
    """
    _check_inputs(state, control, h)
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(v_max) or v_max < 0:
        raise ValueError("invalid rate interval or speed limit")
    peak = max(state.v, state.v + control.a * h)
    eps = 1e-10
    if peak > (min(v_max, 4.5) if ped else v_max) + eps:
        raise ValueError("speed limit")
    if ped:
        if abs(control.a) > 4.0 + eps or control.kappa != 0:
            raise ValueError("pedestrian acceleration or heading")
        return
    if not -6.0 - eps <= control.a <= 3.5 + eps:
        raise ValueError("acceleration limit")
    if abs(control.kappa) > 0.22 + eps:
        raise ValueError("curvature limit")
    if control.a ** 2 + (peak ** 2 * control.kappa) ** 2 > 64.0 + eps:
        raise ValueError("friction circle")
    if previous is not None:
        if not abs(control.a - previous.a) <= 12.0 * dt + eps:
            raise ValueError("acceleration rate")
        if not abs(control.kappa - previous.kappa) <= 0.50 * dt + eps:
            raise ValueError("curvature rate")
