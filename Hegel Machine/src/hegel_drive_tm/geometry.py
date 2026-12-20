"""Oriented footprints and continuous event detection for constant commands."""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Optional

import numpy as np

from .kinematics import Body, Control, State, advance


# Screen for competing faces over the whole bracket. At the refined
# boundary resolve a one-micrometre offset from a true corner tie.
AXIS_SCREEN_M = 1e-5
AXIS_TIE_M = 1e-7
CORNER_TOL_S = 1e-9


def corners(state: State, body: Body) -> np.ndarray:
    """Counterclockwise from front left, relative to the rear axle."""
    c, s = math.cos(state.theta), math.sin(state.theta)
    front, back = body.offset + body.length / 2, body.offset - body.length / 2
    w = body.width / 2
    return np.array([(state.x + c * x - s * y, state.y + s * x + c * y)
                     for x, y in ((front, w), (back, w), (back, -w), (front, -w))])


def _frame(ax, ay, ac, sa, a, bx, by, bc, sb, b):
    """Centre displacement in each box's frame and relative rotation."""
    dx = bx - ax + b.offset * bc - a.offset * ac
    dy = by - ay + b.offset * sb - a.offset * sa
    return (ac * dx + sa * dy, ac * dy - sa * dx,
            bc * dx + sb * dy, bc * dy - sb * dx,
            ac * bc + sa * sb, ac * sb - sa * bc)


def _relative(a, body_a, b, body_b):
    return _frame(a.x, a.y, math.cos(a.theta), math.sin(a.theta), body_a,
                  b.x, b.y, math.cos(b.theta), math.sin(b.theta), body_b)


def _gaps(frame, a, b):
    x, y, u, v, c, s = frame
    c, s = abs(c), abs(s)
    return (abs(x) - (a.length + c * b.length + s * b.width) / 2,
            abs(y) - (a.width + s * b.length + c * b.width) / 2,
            abs(u) - (b.length + c * a.length + s * a.width) / 2,
            abs(v) - (b.width + s * a.length + c * a.width) / 2)


def _corner_dist2(x, y, c, s, a, b, minimum, maximum):
    """Minimum squared distance from the vertices of B to closed box A."""
    best = math.inf
    for lon in (b.length / 2, -b.length / 2):
        for lat in (b.width / 2, -b.width / 2):
            dx = maximum(abs(x + lon * c - lat * s) - a.length / 2, 0.0)
            dy = maximum(abs(y + lon * s + lat * c) - a.width / 2, 0.0)
            best = minimum(best, dx * dx + dy * dy)
    return best


def _outside2(frame, a, b, minimum, maximum):
    # A closest pair between disjoint segments always admits a vertex endpoint.
    x, y, u, v, c, s = frame
    return minimum(_corner_dist2(x, y, c, s, a, b, minimum, maximum),
                   _corner_dist2(-u, -v, c, -s, b, a, minimum, maximum))


def separation(a: State, body_a: Body, b: State, body_b: Body) -> float:
    """Euclidean gap when separated, negative minimum translation in overlap."""
    frame = _relative(a, body_a, b, body_b)
    gap = max(_gaps(frame, body_a, body_b))
    if gap <= 0:
        return gap
    return math.sqrt(_outside2(frame, body_a, body_b, min, max))


def distances(states_a: np.ndarray, body_a: Body, states_b: np.ndarray,
              body_b: Body) -> np.ndarray:
    """Vectorized signed separation on broadcastable (..., x/y/theta/v) paths."""
    a, b = np.asarray(states_a, dtype=float), np.asarray(states_b, dtype=float)
    frame = _frame(a[..., 0], a[..., 1], np.cos(a[..., 2]), np.sin(a[..., 2]), body_a,
                   b[..., 0], b[..., 1], np.cos(b[..., 2]), np.sin(b[..., 2]), body_b)
    gap = np.maximum.reduce(_gaps(frame, body_a, body_b))
    d2 = _outside2(frame, body_a, body_b, np.minimum, np.maximum)
    return np.where(gap <= 0, gap, np.sqrt(d2))


@dataclass(frozen=True)
class Contact:
    chart: str
    point: tuple[float, float]
    normal: tuple[float, float]
    d_dot_n: float
    features: tuple[str, str]


def _support(state, body, nx, ny, direction):
    """Return the normal coordinate and tangent interval of a support feature."""
    c, s = math.cos(state.theta), math.sin(state.theta)
    x, y = state.x + body.offset * c, state.y + body.offset * s
    n, t, span = nx * x + ny * y, nx * y - ny * x, 0.0
    features = []
    for ux, uy, half, plus, minus in ((c, s, body.length / 2, "front", "rear"),
                                      (-s, c, body.width / 2, "left", "right")):
        dot = ux * nx + uy * ny
        if abs(dot) <= 1e-10:
            span = half
        else:
            sign = direction if dot > 0 else -direction
            n += sign * half * dot
            t += sign * half * (nx * uy - ny * ux)
            features.append(plus if sign > 0 else minus)
    return n, t - span, t + span, "_".join(features)


def _normal_speed(state, control, x, y, nx, ny):
    omega = state.v * control.kappa
    vx = state.v * math.cos(state.theta) - omega * (y - state.y)
    vy = state.v * math.sin(state.theta) + omega * (x - state.x)
    return nx * vx + ny * vy


def contact(a: State, body_a: Body, control_a: Control, b: State, body_b: Body,
            control_b: Control, *, tie_margin=AXIS_TIE_M) -> Contact:
    """Local chart at first touch. The normal points from A towards B."""
    frame = _relative(a, body_a, b, body_b)
    gaps = _gaps(frame, body_a, body_b)
    peak = max(gaps)
    active = [i for i, gap in enumerate(gaps) if peak - gap <= tie_margin]
    ac, sa = math.cos(a.theta), math.sin(a.theta)
    bc, sb = math.cos(b.theta), math.sin(b.theta)
    axes = ((ac, sa), (-sa, ac), (bc, sb), (-sb, bc))
    i = active[0]
    nx, ny = axes[i]
    if frame[i] < 0:
        nx, ny = -nx, -ny
    ambiguous = any(abs(nx * axes[j][1] - ny * axes[j][0]) > 1e-8 for j in active)
    an, alo, ahi, af = _support(a, body_a, nx, ny, 1)
    bn, blo, bhi, bf = _support(b, body_b, nx, ny, -1)
    # With parallel faces the contact set can be a segment. Use its midpoint.
    n, t = (an + bn) / 2, (max(alo, blo) + min(ahi, bhi)) / 2
    x, y = n * nx - t * ny, n * ny + t * nx
    speed = (_normal_speed(b, control_b, x, y, nx, ny)
             - _normal_speed(a, control_a, x, y, nx, ny))
    if ambiguous:
        chart = "ambiguous"
    elif abs(speed) <= 0.25:
        chart = "grazing"
    elif i == 0:
        chart = "front_first" if frame[i] > 0 else "rear"
    elif i == 1:
        chart = "side_first"
    else:
        chart = "corner_edge"
    return Contact(chart, (x, y), (nx, ny), speed, (af, bf))


@dataclass(frozen=True)
class Motion:
    state: State
    body: Body
    control: Control

    def speed_bound(self, h):
        peak = max(self.state.v, self.state.v + self.control.a * h)
        return peak + self.body.radius * abs(self.control.kappa) * peak


@dataclass(frozen=True)
class Event:
    pair: tuple[str, str]
    lo: float
    hi: float
    contact: Contact
    simultaneous: tuple[tuple[str, str], ...] = ()


class UnresolvedInterval(ArithmeticError):
    """The swept bound could not certify exclusion or find a contact."""


def _sweep(pair, a, b, h, tol, eps):
    speed = a.speed_bound(h) + b.speed_bound(h)
    samples = 0

    def states(t):
        return advance(a.state, a.control, t), advance(b.state, b.control, t)

    def gap(t):
        nonlocal samples
        samples += 1
        if samples > 65536:
            raise UnresolvedInterval((pair, t, "subdivision budget"))
        x, y = states(t)
        d = separation(x, a.body, y, b.body)
        if not math.isfinite(d):
            raise UnresolvedInterval((pair, t, "nonfinite separation"))
        return d

    def search(lo, hi, right, resolution):
        if right <= 0 and hi - lo <= resolution:
            return lo, hi
        mid = (lo + hi) / 2
        if mid == lo or mid == hi or hi - lo < 1e-14:
            raise UnresolvedInterval((pair, lo, hi))
        d = gap(mid)
        if d > (hi - lo) * 0.5 * speed + eps:
            return None
        # A positive endpoint or a narrow interval alone never proves absence.
        return search(lo, mid, d, resolution) or search(mid, hi, right, resolution)

    if gap(0) <= 0:
        bracket = (0.0, 0.0)
    elif h == 0:
        return None
    else:
        bracket = search(0.0, h, gap(h), tol)
    if bracket is None:
        return None
    lo, hi = bracket
    x, y = states(lo)
    margin = AXIS_SCREEN_M + 2 * speed * (hi - lo)
    detail = contact(x, a.body, a.control, y, b.body, b.control, tie_margin=margin)
    if detail.chart == "ambiguous":
        # Preserve the exclusions preceding lo. Classifying inside the
        # overlap can select the slower closing axis at a corner.
        if hi - lo > CORNER_TOL_S:
            refined = search(lo, hi, 0., CORNER_TOL_S)
            if refined is None:
                raise UnresolvedInterval((pair, lo, hi, "lost corner contact"))
            lo, hi = refined
            x, y = states(lo)
        detail = contact(x, a.body, a.control, y, b.body, b.control)
    return Event(pair, lo, hi, detail)


def first_contact(actors: Mapping[str, Motion], h: float, tol: float = 0.0005,
                  eps: float = 1e-12) -> Optional[Event]:
    """Check all pairs over a command interval, retaining unresolved order ties.

    Actor insertion order fixes the ordered pair convention. All times are
    relative to the beginning of the interval.
    """
    if not (0 < tol <= 0.0005 and 0 <= h < math.inf and 0 <= eps < math.inf):
        raise ValueError("invalid sweep interval or tolerance")
    hits = []
    end = h
    for i, j in combinations(actors, 2):
        event = _sweep((i, j), actors[i], actors[j], end, tol, eps)
        if event is not None:
            hits.append(event)
            end = event.hi
    if not hits:
        return None
    first = min(hits, key=lambda event: event.hi)
    ties = tuple(event.pair for event in hits if event is not first and event.lo <= first.hi)
    return Event(first.pair, first.lo, first.hi, first.contact, ties)
