"""Physical verification of superposed, ownership-preserving suffix revisions."""
from __future__ import annotations

import math
import struct
from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from . import lattice
from .lattice import Feasibility
from .track_s import DT
from .triggers import TriggerThresholds, _TIE_EPS


V5_YIELD_LEVELS = (4.5, 5.5, 6.5, 8.)


@dataclass(frozen=True, slots=True)
class RevisionOverlay:
    """Increments on the owned reference, starting at absolute actuation time."""

    start_ns: int
    duration_s: float
    delta_v: float
    lateral: float
    target_contract_id: str
    leaf_path: str
    continuation_mode: str = "STOP"
    handback_s: float = 2.5
    horizon_s: float | None = None
    override_s: float | None = None  # STOP deadline from the original preparation start


def is_strengthening(owned: lattice.PreventiveContract, target: lattice.PreventiveContract) -> bool:
    return (owned.delta_v <= target.delta_v <= 3. and owned.lateral * target.lateral >= 0.
            and (target.delta_v > owned.delta_v or (owned.lateral == 0. and target.lateral != 0.)))


def is_yield_authority(owned: lattice.PreventiveContract, target: lattice.PreventiveContract, *,
                       allow_v5_yield_escalation: bool = False) -> bool:
    """V5 lets either FIRM duration authorize a stronger full-duration yield."""
    if allow_v5_yield_escalation:
        return (target.delta_v == 3. and owned.lateral * target.lateral >= 0.
                and owned.delta_v < V5_YIELD_LEVELS[-1])
    return (owned.delta_v < target.delta_v and target.delta_v == 3.
            and target.duration_fraction == 1. and owned.lateral * target.lateral >= 0.)


def _unit(t, start, duration):
    u = (t - start) / duration
    if isinstance(u, np.ndarray):
        return np.clip(u, 0., 1.)
    return 0. if u <= 0. else 1. if u >= 1. else u


def _q(u):
    return u**3 * (10. + u * (-15. + 6.*u))


def _slope(u):
    return 30. * u**2 * (1.-u)**2


def _bend(u):
    return 60. * u * (1.-u) * (1.-2.*u)


def _integral(t, start, duration):
    """Integral from the measurement epoch, including a completed hold."""
    def primitive(s):
        u = _unit(s, start, duration)
        tail = s - start - duration
        tail = np.maximum(tail, 0.) if isinstance(tail, np.ndarray) else max(tail, 0.)
        return duration * u**4 * (2.5 + u * (-3. + u)) + tail
    return primitive(t) - primitive(0.)


def _quadratic_roots(a, b, c):
    if a == 0.:
        return (-c/b,) if b else ()
    disc = b*b - 4.*a*c
    if disc < 0.:
        return ()
    q = -.5 * (b + math.copysign(math.sqrt(disc), b))
    return (q/a, c/q) if q else (0.,)


def _zeros(f, points):
    """Split at all derivative zeros before bisecting each monotone piece."""
    left = points[0]
    low = f(left)
    if low == 0.:
        yield left
    for right in points[1:]:
        high = f(right)
        if high == 0.:
            yield right
        elif low < 0. < high or high < 0. < low:
            a, b = left, right
            for _ in range(54):
                mid = .5*(a+b)
                value = f(mid)
                if value == 0.:
                    a = b = mid
                    break
                if (value > 0.) == (low > 0.):
                    a = mid
                else:
                    b = mid
            yield .5*(a+b)
        left, low = right, high


def _range_over(f, points, a, b):
    values = [f(a), f(b)]
    values.extend(f(s) for s in points if a < s < b)
    return min(values), max(values)


@dataclass(frozen=True)
class CombinedProfile:
    """Measured suffix with two clocks in seconds relative to this observation.

    Cached critical times are local to this profile. Rear followers, moving
    obstacles and lane intervals reuse the same piecewise polynomial splits.
    """

    T: float
    v_anchor: float
    a_anchor: float
    y_anchor: float
    start0: float
    duration0: float
    dv0: float
    lat0: float
    start1: float = 0.
    duration1: float = 1.
    dv1: float = 0.
    lat1: float = 0.
    anchor_T: float | None = None
    command_anchor: float | None = None  # original feedforward, before measured reanchoring

    def __post_init__(self):
        lattice._finite(self.T, self.v_anchor, self.a_anchor, self.y_anchor,
                        self.start0, self.duration0, self.dv0, self.lat0,
                        self.start1, self.duration1, self.dv1, self.lat1)
        if self.T < 0. or min(self.duration0, self.duration1) <= 0.:
            raise ValueError("invalid combined profile clock")
        if self.anchor_T is not None and not 0. <= self.anchor_T <= self.T:
            raise ValueError("invalid anchor horizon")
        if self.command_anchor is not None:
            lattice._finite(self.command_anchor)

    @property
    def anchor_end(self):
        return self.T if self.anchor_T is None else self.anchor_T

    def x(self, t):
        h = np.minimum(t, self.anchor_end) if isinstance(t, np.ndarray) else min(t, self.anchor_end)
        return (self.v_anchor*t + self.a_anchor*h*(t - .5*h)
                - self.dv0*_integral(t, self.start0, self.duration0)
                - self.dv1*_integral(t, self.start1, self.duration1))

    def v(self, t):
        h = np.minimum(t, self.anchor_end) if isinstance(t, np.ndarray) else min(t, self.anchor_end)
        return (self.v_anchor + self.a_anchor*h
                - self.dv0*_q(_unit(t, self.start0, self.duration0))
                - self.dv1*_q(_unit(t, self.start1, self.duration1)))

    def y(self, t):
        return (self.y_anchor + self.lat0*_q(_unit(t, self.start0, self.duration0))
                + self.lat1*_q(_unit(t, self.start1, self.duration1)))

    def a_long(self, t):
        active = t <= self.T if self.anchor_T is None else t < self.anchor_T
        return (self.a_anchor*active
                - self.dv0*_slope(_unit(t, self.start0, self.duration0))/self.duration0
                - self.dv1*_slope(_unit(t, self.start1, self.duration1))/self.duration1)

    def y_dot(self, t):
        return (self.lat0*_slope(_unit(t, self.start0, self.duration0))/self.duration0
                + self.lat1*_slope(_unit(t, self.start1, self.duration1))/self.duration1)

    def j_long(self, t):
        return (-self.dv0*_bend(_unit(t, self.start0, self.duration0))/self.duration0**2
                - self.dv1*_bend(_unit(t, self.start1, self.duration1))/self.duration1**2)

    def a_lat(self, t):
        return (self.lat0*_bend(_unit(t, self.start0, self.duration0))/self.duration0**2
                + self.lat1*_bend(_unit(t, self.start1, self.duration1))/self.duration1**2)

    @cached_property
    def knots(self):
        points = {0., self.T, self.start0, self.start0 + self.duration0}
        if self.a_anchor and 0. < self.anchor_end < self.T:
            points.add(self.anchor_end)
        if self.dv1 or self.lat1:
            points.update((self.start1, self.start1 + self.duration1))
        return tuple(sorted(t for t in points if 0. <= t <= self.T))

    def _cubic_extrema(self, w0, w1):
        """Critical times of sum(w Q''/D²) and peak of its derivative.

        On each piece Q''' is quadratic. Express it in z=(s-a)/(b-a)
        for stability, evaluating both one-sided limits at each knot.
        """
        points, peak = set(self.knots), 0.
        for a, b in zip(self.knots, self.knots[1:]):
            A = B = C = 0.
            for start, duration, weight in ((self.start0, self.duration0, w0),
                                            (self.start1, self.duration1, w1)):
                if not weight or start >= b or start + duration <= a:
                    continue
                u, h = (a-start)/duration, (b-a)/duration
                k = 60.*weight/duration**3
                A += 6.*k*h*h
                B += 6.*k*h*(2.*u - 1.)
                C += k*(1. - 6.*u*(1.-u))
            points.update(a + (b-a)*z for z in _quadratic_roots(A, B, C) if 0. < z < 1.)
            peak = max(peak, abs(C), abs(A+B+C))
            if A:
                z = -.5*B/A
                if 0. < z < 1.:
                    peak = max(peak, abs((A*z+B)*z+C))
        return tuple(sorted(points)), peak

    @cached_property
    def _jerk_points(self):
        return self._cubic_extrema(-self.dv0, -self.dv1)[0]

    @cached_property
    def _accel_points(self):
        points = set(self.knots).union(_zeros(self.j_long, self._jerk_points))
        # The original feedforward ends abruptly even when the overlay
        # continues. Check the limits on both sides of that change.
        if self.a_anchor and self.anchor_T is not None and self.anchor_T > 0.:
            points.add(math.nextafter(self.anchor_T, 0.))
        return tuple(sorted(points))

    def _speed_points(self, accel):
        roots = _zeros(lambda s: self.a_long(s) - accel, self._accel_points)
        return tuple(sorted(set(self.knots).union(roots)))

    @cached_property
    def _v_points(self):
        return self._speed_points(0.)

    def relative_roots(self, a, b, v0, accel):
        """All isolated roots of v(s) - (v0 + accel*s) from a through b."""
        if b < a:
            return ()
        points = self._speed_points(accel) if accel else self._v_points
        splits = (a, *(s for s in points if a < s < b), b)
        return tuple(_zeros(lambda s: self.v(s) - (v0 + accel*s), splits))

    @cached_property
    def _lat_extrema(self):
        return self._cubic_extrema(self.lat0, self.lat1)

    @cached_property
    def _rate_points(self):
        roots = _zeros(self.a_lat, self._lat_extrema[0])
        return tuple(sorted(set(self.knots).union(roots)))

    def lateral_critical(self, v_y=0.):
        """Split y(s) - v_y*s into monotone pieces for a moving obstacle."""
        roots = _zeros(lambda s: self.y_dot(s) - v_y, self._rate_points)
        return tuple(sorted(set(self.knots).union(roots)))

    @cached_property
    def lateral_knots(self):
        return self.lateral_critical()

    def y_range(self, a, b):
        return _range_over(self.y, self.lateral_knots, a, b)

    def y_dot_range(self, a, b):
        return _range_over(self.y_dot, self._rate_points, a, b)

    def v_range(self, a, b):
        return _range_over(self.v, self._v_points, a, b)


def combined_profile(scene, prep, elapsed_s, revision=None, *, start1=None) -> CombinedProfile:
    """Undo the measured contributions of both curves exactly once."""
    if elapsed_s < 0. or not math.isfinite(elapsed_s):
        raise ValueError("invalid elapsed time")
    e, q = scene.ego, prep.contract
    base_rem = max(0., scene.T - elapsed_s)
    remaining = base_rem
    anchor_T = None
    duration0 = q.duration_fraction * scene.T
    revision = revision if revision is not None else prep.revision
    if revision is None:
        start1, duration1, dv1, lat1 = 0., 1., 0., 0.
    else:
        if revision.override_s is not None and not 0. <= revision.override_s < math.inf:
            raise ValueError("invalid revision override")
        if revision.horizon_s is not None:
            if not math.isfinite(revision.horizon_s) or not 0. < revision.horizon_s <= 3.5 + 1.e-9:
                raise ValueError("invalid revision horizon")
            remaining = max(0., max(scene.T, revision.horizon_s) - elapsed_s)
            anchor_T = base_rem
        if start1 is None:
            # Subtract clocks before conversion to keep a tick-aligned
            # overlay aligned with the command and its original deadline.
            start1 = (revision.start_ns - prep.start_ns - round(elapsed_s*1e9))/1e9
        duration1, dv1, lat1 = revision.duration_s, revision.delta_v, revision.lateral
        if not math.isfinite(duration1) or duration1 <= 0.:
            raise ValueError("invalid revision duration")
    lat0 = q.lateral
    if prep.lateral_dropped:
        lat0 = lat1 = 0.
    u0 = _unit(0., -elapsed_s, duration0)
    u1 = _unit(0., start1, duration1)
    drop = q.delta_v*_q(u0) + dv1*_q(u1)
    rate = q.delta_v*_slope(u0)/duration0 + dv1*_slope(u1)/duration1
    shift = lat0*_q(u0) + lat1*_q(u1)
    accel = min(prep.a0, e.a0 + rate) if base_rem else 0.
    return CombinedProfile(remaining, e.v0 + drop, accel, e.y0 - shift,
                           -elapsed_s, duration0, q.delta_v, lat0, start1, duration1, dv1, lat1, anchor_T,
                           command_anchor=prep.a0 if revision is not None else None)


@dataclass(frozen=True, slots=True)
class ProfileExtrema:
    min_v: float
    min_a_long: float
    max_a_long: float
    max_abs_a_lat: float
    max_abs_j_long: float
    max_abs_j_lat: float

    @property
    def max_jerk(self):
        return max(self.max_abs_j_long, self.max_abs_j_lat)

    def ok(self, ego):
        return (self.min_v >= -1.e-12 and self.min_a_long >= -ego.max_decel - 1.e-12
                and self.max_a_long <= ego.max_accel + 1.e-12
                and self.max_abs_a_lat <= 3.5 + 1.e-12 and self.max_jerk <= ego.j_max + 1.e-12)


def combined_profile_extrema(profile: CombinedProfile) -> ProfileExtrema:
    """Polynomial extrema and 20 Hz jerk through the owned anchor cutoff."""
    p = profile
    accelerations = tuple(map(p.a_long, p._accel_points))
    times, max_j_lat = p._lat_extrema
    max_j_long = max(abs(p.j_long(t)) for t in p._jerk_points)
    cut = p.anchor_end
    if 0. < cut <= p.T and (p.anchor_T is not None or p.command_anchor is not None):
        # STOP and handback can outlast even a terminal cutoff. Keep the
        # centred bound and also check the two actual tick averages used by
        # _Preparation.command. A completed quintic contributes zero.
        def quintic_accel(a, b):
            return -sum(dv * (_q(_unit(b, start, duration)) - _q(_unit(a, start, duration))) / DT
                        for dv, start, duration in ((p.dv0, p.start0, p.duration0),
                                                    (p.dv1, p.start1, p.duration1)))

        before = quintic_accel(cut - DT, cut)
        after = quintic_accel(cut, cut + DT)
        centered = p.a_long(max(0., cut - .5 * DT)) - p.a_long(cut + .5 * DT)
        max_j_long = max(max_j_long, abs(centered) / DT)
        for anchor in (p.a_anchor, p.command_anchor):
            if anchor is not None:
                max_j_long = max(max_j_long, abs(anchor) / DT, abs(anchor + before - after) / DT)
    return ProfileExtrema(min(map(p.v, p._v_points)), min(accelerations), max(accelerations),
                          max(abs(p.a_lat(t)) for t in times), max_j_long, max_j_lat)


@dataclass(frozen=True, slots=True)
class RevisionEvaluation:
    """One resolved continuation. The handback clock is relative to the original start."""

    target: lattice.PreventiveContract | None
    delay_s: float
    status: Feasibility
    reason: str
    mixed_utility: float = 0.
    reveal_time: float = math.inf
    switch_s: float = math.inf
    continuation_mode: str = "STOP"
    handback_s: float = 2.5
    front_margin: float = -math.inf
    rear_margin: float = -math.inf
    rear_gap: float = -math.inf
    analytic_rear_gap: float = -math.inf
    continuous_rear_gap: float = -math.inf
    evidence_s: float | None = None
    overlay: RevisionOverlay | None = None
    preempted: bool = False


@dataclass(frozen=True, slots=True)
class RevisionDecision:
    activate: bool
    complete: bool
    keep_eval: RevisionEvaluation
    best_eval: RevisionEvaluation | None
    evaluations: tuple[RevisionEvaluation, ...]
    j_keep: float | None
    j_wait_025: float
    j_wait_050: float
    j_wait: float
    j_rev: float
    vop_rev: float
    vop_rev_keep: float
    vop_rev_050: float

    @property
    def overlay(self):
        return self.best_eval.overlay if self.activate else None

    @property
    def status(self):
        return "ACTIVATE" if self.activate else "PASS"

    @property
    def reason(self):
        if not self.complete:
            return "SEARCH_UNRESOLVED"
        return "revision" if self.activate else "no_improvement"


def _reveal(scene, p, conditional):
    """Use the lattice sensor clock and clip each sightline to both box faces."""
    o, box = scene.obstacle, scene.occluder
    dt = lattice._SENSOR_PERIOD
    tick = int(o.t_onset / dt)
    tick += tick * dt < o.t_onset
    if box is None:
        at = tick * dt
        if at > o.t_clear:
            return math.inf
        return float(lattice._usable_tick(at)) if conditional else at
    for i in range(0, 1501, 64):
        t = np.arange(tick+i, tick+min(i+64, 1501)) * dt
        t = t[t <= o.t_clear]
        if not len(t):
            break
        if box is not None:
            x, y = p.x(t), p.y(t)
            dx = .5 * (o.s_lo + o.s_hi) - x
            dy = .5 * (o.y_lo + o.y_hi) + o.v_y * (t - o.t_onset) - y
            scale = np.where(dx == 0., 1., dx)
            u, w = (box.s_lo - x) / scale, (box.s_hi - x) / scale
            left = np.where(dx == 0., 0., np.maximum(0., np.minimum(u, w)))
            right = np.where(dx == 0., 1., np.minimum(1., np.maximum(u, w)))
            a, b = y + left * dy, y + right * dy
            t = t[(left > right) | (np.minimum(a, b) > box.y_hi) | (np.maximum(a, b) < box.y_lo)
                  | ((dx == 0.) & ((x < box.s_lo) | (x > box.s_hi)))]
        if len(t):
            return float(lattice._usable_tick(t[0]) if conditional else t[0])
    return math.inf


def _causal_switch(scene, reveal) -> float:
    return reveal + scene.ego.sigma + scene.ego.rho


def _hidden_switch(scene, prep, elapsed, response):
    """Only the regenerated crossing inherits an admitted maneuver's STOP."""
    if scene.occluder is None:
        return response
    if prep.revision is not None:
        deadline = prep.revision.override_s
    else:
        deadline = None if prep.lateral_dropped else prep.override_s
    return response if deadline is None else min(response, max(0., deadline - elapsed))


def _rear_switches(scene, prep, elapsed, reveal):
    """Distinct STOP clocks, with the causal replay first for diagnostics."""
    response = _causal_switch(scene, reveal)
    switches = [response, _hidden_switch(scene, prep, elapsed, response)]
    if prep.override_s is not None:
        # Later braking can delay the follower's first braking evidence.
        switches.append(max(0., prep.override_s - elapsed))
    if prep.revision is not None and prep.revision.override_s is not None:
        # A new reveal can clip the hidden switch before the revised STOP.
        switches.append(max(0., prep.revision.override_s - elapsed))
    return tuple(dict.fromkeys(switches))


def _crossing(value, level, a, b, rising):
    for _ in range(54):
        m = .5 * (a + b)
        if (value(m) < level) == rising:
            a = m
        else:
            b = m
    return .5 * (a + b)


def _overlaps(p, o, low, high, offset):
    """Closed overlap windows, including tangencies and the constant-offset tail."""
    onset, end, vy = o.t_onset, o.t_clear, o.v_y

    def value(t):
        return p.y(t) + offset - vy * (t - onset)

    knots = p.lateral_critical(vy) if vy else p.lateral_knots
    for a, b in zip(knots, knots[1:]):
        a, b = max(onset, a), min(end, b)
        if a > b:
            continue
        va, vb = value(a), value(b)
        if max(va, vb) < low or min(va, vb) > high:
            continue
        rising = va < vb
        first = a if low <= va <= high else _crossing(value, low if rising else high, a, b, rising)
        last = b if low <= vb <= high else _crossing(value, high if rising else low, a, b, rising)
        yield first, last
    start = max(onset, p.T)
    final = p.y(p.T) + offset
    if vy:
        a, b = sorted((onset + (final-low)/vy, onset + (final-high)/vy))
        start, end = max(start, a), min(end, b)
    elif not low <= final <= high:
        return
    if start <= end:
        yield start, end


def front_box_bounds(ego, profile=None, *, lateral=None):
    """Padded (rear, front, left, right) faces in the bumper-gap scene frame.

    Rotate the actual box first, then bound motion of the faces through
    the residual heading and the path tangent. The measured heading already
    includes the initial tangent. The residual decays monotonically.
    """
    e = ego
    if e.lane_verifier_version != "actual_v1" or not e.lane_geometry_valid:
        x, y = .5 * e.length + e.pos_margin_s, .5 * e.width + e.pos_margin_y
        return -x, x, -y, y
    c, s = abs(math.cos(e.box_yaw_rad)), abs(math.sin(e.box_yaw_rad))
    x = .5 * (e.length*c + e.width*s)
    y = .5 * (e.width*c + e.length*s)
    angle = abs(e.psi0)
    if profile is not None and (profile.lat0 or profile.lat1):
        lateral = lateral or profile
        residual = e.psi0 - math.atan2(lateral.y_dot(0.), max(1., e.v0))
        low, high = lateral.y_dot_range(0., profile.T)
        speed = max(1., profile.v_range(0., profile.T)[0])
        angle = max(math.atan2(max(0., -low), speed) + max(0., -residual),
                    math.atan2(max(0., high), speed) + max(0., residual))
    # Scene distances already include the box centre's longitudinal offset
    # and restore half the ego length. Only an increased projected half-length
    # can consume more of that gap. Bound |sin psi| by |psi| on both axes.
    dy = angle * (abs(e.box_offset_x) + x) + .5 * angle**2 * abs(e.box_offset_y)
    x = max(.5 * e.length, x + angle * y) + e.pos_margin_s
    y += max(e.pos_margin_y, e.lateral_tracking_margin_m) + dy
    return -x, x, e.box_offset_y - y, e.box_offset_y + y


def _windows(p, o, bounds, initial_y):
    lag = initial_y - p.y_anchor if p.lat0 or p.lat1 else 0.
    low = o.y_lo - bounds[3] - max(0., lag) - lattice._ROUND_OFF_M
    high = o.y_hi - bounds[2] - min(0., lag) + lattice._ROUND_OFF_M
    if not p.lat0 and not p.lat1 and not o.v_y:
        return [(o.t_onset, o.t_clear)] if low <= p.y_anchor <= high else []
    connected = []
    for a, b in _overlaps(p, o, low, high, 0.):
        if connected and a <= connected[-1][1]:
            connected[-1] = (connected[-1][0], max(connected[-1][1], b))
        else:
            connected.append((a, b))
    return connected


def revised_monitor_windows(ego, prep, elapsed_s, obstacle, horizon=2.5, *, profile=None, bounds=None):
    """Monitor boxes are in the current ego frame, including measured tracking error."""
    p = profile or combined_profile(lattice.SceneGeometry(ego, obstacle, T=horizon), prep, elapsed_s)
    return _windows(p, replace(obstacle, y_lo=obstacle.y_lo + ego.y0, y_hi=obstacle.y_hi + ego.y0),
                    bounds or front_box_bounds(ego, p), prep.y0)


@dataclass(frozen=True, slots=True)
class _Motion:
    profile: CombinedProfile
    switch: float
    brake: float

    @property
    def rolling(self):
        return self.switch == math.inf

    @property
    def stop(self):
        return self.switch + max(0., self.profile.v(self.switch)) / self.brake

    def full_braking(self, ego):
        """Shortest travel and earliest stop for this same switch clock."""
        return self if self.brake == ego.max_decel else replace(self, brake=ego.max_decel)

    def x(self, t):
        p = self.profile
        if self.rolling:
            if np.isscalar(t) and math.isinf(t):
                return math.inf if p.v(p.T) > 0. else p.x(p.T)
            return p.x(t)
        r = self.switch
        v = max(0., p.v(r))
        if not isinstance(t, np.ndarray):
            u = max(0., min(t - r, v / self.brake))
            return p.x(min(t, r)) + u * (v - .5 * self.brake * u)
        u = np.clip(t - r, 0., v / self.brake)
        return p.x(np.minimum(t, r)) + u * (v - .5 * self.brake * u)

    def v(self, t):
        if self.rolling:
            return self.profile.v(t)
        return np.maximum(0., self.profile.v(np.minimum(t, self.switch))
                          - self.brake * np.maximum(t - self.switch, 0.))


def _front_windows(scene, prep, p, extra_front_obstacles, *, lateral=None, extras_only=False):
    """Yield the primary first (unless omitted), then visible tracks and solids."""
    bounds = front_box_bounds(scene.ego, p, lateral=lateral)
    boxes = extra_front_obstacles if extras_only else (scene.obstacle, *extra_front_obstacles, *scene.solids)
    for box in boxes:
        hazard = isinstance(box, lattice.CorridorObstacle)
        o = box if hazard else lattice.CorridorObstacle(box.s_lo, box.s_hi, box.y_lo, box.y_hi)
        yield o, hazard, o.s_lo - bounds[1], o.s_hi - bounds[0], _windows(lateral or p, o, bounds, prep.y0)


def _front(scene, motion, response, sweeps):
    """Sweep the hazard and benign twins separately. Only STOP can cancel the shift."""
    p, e = motion.profile, scene.ego
    # Passing must clear the far face even under full braking. Yielding
    # must clear the near face through the longest possible stopping path.
    passing = motion.full_braking(e)
    front, benign_hit = math.inf, False
    last_conflict = max(p.T, response)
    interrupted = (e.lane_verifier_version == "actual_v1" and
                   any(lat and motion.switch < start + duration for lat, start, duration in
                       ((p.lat0, p.start0, p.duration0), (p.lat1, p.start1, p.duration1))))
    for o, hazard, near, far, windows in sweeps:
        if not hazard:
            for a, b in windows:
                end_x = p.x(b) if math.isfinite(b) else (math.inf if p.v(p.T) > 0. else p.x(p.T))
                benign_hit |= bool(p.x(a) <= far + lattice._ROUND_OFF_M and end_x >= near - lattice._ROUND_OFF_M)
        if interrupted:
            # As in lattice._stop_windows, reserve the entire certified lane
            # after cancellation. A future shift cannot buy STOP clearance.
            start, end = max(motion.switch, o.t_onset), o.t_clear
            if o.v_y:
                a, b = sorted((o.t_onset + (e.y_min-o.y_hi)/o.v_y, o.t_onset + (e.y_max-o.y_lo)/o.v_y))
                start, end = max(start, a), min(end, b)
            elif o.y_hi < e.y_min or o.y_lo > e.y_max:
                start = math.inf
            if math.isfinite(start) and start <= end:
                windows = (*windows, (start, end))
        for a, b in windows:
            last_conflict = max(last_conflict, b if math.isfinite(b) else a)
            end_x = motion.x(b)
            clearance = max(near - end_x, passing.x(a) - far)
            if hazard and o.v_x > 0. and b > p.T and end_x >= near:
                clearance = -math.inf
            front = min(front, clearance)
    end = float(lattice._usable_tick(last_conflict)) + lattice._FOLLOWER_DT if motion.rolling else motion.stop
    return float(front), benign_hit, end


def _braking_evidence(motion, prep, elapsed, ticks=None, speed=None):
    if prep.braking_ns is not None:
        return (prep.braking_ns - prep.start_ns - round(elapsed * 1e9)) / 1e9
    dt = lattice._FOLLOWER_DT
    p = motion.profile
    if ticks is None:
        ticks = lattice._follower_ticks(np.asarray(p.T))
        speed = motion.v(ticks)
    else:
        # A longer common replay must not move another row's evidence clock.
        n = math.ceil(p.T / dt) + 1
        ticks, speed = ticks[:n], speed[:n]
    future = ticks[1:]
    acceleration = np.where(future >= motion.switch, -motion.brake, p.a_long(future))
    observed = (acceleration <= -.5) | (speed[:-1] - speed[1:] >= .5 * dt)
    if observed.any():
        return float(future[observed.argmax()])
    return math.inf if motion.rolling else max(dt, float(lattice._usable_tick(motion.switch)))


def _analytic_gap(motion, rear, bf, reaction, end):
    """Partition at both braking events, both stops and every relative-speed zero."""
    vf = rear.v_f
    stopped = reaction + vf / bf
    if (not motion.rolling and reaction >= motion.switch and bf <= motion.brake
            and motion.profile.a_anchor <= 0.):
        # Relative velocity cannot increase until one vehicle stops.
        # The remaining separation then changes monotonically until rest.
        u = max(0., min(stopped - reaction, vf / bf))
        travel = vf * reaction + u * (vf - .5 * bf * u)
        return min(rear.gap0, rear.gap0 + motion.x(max(end, stopped)) - travel)
    if motion.rolling and not math.isfinite(reaction) and vf > motion.v(end):
        return -math.inf
    limit = max(end, stopped) if math.isfinite(stopped) else end
    times = sorted({0., end, limit, *(x for x in (motion.switch, reaction, stopped) if x < limit)})
    candidates = list(times)
    for a, b in zip(times, times[1:]):
        if a >= stopped or (not motion.rolling and a >= end):
            continue
        f = bf if a >= reaction else 0.
        intercept = vf + (f * reaction if f else 0.)
        if a < motion.switch:
            candidates.extend(motion.profile.relative_roots(a, b, intercept, -f))
        elif f > motion.brake:
            root = (intercept - motion.profile.v(motion.switch) - motion.brake * motion.switch) / (f - motion.brake)
            if a < root < b:
                candidates.append(root)
    t = np.asarray(candidates)
    return float(np.min(rear.gap0 + motion.x(t) - lattice._travel(vf, bf, reaction, t)))


def _rear_batch(scene, prep, elapsed, motions):
    """Share one common 20 Hz clock and one replay per follower realization.

    All rows have the same measured anchors and emergency brake.
    The exact handback sets the analytic response deadline. Rolling rows
    can require a longer replay before the follower can safely settle.
    """
    curves, unique = {}, []
    replays, curve_ids, ends, inverse = {}, [], [], []
    for motion, end in motions:
        p = motion.profile
        curve = struct.pack("9d", p.start0, p.duration0, p.dv0, p.start1, p.duration1, p.dv1,
                            p.T, p.anchor_end, motion.switch)
        if curve not in curves:
            curves[curve] = len(unique)
            unique.append(motion)
        # Only sampling is shared across different handbacks. Each replay
        # has its own valid sample count and settling budget.
        key = curves[curve], end
        if key not in replays:
            replays[key] = len(ends)
            curve_ids.append(curves[curve])
            ends.append(end)
        inverse.append(replays[key])

    if scene.rear is None:
        evidence = [_braking_evidence(m, prep, elapsed) for m in unique]
        return [(math.inf, math.inf, math.inf, math.inf, evidence[curve_ids[i]]) for i in inverse]

    dt = lattice._FOLLOWER_DT
    counts = np.ceil(np.asarray(ends) / dt).astype(np.intp) + 1
    rears = (scene.rear, *scene.additional_rears)
    slowest = min(rear.v_f for rear in rears)
    if any(m.rolling for m in unique):
        # The kernels include each row's sampled ego peak in the cruise
        # ceiling. Each rolling speed is constant after its own horizon.
        floor = max(lattice._FOLLOWER_CRUISE_MPS, max(rear.v_f for rear in rears))
        rho = max(delay for rear in rears for _, delay in rear.realizations)
        hold = np.zeros(len(unique), dtype=np.intp)
        for i, motion in enumerate(unique):
            if not motion.rolling:
                continue
            speeds = motion.v(lattice._follower_ticks(np.asarray(motion.profile.T)))
            post, cruise = float(speeds[-1]), max(floor, float(speeds.max()))
            if post < cruise - 1.e-12 and slowest < cruise:
                # Don't count nonclosing ticks as settlement while a slow
                # follower can still accelerate through ego speed at 2 m/s².
                extra = max(0., min(cruise, post + 1.) - slowest) / 2. + rho + .5
                hold[i] = min(lattice._FOLLOWER_TAIL_TICKS, math.ceil(extra / dt))
        counts += hold[curve_ids]
    ticks = np.arange(counts.max()) * dt
    x = np.asarray([m.x(ticks) for m in unique])
    v = np.maximum(0., [m.v(ticks) for m in unique])
    evidence = [_braking_evidence(m, prep, elapsed, ticks, speed) for m, speed in zip(unique, v)]
    if len(ends) != len(unique):
        x, v = x[curve_ids], v[curve_ids]
    gaps = []
    unsettled = np.zeros(len(ends), bool)
    for rear in rears:
        continuous = lattice._continuous_rear(rear, x, v, sample_counts=counts)
        unsettled |= continuous == -math.inf
        analytical, reactions = [], []
        for i, motion in enumerate(unique):
            # _analytic_gap includes the entire follower braking tail.
            # The rolling ego coasts after T, so the gap cannot decrease
            # after both T and the follower stop. Check deadlines separately.
            terminal = motion.profile.T if motion.rolling else motion.stop
            worst, latest = math.inf, 0.
            for bf, rho in rear.realizations:
                reaction = max(0., evidence[i] + rho)
                latest = max(latest, reaction)
                worst = min(worst, _analytic_gap(motion, rear, bf, reaction, terminal))
            analytical.append(worst)
            needs_response = motion.rolling and motion.profile.dv0 + motion.profile.dv1 > 0.
            reactions.append(latest if needs_response else -math.inf)
        minima = [-math.inf if reactions[i] >= end else analytical[i] for i, end in zip(curve_ids, ends)]
        gaps.append(lattice._RearGaps(np.asarray(minima)[inverse], continuous[inverse]))
    models, gap, margin = lattice._binding_rear(scene, gaps)
    # A tied analytic failure on a different track must not hide exhaustion.
    continuous = np.where(unsettled[inverse], -math.inf, models.continuous)
    return list(zip(gap.tolist(), margin.tolist(), models.analytic.tolist(), continuous.tolist(),
                    (evidence[curve_ids[i]] for i in inverse), strict=True))


def _side_clear(p, ego, initial_y, side_clear_fn):
    if not (p.lat0 or p.lat1):
        return True
    if side_clear_fn is None:
        return None if ego.lane_verifier_version == "actual_v1" else True
    # A smaller target can reverse lateral velocity without reversing the
    # final offset. Check both extremes of the actual and absolute references.
    low, high = p.y_range(0., p.T)
    lag = initial_y - p.y_anchor
    shifts = {min(low, low + lag) - ego.y0, max(high, high + lag) - ego.y0}
    passed = [side_clear_fn(s) for s in sorted(shifts) if s]
    if not passed:
        # A completed offset still needs a fresh side observation. Its full
        # displacement is already present in the measured lane coordinate.
        passed.append(side_clear_fn(0.))
    return None if None in passed else all(passed)


def _interval_bounds(t, samples, profiles, critical, value):
    """Tighten endpoint ranges with every interior polynomial extremum."""
    low = np.minimum(samples[:, :-1], samples[:, 1:])
    high = np.maximum(samples[:, :-1], samples[:, 1:])
    for i, p in enumerate(profiles):
        for s in critical(p):
            if 0. < s < p.T:
                j = bisect_left(t, s) - 1
                if s != t[j+1]:
                    v = value(p, s)
                    low[i, j] = min(low[i, j], v)
                    high[i, j] = max(high[i, j], v)
    return low, high


def _lane_batch(profiles, e, initial_y, elapsed, switches, *, lateral=None):
    """Group equal horizons so each terminal state uses its own recovery clock."""
    groups = {}
    for i, p in enumerate(profiles):
        groups.setdefault(p.T, []).append(i)
    if len(groups) == 1:
        return _lane_group(profiles, e, initial_y, elapsed, switches, lateral or profiles)
    ok = np.empty(len(profiles), bool)
    lateral = lateral or profiles
    for indices in groups.values():
        ok[indices] = _lane_group([profiles[i] for i in indices], e, initial_y, elapsed,
                                  switches[indices], [lateral[i] for i in indices])
    return ok


def _lane_group(profiles, e, initial_y, elapsed, switches, lateral):
    """Certify the superposed curves and terminal recovery on a shared clock."""
    lag = np.array([initial_y - p.y_anchor if p.lat0 or p.lat1 else 0. for p in profiles])[:, None]
    if e.lane_verifier_version == "legacy":
        low, high = np.asarray([p.y_range(0., p.T) for p in profiles]).T
        return lattice._on_road(e, low + np.minimum(0., lag[:, 0]), high + np.maximum(0., lag[:, 0]))
    if not e.lane_geometry_valid:
        return np.zeros(len(profiles), bool)

    # The first curve and current tangent are shared. Newly proposed
    # overlays start at or after t=0, so contribute no initial derivative.
    first = profiles[0]
    e = replace(e, psi0=e.psi0 - math.atan2(first.y_dot(0.), max(e.v0, 1.)))
    T = first.T
    dt = lattice._FOLLOWER_DT
    t = np.append(np.arange(max(1, math.ceil(T / dt))) * dt, T)
    starts, durations, dv, lat = np.array([
        (p.start1, p.duration1, p.dv1, p.lat1) for p in profiles]).T[:, :, None]
    u0, u1 = _unit(t, first.start0, first.duration0), _unit(t, starts, durations)
    q0, q1 = _q(u0), _q(u1)
    y = first.y_anchor + first.lat0*q0 + lat*q1
    rate = first.lat0*_slope(u0)/first.duration0 + lat*_slope(u1)/durations
    anchor_end = np.asarray([p.anchor_end for p in profiles])[:, None]
    speed = first.v_anchor + first.a_anchor*np.minimum(t, anchor_end) - first.dv0*q0 - dv*q1
    y_min, y_max = _interval_bounds(t, y, lateral, lambda p: p.lateral_knots, CombinedProfile.y)
    d_min, d_max = _interval_bounds(t, rate, lateral, lambda p: p._rate_points, CombinedProfile.y_dot)
    v_min, v_max = _interval_bounds(t, speed, profiles, lambda p: p._v_points, CombinedProfile.v)
    y_min += np.minimum(0., lag)
    y_max += np.maximum(0., lag)
    residual = lattice._residual_heading(e, t, elapsed)
    lo = np.arctan2(d_min, np.maximum(1., np.where(d_min < 0., v_min, v_max)))
    hi = np.arctan2(d_max, np.maximum(1., np.where(d_max > 0., v_min, v_max)))
    lo += np.minimum(residual[:-1], residual[1:])
    hi += np.maximum(residual[:-1], residual[1:])
    # Each oriented corner moves by at most its rotation radius times
    # the angular distance from the midpoint of this enclosing interval.
    psi = .5 * (lo + hi)
    offset = e.box_offset_x * np.sin(psi) + e.box_offset_y * np.cos(psi)
    radius = .5 * (e.length * abs(np.sin(psi + e.box_yaw_rad))
                   + e.width * abs(np.cos(psi + e.box_yaw_rad)))
    arm = math.hypot(e.box_offset_x, e.box_offset_y) + .5 * math.hypot(e.length, e.width)
    pad = radius + max(e.pos_margin_y, e.lateral_tracking_margin_m) + .5 * arm * (hi-lo)
    fits = ((y_min + offset - pad >= e.y_min - lattice._ROUND_OFF_M)
            & (y_max + offset + pad <= e.y_max + lattice._ROUND_OFF_M))
    angle = np.maximum(abs(lo), abs(hi))
    direction = np.where(lo >= 0., 1., np.where(hi <= 0., -1., 0.))
    fits &= lattice._stop_envelope_ok(e, y_min, y_max, v_max, angle, direction)
    ok = fits.all(axis=1)

    # Same tests as recovery_lane_ok, broadcast across terminal states.
    terminal = replace(e, psi0=float(residual[-1]))
    v = np.maximum(0., speed[:, -1:])
    final = y[:, -1:]
    late = np.isfinite(switches) & (switches > T)
    for end in (final, final + lag) if lag.any() else (final,):
        ok &= lattice._lateral_limits_ok(end[:, 0], e.recovery_duration_s, e.j_max)
        ok &= lattice._lane_return_ok(terminal, 0., end, v, stop_mask=True)
        ok &= lattice._straight_stop_ok(terminal, 0., end, v)
        if late.any():
            ok[late] &= lattice._straight_stop_ok(e, T, end[late], v[late], switches[late, None],
                                                  elapsed_s=elapsed)
    return ok


def _lane_ok(p, e, initial_y, elapsed, switch):
    return bool(_lane_batch([p], e, initial_y, elapsed, np.asarray([switch]))[0])


def _too_long(scene, p, end):
    return scene.rear is not None and end > p.T + lattice._FOLLOWER_TAIL_TICKS * lattice._FOLLOWER_DT


def _rear_checks(scene, prep, elapsed, branches):
    """Check each STOP clock with its own braking evidence and settling budget."""
    motions = []
    indices = []
    for motion, end, reveal in branches:
        first = len(motions)
        if motion.rolling:
            motions.append((motion, end))
        else:
            for switch in _rear_switches(scene, prep, elapsed, reveal):
                if switch == motion.switch:
                    motions.append((motion, end))
                else:
                    other = replace(motion, switch=switch)
                    motions.append((other, other.stop))
        if any(_too_long(scene, m.profile, stop) for m, stop in motions[first:]):
            del motions[first:]
            indices.append(None)
        else:
            indices.append((first, len(motions)))

    results = _rear_batch(scene, prep, elapsed, motions) if motions else []
    for pair in indices:
        if pair is None:
            yield None
            continue
        first, last = pair
        causal = results[first]
        if last == first + 1:
            yield causal
        else:
            # Keep the causal evidence clock for diagnostics. Each replay
            # already used its own braking evidence for follower response.
            gaps, margins, analytic, continuous, _ = zip(*results[first:last])
            yield min(gaps), min(margins), min(analytic), min(continuous), causal[4]


def _owned_motion(scene, prep, elapsed_s, conditional_recovery, extra_front_obstacles, *, extras_only=False,
                  front_stop_decel: float | None = None):
    p = combined_profile(scene, prep, elapsed_s)
    reveal = _reveal(scene, p, conditional_recovery)
    response = _causal_switch(scene, reveal)
    rolling = prep.continuation_mode != "STOP"
    # Check the physical suffix through measured acceleration jitter. The
    # revision bank enforces all dynamics limits when authorizing a change.
    if (not math.isfinite(response)
            or (rolling and p.v(p.T) <= 0.) or combined_profile_extrema(p).min_v < -1.e-9):
        return None
    switch = math.inf if rolling else response
    if not rolling and not extras_only:
        switch = _hidden_switch(scene, prep, elapsed_s, response)
    br_front = scene.ego.max_decel if rolling else lattice._front_brake(scene.ego, front_stop_decel)
    motion = _Motion(p, switch, br_front)
    sweeps = _front_windows(scene, prep, p, extra_front_obstacles, extras_only=extras_only)
    if switch < response:
        # Only scene.obstacle is virtual. The occluding box itself and
        # every other visible box must retain the full causal response.
        front, hit, end = _front(scene, motion, response, (next(sweeps),))
        visible, solid_hit, _ = _front(scene, replace(motion, switch=response), response, sweeps)
        return motion, reveal, (min(front, visible), hit or solid_hit, end)
    return motion, reveal, _front(scene, motion, response, sweeps)


def revised_front_contact(scene, prep, elapsed_s, *, conditional_recovery=False, extra_front_obstacles=(),
                          extras_only=False, front_stop_decel: float | None = None):
    result = _owned_motion(scene, prep, elapsed_s, conditional_recovery, extra_front_obstacles,
                           extras_only=extras_only, front_stop_decel=front_stop_decel)
    if result is None:
        return None
    _, _, (margin, benign_hit, _) = result
    return margin <= lattice._ROUND_OFF_M or benign_hit


def revised_rear_gap(scene, prep, elapsed_s, *, conditional_recovery=False, with_margin=False,
                     extra_front_obstacles=()):
    """Return the worst gap and optional margin across applicable stop clocks."""
    result = _owned_motion(scene, prep, elapsed_s, conditional_recovery, extra_front_obstacles)
    gap = margin = -math.inf
    if result is not None:
        motion, reveal, (_, _, end) = result
        rear, = _rear_checks(scene, prep, elapsed_s, [(motion, end, reveal)])
        if rear is not None and rear[3] != -math.inf:
            gap, margin = rear[:2]
    return (gap, margin) if with_margin else gap


def revised_lane_ok(scene, prep, elapsed_s, *, conditional_recovery=False, side_clear_fn=None):
    p = combined_profile(scene, prep, elapsed_s)
    switch = hidden = math.inf
    if prep.continuation_mode == "STOP":
        switch = _causal_switch(scene, _reveal(scene, p, conditional_recovery))
        if not math.isfinite(switch):
            return False
        hidden = _hidden_switch(scene, prep, elapsed_s, switch)
    return bool(_side_clear(p, scene.ego, prep.y0, side_clear_fn)
                and _lane_ok(p, scene.ego, prep.y0, elapsed_s, hidden)
                and (hidden == switch or _lane_ok(p, scene.ego, prep.y0, elapsed_s, switch)))


@dataclass(frozen=True, slots=True)
class _Branch:
    index: int
    row: RevisionEvaluation
    motion: _Motion
    lateral: CombinedProfile
    end: float
    benign_hit: bool
    comfort: float
    overlay: RevisionOverlay | None


def _score_branch(branch, road, rear_result, prior, elapsed, ego):
    row, motion, end = branch.row, branch.motion, branch.end
    p = motion.profile
    if rear_result is None:
        return row
    gap, rear, analytic, continuous, evidence = rear_result
    result = replace(row, rear_margin=rear, rear_gap=gap, analytic_rear_gap=analytic,
                     continuous_rear_gap=continuous, evidence_s=evidence if math.isfinite(evidence) else None)
    if continuous == -math.inf:
        return replace(result, reason="follower_unsettled")
    if ego.lane_verifier_version == "legacy" and not motion.rolling and (p.lat0 or p.lat1):
        earliest = motion.full_braking(ego).stop
        road = road and not ((p.lat0 and earliest < p.start0+p.duration0)
                             or (p.lat1 and earliest < p.start1+p.duration1))
    reason = ("road" if not road else "front" if row.front_margin <= lattice._ROUND_OFF_M
              else "benign_solid" if branch.benign_hit else "rear"
              if rear < -lattice._ROUND_OFF_M or gap <= lattice._ROUND_OFF_M else "verified")
    valid = reason == "verified"
    distance = max(1.e-12, p.v_anchor * p.T + p.a_anchor * p.anchor_end * (p.T - .5*p.anchor_end))
    progress = min(1., max(0., p.x(p.T) / distance))
    benign = 0. if branch.benign_hit else .5 * (branch.comfort + progress)
    hazard = 0.
    verified = None
    if valid:
        retained = min(1., max(0., motion.x(p.T) / distance))
        hazard = (.50 * min(1., row.front_margin/10.) + .20 * max(0., min(1., rear/8.))
                  + .15 * branch.comfort + .15 * retained)
        if branch.overlay:
            verified = replace(branch.overlay, continuation_mode=row.continuation_mode, handback_s=elapsed + end,
                               override_s=None if motion.rolling else elapsed + row.switch_s)
    status = Feasibility.FEASIBLE if valid else Feasibility.PHYSICALLY_INFEASIBLE
    return replace(result, status=status, reason=reason, mixed_utility=float(prior*hazard + (1.-prior)*benign),
                   overlay=verified)


def _decide(keep, rows, thresholds, revision_cost, eps_exec):
    complete = all(r.status != Feasibility.SEARCH_UNRESOLVED for r in (keep, *rows))
    j_keep = keep.mixed_utility if keep.status == Feasibility.FEASIBLE else None
    feasible = [r for r in rows if r.status == Feasibility.FEASIBLE and not r.preempted]

    def wait(delay):
        return max([j_keep or 0., *(r.mixed_utility for r in feasible if r.delay_s == delay)])

    j025, j050 = wait(.25), wait(.5)
    j_wait = max(j_keep or 0., j025, j050)
    best = min((r for r in feasible if r.delay_s == 0.), default=None,
               key=lambda r: (-r.mixed_utility, abs(r.target.lateral), r.target.delta_v, r.target.contract_id))
    j_rev = best.mixed_utility if best else 0.
    vop_keep, vop_050 = j_rev - (j_keep or 0.), j_rev - j050
    activate = (complete and best is not None and j_rev - j_wait > eps_exec + revision_cost + _TIE_EPS
                and vop_050 > thresholds.gamma_d + revision_cost + _TIE_EPS
                and vop_keep > (thresholds.gamma_b if j_keep is not None else 0.) + revision_cost + _TIE_EPS)
    return RevisionDecision(activate, complete, keep, best, rows, j_keep, j025, j050, j_wait, j_rev,
                            j_rev - j_wait, vop_keep, vop_050)


def evaluate_owned_revision_bank(scene, prep, elapsed_s, contracts, *, leaf_path, prior,
                                 thresholds=TriggerThresholds(), revision_cost=0., eps_exec=1.e-9,
                                 conditional_recovery=False, side_clear_fn=None,
                                 owned_continuation_mode=None, extra_front_obstacles=(),
                                 allow_yield_bank: bool = False, front_stop_decel: float | None = None,
                                 allow_v5_yield_escalation: bool = False):
    """Verify KEEP and standard requests before considering a braking/yield fallback."""
    if type(allow_yield_bank) is not bool:
        raise ValueError("allow_yield_bank must be boolean")
    if type(allow_v5_yield_escalation) is not bool:
        raise ValueError("allow_v5_yield_escalation must be boolean")
    if (not 0. <= prior <= 1. or not math.isfinite(revision_cost) or revision_cost < 0.
            or not math.isfinite(eps_exec) or eps_exec < 0. or prep.revision is not None):
        raise ValueError("invalid revision inputs")
    if owned_continuation_mode is None:
        owned_continuation_mode = prep.continuation_mode
    if owned_continuation_mode != prep.continuation_mode:
        raise ValueError("KEEP must retain the owned continuation")
    e = scene.ego
    br_front = lattice._front_brake(e, front_stop_decel)
    owned = combined_profile(scene, prep, elapsed_s)
    stop_deadline = owned_continuation_mode == "STOP" and prep.override_s is not None
    deadline = math.inf if prep.override_s is None else max(0., prep.override_s - elapsed_s)
    unresolved = Feasibility.SEARCH_UNRESOLVED
    infeasible = Feasibility.PHYSICALLY_INFEASIBLE
    # Preserve leaf order while grouping the expensive checks. Index
    # zero belongs exclusively to KEEP. A candidate may have two branches.
    rows = []
    branches = []
    lateral_profiles = {}

    def plan(p, target, delay, overlay):
        keep = target is None
        mode = owned_continuation_mode if keep else "STOP"
        extrema = combined_profile_extrema(p)
        if not extrema.ok(e) or (mode != "STOP" and p.v(p.T) <= 0.):
            rows.append(RevisionEvaluation(target, delay, infeasible, "dynamics", continuation_mode=mode))
            return
        # Different reductions often share both lateral quintics. Reuse
        # their exact polynomial roots for side, front and lane intervals.
        lateral = lateral_profiles.setdefault((p.T, p.start1, p.duration1, p.lat1), p)
        clear = _side_clear(lateral, e, prep.y0, side_clear_fn)
        if not clear:
            rows.append(RevisionEvaluation(target, delay, unresolved if clear is None else infeasible,
                                            "side_unobserved" if clear is None else "side", continuation_mode=mode))
            return
        reveal = _reveal(scene, p, conditional_recovery)
        if not math.isfinite(reveal):
            rows.append(RevisionEvaluation(target, delay, unresolved, "visibility_budget", continuation_mode=mode))
            return
        modes = [mode]
        if not keep and conditional_recovery and not stop_deadline and p.v(p.T) > 0.:
            modes.append("YIELD_RELEASE")
        index = len(rows)
        rows.append(None)
        sweeps = tuple(_front_windows(scene, prep, p, extra_front_obstacles, lateral=lateral))
        response = _causal_switch(scene, reveal)
        for mode in modes:
            switch = response if mode == "STOP" else math.inf
            motion = _Motion(p, switch, br_front if mode == "STOP" else e.max_decel)
            front, hit, end = _front(scene, motion, response, sweeps)
            row = RevisionEvaluation(target, delay, unresolved, "recovery_budget", reveal_time=reveal,
                                     switch_s=switch, continuation_mode=mode, handback_s=elapsed_s+end,
                                     front_margin=front)
            branches.append(_Branch(index, row, motion, lateral, end, hit,
                                    max(0., 1. - extrema.max_jerk/e.j_max), overlay))

    plan(owned, None, 0., None)
    # Until a delayed overlay starts, the line of sight is identical to
    # KEEP's. A reveal early enough to preempt the overlay is shared too.
    preempt = min(deadline, _reveal(scene, owned, conditional_recovery) + e.rho)

    def propose(target, *, yielding=False):
        extra = target.delta_v - prep.contract.delta_v
        if yielding:
            decel_cap = min(5.5, .9 * e.max_decel)
            jerk_time = math.sqrt(extra / math.sqrt(3.)) * 1.03
            decel_time = 1.875 * extra / decel_cap
            minimum = math.ceil(max(jerk_time, decel_time) * 20.) / 20.
        for delay in (0., .25, .5):
            start = delay + e.sigma
            horizon = owned.T
            if yielding:
                duration = max(owned.T - start, minimum)
                horizon = max(owned.T, start + duration)
                if duration <= 0. or horizon > 2.5 + 1.e-12 or elapsed_s + horizon > 3.5 + 1.e-12:
                    continue
            else:
                duration = target.duration_fraction * (owned.T - start)
                if duration <= 0.:
                    continue
            if delay and preempt <= delay + 1.e-12:
                rows.append(RevisionEvaluation(target, delay, unresolved, "preempted", preempted=True))
                continue
            overlay = RevisionOverlay(prep.start_ns + round((elapsed_s + start) * 1.e9), duration,
                                      extra, target.lateral - prep.contract.lateral, target.contract_id,
                                      leaf_path, horizon_s=elapsed_s + horizon if yielding else None)
            # All proposed overlays start in the future or at zero, so the
            # measured anchors and the owned curve are invariant across rows.
            profile = replace(owned, T=horizon, anchor_T=owned.T if yielding else None, command_anchor=prep.a0,
                              start1=start, duration1=duration, dv1=overlay.delta_v,
                              lat1=0. if prep.lateral_dropped else overlay.lateral)
            plan(profile, target, delay, overlay)

    def resolve():
        if not branches:
            return
        # Followers must clear the earliest stop, including its full-brake
        # evidence clock and replay horizon, even on a low-deceleration approach.
        rear_branches = []
        for b in branches:
            motion, end = b.motion, b.end
            if motion.brake != e.max_decel:
                motion = motion.full_braking(e)
                end = motion.stop
            rear_branches.append((motion, end, b.row.reveal_time))
        rears = _rear_checks(scene, prep, elapsed_s, rear_branches)
        roads = _lane_batch([b.motion.profile for b in branches], e, prep.y0, elapsed_s,
                            np.asarray([b.motion.switch for b in branches]), lateral=[b.lateral for b in branches])

        # Prefer STOP when both are verified. An unresolved branch always
        # takes precedence, even if the other branch is feasible.
        for branch, road, rear in zip(branches, roads, rears, strict=True):
            previous = rows[branch.index]
            result = _score_branch(branch, road, rear, prior, elapsed_s, e)
            if previous is None or previous.status == infeasible or result.status == unresolved:
                rows[branch.index] = result
        branches.clear()

    def decide():
        resolve()
        keep = rows[0]
        evaluations = tuple(replace(keep, target=row.target, delay_s=row.delay_s, reason="preempted", preempted=True)
                            if row.preempted else row for row in rows[1:])
        return _decide(keep, evaluations, thresholds, revision_cost, eps_exec)

    laterals = set()
    for target in contracts:
        if prep.lateral_dropped and target.lateral:
            continue
        if allow_yield_bank and is_yield_authority(
                prep.contract, target, allow_v5_yield_escalation=allow_v5_yield_escalation):
            laterals.add(target.lateral)
        if is_strengthening(prep.contract, target):
            propose(target)

    standard = decide()
    # Even a feasible immediate row that loses on cost or VoP blocks the
    # fallback. Delayed standard rows remain in the final wait comparison.
    if (not laterals or not standard.complete or standard.keep_eval.status == Feasibility.FEASIBLE
            or standard.best_eval is not None):
        return standard
    lats = sorted(laterals, key=lambda lat: (abs(lat), lat))
    if allow_v5_yield_escalation:
        levels = V5_YIELD_LEVELS
    else:
        levels = (4., 5., 5.5, 6., 6.5)
        if front_stop_decel is not None and front_stop_decel < 5.:
            levels += (7.5, 8.)
    for dv in levels:
        if dv > prep.contract.delta_v:
            for lat in lats:
                propose(lattice.PreventiveContract(f"dv{dv:g}/y{lat:g}/yield", dv, lat, 1.), yielding=True)
    return decide()
