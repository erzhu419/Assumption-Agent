"""Physical verification of superposed, ownership-preserving suffix revisions."""
from __future__ import annotations

import math
import struct
from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import islice

import numpy as np

from . import lattice
from .braking_profile import (
    BrakingProfile, authorized_profile_horizon, preventive_brake_capacity, stop_distance, stop_duration, stop_speed,
)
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
    revision_profile: BrakingProfile | None = None  # replaces the remaining longitudinal curve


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
    use_executable_profile: bool = False
    front_stop_decel: float | None = None
    max_decel: float = 6.
    j_max: float = 10.
    owned_profile: BrakingProfile | None = None
    revision_profile: BrakingProfile | None = None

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
        if type(self.use_executable_profile) is not bool:
            raise ValueError("use_executable_profile must be boolean")
        if not self.use_executable_profile and (self.owned_profile is not None or self.revision_profile is not None):
            raise ValueError("explicit brake profiles require executable verification")
        if self.use_executable_profile and self.front_stop_decel is not None:
            if self.owned_profile is None:
                anchor = self.a_anchor if self.command_anchor is None else self.command_anchor
                capacity = preventive_brake_capacity(self.front_stop_decel, anchor, self.max_decel)
                object.__setattr__(self, "owned_profile", BrakingProfile(
                    self.dv0, self.duration0, capacity, self.max_decel, self.j_max))
            if self.dv1 and self.revision_profile is None:
                object.__setattr__(self, "revision_profile", self._saturated_revision())
        active = self.revision_profile or self.owned_profile
        if active is not None and active.completion_duration > active.duration + 1.e-12:
            end = (self.start1 if self.revision_profile else self.start0) + active.completion_duration
            if end > self.T:
                # The longitudinal release may outlive the original reference.
                # Extending it must never grant extra feedforward acceleration.
                if self.anchor_T is None:
                    object.__setattr__(self, "anchor_T", self.T)
                object.__setattr__(self, "T", end)

    def _saturated_revision(self):
        """Test the superposition first. Splice once at the authorized overlay clock."""
        b = min(self.max_decel, self.front_stop_decel)
        # A negative anchor also consumes braking authority. Reserve enough
        # for both the measured suffix and the original command feedforward.
        anchor = min(0., self.a_anchor, self.command_anchor or 0.)
        capacity = b + anchor
        at = self.start1 - self.start0
        owned = self.owned_profile
        if self._overlay.peak_decel <= capacity + 1.e-12:
            if (owned.peak_decel + self._overlay.peak_decel <= capacity + 1.e-12
                    and owned.peak_jerk + self._overlay.peak_jerk <= self.j_max + 1.e-12):
                return None
            # Use a separate trial so its critical times cannot leak into
            # the cached roots of the eventual residual.
            # Include the splice even on a reanchored suffix.
            shift = max(0., -self.start1)
            trial = replace(self, front_stop_decel=None, T=self.T + shift, start0=self.start0 + shift,
                            start1=self.start1 + shift, anchor_T=None)
            if (max(trial._braking(t, "decel") for t in trial._accel_points) <= capacity + 1.e-12
                    and trial._longitudinal_jerk_peak <= self.j_max + 1.e-12):
                return None
        remaining = self.dv0 + self.dv1 - owned.drop(at)
        horizon = self.T - self.start1
        authorized = horizon if self.anchor_T is not None or horizon < self.duration1 else None
        if 0. < capacity and b < self.max_decel and self.dv0 + self.dv1 > 3.:
            # The revision must fit the remaining time on the owner's clock,
            # including any extra ramp time allowed for the unshed drop.
            authorized = authorized_profile_horizon(
                remaining, min(self.duration1, horizon), capacity, self.j_max,
                max_decel=self.max_decel, max_horizon=3.5 - at)
        residual = BrakingProfile.residual(remaining, self.duration1, capacity, self.j_max, owned.decel(at),
                                           authorized_horizon=authorized)
        # Cutting a negative feedforward adds to the release jerk for one
        # controller tick. Spend the remaining authorized time on a gentler
        # ramp only where the two changes coincide.
        cut = self.anchor_end - self.start1
        available = self.j_max + anchor / DT
        if b < self.max_decel and 0. < available < residual.peak_jerk and residual.jerk(cut) < 0.:
            # The tick check takes a second difference of three cumulative
            # drops (weights 1, -2, 1). Round the jerk budget inward.
            available -= 4. * math.ulp(self.dv0 + self.dv1) / DT**2
            try:
                return replace(residual, j_max=available)
            except ValueError:
                # A partial tick of overlap can still be admissible. The
                # exact centred and command-average checks remain decisive.
                pass
        return residual

    @cached_property
    def _overlay(self):
        return BrakingProfile(self.dv1, self.duration1)

    @cached_property
    def _splice(self):
        at = self.start1 - self.start0
        return self.owned_profile.drop(at), self.owned_profile.integrated_drop(at)

    def _braking(self, t, quantity):
        """Cumulative drop, its integral or derivatives on the original clock."""
        owned, residual = self.owned_profile, self.revision_profile
        z = t - self.start1
        if residual is None:
            before = getattr(owned, quantity)(t - self.start0)
            return before + getattr(self._overlay, quantity)(z) if self.dv1 else before
        if not isinstance(z, np.ndarray) and z < 0.:
            return getattr(owned, quantity)(t - self.start0)
        after = getattr(residual, quantity)(z)
        if quantity == "drop":
            after += self._splice[0]
        elif quantity == "integrated_drop":
            drop, integral = self._splice
            after += integral + drop * z
        if isinstance(z, np.ndarray) and np.any(z < 0.):
            return np.where(z < 0., getattr(owned, quantity)(t - self.start0), after)
        return after

    @cached_property
    def _initial_loss(self):
        return self._braking(0., "integrated_drop")

    @property
    def anchor_end(self):
        return self.T if self.anchor_T is None else self.anchor_T

    def x(self, t):
        h = np.minimum(t, self.anchor_end) if isinstance(t, np.ndarray) else min(t, self.anchor_end)
        if self.owned_profile is not None:
            loss = self._braking(t, "integrated_drop") - self._initial_loss
            return self.v_anchor*t + self.a_anchor*h*(t - .5*h) - loss
        return (self.v_anchor*t + self.a_anchor*h*(t - .5*h)
                - self.dv0*_integral(t, self.start0, self.duration0)
                - self.dv1*_integral(t, self.start1, self.duration1))

    def v(self, t):
        h = np.minimum(t, self.anchor_end) if isinstance(t, np.ndarray) else min(t, self.anchor_end)
        if self.owned_profile is not None:
            return self.v_anchor + self.a_anchor*h - self._braking(t, "drop")
        return (self.v_anchor + self.a_anchor*h
                - self.dv0*_q(_unit(t, self.start0, self.duration0))
                - self.dv1*_q(_unit(t, self.start1, self.duration1)))

    def y(self, t):
        return (self.y_anchor + self.lat0*_q(_unit(t, self.start0, self.duration0))
                + self.lat1*_q(_unit(t, self.start1, self.duration1)))

    def a_long(self, t):
        active = t <= self.T if self.anchor_T is None else t < self.anchor_T
        if self.owned_profile is not None:
            return self.a_anchor*active - self._braking(t, "decel")
        return (self.a_anchor*active
                - self.dv0*_slope(_unit(t, self.start0, self.duration0))/self.duration0
                - self.dv1*_slope(_unit(t, self.start1, self.duration1))/self.duration1)

    def y_dot(self, t):
        return (self.lat0*_slope(_unit(t, self.start0, self.duration0))/self.duration0
                + self.lat1*_slope(_unit(t, self.start1, self.duration1))/self.duration1)

    def j_long(self, t):
        if self.owned_profile is not None:
            return -self._braking(t, "jerk")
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
        if self.owned_profile is not None:
            points.update(self.start0 + t for t in self.owned_profile.knots()
                          if self.revision_profile is None or self.start0 + t <= self.start1)
        if self.revision_profile is not None:
            points.update(self.start1 + t for t in self.revision_profile.knots())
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
        if self.owned_profile is not None:
            # Trapezoid jerk is constant between knots. Only an active
            # quintic contributes roots to the derivative of the jerk.
            return self._cubic_extrema(-self.dv0 if self.owned_profile.mode == "quintic" else 0.,
                                       -self.dv1 if self.revision_profile is None else 0.)[0]
        return self._cubic_extrema(-self.dv0, -self.dv1)[0]

    @cached_property
    def _piecewise_extrema(self):
        """Take both one-sided jerk limits at ramp boundaries before finding zeros."""
        peak, points = 0., set(self.knots)
        for a, b in zip(self._jerk_points, self._jerk_points[1:]):
            mid = .5 * (a + b)
            if self.revision_profile is not None and a >= self.start1:
                # After the splice only the residual ramp or hold remains.
                peak = max(peak, abs(self.revision_profile.jerk(mid - self.start1)))
                continue
            if self.owned_profile.mode == "quintic":
                if self.revision_profile is None:
                    jerk = self.j_long
                else:
                    # The right endpoint may be the start of a new ramp.
                    def jerk(t):
                        return -self.owned_profile.jerk(t - self.start0)
            else:
                fixed = -self.owned_profile.jerk(mid - self.start0)
                if not self.dv1 or self.revision_profile is not None:
                    peak = max(peak, abs(fixed))
                    continue
                def jerk(t, fixed=fixed):
                    return fixed - self._overlay.jerk(t - self.start1)
            peak = max(peak, abs(jerk(a)), abs(jerk(b)))
            points.update(_zeros(jerk, (a, b)))
        return peak, points

    @property
    def _longitudinal_jerk_peak(self):
        if self.owned_profile is not None:
            return self._piecewise_extrema[0]
        return max(abs(self.j_long(t)) for t in self._jerk_points)

    @cached_property
    def _accel_points(self):
        if self.owned_profile is not None:
            points = set(self._piecewise_extrema[1])
        else:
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
    def _longitudinal_limits(self):
        return _longitudinal_limits(self)

    @cached_property
    def _lateral_limits(self):
        times, jerk = self._lat_extrema
        return max(abs(self.a_lat(t)) for t in times), jerk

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

    @cached_property
    def lateral_span(self):
        return _range_over(self.y, self.lateral_knots, 0., self.T)

    @cached_property
    def lateral_rates(self):
        return _range_over(self.y_dot, self._rate_points, 0., self.T)

    def y_range(self, a, b):
        if a == 0. and b == self.T:
            return self.lateral_span
        return _range_over(self.y, self.lateral_knots, a, b)

    def y_dot_range(self, a, b):
        if a == 0. and b == self.T:
            return self.lateral_rates
        return _range_over(self.y_dot, self._rate_points, a, b)

    def v_range(self, a, b):
        return _range_over(self.v, self._v_points, a, b)


def combined_profile(scene, prep, elapsed_s, revision=None, *, start1=None,
                     use_executable_profile: bool = False, front_stop_decel: float | None = None) -> CombinedProfile:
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
    shift = lat0*_q(u0) + lat1*_q(u1)
    envelope = getattr(prep, "execution_envelope", None)
    residual = revision.revision_profile if revision is not None else None
    if envelope is not None or residual is not None or (use_executable_profile and front_stop_decel is not None):
        # Replaying a committed suffix never re-synthesizes its reference
        # from a new gear or acceleration measurement. A fresh proposal may
        # still request a weaker STOP bound for the unchanged owned curve.
        gain = front_stop_decel if use_executable_profile else None
        owned = envelope.owned_profile if envelope is not None else None
        if envelope is not None and revision is not None and revision is prep.revision:
            residual = envelope.revision_profile or residual
            gain = None
        if owned is None:
            capacity = preventive_brake_capacity(gain, prep.a0, e.max_decel)
            owned = BrakingProfile(q.delta_v, duration0, capacity, e.max_decel, e.j_max)
        profile = CombinedProfile(
            remaining, e.v0, prep.a0, e.y0 - shift, -elapsed_s, duration0, q.delta_v, lat0,
            start1, duration1, dv1, lat1, anchor_T, command_anchor=prep.a0 if revision is not None else None,
            use_executable_profile=True, front_stop_decel=gain, max_decel=e.max_decel, j_max=e.j_max,
            owned_profile=owned, revision_profile=residual)
        accel = min(prep.a0, e.a0 + profile._braking(0., "decel")) if base_rem else 0.
        return replace(profile, v_anchor=e.v0 + profile._braking(0., "drop"), a_anchor=accel)
    drop = q.delta_v*_q(u0) + dv1*_q(u1)
    rate = q.delta_v*_slope(u0)/duration0 + dv1*_slope(u1)/duration1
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

    def ok(self, ego, *, brake_limit=None):
        limit = ego.max_decel if brake_limit is None else min(ego.max_decel, brake_limit)
        return (self.min_v >= -1.e-12 and self.min_a_long >= -limit - 1.e-12
                and self.max_a_long <= ego.max_accel + 1.e-12
                and self.max_abs_a_lat <= 3.5 + 1.e-12 and self.max_jerk <= ego.j_max + 1.e-12)


def _longitudinal_limits(p):
    """Polynomial extrema and 20 Hz jerk through the owned anchor cutoff."""
    accelerations = tuple(map(p.a_long, p._accel_points))
    max_j_long = p._longitudinal_jerk_peak
    cut = p.anchor_end
    if 0. < cut <= p.T and (p.anchor_T is not None or p.command_anchor is not None):
        # STOP and handback can outlast even a terminal cutoff. Keep the
        # centred bound and also check the two actual tick averages used by
        # _Preparation.command. A completed quintic contributes zero.
        def tick_accel(a, b):
            if p.owned_profile is not None:
                return -(p._braking(b, "drop") - p._braking(a, "drop")) / DT
            return -sum(dv * (_q(_unit(b, start, duration)) - _q(_unit(a, start, duration))) / DT
                        for dv, start, duration in ((p.dv0, p.start0, p.duration0),
                                                    (p.dv1, p.start1, p.duration1)))

        before = tick_accel(cut - DT, cut)
        after = tick_accel(cut, cut + DT)
        centered = p.a_long(max(0., cut - .5 * DT)) - p.a_long(cut + .5 * DT)
        max_j_long = max(max_j_long, abs(centered) / DT)
        for anchor in (p.a_anchor, p.command_anchor):
            if anchor is not None:
                max_j_long = max(max_j_long, abs(anchor) / DT, abs(anchor + before - after) / DT)
    return min(map(p.v, p._v_points)), min(accelerations), max(accelerations), max_j_long


def combined_profile_extrema(profile: CombinedProfile, *, lateral=None) -> ProfileExtrema:
    """Combine the independent longitudinal and lateral certificates."""
    v, low, high, jerk = profile._longitudinal_limits
    accel_lat, jerk_lat = (lateral or profile)._lateral_limits
    return ProfileExtrema(v, low, high, accel_lat, jerk, jerk_lat)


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
        t = t[lattice._clear_sightlines(scene, p.x(t), p.y(t), t)]
        if len(t):
            return float(lattice._usable_tick(t[0]) if conditional else t[0])
    return math.inf


def _sample_curves(curves, t, value):
    """Sample each shared curve just once, retaining the original row order."""
    unique = {id(p): p for p in curves}
    samples = {key: value(p, t) for key, p in unique.items()}
    return np.asarray([samples[id(p)] for p in curves])


def _bank_reveals(scene, plans, conditional):
    def visible(indices, t):
        x = _sample_curves([plans[i].longitudinal for i in indices], t, CombinedProfile.x)
        y = _sample_curves([plans[i].lateral for i in indices], t, CombinedProfile.y)
        return lattice._clear_sightlines(scene, x, y, t)

    times = lattice._visibility_times(scene, len(plans), visible)
    return (lattice._usable_tick(times) if conditional else times).tolist()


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


def front_box_bounds(ego, profile=None, *, lateral=None, minimum_speed=None):
    """Use measured residual heading and extrema of the remaining owned suffix."""
    if (ego.lane_verifier_version != "actual_v1" or not ego.lane_geometry_valid
            or profile is None or not (profile.lat0 or profile.lat1)):
        return lattice._projected_box_faces(ego)
    lateral = lateral or profile
    residual = ego.psi0 - math.atan2(lateral.y_dot(0.), max(1., ego.v0))
    low, high = lateral.y_dot_range(0., profile.T)
    speed = max(1., profile.v_range(0., profile.T)[0] if minimum_speed is None else minimum_speed)
    return lattice._projected_box_faces(ego, residual=residual, low=low, high=high, speed=speed)


def _window_faces(p, o, bounds, initial_y):
    lag = initial_y - p.y_anchor if p.lat0 or p.lat1 else 0.
    low = o.y_lo - bounds[3] - max(0., lag) - lattice._ROUND_OFF_M
    high = o.y_hi - bounds[2] - min(0., lag) + lattice._ROUND_OFF_M
    return low, high


def _windows(p, o, bounds, initial_y):
    low, high = _window_faces(p, o, bounds, initial_y)
    if not o.v_y:
        if not p.lat0 and not p.lat1:
            return [(o.t_onset, o.t_clear)] if low <= p.y_anchor <= high else []
        # The constant tail adds no new lateral positions.
        left, right = p.lateral_span
        if left > high or right < low:
            return []
    connected = []
    for a, b in _overlaps(p, o, low, high, 0.):
        if connected and a <= connected[-1][1]:
            connected[-1] = (connected[-1][0], max(connected[-1][1], b))
        else:
            connected.append((a, b))
    return connected


def _crossing_batch(curves, sweeps, initial_y):
    """Closed crossing windows for distinct (lateral curve, projected faces) pairs.

    Only invert a relative path whose derivative is bounded away from zero.
    Include the stationary tail in that bound. Tangencies and reversals need
    the general solver, which retains every connected overlap component.
    """
    result = [[()] * len(sweeps) for _ in curves]
    jobs = []
    for i, (p, bounds) in enumerate(curves):
        low, high = p.y_dot_range(0., p.T)
        for j, o in enumerate(sweeps):
            rate = max(o.v_y - max(high, 0.), min(low, 0.) - o.v_y)
            if rate <= 0.:
                result[i][j] = _windows(p, o, bounds, initial_y)
            else:
                jobs.append((i, j, o.t_onset, o.t_clear, o.v_y, rate, *_window_faces(p, o, bounds, initial_y)))
    if not jobs:
        return result
    rows, _, onset, end, vy, rate, lo, hi = np.asarray(jobs).T
    # Owned clock and measured lateral anchor are invariant across the bank.
    first = curves[0][0]
    clocks = np.array([(p.start1, p.duration1, p.lat1, p.T) for p, _ in curves])
    start, duration, shift, horizon = clocks[rows.astype(int)].T
    faces = np.array([lo, hi])
    roots = onset + (first.y_anchor - faces) / vy
    for _ in range(6):
        # The derivative bound holds on the measured suffix. Extend it
        # constantly in both directions so an iterate before t=0 cannot
        # converge to a crossing on the already consumed part of a shift.
        t = np.clip(roots, 0., horizon)
        u = _unit(t, start, duration)
        y = first.y_anchor + shift * _q(u)
        slope = shift * _slope(u) / duration
        if first.lat0:
            u0 = _unit(t, first.start0, first.duration0)
            y += first.lat0 * _q(u0)
            slope += first.lat0 * _slope(u0) / first.duration0
        slope[t != roots] = 0.
        roots -= (y - faces - vy * (roots - onset)) / (slope - vy)
    # Residual / minimum relative speed encloses the exact root even if
    # Newton has not converged. Round outwards before clipping to visibility.
    t = np.clip(roots, 0., horizon)
    residual = first.y_anchor + shift * _q(_unit(t, start, duration)) - faces - vy * (roots - onset)
    if first.lat0:
        residual += first.lat0 * _q(_unit(t, first.start0, first.duration0))
    error = (abs(residual) + 1.e-13) / rate
    # On a slow crossing Newton can oscillate between the two constant
    # tails. Refine only those loose brackets, still in one NumPy batch.
    face, k = np.nonzero(error > 1.e-10)
    if len(k):
        lower = (roots - error)[face, k]
        upper = (roots + error)[face, k]
        for _ in range(48):
            mid = .5 * (lower + upper)
            t = np.clip(mid, 0., horizon[k])
            y = first.y_anchor + shift[k] * _q(_unit(t, start[k], duration[k]))
            if first.lat0:
                y += first.lat0 * _q(_unit(t, first.start0, first.duration0))
            delta = y - faces[face, k] - vy[k] * (mid - onset[k])
            before = (delta < 0.) == (vy[k] < 0.)
            lower, upper = np.where(before, mid, lower), np.where(before, upper, mid)
        roots[face, k] = .5 * (lower + upper)
        error[face, k] = .5 * (upper - lower) + 1.e-13 / rate[k]
    left = np.maximum(onset, (roots - error).min(axis=0))
    right = np.minimum(end, (roots + error).max(axis=0))
    for (i, j, *_), a, b in zip(jobs, left.tolist(), right.tolist(), strict=True):
        if a <= b:
            result[i][j] = ((a, b),)
    return result


def revised_monitor_windows(ego, prep, elapsed_s, obstacle, horizon=2.5, *, profile=None, bounds=None):
    """Monitor boxes are in the current ego frame, including measured tracking error."""
    p = profile or combined_profile(lattice.SceneGeometry(ego, obstacle, T=horizon), prep, elapsed_s)
    return _windows(p, replace(obstacle, y_lo=obstacle.y_lo + ego.y0, y_hi=obstacle.y_hi + ego.y0),
                    bounds or front_box_bounds(ego, p), prep.y0)


@dataclass(frozen=True)
class _Motion:
    profile: CombinedProfile
    switch: float
    brake: float
    low_speed_brake_threshold_mps: float = 0.
    max_decel: float | None = None

    @property
    def rolling(self):
        return self.switch == math.inf

    @cached_property
    def _switch_speed(self):
        return max(0., self.profile.v(self.switch))

    @cached_property
    def _switch_position(self):
        return self.profile.x(self.switch)

    @cached_property
    def _stop_args(self):
        # A residual can have a lower deceleration cap than the ego's
        # emergency brake. Only the latter bounds the low-speed STOP tail.
        limit = self.profile.max_decel if self.max_decel is None else self.max_decel
        return self._switch_speed, self.brake, limit, self.low_speed_brake_threshold_mps

    @property
    def stop(self):
        if self.low_speed_brake_threshold_mps > 0.:
            return self.switch + stop_duration(*self._stop_args)
        return self.switch + self._switch_speed / self.brake

    def full_braking(self, ego):
        """Shortest travel and earliest stop for this same switch clock."""
        return self if self.brake == ego.max_decel else replace(
            self, brake=ego.max_decel, low_speed_brake_threshold_mps=0.)

    def x(self, t):
        p = self.profile
        if self.rolling:
            if np.isscalar(t) and math.isinf(t):
                return math.inf if p.v(p.T) > 0. else p.x(p.T)
            return p.x(t)
        r = self.switch
        if self.low_speed_brake_threshold_mps > 0.:
            if isinstance(t, np.ndarray):
                start = p.x(np.minimum(t, r))
            elif t < r:
                return p.x(t)
            else:
                start = self._switch_position
            return start + stop_distance(*self._stop_args, elapsed=t - r)
        v = self._switch_speed
        if not isinstance(t, np.ndarray):
            u = max(0., min(t - r, v / self.brake))
            start = p.x(t) if t < r else self._switch_position
            return start + u * (v - .5 * self.brake * u)
        u = np.clip(t - r, 0., v / self.brake)
        return p.x(np.minimum(t, r)) + u * (v - .5 * self.brake * u)

    def v(self, t):
        if self.rolling:
            return self.profile.v(t)
        if self.low_speed_brake_threshold_mps > 0.:
            if not isinstance(t, np.ndarray):
                return (max(0., self.profile.v(t)) if t < self.switch
                        else stop_speed(*self._stop_args, elapsed=t - self.switch))
            return np.where(t < self.switch, np.maximum(0., self.profile.v(np.minimum(t, self.switch))),
                            stop_speed(*self._stop_args, elapsed=t - self.switch))
        return np.maximum(0., self.profile.v(np.minimum(t, self.switch))
                          - self.brake * np.maximum(t - self.switch, 0.))


def _front_windows(scene, prep, p, extra_front_obstacles, *, lateral=None, extras_only=False,
                   hidden_sweeps=(), bounds=None, arrivals=None):
    """Keep the virtual crossings before every live track and parked solid."""
    bounds = bounds or front_box_bounds(scene.ego, p, lateral=lateral)
    if extras_only:
        boxes = extra_front_obstacles
    else:
        primary = () if hidden_sweeps and scene.occluder is not None else (scene.obstacle,)
        boxes = (*hidden_sweeps, *primary, *extra_front_obstacles, *scene.solids)
    for index, box in enumerate(boxes):
        hazard = isinstance(box, lattice.CorridorObstacle)
        hidden = not extras_only and index < len(hidden_sweeps)
        o = box if hazard else lattice.CorridorObstacle(box.s_lo, box.s_hi, box.y_lo, box.y_hi)
        if hidden and arrivals is not None:
            windows = arrivals[index]
        elif hidden and o.v_y and not (p.lat0 or p.lat1):
            # A straight suffix has a closed-form lateral entry and exit.
            a, b = sorted((o.t_onset + (p.y_anchor + bounds[2] - o.y_hi - lattice._ROUND_OFF_M) / o.v_y,
                           o.t_onset + (p.y_anchor + bounds[3] - o.y_lo + lattice._ROUND_OFF_M) / o.v_y))
            a, b = max(a, o.t_onset), min(b, o.t_clear)
            windows = ((a, b),) if a <= b else ()
        else:
            windows = _windows(lateral or p, o, bounds, prep.y0)
        yield o, hazard, o.s_lo - bounds[1], o.s_hi - bounds[0], windows, hidden


def _front(scene, motion, response, sweeps, *, allow_hidden_rolling=True):
    """Sweep the hazard and benign twins separately. Only STOP can cancel the shift."""
    p, e = motion.profile, scene.ego
    # Passing must clear the far face even under full braking. Yielding
    # must clear the near face through the longest possible stopping path.
    passing = None
    front, benign_hit = math.inf, False
    last_conflict = max(p.T, response)
    interrupted = (e.lane_verifier_version == "actual_v1" and
                   any(lat and motion.switch < start + duration for lat, start, duration in
                       ((p.lat0, p.start0, p.duration0), (p.lat1, p.start1, p.duration1))))
    for o, hazard, near, far, windows, hidden in sweeps:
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
            clearance = near - end_x
            if not hidden or (allow_hidden_rolling and p.a_anchor <= 0.):
                # Hidden STOP-only windows never use a pass-before trajectory.
                if passing is None:
                    passing = motion.full_braking(e)
                clearance = max(clearance, passing.x(a) - far)
            if hazard and o.v_x > 0. and b > p.T and end_x >= near:
                clearance = -math.inf
            front = min(front, clearance)
    end = float(lattice._usable_tick(last_conflict)) + lattice._FOLLOWER_DT if motion.rolling else motion.stop
    if not motion.rolling and p.owned_profile is not None:
        active = p.revision_profile or p.owned_profile
        if active.completion_duration > active.duration + 1.e-12:
            end = max(end, (p.start1 if p.revision_profile else p.start0) + active.completion_duration)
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
        if p.owned_profile is not None:
            curve = (curve, p.owned_profile, p.revision_profile, p.v_anchor, p.a_anchor, motion.brake)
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
    # Lateral variants share a longitudinal curve and conversely. Evaluate
    # off-grid extrema once per distinct curve on this group's time grid.
    extrema = {}
    for i, p in enumerate(profiles):
        points = extrema.get(id(p))
        if points is None:
            points = extrema[id(p)] = []
            for s in critical(p):
                if 0. < s < p.T:
                    j = bisect_left(t, s) - 1
                    if s != t[j+1]:
                        points.append((j, value(p, s)))
        for j, v in points:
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
    lag = np.array([initial_y - p.y_anchor if p.lat0 or p.lat1 else 0. for p in lateral])[:, None]
    if e.lane_verifier_version == "legacy":
        low, high = np.asarray([p.y_range(0., p.T) for p in lateral]).T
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
        (p.start1, p.duration1, p.dv1, lat.lat1) for p, lat in zip(profiles, lateral, strict=True)]).T[:, :, None]
    u0, u1 = _unit(t, first.start0, first.duration0), _unit(t, starts, durations)
    q0, q1 = _q(u0), _q(u1)
    y = first.y_anchor + first.lat0*q0 + lat*q1
    rate = first.lat0*_slope(u0)/first.duration0 + lat*_slope(u1)/durations
    anchor_end = np.asarray([p.anchor_end for p in profiles])[:, None]
    if any(p.owned_profile is not None for p in profiles):
        speed = _sample_curves(profiles, t, CombinedProfile.v)
    else:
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
                  front_stop_decel: float | None = None, use_executable_profile: bool = False,
                  hidden_sweeps=(), allow_hidden_rolling=True, low_speed_brake_threshold_mps: float = 0.):
    p = combined_profile(scene, prep, elapsed_s, use_executable_profile=use_executable_profile,
                         front_stop_decel=front_stop_decel)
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
    threshold = low_speed_brake_threshold_mps if br_front < scene.ego.max_decel else 0.
    motion = _Motion(p, switch, br_front, threshold, scene.ego.max_decel)
    sweeps = _front_windows(scene, prep, p, extra_front_obstacles, extras_only=extras_only,
                            hidden_sweeps=hidden_sweeps)
    if switch < response:
        # Only the virtual crossings inherit the admitted STOP. Parked
        # boxes and visible tracks retain the full causal response.
        front, hit, end = _front(scene, motion, response, islice(sweeps, len(hidden_sweeps) or 1),
                                 allow_hidden_rolling=allow_hidden_rolling)
        visible, solid_hit, _ = _front(scene, replace(motion, switch=response), response, sweeps)
        return motion, reveal, (min(front, visible), hit or solid_hit, end)
    return motion, reveal, _front(scene, motion, response, sweeps, allow_hidden_rolling=allow_hidden_rolling)


def revised_front_contact(scene, prep, elapsed_s, *, conditional_recovery=False, extra_front_obstacles=(),
                          extras_only=False, front_stop_decel: float | None = None,
                          use_executable_profile: bool = False, hidden_sweeps=(), allow_hidden_rolling=True,
                          low_speed_brake_threshold_mps: float = 0.):
    result = _owned_motion(scene, prep, elapsed_s, conditional_recovery, extra_front_obstacles,
                           extras_only=extras_only, front_stop_decel=front_stop_decel,
                           use_executable_profile=use_executable_profile, hidden_sweeps=hidden_sweeps,
                           allow_hidden_rolling=allow_hidden_rolling,
                           low_speed_brake_threshold_mps=low_speed_brake_threshold_mps)
    if result is None:
        return None
    _, _, (margin, benign_hit, _) = result
    return margin <= lattice._ROUND_OFF_M or benign_hit


def revised_rear_gap(scene, prep, elapsed_s, *, conditional_recovery=False, with_margin=False,
                     extra_front_obstacles=(), front_stop_decel: float | None = None,
                     use_executable_profile: bool = False, hidden_sweeps=(), allow_hidden_rolling=True):
    """Return the worst gap and optional margin across applicable stop clocks."""
    result = _owned_motion(scene, prep, elapsed_s, conditional_recovery, extra_front_obstacles,
                           front_stop_decel=front_stop_decel, use_executable_profile=use_executable_profile,
                           hidden_sweeps=hidden_sweeps, allow_hidden_rolling=allow_hidden_rolling)
    gap = margin = -math.inf
    if result is not None:
        motion, reveal, (_, _, end) = result
        if motion.brake != scene.ego.max_decel:
            motion = motion.full_braking(scene.ego)
            end = motion.stop
        rear, = _rear_checks(scene, prep, elapsed_s, [(motion, end, reveal)])
        if rear is not None and rear[3] != -math.inf:
            gap, margin = rear[:2]
    return (gap, margin) if with_margin else gap


def _lane_ego(ego, prep, front_stop_decel, use_executable_profile):
    """Bound drift through the longest stop, leaving the rear's full brake intact."""
    envelope = getattr(prep, "execution_envelope", None)
    if envelope is None and not use_executable_profile:
        return ego
    brake = lattice._front_brake(ego, front_stop_decel)
    if envelope is not None:
        brake = min(brake, envelope.available_brake_mps2)
    return replace(ego, max_decel=brake) if brake < ego.max_decel else ego


def revised_lane_ok(scene, prep, elapsed_s, *, conditional_recovery=False, side_clear_fn=None,
                    front_stop_decel: float | None = None, use_executable_profile: bool = False):
    p = combined_profile(scene, prep, elapsed_s, use_executable_profile=use_executable_profile,
                         front_stop_decel=front_stop_decel)
    lane_ego = _lane_ego(scene.ego, prep, front_stop_decel, use_executable_profile)
    switch = hidden = math.inf
    if prep.continuation_mode == "STOP":
        switch = _causal_switch(scene, _reveal(scene, p, conditional_recovery))
        if not math.isfinite(switch):
            return False
        hidden = _hidden_switch(scene, prep, elapsed_s, switch)
    return bool(_side_clear(p, scene.ego, prep.y0, side_clear_fn)
                and _lane_ok(p, lane_ego, prep.y0, elapsed_s, hidden)
                and (hidden == switch or _lane_ok(p, lane_ego, prep.y0, elapsed_s, switch)))


@dataclass(frozen=True, slots=True)
class _Plan:
    index: int
    target: lattice.PreventiveContract | None
    delay: float
    overlay: RevisionOverlay | None
    profile: CombinedProfile
    longitudinal: CombinedProfile
    lateral: CombinedProfile
    bounds: tuple | None
    modes: list
    comfort: float

    @property
    def window_key(self):
        return id(self.lateral), self.bounds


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


def _decide(keep, rows, thresholds, revision_cost, eps_exec, *, use_executable_profile=False):
    complete = all(r.status != Feasibility.SEARCH_UNRESOLVED for r in (keep, *rows))
    j_keep = keep.mixed_utility if keep.status == Feasibility.FEASIBLE else None
    feasible = [r for r in rows if r.status == Feasibility.FEASIBLE and not r.preempted]
    immediate = [r for r in feasible if r.delay_s == 0.]

    def rank(r):
        return -r.mixed_utility, abs(r.target.lateral), r.target.delta_v, r.target.contract_id

    def wait(delay, limit=math.inf):
        return max([j_keep or 0., *(r.mixed_utility for r in feasible
                                    if r.delay_s == delay and r.target.delta_v <= limit)])

    def compare(best, j025, j050):
        j_wait = max(j_keep or 0., j025, j050)
        j_rev = best.mixed_utility if best else 0.
        vop_keep, vop_050 = j_rev - (j_keep or 0.), j_rev - j050
        activate = (complete and best is not None and j_rev - j_wait > eps_exec + revision_cost + _TIE_EPS
                    and vop_050 > thresholds.gamma_d + revision_cost + _TIE_EPS
                    and vop_keep > (thresholds.gamma_b if j_keep is not None else 0.) + revision_cost + _TIE_EPS)
        return RevisionDecision(activate, complete, keep, best, rows, j_keep, j025, j050, j_wait, j_rev,
                                j_rev - j_wait, vop_keep, vop_050)

    if not use_executable_profile or not immediate or any(r.target.delta_v <= 3. for r in immediate):
        return compare(min(immediate, default=None, key=rank), wait(.25), wait(.5))

    # Prefer the smallest verified yield. Waiting for a larger speed loss
    # cannot veto it just because that loss buys more front margin.
    immediate.sort(key=lambda r: (r.target.delta_v, rank(r)))
    drop = immediate[0].target.delta_v
    least = compare(immediate[0], wait(.25, drop), wait(.5, drop))
    if least.activate or j_keep is not None or not complete:
        return least
    # A same-burden wait can still defeat the minimum yield's VoP test.
    # With unsafe KEEP preserve the least escalation that already cleared
    # every gate against the full wait bank before authority can expire.
    j025, j050 = wait(.25), wait(.5)
    for row in immediate:
        if row.target.delta_v > drop:
            drop = row.target.delta_v  # first row has the highest utility at this drop
            candidate = compare(row, j025, j050)
            if candidate.activate:
                return candidate
    return least


def evaluate_owned_revision_bank(scene, prep, elapsed_s, contracts, *, leaf_path, prior,
                                 thresholds=TriggerThresholds(), revision_cost=0., eps_exec=1.e-9,
                                 conditional_recovery=False, side_clear_fn=None,
                                 owned_continuation_mode=None, extra_front_obstacles=(),
                                 allow_yield_bank: bool = False, front_stop_decel: float | None = None,
                                 allow_v5_yield_escalation: bool = False, use_executable_profile: bool = False,
                                 hidden_sweeps=(), allow_hidden_rolling=True, max_hidden_wait_s=math.inf,
                                 low_speed_brake_threshold_mps: float = 0.):
    """Verify KEEP and standard requests before considering a braking/yield fallback."""
    if type(allow_yield_bank) is not bool:
        raise ValueError("allow_yield_bank must be boolean")
    if type(allow_v5_yield_escalation) is not bool:
        raise ValueError("allow_v5_yield_escalation must be boolean")
    if type(use_executable_profile) is not bool:
        raise ValueError("use_executable_profile must be boolean")
    if (not 0. <= prior <= 1. or not math.isfinite(revision_cost) or revision_cost < 0.
            or not math.isfinite(eps_exec) or eps_exec < 0. or prep.revision is not None):
        raise ValueError("invalid revision inputs")
    if owned_continuation_mode is None:
        owned_continuation_mode = prep.continuation_mode
    if owned_continuation_mode != prep.continuation_mode:
        raise ValueError("KEEP must retain the owned continuation")
    e = scene.ego
    br_front = lattice._front_brake(e, front_stop_decel)
    lane_ego = _lane_ego(e, prep, front_stop_decel, use_executable_profile)
    try:
        owned = combined_profile(scene, prep, elapsed_s, use_executable_profile=use_executable_profile,
                                 front_stop_decel=front_stop_decel)
    except ValueError:
        if (not use_executable_profile or front_stop_decel is None
                or not 0. <= elapsed_s < math.inf):
            raise
        # An unexecutable owner (for example a saturated ramp longer
        # than its admitted clock) cannot be a prefix of a revision.
        keep = RevisionEvaluation(None, 0., Feasibility.PHYSICALLY_INFEASIBLE, "dynamics",
                                  continuation_mode=owned_continuation_mode)
        return _decide(keep, (), thresholds, revision_cost, eps_exec, use_executable_profile=use_executable_profile)
    stop_deadline = owned_continuation_mode == "STOP" and prep.override_s is not None
    deadline = math.inf if prep.override_s is None else max(0., prep.override_s - elapsed_s)
    unresolved = Feasibility.SEARCH_UNRESOLVED
    infeasible = Feasibility.PHYSICALLY_INFEASIBLE
    # Preserve leaf order while grouping the expensive checks. Index
    # zero belongs exclusively to KEEP. A candidate may have two branches.
    rows = []
    branches = []
    lateral_profiles = {}
    longitudinal_profiles = {}
    splices = {}
    pending = []
    window_cache = {}

    def longitudinal(p):
        if not hidden_sweeps:
            return p
        # All anchors and the initial grant are fixed in this bank. Only
        # timing, requested drop and the residual splice affect speed roots.
        key = (p.T, p.anchor_T, p.command_anchor, p.start1, p.duration1, p.dv1, p.revision_profile)
        return longitudinal_profiles.setdefault(key, p)

    def plan(p, target, delay, overlay):
        keep = target is None
        mode = owned_continuation_mode if keep else "STOP"
        lateral_key = (p.T, p.start1, p.duration1, p.lat1)
        if not hidden_sweeps:
            lateral_key += (p.revision_profile,)
        lateral = lateral_profiles.setdefault(lateral_key, p)
        extrema = combined_profile_extrema(longitudinal(p), lateral=lateral if hidden_sweeps else p)
        if (not extrema.ok(e, brake_limit=br_front if use_executable_profile else None)
                or (mode != "STOP" and p.v(p.T) <= 0.)):
            rows.append(RevisionEvaluation(target, delay, infeasible, "dynamics", continuation_mode=mode))
            return
        # Different reductions often share both lateral quintics. Reuse
        # their exact polynomial roots for side, front and lane intervals.
        clear = _side_clear(lateral, e, prep.y0, side_clear_fn)
        if not clear:
            rows.append(RevisionEvaluation(target, delay, unresolved if clear is None else infeasible,
                                            "side_unobserved" if clear is None else "side", continuation_mode=mode))
            return
        modes = [mode]
        if (not keep and conditional_recovery and not stop_deadline
                and (not hidden_sweeps or (allow_hidden_rolling and p.a_anchor <= 0.)) and p.v(p.T) > 0.):
            modes.append("YIELD_RELEASE")
        index = len(rows)
        rows.append(None)
        bounds = front_box_bounds(e, p, lateral=lateral, minimum_speed=extrema.min_v) if hidden_sweeps else None
        pending.append(_Plan(index, target, delay, overlay, p, longitudinal(p), lateral, bounds, modes,
                             max(0., 1. - extrema.max_jerk/e.j_max)))

    def check_front(item, reveal):
        p, lateral = item.profile, item.lateral
        if not math.isfinite(reveal):
            rows[item.index] = RevisionEvaluation(item.target, item.delay, unresolved, "visibility_budget",
                                                  continuation_mode=item.modes[0])
            return
        if item.bounds is None:
            sweeps = tuple(_front_windows(scene, prep, p, extra_front_obstacles, lateral=lateral))
        else:
            sweeps = window_cache[item.window_key]
        response = _causal_switch(scene, reveal)
        for mode in item.modes:
            switch = response if mode == "STOP" else math.inf
            brake = br_front if mode == "STOP" else e.max_decel
            threshold = low_speed_brake_threshold_mps if brake < e.max_decel else 0.
            motion = _Motion(p, switch, brake, threshold, e.max_decel)
            front, hit, end = _front(scene, motion, response, sweeps, allow_hidden_rolling=allow_hidden_rolling)
            row = RevisionEvaluation(item.target, item.delay, unresolved, "recovery_budget", reveal_time=reveal,
                                     switch_s=switch, continuation_mode=mode, handback_s=elapsed_s+end,
                                     front_margin=front)
            branches.append(_Branch(item.index, row, motion, lateral, end, hit, item.comfort, item.overlay))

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
                degraded = use_executable_profile and br_front < e.max_decel
                if (duration <= 0. or (not degraded and horizon > 2.5 + 1.e-12)
                        or elapsed_s + horizon > 3.5 + 1.e-12):
                    continue
            else:
                duration = target.duration_fraction * (owned.T - start)
                if duration <= 0.:
                    continue
            if delay and (preempt <= delay + 1.e-12 or (hidden_sweeps and delay > max_hidden_wait_s)):
                rows.append(RevisionEvaluation(target, delay, unresolved, "preempted", preempted=True))
                continue
            overlay = RevisionOverlay(prep.start_ns + round((elapsed_s + start) * 1.e9), duration,
                                      extra, target.lateral - prep.contract.lateral, target.contract_id,
                                      leaf_path, horizon_s=elapsed_s + horizon if yielding else None)
            # All proposed overlays start in the future or at zero, so the
            # measured anchors and the owned curve are invariant across rows.
            # Solving for a saturated residual depends only on the two
            # longitudinal clocks. A cached None certifies the superposition.
            key = (horizon, yielding, start, duration, extra)
            cached = hidden_sweeps and key in splices
            try:
                profile = replace(owned, T=horizon, anchor_T=owned.anchor_end if yielding else owned.anchor_T,
                                  command_anchor=prep.a0,
                                  start1=start, duration1=duration, dv1=overlay.delta_v,
                                  front_stop_decel=None if cached else owned.front_stop_decel,
                                  revision_profile=splices[key] if cached else owned.revision_profile,
                                  lat1=0. if prep.lateral_dropped else overlay.lateral)
            except ValueError:
                if not use_executable_profile:
                    raise
                # The remaining drop cannot fit this candidate's clock or
                # initial braking already exceeds its physical capacity.
                rows.append(RevisionEvaluation(target, delay, infeasible, "dynamics"))
                continue
            if hidden_sweeps:
                splices[key] = profile.revision_profile
            if profile.revision_profile is not None:
                overlay = replace(overlay, revision_profile=profile.revision_profile,
                                  horizon_s=elapsed_s + profile.T if yielding else overlay.horizon_s)
            plan(profile, target, delay, overlay)

    def resolve():
        if not pending:
            return
        if hidden_sweeps:
            # The same shift can project different faces at different speeds.
            # Keep the cache local to the scene and the two proposal rounds.
            missing = {item.window_key: (item.lateral, item.bounds) for item in pending
                       if item.window_key not in window_cache}
            arrivals = _crossing_batch(list(missing.values()), hidden_sweeps, prep.y0)
            for (key, (lat, box)), windows in zip(missing.items(), arrivals, strict=True):
                window_cache[key] = tuple(_front_windows(
                    scene, prep, lat, extra_front_obstacles, hidden_sweeps=hidden_sweeps,
                    bounds=box, arrivals=windows))
            reveals = _bank_reveals(scene, pending, conditional_recovery)
        else:
            reveals = [_reveal(scene, item.profile, conditional_recovery) for item in pending]
        for item, reveal in zip(pending, reveals, strict=True):
            check_front(item, reveal)
        pending.clear()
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
        roads = _lane_batch([longitudinal(b.motion.profile) for b in branches], lane_ego, prep.y0, elapsed_s,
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
        return _decide(keep, evaluations, thresholds, revision_cost, eps_exec,
                       use_executable_profile=use_executable_profile)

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
    # A degraded, unsafe or untrackable KEEP needs the entire authorized replacement
    # bank. An immediate standard row can still lose to the extended yield.
    # In ordinary searches any immediate feasible standard row blocks fallback.
    escalate = (use_executable_profile and allow_v5_yield_escalation and br_front < e.max_decel
                and prep.contract.delta_v <= 3. and standard.keep_eval.reason in ("front", "dynamics"))
    if (not laterals or not standard.complete or standard.keep_eval.status == Feasibility.FEASIBLE
            or (standard.best_eval is not None and not escalate)):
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
