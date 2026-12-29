"""Longitudinal speed reduction on a local clock, independent of the controller.

Scalar evaluation uses only the standard library. Array operations import NumPy
on demand and broadcast time and trajectory parameters over the same grid.
"""
from __future__ import annotations

from dataclasses import dataclass, field, KW_ONLY
import math


V52_LOW_SPEED_BRAKE_THRESHOLD_MPS = 6.0
# At low speed a full pedal can stop the ego substantially earlier than
# its nominal ABS response. This bound belongs only to follower exposure.
V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2 = 27.0


def _scalar(*args):
    return all(isinstance(x, (float, int)) for x in args)


def stop_segments(v, br, max_decel, low_speed_brake_threshold_mps=0.0):
    """Duration at the weak gain and entry speed into the full-brake STOP tail."""
    if low_speed_brake_threshold_mps <= 0. or br >= max_decel:
        return v / br, 0.
    if isinstance(v, (float, int)):
        low = min(v, low_speed_brake_threshold_mps)
    else:
        import numpy as np
        low = np.minimum(v, low_speed_brake_threshold_mps)
    return (v - low) / br, low


def stop_duration(v, br, max_decel, low_speed_brake_threshold_mps=0.0):
    high_time, low = stop_segments(v, br, max_decel, low_speed_brake_threshold_mps)
    return high_time + low / max_decel


def _stop_times(v, br, max_decel, threshold, elapsed):
    high_time, low = stop_segments(v, br, max_decel, threshold)
    if _scalar(v, elapsed):
        return min(max(elapsed, 0.), high_time), min(max(elapsed - high_time, 0.), low / max_decel), low
    import numpy as np
    return np.clip(elapsed, 0., high_time), np.clip(elapsed - high_time, 0., low / max_decel), low


def stop_distance(v, br, max_decel, low_speed_brake_threshold_mps=0.0, *, elapsed=math.inf):
    """Front emergency travel from the switch, clamped at rest."""
    high_t, low_t, low = _stop_times(v, br, max_decel, low_speed_brake_threshold_mps, elapsed)
    return high_t * (v - .5 * br * high_t) + low_t * (low - .5 * max_decel * low_t)


def stop_speed(v, br, max_decel, low_speed_brake_threshold_mps=0.0, *, elapsed):
    high_time, low = stop_segments(v, br, max_decel, low_speed_brake_threshold_mps)
    if _scalar(v, elapsed):
        if elapsed < high_time:
            return v - br * max(0., elapsed)
        return max(0., low - max_decel * (elapsed - high_time))
    import numpy as np
    return np.where(elapsed < high_time, v - br * np.maximum(0., elapsed),
                    np.maximum(0., low - max_decel * (elapsed - high_time)))


def strong_stop_distance(v, b_high_max, b_low_max=V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2,
                         low_speed_brake_threshold_mps=V52_LOW_SPEED_BRAKE_THRESHOLD_MPS, *, elapsed=math.inf):
    """Shortest ego travel under a full brake, for rear clearance only."""
    return stop_distance(v, b_high_max, max(b_high_max, b_low_max),
                         low_speed_brake_threshold_mps, elapsed=elapsed)


def strong_stop_speed(v, b_high_max, b_low_max=V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2,
                      low_speed_brake_threshold_mps=V52_LOW_SPEED_BRAKE_THRESHOLD_MPS, *, elapsed):
    """Speed paired with strong_stop_distance, clamped to zero at rest."""
    return stop_speed(v, b_high_max, max(b_high_max, b_low_max),
                      low_speed_brake_threshold_mps, elapsed=elapsed)


def preventive_brake_capacity(gain, anchor, max_decel):
    """Reserve the negative feedforward when fitting a degraded brake.

    The emergency STOP replaces that feedforward and retains the full gain.
    If the anchor alone exhausts the gain, leave finite samples for the
    verifier, whose combined acceleration limit rejects any additional drop.
    """
    if gain is None or gain >= max_decel:
        return gain
    capacity = gain + min(0., anchor)
    # The inverse subtraction in the acceleration check can overshoot by
    # one ulp. Round the fit inward and leave the physical limit untouched.
    if anchor - capacity < -gain:
        capacity = math.nextafter(capacity, 0.)
    return capacity if capacity > 0. else gain


def authorized_profile_horizon(dv, duration, brake_gain, j_max, *, max_decel=6., max_horizon=3.5):
    """Allow a degraded extended yield enough time for both jerk ramps."""
    if brake_gain is None:
        return duration
    if _scalar(dv, duration, brake_gain, j_max, max_decel, max_horizon):
        if dv <= 3. or brake_gain >= max_decel:
            return duration
        return min(max_horizon, max(duration, dv / brake_gain + brake_gain / j_max + 1.e-6))
    import numpy as np
    minimum = dv / brake_gain + brake_gain / j_max + 1.e-6
    return np.where((dv > 3.) & (brake_gain < max_decel),
                    np.minimum(max_horizon, np.maximum(duration, minimum)), duration)


def trapezoid_jerk(dv, duration, brake_gain, j_max, authorized_horizon=None):
    """Match the nominal jerk while fitting a symmetric brake in the allowed time.

    At full capacity the two ramps together cost one ramp time of braking.
    Below half the rectangular area, a triangle can use the whole horizon.
    An infinite result marks an infeasible request.
    """
    b = brake_gain
    horizon = duration if authorized_horizon is None else authorized_horizon
    if _scalar(dv, duration, b, j_max, horizon):
        if dv <= 0.:
            return 0.
        if dv >= b * horizon:
            return math.inf
        if dv >= .5 * b * horizon:
            ramp = horizon - dv / b
            fit = b / ramp if ramp > 0. else math.inf
        else:
            fit = 4. * dv / horizon**2
        if fit > j_max + 1.e-12:
            return math.inf
        nominal = (10. / math.sqrt(3.)) * dv / duration**2
        return min(j_max, max(nominal, fit))

    import numpy as np
    dv = np.asarray(dv, dtype=float)
    nominal = (10. / math.sqrt(3.)) * dv / duration**2
    ramp = horizon - dv / b
    with np.errstate(divide="ignore"):
        fit = np.where(dv >= .5 * b * horizon, b / ramp, 4. * dv / horizon**2)
    feasible = (dv < b * horizon) & (ramp > 0.) & (fit <= j_max + 1.e-12)
    jerk = np.minimum(j_max, np.maximum(nominal, fit))
    return np.where(dv <= 0., 0., np.where(feasible, jerk, math.inf))


def trapezoid_times(dv, b, j):
    """Rise, hold and total times of a symmetric jerk-limited brake."""
    if _scalar(dv, b, j):
        r = min(b / j, math.sqrt(dv / j))
        h = max(0., dv / b - r)
    else:
        import numpy as np
        r = np.minimum(b / j, np.sqrt(dv / j))
        h = np.maximum(0., dv / b - r)
    return r, h, 2.*r + h


def _residual_jerk(d, duration, b, j_max, c, horizon):
    """Fit the remaining area with equal-magnitude rise and release slopes."""
    if not d:
        return 0.
    if d >= b * horizon:
        raise ValueError("braking profile exceeds authorized duration")
    # At the smallest possible slope the brake can only release from c.
    # For a larger area, solve d = (2*peak² - c²)/(2*j) with
    # 2*peak = j*horizon + c, then allow a hold if the peak exceeds b.
    if d <= .5 * c * horizon:
        fit = c**2 / (2.*d)
    else:
        area = 2.*d - c*horizon
        fit = (area + math.hypot(area, c*horizon)) / horizon**2
        if fit*horizon + c > 2.*b:
            fit = ((b - c)**2 + b**2) / (2.*(b*horizon - d))
    # An extended residual can spend its authorized time smoothing the
    # release instead of inheriting the shorter overlay's peak jerk.
    nominal = (10. / math.sqrt(3.)) * d / max(duration, horizon)**2
    # A fit beyond j_max is rejected by the final completion-time check.
    return min(j_max, max(nominal, fit))


def _piece(t, dv, j, c, p, r, h, length, quantity):
    """Evaluate local polynomials, using time *left* on the final ramp.

    The falling segment is anchored at the exact terminal speed drop. The
    residual's first moment differs from the symmetric trapezoid's midpoint.
    """
    scalar = isinstance(t, (float, int)) and _scalar(dv, j, c, p, r, h, length)
    if scalar:
        if t < 0. or (t == 0. and quantity in ("drop", "integral")):
            return 0.
        if t >= length and quantity != "integral":
            return dv if quantity == "drop" else 0.
        z = min(t, length)
    else:
        import numpy as np
        z = np.clip(t, 0., length)
    u, w = z - r, length - z
    if quantity == "drop":
        up = c*z + .5*j*z*z
        hold = .5*(c + p)*r + p*u
        down = dv - .5*j*w*w
        tail = dv
    elif quantity == "integral":
        up = .5*c*z*z + (j/6.)*z**3
        first = .5*c*r*r + (j/6.)*r**3
        f1 = .5*(c + p)*r
        hold = first + u*(f1 + .5*p*u)
        if c == 0.:
            tail = dv*(t - length/2.)
        else:
            fall = p/j
            final = first + h*(f1 + .5*p*h) + dv*fall - (j/6.)*fall**3
            tail = final + dv*(t - length)
        down = tail + (j/6.)*w**3
    elif quantity == "decel":
        # Subtracting a ramp boundary from the total duration can move the
        # computed peak a few ulps above capacity at the next revision splice.
        minimum = min if scalar else np.minimum
        up, hold, down, tail = minimum(p, c + j*z), p, minimum(p, j*w), 0.
    else:
        up, hold, down, tail = j, 0., -j, 0.
    if scalar:
        if t >= length:
            return tail
        return up if t < r else hold if t < r + h else down
    before = t <= 0. if quantity in ("drop", "integral") else t < 0.
    return np.where(before, 0., np.where(t >= length, tail,
                    np.where(t < r, up, np.where(t < r + h, hold, down))))


def _symmetric(t, dv, b, j, quantity):
    r, h, length = trapezoid_times(dv, b, j)
    if _scalar(r, b, j):
        peak = min(b, j*r)
    else:
        import numpy as np
        peak = np.minimum(b, j*r)
    return _piece(t, dv, j, 0., peak, r, h, length, quantity)


def trapezoid_drop(t, dv, b, j):
    return _symmetric(t, dv, b, j, "drop")


def trapezoid_decel(t, dv, b, j):
    return _symmetric(t, dv, b, j, "decel")


def trapezoid_integrated_drop(t, dv, b, j):
    return _symmetric(t, dv, b, j, "integral")


def legacy_trapezoid_drop(t, dv, b, j):
    """Preserve the V5 scalar branch comparisons and multiplication order."""
    if t <= 0. or dv <= 0.:
        return 0.
    r = b / j
    if dv >= b * r:
        h = dv / b - r
    else:
        r, h = math.sqrt(dv / j), 0.
    length = h + 2. * r
    if t <= r:
        return .5 * j * t * t
    if t <= r + h:
        return .5 * b * r + b * (t - r)
    if t < length:
        w = length - t
        return dv - .5 * j * w * w
    return dv


@dataclass(frozen=True, slots=True)
class BrakingProfile:
    """Cumulative reduction from the start of a preventive brake.

    A residual replaces the remaining owned curve at the splice. Its reduction
    excludes the speed already shed. Only degraded extended yields receive
    additional ramp time by default.
    """
    delta_v: float
    duration: float
    brake_gain: float | None = None
    max_decel: float = 6.
    j_max: float = 10.
    _: KW_ONLY
    authorized_horizon: float | None = None
    initial_decel: float | None = None
    mode: str = field(init=False)
    peak_decel: float = field(init=False)
    peak_jerk: float = field(init=False)
    completion_duration: float = field(init=False)
    _rise: float = field(init=False, repr=False)
    _hold: float = field(init=False, repr=False)

    @classmethod
    def residual(cls, delta_v, duration, brake_gain, j_max, initial_decel, *, authorized_horizon=None):
        return cls(delta_v, duration, brake_gain, brake_gain, j_max,
                   initial_decel=initial_decel, authorized_horizon=authorized_horizon)

    def __post_init__(self):
        d, duration, b, j = self.delta_v, self.duration, self.brake_gain, self.j_max
        c = self.initial_decel
        horizon = self.authorized_horizon if self.authorized_horizon is not None else duration
        if (not all(math.isfinite(x) for x in (d, duration, self.max_decel, j, horizon))
                or d < 0. or min(duration, j, self.max_decel, horizon) <= 0.
                or b is not None and (not math.isfinite(b) or b <= 0.)):
            raise ValueError("invalid braking profile")
        if self.authorized_horizon is None:
            horizon = authorized_profile_horizon(d, duration, b, j, max_decel=self.max_decel)
            object.__setattr__(self, "authorized_horizon", horizon)
        peak = 1.875 * d / duration
        if c is not None:
            if (b is None or not math.isfinite(c) or not 0. <= c <= b
                    or d < c**2 / (2.*j)):
                raise ValueError("infeasible initial residual braking")
            mode = "residual_trapezoid"
            jerk = _residual_jerk(d, duration, b, j, c, horizon)
            peak = max(c, min(b, math.sqrt(jerk*d + .5*c**2)))
            r = (peak - c)/jerk if jerk else 0.
            h = max(0., (d - (2.*peak**2 - c**2)/(2.*jerk))/peak) if peak else 0.
            length = r + h + peak/jerk if jerk else 0.
        elif b is not None and b < self.max_decel and d > 0. and peak > b:
            mode = "trapezoid"
            jerk = trapezoid_jerk(d, duration, b, j, authorized_horizon=horizon)
            if not math.isfinite(jerk) or jerk > j + 1.e-12:
                raise ValueError("braking profile exceeds authorized duration")
            r, h, length = trapezoid_times(d, b, jerk)
            peak = min(b, jerk*r)
        else:
            mode = "quintic"
            r = h = 0.
            length = duration
            jerk = (10 / math.sqrt(3)) * d / duration**2
        if length > horizon + 1.e-12:
            raise ValueError("braking profile exceeds authorized duration")
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "peak_decel", peak)
        object.__setattr__(self, "peak_jerk", jerk)
        object.__setattr__(self, "completion_duration", length)
        object.__setattr__(self, "_rise", r)
        object.__setattr__(self, "_hold", h)

    def knots(self):
        if self.mode == "quintic":
            return 0., self.duration
        return tuple(sorted({0., self._rise, self._rise + self._hold, self.completion_duration}))

    def _value(self, t, quantity):
        if self.mode != "quintic":
            return _piece(t, self.delta_v, self.peak_jerk, self.initial_decel or 0., self.peak_decel,
                          self._rise, self._hold, self.completion_duration, quantity)
        d, duration = self.delta_v, self.duration
        scalar = isinstance(t, (float, int))
        if scalar:
            u = max(0., min(1., t/duration))
        else:
            import numpy as np
            u = np.clip(t/duration, 0., 1.)
        if quantity == "drop":
            q = u**3 * (10. + u * (-15. + 6.*u))
            return d * (max(0., min(1., q)) if scalar else np.clip(q, 0., 1.))
        if quantity == "integral":
            tail = max(t-duration, 0.) if scalar else np.maximum(t-duration, 0.)
            return d * (duration * u**4 * (2.5 + u * (-3. + u)) + tail)
        if quantity == "decel":
            return d * (30. * u**2 * (1.-u)**2) / duration
        return d * (60. * u * (1.-u) * (1.-2.*u)) / duration**2

    def drop(self, t):
        return self._value(t, "drop")

    def integrated_drop(self, t):
        return self._value(t, "integral")

    def decel(self, t):
        return self._value(t, "decel")

    def jerk(self, t):
        return self._value(t, "jerk")
