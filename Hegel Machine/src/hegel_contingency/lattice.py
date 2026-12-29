"""Offline straight-road contingency policies in SI units.

Ego starts at s=0 (vehicle centre). At d + sigma a quintic changes the
reference speed and lateral position. The reference has acceleration a0
until the common terminal time T and then coasts. Observation overrides
longitudinal control at reveal + sigma + rho with an ideal emergency brake
in STOP. Conditional recovery additionally checks the full
unbraked reference through handback. The jerk limits apply to preparation,
including the benign twin. Emergency brake slew is outside this ideal model.

Physical occupancy starts at onset even when the actor is hidden. Legacy
STOP may measure follower delay from the scene origin. With candidate_evidence
or conditional recovery the delay runs from genuine ego braking. The same
trajectories must also clear the delayed proportional gap controller at 20 Hz.
"""
from __future__ import annotations

from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import lru_cache
from math import atan2, ceil, copysign, cos, hypot, inf, isfinite, nextafter, sin, sqrt
from sys import float_info
from types import MappingProxyType
from typing import Mapping, NamedTuple

import numpy as np

from . import _native_kernel, boundary, braking_profile
from ._native_kernel import use_lattice_backend as use_lattice_backend
from .braking_profile import stop_distance as _stop_distance


DELAYS = (0., .25, .5, 1.)
LATERAL_OFFSETS_M = (0., .15, .25, .40)
BASE = "base"
_SENSOR_PERIOD = .02
_FOLLOWER_DT = .05
_FOLLOWER_TAIL_TICKS = 4096
_FOLLOWER_CRUISE_MPS = 14.  # F08_REAR_SPEED in the CARLA fixtures
# Treat roundoff at exact contact as contact, and at the required buffer
# as equality. This does not expand or join the inverse speed components.
_ROUND_OFF_M = 1.e-10

# Legacy degraded/hidden banks disable both native primitives. The shared
# path validates follower inputs as usual and splits lane rows by profile.
_c99_eligible = ContextVar("c99_eligible", default=True)


class Feasibility(str, Enum):
    FEASIBLE = "FEASIBLE"
    PHYSICALLY_INFEASIBLE = "PHYSICALLY_INFEASIBLE"
    SEARCH_UNRESOLVED = "SEARCH_UNRESOLVED"


def _finite(*values):
    if not all(isfinite(v) for v in values):
        raise ValueError("nonfinite physical input")


@dataclass(frozen=True, slots=True)
class KinematicEnvelope:
    v0: float = 13.
    y0: float = 0.
    a0: float = 0.
    length: float = 4.5
    width: float = 1.8
    sigma: float = 0.
    rho: float = .3
    max_decel: float = 6.
    max_accel: float = 3.
    j_max: float = 10.
    pos_margin_s: float = .1
    pos_margin_y: float = .1
    y_min: float = -1.8
    y_max: float = 1.8
    box_offset_x: float = 0.
    box_offset_y: float = 0.
    box_yaw_rad: float = 0.
    psi0: float = 0.
    lane_verifier_version: str = "legacy"
    lane_geometry_valid: bool = True
    recovery_duration_s: float = 1.5
    lateral_tracking_margin_m: float = .15
    side_blocked: bool = False

    def __post_init__(self):
        _finite(self.v0, self.y0, self.a0, self.length, self.width, self.sigma,
                self.rho, self.max_decel, self.max_accel, self.j_max, self.pos_margin_s,
                self.pos_margin_y, self.y_min, self.y_max, self.box_offset_x, self.box_offset_y,
                self.box_yaw_rad, self.psi0, self.recovery_duration_s, self.lateral_tracking_margin_m)
        if (min(self.length, self.width, self.max_decel, self.max_accel, self.j_max,
                self.recovery_duration_s) <= 0
                or min(self.v0, self.sigma, self.rho, self.pos_margin_s, self.pos_margin_y,
                       self.lateral_tracking_margin_m) < 0
                or self.lane_verifier_version not in ("legacy", "actual_v1")
                or type(self.lane_geometry_valid) is not bool
                or type(self.side_blocked) is not bool
                or self.y_min >= self.y_max
                or (self.lane_verifier_version == "actual_v1" and self.lane_geometry_valid
                    and not self.y_min < 0. < self.y_max)):
            raise ValueError("invalid kinematic envelope")


@dataclass(frozen=True, slots=True)
class OccluderBox:
    s_lo: float
    s_hi: float
    y_lo: float
    y_hi: float

    def __post_init__(self):
        _finite(self.s_lo, self.s_hi, self.y_lo, self.y_hi)
        if self.s_lo >= self.s_hi or self.y_lo >= self.y_hi:
            raise ValueError("expected a finite, positive-area box")


@dataclass(frozen=True, slots=True)
class CorridorObstacle(OccluderBox):
    """Lateral track whose longitudinal bounds enclose motion through scene.T."""

    t_onset: float = 0.
    v_y: float = 0.
    t_clear: float = inf
    v_x: float = 0.

    def __post_init__(self):
        OccluderBox.__post_init__(self)
        _finite(self.t_onset, self.v_y, self.v_x)
        if self.v_x < 0 or self.t_onset < 0 or not self.t_clear >= self.t_onset:
            raise ValueError("invalid occupancy window")


@dataclass(frozen=True, slots=True)
class RearFollowerState:
    gap0: float
    v_f: float
    b_f: float
    rho_f: float
    buffer_m: float = 2.
    ensemble: tuple[tuple[float, float], ...] = ()
    evidence_delay_fn: str = "origin"
    prior_history: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        _finite(self.gap0, self.v_f, self.buffer_m)
        if min(self.gap0, self.v_f, self.buffer_m) < 0:
            raise ValueError("invalid gap, speed or rear buffer")
        if self.evidence_delay_fn not in ("origin", "candidate_evidence"):
            raise ValueError("invalid follower evidence clock")
        object.__setattr__(self, "ensemble", tuple(tuple(p) for p in self.ensemble))
        object.__setattr__(self, "prior_history", tuple(tuple(p) for p in self.prior_history))
        for b, rho in self.realizations:
            _finite(b, rho)
            if b <= 0 or rho < 0:
                raise ValueError("invalid follower braking or delay")

    @property
    def realizations(self):
        return ((self.b_f, self.rho_f),) + self.ensemble


def continuous_gap_follower_step(
    gap_m: float, v_ego: float, v_rear: float, *, b_f: float, rho_f: float, dt: float,
    delayed_gap_m: float, delayed_v_ego: float, target_speed_mps: float, min_gap_m: float = 2.,
) -> tuple[float, float]:
    """Advance one tick and return (signed bumper gap in m, rear speed in m/s).

    This legacy headway controller is distinct from the CARLA replay below.
    The caller supplies observations from rho_f seconds ago. Bound the desired
    speed by the delayed space available for headway and equal-rate braking:
    v*rho_f + v²/(2*b_f) <= delayed_gap_m - min_gap_m + delayed_v_ego²/(2*b_f).
    Recompute this bound every tick so the follower can resume cruising.
    """
    _finite(gap_m, v_ego, v_rear, b_f, rho_f, dt, delayed_gap_m, delayed_v_ego,
            target_speed_mps, min_gap_m)
    if (min(b_f, dt) <= 0
            or min(v_ego, v_rear, rho_f, delayed_v_ego, target_speed_mps, min_gap_m) < 0):
        raise ValueError("invalid follower speed, braking, delay, time step or buffer")
    headway = b_f * rho_f
    radicand = headway**2 + delayed_v_ego**2 + 2*b_f*(delayed_gap_m - min_gap_m)
    bound = max(0., sqrt(max(0., radicand)) - headway)
    desired = min(target_speed_mps, bound)
    # One-second speed relaxation, bounded by service braking and 2 m/s²
    # acceleration. Integrate constant acceleration over the tick.
    dv = min(2.*dt, max(-b_f*dt, (desired - v_rear) * min(dt, 1.)))
    return gap_m + (v_ego - v_rear - .5*dv)*dt, v_rear + dv


def _minimum_zero_mode(*, in_place=False):
    """Probe the two opposite-zero ties once for the installed NumPy."""
    def negative(first, second):
        a, b = np.array([first]), np.array([second])
        result = np.minimum(a, b, out=a, where=np.array([True])) if in_place else np.minimum(a, b)
        return copysign(1., float(result[0])) < 0.

    neg_first_keeps_neg = negative(-0., +0.)
    pos_first_takes_neg = negative(+0., -0.)
    return neg_first_keeps_neg | (pos_first_takes_neg << 1)


_ZERO_MODE = _minimum_zero_mode()
# NumPy 1.21.5 uses a different loop when a one-element output aliases
# operand one. Larger masked batches follow the ordinary np.minimum table.
_SINGLE_ZERO_MODE = _minimum_zero_mode(in_place=True)


def _needs_numpy_promotion(value):
    return ((isinstance(value, np.generic) and not isinstance(value, np.float64))
            or (isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype != np.float64))


_EGO_LANE_SCALARS = (
    "v0", "y0", "a0", "length", "width", "box_offset_x", "box_offset_y", "box_yaw_rad",
    "psi0", "y_min", "y_max", "max_decel", "pos_margin_y", "lateral_tracking_margin_m",
    "recovery_duration_s",
)


def _lane_needs_numpy_promotion(e, params, elapsed_s):
    return (any(_needs_numpy_promotion(getattr(e, k)) for k in _EGO_LANE_SCALARS)
            or any(_needs_numpy_promotion(p) for p in params)
            or _needs_numpy_promotion(elapsed_s))


def continuous_gap_follower_min_gap(ego_x_samples, ego_v_samples, rear_gap0, rear_v0, rho_f,
                                    follower_brake_mps2, dt=.05, prior_history=None, *, sample_counts=None):
    """Replay CARLA's delayed gap controller on one trajectory or a batch of rows.

    Samples start at t=0 and include all ego braking. Beyond the last sample
    the ego holds its terminal speed. History contains (ego speed, bumper gap)
    pairs, oldest first, ending one tick before t=0. Missing approach samples
    use the initial state. The new target speed applies to the entire next tick.

    For a padded batch, sample_counts gives the valid prefix of each row.
    Both replay kernels start the settling budget at the last valid sample.
    """
    if sample_counts is not None:
        x, v = np.asarray(ego_x_samples, float), np.asarray(ego_v_samples, float)
        counts = np.asarray(sample_counts)
        if (x.ndim != 2 or not x.size or x.shape != v.shape or counts.shape != (len(x),)
                or counts.dtype.kind not in "iu" or np.any(counts < 1) or np.any(counts > x.shape[1])):
            raise ValueError("invalid follower sample counts")
        if np.any(counts != x.shape[1]) or (_SINGLE_ZERO_MODE != _ZERO_MODE and len(x) == 1):
            history = None if prior_history is None else tuple(prior_history)
            minimum = np.empty(len(x), float)
            for count in np.unique(counts):
                rows = counts == count
                px, pv = x[rows, :count], v[rows, :count]
                size = len(px)
                # A singleton prefix group must use the same signed-zero
                # tie rule as a larger bank, even when KEEP is the only row.
                if _SINGLE_ZERO_MODE != _ZERO_MODE and size == 1:
                    px, pv = px.repeat(2, axis=0), pv.repeat(2, axis=0)
                minimum[rows] = _replay_follower(px, pv, rear_gap0, rear_v0, rho_f,
                                                 follower_brake_mps2, dt, history)[:size]
            return minimum
    return _replay_follower(ego_x_samples, ego_v_samples, rear_gap0, rear_v0, rho_f,
                            follower_brake_mps2, dt, prior_history)


def _replay_follower(ego_x_samples, ego_v_samples, rear_gap0, rear_v0, rho_f,
                     follower_brake_mps2, dt, prior_history):
    lib = _native_kernel._library() if _c99_eligible.get() else None
    # Preserve scalar types and one-shot histories while inspecting all
    # entries, including samples older than the observation queue.
    if lib is not None and prior_history is not None:
        prior_history = tuple((speed, gap) for speed, gap in prior_history)
    args = (ego_x_samples, ego_v_samples, rear_gap0, rear_v0, rho_f, follower_brake_mps2, dt, prior_history)
    if (lib is None or any(map(_needs_numpy_promotion, args[2:7]))
            or (prior_history and any(_needs_numpy_promotion(v) for pair in prior_history for v in pair))):
        return _continuous_gap_follower_min_gap_python(*args)
    x, v, single, delay, history = _follower_inputs(*args)
    minimum = np.empty(len(x), float)
    if lib.hc_continuous_gap_follower_min_gap(
            *x.shape, np.require(x, requirements="CA"), np.require(v, requirements="CA"),
            rear_gap0, rear_v0, delay, follower_brake_mps2, dt,
            np.asarray(history, float), len(history), _SINGLE_ZERO_MODE if len(x) == 1 else _ZERO_MODE,
            minimum):
        raise MemoryError("delayed follower history")
    return float(minimum[0]) if single else minimum


def _follower_inputs(ego_x_samples, ego_v_samples, rear_gap0, rear_v0, rho_f,
                     follower_brake_mps2, dt, prior_history):
    _finite(rear_gap0, rear_v0, rho_f, follower_brake_mps2, dt)
    x, v = np.asarray(ego_x_samples, float), np.asarray(ego_v_samples, float)
    if (x.shape != v.shape or x.ndim not in (1, 2) or not x.size or min(dt, follower_brake_mps2) <= 0.
            or min(rear_v0, rho_f) < 0. or not np.isfinite(x).all() or not np.isfinite(v).all()
            or (v < 0.).any()):
        raise ValueError("invalid delayed follower inputs")
    single = x.ndim == 1
    x, v = np.atleast_2d(x, v)
    delay = round(rho_f / dt)
    history = deque(maxlen=delay + 1)
    if prior_history is not None:
        for speed, distance in prior_history:
            _finite(speed, distance)
            if speed < 0.:
                raise ValueError("invalid follower history")
            history.append((speed, distance))
    return x, v, single, delay, history


def _continuous_gap_follower_min_gap_python(ego_x_samples, ego_v_samples, rear_gap0, rear_v0, rho_f,
                                            follower_brake_mps2, dt=.05, prior_history=None):
    x, v, single, delay, history = _follower_inputs(
        ego_x_samples, ego_v_samples, rear_gap0, rear_v0, rho_f, follower_brake_mps2, dt, prior_history)
    approach = (v[:, 0], rear_gap0)
    gap = np.full(len(x), rear_gap0, float)
    target = np.full_like(gap, rear_v0)
    # A slow or stopped follower can accelerate again. Each row must give
    # the same replay in isolation and when batched with faster policies.
    cruise = np.maximum(v.max(axis=1), max(rear_v0, _FOLLOWER_CRUISE_MPS))
    minimum = gap.copy()
    last = x.shape[1] - 1
    terminal = v[:, -1]
    limit = 2. + terminal
    settled = np.zeros(len(x), bool)
    nonclosing_ticks = np.zeros(len(x), int)
    # A stopped ego may still be closing with the follower for many ticks.
    # Fail closed on a non-settling tail instead of accepting a truncated run.
    for k in range(last + delay + _FOLLOWER_TAIL_TICKS):
        history.append((v[:, min(k, last)], gap))
        speed, distance = history[0] if len(history) > delay else approach
        desired = speed + .5 * (distance - (2. + target))
        change = np.clip(desired - target, -follower_brake_mps2 * dt, 2. * dt)
        target = np.clip(target + change, 0., cruise)
        if k >= last + delay:
            # Small delays can approach equilibrium asymptotically. Remove
            # roundoff at the limit, without skipping the nonclosing ticks.
            converged = (np.abs(gap-limit) < 1.e-12) & (np.abs(target-terminal) < 1.e-12)
            np.copyto(target, terminal, where=converged)
            np.minimum(minimum, limit, out=minimum, where=converged & ~settled)
        advance = x[:, k+1] - x[:, k] if k < last else terminal * dt
        delta = advance - dt * target
        gap = gap + delta
        # Freeze each completed row independently of the other policies.
        np.minimum(minimum, gap, out=minimum, where=~settled)
        if k >= last:
            # A momentary stop can precede acceleration on delayed samples.
            nonclosing = (target <= terminal) & (delta >= 0.)
            nonclosing_ticks = np.where(nonclosing, nonclosing_ticks + 1, 0)
            settled |= nonclosing_ticks >= delay + 2
            if settled.all():
                break
    else:
        minimum[~settled] = -inf
    return float(minimum[0]) if single else minimum


@dataclass(frozen=True, slots=True)
class SceneGeometry:
    ego: KinematicEnvelope
    obstacle: CorridorObstacle
    rear: RearFollowerState | None = None
    occluder: OccluderBox | None = None
    T: float = 2.5
    additional_rears: tuple[RearFollowerState, ...] = ()
    extra_solids: tuple[OccluderBox, ...] = ()

    def __post_init__(self):
        _finite(self.T)
        if self.T <= 0:
            raise ValueError("T must be positive")
        object.__setattr__(self, "additional_rears", tuple(self.additional_rears))
        object.__setattr__(self, "extra_solids", tuple(self.extra_solids))
        if self.additional_rears and self.rear is None:
            raise ValueError("additional followers require a primary rear track")

    @property
    def solids(self):
        return tuple(box for box in (self.occluder, *self.extra_solids) if box is not None)


@dataclass(frozen=True, slots=True)
class PreventiveContract:
    contract_id: str
    delta_v: float
    lateral: float
    duration_fraction: float

    def __post_init__(self):
        _finite(self.delta_v, self.lateral, self.duration_fraction)
        if (not self.contract_id or self.delta_v < 0 or not 0 < self.duration_fraction <= 1
                or (self.contract_id == BASE and (self.delta_v or self.lateral))):
            raise ValueError("invalid preventive contract")


def build_24_candidate_lattice() -> tuple[PreventiveContract, ...]:
    """B0 plus 4 reductions x 3 shifts x 2 fractions of remaining time.

    At d=sigma=0 and T=2.5 the profiles last 1.5 or 2.5 s. Short profiles
    hold their target through T. Positive reductions avoid duplicating B0.
    """
    contracts = tuple(
        PreventiveContract(f"dv{dv:g}/y{lat:g}/{shape}", dv, lat, fraction)
        for dv in (.5, 1., 2., 3.) for lat in (-.4, 0., .4)
        for shape, fraction in (("early", .6), ("full", 1.))
    )
    assert len(contracts) == 24
    return (PreventiveContract(BASE, 0., 0., 1.),) + contracts


GRID = build_24_candidate_lattice()


def build_28_candidate_lattice_v2() -> tuple[PreventiveContract, ...]:
    """Keep every original grid index and append the four pure shifts."""
    return GRID + tuple(
        PreventiveContract(f"dv0/y{lat:g}/{shape}", 0., lat, fraction)
        for lat in (-.4, .4) for shape, fraction in (("early", .6), ("full", 1.))
    )


GRID_V2 = build_28_candidate_lattice_v2()


def build_v3_adaptive_lateral_lattice() -> tuple[PreventiveContract, ...]:
    """Preserve V2 bit positions and append the smaller lateral requests."""
    return GRID_V2 + tuple(
        PreventiveContract(f"dv{dv:g}/y{lat:g}/{shape}", dv, lat, fraction)
        for dv in (0., .5, 1., 2., 3.) for lat in (-.25, -.15, .15, .25)
        for shape, fraction in (("early", .6), ("full", 1.))
    )


GRID_V3 = build_v3_adaptive_lateral_lattice()


class PolicyEvaluation(NamedTuple):
    """Verdict for a single policy, with signed margins in metres.

    speed_intervals contains the front-only inverse components for the
    backward STOP calculation. Bforward never constructs an inverse map.
    """

    policy_id: str
    contract_id: str
    delay_s: float
    status: Feasibility
    reason: str
    utility: float = 0.
    benign_utility: float = 0.
    reveal_time: float = inf
    front_margin: float = -inf
    rear_gap: float = -inf
    rear_margin: float = -inf
    speed_intervals: tuple[tuple[float, float], ...] = ()
    continuation_mode: str = "STOP"
    analytic_rear_gap: float = inf
    continuous_rear_gap: float = inf
    binding_rear_model: str | None = None
    recovery_ok: bool = True
    handback_s: float = 2.5


@dataclass(frozen=True, slots=True)
class _Profiles:
    """Only the immutable grid layout is cached. Scene-dependent work is fresh."""

    identities: tuple[tuple[str, str, float], ...]
    delay: np.ndarray
    start: np.ndarray
    duration: np.ndarray
    dv: np.ndarray
    lat: np.ndarray
    peak: np.ndarray
    jerk: np.ndarray
    brake_gain: float | None = None
    ramp_capacity: float | None = None
    saturated: np.ndarray | None = None
    completion: np.ndarray | None = None
    long_jerk: np.ndarray | None = None
    authorized_horizon: np.ndarray | None = None

    @property
    def longitudinal_duration(self):
        return self.duration if self.completion is None else self.completion

    def preparation_end(self, T):
        """The anchor ends at T even when the brake has a longer release ramp."""
        if self.completion is None:
            return T
        extended = (self.completion > self.duration + 1.e-12) & np.isfinite(self.jerk)
        return np.where(extended, np.maximum(T, self.start + self.completion), T)

    def ramp_jerk(self, j_max, rows=np.s_[:]):
        """Lateral jerk affects scoring and limits, never the brake shape."""
        return j_max if self.long_jerk is None else self.long_jerk[rows]


def _executable_profiles(p, e, front_stop_decel, use_executable_profile, *, initial_accel=None):
    """Derive a scene-local bank without mutating the cached layout or lateral clocks."""
    if not use_executable_profile or front_stop_decel is None:
        return p
    gain = _front_brake(e, front_stop_decel)
    if gain >= e.max_decel:
        return p
    # A committed suffix must retain the original shape. Its measured
    # acceleration already contains part of this brake.
    anchor = e.a0 if initial_accel is None else initial_accel
    capacity = braking_profile.preventive_brake_capacity(gain, anchor, e.max_decel)
    saturated = p.peak > capacity
    if not saturated.any():
        return replace(p, brake_gain=gain, ramp_capacity=capacity)
    dv, duration = p.dv[saturated], p.duration[saturated]
    horizon = braking_profile.authorized_profile_horizon(p.dv, p.duration, capacity, e.j_max, max_decel=e.max_decel)
    fitted = braking_profile.trapezoid_jerk(dv, duration, capacity, e.j_max, horizon[saturated])
    # Keep finite samples for the whole bank, including rejected rows. Their
    # fastest ramp misses the deadline and infinite required jerk vetoes them.
    ramp_jerk = np.where(np.isfinite(fitted) & (fitted <= e.j_max + 1.e-12), fitted, e.j_max)
    ramp, _, length = braking_profile.trapezoid_times(dv, capacity, ramp_jerk)
    completion, peak, jerk = p.duration.copy(), p.peak.copy(), p.jerk.copy()
    long_jerk = np.full_like(p.dv, e.j_max)
    long_jerk[saturated] = ramp_jerk
    completion[saturated] = length
    peak[saturated] = np.minimum(capacity, ramp_jerk * ramp)
    jerk[saturated] = np.maximum(fitted, 60*abs(p.lat[saturated]) / duration**3)
    return replace(p, peak=peak, jerk=jerk, brake_gain=gain, ramp_capacity=capacity, saturated=saturated,
                   completion=completion, long_jerk=long_jerk, authorized_horizon=horizon)


def _decel_crossings(p, j_max, threshold, rows):
    """Rising and falling times for a braking magnitude on each selected row."""
    start, duration = p.start[rows], p.duration[rows]
    half = .5 * np.sqrt(1. - np.sqrt(threshold / np.maximum(p.peak[rows], threshold)))
    first, last = start + (.5-half)*duration, start + (.5+half)*duration
    if p.saturated is not None:
        # The forward grid considers every row, even if the threshold
        # exceeds the peak of a very short triangular ramp.
        ramp = np.minimum(threshold, p.peak[rows]) / p.ramp_jerk(j_max, rows)
        first = np.where(p.saturated[rows], start + ramp, first)
        last = np.where(p.saturated[rows], start + p.completion[rows] - ramp, last)
    return first, last


@lru_cache(maxsize=32, typed=True)
def _profiles(contracts, delays, T, sigma, budget):
    if (not contracts or contracts[0].contract_id != BASE
            or len({c.contract_id for c in contracts}) != len(contracts)):
        raise ValueError("expected unique contracts starting with base")
    if (not delays or delays[0] != 0 or not all(map(isfinite, delays))
            or tuple(sorted(set(delays))) != delays
            or not delays[-1] + sigma < T):
        raise ValueError("delays must increase from zero with time to act before T")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("budget must be a nonnegative candidate count")
    rows = [(contracts[0], 0.)] + [(c, d) for d in delays for c in contracts[1:]]
    identities = tuple((BASE if c.contract_id == BASE else f"{c.contract_id}@{float(d)}",
                        c.contract_id, d) for c, d in rows)
    delay, start, fraction, dv, lat = np.array([
        (d, d + sigma, c.duration_fraction, c.delta_v, c.lateral) for c, d in rows
    ], float)[:budget].T
    duration = (T - start) * fraction
    peak = 1.875 * dv / duration
    # Peak Q'' for longitudinal speed, Q''' for lateral displacement.
    jerk = np.maximum((10 / sqrt(3)) * dv / duration**2, 60 * abs(lat) / duration**3)
    for a in (delay, start, duration, dv, lat, peak, jerk):
        a.flags.writeable = False
    return _Profiles(identities, delay, start, duration, dv, lat, peak, jerk)


def _quintic(u):
    return np.clip(u**3 * (10 + u * (-15 + 6*u)), 0., 1.)


def _on_road(e, low, high):
    pad = .5 * e.width + e.pos_margin_y
    return ((low >= e.y_min + pad - _ROUND_OFF_M)
            & (high <= e.y_max - pad + _ROUND_OFF_M))


def _lateral_limits_ok(shift, duration, j_max):
    """Exact extrema of quintic acceleration and jerk over the entire segment."""
    return (((10 / sqrt(3)) * abs(shift) / duration**2 <= 3.5)
            & (60 * abs(shift) / duration**3 <= j_max))


_HEADING_DECAY_S = .5


def _residual_heading(e, t, elapsed_s=0.):
    """Continue the original quintic from the measured residual, using Q(1-u) = 1-Q(u)."""
    # Keep one control tick for a new tracking error near or after the deadline.
    remaining = max(_FOLLOWER_DT, _HEADING_DECAY_S - elapsed_s)
    u = np.maximum(0., remaining - t) / _HEADING_DECAY_S
    return e.psi0 * _quintic(u) / _quintic(remaining / _HEADING_DECAY_S)


def _stop_envelope_ok(e, low, high, speed, angle, direction, coast=0.):
    """Bound every corner through rest for an interval of possible switch states.

    The reference point translates by integral(v sin(psi) dt). For a residual
    angle p decaying as p*(1-Q(u)), its magnitude is at most |p|*v*D*I(u),
    where I integrates 1-Q and D is the decay duration. Independently, total
    travel cannot exceed the coast plus braking distance. Zero steering on
    a blocked side can retain the full heading over that entire distance.
    """
    c, s = abs(np.cos(e.box_yaw_rad)), abs(np.sin(e.box_yaw_rad))
    x = abs(e.box_offset_x) + .5 * (e.length*c + e.width*s)
    y = .5 * (e.width*c + e.length*s)
    # Rotate the complete box about the vehicle reference point. Bound
    # |sin(psi)| by |psi| and the change in cos(psi) by psi²/2.
    pad = y + max(e.pos_margin_y, e.lateral_tracking_margin_m) + .5*abs(e.box_offset_y)*angle**2
    v = np.maximum(0., speed)
    reach = x + v * (coast + .5*v/e.max_decel)
    if not e.side_blocked:
        # Maximize x*(1-Q) + v*D*I jointly, so peak rotation and final
        # translation are not charged simultaneously. Linear interpolation
        # errs by at most h² max|f''|/8, also between these decay nodes.
        travel = v * _HEADING_DECAY_S
        peak = np.maximum(x, .5*travel)
        for i in range(1, 8):
            u = i / 8.
            residual = 1. - u**3 * (10. - 15.*u + 6.*u*u)
            integral = u - u**4 * (2.5 - 3.*u + u*u)
            peak = np.maximum(peak, x*residual + travel*integral)
        error = (x*10./sqrt(3) + travel*1.875) / (8. * 8**2)
        reach = np.minimum(reach, peak + error)
    # Only the side toward the heading sees translation. Unknown signs
    # (including a residual opposing the shift) must cover both directions.
    left = np.where((direction > 0.) & (angle <= np.pi), x, reach)
    right = np.where((direction < 0.) & (angle <= np.pi), x, reach)
    return ((low + e.box_offset_y - pad - angle*left >= e.y_min - _ROUND_OFF_M)
            & (high + e.box_offset_y + pad + angle*right <= e.y_max + _ROUND_OFF_M))


def _straight_stop_ok(e, start, offset, speed, brake_at=0., *, elapsed_s=0.):
    """Certify a straight hold from start through any coast and the braking horizon."""
    psi = _residual_heading(e, start, elapsed_s)
    clear = _stop_envelope_ok(e, offset, offset, speed, abs(psi), psi, np.maximum(0., brake_at - start))
    return np.atleast_1d(clear).all(axis=-1)


def _lane_segment_ok(e, t, start, duration, origin, shift, speed, accel=0., dv=0.,
                     *, elapsed_s=0., stop_mask=None):
    """Broadcast rows only. Time and interval masks can be shared by every policy."""
    raw_params = (start, duration, origin, shift, speed, accel, dv)
    if _lane_needs_numpy_promotion(e, raw_params, elapsed_s):
        return _lane_segment_ok_python(e, t, *raw_params, elapsed_s=elapsed_s, stop_mask=stop_mask)
    t = np.require(t, dtype=float, requirements="CA")
    values = [np.asarray(p, float) for p in raw_params]
    mask = np.asarray(False if stop_mask is None else stop_mask, bool)
    if t.ndim != 1 or mask.ndim > 2 or any(p.shape[1:] not in ((), (1,)) for p in values):
        raise ValueError("expected a time vector and scalar or column lane parameters")
    shape = np.broadcast_shapes(mask.shape[:-1], *(p.shape[:1] for p in values))
    n = shape[0] if shape else 1
    mask = np.broadcast_to(mask, (n, max(0, len(t)-1)))
    params = np.empty((n, len(values)), float)
    for i, p in enumerate(values):
        params[:, i] = p.reshape(-1)
    lib = _native_kernel._library() if _c99_eligible.get() else None
    if lib is None:
        columns = (params[:, i:i+1] for i in range(params.shape[1]))
        result = _lane_segment_ok_python(e, t, *columns, elapsed_s=elapsed_s,
                                         stop_mask=None if stop_mask is None else mask)
    else:
        result, boundary_rows = np.ones(n, bool), np.zeros(n, bool)
        if len(t) > 1:
            arm = hypot(e.box_offset_x, e.box_offset_y) + .5 * hypot(e.length, e.width)
            clock_checks = np.empty((n, 2), np.intp)
            if lib.hc_lane_segment_ok(
                    n, len(t), t, params, mask, *mask.strides, e.length, e.width, e.box_offset_x,
                    e.box_offset_y, e.box_yaw_rad, e.psi0, e.y_min, e.y_max,
                    max(e.pos_margin_y, e.lateral_tracking_margin_m), arm, e.max_decel,
                    e.side_blocked, elapsed_s, result, boundary_rows, clock_checks):
                raise MemoryError("lane profile")
            # A negative index requires a full replay. For clock-only
            # boundaries, verify the clipped residual and both inclusive
            # midpoint comparisons directly with NumPy on the shared grid.
            midpoint, side = clock_checks.T
            clock_only = boundary_rows & (midpoint >= 0)
            if clock_only.any():
                cutoff = max(_FOLLOWER_DT, _HEADING_DECAY_S - elapsed_s)
                if not e.psi0 or not _residual_heading(e, t[t >= cutoff], elapsed_s).any():
                    boundary_rows[clock_only] = False
                    rows = np.flatnonzero(midpoint > 0)
                    if rows.size:
                        u = (t[midpoint[rows] - 1] - params[rows, 0]) / params[rows, 1]
                        boundary_rows[rows] = np.sign(u - .5) != side[rows]
        # A shared clock can put many rows on the same branch boundary.
        # Recheck them in one batch using the original NumPy operations.
        if boundary_rows.any():
            columns = params[boundary_rows].T[:, :, None]
            result[boundary_rows] = _lane_segment_ok_python(
                e, t, *columns, elapsed_s=elapsed_s, stop_mask=None if stop_mask is None else mask[boundary_rows])
    return result if shape else result[0]


def _lane_segment_ok_python(e, t, start, duration, origin, shift, speed, accel=0., dv=0.,
                            *, elapsed_s=0., stop_mask=None, brake_gain=None, long_jerk=None):
    """Certify the oriented box on every closed time interval of a lateral quintic.

    Times are relative to the observation. Speed starts at the first grid
    point, before subtracting dv*Q. The last axis is always the time axis.
    """
    u = np.clip((t - start) / duration, 0., 1.)
    q = _quintic(u)
    slope = 30. * (u * (1. - u))**2
    linear = speed + accel * (t - t[..., :1])
    j = e.j_max if long_jerk is None else long_jerk
    drop = (dv*q if brake_gain is None else
            braking_profile.trapezoid_drop(t - start, dv, brake_gain, j))
    psi = np.arctan2(shift * slope / duration, np.maximum(1., linear - drop))
    if e.psi0:
        residual = _residual_heading(e, t, elapsed_s)
        psi += residual
    sin_yaw, cos_yaw = np.sin(psi), np.cos(psi)
    offset = origin + shift*q
    centre = offset + e.box_offset_x * sin_yaw + e.box_offset_y * cos_yaw
    if e.box_yaw_rad:
        yaw = psi + e.box_yaw_rad
        sin_yaw, cos_yaw = np.sin(yaw), np.cos(yaw)
    radius = .5 * (e.length * abs(sin_yaw) + e.width * abs(cos_yaw))
    margin = np.minimum(e.y_max - centre, centre - e.y_min) - radius

    # Exact maxima of Q' and |Q''| on each interval occur at its endpoints
    # or the enclosed stationary points, including clipped holds.
    lo, hi = u[..., :-1], u[..., 1:]
    peak = np.maximum(slope[..., :-1], slope[..., 1:])
    peak = np.where((lo <= .5) & (hi >= .5), 1.875, peak) / duration
    curvature = abs(60. * u * (1. - u) * (1. - 2.*u))
    bend = np.maximum(curvature[..., :-1], curvature[..., 1:])
    a = .5 * (1. - 1./sqrt(3))
    critical = ((lo <= a) & (hi >= a)) | ((lo <= 1.-a) & (hi >= 1.-a))
    bend = np.where(critical, 10./sqrt(3), bend) / duration**2

    # Q is nondecreasing. Bound both terms in d/dt atan2(d_dot, v).
    v_min = np.maximum(1., np.minimum(linear[..., :-1], linear[..., 1:]) - drop[..., 1:])
    if brake_gain is None:
        decel = dv*peak
    else:
        # Clamp the peak to the interval. This covers the ramp/hold corner
        # even when it lies strictly between two lane grid nodes.
        ramp, _, _ = braking_profile.trapezoid_times(dv, brake_gain, j)
        z = np.clip(ramp, t[..., :-1] - start, t[..., 1:] - start)
        decel = braking_profile.trapezoid_decel(z, dv, brake_gain, j)
    v_rate = np.maximum(abs(accel), abs(accel - decel))
    d_rate = abs(shift) * peak
    yaw_rate = (abs(shift) * bend + d_rate * v_rate / v_min) / v_min
    if e.psi0:
        remaining = max(_FOLLOWER_DT, _HEADING_DECAY_S - elapsed_s)
        scale = remaining / _HEADING_DECAY_S
        # The scaled residual's largest slope is at the point nearest u=.5.
        z = np.maximum(0., remaining - t) / _HEADING_DECAY_S
        u_peak = np.clip(.5, z[..., 1:], z[..., :-1])
        yaw_rate += (abs(e.psi0) * 30. * (u_peak*(1.-u_peak))**2
                     / (_HEADING_DECAY_S * _quintic(scale)))
    # Each corner travels at most this far from its nearest endpoint.
    # The rotation radius includes both offsets, the width and any box yaw.
    arm = hypot(e.box_offset_x, e.box_offset_y) + .5 * hypot(e.length, e.width)
    between = .5 * np.diff(t) * (d_rate + arm * yaw_rate)
    eps = max(e.pos_margin_y, e.lateral_tracking_margin_m)
    fits = np.minimum(margin[..., :-1], margin[..., 1:]) - eps - between >= -_ROUND_OFF_M
    if stop_mask is not None:
        # An override at ANY instant cancels the shift. Enclose every
        # possible switch pose and speed in each closed interval, including
        # deadlines between grid points, then brake with no further Q motion.
        v_max = np.maximum(linear[..., :-1], linear[..., 1:]) - drop[..., :-1]
        angle = np.arctan2(d_rate, v_min)
        direction = shift
        if e.psi0:
            angle += abs(residual[..., :-1])
            direction = np.where((shift * e.psi0 < 0.) & (residual[..., :-1] != 0.), 0., shift)
        low = np.minimum(offset[..., :-1], offset[..., 1:])
        high = np.maximum(offset[..., :-1], offset[..., 1:])
        fits &= ~np.asarray(stop_mask) | _stop_envelope_ok(e, low, high, v_max, angle, direction)
    return fits.all(axis=-1)


def _lane_return_ok(e, T, end, speed, *, elapsed_s=0., stop_mask=None):
    recovery = e.recovery_duration_s
    t = np.linspace(T, T + recovery, ceil(recovery / _SENSOR_PERIOD) + 1)
    final_heading = _residual_heading(e, T + recovery, elapsed_s)
    return (_lane_segment_ok(e, t, T, recovery, end, -end, speed,
                             elapsed_s=elapsed_s, stop_mask=stop_mask)
            & (abs(final_heading) <= .03))


def _lane_stop_mask(start, brake_at):
    # A delayed request preempted before activation has no shift to cancel.
    # Its entire nominal twin still needs lane and recovery clearance.
    return (start <= 0.) | (brake_at > start + 1.e-12)


def _lane_paths_ok(e, T, start, duration, origin, lat, dv, brake_at, *, elapsed_s=0.,
                   brake_gain=None, ramp_capacity=None, long_jerk=None):
    """Certify the benign twin and every emergency transition on the same clock."""
    active = True if brake_at is None else _lane_stop_mask(start, brake_at[:, None])
    # Even a completed preparation must certify the current pose at t=0.
    t = np.linspace(0., T, max(1, ceil(T / _SENSOR_PERIOD)) + 1)
    if brake_gain is not None:
        # The ABI accepts an emergency brake but assumes a quintic prefix.
        if ramp_capacity is None:
            ramp_capacity = braking_profile.preventive_brake_capacity(brake_gain, e.a0, e.max_decel)
        e = replace(e, max_decel=brake_gain)
        saturated = (1.875 * dv[:, 0] / duration[:, 0]) > ramp_capacity
    if brake_gain is None or not saturated.any():
        ok = _lane_segment_ok(e, t, start, duration, origin, lat, e.v0, e.a0, dv,
                              elapsed_s=elapsed_s, stop_mask=active)
    else:
        ok = np.empty(len(start), bool)
        ramp = dict(brake_gain=ramp_capacity, long_jerk=None if long_jerk is None else long_jerk[saturated])
        for rows, verify, options in ((~saturated, _lane_segment_ok, {}),
                                      (saturated, _lane_segment_ok_python, ramp)):
            if rows.any():
                ok[rows] = verify(e, t, start[rows], duration[rows], origin[rows], lat[rows],
                                  e.v0, e.a0, dv[rows], elapsed_s=elapsed_s,
                                  stop_mask=True if brake_at is None else active[rows], **options)
    end = origin + lat
    speed = e.v0 + e.a0*T - dv
    if brake_gain is not None and len(end) > 1:
        # Delays and duration fractions often reach identical terminal poses.
        # The recovery is a fresh quintic; only these three inputs vary by row.
        masks = np.broadcast_to(active, end.shape)
        rows, inverse = _binary_rows(np.column_stack((end, speed, masks)))
        ok &= _lane_return_ok(e, T, end[rows], speed[rows], elapsed_s=elapsed_s,
                              stop_mask=masks[rows])[inverse]
    else:
        ok &= _lane_return_ok(e, T, end, speed, elapsed_s=elapsed_s, stop_mask=active)
    if brake_at is not None:
        canceled = ~active[:, 0]
        if canceled.any():
            r = brake_at[canceled, None]
            v = np.maximum(e.v0, e.v0 + e.a0*r)
            ok[canceled] &= _straight_stop_ok(e, 0., origin[canceled], v, r)
        # An override later than T may coast at the completed offset before
        # braking. All earlier switches are covered by the interval check.
        late = brake_at > T
        if late.any():
            ok[late] &= _straight_stop_ok(e, T, end[late], speed[late], brake_at[late, None],
                                          elapsed_s=elapsed_s)
    return ok


def _actual_lane_and_recovery_ok(scene, p, *, r=None, rolling=True):
    """Project the oriented box through preparation, STOP and benign return."""
    e, T = scene.ego, scene.T
    if e.lane_verifier_version == "legacy":
        return _on_road(e, e.y0 + np.minimum(p.lat, 0.), e.y0 + np.maximum(p.lat, 0.))
    # A straight brake requests no lateral authority. Keep it available up
    # to the physical lane edge, even without a validated geometry packet.
    straight = p.lat == 0.
    ok = straight & (e.y_min + .5*e.width - _ROUND_OFF_M <= e.y0
                     <= e.y_max - .5*e.width + _ROUND_OFF_M)
    if not e.lane_geometry_valid or straight.all():
        return ok

    recovery = e.recovery_duration_s
    moving = ~straight & _lateral_limits_ok(e.y0 + p.lat, recovery, e.j_max)
    if not moving.any():
        return ok
    lat = p.lat[moving, None]
    brake_at = None
    if not rolling and r is not None:
        brake_at = np.broadcast_to(r, p.lat.shape)[moving]
    ok[moving] = _lane_paths_ok(e, T, p.start[moving, None], p.duration[moving, None],
                                np.full_like(lat, e.y0), lat, p.dv[moving, None], brake_at,
                                brake_gain=p.brake_gain, ramp_capacity=p.ramp_capacity,
                                long_jerk=None if p.long_jerk is None else p.long_jerk[moving, None])
    return ok


def recovery_lane_ok(ego: KinematicEnvelope) -> bool:
    """Recheck a handoff from the current pose, including braking to rest."""
    if ego.lane_verifier_version != "actual_v1":
        return True
    return bool(ego.lane_geometry_valid and _lateral_limits_ok(ego.y0, ego.recovery_duration_s, ego.j_max)
                and _lane_return_ok(ego, 0., ego.y0, ego.v0, stop_mask=True)
                and _straight_stop_ok(ego, 0., ego.y0, ego.v0))


def _committed_lane_ok(ego, T, contract, elapsed_s, initial_y, *, initial_accel=0.,
                       override_s=None, continuation_mode="STOP", conditional_recovery=False, scene=None,
                       use_executable_profile: bool = False, front_stop_decel: float | None = None):
    if ego.lane_verifier_version != "actual_v1" or not contract.lateral:
        return True
    if not ego.lane_geometry_valid or not isfinite(elapsed_s) or elapsed_s < 0. or not isfinite(initial_y):
        return False
    # Keep the owned clock. Subtract the part of the reference already
    # present in the measured position, speed, acceleration and heading.
    duration = T * contract.duration_fraction
    u = min(1., elapsed_s / duration)
    q = _quintic(u)
    rate = 30. * (u * (1. - u))**2 / duration
    lat, dv = contract.lateral, contract.delta_v
    drop, decel = dv*q, dv*rate
    gain = _front_brake(ego, front_stop_decel) if use_executable_profile else ego.max_decel
    capacity = braking_profile.preventive_brake_capacity(gain, initial_accel, ego.max_decel)
    long_jerk = None
    if gain < ego.max_decel and 1.875 * dv / duration > capacity:
        horizon = braking_profile.authorized_profile_horizon(dv, duration, capacity, ego.j_max, max_decel=ego.max_decel)
        long_jerk = braking_profile.trapezoid_jerk(dv, duration, capacity, ego.j_max, horizon)
        if not isfinite(long_jerk):
            return False
        drop = braking_profile.trapezoid_drop(elapsed_s, dv, capacity, long_jerk)
        decel = braking_profile.trapezoid_decel(elapsed_s, dv, capacity, long_jerk)
    suffix = replace(ego, v0=ego.v0 + drop, a0=ego.a0 + decel,
                     psi0=ego.psi0 - atan2(lat*rate, max(1., ego.v0)))
    # Cover both the absolute target and the suffix from the observed
    # position under tracking lag. Either can be closer to a boundary.
    origin = np.array([[initial_y], [ego.y0 - lat*q]])
    remaining = max(0., T - elapsed_s)
    if not _lateral_limits_ok(origin + lat, ego.recovery_duration_s, ego.j_max).all():
        return False

    # Use the same acceleration cap and STOP clock as the contact checks.
    # Immediate braking applies when the owned deadline has already arrived.
    brake_at = None
    if continuation_mode == "STOP":
        if scene is not None:
            profile = _committed_suffix(scene, contract, elapsed_s, initial_accel, override_s,
                                        continuation_mode, conditional_recovery,
                                        use_executable_profile=use_executable_profile,
                                        front_stop_decel=front_stop_decel)
            if profile is None:
                return False
            committed, _, switches, _, _ = profile
            suffix = replace(suffix, a0=committed.ego.a0)
            switch = switches[1]
        else:
            # Loss of the front locus cannot postpone the original deadline.
            switch = 0. if override_s is None else max(0., override_s - elapsed_s)
            if not isfinite(switch):
                return False
            suffix = replace(suffix, a0=min(initial_accel, suffix.a0))
            _, speed = _prefix(suffix, remaining, -elapsed_s, duration, dv, switch,
                               use_executable_profile=use_executable_profile, front_stop_decel=front_stop_decel,
                               ramp_capacity=capacity, long_jerk=long_jerk)
            if speed < 0.:
                return False
        brake_at = np.full(len(origin), switch)
    return bool(_lane_paths_ok(suffix, remaining, np.full_like(origin, -elapsed_s),
                               np.full_like(origin, duration), origin, np.full_like(origin, lat),
                               np.full_like(origin, dv), brake_at, elapsed_s=elapsed_s,
                               brake_gain=gain if gain < ego.max_decel else None, ramp_capacity=capacity,
                               long_jerk=None if long_jerk is None else np.full_like(origin, long_jerk)).all())


def committed_lane_ok(scene: SceneGeometry, contract: PreventiveContract,
                      elapsed_s: float, initial_y: float, *, initial_accel: float = 0.,
                      override_s: float | None = None, continuation_mode: str = "STOP",
                      conditional_recovery: bool = False, use_executable_profile: bool = False,
                      front_stop_decel: float | None = None) -> bool:
    """Certify the remaining owned shift and return against current lane geometry."""
    return _committed_lane_ok(scene.ego, scene.T, contract, elapsed_s, initial_y,
                              initial_accel=initial_accel, override_s=override_s,
                              continuation_mode=continuation_mode, conditional_recovery=conditional_recovery,
                              scene=scene, use_executable_profile=use_executable_profile,
                              front_stop_decel=front_stop_decel)


def _prefix(e, T, start, duration, dv, t, *, use_executable_profile: bool = False,
            front_stop_decel: float | None = None, ramp_capacity=None, long_jerk=None):
    """Return position and speed before the emergency branch, including coasting."""
    x = t - start
    u = np.clip(x / duration, 0., 1.)
    integral = duration * u**4 * (2.5 + u * (-3 + u)) + np.maximum(x - duration, 0.)
    if np.any(start < 0.):
        # A suffix's clock is shifted, but its position origin is the current
        # measured ego centre. Remove the integral already travelled.
        u0 = np.clip(-start / duration, 0., 1.)
        integral -= duration * u0**4 * (2.5 + u0 * (-3 + u0)) + np.maximum(-start - duration, 0.)
    h = np.minimum(t, T)
    loss = dv * integral
    drop = dv * _quintic(u)
    if use_executable_profile and front_stop_decel is not None:
        gain = _front_brake(e, front_stop_decel)
        capacity = ramp_capacity if ramp_capacity is not None else braking_profile.preventive_brake_capacity(
            gain, e.a0, e.max_decel)
        saturated = (gain < e.max_decel) & (1.875 * dv / duration > capacity)
        if np.any(saturated):
            j = long_jerk
            if j is None:
                horizon = braking_profile.authorized_profile_horizon(dv, duration, capacity, e.j_max, max_decel=e.max_decel)
                j = braking_profile.trapezoid_jerk(dv, duration, capacity, e.j_max, horizon)
                j = np.where(saturated & np.isfinite(j), j, e.j_max)
            loss_sat = braking_profile.trapezoid_integrated_drop(x, dv, capacity, j)
            if np.any(start < 0.):
                loss_sat -= braking_profile.trapezoid_integrated_drop(-start, dv, capacity, j)
            loss = np.where(saturated, loss_sat, loss)
            drop = np.where(saturated, braking_profile.trapezoid_drop(x, dv, capacity, j), drop)
    return (e.v0 * t + e.a0 * h * (t - .5*h) - loss,
            e.v0 + e.a0 * h - drop)


def _profile_prefix(scene, p, t, idx=np.s_[:]):
    return _prefix(scene.ego, scene.T, p.start[idx], p.duration[idx], p.dv[idx], t,
                   use_executable_profile=p.saturated is not None, front_stop_decel=p.brake_gain,
                   ramp_capacity=p.ramp_capacity, long_jerk=p.ramp_jerk(scene.ego.j_max, idx))


def _minimum_speed(scene, p):
    e = scene.ego
    # For positive base acceleration the speed minimum may precede T.
    v_min = np.minimum(e.v0, e.v0 + e.a0 * scene.T - p.dv)
    if e.a0 > 0:
        u = .5 * (1 + np.sqrt(1 - np.sqrt(np.minimum(1., e.a0 / np.maximum(p.peak, e.a0)))))
        v = e.v0 + e.a0 * (p.start + u*p.duration) - p.dv * _quintic(u)
        if p.saturated is not None:
            # At the descending ramp's a=0 crossing the remaining speed
            # reduction is a0²/(2*j). The other minimum is the initial speed.
            j = p.ramp_jerk(e.j_max)
            offset = np.minimum(p.peak, e.a0) / j
            t = p.start + p.completion - offset
            v = np.where(p.saturated, e.v0 + e.a0*t - p.dv + .5*j*offset**2, v)
        v_min = np.minimum(v_min, v)
    return v_min


def _dynamics(scene, p, *, r, rolling, requested=None, road=None):
    proposal = requested or p
    if road is None:
        road = _actual_lane_and_recovery_ok(scene, proposal, r=r, rolling=rolling)
    return road, _profile_dynamics(scene, p, proposal)


def initiation_dynamics_ok(scene, contract, front_stop_decel):
    """Check a nominal routing choice on the executable, immediate-start clock."""
    p = _profiles((GRID[0], contract), (0.,), scene.T, scene.ego.sigma, None)
    actual = _executable_profiles(p, scene.ego, front_stop_decel, True)
    return bool(_profile_dynamics(scene, actual, p)[1])


def _profile_dynamics(scene, p, proposal):
    e = scene.ego
    v_min = _minimum_speed(scene, p)
    dynamics = ((v_min >= 0.) & (e.a0 <= e.max_accel)
                & (e.a0 - p.peak >= -(p.brake_gain or e.max_decel)) & (p.jerk <= e.j_max))
    if p.saturated is not None:
        dynamics &= p.completion <= p.authorized_horizon + 1.e-12
    if e.lane_verifier_version == "actual_v1":
        dynamics &= _lateral_limits_ok(proposal.lat, proposal.duration, e.j_max)
    return dynamics


def _reveals(scene, p):
    """First clear line of sight on the common 50 Hz sensor clock.

    Clip the ray to both longitudinal faces of the occluder. Only the
    pre-observation trajectory is used. A still-hidden target after the
    bounded sensor search is unresolved, never evidence of clearance.
    """
    return _visibility_times(scene, len(p.dv), lambda rows, t: _visible(scene, p, rows, t))


def _visibility_times(scene, count, visible):
    """Search the same 50 Hz clock for initial and owned banks."""
    o = scene.obstacle
    # Compare the actual epoch to the onset so that e.g. .14/.02 just
    # above seven does not push an on-clock observation back one frame.
    tick = int(o.t_onset / _SENSOR_PERIOD)
    if tick * _SENSOR_PERIOD < o.t_onset:
        tick += 1
    if scene.occluder is None:
        t = tick * _SENSOR_PERIOD
        return np.full(count, t if t <= o.t_clear else inf)
    result = np.full(count, inf)
    pending = np.arange(len(result))
    # Keep the common short sightline query small. Later frames are
    # computed only for policies whose rays were blocked in every frame.
    for first in range(0, 1501, 64):
        t = np.arange(tick + first, tick + min(first + 64, 1501)) * _SENSOR_PERIOD
        t = t[t <= o.t_clear]
        if not len(t):
            break
        clear = visible(pending, t)
        seen = clear.any(axis=1)
        result[pending[seen]] = t[clear.argmax(axis=1)[seen]]
        pending = pending[~seen]
        if not len(pending):
            break
    return result


def _visible(scene, p, idx, t):
    e = scene.ego
    start, length = p.start[idx, None], p.duration[idx, None]
    x, _ = _profile_prefix(scene, p, t, (idx, None))
    y = e.y0 + p.lat[idx, None] * _quintic(np.clip((t-start)/length, 0., 1.))
    return _clear_sightlines(scene, x, y, t)


def _clear_sightlines(scene, x, y, t):
    o, box = scene.obstacle, scene.occluder
    target_x = .5 * (o.s_lo + o.s_hi)
    target_y = .5 * (o.y_lo + o.y_hi) + o.v_y * (t - o.t_onset)
    # The sight segment, parameterized by u in [0, 1], must intersect
    # both box slabs at the same u. Handle vertical rays explicitly.
    dx = target_x - x
    slope = np.where(dx == 0, 1., dx)
    u1, u2 = (box.s_lo - x) / slope, (box.s_hi - x) / slope
    left = np.where(dx == 0, 0., np.maximum(0., np.minimum(u1, u2)))
    right = np.where(dx == 0, 1., np.minimum(1., np.maximum(u1, u2)))
    y1, y2 = y + left * (target_y - y), y + right * (target_y - y)
    clear = ((left > right) | (np.minimum(y1, y2) > box.y_hi)
             | (np.maximum(y1, y2) < box.y_lo)
             | ((dx == 0) & ((x < box.s_lo) | (x > box.s_hi))))
    return clear


def recompute_reveal_time(scene: SceneGeometry, contract: PreventiveContract = GRID[0],
                          delay_s: float = 0., *, use_executable_profile: bool = False,
                          front_stop_decel: float | None = None) -> float:
    """First observable frame, or +inf for an exhausted visibility search."""
    grid = GRID[:1] if contract.contract_id == BASE else (GRID[0], contract)
    delays = (0., delay_s) if delay_s else (0.,)
    p = _profiles(grid, delays, scene.T, scene.ego.sigma, None)
    return float(_reveals(scene, _executable_profiles(p, scene.ego, front_stop_decel, use_executable_profile))[-1])


def _projected_box_faces(e, *, residual=None, low=0., high=0., speed=1.):
    """Padded (rear, front, left, right) faces for a scalar suffix or a policy bank.

    The measured heading includes the initial tangent. Bound the remaining
    tangent and decaying residual in each direction before rotating the box.
    """
    if e.lane_verifier_version != "actual_v1" or not e.lane_geometry_valid:
        x, y = .5 * e.length + e.pos_margin_s, .5 * e.width + e.pos_margin_y
        return -x, x, -y, y
    c, s = abs(cos(e.box_yaw_rad)), abs(sin(e.box_yaw_rad))
    x = .5 * (e.length*c + e.width*s)
    y = .5 * (e.width*c + e.length*s)
    maximum, tangent = (np.maximum, np.arctan2) if isinstance(speed, np.ndarray) else (max, atan2)
    angle = abs(e.psi0) if residual is None else maximum(
        tangent(maximum(0., -low), speed) + max(0., -residual),
        tangent(maximum(0., high), speed) + max(0., residual))
    # The bumper gap already accounts for the centre's longitudinal offset.
    # Bound |sin psi| by |psi| and 1 - cos psi by psi²/2 on the lateral axis.
    dy = angle * (abs(e.box_offset_x) + x) + .5 * angle**2 * abs(e.box_offset_y)
    x = maximum(.5 * e.length, x + angle * y) + e.pos_margin_s
    y += max(e.pos_margin_y, e.lateral_tracking_margin_m) + dy
    return -x, x, e.box_offset_y - y, e.box_offset_y + y


def _arrival_bounds(scene, p):
    """Initial quintics start at zero tangent, with a single signed rate peak."""
    e = scene.ego
    peak = 1.875 * p.lat / p.duration
    bounds = _projected_box_faces(e, residual=e.psi0, low=np.minimum(0., peak),
                                  high=np.maximum(0., peak), speed=np.maximum(1., _minimum_speed(scene, p)))
    return tuple(np.broadcast_to(face, p.lat.shape) for face in bounds)


def _longitudinal_faces(e, box, rows, bounds):
    if bounds is not None:
        return np.array([box.s_lo - bounds[1][rows], box.s_hi - bounds[0][rows]])
    pad = .5 * e.length + e.pos_margin_s
    return np.array([[box.s_lo - pad], [box.s_hi + pad]]).repeat(len(rows), axis=1)


def _lateral_windows(scene, p, o, bounds=None):
    """Return policy indices and all closed times of lateral overlap.

    Relative lateral velocity is l*30*u²*(1-u)²/L - v_y. Its at most two
    zeros split the quintic into monotone pieces. Retain every component.
    """
    e = scene.ego
    a, b, vy = o.t_onset, o.t_clear, o.v_y
    if bounds is None:
        pad = .5 * e.width + e.pos_margin_y + _ROUND_OFF_M
        lo, hi = o.y_lo - pad, o.y_hi + pad
    else:
        lo, hi = o.y_lo - bounds[3] - _ROUND_OFF_M, o.y_hi - bounds[2] + _ROUND_OFF_M
    final = e.y0 + p.lat
    # Often preparation is over before onset, or every footprint
    # intersects the lateral band throughout the remaining preparation.
    travel = vy * max(0., min(scene.T, b) - a)
    inside = (min(e.y0, final.min()) - max(0., travel) >= (lo if bounds is None else lo.max())
              and max(e.y0, final.max()) - min(0., travel) <= (hi if bounds is None else hi.min()))
    if a >= scene.T or inside:
        if vy:
            t1, t2 = a + (final - lo) / vy, a + (final - hi) / vy
            first = np.maximum(a, np.minimum(t1, t2))
            last = np.minimum(b, np.maximum(t1, t2))
        else:
            first = np.where((lo <= final) & (final <= hi), a, inf)
            last = np.full_like(final, b)
        idx = np.flatnonzero((first <= last) & np.isfinite(first))
        return idx, first[idx], last[idx]

    # Past T only the actor moves. Replace an infinite endpoint during
    # root finding, then restore it for persistent stationary occupancy.
    end = max(a, scene.T)
    if vy:
        end = max(end, a + max(((final - lo) / vy).max(), ((final - hi) / vy).max()) + 1)
    end = min(b, end)
    rate = vy * p.duration / np.where(p.lat == 0., 1., 30*p.lat)
    half = .5 * np.sqrt(1 - np.sqrt(np.clip(16*rate, 0., 1.)))
    start, L = p.start, p.duration
    edges = np.array([np.full_like(L, a), start, start + (.5-half)*L,
                      start + (.5+half)*L, start + L, np.full_like(L, end)])
    edges = np.clip(edges, a, end)
    y = e.y0 + p.lat * _quintic(np.clip((edges-start)/L, 0., 1.)) - vy*(edges-a)
    low, high = np.minimum(y[:-1], y[1:]), np.maximum(y[:-1], y[1:])
    k, i = np.nonzero((low <= hi) & (high >= lo) &
                      ((edges[:-1] < edges[1:]) | (a == end)))
    left, right = edges[k, i], edges[k+1, i]
    y1, y2 = y[k, i], y[k+1, i]
    rising = y1 < y2

    def crossing(target, outside, default, entering):
        if not outside.any():
            return default
        j = i[outside]
        l, h = left[outside], right[outside]
        up, z = rising[outside], target[outside]
        # Linear coast and hold segments have an exact inverse.
        curved = (k[outside] != 0) & (k[outside] != 4) & (p.lat[j] != 0.)
        t = l + (z-y1[outside]) * (h-l) / (y2[outside]-y1[outside])
        if curved.any():
            j = j[curved]
            l, h, up, z = l[curved], h[curved], up[curved], z[curved]
            s, d, offset = start[j], L[j], p.lat[j]
            for _ in range(42):
                mid = .5 * (l + h)
                value = e.y0 + offset * _quintic((mid-s)/d) - vy*(mid-a)
                before = (value < z) == up
                l, h = np.where(before, mid, l), np.where(before, h, mid)
            t[curved] = l if entering else h
        out = default.copy()
        out[outside] = t
        return out

    if bounds is not None:
        lo, hi = lo[i], hi[i]
    first = crossing(np.where(rising, lo, hi), (y1 < lo) | (y1 > hi), left, True)
    last = crossing(np.where(rising, hi, lo), (y2 < lo) | (y2 > hi), right, False)
    if not vy:
        last[last == end] = b
    return i, first, last


class _FrontWindows(NamedTuple):
    """Visible, hidden, then solid rows. Only hidden rows have a pass restriction."""

    rows: np.ndarray
    first: np.ndarray
    last: np.ndarray
    faces: np.ndarray
    n_hazard: int
    n_visible: int
    hidden_sweeps: tuple[CorridorObstacle, ...]


def _arrival_windows(scene, p, sweeps, bounds=None):
    """Solve both faces of all monotone lateral crossings in a single batch.

    In the V3 grid the crossing speeds dominate every shift rate. Bound the
    root error by the residual divided by the minimum relative speed. Slower
    or stationary sweeps use the general solver for all connected components.
    """
    e = scene.ego
    vy = np.array([o.v_y for o in sweeps])[:, None]
    min_rate = abs(vy) - 1.875 * abs(p.lat) / p.duration
    if min_rate.min() <= 0.:
        return None
    onset = np.array([o.t_onset for o in sweeps])[:, None]
    end = np.array([o.t_clear for o in sweeps])[:, None]
    if bounds is None:
        bounds = _arrival_bounds(scene, p)
    faces = np.array([(o.y_lo, o.y_hi) for o in sweeps]).T[:, :, None]
    faces = faces - np.array([bounds[3], bounds[2]])[:, None, :]
    faces[0] -= _ROUND_OFF_M
    faces[1] += _ROUND_OFF_M
    roots = onset + (e.y0 - faces) / vy
    for _ in range(6):
        u = np.clip((roots - p.start) / p.duration, 0., 1.)
        residual = e.y0 + p.lat * _quintic(u) - faces - vy * (roots - onset)
        rate = p.lat * 30. * u**2 * (1. - u)**2 / p.duration - vy
        roots = roots - residual / rate
    u = np.clip((roots - p.start) / p.duration, 0., 1.)
    error = (abs(e.y0 + p.lat * _quintic(u) - faces - vy * (roots - onset)) + 1.e-13) / min_rate
    first = np.maximum(onset, (roots - error).min(axis=0))
    last = np.minimum(end, (roots + error).max(axis=0))
    h, i = np.nonzero(first <= last)
    distance = np.array([(o.s_lo, o.s_hi) for o in sweeps]).T
    return i, first[h, i], last[h, i], distance[:, h] - np.array([bounds[1][i], bounds[0][i]])


def _front_windows(scene, p, *, connected=False, overlaps=None, hidden_sweeps=()):
    """Closed overlap intervals and padded longitudinal faces for each solid."""
    bounds = _arrival_bounds(scene, p) if hidden_sweeps else None

    def overlap(obstacle):
        if overlaps is None:
            i, first, last = _lateral_windows(scene, p, obstacle, bounds)
        else:
            # Both branches have the same effective lateral requests. Join
            # the raw intervals only for the rolling continuation.
            if obstacle not in overlaps:
                overlaps[obstacle] = _lateral_windows(scene, p, obstacle, bounds)
            i, first, last = overlaps[obstacle]
        if not (connected or hidden_sweeps) or not len(i):
            return i, first, last
        # The root solver partitions at changes of lateral monotonicity.
        # Join touching pieces of the same obstacle before measuring the
        # swept clearance so the margin is independent of the other rows.
        order = np.lexsort((first, i))
        i, first, last = i[order], first[order], last[order]
        starts = np.flatnonzero(np.r_[True, (i[1:] != i[:-1]) | (first[1:] > last[:-1])])
        return i[starts], first[starts], np.maximum.reduceat(last, starts)

    windows = []
    n_visible = 0
    if not hidden_sweeps or scene.occluder is None:
        o = scene.obstacle
        i, first, last = overlap(o)
        n_visible = len(i) if scene.occluder is None else 0
        if not scene.solids and not hidden_sweeps:
            pad = .5 * scene.ego.length + scene.ego.pos_margin_s
            faces = np.array([[o.s_lo - pad], [o.s_hi + pad]])
            return _FrontWindows(i, first, last, faces, len(i), n_visible, ())
        windows.append((i, first, last, _longitudinal_faces(scene.ego, o, i, bounds)))
    if hidden_sweeps:
        arrivals = overlaps.get(hidden_sweeps) if overlaps is not None else None
        if arrivals is None:
            arrivals = _arrival_windows(scene, p, hidden_sweeps, bounds)
            if overlaps is not None:
                overlaps[hidden_sweeps] = arrivals
        if arrivals is not None:
            windows.append(arrivals)
        else:
            for box in hidden_sweeps:
                j, entry, departure = overlap(box)
                windows.append((j, entry, departure, _longitudinal_faces(scene.ego, box, j, bounds)))
    # Keep the solid windows after the hazard windows to reuse their exact
    # swept intervals in the benign twin, where only the hazard is absent.
    n_hazard = sum(len(w[0]) for w in windows)
    for box in scene.solids:
        solid = CorridorObstacle(box.s_lo, box.s_hi, box.y_lo, box.y_hi)
        j, entry, departure = overlap(solid)
        windows.append((j, entry, departure, _longitudinal_faces(scene.ego, box, j, bounds)))
    return _FrontWindows(*(np.concatenate(parts, axis=-1) for parts in zip(*windows)),
                         n_hazard, n_visible, hidden_sweeps)


def _stop_windows(scene, p, r, nominal):
    """Never credit a canceled shift with avoiding a front overlap after the switch."""
    e = scene.ego
    if e.lane_verifier_version != "actual_v1":
        return nominal
    interrupted = (p.lat != 0.) & (r < p.start + p.duration)
    if not interrupted.any():
        return nominal

    # The stop certificate contains every corner within the lane. Reserve
    # that band from r for interrupted shifts, retaining the exact nominal
    # prefix and keeping this extra occupancy out of the benign twin.
    i, first, last, faces, n_hazard, n_visible, hidden_sweeps = nominal
    arrays = (i, first, last, np.broadcast_to(faces, (2, len(i))))
    hazards = [tuple(a[..., :n_hazard] for a in arrays)]
    solids = [tuple(a[..., n_hazard:] for a in arrays)]
    bounds = _arrival_bounds(scene, p) if hidden_sweeps else None
    primary = () if hidden_sweeps and scene.occluder is not None else (scene.obstacle,)
    for k, box in enumerate((*primary, *hidden_sweeps, *scene.solids)):
        hazard = k < len(primary) + len(hidden_sweeps)
        begin, end = (box.t_onset, box.t_clear) if hazard else (0., inf)
        if hazard and box.v_y:
            a = begin + (e.y_min - box.y_hi) / box.v_y
            b = begin + (e.y_max - box.y_lo) / box.v_y
            begin, end = max(begin, min(a, b)), min(end, max(a, b))
        elif box.y_hi < e.y_min or box.y_lo > e.y_max:
            continue
        entry = np.maximum(begin, r)
        j = np.flatnonzero(interrupted & (entry <= end))
        if not len(j):
            continue
        window = (j, entry[j], np.full(len(j), end), _longitudinal_faces(e, box, j, bounds))
        if hazard:
            if k < len(primary):
                hazards.insert(0, window)
                if scene.occluder is None:
                    n_visible += len(j)
            else:
                hazards.append(window)
            n_hazard += len(j)
        else:
            solids.append(window)
    return _FrontWindows(*(np.concatenate(parts, axis=-1) for parts in zip(*hazards, *solids)),
                         n_hazard, n_visible, hidden_sweeps)


def _benign_hits(scene, p, windows, positions):
    """Sweep the unbraked continuation through every stationary solid."""
    i, first, last, faces, start, _, _ = windows
    hit = np.zeros(len(p.dv), bool)
    if start == len(i):
        return hit
    i, first, last = i[start:], first[start:], last[start:]
    near, far = faces[:, start:]
    x0 = positions(i, first)
    end = p.preparation_end(scene.T)[i] if p.completion is not None else scene.T
    x1 = positions(i, np.minimum(last, end))
    # After completion the benign reference coasts along its final heading.
    moving = scene.ego.v0 + scene.ego.a0 * scene.T - p.dv[i] > 0.
    x1 = np.where(np.isinf(last) & moving, inf, x1)
    overlap = (x0 <= far + _ROUND_OFF_M) & (x1 >= near - _ROUND_OFF_M)
    hit[i[overlap]] = True
    return hit


def _complement(forbidden):
    """Closed representable speed components. Touching the obstacle is unsafe."""
    allowed = []
    left = 0.
    for lo, hi in boundary.interval_union(forbidden):
        if lo > left:
            allowed.append((left, nextafter(lo, -inf)))
        left = nextafter(hi, inf)
    if left < inf:
        allowed.append((left, inf))
    return tuple(allowed)


def _front_brake(ego, front_stop_decel: float | None) -> float:
    """Lower end of the front braking interval, bounded by full braking."""
    if front_stop_decel is None:
        return ego.max_decel
    if not isfinite(front_stop_decel) or front_stop_decel <= 0.:
        raise ValueError("front_stop_decel must be finite and positive")
    return min(front_stop_decel, ego.max_decel)


def _inverse_two_regime(distance, horizon, switch, br, full, threshold, uniform):
    """Invert v*switch + STOP travel at the near face, including finite windows."""
    elapsed = np.maximum(0., horizon - switch)
    low = boundary.inverse_speed(distance, horizon, full, switch)
    # Above threshold, a complete stop removes a constant distance from
    # the uniform-brake parabola. Solve its stationary root without cancellation.
    adjusted = distance + .5 * threshold**2 * (1./br - 1./full)
    offset = br * switch
    stopped = 2.*br*adjusted / (np.sqrt(offset**2 + 2.*br*adjusted) + offset)
    # At speed edge the transition occurs exactly at the window exit.
    # For a moving low-speed exit with w = edge - v, the distance shortfall
    # from that edge is horizon*w + (full-br)*w²/(2*br²).
    edge = threshold + br * elapsed
    shortfall = np.maximum(0., edge*horizon - .5*br*elapsed**2 - distance)
    moving = edge - 2.*shortfall / (horizon + np.sqrt(horizon**2 + 2.*(full-br)*shortfall/br**2))
    mixed = np.where(stopped <= edge - br*threshold/full, stopped, moving)
    return np.where(low <= threshold, low, np.where(uniform >= edge, uniform, mixed))


def _backward_front(scene, p, r, x, v, windows, *, front_stop_decel: float | None = None,
                    low_speed_brake_threshold_mps: float = 0.0, forbid_hidden_pass_before=False):
    """Invert both corridor faces, conditioned on each policy's reveal time.

    For t >= r write s(t) = x - v*r + displacement(v,t,b,r), v = v0 + c.
    Before r, s(t) is affine in v0. Each lateral window therefore excludes
    [yield threshold at exit, pass threshold at entry] in initial speed.
    The returned components concern front geometry alone, holding r fixed.
    """
    e = scene.ego
    windows = _stop_windows(scene, p, r, windows)
    i, first, last, distance, n_hazard, n_visible, _ = windows
    margin = np.full(len(r), inf)
    intervals = [((0., inf),)] * len(r)
    if not len(i):
        return margin, intervals
    t = np.array([last, first])
    br = weak = _front_brake(e, front_stop_decel)
    if br < e.max_decel:
        # The near face must clear the longest travel at exit. Passing
        # requires even the shortest travel at entry to clear the far face.
        # Use the same bounds in the inverse bands and the direct sweep.
        br = np.array([[br], [e.max_decel]])
    speed, switch, pos = v[i], r[i], x[i]
    net = distance - pos + speed * switch
    # At infinity the stopped branch is exact. A finite horizon long
    # enough to stop at the requested distance yields that same inverse.
    h = np.where(np.isinf(t), switch + np.sqrt(2*np.maximum(net, 0.)/br) + 1., t)
    h = np.where(h > 0, h, 1.)
    inv = boundary.inverse_speed(np.maximum(net, 0.), h, br, switch)
    u = np.clip(t-switch, 0., speed/br)
    s = pos + u*(speed - .5*br*u)
    if weak < e.max_decel and low_speed_brake_threshold_mps > 0.:
        inv[0] = _inverse_two_regime(np.maximum(net[0], 0.), h[0], switch, weak, e.max_decel,
                                     low_speed_brake_threshold_mps, inv[0])
        s[0] = pos + _stop_distance(speed, weak, e.max_decel, low_speed_brake_threshold_mps,
                                    elapsed=last - switch)
    cut = np.where(net < 0, -inf, inv + (e.v0 - speed))
    before = t < switch
    if before.any():
        prefix, _ = _profile_prefix(scene, p, np.minimum(t, switch), i)
        cut = np.where(before, e.v0 + (distance-prefix)/np.where(t > 0, t, 1.), cut)
        s = np.where(before, prefix, s)
    # At t=0 the position is independent of speed. Equality counts as contact.
    cut[0, (last == 0) & (distance[0] <= 0)] = -inf
    cut[0, (last == 0) & (distance[0] > 0)] = inf
    cut[1, (first == 0) & (distance[1] >= 0)] = inf
    cut[1, (first == 0) & (distance[1] < 0)] = -inf
    if forbid_hidden_pass_before:
        # No speed above the yield threshold can certify a hidden crossing.
        # The band builder maps +inf to the last representable speed.
        cut[1, n_visible:n_hazard] = inf
    clearance = _window_clearance(scene, windows, s[1], s[0], rolling=False,
                                  forbid_hidden_pass_before=forbid_hidden_pass_before)
    # A crossing can produce several forbidden bands for one policy.
    np.minimum.at(margin, i, clearance)
    if windows.hidden_sweeps and forbid_hidden_pass_before and not n_visible and n_hazard == len(i):
        # Every forbidden band is a half-line in a yield-only scene. Their
        # union starts at the smallest exit threshold. Keep the general
        # interval union whenever a visible, solid or pass-before row exists.
        limit = np.full(len(r), inf)
        np.minimum.at(limit, i, cut[0])
        blocked = limit <= e.v0
        margin[blocked] = np.minimum(0., margin[blocked])
        for idx, high in enumerate(limit.tolist()):
            if high < inf:
                intervals[idx] = ((0., nextafter(high, -inf)),) if high > 0. else ()
        return margin, intervals
    bands = {}
    for idx, lo, hi in zip(i.tolist(), cut[0].tolist(), cut[1].tolist()):
        if hi >= max(0., lo) and lo < inf:
            bands.setdefault(idx, []).append((max(0., lo), min(hi, float_info.max)))
    for idx, blocked in bands.items():
        intervals[idx] = _complement(blocked)
        if not any(lo <= e.v0 <= hi for lo, hi in intervals[idx]):
            margin[idx] = min(0., margin[idx])
    # An uncertified lateral window also invalidates the inverse speed bands.
    for idx in np.flatnonzero(margin == -inf):
        intervals[idx] = ()
    return margin, intervals


def _travel(v, b, rho, t):
    u = np.clip(t - rho, 0., v / b)
    return v * np.minimum(t, rho) + u * (v - .5*b*u)


def _usable_tick(t):
    """Round up to a decision epoch, keeping an exact on-clock input."""
    nearest = np.rint(t / _FOLLOWER_DT)
    return np.where(nearest * _FOLLOWER_DT >= t, nearest, nearest + 1.) * _FOLLOWER_DT


def _binary_rows(keys):
    # One opaque byte string per row avoids floating-point equality on the keys.
    records = keys.view((np.void, keys.strides[0])).ravel()
    _, unique, inverse = np.unique(records, return_index=True, return_inverse=True)
    return unique, inverse


def _longitudinal_rows(p, r=None, *, subset=None):
    """Index exact binary64 profiles, including signed zeros and STOP epochs."""
    columns = (p.start, p.duration, p.dv) if r is None else (p.start, p.duration, p.dv, r)
    if p.saturated is not None:
        # Shape and completion distinguish the executable from the requested clock.
        columns += (p.saturated, p.completion)
        if p.long_jerk is not None:
            columns += (p.long_jerk,)
    keys = np.column_stack(columns)
    if subset is not None:
        keys = keys[subset]
    unique, inverse = _binary_rows(keys)
    # Keep batch semantics for the in-place follower minima. All keys here
    # are identical, so the extra representative need not change inverse.
    if _SINGLE_ZERO_MODE != _ZERO_MODE and len(unique) == 1 and len(keys) > 1:
        unique = np.arange(2)
    return (unique if subset is None else subset[unique]), inverse


def _rolling_brake_evidence(scene, p):
    """First 20 Hz acceleration or speed-drop observation on each continuation."""
    # Include the tick straddling an off-clock completion for its final drop.
    ticks = _follower_ticks(np.asarray(p.preparation_end(scene.T)))
    rows, inverse = _longitudinal_rows(p)
    duration, dv = p.duration[rows, None], p.dv[rows, None]
    u = np.clip((ticks - p.start[rows, None]) / duration, 0., 1.)
    e = scene.ego
    speed = e.v0 + e.a0 * np.minimum(ticks, scene.T) - dv * _quintic(u)
    u = u[:, 1:]
    accel = (e.a0 * (ticks[1:] <= scene.T)
             - 30. * dv * u**2 * (1. - u)**2 / duration)
    if p.saturated is not None:
        z = ticks - p.start[rows, None]
        mask = p.saturated[rows, None]
        j = p.ramp_jerk(e.j_max, (rows, None))
        speed = np.where(mask, e.v0 + e.a0*np.minimum(ticks, scene.T)
                         - braking_profile.trapezoid_drop(z, dv, p.ramp_capacity, j), speed)
        accel = np.where(mask, e.a0 * (ticks[1:] <= scene.T)
                         - braking_profile.trapezoid_decel(z[:, 1:], dv, p.ramp_capacity, j), accel)
    evidence = (accel <= -.5) | (speed[:, :-1] - speed[:, 1:] >= .5 * _FOLLOWER_DT)
    return np.where(evidence, ticks[1:], inf).min(axis=1)[inverse]


def _follower_brake_times(scene, p, r, evidence_age=None, *, round_evidence=False):
    """Return each brake rate and its per-policy response epochs.

    r is a genuine STOP override. A rolling continuation (r=None) has no
    such event, so absent a threshold crossing the follower coasts forever.
    """
    rear = scene.rear
    observed = np.zeros_like(p.dv)
    if r is None:
        observed = (_rolling_brake_evidence(scene, p) if evidence_age is None
                    else np.full_like(p.dv, -evidence_age))
    elif round_evidence or rear.evidence_delay_fn == "candidate_evidence":
        # The first applied deceleration of at least 0.5 m/s² occurs on
        # the rising branch of peak*16*u²*(1-u)² - a0, or at the emergency
        # override r. Initial deceleration also applies to base and pure shifts.
        observed = r.copy()
        threshold = scene.ego.a0 + .5
        if evidence_age is not None:
            observed.fill(-evidence_age)
        elif threshold <= 0.:
            observed.fill(0.)
        else:
            crossed = p.peak >= threshold
            if p.saturated is None:
                u = .5 * (1. - np.sqrt(1. - np.sqrt(threshold / p.peak[crossed])))
                first = p.start[crossed] + u*p.duration[crossed]
                last = p.start[crossed] + (1.-u)*p.duration[crossed]
            else:
                first, last = _decel_crossings(p, scene.ego.j_max, threshold, crossed)
            # An elapsed portion of the planned curve is not observed braking.
            # Without a measured onset only the remaining profile can qualify.
            onset = np.maximum(first, 0.)
            if round_evidence:
                # A threshold excursion entirely between samples is not
                # usable evidence. Fall back to the later response epoch.
                onset = _usable_tick(onset)
            observed[crossed] = np.minimum(observed[crossed], np.where(last < onset, inf, onset))
    if round_evidence:
        observed = _usable_tick(observed)
    return tuple((bf, np.maximum(0., observed + rho)) for bf, rho in rear.realizations)


def _trapezoid_gap_root(p, rows, j, A, c, lo, hi):
    """Zero of c + A*t - drop on an increasing piece, clipped to its bracket.

    Both ramp quadratics are solved on their local clocks using the small
    root without cancellation. A bracket spanning the hold is monotone
    through all three segments. Otherwise it lies on just one outer ramp.
    """
    start, peak = p.start[rows], p.peak[rows]
    end = start + p.completion[rows]
    ramp = peak / j
    first = c + A*start
    last = c + A*end - p.dv[rows]
    rising = start - 2.*first / (A + np.sqrt(np.maximum(0., A*A + 2.*j*first)))
    falling = end - 2.*last / (A + np.sqrt(np.maximum(0., A*A - 2.*j*last)))
    hold = start - (first + .5*peak*ramp) / np.where(A > peak, A - peak, 1.)
    edge = (A - .5*peak)*ramp
    use_rise = np.where(A < peak, hi <= start + ramp, first + edge >= 0.)
    use_fall = np.where(A < peak, lo >= end - ramp, last - edge <= 0.)
    return np.clip(np.where(use_rise, rising, np.where(use_fall, falling, hold)), lo, hi)


def _prefix_minimum(scene, p, r, rear, bf, rf, gap):
    """Check minima before ego's uniform braking starts.

    While the follower coasts or brakes, relative speed is c + A*t - dv*Q.
    Only increasing pieces can give an interior minimum. Bracket their roots
    analytically and bisect only those lying inside the smooth transition.
    """
    e, vf = scene.ego, rear.v_f
    after_cutoff = ()
    if e.a0 and (r > scene.T).any():
        # After T the nominal acceleration vanishes. The constant-speed
        # suffix has a single possible minimum during follower braking.
        speed = e.v0 + e.a0*scene.T - p.dv
        root = rf + (vf-speed)/bf
        for t in (np.minimum(r, scene.T), np.minimum(r, np.maximum(scene.T, root))):
            pos, _ = _profile_prefix(scene, p, t)
            gap[:] = np.minimum(gap, rear.gap0 + pos - _travel(vf, bf, rf, t))
        if p.completion is not None and (p.start + p.completion > scene.T + 1.e-12).any():
            # The anchor has ended but an extended ramp can still change
            # speed. Only a braking follower can produce an interior minimum.
            after_cutoff = ((np.maximum(rf, scene.T), np.minimum(r, rf + vf/bf),
                             bf, e.v0 + e.a0*scene.T - vf - bf*rf),)
        r = np.minimum(r, scene.T)
    for left, right, A, c in (
        (0., np.minimum(r, rf), e.a0, e.v0 - vf),
        (rf, np.minimum(r, rf + vf/bf), e.a0 + bf, e.v0 - vf - bf*rf),
        *after_cutoff,
    ):
        if isinstance(A, np.ndarray):
            # Different follower brakes may put only part of an ensemble
            # in a regime with an increasing relative velocity.
            active = (A > 0.) & (left < right)
            if not active.any():
                continue
            A = np.where(active, A, 1.)
            right = np.where(active, right, -inf)
        elif A <= 0 or not (left < right).any():
            continue
        l = np.broadcast_to(np.maximum(left, -c / A), r.shape)
        h = np.minimum(right, (p.dv - c) / A)
        if not (h >= l).any():
            continue
        # Narrow each bracket to a single increasing piece when relative
        # acceleration changes sign inside the quintic.
        low = l
        high = h
        idx = np.arange(len(r))
        split = (p.peak > A) & (h >= l)
        if split.any():
            threshold = A[split] if isinstance(A, np.ndarray) else A
            a, b = _decel_crossings(p, e.j_max, threshold, split)
            idx = np.concatenate((idx, idx[split]))
            low = np.concatenate((low, np.maximum(l[split], b)))
            high = np.concatenate((h, h[split]))
            high[np.flatnonzero(split)] = np.minimum(h[split], a)
        valid = high >= low
        idx, low, high = idx[valid], low[valid], high[valid]
        start, length, dv = p.start[idx], p.longitudinal_duration[idx], p.dv[idx]
        t = np.where(high >= start+length, high, low)
        curved = (low > start) & (high < start+length)
        if p.saturated is not None:
            sat = curved & p.saturated[idx]
            if sat.any():
                offset = np.broadcast_to(c, r.shape)[idx[sat]]
                slope = A[idx[sat]] if isinstance(A, np.ndarray) else A
                rows = idx[sat]
                t[sat] = _trapezoid_gap_root(p, rows, p.ramp_jerk(e.j_max, rows),
                                             slope, offset, low[sat], high[sat])
                curved &= ~sat
        if curved.any():
            lo, hi = low[curved], high[curved]
            s, L, delta = start[curved], length[curved], dv[curved]
            offset = np.broadcast_to(c, r.shape)[idx[curved]]
            slope = A[idx[curved]] if isinstance(A, np.ndarray) else A
            for _ in range(30):
                mid = .5 * (lo + hi)
                closing = offset + slope*mid < delta * _quintic((mid-s)/L)
                lo, hi = np.where(closing, mid, lo), np.where(closing, hi, mid)
            t[curved] = hi
        pos, _ = _profile_prefix(scene, p, t, idx)
        brake = bf[idx] if isinstance(bf, np.ndarray) else bf
        np.minimum.at(gap, idx, rear.gap0 + pos - _travel(vf, brake, rf[idx], t))


def _ensemble_prefix_gaps(scene, p, r, rear, followers):
    """Solve all the follower realizations' relative-speed roots in one pass."""
    if p.brake_gain is None or len(followers) == 1:
        return None
    n = len(followers)
    # Only the longitudinal columns enter the relative minimum. Flatten
    # realization-major rows so one bisection handles every quintic bracket.
    columns = ("start", "duration", "dv", "peak", "saturated", "completion", "long_jerk")
    bank = replace(p, **{name: np.tile(getattr(p, name), n)
                         for name in columns if getattr(p, name) is not None})
    brakes, responses = zip(*followers)
    gaps = np.full((n, len(r)), inf)
    _prefix_minimum(scene, bank, np.tile(r, n), rear, np.repeat(brakes, len(r)),
                    np.concatenate(responses), gaps.ravel())
    return gaps


def _follower_ticks(stops, horizon=0.):
    # Include one stationary observation even when the last stop is off-grid.
    return np.arange(ceil(max(stops.max(), horizon) / _FOLLOWER_DT) + 1) * _FOLLOWER_DT


def _continuous_rear(rear, positions, speeds, *, sample_counts=None):
    gap = np.full(len(positions), inf)
    positions, speeds = np.ascontiguousarray(positions), np.ascontiguousarray(speeds)
    options = {} if sample_counts is None else {"sample_counts": sample_counts}
    for bf, rho in rear.realizations:
        replay = continuous_gap_follower_min_gap(
            positions, speeds, rear.gap0, rear.v_f, rho, bf, _FOLLOWER_DT, rear.prior_history, **options)
        np.minimum(gap, replay, out=gap)
    return gap


class _RearGaps(NamedTuple):
    analytic: np.ndarray
    continuous: np.ndarray

    @property
    def minimum(self):
        return np.minimum(self.analytic, self.continuous)


class _RearSamples(NamedTuple):
    positions: np.ndarray
    speeds: np.ndarray
    inverse: np.ndarray
    replayable: np.ndarray | None = None

    def replay(self, rear):
        gaps = _continuous_rear(rear, self.positions, self.speeds)[self.inverse]
        if self.replayable is None:
            return gaps
        continuous = np.full(len(self.replayable), -inf)
        continuous[self.replayable] = gaps
        return continuous


def _stop_samples(scene, p, r, v, *, horizon=0.):
    """Sample each distinct ego trajectory once on the original common clock."""
    e = scene.ego
    be = e.max_decel
    ticks = _follower_ticks(r + v/be, horizon)
    rows, inverse = _longitudinal_rows(p, r)
    switch, speed = r[rows, None], v[rows, None]
    t = np.minimum(ticks, switch)
    pos, vel = _profile_prefix(scene, p, t, (rows, None))
    tail = np.clip(ticks - switch, 0., speed/be)
    pos += tail * (speed - .5*be*tail)
    vel -= be*tail
    np.maximum(0., vel, out=vel)
    return _RearSamples(pos, vel, inverse)


def _backward_rear(scene, p, r, x, v, evidence_age=None, *, conditional=False, samples=None):
    """Vectorized edge and relative-velocity extrema through *both* stops."""
    e, rear = scene.ego, scene.rear
    worst = np.full(len(r), inf)
    if rear is None:
        return _RearGaps(worst, worst)
    be, vf = e.max_decel, rear.v_f
    followers = _follower_brake_times(scene, p, r, evidence_age, round_evidence=conditional)
    prefix_gaps = _ensemble_prefix_gaps(scene, p, r, rear, followers)
    for index, (bf, rf) in enumerate(followers):
        gap = np.minimum(rear.gap0, rear.gap0 + x - _travel(vf, bf, rf, r))
        final = rear.gap0 + x + .5*v*v/be - vf*(rf + .5*vf/bf)
        gap = np.minimum(gap, final)
        # Once ego brakes, only simultaneous braking with bf > be can
        # produce an interior minimum. After either stop the gap is monotone.
        if bf > be:
            t = (vf + bf*rf - v - be*r) / (bf-be)
            valid = (t >= np.maximum(r, rf)) & (t <= np.minimum(r+v/be, rf+vf/bf))
            g = rear.gap0 + x + _travel(v, be, 0., t-r) - _travel(vf, bf, rf, t)
            gap = np.where(valid, np.minimum(gap, g), gap)
        if prefix_gaps is None:
            _prefix_minimum(scene, p, r, rear, bf, rf, gap)
        else:
            gap = np.minimum(gap, prefix_gaps[index])
        # Anchor B0 to the independent frozen scalar oracle for every
        # realization. With nonzero a0 only the post-switch suffix is uniform.
        if e.a0 == 0:
            gap[0], _ = boundary.minimum_rear_gap(
                rear.gap0, (e.v0, be, r[0]), (vf, bf, rf[0]))
        else:
            g = rear.gap0 + x[0] - _travel(vf, bf, rf[0], r[0])
            if g >= 0:
                v_tail = max(0., vf-bf*max(0., r[0]-rf[0]))
                tail, _ = boundary.minimum_rear_gap(
                    g, (v[0], be, 0.), (v_tail, bf, max(0., rf[0]-r[0])))
                gap[0] = min(gap[0], tail)
        worst = np.minimum(worst, gap)
    if conditional or rear.evidence_delay_fn == "candidate_evidence":
        if samples is None:
            samples = _stop_samples(scene, p, r, v)
        continuous = samples.replay(rear)
    else:
        continuous = np.full_like(worst, inf)
    return _RearGaps(worst, continuous)


def _handback(scene, windows, r, p=None, *, stop_speed=None, front_stop_decel: float | None = None,
              low_speed_brake_threshold_mps: float = 0.0):
    """End of the longest STOP, or the first full tick beyond rolling conflicts.

    Persistent lateral overlaps can only be safe if the ego has already
    passed the far face at entry. The longitudinal sweep checks this even
    for obstacles whose onset is later than the planned maneuver.
    """
    if stop_speed is not None:
        br = _front_brake(scene.ego, front_stop_decel)
        if br < scene.ego.max_decel and low_speed_brake_threshold_mps > 0.:
            return r + braking_profile.stop_duration(stop_speed, br, scene.ego.max_decel,
                                                      low_speed_brake_threshold_mps)
        return r + stop_speed/br
    end = np.maximum(scene.T if p is None else p.preparation_end(scene.T), r)
    np.maximum.at(end, windows.rows, np.where(np.isfinite(windows.last), windows.last, windows.first))
    return _usable_tick(end) + _FOLLOWER_DT


def _window_clearance(scene, windows, entry, departure, *, rolling, forbid_hidden_pass_before=False):
    """Require longitudinal coverage for every closed lateral conflict."""
    _, _, last, faces, n_hazard, n_visible, hidden_sweeps = windows
    if rolling:
        # Only rolling trajectories travel indefinitely during persistent overlap.
        departure = np.where(np.isfinite(last), departure, inf)
    # Each individual overlap can be cleared on either side. The caller
    # takes the minimum over components and hypotheses for each profile.
    clearance = np.maximum(faces[0] - departure, entry - faces[1])
    if forbid_hidden_pass_before:
        # The hypothetical crossing time cannot justify passing first.
        # Visible tracks and stationary solids still admit either side.
        hidden = slice(n_visible, n_hazard)
        clearance[hidden] = faces[0, hidden] - departure[hidden]
    if scene.obstacle.v_x > 0.:
        # s_hi covers only the first T seconds. A later encounter with
        # that actor cannot be certified from this truncated envelope.
        # Stationary solids follow the actor's windows and remain valid.
        count = n_visible if hidden_sweeps else n_hazard
        clearance[np.flatnonzero(last[:count] > scene.T)] = -inf
    return clearance


def _nominal_stop_front(scene, p, r, windows, eligible, *, forbid_hidden_pass_before):
    """Score verified preparations at full braking without changing their certificate."""
    i, first, last, faces, n_hazard, n_visible, hidden_sweeps = _stop_windows(scene, p, r, windows)
    margin = np.full(len(r), inf)
    keep = eligible[i]
    if not keep.any():
        return margin
    faces = np.broadcast_to(faces, (2, len(i)))[:, keep]
    i, first, last = i[keep], first[keep], last[keep]
    windows = _FrontWindows(i, first, last, faces, np.count_nonzero(keep[:n_hazard]),
                            np.count_nonzero(keep[:n_visible]), hidden_sweeps)
    t = np.array([first, last])
    e = scene.ego
    x, v = _profile_prefix(scene, p, np.minimum(t, r[i]), i)
    u = np.clip(t - r[i], 0., np.maximum(v, 0.) / e.max_decel)
    entry, departure = x + u * (v - .5 * e.max_decel * u)
    clearance = _window_clearance(scene, windows, entry, departure, rolling=False,
                                  forbid_hidden_pass_before=forbid_hidden_pass_before)
    np.minimum.at(margin, i, clearance)
    return margin


def _rolling_front(scene, p, windows):
    """Sweep the quintic and its positive terminal speed across every box."""
    i, first, last = windows.rows, windows.first, windows.last
    margin = np.full(len(p.dv), inf)
    if len(i):
        t = np.array([first, np.where(np.isfinite(last), last, scene.T)])
        (entry, departure), _ = _profile_prefix(scene, p, t, i)
        np.minimum.at(margin, i, _window_clearance(scene, windows, entry, departure, rolling=True))
    return margin


def _unresolved_rolling_tail(scene, p, rf, handback):
    """A yield needs a response by handback. Pure shifts may coast if nonclosing."""
    post = scene.ego.v0 + scene.ego.a0 * scene.T - p.dv
    return ((p.dv > 0.) & (rf >= handback)) | (~np.isfinite(rf) & (scene.rear.v_f > post))


def _rolling_samples(scene, p, handback, *, horizon=0.):
    # A nearly stationary lateral track can give an arbitrarily late exit.
    # Bound the common clock by excluding unverified rows before deduplication.
    replayable = handback <= scene.T + _FOLLOWER_TAIL_TICKS * _FOLLOWER_DT
    if not replayable.any():
        return None
    subset = None if replayable.all() else np.flatnonzero(replayable)
    ticks = _follower_ticks(handback if subset is None else handback[subset], horizon)
    rows, inverse = _longitudinal_rows(p, subset=subset)
    pos, vel = _profile_prefix(scene, p, ticks, (rows, None))
    np.maximum(0., vel, out=vel)
    return _RearSamples(pos, vel, inverse, None if subset is None else replayable)


def _rolling_rear(scene, p, handback, evidence_age=None, *, samples=None):
    """Exact relative minima, including the closing tail after handback."""
    e, rear = scene.ego, scene.rear
    worst = np.full(len(p.dv), inf)
    if rear is None:
        return _RearGaps(worst, worst)
    x, post = _profile_prefix(scene, p, handback)
    followers = _follower_brake_times(scene, p, None, evidence_age)
    prefix_gaps = _ensemble_prefix_gaps(scene, p, handback, rear, followers)
    for index, (bf, rf) in enumerate(followers):
        # After handback the ego coasts. No later gap is smaller than at
        # the relative-speed zero (or handback itself if already opening).
        closing = np.maximum(0., rear.v_f - bf * np.maximum(0., handback - rf) - post)
        # Without evidence this delay is infinite for a closing follower.
        # Nonclosing followers lose no further distance, even when rf=inf.
        delay = np.where(closing > 0., np.maximum(0., rf - handback), 0.)
        tail_loss = closing * delay + .5 * closing**2 / bf
        at_end = rear.gap0 + x - _travel(rear.v_f, bf, rf, handback)
        gap = np.minimum(rear.gap0, at_end - tail_loss)
        if prefix_gaps is None:
            _prefix_minimum(scene, p, handback, rear, bf, rf, gap)
        else:
            gap = np.minimum(gap, prefix_gaps[index])
        gap[_unresolved_rolling_tail(scene, p, rf, handback)] = -inf
        worst = np.minimum(worst, gap)
    if samples is None:
        samples = _rolling_samples(scene, p, handback)
    continuous = samples.replay(rear) if samples is not None else np.full_like(worst, -inf)
    return _RearGaps(worst, continuous)


def _tracking_envelope(ego: KinematicEnvelope, initial_y: float | None) -> KinematicEnvelope:
    """Cover both the measured and absolute reference paths under tracking lag."""
    if initial_y is None:
        return ego
    offset = .5 * (initial_y - ego.y0)
    return replace(ego, y0=ego.y0 + offset, pos_margin_y=ego.pos_margin_y + abs(offset))


def _committed_suffix(scene, contract, elapsed_s, initial_accel, override_s, continuation_mode,
                      conditional_recovery, initial_y=None, *, use_executable_profile: bool = False,
                      front_stop_decel: float | None = None):
    """Re-anchor the owned curve at the measured state without restarting it.

    Recompute visibility from here without postponing the original emergency
    override. Keep the original profile duration.
    """
    allowed = "YIELD_RELEASE" if contract.delta_v else "CONTINUE_CLEAR"
    if continuation_mode not in ("STOP", allowed):
        raise ValueError("continuation does not match the committed contract")
    if not isfinite(elapsed_s) or elapsed_s < 0.:
        return None
    p = _profiles((GRID[0], contract), (0.,), scene.T, 0., None)
    p = _executable_profiles(replace(p, start=p.start - elapsed_s), scene.ego,
                             front_stop_decel, use_executable_profile, initial_accel=initial_accel)
    u = min(1., elapsed_s / p.duration[1])
    if p.saturated is not None:
        if p.completion[1] > p.authorized_horizon[1] + 1.e-12 or not isfinite(p.jerk[1]):
            return None
        j = p.ramp_jerk(scene.ego.j_max, 1)
        drop = braking_profile.trapezoid_drop(elapsed_s, contract.delta_v, p.ramp_capacity, j)
        decel = braking_profile.trapezoid_decel(elapsed_s, contract.delta_v, p.ramp_capacity, j)
    else:
        drop = contract.delta_v * _quintic(u)
        decel = contract.delta_v * 30. * u**2 * (1.-u)**2 / p.duration[1]
    # The accelerometer already includes the profile contribution. Remove it
    # once and never assume more reference acceleration than was committed.
    # Once preparation ends the reference coasts at the measured speed.
    # Keep a positive time domain for the sweep of the stationary offset.
    remaining = scene.T - elapsed_s
    ego = replace(scene.ego, v0=scene.ego.v0 + drop,
                  a0=min(initial_accel, scene.ego.a0 + decel) if remaining > 0. else 0.,
                  y0=scene.ego.y0 - contract.lateral * _quintic(u))
    suffix = replace(scene, ego=ego, T=remaining if remaining > 0. else _FOLLOWER_DT,
                     additional_rears=())
    reveal = _reveals(suffix, p)[1]
    if conditional_recovery or continuation_mode != "STOP":
        reveal = _usable_tick(reveal)
    if continuation_mode != "STOP" and ego.v0 + ego.a0 * suffix.T - contract.delta_v <= 0.:
        return None
    switch = reveal + ego.sigma + ego.rho
    if continuation_mode == "STOP" and override_s is not None:
        switch = min(switch, max(0., override_s - elapsed_s))
    if not isfinite(switch):
        return None
    r = np.full_like(p.dv, switch)
    x, v = _profile_prefix(suffix, p, r)
    if v[1] < 0.:
        return None
    if contract.lateral:
        suffix = replace(suffix, ego=_tracking_envelope(ego, initial_y))
    return suffix, p, r, x, v


def committed_front_contact(scene: SceneGeometry, contract: PreventiveContract, elapsed_s: float,
                            initial_accel: float, initial_y: float,
                            override_s: float | None = None,
                            continuation_mode: str = "STOP", *, conditional_recovery: bool = False,
                            front_stop_decel: float | None = None,
                            low_speed_brake_threshold_mps: float = 0.0,
                            use_executable_profile: bool = False) -> bool | None:
    """Sweep the owned suffix through current front geometry and benign solids."""
    profile = _committed_suffix(scene, contract, elapsed_s, initial_accel, override_s,
                                continuation_mode, conditional_recovery, initial_y,
                                front_stop_decel=front_stop_decel, use_executable_profile=use_executable_profile)
    if profile is None:
        return None
    suffix, p, r, x, v = profile
    windows = _front_windows(suffix, p, connected=continuation_mode != "STOP")
    if continuation_mode == "STOP":
        margin, _ = _backward_front(suffix, p, r, x, v, windows, front_stop_decel=front_stop_decel,
                                    low_speed_brake_threshold_mps=low_speed_brake_threshold_mps)
    else:
        margin = _rolling_front(suffix, p, windows)
    solid_hit = _benign_hits(suffix, p, windows, lambda idx, t: _profile_prefix(suffix, p, t, idx)[0])
    return bool(margin[1] <= _ROUND_OFF_M or solid_hit[1])


def committed_rear_gap(scene: SceneGeometry, contract: PreventiveContract, elapsed_s: float,
                       initial_accel: float, evidence_age: float | None = None,
                       override_s: float | None = None, continuation_mode: str = "STOP", *,
                       conditional_recovery: bool = False, initial_y: float | None = None,
                       front_stop_decel: float | None = None, use_executable_profile: bool = False) -> float:
    """Evaluate delayed followers against the measured remaining profile."""
    if scene.rear is None:
        return -inf
    profile = _committed_suffix(scene, contract, elapsed_s, initial_accel, override_s,
                                continuation_mode, conditional_recovery, initial_y,
                                front_stop_decel=front_stop_decel, use_executable_profile=use_executable_profile)
    if profile is None:
        return -inf
    suffix, p, r, x, v = profile
    tracks = (scene.rear, *scene.additional_rears)
    if continuation_mode != "STOP":
        end = _handback(suffix, _front_windows(suffix, p, connected=True), r, p)
        return min(float(_rolling_rear(replace(suffix, rear=rear), p, end, evidence_age).minimum[1])
                   for rear in tracks)
    return min(float(_backward_rear(replace(suffix, rear=rear), p, r, x, v, evidence_age,
                                     conditional=conditional_recovery).minimum[1])
               for rear in tracks)


def _ramp_events(p, j_max):
    """Add rise, fall and completion knots to the independent integration grid."""
    if p.saturated is None:
        return ()
    ramp, hold, length = braking_profile.trapezoid_times(p.dv, p.ramp_capacity, p.ramp_jerk(j_max))
    return tuple(np.where(p.saturated, p.start + t, p.start) for t in (ramp, ramp + hold, length))


def _rear_events(scene, p, r, stops, bf, rf, speed):
    """Find all relative velocity zeros on monotone pieces of each profile."""
    vf = scene.rear.v_f
    # Infinite response epochs have no finite transition to add to the grid.
    edges = [p.start, p.start+p.duration, r, stops, np.where(np.isfinite(rf), rf, stops),
             np.where(np.isfinite(rf), rf + vf/bf, stops),
             np.zeros_like(r), np.full_like(r, scene.T)]
    edges.extend(_ramp_events(p, scene.ego.j_max))
    # Split at both acceleration zeros so adjacent relative velocity roots
    # cannot hide in a single grid cell.
    slopes = (scene.ego.a0, scene.ego.a0 + bf)
    if p.completion is not None and scene.ego.a0:
        slopes += (bf,)  # the anchor can end before an extended ramp
    for A in slopes:
        if 0 < A < p.peak.max():
            edges.extend(_decel_crossings(p, scene.ego.j_max, A, np.s_[:]))
    edges = np.sort(np.stack(edges, axis=1), axis=1)

    def relative(t, idx):
        return speed(t, idx) - np.maximum(0., vf - bf*np.maximum(0., t-rf[idx]))

    rel = relative(edges, np.s_[:, None])
    i, k = np.nonzero(rel[:, :-1] * rel[:, 1:] < 0.)
    if not len(i):
        return edges.ravel()
    lo, hi = edges[i, k], edges[i, k+1]
    positive = rel[i, k] > 0.
    for _ in range(42):
        mid = .5 * (lo+hi)
        before = (relative(mid, i) > 0.) == positive
        lo, hi = np.where(before, mid, lo), np.where(before, hi, mid)
    return np.concatenate((edges.ravel(), hi))


def _forward(scene, p, r, dt, max_steps, windows, *, rolling=False, conditional=False, requested=None,
             front_stop_decel: float | None = None, low_speed_brake_threshold_mps: float = 0.0,
             forbid_hidden_pass_before=False, follower_horizon=0.):
    """Integrate speeds on the forward grid, independently of the inverse
    map, the prefix position primitive, and the scalar rear oracle.
    """
    e, o, rear = scene.ego, scene.obstacle, scene.rear
    br = _front_brake(e, front_stop_decel)

    def nominal_speed(t, idx=np.s_[:, None]):
        z = t - p.start[idx]
        u = np.clip(z/p.duration[idx], 0., 1.)
        drop = p.dv[idx]*_quintic(u)
        if p.saturated is not None:
            drop = np.where(p.saturated[idx], braking_profile.trapezoid_drop(
                z, p.dv[idx], p.ramp_capacity, p.ramp_jerk(e.j_max, idx)), drop)
        return e.v0 + e.a0*np.minimum(t, scene.T) - drop

    v = np.maximum(0., nominal_speed(r, np.s_[:]))
    # In the rolling branch these are handback epochs. Continue integrating
    # through the follower's response and all relative velocity extrema.
    stops = _handback(scene, windows, r, p, stop_speed=None if rolling else v, front_stop_decel=br,
                      low_speed_brake_threshold_mps=low_speed_brake_threshold_mps)
    # Both stop epochs are events, even without a follower. Full braking
    # sets the earliest stop for lateral completion and all rear checks.
    split_stop = not rolling and br < e.max_decel
    two_regime = split_stop and low_speed_brake_threshold_mps > 0.
    stops_fast = r + v/e.max_decel if split_stop else stops

    def speed(t, idx=np.s_[:, None], *, brake_decel=e.max_decel):
        if rolling:
            return nominal_speed(t, idx)
        if two_regime and brake_decel == br:
            brake = braking_profile.stop_speed(v[idx], br, e.max_decel, low_speed_brake_threshold_mps,
                                                elapsed=t-r[idx])
        else:
            brake = np.maximum(0., v[idx] - brake_decel*(t-r[idx]))
        return np.where(t < r[idx], nominal_speed(t, idx), brake)

    nominal = windows
    if not rolling:
        windows = _stop_windows(scene, p, r, nominal)
    i, first, last, _, solid_start, _, hidden_sweeps = windows
    events = [r, stops, p.start, p.start+p.duration, [0., scene.T, o.t_onset],
              first, last[np.isfinite(last)]]
    events.extend(_ramp_events(p, e.j_max))
    if split_stop:
        events.append(stops_fast)
    if two_regime:
        high_time, _ = braking_profile.stop_segments(v, br, e.max_decel, low_speed_brake_threshold_mps)
        events.append(r + high_time)
    if isfinite(o.t_clear):
        events.append([o.t_clear])
    followers = (_follower_brake_times(scene, p, None if rolling else r,
                                       round_evidence=conditional and not rolling)
                 if rear is not None else ())
    events.extend(_rear_events(scene, p, r, stops_fast, bf, rf, speed) for bf, rf in followers)
    events = np.concatenate(events)
    end = events.max()
    if end > dt * max_steps:
        return None
    conditioned = rear is not None and (rolling or conditional or rear.evidence_delay_fn == "candidate_evidence")
    if conditioned:
        ticks = _follower_ticks(stops_fast, follower_horizon)
        events = np.concatenate((events, ticks))
    times = np.unique(np.concatenate((np.arange(0., end, dt), events)))

    # All changes of segment are grid nodes. Three-point Gauss-Legendre
    # integrates each quintic velocity exactly up to floating-point error.
    step = np.diff(times)
    mid = times[:-1] + .5*step
    offset = sqrt(.6)*.5*step

    def integrate(velocity):
        ds = step * (5*(velocity(mid-offset) + velocity(mid+offset)) + 8*velocity(mid)) / 18
        positions = np.zeros((len(r), len(times)))
        np.cumsum(ds, axis=1, out=positions[:, 1:])
        return positions

    s_long = integrate(lambda t: speed(t, brake_decel=br))
    s_short = integrate(speed) if split_stop else s_long
    benign_hit = np.zeros(len(r), bool)
    if solid_start < len(i):
        benign_s = s_long if rolling else integrate(nominal_speed)
        benign_hit = _benign_hits(scene, p, nominal,
                                  lambda idx, t: benign_s[idx, np.searchsorted(times, t)])
    # Check every sample directly, independently of the crossing solver.
    if hidden_sweeps:
        _, dx, left, right = (face[:, None] for face in _arrival_bounds(scene, p))
    else:
        right = .5*e.width + e.pos_margin_y
        left = -right
        dx = .5*e.length + e.pos_margin_s
    u = np.clip((times-p.start[:, None])/p.duration[:, None], 0., 1.)
    y = e.y0 + p.lat[:, None] * _quintic(u)
    road = (_actual_lane_and_recovery_ok(scene, requested or p, r=r, rolling=rolling)
            if e.lane_verifier_version == "actual_v1" else _on_road(e, y.min(axis=1), y.max(axis=1)))

    def sampled_clearance(box, relative_y, active, *, hidden=False):
        overlap = (active & (relative_y >= box.y_lo-right-_ROUND_OFF_M)
                   & (relative_y <= box.y_hi-left+_ROUND_OFF_M))
        if forbid_hidden_pass_before and hidden:
            return np.where(overlap, box.s_lo-dx-s_long, inf).min(axis=1)
        # An intermediate brake may be inside the box even if the two
        # extremes are clear on opposite sides of it.
        clearance = np.maximum(box.s_lo-dx-s_long, s_short-box.s_hi-dx)
        if split_stop:
            # The minimum pointwise separation is attained at the box
            # centre if it lies between the two sampled positions.
            np.maximum(clearance, .5*(box.s_lo-box.s_hi)-dx, out=clearance)
        return np.where(overlap, clearance, inf).min(axis=1)

    front = np.full(len(r), inf)
    primary = () if hidden_sweeps and scene.occluder is not None else (o,)
    for k, box in enumerate((*primary, *hidden_sweeps)):
        sampled = sampled_clearance(box, y - box.v_y*(times-box.t_onset),
                                    (times >= box.t_onset) & (times <= box.t_clear),
                                    hidden=scene.occluder is not None or k >= len(primary))
        front = np.minimum(front, sampled)
    for box in scene.solids:
        front = np.minimum(front, sampled_clearance(box, y, True))
    # Sweep the integrated longitudinal trajectory across each closed
    # lateral window. Its endpoints are grid nodes even for grazing contact.
    # Nonnegative speed makes the swept interval exact through both stops.
    s_first = s_short[i, np.searchsorted(times, first)]
    s_last = s_long[i, np.searchsorted(times, np.minimum(last, end))]
    clearance = _window_clearance(scene, windows, s_first, s_last, rolling=rolling,
                                  forbid_hidden_pass_before=forbid_hidden_pass_before)
    np.minimum.at(front, i, clearance)
    gap = np.full(len(r), inf)
    for bf, rf in followers:
        # Integrate only once if every policy sees the same follower.
        starts = rf if conditioned else rf[:1]
        vf = np.maximum(0., rear.v_f - bf*np.maximum(0., times-starts[:, None]))
        follower = np.empty_like(vf)
        follower[:, 0] = 0.
        np.cumsum(.5*step*(vf[:, 1:]+vf[:, :-1]), axis=1, out=follower[:, 1:])
        gap = np.minimum(gap, (rear.gap0 + s_short - follower).min(axis=1))
        if rolling:
            gap[_unresolved_rolling_tail(scene, p, rf, stops)] = -inf
    continuous = np.full_like(gap, inf)
    if conditioned:
        continuous = _continuous_rear(rear, s_short[:, np.searchsorted(times, ticks)],
                                      np.maximum(0., speed(ticks)))
    travel = s_long[:, np.searchsorted(times, scene.T)]
    return front, _RearGaps(gap, continuous), road, stops, stops_fast, travel, benign_hit


def _binding_rear(scene, track_gaps):
    """Select the first minimum signed margin, independently of model diagnostics."""
    gaps = track_gaps[0]
    gap = gaps.minimum
    pad = scene.ego.pos_margin_s
    margin = gap - (scene.rear.buffer_m + pad if scene.rear else 0.)
    if scene.additional_rears:
        same_buffer = all(track.buffer_m == scene.rear.buffer_m for track in scene.additional_rears)
        for track, candidate in zip(scene.additional_rears, track_gaps[1:], strict=True):
            distance = candidate.minimum
            other = distance - (track.buffer_m + pad)
            # Python min keeps the first track on ties, including signed zero.
            binds = other < margin
            gap = np.where(binds, distance, gap)
            margin = np.where(binds, other, margin)
            # Same-buffer diagnostics minimize each model separately. Otherwise
            # both values must describe the track that supplied the margin.
            analytic = candidate.analytic < gaps.analytic if same_buffer else binds
            continuous = candidate.continuous < gaps.continuous if same_buffer else binds
            gaps = _RearGaps(np.where(analytic, candidate.analytic, gaps.analytic),
                             np.where(continuous, candidate.continuous, gaps.continuous))
    return gaps, gap, margin


def _follower_horizons(scene, contracts, delays=DELAYS, *, conditional_recovery=False,
                       front_stop_decel=None, allow_hidden_rolling=True, use_executable_profile=False,
                       hidden_sweeps=()):
    """Find the joint replay clocks before evaluating a bank in two parts.

    Settlement starts at the final sample of the longest trajectory in the
    full bank. Only visibility and overlap clocks are needed here. There is
    no lane, safety, follower or scoring pass over either part.
    """
    if scene.rear is None or not (conditional_recovery or any(
            rear.evidence_delay_fn == "candidate_evidence" for rear in (scene.rear, *scene.additional_rears))):
        return None
    e = scene.ego
    p = _profiles(tuple(contracts), tuple(delays), scene.T, e.sigma, None)
    p = _executable_profiles(p, e, front_stop_decel, use_executable_profile)
    reveal = _reveals(scene, p)
    if conditional_recovery:
        reveal = _usable_tick(reveal)
    reveal = np.where(np.isfinite(reveal), reveal, 0.)
    r = reveal + e.sigma + e.rho
    _, v = _profile_prefix(scene, p, r)
    stop = (r + np.maximum(0., v)/e.max_decel).max()
    rolling = 0.
    if conditional_recovery and not (hidden_sweeps and (not allow_hidden_rolling or e.a0 > 0.)):
        canceled = (reveal + e.rho <= p.delay + 1.e-12) & (np.arange(len(r)) != 0)
        p = replace(p, lat=np.where(canceled, 0., p.lat))
        if p.completion is not None:
            p = replace(p, completion=np.where(canceled, p.duration, p.completion))
        handback = _handback(scene, _front_windows(scene, p, connected=True, hidden_sweeps=hidden_sweeps), r, p)
        replayable = handback <= scene.T + _FOLLOWER_TAIL_TICKS * _FOLLOWER_DT
        rolling = handback[replayable].max(initial=0.)
    return stop, rolling


def _evaluate_branch(scene, contracts, delays, budget, dt, max_steps, *, rolling, conditional,
                     front_stop_decel: float | None = None, forbid_hidden_pass_before=False,
                     low_speed_brake_threshold_mps: float = 0.0,
                     _precomputed_reveal=None, _precomputed_road=None, hidden_sweeps=(),
                     use_executable_profile: bool = False, follower_horizon=0., _bank=None, _overlaps=None):
    if dt is not None and scene.additional_rears:
        # Each forward integration has its own follower-dependent event grid.
        tracks = (scene.rear, *scene.additional_rears)
        same_buffer = all(track.buffer_m == scene.rear.buffer_m for track in tracks)
        banks = (_evaluate_branch(replace(scene, rear=rear, additional_rears=()), contracts, delays,
                                  budget, dt, max_steps, rolling=rolling, conditional=conditional,
                                  front_stop_decel=front_stop_decel,
                                  low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                                  use_executable_profile=use_executable_profile, follower_horizon=follower_horizon,
                                  forbid_hidden_pass_before=forbid_hidden_pass_before, hidden_sweeps=hidden_sweeps)
                 for rear in tracks)

        def combine(rows):
            # Unresolved rows carry -inf. If buffers differ, raw distances
            # only describe the track binding the minimum signed margin.
            row = min(rows, key=lambda item: item.rear_margin)
            if not same_buffer or row.status == Feasibility.SEARCH_UNRESOLVED:
                return row
            analytic = min(item.analytic_rear_gap for item in rows)
            continuous = min(item.continuous_rear_gap for item in rows)
            return row._replace(analytic_rear_gap=analytic, continuous_rear_gap=continuous,
                                binding_rear_model="analytic" if analytic <= continuous else "continuous")

        return tuple(combine(rows) for rows in zip(*banks, strict=True))
    e = scene.ego
    p = _bank
    if p is None:
        p = _profiles(tuple(contracts), tuple(delays), scene.T, e.sigma, budget)
        p = _executable_profiles(p, e, front_stop_decel, use_executable_profile)
    n = len(p.dv)

    def unresolved(start, reason):
        return tuple(PolicyEvaluation(*key, Feasibility.SEARCH_UNRESOLVED, reason, recovery_ok=False)
                     for key in p.identities[start:])

    if not n:
        return unresolved(0, "candidate_budget")
    reveal = _reveals(scene, p) if _precomputed_reveal is None else _precomputed_reveal
    if conditional:
        reveal = _usable_tick(reveal)
    known = np.isfinite(reveal)
    r = np.where(known, reveal, 0.) + e.sigma + e.rho
    # A reactive override at or before the first preventive command leaves
    # precisely the base continuation. Cancel the common sigma term so decimal
    # ties such as 0.2 + 0.1 + 0.3 == 0.5 + 0.1 cannot leak invalid policies.
    preempted = ((np.where(known, reveal, 0.) + e.rho) <= p.delay + 1e-12) & (np.arange(n) != 0)
    # A reactive override cancels execution, but cannot certify a lateral
    # request whose benign twin would leave the lane.
    requested = p if e.lane_verifier_version == "actual_v1" else None
    if preempted.any():
        p = replace(p, lat=np.where(preempted, 0., p.lat))
        if rolling:
            # The delayed contract never starts. Its fallback is the same
            # straight continuation as base, without an unearned reduction.
            p = replace(p, dv=np.where(preempted, 0., p.dv),
                        peak=np.where(preempted, 0., p.peak), jerk=np.where(preempted, 0., p.jerk))
            if p.saturated is not None:
                p = replace(p, saturated=p.saturated & ~preempted,
                            completion=np.where(preempted, p.duration, p.completion))
    road, dynamics = _dynamics(scene, p, r=r, rolling=rolling, requested=requested, road=_precomputed_road)
    base_distance = e.v0 * scene.T + .5*e.a0*scene.T**2
    loss = p.dv * (scene.T - p.start - .5*p.longitudinal_duration)
    if p.completion is not None:
        # The midpoint formula only applies after the brake is complete.
        extended = p.start + p.completion > scene.T + 1.e-12
        if extended.any():
            loss[extended] = braking_profile.trapezoid_integrated_drop(
                scene.T - p.start[extended], p.dv[extended], p.ramp_capacity, p.ramp_jerk(e.j_max, extended))
    windows = _front_windows(scene, p, connected=rolling, overlaps=_overlaps, hidden_sweeps=hidden_sweeps)
    br = _front_brake(e, front_stop_decel)
    if dt is None:
        tracks = (scene,)
        if scene.additional_rears:
            tracks = tuple(replace(scene, rear=rear, additional_rears=())
                           for rear in (scene.rear, *scene.additional_rears))
        if rolling:
            stops_fast = stops = _handback(scene, windows, r, p)
            travel = base_distance - loss
            front = _rolling_front(scene, p, windows)
            intervals = [()] * n
            samples = (_rolling_samples(scene, p, stops, horizon=follower_horizon)
                       if scene.additional_rears or follower_horizon else None)
            track_gaps = [_rolling_rear(track, p, stops, samples=samples) for track in tracks]
        else:
            x, v = _profile_prefix(scene, p, r)
            v = np.maximum(0., v)
            stops = _handback(scene, windows, r, p, stop_speed=v, front_stop_decel=br,
                              low_speed_brake_threshold_mps=low_speed_brake_threshold_mps)
            stops_fast = r + v/e.max_decel if br < e.max_decel else stops
            if br < e.max_decel and low_speed_brake_threshold_mps > 0.:
                tail = _stop_distance(v, br, e.max_decel, low_speed_brake_threshold_mps, elapsed=scene.T-r)
            else:
                tau = np.clip(scene.T - r, 0., v/br)
                tail = tau*(v-.5*br*tau)
            travel = np.where(scene.T <= r, base_distance-loss, x + tail)
            front, intervals = _backward_front(scene, p, r, x, v, windows, front_stop_decel=br,
                                               low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                                               forbid_hidden_pass_before=forbid_hidden_pass_before)
            samples = None
            if follower_horizon or (scene.additional_rears and (conditional or any(
                    track.rear.evidence_delay_fn == "candidate_evidence" for track in tracks))):
                samples = _stop_samples(scene, p, r, v, horizon=follower_horizon)
            track_gaps = [_backward_rear(track, p, r, x, v, conditional=conditional, samples=samples)
                          for track in tracks]
        benign_hit = _benign_hits(scene, p, windows, lambda idx, t: _profile_prefix(scene, p, t, idx)[0])
    else:
        result = _forward(scene, p, r, dt, max_steps, windows,
                          rolling=rolling, conditional=conditional, requested=requested,
                          follower_horizon=follower_horizon,
                          low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                          front_stop_decel=front_stop_decel, forbid_hidden_pass_before=forbid_hidden_pass_before)
        if result is None:
            return unresolved(0, "rollout_budget")
        front, gaps, contained, stops, stops_fast, travel, benign_hit = result
        track_gaps = [gaps]
        road &= contained
        intervals = [()] * n

    # An actual_v1 STOP drops the shift at the switch. It need not finish
    # the requested quintic before reaching rest.
    if rolling or e.lane_verifier_version == "legacy":
        dynamics &= (p.lat == 0.) | (stops_fast >= p.start+p.duration)
    if rolling:
        dynamics &= e.v0 + e.a0 * scene.T - p.dv > 0.
    gaps, gap, rear = _binding_rear(scene, track_gaps)
    # Fixed scoring rule, independent of which pool later uses the policy.
    # Safety is worst-case over the follower ensemble. Progress compares
    # distance at the same absolute time T against benign B0.
    progress = np.clip(1. - loss / max(base_distance, 1.e-12), 0., 1.)
    comfort = np.maximum(0., 1. - p.jerk / e.j_max)
    benign = .5 * (comfort + progress)
    benign[benign_hit] = 0.
    retained = np.clip(travel / max(base_distance, 1.e-12), 0., 1.)
    safe = ((front > _ROUND_OFF_M) & (rear >= -_ROUND_OFF_M)
            & (gap > _ROUND_OFF_M) & road & dynamics & ~benign_hit)
    front_for_score = front
    if not rolling and br < e.max_decel:
        eligible = known & safe & ((p.dv > 0.) | (p.lat != 0.))
        if eligible.any():
            front_nom = _nominal_stop_front(scene, p, r, windows, eligible,
                                            forbid_hidden_pass_before=forbid_hidden_pass_before)
            front_for_score = np.where(eligible, np.maximum(front, front_nom), front)
    score = (.50*np.clip(front_for_score/10., 0., 1.) + .20*np.clip(rear/8., 0., 1.)
             + .15*comfort + .15*retained)
    if p.completion is not None and not rolling:
        # Keep the benign twin owned until the extended ramp finishes even
        # if an emergency STOP in the hazard branch reaches rest sooner.
        stops = np.where(extended, np.maximum(stops, p.start + p.completion), stops)
    rows = []
    for i in range(n):
        if not known[i]:
            rows.append(PolicyEvaluation(*p.identities[i], Feasibility.SEARCH_UNRESOLVED,
                                         "visibility_budget", recovery_ok=False))
            continue
        if rolling and scene.rear and stops[i] > scene.T + _FOLLOWER_TAIL_TICKS * _FOLLOWER_DT:
            rows.append(PolicyEvaluation(*p.identities[i], Feasibility.SEARCH_UNRESOLVED,
                                         "recovery_budget", recovery_ok=False))
            continue
        if safe[i]:
            status = Feasibility.FEASIBLE
            reason = "base_override" if preempted[i] else "verified"
        else:
            status = Feasibility.PHYSICALLY_INFEASIBLE
            reason = ("road" if e.lane_verifier_version == "actual_v1" and not road[i]
                      else "dynamics" if not dynamics[i] else "road" if not road[i]
                      else "front" if front[i] <= _ROUND_OFF_M
                      else "benign_solid" if benign_hit[i] else "rear")
        mode = ("YIELD_RELEASE" if p.dv[i] else "CONTINUE_CLEAR") if rolling else "STOP"
        binding = None if scene.rear is None else (
            "analytic" if gaps.analytic[i] <= gaps.continuous[i] else "continuous")
        rows.append(PolicyEvaluation(*p.identities[i], status, reason,
                                     float(score[i]) if safe[i] else 0., float(benign[i]),
                                     float(reveal[i]), float(front[i]), float(gap[i]),
                                     float(rear[i]), intervals[i], mode, float(gaps.analytic[i]),
                                     float(gaps.continuous[i]), binding, bool(safe[i]), float(stops[i])))
    return tuple(rows) + unresolved(n, "candidate_budget")


def _evaluate(scene, contracts, delays, budget, dt=None, max_steps=10000, *, conditional_recovery=False,
              front_stop_decel: float | None = None, allow_hidden_rolling: bool = True,
              low_speed_brake_threshold_mps: float = 0.0,
              use_executable_profile: bool = False, follower_horizons=None, hidden_sweeps=()):
    if type(use_executable_profile) is not bool:
        raise ValueError("use_executable_profile must be a bool")
    forbid_hidden_pass_before = not allow_hidden_rolling and scene.occluder is not None and scene.rear is None
    if hidden_sweeps:
        # A positive anchor can never earn a pass through an occluded zone.
        forbid_hidden_pass_before = not allow_hidden_rolling or scene.ego.a0 > 0.
    token = _c99_eligible.set(use_executable_profile or (allow_hidden_rolling and front_stop_decel is None))
    try:
        return _evaluate_branches(scene, contracts, delays, budget, dt, max_steps,
                                  conditional_recovery=conditional_recovery, front_stop_decel=front_stop_decel,
                                  low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                                  use_executable_profile=use_executable_profile, follower_horizons=follower_horizons,
                                  forbid_hidden_pass_before=forbid_hidden_pass_before, hidden_sweeps=tuple(hidden_sweeps))
    finally:
        _c99_eligible.reset(token)


def _evaluate_branches(scene, contracts, delays, budget, dt, max_steps, *, conditional_recovery,
                       front_stop_decel, forbid_hidden_pass_before, use_executable_profile: bool = False,
                       low_speed_brake_threshold_mps: float = 0.0,
                       follower_horizons=None, hidden_sweeps=()):
    """Resolve every follower for each continuation before selecting a branch.

    A positive-speed alternative is specific to one contract. Prefer a
    verified STOP, otherwise report the complete alternative, including its
    own front margin when neither trajectory is safe.
    """
    contracts, delays = tuple(contracts), tuple(delays)
    args = scene, contracts, delays, budget, dt, max_steps
    allow_rolling = conditional_recovery and not forbid_hidden_pass_before
    reveal = road = p = None
    stop_clock, rolling_clock = follower_horizons or (0., 0.)
    overlaps = {} if (use_executable_profile or hidden_sweeps) and allow_rolling and dt is None else None
    if allow_rolling and dt is None:
        # Visibility uses the original requests, before either branch cancels them.
        e = scene.ego
        p = _profiles(contracts, delays, scene.T, e.sigma, budget)
        p = _executable_profiles(p, e, front_stop_decel, use_executable_profile)
        if len(p.dv):
            reveal = _reveals(scene, p)
            if e.lane_verifier_version == "actual_v1":
                # Both branches certify the very same immutable requested rows.
                # Reuse the lane result only for identical all-true STOP masks
                # and no extra coast beyond T. Canceled or late rows stay separate.
                r = np.where(np.isfinite(reveal), _usable_tick(reveal), 0.) + e.sigma + e.rho
                if _lane_stop_mask(p.start, r).all() and (r <= scene.T).all():
                    road = _actual_lane_and_recovery_ok(scene, p)
    stop = _evaluate_branch(*args, rolling=False, conditional=conditional_recovery,
                            front_stop_decel=front_stop_decel, forbid_hidden_pass_before=forbid_hidden_pass_before,
                            low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                            _precomputed_reveal=reveal, _precomputed_road=road, _bank=p, _overlaps=overlaps,
                            use_executable_profile=use_executable_profile, follower_horizon=stop_clock,
                            hidden_sweeps=hidden_sweeps)
    if not allow_rolling:
        return stop
    rolling = _evaluate_branch(*args, rolling=True, conditional=True,
                               _precomputed_reveal=reveal, _precomputed_road=road, _bank=p, _overlaps=overlaps,
                               front_stop_decel=front_stop_decel if use_executable_profile else None,
                               use_executable_profile=use_executable_profile, follower_horizon=rolling_clock,
                               hidden_sweeps=hidden_sweeps)

    def select(a, b):
        if a.status == Feasibility.FEASIBLE:
            return a
        # If a STOP rollout exhausted its budget, failure of the alternative
        # cannot establish that the combined search was physically infeasible.
        if a.status == Feasibility.SEARCH_UNRESOLVED and b.status != Feasibility.FEASIBLE:
            return a
        return b

    return tuple(select(a, b) for a, b in zip(stop, rolling, strict=True))


def evaluate_branch_diagnostics(scene, contracts=None, delays=DELAYS, *,
                                conditional_recovery=True, max_candidates=10000,
                                low_speed_brake_threshold_mps: float = 0.0,
                                use_executable_profile: bool = False, front_stop_decel: float | None = None):
    """Inspect both physical branches before selection or swept-side filtering.

    Default to the V2 grid so the pure lateral contracts are visible. Preserve
    unresolved rows and base overrides with their original verifier reasons.
    """
    grid = GRID_V2 if contracts is None else tuple(contracts)
    delays = tuple(delays)
    result = {}
    for name, rolling in (("stop", False), ("rolling", True)):
        rows = _evaluate_branch(scene, grid, delays, max_candidates, None, 10000,
                                rolling=rolling, conditional=conditional_recovery,
                                low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                                use_executable_profile=use_executable_profile, front_stop_decel=front_stop_decel)
        result[name] = [
            dict(contract_id=r.contract_id, delay_s=r.delay_s, reason=r.reason,
                 front_margin=r.front_margin, rear_margin=r.rear_margin,
                 binding_rear_model=r.binding_rear_model, feasible=r.status == Feasibility.FEASIBLE)
            for r in rows
        ]
    return result


def evaluate_backward_library(scene: SceneGeometry, contracts=GRID, delays=DELAYS, *,
                              budget: int | None = None,
                              conditional_recovery: bool = False,
                              front_stop_decel: float | None = None,
                              low_speed_brake_threshold_mps: float = 0.0,
                              allow_hidden_rolling: bool = True,
                              use_executable_profile: bool = False, follower_horizons=None,
                              hidden_sweeps=()) -> tuple[PolicyEvaluation, ...]:
    """Verify the full grid, or a deterministic prefix of the candidate budget."""
    return _evaluate(scene, contracts, delays, budget, conditional_recovery=conditional_recovery,
                     front_stop_decel=front_stop_decel, allow_hidden_rolling=allow_hidden_rolling,
                     low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                     use_executable_profile=use_executable_profile, follower_horizons=follower_horizons,
                     hidden_sweeps=hidden_sweeps)


# The batch API verifies the same delay-major grid as the backward library.
evaluate_lattice_batch = evaluate_backward_library


def evaluate_forward_library(scene: SceneGeometry, contracts=GRID, delays=DELAYS, *,
                             budget: int | None = None, dt: float = .02,
                             max_steps: int = 10000,
                             conditional_recovery: bool = False,
                             front_stop_decel: float | None = None,
                             low_speed_brake_threshold_mps: float = 0.0,
                             allow_hidden_rolling: bool = True,
                             use_executable_profile: bool = False, follower_horizons=None,
                             hidden_sweeps=()) -> tuple[PolicyEvaluation, ...]:
    """Bforward on the identical policy IDs. Exhausted rollouts are unresolved."""
    if not isfinite(dt) or dt <= 0 or type(max_steps) is not int or max_steps < 1:
        raise ValueError("invalid rollout step or step budget")
    return _evaluate(scene, contracts, delays, budget, dt, max_steps,
                     conditional_recovery=conditional_recovery, front_stop_decel=front_stop_decel,
                     low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                     allow_hidden_rolling=allow_hidden_rolling, use_executable_profile=use_executable_profile,
                     follower_horizons=follower_horizons, hidden_sweeps=hidden_sweeps)


@dataclass(frozen=True, slots=True)
class ParityReport:
    compared: int
    backward_feasible: int
    forward_feasible: int
    false_safe: tuple[str, ...]
    false_unsafe: tuple[str, ...]
    unresolved: tuple[str, ...]

    def assert_no_false_safe(self):
        self.assert_exact_parity()

    def assert_exact_parity(self):
        if self.false_safe or self.false_unsafe or self.unresolved:
            raise AssertionError(f"false-safe={self.false_safe}, false-unsafe={self.false_unsafe}, "
                                 f"unresolved={self.unresolved}")


def compare_backward_vs_forward(scene: SceneGeometry, contracts=GRID, delays=DELAYS,
                                *, budget=None, dt=.02, max_steps=10000,
                                conditional_recovery: bool = False,
                                front_stop_decel: float | None = None,
                                low_speed_brake_threshold_mps: float = 0.0,
                                allow_hidden_rolling: bool = True,
                                use_executable_profile: bool = False, hidden_sweeps=()) -> ParityReport:
    contracts, delays = tuple(contracts), tuple(delays)
    options = dict(budget=budget, conditional_recovery=conditional_recovery,
                   front_stop_decel=front_stop_decel, allow_hidden_rolling=allow_hidden_rolling,
                   low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                   use_executable_profile=use_executable_profile, hidden_sweeps=hidden_sweeps)
    backward = evaluate_backward_library(scene, contracts, delays, **options)
    forward = evaluate_forward_library(scene, contracts, delays, dt=dt, max_steps=max_steps, **options)
    false_safe, false_unsafe, unresolved = [], [], []
    nb = nf = 0
    for b, f in zip(backward, forward, strict=True):
        if b.policy_id != f.policy_id:
            raise AssertionError("policy budget mismatch")
        if Feasibility.SEARCH_UNRESOLVED in (b.status, f.status):
            unresolved.append(b.policy_id)
            continue
        safe_b, safe_f = b.status == Feasibility.FEASIBLE, f.status == Feasibility.FEASIBLE
        nb += safe_b
        nf += safe_f
        if safe_b != safe_f:
            (false_safe if safe_b else false_unsafe).append(b.policy_id)
    return ParityReport(len(backward)-len(unresolved), nb, nf, tuple(false_safe),
                        tuple(false_unsafe), tuple(unresolved))


Pool = Mapping[str, tuple[str, float]]


@dataclass(frozen=True, slots=True)
class NestedPolicyLibrary:
    """Immutable fixed-grid frontiers. Direct construction also supports fixtures.

    A fixture without separate benign scores uses its supplied scores in
    both worlds. Generated policies use the same physical support at all
    priors, and mix the hazard and benign utilities *before* maximization.
    """

    contracts: tuple[str, ...]
    pools: Mapping[float, Pool]
    base_utility: float
    latest_feasible_delay: float | None = None
    complete: bool = True
    benign_utilities: Mapping[str, float] = field(default_factory=dict)
    base_benign: float | None = None
    evaluations: tuple[PolicyEvaluation, ...] = ()
    T: float | None = None

    def __post_init__(self):
        grid = tuple(self.contracts)
        if (not grid or len(set(grid)) != len(grid) or 0. not in self.pools
                or type(self.complete) is not bool
                or not 0. <= self.base_utility <= 1.):
            raise ValueError("invalid fixed grid or base utility")
        pools = {}
        previous = None
        for delay in sorted(self.pools):
            pool = dict(self.pools[delay])
            if not isfinite(delay) or delay < 0 or not pool:
                raise ValueError("invalid delay or empty pool")
            if previous is None:
                for key, entry in pool.items():
                    q, score = entry
                    if (not isinstance(key, str) or not key or type(entry) is not tuple
                            or q not in grid or not 0 <= score <= 1):
                        raise ValueError("invalid policy or utility")
            elif any(k not in previous or previous[k] != val for k, val in pool.items()):
                raise ValueError("waiting policies must be nested with identical scores")
            pools[delay] = MappingProxyType(pool)
            previous = pool
        if self.latest_feasible_delay is not None and self.latest_feasible_delay not in pools:
            raise ValueError("deadline must be a tested delay")
        benign = dict(self.benign_utilities)
        if benign and (benign.keys() != pools[0.].keys() or self.base_benign is None
                       or not 0 <= self.base_benign <= 1
                       or any(not 0 <= u <= 1 for u in benign.values())):
            raise ValueError("expected a matched benign utility for each policy")
        object.__setattr__(self, "contracts", grid)
        object.__setattr__(self, "pools", MappingProxyType(pools))
        object.__setattr__(self, "benign_utilities", MappingProxyType(benign))

    def frontier(self, delay_s: float, levels=(0.,)):
        return boundary.delay_frontier(self.contracts, self.pools[0.], self.pools[delay_s], levels)

    def weighted_pools(self, threat_score: float):
        if not 0. <= threat_score <= 1.:
            raise ValueError("invalid prior")
        if not self.benign_utilities or threat_score == 1.:
            return self.pools, self.base_utility
        p = float(threat_score)
        mixed = {k: (q, p*u + (1-p)*self.benign_utilities[k])
                 for k, (q, u) in self.pools[0.].items()}
        return ({d: {k: mixed[k] for k in pool} for d, pool in self.pools.items()},
                p*self.base_utility + (1-p)*self.base_benign)


def build_nested_delay_library(scene: SceneGeometry, contracts=GRID, delays=DELAYS, *,
                               budget=None, forward=False, dt=.02, max_steps=10000,
                               conditional_recovery: bool = False,
                               front_stop_decel: float | None = None,
                               low_speed_brake_threshold_mps: float = 0.0,
                               allow_hidden_rolling: bool = True,
                               use_executable_profile: bool = False, follower_horizons=None,
                               hidden_sweeps=()) -> NestedPolicyLibrary:
    """Score each causal policy once, then union suffixes on the fixed grid.

    B0 never diverges and belongs to every pool. If unsafe or missing, the
    no-preparation recovery option has zero hazard utility. This fallback
    occupies the base slot at every delay and never certifies physical
    feasibility or extends the latest verified intervention deadline.
    """
    contracts, delays = tuple(contracts), tuple(delays)
    options = dict(budget=budget, conditional_recovery=conditional_recovery,
                   front_stop_decel=front_stop_decel, allow_hidden_rolling=allow_hidden_rolling,
                   low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                   use_executable_profile=use_executable_profile, follower_horizons=follower_horizons,
                   hidden_sweeps=hidden_sweeps)
    if forward:
        rows = evaluate_forward_library(scene, contracts, delays, dt=dt, max_steps=max_steps, **options)
    else:
        rows = evaluate_backward_library(scene, contracts, delays, **options)
    return _library_from_rows(contracts, delays, rows, scene.T)


def _library_from_rows(contracts, delays, rows, T):
    """Build nested pools from verified rows in delay-major contract order."""
    base = rows[0]
    fallback = BASE if base.status == Feasibility.FEASIBLE else "mitigation"
    suffix = {fallback: (BASE, base.utility)}
    benign = {fallback: base.benign_utility}
    by_delay = {d: {} for d in delays}
    complete = base.status != Feasibility.SEARCH_UNRESOLVED
    for row in rows[1:]:
        if row.status == Feasibility.SEARCH_UNRESOLVED:
            complete = False
        elif row.status == Feasibility.FEASIBLE and row.reason != "base_override":
            by_delay[row.delay_s][row.policy_id] = (row.contract_id, row.utility)
            benign[row.policy_id] = row.benign_utility
    pools = {}
    latest = None
    for d in reversed(delays):
        if latest is None and by_delay[d]:
            latest = d
        suffix.update(by_delay[d])
        pools[d] = suffix.copy()
    return NestedPolicyLibrary(tuple(c.contract_id for c in contracts), pools, base.utility,
                               latest, complete, benign, base.benign_utility, rows, T)
