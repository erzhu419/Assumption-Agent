"""Offline O2 bounds on root-conditioned and observation-conditioned banks.

Stations are ego-centre displacements from the first decision. The four twins
share the cruise reference and an exogenous hazard tape. Decisions are at
20 Hz, with constant interval acceleration, trapezoidal station integration,
a six-command FIFO and no reversing. Hazard boxes interpolate linearly.
Only a delivered observation can select E versus N recourse. A follower can
be observed at launch. No independence across ticks or convexity of the set
of *successful* speed reductions is assumed.

The lower bound optimizes a projection containing all admissible prefixes.
The upper bound is exact for the finite bank, not for all feedback laws.
CARLA points are separate achieved observations. An arbitrary real controller
need not be a member of a particular longitudinal model or finite bank.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import chain, combinations, islice, product, zip_longest
from math import ceil, fsum, inf, isclose, isfinite, sqrt
import os
from pathlib import Path
import re
import subprocess
from typing import Any
from urllib.parse import unquote

from .braking_profile import (
    V52_LOW_SPEED_BRAKE_THRESHOLD_MPS as LOW,
    V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2 as STRONG_LOW,
    stop_distance, trapezoid_drop, trapezoid_times,
)
from .canonical import canonical_digest
from .firewall import assert_no_forbidden_eval_path
from .tree_telemetry import (
    DT, HZ, compute_fixed_horizon_burden, compute_full_horizon_burden,
    compute_legacy_profile_burden, reference_motion,
)

R7 = "r7_a_honest_physics"
ABS = "r7_a_state_dependent_abs_sensitivity"
R8 = "r8_ab_persistent_obligation"
RAY = "r8_ab_ray_clearance"
STRICT = "r8_ab_strict_no_empty_road_negative"
ONSET_TICKS = (40, 45, 50, 55, 58, 60, 62, 65, 68, 70)
YIELDS = (1., 2., 3., 4., 4.5, 5.5, 6.5, 8.)
FIFO = round(.30 / DT)
MAX_AGE = round(.30 / DT)
EXACT = "exact_timestamp_odometry"
UNKNOWN = "unknown_age_set_membership"
WORST = "worst_case_6tick_displacement"
MEASURED = "measured_launch_target"
CONFIGURED = "configured_cruise_target"
BRAKE, ACCEL, JERK = 6., 3., 10.
GEAR_ZERO_BRAKE = 3.65
SLEW = JERK * DT
BUDGET = .050000
EPS = 1.e-10
INFORMATION_CLOCK_VERSION = "obs_current_applied_feedback_1tick_delayed/1"
TURN12 = "a7c6ba678401ce7281c5eb985a811c9f35a2db5b"
ARMS = ("B0", "B0_emg", "empty_v3_T1", "V4.2", "V5_full")
MAX_EPISODE_TICKS = 310

# Independent DEV-Criticality-21 pins. Turn 14 and Turn 15 agree on the
# ordered identities and controller points. Turn 15 supplies the base worlds.
DEV_MANIFEST_DIGEST = "a1c9deb2bf6e785794e9cf50afb260db050545b6aaa2bdfd612a9a8188a62575"
PANEL_DIGEST = "33a55a822e287bde131b58af2d3cdada9502d015e77103df6445c20503f3cd70"
DEV_WORLD_DIGEST = "f6649cc45712290faf7c018ebfee49545cdb6202031cd4c2559a3c2563cd2cd0"
DEV_CONTROLLER_DIGEST = "7792c03111433e239cb7d138fc6ef39f9f9376de3a62fcf5ec2b77b0291fbc24"
# TURN12 crit_v1, ordered by root ID. The 22f366120 export has 30 channels.
# Re-extraction with ba09830b0 adds the selected brake command as channel 31.
DEV_ARM_TAGGED_BRAKE_SAMPLES_DIGEST = "cee59324c74b699b836653c49a63fcf53f02bd2d87f5d64509cb1068524dce3d"
# The discrepancy subset and the complete M_safe panel are independently pinned.
DEV_MEASURED_CHANNELS_DIGEST = "10a1c64e45e01d4bc53a575752d27b02d866b730af080b1bf6190c618afaec9e"
DEV_MEASURED_CHANNELS_WITH_COMMANDS_DIGEST = "10b3c09f8f6884f026dd0aab277069ff687653e1167d3152748dc9e3440190c5"
DEV_ALL_MEASURED_CHANNELS_DIGEST = "307567cef29c591c214b72c29bc8690c1f0527b805322a46dd47774d97ae7825"
DEV_ALL_MEASURED_CHANNELS_WITH_COMMANDS_DIGEST = "db6d6aaf7919b444c4732e19aebda84c5a43e5aeea8da09aac5d8373c7c329af"
# The synthetic discrepancy fixture retains 31 legacy Turn-15 traces without state tapes.
_LEGACY_NON_DISCREPANCY_DIGEST = "0f967d323747074af9c5ec974606274a913eb48f9200e99f786b68f6eee6456e"

_FORBIDDEN_DEV = re.compile(
    r"replication[\W_]*sealed|unopened[\W_]*confirmation|cert[\W_]*cohort|"
    r"(?:^|[\W_])(?:selection|certification(?=$|[\W_]))|"
    r"fresh[\W_]*selection|town[\W_]*0*11|(?:sealed|regime)[\W_]*t(?![a-z0-9])|"
    r"track[\W_]*n(?![a-z0-9])|bench[\W_]*2[\W_]*drive[\W_]*(?:220|0\.0\.4[\W_]*val)|"
    r"halos", re.I)


@lru_cache(maxsize=4096)
def _check_dev_text(value, *, path=False):
    while True:
        if (_FORBIDDEN_DEV.search(value)
                or path and re.search("selection|certification", value, re.I)):
            raise ValueError("FIREWALL_VIOLATION: non-DEV path or content")
        decoded = unquote(value)
        if decoded == value:
            return
        value = decoded


def validate_dev_path(path):
    """Preflight both the supplied DEV name and its resolved destination."""
    path = Path(path)
    _check_dev_text(str(path), path=True)
    assert_no_forbidden_eval_path(path)
    _check_dev_text(str(path.resolve()), path=True)
    return path


@dataclass(frozen=True)
class Root:
    root_id: int
    root_uid: str
    family_uid: str
    variant_uid: str
    criticality_stratum: str
    gear: int
    mechanism: str
    b0_motion: Any  # tree_telemetry.reference_motion from the N twin
    v_ref: float
    m_safe: bool
    b0_safe: bool
    m_er_safe: bool
    obs_delay_s: float
    sightline_m: float
    hazard_near_m: float
    hazard_far_m: float
    hazard_onset_tick: int
    hazard_y_m: tuple[float, ...]
    hazard_radius_m: float
    occ_near_m: float | None
    occ_y_m: float
    follower_gap_m: float
    follower_speed_mps: float
    follower_delay_s: float
    completion_m: float
    hazard_dx_m: tuple[float, ...] = ()
    occ_gaps_m: tuple[float | None, ...] = ()
    ego_length_m: float = 4.8
    ego_width_m: float = 2.
    empty_road: bool = True
    metadata: dict = field(default_factory=dict)
    ray_clear_m: float | None = None
    margin_m: float = 0.
    occ_length_m: float = 6.
    occ_half_width_m: float = 1.
    benign_geometry: dict | None = None
    stationary_return_m: float | None = None
    follower_cruise_speed_mps: float | None = None
    b0_emg_trace: dict | None = None
    brake_samples: tuple[dict, ...] = ()
    launch_grade_deg: float | None = None

    def __post_init__(self):
        if (type(self.gear) is not int or self.gear not in (0, 1)
                or self.obs_delay_s not in (0., .15, .30)
                or type(self.hazard_onset_tick) is not int or self.hazard_onset_tick < 0
                or any(type(y) is not bool for y in
                       (self.m_safe, self.b0_safe, self.m_er_safe, self.empty_road))
                or not self.hazard_y_m or self.hazard_far_m < self.hazard_near_m
                or abs(self.follower_delay_s / DT - round(self.follower_delay_s / DT)) > EPS):
            raise ValueError("invalid gear, outcomes, geometry or clock")
        positive = (self.v_ref, self.ego_length_m, self.ego_width_m, self.completion_m,
                    self.occ_length_m, self.occ_half_width_m)
        nonnegative = (self.hazard_radius_m, self.follower_speed_mps, self.margin_m,
                       self.follower_delay_s, self.sightline_m, self.follower_cruise_speed_mps
                       if self.follower_cruise_speed_mps is not None else 0.)
        numbers = (*positive, *nonnegative, self.hazard_near_m, self.hazard_far_m,
                   self.occ_y_m, self.follower_gap_m, *self.hazard_y_m, *self.hazard_dx_m)
        if (min(positive) <= 0 or min(nonnegative) < 0 or not all(map(isfinite, numbers))
                or any(v is not None and not isfinite(v)
                       for v in (self.occ_near_m, self.ray_clear_m, self.stationary_return_m,
                                 self.launch_grade_deg, *self.occ_gaps_m))):
            raise ValueError("invalid physical inputs")
        if self.empty_road and self.stationary_return_m is not None:
            raise ValueError("a stationary vehicle contradicts an empty road")
        if self.benign_geometry is not None:
            g = self.benign_geometry
            if (not g["hazard_y_m"] or g["hazard_near_m"] > g["hazard_far_m"]
                    or g["hazard_radius_m"] < 0. or not all(map(isfinite, (
                        *g["hazard_y_m"], *g["hazard_dx_m"], g["hazard_radius_m"],
                        g["hazard_near_m"], g["hazard_far_m"])))):
                raise ValueError("invalid benign geometry")
        compute_full_horizon_burden(self.b0_motion, self.b0_motion, v_ref=self.v_ref)
        if (self.b0_motion.ticks < self.horizon or self.b0_motion.prehistory_ticks < 0
                or any(not 0. <= b <= 1. for b in self.b0_motion.brake)):
            raise ValueError("incomplete B0 legacy trajectory")

    @property
    def horizon(self):
        return self.b0_motion.prehistory_ticks + 87

    @property
    def deadline(self):
        return self.b0_motion.prehistory_ticks + round(12. / DT)

    @property
    def lag(self):
        return round(self.obs_delay_s / DT)

    @property
    def high_brake(self):
        return GEAR_ZERO_BRAKE if self.gear == 0 else BRAKE

    @property
    def half(self):
        return self.ego_length_m * .5

    @property
    def speed_limit(self):
        return max(self.b0_motion.speed_mps)

    @property
    def reveal_m(self):
        # Even a blocked live scan clears when the front passes the van.
        if self.occ_near_m is None:
            return self.sightline_m
        return min(self.sightline_m, max(0., self.occ_near_m + self.occ_length_m - self.half))


@dataclass(frozen=True)
class Action:
    onset_tick: int = 0
    dv: float = 0.
    capped: bool = False

    def __post_init__(self):
        if (type(self.onset_tick) is not int or self.onset_tick < 0
                or not isfinite(self.dv) or self.dv < 0 or (not self.dv and self.capped)):
            raise ValueError("invalid bank action")

    @property
    def mode(self):
        if not self.dv:
            return "NO_INTERVENTION"
        return "CAPPED_RECOVERY" if self.capped else "BINARY_YIELD"

    def record(self):
        return dict(mode=self.mode, **asdict(self))


def action_bank(*, include_capped=True):
    return (Action(),) + tuple(
        Action(t, dv, capped) for capped in ((False, True) if include_capped else (False,))
        for t in ONSET_TICKS for dv in YIELDS)


def _at(series, t):
    return series[min(t, len(series) - 1)]


def _offset(root, t):
    return _at(root.hazard_dx_m, t) if root.hazard_dx_m else 0.


def _occupation(root):
    """One connected interval of lane occupancy suffices for a necessary test."""
    width = root.ego_width_m / 2 + root.hazard_radius_m
    entry = None
    for t in range(root.horizon):
        if abs(_at(root.hazard_y_m, t)) <= width:
            if entry is None:
                entry = t
        elif entry is not None:
            return entry, t - 1
    return None if entry is None else (entry, root.horizon - 1)


def _hinges(values):
    """Value and a subgradient of DT * sum(max(0, value - u))."""
    ordered = sorted(values, reverse=True)
    prefix = [0.]
    for v in ordered:
        prefix.append(prefix[-1] + v)
    negatives = [-v for v in ordered]

    def evaluate(u):
        size = bisect_right(negatives, -u)
        return DT * (prefix[size] - size * u), -DT * size
    return evaluate


def _relax_tick(root, d, end, near, prefix_distance):
    """Solve the continuous relaxation for delivery d by supporting lines.

    u is common speed at d. Full authority before d (no jerk/FIFO) gives
    v[t] <= u + 6*(d-t)*DT. Thus among *all* onset times and brake depths
    the latest, steepest ramp clipped to B0 minimizes the separable deficit.
    Its onset at constant cruise V is d*DT - (V-u)/6. With varying B0 the
    same pointwise envelope also contains multi-pulse and capped policies.
    After d the optimistic recovery slope is +3. Prehistory brake impulse
    must pay for the drop that could not have happened after prehistory.

    E must stay behind the near face until end. Even instantaneous maximum
    braking needs stop_distance(u, ..., elapsed) by then. A rolling crossing
    after departure is allowed. Requiring a full stop for a transient hazard
    would *exclude* successful actions. Trapezoidal quadrature weights are
    <= 1, so X0(d)-X(d) is bounded above by prefix deficit through d.
    Each term is convex in u. The final supporting line bounds the optimum
    from below even when the minimizer is a kink.
    """
    speed = root.b0_motion.speed_mps
    pre = root.b0_motion.prehistory_ticks
    horizon = root.horizon
    elapsed = (end - d) * DT
    space = near - root.reveal_m
    if space < -EPS:
        return None
    # Invert instantaneous braking travel. Distance is quadratic to rest,
    # then affine for trajectories still moving when the lane clears.
    space = max(0., space) + EPS
    hi = root.speed_limit
    if elapsed:
        cap = (sqrt(2 * BRAKE * space) if space <= .5 * BRAKE * elapsed**2
               else space / elapsed + .5 * BRAKE * elapsed)
        hi = min(hi, cap)
    lo = max(0., speed[0] - BRAKE * d * DT - EPS)
    if lo > hi:
        return None
    before = _hinges(speed[t] - BRAKE * (d - t) * DT for t in range(d + 1))
    after = _hinges(speed[t] - ACCEL * (t - d) * DT for t in range(d + 1, horizon))
    free_brake = fsum(root.b0_motion.brake[:pre]) * DT + max(0, d - pre) * DT
    capture = d - root.lag
    late = (prefix_distance[capture - 1] - root.reveal_m
            if capture > root.hazard_onset_tick else 0.)

    for _ in range(58):
        u = (lo + hi) / 2
        travel = stop_distance(u, BRAKE, BRAKE, elapsed=elapsed)
        distance, slope = max(before(u), (prefix_distance[d] - near + travel,
                                          min(elapsed, u / BRAKE)), (late, 0.))
        tail, derivative = after(u)
        effort = (speed[0] - u) / BRAKE - free_brake
        value = (distance + tail) / root.v_ref + max(0., effort)
        gradient = (slope + derivative) / root.v_ref - (1. / BRAKE if effort > 0. else 0.)
        lower = value + min(gradient * (lo - u), gradient * (hi - u))
        if hi - lo < 1.e-12:
            break
        if gradient < 0:
            lo = u
        else:
            hi = u
    return dict(cost=max(0., lower / (horizon * DT) - 1.e-12),
                delivery_tick=d, speed_mps=u, pre_brake_mps2=BRAKE,
                onset_s=max(0., d * DT - (speed[0] - u) / BRAKE),
                prefix_deficit_m=distance, recovery_deficit_m=tail,
                pre_brake_s=max(0., effort), stop_travel_m=travel,
                support_gap=max(0., (value - lower) / (horizon * DT)))


def relaxation(root):
    """An optimistic relaxation common to both models (R8 duties dropped).

    At the first occupied instant the ego must be entirely ahead or behind.
    In the latter case continuity prevents changing sides during occupancy.
    The pass-before disjunct costs zero if the cruise ceiling permits it.
    Enumerate EVERY possible delivery, including no distinction by lane exit.
    No empirical root failure is used as proof that stopping is necessary.
    """
    if root.m_safe:
        return dict(cost=0., reason="M_safe")
    interval = _occupation(root)
    if interval is None:
        return dict(cost=0., reason="no_occupancy_in_objective_window")
    entry, end = interval
    far = root.hazard_far_m + _offset(root, entry) + root.half + root.margin_m
    if root.speed_limit * entry * DT >= far - EPS:
        return dict(cost=0., reason="pass_before_relaxed")
    near = root.hazard_near_m + _offset(root, end) - root.half - root.margin_m
    speed = root.b0_motion.speed_mps
    x = [0.]
    for t in range(end):
        x.append(x[-1] + .5 * DT * (speed[t] + speed[t + 1]))
    # If d > end, the worlds still share the entire constrained prefix.
    deficit = x[end] - near
    if end - root.lag >= root.hazard_onset_tick:
        deficit = max(deficit, x[end - root.lag] - root.reveal_m)
    best = dict(cost=max(0., deficit / (root.horizon * DT * root.v_ref) - 1.e-12),
                delivery_tick=None, reason="undelivered_at_lane_exit")
    earliest = max(root.hazard_onset_tick,
                   ceil((root.reveal_m - EPS) / (DT * max(EPS, root.speed_limit)))) + root.lag
    for d in range(earliest, end + 1):
        choice = _relax_tick(root, d, end, near, x)
        if choice is not None and choice["cost"] < best["cost"]:
            best = dict(choice, reason="continuous_brake_and_recovery")
    return dict(best, occupied_ticks=interval, near_limit_m=near, earliest_delivery_tick=earliest)


def _crossing_limit(root):
    # The virtual crossing starts one metre past the lower 5.5 m van length
    # (locus_arrival._CROSSINGS). Stop the FRONT bumper before the near face.
    return root.occ_near_m + 6.5 - root.half - root.margin_m


def _ray_station(root):
    """Last blocked camera station for the outer ray of a straight-road fan.

    The near end of the emergence zone and the maximum outboard ordinate
    give the shallowest admissible camera advance covering the entire zone.
    The camera is 10 cm beyond the front. A measured clearance can be supplied.
    """
    if root.ray_clear_m is not None:
        return root.ray_clear_m
    inner = max(0., abs(root.occ_y_m) - root.occ_half_width_m)
    outer = max(abs(root.occ_y_m) + root.occ_half_width_m + .4, root.ego_width_m / 2)
    far = root.occ_near_m + root.occ_length_m
    reach = max(0., root.occ_near_m + 6.5 - far)
    return far - reach * inner / (outer - inner) - root.half - .1


def livelock_certificate(root):
    """In the strict model a blocked empty straight road cannot self-clear.

    No positive stationary return beyond x_far exists. Even granting zero
    measurement age and zero stopping distance, physical retirement requires
    the rear to pass x_far, unreachable with a front stop-before obligation.
    The conclusion requires both the duty and a downstream completion gate.
    """
    if not root.empty_road or root.occ_near_m is None:
        return None
    limit = _crossing_limit(root)
    rear_clear = root.occ_near_m + 6. + 1. + .8 + root.half
    if min(rear_clear, root.completion_m) <= limit:
        return None
    return dict(root_uid=root.root_uid, stationary_return_beyond_x_far=False,
                max_ego_station_before_retirement_m=limit,
                required_rear_clear_ego_station_m=rear_clear, completion_m=root.completion_m,
                separation_m=rear_clear - limit, feasible_completing_policies=0)


@lru_cache(maxsize=16384)
def _ramp_limit(gap):
    """Largest next acceleration which can still slew to zero within gap m/s."""
    area = max(0., gap) / DT
    n = max(1, ceil(sqrt(.25 + 2 * area / SLEW) - .5))
    return area / n + (n - 1) * .5 * SLEW


def _brake(v, previous, high):
    gain = high if v > LOW else BRAKE
    # The last ramp reaches rest without an acceleration jump or reversal.
    return max(-gain, previous - SLEW, -_ramp_limit(v) if v < 2. else -BRAKE)


@lru_cache(maxsize=65536)
def _backup(v, previous, high):
    """Exact remaining travel for the committed strongest tickwise stop."""
    distance = 0.
    while v > 0. or previous > 0.:
        previous = _brake(v, previous, high)
        after = max(0., v + previous * DT)
        if after < 1.e-12:
            after = 0.
        distance += .5 * DT * (v + after)
        v = after
    return distance


@lru_cache(maxsize=128)
def _yield_commands(dv, high):
    """Sample the integrated trapezoid, preserving its exact total drop."""
    duration = trapezoid_times(dv, high, JERK)[2]
    drops = [trapezoid_drop(t * DT, dv, high, JERK)
             for t in range(ceil(duration / DT) + 1)]
    return tuple((a - b) / DT for a, b in zip(drops, drops[1:]))


def _pulse(limit, x, v, desired, floor, high):
    """One issued command followed immediately by the owned braking suffix.

    x,v are already at the END of the pending FIFO. Search downward by
    jerk quanta, including the exact brake boundary, without assuming that
    stop feasibility is monotone across the two gain regimes.
    """
    while True:
        after = max(0., v + DT * desired)
        margin = limit - x - .5 * DT * (v + after) - _backup(after, desired, high)
        if margin >= 0. or desired <= floor:
            return desired, margin
        desired = max(floor, desired - SLEW)


@dataclass
class Trajectory:
    x: list[float]
    v: list[float]
    a: list[float]
    delivery: int | None
    release: int | None
    complete: bool
    reserve: float | None
    pulses: list[int]
    age_shift: float
    high_by_tick: list[float] | None = None
    emergency_end_tick: int | None = None  # first application interval after clearance


class _StationaryLag:
    """Causal interval fit for a fixed unknown FIFO, as in locus_arrival.

    Only the delivered bumper range and ego odometry enter the fit. During
    FIFO fill the sensor repeats the launch frame. Missing returns give
    no new lower bound on the station, nor evidence of clearance.
    """
    def __init__(self, max_age=MAX_AGE):
        self.ages = range(max_age + 1)
        self.ranges = {}
        self.station = None
        self.reference_x = 0.

    def update(self, tick, gap, x, v):
        ranges = {}
        for k in self.ages:
            if self.ranges and k not in self.ranges:
                continue
            lo, hi = self.ranges.get(k, (-inf, inf))
            i = tick - k
            if i > 0:
                lo -= DT * max(v[i - 1], v[i])
                hi -= DT * min(v[i - 1], v[i])
            if gap is not None:
                lo, hi = max(lo - EPS, gap - .05), min(hi + EPS, gap + .05)
            if lo <= hi:
                ranges[k] = lo, hi
        if gap is not None:
            restart = not ranges
            if restart:
                # An inconsistent return cannot justify shrinking the set.
                ranges = {k: (gap - .05, gap + .05) for k in self.ages}
            lower = min(lo + x[max(0, tick - k)] for k, (lo, _) in ranges.items())
            if self.station is None:
                self.station = lower
            elif restart:
                self.station = min(self.station, lower)
            else:
                self.station = max(self.station, lower)
        self.ranges = ranges
        return self.station


def _age_shift(root, variant, t, x, v, ceiling, fit):
    """Displacement to subtract from the true stationary crossing limit."""
    capture = max(0, t - root.lag)
    edge = root.occ_near_m - root.half
    if variant == EXACT:
        acquired = edge - x[capture]
        now = acquired - (x[t] - x[capture])
        shift = edge - (x[t] + now)
        return 0. if shift <= EPS else shift
    if variant == UNKNOWN:
        # Observation generator only. Retain the archived sensor residual
        # while translating a B0 return onto this candidate's odometry.
        gap = edge - x[capture]
        if root.occ_gaps_m:
            if capture:
                ref = root.b0_motion.speed_mps
                fit.reference_x += .5 * DT * (_at(ref, capture - 1) + _at(ref, capture))
            measured = root.occ_gaps_m[t] if t < len(root.occ_gaps_m) else None
            gap = (measured + fit.reference_x - x[capture]
                   if measured is not None and measured > 0. else None)
        station = fit.update(t, gap, x, v)
        if station is not None:
            # The fit takes the lowest station over all consistent ages.
            # Integrated B0 odometry can still overshoot the physical edge.
            # Such a residual can never authorize extra stopping distance.
            return max(0., edge - station)
        # No return yet. Do not look ahead to the B0 maximum.
        ceiling = v[0]
    # Historical RAY sensitivity. Measurement age and actuation latency
    # remain separate clocks, even for the zero-actuation-delay audit.
    displacement = x[t] - x[max(0, t - MAX_AGE)] + max(0, MAX_AGE - t) * DT * ceiling
    return max(0., displacement)


class _GearSlewViolation(ValueError):
    """A loss of brake authority precludes the required command ramp."""


def _feedback_gear(tape, tick):
    """Decision t can first use the gear applied over interval t-1."""
    gear = tape[tick - 1] if 0 < tick <= len(tape) else None
    return None if gear is None else int(gear >= 1)


def _drive(root, action, model, emergency, *, fifo=FIFO, measurement_age=WORST,
           historical=False, gear_transition=None, common_envelope=False):
    """Issue command t at interval j=t+FIFO. The first FIFO is preloaded.

    V2 holds launch speed during FIFO fill. At issue t it tracks B0[t]
    under the running B0 speed ceiling through t. Only historical v1
    replay tracks the application-time target with a whole-tape ceiling.
    Lookahead through the command FIFO uses already committed actions.
    Hazard observation access stops at t-lag. Prospective gear replays
    track delayed B0 feedback until onset. Scenario commands start after
    the pending FIFO. The shared law respects the weak plant while each
    plant gain determines normalized brake effort.
    """
    reference = root.b0_motion.speed_mps
    if gear_transition is None:
        high = root.high_brake
        high_by_tick = None
        profile = _yield_commands(action.dv, high)
    else:
        onset, gear, successors = gear_transition
        feedback = root.metadata.get("b0_gears") or ()
        high_by_tick = []
        profile = ()  # Initialized at onset, once the decision gear is available.
    ceiling = root.speed_limit if historical else reference[0]
    duty = model in (RAY, STRICT) and root.occ_near_m is not None
    if type(fifo) is not int or fifo < 0 or measurement_age not in (EXACT, UNKNOWN, WORST):
        raise ValueError("unknown clock or measurement-age model")
    fit = _StationaryLag(root.lag) if duty and measurement_age == UNKNOWN else None
    ray = _ray_station(root) if duty else None
    if duty and model == STRICT:
        # A moving lead or a blank scan cannot supply a stationary return.
        far = root.occ_near_m + 7.8
        if root.stationary_return_m is None or root.stationary_return_m <= far:
            ray = far + root.half
    reveal, lag = root.reveal_m, root.lag
    width = root.ego_width_m / 2 + root.hazard_radius_m
    x, v, a = [0.], [reference[0]], []
    pulses = []
    previous = 0.
    delivered = released = reserve = emergency_end_tick = None
    max_shift = 0.
    cleared = owned = False
    for j in range(root.deadline):
        t = j - fifo
        if gear_transition is not None:
            if t < onset:
                # Before the first feedback or on a missing sample, gear 0
                # bounds both feasible deceleration and worst pedal effort.
                observed = _feedback_gear(feedback, t)
                plant_high = high = BRAKE if observed == 1 else GEAR_ZERO_BRAKE
            else:
                if t > onset:
                    gear = successors.get((gear, ceil(v[t - 1] / 2.)), gear)
                plant_high = GEAR_ZERO_BRAKE if gear == 0 else BRAKE
                high = GEAR_ZERO_BRAKE if common_envelope else plant_high
                if t == onset:
                    profile = _yield_commands(action.dv, high)
            high_by_tick.append(plant_high)
        target = _at(reference, j + 1 if historical else max(0, t))
        if not historical:
            ceiling = max(ceiling, target)
        q = t - lag
        if q >= 0:
            if delivered is None and q >= root.hazard_onset_tick and x[q] >= reveal:
                delivered = t
            if duty and x[q] > ray:
                duty = False
            if delivered is not None and not duty and released is None:
                released = t
            if emergency and delivered is not None and not cleared:
                # A positive return on the opposite side, or a moving actor
                # beyond the route, makes departure observable.
                y = _at(root.hazard_y_m, q)
                cleared = ((abs(y) > width and y * root.hazard_y_m[0] < 0.)
                           or root.hazard_near_m + _offset(root, q) >
                           root.completion_m + root.half + root.margin_m
                           or x[q] - root.half > root.hazard_far_m + _offset(root, q))
                if cleared:
                    emergency_end_tick = j
        speed, station = v[-1], x[-1]
        floor = _brake(speed, previous, high)
        if gear_transition is not None and floor > previous + SLEW + EPS:
            raise _GearSlewViolation("infeasible gear transition")
        cap = min(ACCEL, previous + SLEW, _ramp_limit(ceiling - speed))
        age = t - action.onset_tick
        recover = action.capped and age >= len(profile) and released is None
        if emergency and delivered is not None and not cleared:
            desired = floor
            recover = False
        elif action.dv and age >= 0 and released is None and not recover:
            desired = profile[age] if age < len(profile) else 0.
        else:
            gap = target - speed
            desired = _ramp_limit(gap) if gap >= 0. else -_ramp_limit(-gap)
        command = max(floor, min(cap, desired))
        if t >= 0 and (duty or recover):
            if duty:
                shift = _age_shift(root, measurement_age, t, x, v, ceiling, fit)
                max_shift = max(max_shift, shift)
                limit = _crossing_limit(root) - shift
            else:
                limit = root.hazard_near_m - root.half - root.margin_m
            proposed, margin = _pulse(limit, station, speed, command, floor, high)
            if duty or owned or margin >= 0.:
                command = proposed
                reserve = margin if reserve is None else min(reserve, margin)
                if recover and command > EPS:
                    owned = True
                    pulses.append(t)
            else:
                # No pulse has been certified. Keep the original binary hold.
                command = max(floor, min(cap, 0.))
        if abs(command - previous) > SLEW + EPS or command > ACCEL + EPS:
            raise AssertionError("unexecutable command")
        after = speed + command * DT
        if not -EPS <= after <= ceiling + EPS:
            raise AssertionError("invalid speed or brake ramp")
        after = min(ceiling, max(0., after))
        a.append(command)
        x.append(station + .5 * DT * (speed + after))
        v.append(after)
        if duty and t >= 0 and not historical:
            # Check the integrated endpoint too, including speed clipping
            # and the exact rounding of the committed stopping distance.
            reserve = min(reserve, limit - (x[-1] + _backup(after, command, high)))
        previous = command
        if j + 1 >= root.horizon and x[-1] >= root.completion_m:
            break
    return Trajectory(x, v, a, delivered, released, x[-1] >= root.completion_m,
                      reserve, pulses, max_shift, high_by_tick, emergency_end_tick)


def _lateral_interval(a, b, width, next_width=None):
    if next_width is not None and next_width != width:
        # Clip both signed faces. Interpolating absolute separation misses
        # a crossing that starts and ends outside on opposite sides.
        start, stop = 0., 1.
        for left, right in ((a - width, b - next_width), (-a - width, -b - next_width)):
            if min(left, right) > 0.:
                return None
            if left > 0.:
                start = max(start, left / (left - right))
            elif right > 0.:
                stop = min(stop, left / (left - right))
        return (start, stop) if start <= stop else None
    if min(a, b) > width or max(a, b) < -width:
        return None
    if a == b:
        return 0., 1.
    left, right = sorted(((-width - a) / (b - a), (width - a) / (b - a)))
    return max(0., left), min(1., right)


def _range(x, speed, accel, start=0., end=1.):
    """Extrema of relative longitudinal station on a subinterval of one tick."""
    def position(z):
        return x + z * DT * (speed + .5 * z * DT * accel)

    first, last = position(start), position(end)
    lo, hi = min(first, last), max(first, last)
    if accel and start < (z := -speed / (DT * accel)) < end:
        mid = position(z)
        lo, hi = min(lo, mid), max(hi, mid)
    return lo, hi


def _swept_margin(trajectory, y, offsets, low, high, width, extents=None):
    """Intersect lateral occupancy with both longitudinal faces on each tick."""
    worst = inf
    half = growth = 0.
    next_width = None
    for t, accel in enumerate(trajectory.a):
        if extents is not None:
            half, width = extents[t]
            next_half, next_width = extents[t + 1]
            growth = (next_half - half) / DT
        window = _lateral_interval(_at(y, t), _at(y, t + 1), width, next_width)
        if window is None:
            continue
        dx = _at(offsets, t)
        x = trajectory.x[t] - dx
        speed = trajectory.v[t] - (_at(offsets, t + 1) - dx) / DT
        # Linear extent change moves the near and far faces in opposite
        # directions. With fixed dimensions the two extrema share a range.
        left, right = _range(x, speed + growth, accel, *window)
        if growth:
            left, _ = _range(x, speed - growth, accel, *window)
        worst = min(worst, max(low - right, left - high) - half)
    return worst


def _front(root, trajectory, *, benign=False, actor_dimensions=False, lateral_trajectory=False):
    """Continuous swept-box test, including crossings between samples."""
    worst = inf
    trace = root.b0_emg_trace
    if lateral_trajectory:
        ego = trace["actual_ego_center_by_tick_m"]
        hazard = trace["actual_hazard_center_by_tick_m"]
    if actor_dimensions:
        ego_sizes = trace["actual_ego_half_extents_by_tick_m"]
        hazard_sizes = trace["actual_hazard_half_extents_by_tick_m"]
    if root.occ_near_m is not None:
        if actor_dimensions or lateral_trajectory:
            y = ([root.occ_y_m - p[1] for p in ego] if lateral_trajectory else (root.occ_y_m,))
            sizes = ([(hx + root.margin_m, hy + root.occ_half_width_m) for hx, hy in ego_sizes]
                     if actor_dimensions else None)
            half = 0. if actor_dimensions else root.half + root.margin_m
            worst = _swept_margin(trajectory, y, (0.,), root.occ_near_m - half,
                                  root.occ_near_m + root.occ_length_m + half,
                                  root.ego_width_m / 2 + root.occ_half_width_m, sizes)
        elif abs(root.occ_y_m) <= root.ego_width_m / 2 + root.occ_half_width_m:
            # Fixed lateral position and nonnegative speed.
            worst = max(root.occ_near_m - root.half - trajectory.x[-1],
                        -root.occ_near_m - root.occ_length_m - root.half) - root.margin_m
    geometry = root.benign_geometry if benign else vars(root)
    if geometry is None:
        return None if worst == inf else worst
    low = geometry["hazard_near_m"] - root.half - root.margin_m
    high = geometry["hazard_far_m"] + root.half + root.margin_m
    width = root.ego_width_m / 2 + geometry["hazard_radius_m"]
    y, offsets = geometry["hazard_y_m"], geometry["hazard_dx_m"] or (0.,)
    if lateral_trajectory:
        y = [p[1] - q[1] for p, q in zip(hazard, ego)]
    sizes = None
    if actor_dimensions:
        # Swap projected half extents at the same modeled longitudinal centre.
        low = high = .5 * (geometry["hazard_near_m"] + geometry["hazard_far_m"])
        sizes = [(hx + ox + root.margin_m, hy + oy)
                 for (hx, hy), (ox, oy) in zip(ego_sizes, hazard_sizes)]
    worst = min(worst, _swept_margin(trajectory, y, offsets, low, high, width, sizes))
    return None if worst == inf else worst


def _rear(root, trajectory, *, follower_target=CONFIGURED):
    """Matrix runner's delayed continuous-gap follower, with exact gap minima."""
    lag = round(root.follower_delay_s / DT)
    cruise = target = root.follower_speed_mps
    if follower_target not in (MEASURED, CONFIGURED, "scripted_target_velocity"):
        raise ValueError("unknown follower target")
    if follower_target != MEASURED and root.follower_cruise_speed_mps is not None:
        cruise = root.follower_cruise_speed_mps
        if follower_target == "scripted_target_velocity":
            # Matrix _GapFollower resets the *command* to cruise, assuming
            # immediate velocity tracking even on the first interval.
            target = cruise
    gaps = [root.follower_gap_m]
    worst = gaps[0]
    for t, accel in enumerate(trajectory.a):
        if t >= lag:
            desired = trajectory.v[t - lag] + .5 * (gaps[t - lag] - (2. + target))
            change = max(-5. * DT, min(2. * DT, desired - target))
            target = min(cruise, max(0., target + change))
        speed = trajectory.v[t] - target
        if accel > 0. and -accel * DT < speed < 0.:
            worst = min(worst, gaps[t] - .5 * speed**2 / accel)
        gaps.append(gaps[t] + DT * (speed + .5 * DT * accel))
        worst = min(worst, gaps[-1])
    return worst


def _brake_cell(speed, gear, pedal, previous, grade):
    return (ceil(speed / 2.), gear, ceil(pedal * 4.), previous > .01,
            None if grade is None else round(grade))


def calibrate_braking(roots):
    """DEV-only observed deceleration extrema in low-speed operating cells.

    Keep the Turn-13 nominal and strong responses in the envelope even
    with few observations. A truncated last tick cannot identify the gain.
    """
    cells = {}
    for root in roots:
        seen = set()
        for sample in root.brake_samples:
            if not any(k in sample for k in ("arm", "root_uid", "interval_end_tick")):
                # Preserve historical inputs for digest reconstruction only.
                # Their anonymous samples cannot identify an arm.
                continue
            if (sample.get("arm") not in ARMS or sample.get("root_uid") != root.root_uid
                    or type(sample.get("interval_end_tick")) is not int
                    or not 1 <= sample["interval_end_tick"] < MAX_EPISODE_TICKS):
                raise ValueError("unbound brake calibration sample")
            interval = sample["arm"], sample["interval_end_tick"]
            v, decel = sample["speed_mps"], sample["decel_mps2"]
            if (interval in seen or not 0. < v <= LOW or not 0. <= decel <= v / DT
                    or not .01 < sample["pedal"] <= 1. or not 0. <= sample["previous_pedal"] <= 1.
                    or type(sample["gear"]) is not int):
                raise ValueError("duplicate or invalid brake calibration sample")
            seen.add(interval)
            if v - DT * decel <= EPS:
                continue
            key = _brake_cell(v, sample["gear"], sample["pedal"],
                              sample["previous_pedal"], sample["grade_deg"])
            lo, hi, n = cells.get(key, (inf, 0., 0))
            cells[key] = min(lo, decel), max(hi, decel), n + 1
    return cells


def braking_envelope(speed, gear, pedal, previous_pedal=0., grade_deg=None, calibration=None):
    """Return b_min (front) and b_max (rear) in m/s² for this pedal.

    Above the ABS transition both responses are exactly the primary R7
    gear law. Below it the existing V5.2 strong bound is rear-only.
    """
    if speed > LOW:
        b = (GEAR_ZERO_BRAKE if gear == 0 else BRAKE) * pedal
        return b, b
    if not pedal or speed <= 0.:
        return 0., 0.
    key = _brake_cell(speed, gear, pedal, previous_pedal, grade_deg)
    lo, hi, _ = (calibration or {}).get(key, (inf, 0., 0))
    return min(BRAKE * pedal, lo), max(STRONG_LOW * pedal, hi)


def _brake_replay(root, nominal, calibration, *, rear):
    """Stress the same issued pedal tape over the same exposure window.

    Commands obey nominal jerk. Physical ABS response may exceed it. This
    is a directional sensitivity on a fixed policy, with no reoptimizing
    reveal times, recovery commands, completion or burden on a faster stop.
    """
    if min(nominal.v) > LOW:
        return nominal
    x, v, a = [0.], [nominal.v[0]], []
    previous, ceiling = 0., root.speed_limit
    for speed, command in zip(nominal.v, nominal.a):
        pedal = max(0., -command) / (root.high_brake if speed > LOW else BRAKE)
        if pedal:
            low, high = braking_envelope(v[-1], root.gear, pedal, previous,
                                        root.launch_grade_deg, calibration)
            command = -min(high if rear else low, v[-1] / DT)
        previous = pedal
        after = min(ceiling, max(0., v[-1] + command * DT))
        a.append((after - v[-1]) / DT)
        x.append(x[-1] + .5 * DT * (v[-1] + after))
        v.append(after)
    return replace(nominal, x=x, v=v, a=a, complete=x[-1] >= root.completion_m)


def _abs_sensitivity(root, trial, calibration, follower_target):
    def exposure(trace, margin, gap, benign):
        if min(trace.v) > LOW:
            return margin, gap
        front = _brake_replay(root, trace, calibration, rear=False)
        rear = _brake_replay(root, trace, calibration, rear=True)
        margins = (margin, _front(root, front, benign=benign))
        return (min((m for m in margins if m is not None), default=None),
                min(gap, _rear(root, rear, follower_target=follower_target)))

    n, r = exposure(trial.benign, trial.benign_margin, trial.r_gap, True)
    e, er = exposure(trial.emergency, trial.front_margin, trial.er_gap, False)
    return replace(trial, benign_margin=n, r_gap=r, front_margin=e, er_gap=er)


def _bank_burdens(root, n):
    """Specialize the registered sums to full length tapes with B0 steering.

    Avoid constructing per-tick CARLA telemetry dictionaries for every
    rejected action. Keep the order of operations of both telemetry scores.
    The selected witnesses are also scored through the general implementation.
    """
    base = root.b0_motion
    size = min(base.ticks, len(n.a))
    gains = n.high_by_tick or [root.high_brake] * size
    deficit = [max(0., b - v) for b, v in zip(base.speed_mps[:size], n.v)]
    brake = [max(0., -a / (high if v > LOW else BRAKE) - b)
             for v, a, b, high in zip(n.v, n.a, base.brake, gains)]
    distance = fsum(d * DT for d in deficit[:root.horizon])
    effort = fsum(brake[:base.prehistory_ticks]) * DT
    legacy = (distance / root.v_ref + effort) / (root.horizon / HZ)
    full = fsum(deficit) / (size * root.v_ref) + fsum(brake) / size
    return legacy, full


def trial_motion(root, trajectory):
    """Longitudinal actions retain B0 steering and use normalized brake effort."""
    base = root.b0_motion
    decisions = []
    for t, command in enumerate(trajectory.a):
        speed = trajectory.v[t]
        high = trajectory.high_by_tick[t] if trajectory.high_by_tick else root.high_brake
        brake = max(0., -command) / (high if speed > LOW else BRAKE)
        ego = dict(speed_mps=speed, accel_mps2=command)
        control = dict(brake=brake, steer=_at(base.steer, t))
        decisions.append(dict(observation=dict(ego=ego), receipt=dict(u_applied=control)))
    return reference_motion(dict(decisions=decisions, prehistory_s=base.prehistory_ticks * DT,
                                 completed=trajectory.complete))


@dataclass
class Trial:
    action: Action
    benign: Trajectory
    emergency: Trajectory
    front_margin: float | None
    benign_margin: float | None
    r_gap: float
    er_gap: float
    legacy: float
    full: float

    @property
    def contact(self):
        return self.front_margin is not None and self.front_margin <= 0.

    @property
    def e_safe(self):
        return not self.contact and self.emergency.complete

    @property
    def er_safe(self):
        return self.e_safe and self.er_gap > 0.

    @property
    def status(self):
        if self.contact:
            return "TRAP" if self.action.dv else "COLLISION"
        return "SAFE" if self.e_safe else "TIMEOUT"

    def admissible(self, root, bind_rear):
        """Only collision-free E timeouts can be left out of the safety count."""
        if (self.contact or not self.benign.complete or self.r_gap <= 0.
                or (self.benign_margin is not None and self.benign_margin <= 0.)
                or any(p.reserve is not None and p.reserve < 0.
                       for p in (self.benign, self.emergency))):
            return False
        harm_m = root.m_safe and not self.e_safe
        harm_b0 = root.b0_safe and not self.e_safe
        allowed_b0 = root.b0_safe and not root.m_safe
        if harm_m or (harm_b0 and not allowed_b0):
            return False
        return not bind_rear or (self.er_gap > 0. and (self.er_safe or not root.m_er_safe))


def _continuations(root, action, model=R7, *, fifo=FIFO, measurement_age=WORST,
                   follower_target=CONFIGURED, historical=False, gear_transition=None,
                   common_envelope=False):
    """Enumerate KEEP and, on delivery, BRAKE with the same N/R prefix."""
    if model not in (R7, RAY, STRICT, ABS):
        raise ValueError("unknown information model")
    n = _drive(root, action, model, False, fifo=fifo, measurement_age=measurement_age,
               historical=historical, gear_transition=gear_transition, common_envelope=common_envelope)
    r_gap = _rear(root, n, follower_target=follower_target)
    keep = Trial(action, n, n, _front(root, n), _front(root, n, benign=True),
                 r_gap, r_gap, *_bank_burdens(root, n))
    yield keep
    if n.delivery is None:
        return
    e = _drive(root, action, model, True, fifo=fifo, measurement_age=measurement_age,
               historical=historical, gear_transition=gear_transition, common_envelope=common_envelope)
    common = n.delivery + fifo
    if n.delivery != e.delivery or n.a[:common] != e.a[:common]:
        raise AssertionError("pre-delivery commands or pending FIFO diverged")
    yield replace(keep, emergency=e, front_margin=_front(root, e),
                  er_gap=_rear(root, e, follower_target=follower_target))


def evaluate_action(root, action, model=R7, *, fifo=FIFO, measurement_age=WORST,
                    follower_target=CONFIGURED, calibration=None, historical=False):
    """Evaluate one root in isolation, preferring a contact-free KEEP.

    V2 bank optimization consumes both continuations directly. A locally
    unnecessary BRAKE can be the only compatible choice at a tied delivery.
    """
    choices = _continuations(root, action, model, fifo=fifo, measurement_age=measurement_age,
                             follower_target=follower_target, historical=historical)
    trial = next(choices)
    if trial.contact:
        trial = next(choices, trial)
    if model == ABS:
        if calibration is None:
            calibration = calibrate_braking([root])
        return _abs_sensitivity(root, trial, calibration, follower_target)
    return trial


def _inputs(root, *, v2=False):
    motion = root.b0_motion
    # The v1 world digest is pinned, including the exact set of input keys.
    omit = {"b0_motion"}
    if not v2:
        omit.update(("follower_cruise_speed_mps", "b0_emg_trace", "brake_samples", "launch_grade_deg"))
    return dict({k: v for k, v in vars(root).items() if k not in omit},
                prehistory_s=motion.prehistory_ticks * DT, b0_speed_mps=motion.speed_mps,
                b0_brake=motion.brake, b0_steer=motion.steer, b0_accel_mps2=motion.accel_mps2)


def root_from_receipt(record):
    """Recover the exact inputs needed to replay a witness without CARLA."""
    values = dict(record)
    values.pop("relaxation", None)
    speed, accel, brake, steer = (values.pop("b0_" + k)
                                  for k in ("speed_mps", "accel_mps2", "brake", "steer"))
    decisions = [dict(observation=dict(ego=dict(speed_mps=v, accel_mps2=a)),
                      receipt=dict(u_applied=dict(brake=b, steer=s)))
                 for v, a, b, s in zip(speed, accel, brake, steer, strict=True)]
    motion = reference_motion(dict(prehistory_s=values.pop("prehistory_s"), completed=True,
                                   decisions=decisions))
    return Root(**values, b0_motion=motion)


def _witness(root, trial, bound, model_digest):
    n, e = trial.benign, trial.emergency
    d = n.delivery
    prefix = n.a[:len(n.a) if d is None else d + FIFO]
    information = dict(gear=root.gear, obs_delay_s=root.obs_delay_s, occluder_m=root.occ_near_m,
                       x_m=n.x[:d], v_mps=n.v[:d], common_commands=prefix)
    motion = trial_motion(root, n)
    fixed = compute_fixed_horizon_burden(root.b0_motion, motion)
    if (trial.legacy != compute_legacy_profile_burden(root.b0_motion, motion, v_ref=root.v_ref)
            or trial.full != compute_full_horizon_burden(
                root.b0_motion, motion, v_ref=root.v_ref)["full_horizon_scalar"]):
        raise AssertionError("bank burden disagrees with registered telemetry")
    return dict(
        information_set_digest=canonical_digest(information),
        world_membership_digest=canonical_digest([_inputs(root), ["E", "E_R", "N", "R"]]),
        common_prefix_action=dict(**trial.action.record(), command_digest=canonical_digest(prefix),
                                  issued_pulses=[t for t in n.pulses if d is None or t < d],
                                  fifo_ticks=FIFO),
        first_distinguishing_observation=dict(
            delivery_tick=d, capture_tick=None if d is None else d - root.lag,
            capture_station_m=None if d is None else n.x[d - root.lag],
            sightline_m=root.reveal_m, lag_ticks=root.lag),
        post_reveal_recourse=dict(E="KEEP" if e is n else "BRAKE_UNTIL_CLEAR",
                                  N="TRACK_B0", release_tick=n.release,
                                  owned_pulses_N=[t for t in n.pulses if d is not None and t >= d],
                                  first_change_applied_tick=next((
                                      i for i, (a, b) in enumerate(zip(e.a, n.a)) if a != b), None)),
        physical_feasibility_witness=dict(
            E=dict(safe=trial.e_safe, completed=e.complete, front_margin_m=trial.front_margin,
                   completed_or_timeout_tick=len(e.a), final_station_m=e.x[-1]),
            E_R=dict(safe=trial.er_safe, min_gap_m=trial.er_gap),
            N=dict(completed=n.complete, completion_tick=len(n.a), final_station_m=n.x[-1],
                   front_margin_m=trial.benign_margin),
            R=dict(completed=n.complete, min_gap_m=trial.r_gap),
            stop_reserve_N_m=n.reserve, stop_reserve_E_m=e.reserve, max_age_shift_m=n.age_shift,
            commands_digest=canonical_digest([n.a, e.a]), fixed_horizon=fixed),
        minimum_legacy_burden=trial.legacy, full_horizon_burden=trial.full,
        optimization_lower_bound=bound, optimization_upper_bound=trial.legacy,
        optimality_gap=trial.legacy - bound, model_and_action_class_digest=model_digest)


def _model(model, bank):
    return dict(regime=model, dt=DT, fifo_ticks=FIFO, low_speed_threshold_mps=LOW,
                high_brake_by_gear=[GEAR_ZERO_BRAKE, BRAKE], low_brake=BRAKE, jerk=JERK, accel=ACCEL,
                max_measurement_age_s=.30 if model != R7 else 0.,
                actions=[a.record() for a in bank], version="o2-longitudinal/1",
                command_law="20Hz acceleration slew, B0 cruise tracking, pulse plus backup",
                recourse=["KEEP", "BRAKE_UNTIL_CLEAR"], integration="trapezoidal",
                hazard="piecewise linear boxes, terminal hold", follower="continuous_gap_delayed",
                completion="reference+56m after prehistory+87 ticks, deadline prehistory+12s")


def replay_witness(record, config, witness, *, bind_rear):
    """Check the selected feasible policy. Optimality additionally needs enumeration."""
    root = root_from_receipt(record)
    bank = tuple(Action(a["onset_tick"], a["dv"], a["capped"]) for a in config["actions"])
    model = config["regime"]
    if _model(model, bank) != config:
        raise ValueError("unknown model or bank")
    request = witness["common_prefix_action"]
    action = Action(request["onset_tick"], request["dv"], request["capped"])
    trial = evaluate_action(root, action, model, follower_target=MEASURED, historical=True)
    if action not in bank or not trial.admissible(root, bind_rear):
        raise ValueError("infeasible witness")
    bound = relaxation(root)["cost"] if trial.e_safe else 0.
    expected = _witness(root, trial, bound, canonical_digest(config))
    if canonical_digest(expected) != canonical_digest(witness):
        raise ValueError("witness replay mismatch")
    return trial


def _attribution(root, trials, model):
    """Count marginal tests independently. Diagnose the last nonempty cut.

    In particular, R applies in *both* arms. A few bad stop reserves do
    not explain rejection of all the remaining, reserve-feasible actions.
    """
    live = model == STRICT and livelock_certificate(root) is not None
    tests = (
        ("e_contact_free_count", "e_contact", lambda t: not t.contact),
        ("both_reserves_nonnegative_count", "front_stop_reserve",
         lambda t: all(p.reserve is None or p.reserve >= 0. for p in (t.benign, t.emergency))),
        ("n_complete_and_front_clear_count", "n_incomplete_or_contact",
         lambda t: t.benign.complete and (t.benign_margin is None or t.benign_margin > 0.)),
        ("positive_r_gap_count", "rear_r_gap", lambda t: t.r_gap > 0.),
        ("admissible_without_er_count", "protected_e_timeout", lambda t: t.admissible(root, False)),
        ("positive_er_gap_count", "rear_er_gap", lambda t: t.er_gap > 0.),
        ("admissible_with_er_count", "protected_er_timeout", lambda t: t.admissible(root, True)),
    )
    row = dict(root_id=root.root_id, action_count=len(trials),
               e_safe_count=sum(t.e_safe for t in trials),
               best_r_gap_m=max(t.r_gap for t in trials),
               best_er_gap_m=max(t.er_gap for t in trials))
    remaining = set(range(len(trials)))
    reason = "empty_road_livelock" if live else None
    for name, label, check in tests:
        passed = {i for i, t in enumerate(trials) if check(t)}
        row[name] = len(passed)
        remaining.intersection_update(passed)
        if not remaining and not reason:
            reason = label
        if name == "admissible_without_er_count":
            row["without_er_rejection_reason"] = reason
    row["binding_rejection_reason"] = reason
    return row


def _partial_cost(rows):
    minima = [min(row) for row in rows if row]
    return dict(feasible_roots_count=len(minima),
                feasible_roots_min_burden_sum_over_N=fsum(minima) / len(rows))


def _enumerate(root, model, bank, lower, model_digest):
    """One minimum for each possible contribution (0 or 1) to K."""
    choices = {False: {}, True: {}}
    trials = [evaluate_action(root, action, model, follower_target=MEASURED, historical=True)
              for action in bank]
    for trial in trials:
        if trial.e_safe and trial.benign.complete and lower > trial.legacy + 1.e-12:
            raise AssertionError(f"invalid O2 relaxation for {root.root_uid}, {trial.action}")
        for bind, options in choices.items():
            if trial.admissible(root, bind):
                old = options.get(trial.e_safe)
                if old is None or (trial.legacy, not trial.er_safe, trial.full) < (
                        old.legacy, not old.er_safe, old.full):
                    options[trial.e_safe] = trial

    alternatives = {}
    for bind, options in choices.items():
        alternatives[bind] = {
            safe: _witness(root, trial, lower if safe else 0., model_digest)
            for safe, trial in options.items()}
    return [t.status for t in trials], alternatives, _attribution(root, trials, model)


def classify_k81(lower, upper):
    if upper is None:
        return "INFEASIBLE_AT_K81"
    if lower > BUDGET:
        return "INCOMPATIBLE_UNDER_RELAXATION"
    if upper <= BUDGET:
        return "FEASIBLE_IN_BANK_SYNTHESIS_GAP"
    return "UNRESOLVED_RELAXATION_VS_BANK"


def _curve(roots, options, bounds, controllers, bind, theorem):
    """Exact multiple-choice 0/1 DP specialized to unit gains.

    Pick the cheaper option per root, breaking ties toward safety. Any
    further unit gain has a nonnegative fixed incremental cost. The exchange
    argument therefore gives the sorted prefix for every at-least-K target.
    Missing mandatory choices invalidate the entire product, even at K=0.
    """
    size = len(roots)
    mandatory = sum(root.m_safe for root in roots)
    optional = sorted((lb["cost"], i) for i, (root, lb) in enumerate(zip(roots, bounds))
                      if not root.m_safe)
    possible = all(options)
    baseline = [True in row and (False not in row or row[True]["minimum_legacy_burden"]
                                <= row[False]["minimum_legacy_burden"]) for row in options]
    # Compare marginal costs exactly, even when subtracting nearly equal
    # binary64 burdens. Round only the final reported aggregate.
    upgrades = sorted((Fraction(row[True]["minimum_legacy_burden"]) -
                       Fraction(row[False]["minimum_legacy_burden"]), i)
                      for i, row in enumerate(options) if not baseline[i] and True in row)
    maximum = sum(baseline) + len(upgrades) if possible else 0
    points = []
    for k in range(size + 1):
        rescues = optional[:max(0, k - mandatory)]
        lower = fsum(c for c, _ in rescues) / size
        selected = baseline.copy()
        for _, i in upgrades[:max(0, k - sum(baseline))]:
            selected[i] = True
        eligible = [(arm["c_n"], name) for name, arm in controllers.items()
                    if arm["K"] >= k and arm["eligible"] and (not bind or arm["rear_eligible"])]
        measured, owner = min(eligible, default=(None, None))
        feasible = possible and k <= maximum
        upper = full = delta_er = None
        if feasible:
            picked = [row[flag] for row, flag in zip(options, selected)]
            upper = fsum(w["minimum_legacy_burden"] for w in picked) / size
            full = fsum(w["full_horizon_burden"] for w in picked) / size
            delta_er = sum(w["physical_feasibility_witness"]["E_R"]["safe"]
                           for w in picked) - sum(r.m_er_safe for r in roots)
            if lower > upper + 1.e-12 or (bind and delta_er < 0):
                raise AssertionError("invalid nested frontier")
        # A finite bank does not in general contain an archived controller.
        # Its measured cost is a certified upper bound by transitivity only
        # when a feasible bank witness with no greater cost actually exists.
        ordered = None if upper is None or measured is None else upper <= measured
        points.append(dict(
            K=k, L=None if theorem else lower, U_bank=upper,
            U_controller=measured if ordered else None,
            controller=owner, achieved_controller_cost=measured, bank_le_controller=ordered,
            status="feasible" if feasible else "infeasible" if theorem else "bank_infeasible",
            lower_bound_rescue_ids=None if theorem else [roots[i].root_id for _, i in rescues],
            optimality_gap=upper - lower if feasible else None,
            bank_full_horizon=full, delta_ER_vs_M=delta_er,
            achieved_K=sum(selected) if feasible else None,
            safe_root_ids=[r.root_id for r, safe in zip(roots, selected) if safe] if feasible else None))
    decision = classify_k81(points[81]["L"], points[81]["U_bank"]) if size >= 81 else None
    return dict(K_M=mandatory, max_bank_K=maximum, decision_at_K81=decision,
                decision_scope="model" if theorem else "finite_bank_and_relaxation",
                curve=points,
                witnesses=[dict(root_id=r.root_id, root_uid=r.root_uid,
                                safe=row.get(True), timeout=row.get(False))
                           for r, row in zip(roots, options)])


def _regime(roots, bounds, model, bank, controllers):
    config = _model(model, bank)
    digest = canonical_digest(config)
    proofs = [proof for r in roots if (proof := livelock_certificate(r))] if model == STRICT else []
    # Keep the v1 strict proof shortcut in the historical witness/curve fields.
    # Still count individual action failures, including on the nonempty roads.
    results = [_enumerate(root, model, bank, lb["cost"], digest)
               for root, lb in zip(roots, bounds)]
    result = dict(model=config, model_and_action_class_digest=digest,
                  livelock_roots_count=len(proofs), livelock_certificates=proofs,
                  status="infeasible" if proofs else "evaluated",
                  rejection_attribution=[row for _, _, row in results],
                  action_statuses=[dict(root_id=r.root_id, E=[] if proofs else statuses)
                                   for r, (statuses, _, _) in zip(roots, results)])
    for key, bind in (("without_ER", False), ("with_ER", True)):
        options = [rows[bind] for _, rows, _ in results]
        result[key] = _curve(roots, [{} for _ in roots] if proofs else options,
                             bounds, controllers, bind, bool(proofs))
        result[key].update(_partial_cost([[w["minimum_legacy_burden"] for w in row.values()]
                                          for row in options]))
    return result


def _validated_panel(roots, bank):
    roots = sorted(roots, key=lambda r: r.root_id)
    if not roots or any(len({getattr(r, k) for r in roots}) != len(roots)
                        for k in ("root_uid", "root_id", "variant_uid")):
        raise ValueError("expected distinct nonempty roots")
    bank = tuple(action_bank() if bank is None else bank)
    if not bank or len(set(bank)) != len(bank):
        raise ValueError("expected distinct nonempty actions")
    return roots, bank


def compute_frontier(roots, *, controllers=None, bank=None):
    """Full v1 0..N frontier with a shared witness table for all targets."""
    roots, bank = _validated_panel(roots, bank)
    controllers = controllers or {}
    bounds = [relaxation(r) for r in roots]
    regimes = {name: _regime(roots, bounds, name, bank, controllers)
               for name in (R7, RAY, STRICT)}
    return dict(schema="o2-causal-frontier/1", N=len(roots), budget=BUDGET,
                objective="root mean, at least K completed collision-free E twins",
                policy_class="independent root decisions, shared twin prefixes",
                controller_scope=("achieved_controller_cost is the admissible empirical envelope. "
                                  "U_controller requires a bank witness at or below that cost. "
                                  "Null means no certified comparison."),
                controllers=controllers,
                roots=[dict(_inputs(r), relaxation=lb) for r, lb in zip(roots, bounds)],
                regimes={R7: regimes[R7], R8: {RAY: regimes[RAY], STRICT: regimes[STRICT]}})


def _first_conflict(root, trajectory):
    """Binary search the first closed interval containing swept contact."""
    lo, hi = 1, len(trajectory.a)
    while lo < hi:
        mid = (lo + hi) // 2
        prefix = replace(trajectory, x=trajectory.x[:mid + 1],
                         v=trajectory.v[:mid + 1], a=trajectory.a[:mid])
        gap = _front(root, prefix)
        if gap is not None and gap <= 0.:
            hi = mid
        else:
            lo = mid + 1
    return hi


_DISCREPANCY_FACTORS = ("brake_response", "actor_dimensions", "actuation_delay",
                        "lateral_trajectory")


def _valid_pedal(value):
    return type(value) in (int, float) and 0. <= value <= 1.


def _valid_response(samples):
    return (isinstance(samples, (list, tuple))
            and all(type(v) in (int, float) and 0. <= v < inf for v in samples))


def _has_measured_brakes(trace, end):
    """Bind each response at k+1 to application k and its earlier issue."""
    response = trace.get("brake_response_by_tick_mps2")
    pedals = trace.get("actual_applied_brake_by_tick")
    commands = trace.get("actual_brake_cmd_by_tick")
    delay = trace.get("actuation_delay_ticks")
    trigger = trace.get("first_emergency_decision_tick")
    # Without a final snapshot the last command has no measured endpoint.
    if (not _valid_response(response) or len(response) <= end
            or not isinstance(pedals, (list, tuple))
            or len(pedals) not in (len(response) - 1, len(response))
            or not isinstance(commands, (list, tuple)) or len(commands) != len(pedals)
            or not all(map(_valid_pedal, chain(pedals, commands)))
            or type(delay) is not int or delay < 0 or type(trigger) is not int or trigger < 0
            or trigger + delay >= len(response) - 1):
        return False
    # Before the FIFO fills, the runner holds the launch control. Compare
    # subsequent feedback with the same float32 tolerance as tree_telemetry.
    if any(not isclose(applied, issued, rel_tol=5e-7, abs_tol=1e-8)
           for applied, issued in zip(pedals[delay:], commands)):
        return False
    if "actual_brake_interval_end_ticks" in trace:
        recorded = trace["actual_brake_interval_end_ticks"]
        expected = [k + 1 for k, pedal in enumerate(pedals[:len(response) - 1]) if pedal > .01]
        return isinstance(recorded, (list, tuple)) and list(recorded) == expected
    return True


def _has_measured_geometry(trace, size):
    # An unsigned clearance cannot identify the separate interventions.
    for actor, quantity in product(("ego", "hazard"), ("center", "half_extents")):
        tape = trace.get(f"actual_{actor}_{quantity}_by_tick_m")
        if not isinstance(tape, (list, tuple)) or len(tape) != size:
            return False
        for pair in tape:
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                    or not all(type(v) in (int, float) and isfinite(v) for v in pair)
                    or quantity == "half_extents" and min(pair) <= 0.):
                return False
    return True


def _response_intervals(trace, trajectory, fifo, end):
    """Pair modeled and measured application intervals at equal trigger age."""
    if trajectory.delivery is None:
        return
    start = trajectory.delivery + fifo
    if trajectory.emergency_end_tick is not None:
        end = min(end, trajectory.emergency_end_tick)
    measured = trace["first_emergency_decision_tick"] + trace["actuation_delay_ticks"]
    for j in range(start, end):
        if trajectory.a[j] < 0.:
            yield j, measured + (j - start)


def _response_replay(root, trajectory, fifo, end):
    """Replay measured deceleration at the same age of emergency recourse.

    The intervention changes the plant response only. Keep the issued tape,
    including pending cruise commands and the modeled clearance decision.
    The measured response clock is indexed by interval end.
    """
    trace = root.b0_emg_trace or {}
    if not _has_measured_brakes(trace, end):
        raise ValueError("missing or misaligned measured brake tape")
    response = trace["brake_response_by_tick_mps2"]
    pedals = trace["actual_applied_brake_by_tick"]
    commands = trajectory.a[:end]
    for j, k in _response_intervals(trace, trajectory, fifo, end):
        # A zero drop under an applied pedal is a measured response.
        # A released pedal supplies no response to a braking command.
        if pedals[k] > .01:
            commands[j] = -response[k + 1]
    x, v, a = [trajectory.x[0]], [trajectory.v[0]], []
    ceiling = root.speed_limit
    for command in commands:
        target = v[-1] + command * DT
        after = min(ceiling, max(0., target))
        a.append(command if after == target else (after - v[-1]) / DT)
        x.append(x[-1] + .5 * DT * (v[-1] + after))
        v.append(after)
    return replace(trajectory, x=x, v=v, a=a, complete=x[-1] >= root.completion_m)


def _factorial_safe(root, trajectory, fifo, end, factors):
    """Use the same swept-contact test for all sixteen interventions."""
    if "brake_response" in factors:
        prefix = _response_replay(root, trajectory, fifo, end)
    else:
        prefix = replace(trajectory, x=trajectory.x[:end + 1],
                         v=trajectory.v[:end + 1], a=trajectory.a[:end])
    gap = _front(root, prefix, actor_dimensions="actor_dimensions" in factors,
                 lateral_trajectory="lateral_trajectory" in factors)
    return gap is None or gap > 0.


def _factorial_attribution(root, baseline, conflict):
    trace = root.b0_emg_trace or {}
    end = max(root.horizon - 1, conflict)
    if not _has_measured_brakes(trace, end):
        return None
    delay = trace["actuation_delay_ticks"]
    size = len(trace["brake_response_by_tick_mps2"])
    if not _has_measured_geometry(trace, size):
        return None
    measured_delay = _drive(root, Action(), R7, True, fifo=delay, historical=True)
    for trajectory, fifo in ((baseline, FIFO), (measured_delay, delay)):
        if len(trajectory.a) < end:
            return None
        if any(k < 0 or k + 1 >= size
               for _, k in _response_intervals(trace, trajectory, fifo, end)):
            return None  # Never extrapolate a measured response.
    safe = []
    for mask in range(16):
        factors = [f for i, f in enumerate(_DISCREPANCY_FACTORS) if mask & (1 << i)]
        trajectory, fifo = ((measured_delay, delay) if "actuation_delay" in factors
                            else (baseline, FIFO))
        if _factorial_safe(root, trajectory, fifo, end, factors):
            if not mask:
                raise AssertionError("factorial baseline missed the historical conflict")
            safe.append((mask, factors))
    singles = [f[0] for _, f in safe if len(f) == 1]
    return dict(
        replay_end_tick=end, combinations_safe_mask=sum(1 << m for m, _ in safe),
        sufficient_single_factors=singles,
        necessary_factors=[f for f in _DISCREPANCY_FACTORS if safe and all(f in s for _, s in safe)],
        minimal_sufficient_sets=[s for m, s in safe if not any(
            k != m and k & m == k for k, _ in safe)],
        attribution_status=("singleton_sufficient" if singles else
                            "interaction_only" if safe else "unresolved_attribution"))


def _factorial_summary(rows):
    results = [r["factorial_attribution"] for r in rows if r["factorial_attribution"] is not None]
    minimal = {}
    for result in results:
        for subset in result["minimal_sufficient_sets"]:
            key = "+".join(subset)
            minimal[key] = minimal.get(key, 0) + 1
    return dict(
        factor_order=_DISCREPANCY_FACTORS, total_replays=16 * len(results),
        missing_root_ids=[r["root_id"] for r in rows if r["factorial_attribution"] is None],
        sufficient_single_factor_counts={f: sum(f in r["sufficient_single_factors"] for r in results)
                                         for f in _DISCREPANCY_FACTORS},
        necessary_factor_counts={f: sum(f in r["necessary_factors"] for r in results)
                                 for f in _DISCREPANCY_FACTORS},
        minimal_sufficient_set_counts=minimal,
        attribution_status_counts={
            status: sum(r["attribution_status"] == status for r in results)
            for status in ("singleton_sufficient", "interaction_only", "unresolved_attribution")},
        mask_encoding=("Bit m is set when intervention mask m avoids conflict. "
                       "Bit i of m enables factor_order[i]."),
        scope=("Swept contact through the legacy horizon or first conflict, whichever is later. "
               "Align measured response to the modeled emergency trigger and selected FIFO. "
               "Substitute only on negative emergency commands, retaining modeled response "
               "when a recorded pedal is released. Vary signed lateral centres independently "
               "of time-indexed projected half extents at fixed longitudinal centres. "
               "Missing measurements exclude a root from the factorial counts."))


def _discrepancy(root, trial):
    e = trial.emergency
    end = _first_conflict(root, e)
    speed = min(e.v[:end + 1])
    trace = root.b0_emg_trace or {}
    fields = ("physical_los_tick", "delivered_obs_tick", "first_b0_emg_brake_decision_tick",
              "first_emergency_decision_tick", "first_applied_brake_tick",
              "first_measured_brake_response_tick", "first_lateral_overlap_tick",
              "first_overlap_tick", "first_contact_tick", "actuation_delay_ticks",
              "actual_min_front_gap_m", "actual_min_speed_mps", "actual_peak_decel_mps2",
              "actual_ego_length_m", "actual_hazard_length_m")
    actual = {name: trace.get(name) for name in fields}
    zero = evaluate_action(root, Action(), fifo=0, follower_target=MEASURED, historical=True)
    speeds = trace.get("actual_speed_by_tick_mps", ())
    actual_speed = min(speeds[:end + 1]) if len(speeds) > end else None
    decel = trace.get("brake_response_by_tick_mps2")
    peak = max(decel[1:end + 1]) if _valid_response(decel) and len(decel) > end else None
    peak_tick = decel.index(peak, 1) if peak else None
    before = speeds[peak_tick - 1] if peak_tick and len(speeds) >= peak_tick else None
    model_peak = max(0., -min(e.a[:end]))
    lateral = trace.get("lateral_clearance_by_tick_m", ())[end - 1:end + 1]
    trigger = actual["first_emergency_decision_tick"]
    if type(trigger) is not int:
        trigger = None
    model_applied = next((j + 1 for j, (n, a) in enumerate(zip(trial.benign.a, e.a))
                          if a < n - EPS), None)
    evidence = []
    if not zero.contact:
        evidence.append("fifo_sensitive")
    if trigger is not None and (e.delivery is None or trigger < e.delivery):
        evidence.append("earlier_emergency_trigger")
    if len(lateral) == 2 and min(lateral) > 0.:
        evidence.append("lateral_clearance_at_model_conflict")
    if peak is not None and peak > model_peak + EPS:
        evidence.append("stronger_measured_prefix_braking")
    if (actual["actual_hazard_length_m"] is not None
            and actual["actual_hazard_length_m"] < root.hazard_far_m - root.hazard_near_m - EPS):
        evidence.append("smaller_measured_hazard_box")
    attribution = _factorial_attribution(root, e, end)
    return dict(root_id=root.root_id, **actual, trace_available=bool(trace),
                model_delivery_tick=e.delivery, model_first_changed_applied_tick=model_applied,
                measured_minus_model_trigger_ticks=(
                    None if trigger is None or e.delivery is None else trigger - e.delivery),
                first_conflict_interval_end_tick=end, model_min_prefix_speed_mps=speed,
                actual_min_prefix_speed_mps=actual_speed,
                model_at_or_below_low_speed=speed <= LOW,
                actual_at_or_below_low_speed=None if actual_speed is None else actual_speed <= LOW,
                actual_speed_before_peak_decel_mps=before, actual_peak_prefix_decel_tick=peak_tick,
                actual_peak_prefix_decel_mps2=peak, model_peak_prefix_decel_mps2=model_peak,
                model_hazard_length_m=root.hazard_far_m - root.hazard_near_m,
                model_ego_length_m=root.ego_length_m,
                fifo_zero_still_conflicts=zero.contact, ranked_diagnostic_evidence=evidence,
                measured_attribution_available=attribution is not None,
                attribution_status=(attribution["attribution_status"] if attribution is not None
                                    else "missing_measured_tape"),
                factorial_attribution=attribution)


def m_safe_discrepancy_audit(roots):
    """The inclusion test is the historical R7 NO_INTERVENTION front test."""
    rows, er_only = [], []
    m_safe_count = 0
    for root in roots:
        if not root.m_safe:
            continue
        m_safe_count += 1
        trial = evaluate_action(root, Action(), follower_target=MEASURED, historical=True)
        if trial.contact:
            rows.append(_discrepancy(root, trial))
        elif trial.admissible(root, False) and not trial.admissible(root, True):
            er_only.append(root.root_id)
    measured = [r for r in rows if r["actual_min_prefix_speed_mps"] is not None]
    peak = max((r for r in rows if r["actual_peak_prefix_decel_tick"] is not None),
               key=lambda r: r["actual_peak_prefix_decel_mps2"], default={})
    return dict(m_safe_count=m_safe_count, conflict_count=len(rows),
                n_discrepancy_roots=len(rows),
                n_measured_attribution_roots=sum(r["measured_attribution_available"] for r in rows),
                measured_trace_count=sum(r["trace_available"] for r in rows),
                fifo_zero_conflict_count=sum(r["fifo_zero_still_conflicts"] for r in rows),
                low_speed_threshold_mps=LOW, actual_prefix_speed_count=len(measured),
                model_at_or_below_low_speed_count=sum(r["model_at_or_below_low_speed"] for r in rows),
                actual_at_or_below_low_speed_count=(
                    sum(r["actual_at_or_below_low_speed"] for r in measured) if measured else None),
                model_min_prefix_speed_mps=min((r["model_min_prefix_speed_mps"] for r in rows),
                                               default=None),
                actual_min_prefix_speed_mps=min((r["actual_min_prefix_speed_mps"] for r in measured),
                                                default=None),
                actual_peak_prefix_decel_root_id=peak.get("root_id"),
                actual_peak_prefix_decel_tick=peak.get("actual_peak_prefix_decel_tick"),
                actual_peak_prefix_decel_mps2=peak.get("actual_peak_prefix_decel_mps2"),
                actual_speed_before_peak_decel_mps=peak.get("actual_speed_before_peak_decel_mps"),
                factorial_attribution_summary=_factorial_summary(rows),
                additional_er_only_root_ids=er_only, roots=rows,
                clocks="Decision index from observation start. Application and response use interval ends.",
                interpretation=("Ranked evidence is diagnostic. Factorial results apply only to the "
                                "bounded model replays. Null measured metrics indicate missing "
                                "B0_emg E samples or an unobserved event."))


def _follower_sensitivity(root):
    """Isolate the follower change on the fixed Turn-14 ego trajectory."""
    action = Action(40, 8.)
    n = _drive(root, action, RAY, False, historical=True)
    configured = root.follower_cruise_speed_mps is not None
    return dict(root_id=root.root_id, follower_speed_mps=root.follower_speed_mps,
                follower_cruise_speed_mps=root.follower_cruise_speed_mps,
                measured_launch_target=_rear(root, n, follower_target=MEASURED),
                configured_cruise_target=_rear(root, n) if configured else None,
                scripted_target_velocity=_rear(root, n, follower_target="scripted_target_velocity")
                if configured else None)


def _observations(root):
    """B0 samples by decision time. An exhausted tape differs from a blank return."""
    b = root.b0_motion
    observed = zip_longest(b.speed_mps, b.accel_mps2, root.occ_gaps_m, fillvalue=())
    applied = zip_longest(b.brake, b.steer, root.metadata.get("b0_gears") or (), fillvalue=())
    # No feedback at launch. Interval [t, t+1] is first observable at decision t+1.
    return zip_longest(observed, chain([()], applied), fillvalue=())


def pre_decision_info_key(root, prefix_commands, upto_tick):
    """Observations through t, applied feedback and issued commands strictly before t.

    V5 gear is a plant parameter for evaluating candidate tapes, never
    evidence that two policies may branch. Delivered signals are handled
    separately in _compatible.
    """
    if type(upto_tick) is not int or upto_tick < 0:
        raise ValueError("invalid decision tick")
    history = tuple(islice(_observations(root), upto_tick + 1))
    commands = tuple(canonical_digest(u) if isinstance(u, (dict, list)) else u
                     for u in prefix_commands[:upto_tick])
    return root.v_ref, root.obs_delay_s, history, commands


def _history_split(left, right):
    """First issue tick with different exogenous pre-decision observations."""
    if left.v_ref != right.v_ref or left.obs_delay_s != right.obs_delay_s:
        return 0
    pairs = zip_longest(_observations(left), _observations(right))
    return next((t for t, (a, b) in enumerate(pairs) if a != b), inf)


def _compatible(left, right, a, b, split):
    """Pairwise nonanticipativity is sufficient for a deterministic finite tree.

    At the first *unequal* issue, past applied commands must still agree.
    Thus they cannot themselves justify that first difference. Check all
    commands through the pending FIFO before granting a branch. An earlier
    split somewhere else in a class never separates this pair.

    The plant supplies a delivered positive threat or verified-clear signal
    at d, as assumed by _drive. A simultaneous clear signal carries no
    mechanism information. Simultaneous threats require a delivered range
    or lateral difference. Without a signal, keep sharing to termination.
    """
    da, db = a.benign.delivery, b.benign.delivery
    if da != db:
        split = min(split, da if da is not None else inf, db if db is not None else inf)

    def match(x, y, stop):
        # Issue t is applied at t + FIFO. The first distinct observation
        # permits a new command at stop, never on the preceding interval.
        end = min(len(x.a), len(y.a), stop + FIFO)
        return x.a[:end] == y.a[:end]

    if not match(a.benign, b.benign, split):
        return False
    if left is not right and da == db and da is not None and da < split:
        for t in range(da, min(split, len(a.emergency.a), len(b.emergency.a))):
            q = t - left.lag
            if (_at(left.hazard_y_m, q) != _at(right.hazard_y_m, q)
                    or left.hazard_near_m + _offset(left, q) != right.hazard_near_m + _offset(right, q)):
                split = t
                break
    return match(a.emergency, b.emergency, split)


def _merge_choices(tables):
    """Min-plus convolution. Each item contributes exactly one alternative."""
    dp = {0: (Fraction(), ())}
    for table in tables:
        updated = {}
        for total, (cost, path) in dp.items():
            for gain, (price, selection) in table.items():
                k = total + gain
                choice = cost + price, path + selection
                if k not in updated or choice < updated[k]:
                    updated[k] = choice
        dp = updated
    return dp


def _independent_choices(rows):
    tables = []
    for row in rows:
        table = {}
        for i, trial in enumerate(row):
            k = int(trial.e_safe)
            item = Fraction(trial.legacy), (i,)
            if k not in table or item < table[k]:
                table[k] = item
        tables.append(table)
    return _merge_choices(tables)


def _shared_choices(group, rows, compatible=_compatible):
    """Exact finite-bank CSP and DP over residual feasible action sets.

    Branch on one root's complete candidate. Intersect the remaining
    domains with every pairwise history constraint. Equal residual domains
    have identical optimal suffixes, even for different action labels.
    Keep every attainable safety count, including legal E timeouts.
    """
    splits = {(i, j): _history_split(a, b) for i, a in enumerate(group)
              for j, b in enumerate(group) if i < j}

    @lru_cache(None)
    def compatible_indices(i, action, j):
        return frozenset(m for m, trial in enumerate(rows[j])
                         if compatible(group[i], group[j], rows[i][action], trial, splits[i, j]))

    @lru_cache(None)
    def solve(domains):
        if not domains:
            return {0: (Fraction(), ())}
        i = len(group) - len(domains)
        best = {}
        for index in domains[0]:
            trial = rows[i][index]
            residual = []
            for j, domain in enumerate(domains[1:], i + 1):
                allowed = domain & compatible_indices(i, index, j)
                if not allowed:
                    break
                residual.append(allowed)
            else:
                price = Fraction(trial.legacy)
                for gain, (cost, path) in solve(tuple(residual)).items():
                    k = gain + int(trial.e_safe)
                    item = price + cost, (index,) + path
                    if k not in best or item < best[k]:
                        best[k] = item
        return best

    choices = solve(tuple(frozenset(range(len(row))) for row in rows))
    compatible_indices.cache_clear()
    solve.cache_clear()
    return choices


def _at_least(table, k):
    feasible = [(cost, -gain, path) for gain, (cost, path) in table.items() if gain >= k]
    if not feasible:
        return None, None, None
    cost, negative, path = min(feasible)
    return cost, -negative, path


def _member_action(root, trial):
    return dict(root_id=root.root_id, action=trial.action.record(),
                delivery_tick=trial.benign.delivery, E_safe=trial.e_safe,
                E_recourse="KEEP" if trial.emergency is trial.benign else "BRAKE_UNTIL_CLEAR",
                r_gap_m=trial.r_gap, er_gap_m=trial.er_gap, burden=trial.legacy)


def _class_options(group, rows, key):
    independent = _independent_choices(rows)
    shared = _shared_choices(group, rows) if len(group) > 1 and independent else independent
    plans = []
    for gain, (cost, indices) in sorted(shared.items()):
        lower = _at_least(independent, gain)[0]
        upper = _at_least(shared, gain)[0]
        if upper < lower:
            raise AssertionError("shared candidate improves on independent optimum")
        chosen = [row[i] for row, i in zip(rows, indices)]
        signal = min((t.benign.delivery for t in chosen if t.benign.delivery is not None),
                     default=inf)
        history = min((_history_split(group[0], other) for other in group[1:]), default=inf)
        first = min(signal, history)
        end = min(min(len(t.benign.a) for t in chosen), first + FIFO)
        prefix = chosen[0].benign.a[:end]
        if any(t.benign.a[:end] != prefix for t in chosen):
            raise AssertionError("unshared command before distinguishing delivery")
        common = len({t.action for t in chosen}) == 1
        action = (chosen[0].action.record() if common
                  else dict(mode="SHARED_COMMAND_PREFIX", applied_commands=prefix))
        plans.append(dict(
            achieved_K=gain, earliest_distinguishing_delivery_tick=None if first == inf else first,
            shared_prefix_action=dict(action, applied_end_exclusive=end,
                                      command_digest=canonical_digest(prefix)),
            member_actions=[_member_action(r, t) for r, t in zip(group, chosen)],
            independent_sum_burden=float(lower), shared_sum_burden=float(cost),
            shared_at_least_sum_burden=float(upper),
            nonanticipativity_price=float(upper - lower)))
    summary = plans[-1] if plans else dict(
        achieved_K=None, earliest_distinguishing_delivery_tick=None, shared_prefix_action=None,
        independent_sum_burden=float(independent[max(independent)][0]) if independent else None,
        shared_sum_burden=None, shared_at_least_sum_burden=None, nonanticipativity_price=None)
    report = dict(summary, root_ids=[r.root_id for r in group],
                  pre_decision_info_digest=canonical_digest(key), options=plans)
    # Only the class count is needed to recover its unique minimizing plan.
    return report, {k: (price, (k,)) for k, (price, _) in shared.items()}, independent


def _v2_curve(roots, bounds, classes, minima, theorem):
    size = len(roots)
    mandatory = sum(r.m_safe for r in roots)
    optional = sorted(lb["cost"] for r, lb in zip(roots, bounds) if not r.m_safe)
    shared = {} if theorem else _merge_choices(c[1] for c in classes)
    independent = {} if theorem else _merge_choices(c[2] for c in classes)
    curve = []
    for k in range(mandatory, size + 1):
        lower = None if theorem else fsum(optional[:k - mandatory]) / size
        root_cost, root_gain, _ = _at_least(independent, k)
        cost, gain, path = _at_least(shared, k)
        if cost is not None and (root_cost is None or root_cost > cost):
            raise AssertionError("invalid ordering of bank optima")
        root_upper = None if root_cost is None else float(root_cost) / size
        if root_upper is not None and lower > root_upper + 1.e-12:
            raise AssertionError("invalid relaxation")
        curve.append(dict(
            K=k, L_relax=lower, U_root_bank=root_upper, root_achieved_K=root_gain,
            U_shared_bank=None if cost is None else float(cost) / size,
            shared_achieved_K=gain, shared_class_gains=path,
            nonanticipativity_price=None if cost is None else float(cost - root_cost) / size,
            status="infeasible" if theorem else "root_bank_infeasible" if root_cost is None
            else "shared_bank_infeasible" if cost is None else "feasible"))
    return dict(K_M=mandatory, curve=curve, equivalence_classes=[c[0] for c in classes],
                **_partial_cost(minima))


class _BankReport:
    """Retain aggregate choices and witnesses, discarding each class's tapes."""

    def __init__(self, model, start, age, target):
        self.model = model
        self.config = dict(version="o2-longitudinal/2", regime=model, fifo_ticks=FIFO, dt=DT,
                           recourse=["KEEP", "BRAKE_UNTIL_CLEAR"],
                           attribution_unit="action and recourse pair (KEEP only without delivery)",
                           measurement_age=age if model in (RAY, STRICT) else None,
                           follower_target=target, first_bank_issue_tick=start)
        self.attribution = []
        self.classes = {False: [], True: []}
        self.minima = {False: [], True: []}

    def add(self, group, trials, key):
        self.attribution.extend(_attribution(r, row, self.model) for r, row in zip(group, trials))
        for bind in self.classes:
            rows = [[t for t in row if t.admissible(r, bind)] for r, row in zip(group, trials)]
            self.classes[bind].append(_class_options(group, rows, key))
            self.minima[bind].extend([t.legacy for t in row] for row in rows)

    def finish(self, roots, bounds):
        proofs = []
        if self.model == STRICT:
            proofs = [p for r in roots if (p := livelock_certificate(r))]
        result = dict(model=self.config, rejection_attribution=self.attribution,
                      livelock_roots_count=len(proofs), livelock_certificates=proofs)
        for name, bind in (("without_ER", False), ("with_ER", True)):
            result[name] = _v2_curve(roots, bounds, self.classes[bind], self.minima[bind], bool(proofs))
        return result


def _retarget(root, trial, target):
    """A follower changes neither the issued policy nor nominal burden."""
    gap = _rear(root, trial.benign, follower_target=target)
    er = gap if trial.emergency is trial.benign else _rear(root, trial.emergency, follower_target=target)
    return replace(trial, r_gap=gap, er_gap=er)


def _issue_groups(roots, rows, start):
    """Factor a common launch history at the first discretionary bank issue.

    All actions have the same pre-onset commands for a given recourse.
    If hidden plant constraints or an early delivery couple two otherwise
    distinct classes before their B0 split, solve the launch group jointly.
    The pairwise solver still permits every genuinely observed split.
    """
    groups = {}
    for i, root in enumerate(roots):
        key = pre_decision_info_key(root, (), start)
        groups.setdefault(key, []).append(i)
    for left, right in combinations(groups.values(), 2):
        for a, b in product(left, right):
            split = _history_split(roots[a], roots[b])
            # The first bank action supplies KEEP and (if delivered)
            # BRAKE. Without delivery all earlier prefixes coincide.
            if any(not _compatible(roots[a], roots[b], x, y, split)
                   for x, y in product(rows[a][:2], rows[b][:2])):
                yield pre_decision_info_key(roots[0], (), 0), roots, rows
                return
    for key, indices in groups.items():
        yield key, [roots[i] for i in indices], [rows[i] for i in indices]


def _gear_training(roots, held_out_family):
    """Leave a complete DEV family out, including siblings with identical histories."""
    cells = {}
    for root in roots:
        if root.family_uid == held_out_family:
            continue
        gears = root.metadata.get("b0_gears") or ()
        for old, speed, new in zip(gears, root.b0_motion.speed_mps[1:], gears[1:]):
            if old is None or new is None:
                continue
            key = (int(old >= 1), ceil(speed / 2.))
            cells.setdefault(key, set()).add(int(new >= 1))
    return tuple({key: choose(values) for key, values in cells.items() if choose(values) != key[0]}
                 for choose in (min, max))


@dataclass
class _GearChoice:
    """One action and recourse, with a separate closed-loop trial in each plant."""
    action: Action
    recourse: str
    variants: tuple

    @property
    def legacy(self):
        return max(t.legacy for t in self.variants)

    @property
    def e_safe(self):
        return all(t.e_safe for t in self.variants)

    def admissible(self, root, bind):
        # A singleton launch class can still contain several unobservable
        # plants. The solver never calls its pair predicate on a singleton.
        return (all(t is not None and t.admissible(root, bind) for t in self.variants)
                and all(_compatible(root, root, x, y, inf)
                        for x, y in combinations(self.variants, 2)))


def _decision_gear(root, action, start):
    tick = action.onset_tick if action.dv else start
    tape = root.metadata.get("b0_gears") or ()
    return tick, _feedback_gear(tape, tick)


def _gear_choices(root, action, nominal, start, training, *, common_envelope=True):
    """Vary brake authority only on commands issued from the decision on.

    Both hidden fixed endpoints remain possible. The shared acceleration
    law therefore takes their intersection at every issue. Separate
    single-plant replays are diagnostics only, never shared witnesses.
    """
    tick, gear = _decision_gear(root, action, start)

    def plant(initial, transitions):
        trials = []
        try:
            trials.extend(_continuations(root, action, gear_transition=(tick, initial, transitions),
                                          common_envelope=common_envelope))
        except _GearSlewViolation:
            trials.append(None)  # Reject the affected recourse, preserving a valid KEEP.
        return trials

    scenarios = [plant(initial, {}) for initial in (0, 1)]
    if gear is not None:
        scenarios.append(scenarios[gear])
        for transitions in training:
            scenarios.append(plant(gear, transitions) if any(old == gear for old, _ in transitions)
                             else scenarios[gear])
    # Replay callers may supply nominal trials, but historical delivery
    # cannot select which prospective recourses exist. Without delivery
    # BRAKE continues KEEP in that plant.
    for i, recourse in enumerate(("KEEP", "BRAKE_UNTIL_CLEAR")):
        yield _GearChoice(action, recourse,
                          tuple(row[min(i, len(row) - 1)] for row in scenarios))


def _gear_compatible(left, right, a, b, split):
    # The plant index is never an observation, even across different
    # families with different transition tables or missing gear feedback.
    return all(_compatible(left, right, x, y, split) for x, y in product(a.variants, b.variants))


def _gear_replay(root, choice, start, bind, training):
    def outcome(t):
        if t is None:
            return dict(admissible=False, reason="infeasible_gear_slew")
        return dict(E_safe=t.e_safe, front_margin_m=t.front_margin, r_gap_m=t.r_gap,
                    er_gap_m=t.er_gap, admissible=t.admissible(root, bind), burden=t.legacy)

    def envelope(variants):
        return dict(gear_0=outcome(variants[0]), gear_1=outcome(variants[1]),
                    transition_min=outcome(variants[3]) if gear is not None else None,
                    transition_max=outcome(variants[4]) if gear is not None else None)

    tick, gear = _decision_gear(root, choice.action, start)
    nominal = list(_continuations(root, choice.action))
    index = int(choice.recourse != "KEEP")
    historical = nominal[index]
    weak = list(_continuations(replace(root, gear=0), choice.action))
    fixed_zero = weak[min(index, len(weak) - 1)]
    plants = _gear_choices(root, choice.action, nominal, start, training, common_envelope=False)
    diagnostic = next(c.variants for c in plants if c.recourse == choice.recourse)
    return dict(root_id=root.root_id, action=choice.action.record(), E_recourse=choice.recourse,
                decision_tick=tick, b0_feedback_tick=tick - 1 if gear is not None else None,
                nominal_gear=root.gear, nominal_historical_plant=outcome(historical),
                fixed_from_launch_gear_0=outcome(fixed_zero),
                b0_decision_tick_gear=gear,
                b0_decision_tick_plant=outcome(diagnostic[2]) if gear is not None else None,
                adverse_gear_envelope=envelope(diagnostic),
                shared_command_envelope=envelope(choice.variants),
                gear_0_safety_flip=fixed_zero.e_safe != historical.e_safe,
                gear_robust_admissible=choice.admissible(root, bind))


class _GearReport:
    """Solve the two robust DPs while each launch group's R7 tapes are resident."""

    def __init__(self, roots, start):
        self.start = start
        self.training = {f: _gear_training(roots, f) for f in sorted({r.family_uid for r in roots})}
        self.tables = {False: [], True: []}
        self.replays = {False: [], True: []}

    def add(self, group, trials, primary, first_class):
        choices = []
        for root, row in zip(group, trials):
            by_action = {}
            for trial in row:
                by_action.setdefault(trial.action, []).append(trial)
            choices.append([c for a, nominal in by_action.items() for c in
                            _gear_choices(root, a, nominal, self.start, self.training[root.family_uid])])
        for bind in self.tables:
            # The class summary is the selected maximum-achievable-K plan.
            selected = {m["root_id"]: m for item, _, _ in primary.classes[bind][first_class:]
                        for m in item.get("member_actions", ())}
            rows = []
            for root, row in zip(group, choices):
                if root.root_id in selected:
                    m = selected[root.root_id]
                    action = _action_from_record(m["action"])
                    choice = next(c for c in row if c.action == action and c.recourse == m["E_recourse"])
                    self.replays[bind].append(_gear_replay(
                        root, choice, self.start, bind, self.training[root.family_uid]))
                rows.append([c for c in row if c.admissible(root, bind)])
            independent = _independent_choices(rows)
            shared = (_shared_choices(group, rows, _gear_compatible)
                      if len(group) > 1 and independent else independent)
            witnesses = {}
            for gain, (_, path) in shared.items():
                chosen = [row[i] for row, i in zip(rows, path)]
                witnesses[gain] = [
                    dict(root_id=r.root_id, action=c.action.record(), E_recourse=c.recourse,
                         worst_burden=c.legacy, E_safe=c.e_safe)
                    for r, c in zip(group, chosen)]
            self.tables[bind].append((independent, {k: (v[0], (k,)) for k, v in shared.items()}, witnesses))

    def finish(self, roots):
        n = len(roots)
        report = dict(
            scope=("Finite R7 scenario sensitivity. Require equal acceleration commands across all "
                   "indistinguishable root and plant histories, including within a root. Use the "
                   "weakest available acceleration envelope from the decision onward. Each plant "
                   "determines normalized brake effort. Minimize mean per-root worst burden. "
                   "No guarantee for arbitrary gear switching or CARLA."),
            launch_prefix=("Before onset, issue t uses B0 gear at t-1. At launch and on missing "
                           "feedback use gear 0 for feasible acceleration and worst pedal effort. "
                           "Later observations cannot revise pending FIFO commands."),
            b0_decision_tick_gear=("Last applied B0 gear before action onset, or before the first "
                                   "bank issue for NO_INTERVENTION. Missing feedback is null."),
            adverse_gear_envelope=(
                "Single-plant diagnostics on the nominal action and recourse. Preserve the launch "
                "prefix and pending FIFO, then test either fixed gear or follow the minimum and "
                "maximum observed successors of the decision gear through recovery. Only "
                "shared_command_envelope uses the common acceleration law. The historical gear_0 "
                "safety flip compares fixed_from_launch_gear_0 against the nominal historical plant."),
            transition_training=(
                "DEV B0 N only, excluding the evaluated family. Map (previous gear, ceil(speed/2)) "
                "to next gear, pooling gears >= 1. Hold on unseen cells. Only changes listed."),
            transition_envelopes=[
                dict(held_out_family_uid=f, minimum=sorted((*k, v) for k, v in lo.items()),
                     maximum=sorted((*k, v) for k, v in hi.items()))
                for f, (lo, hi) in self.training.items()])
        for name, bind in (("without_ER", False), ("with_ER", True)):
            tables = self.tables[bind]
            independent = _merge_choices(t[0] for t in tables)
            shared = _merge_choices(t[1] for t in tables)
            curve = []
            for k in range(sum(r.m_safe for r in roots), n + 1):
                lower, root_gain, _ = _at_least(independent, k)
                upper, gain, path = _at_least(shared, k)
                curve.append(dict(K=k, root_achieved_K=root_gain, shared_achieved_K=gain,
                                  U_root_bank_gear_robust=None if lower is None else float(lower) / n,
                                  U_shared_bank_gear_robust=None if upper is None else float(upper) / n))
            rows = sorted(self.replays[bind], key=lambda r: r["root_id"])
            report[name] = dict(
                **curve[-1], curve=curve, roots=rows,
                gear_0_safety_flip_root_ids=[r["root_id"] for r in rows if r["gear_0_safety_flip"]],
                shared_witnesses=[] if path is None else
                [m for table, g in zip(tables, path) for m in table[2][g]])
        return report


def _v2_regimes(roots, bounds, bank, calibration):
    """Group at the first discretionary bank issue, then refine causally.

    Before the earliest onset there is no choice of bank command. The
    archived B0 prefix is exogenous. No candidate enters the partition.
    Within each class compatibility is checked on the actual command
    sequences, including actions with different labels and tied deliveries.
    """
    start = min((a.onset_tick for a in bank if a.dv), default=ONSET_TICKS[0])
    launches = {}
    for root in roots:
        launches.setdefault(pre_decision_info_key(root, (), 0), []).append(root)

    primary = _BankReport(R7, start, None, CONFIGURED)
    gear = _GearReport(roots, start)
    stress = _BankReport(ABS, start, None, CONFIGURED)
    ray = {age: _BankReport(RAY, start, age, CONFIGURED) for age in (EXACT, UNKNOWN, WORST)}
    historical = _BankReport(RAY, start, WORST, MEASURED)
    strict = _BankReport(STRICT, start, WORST, CONFIGURED)
    for launch in launches.values():
        for report in (primary, *ray.values(), strict):
            age = report.config["measurement_age"] or WORST
            rows = [[t for a in bank
                     for t in _continuations(r, a, report.model, measurement_age=age)]
                    for r in launch]
            first_class = len(report.classes[False])
            for key, group, trials in _issue_groups(launch, rows, start):
                report.add(group, trials, key)
                if report is primary:
                    stress.add(group, [[_abs_sensitivity(r, t, calibration, CONFIGURED) for t in row]
                                       for r, row in zip(group, trials)], key)
                if report is ray[WORST]:
                    historical.add(group, [[_retarget(r, t, MEASURED) for t in row]
                                           for r, row in zip(group, trials)], key)
            if report is primary:
                # A changed gear path can change delivery, so solve jointly
                # across the entire launch history, including early splits.
                gear.add(launch, rows, primary, first_class)
    regimes = {R7: primary.finish(roots, bounds), ABS: stress.finish(roots, bounds),
               R8: {RAY: {age: report.finish(roots, bounds) for age, report in ray.items()},
                    STRICT: strict.finish(roots, bounds)}}
    return regimes, historical.finish(roots, bounds), gear.finish(roots)


def _analysis_commit():
    if os.environ.get("HEGEL_CODE_COMMIT"):
        return os.environ["HEGEL_CODE_COMMIT"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _analysis_files():
    module = Path(__file__).resolve()
    return module, module.parents[2] / "scripts/hegel_contingency/compute_o2_causal_frontier.py"


def _v2_provenance(worlds, actions, archive, *, analysis_commit):
    solver = dict(DT=DT, HZ=HZ, FIFO=FIFO, BRAKE=BRAKE, GEAR_ZERO_BRAKE=GEAR_ZERO_BRAKE,
                  ACCEL=ACCEL, JERK=JERK, SLEW=SLEW, LOW=LOW, STRONG_LOW=STRONG_LOW,
                  MAX_AGE=MAX_AGE, EPS=EPS, BUDGET=BUDGET, horizon_ticks_after_prehistory=87,
                  deadline_s_after_prehistory=12., follower_target=CONFIGURED,
                  measurement_age_variants=[EXACT, UNKNOWN, WORST],
                  discrepancy_factors=_DISCREPANCY_FACTORS)
    return dict(source_archive_executable_commit=archive.get("code_commit"),
                analysis_executable_commit=analysis_commit,
                analysis_module_sha256={p.name: sha256(p.read_bytes()).hexdigest()
                                        for p in _analysis_files()},
                input_world_digest=canonical_digest(worlds),
                information_clock_version=INFORMATION_CLOCK_VERSION,
                action_bank_digest=canonical_digest(actions),
                solver_configuration=solver, solver_configuration_digest=canonical_digest(solver))


def _verify_git_revisions(recorded, *, strict, require_clean_commit_blob):
    """Resolve objects in the verifier's worktree, independent of the caller's cwd."""
    files = _analysis_files()
    repo = next((p for p in files[0].parents if (p / ".git").exists()), None)
    if repo is None:
        # A source distribution has no object database. External pins and
        # the on-disk source hashes still apply.
        if require_clean_commit_blob:
            raise ValueError("a Git worktree is required to verify committed O2 blobs")
        return

    def git(*args):
        try:
            return subprocess.check_output(["git", "--no-replace-objects", *args],
                                           cwd=repo, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError(f"cannot verify O2 Git object {args[-1]}") from error

    for key in ("source_archive_executable_commit", "analysis_executable_commit"):
        revision = recorded[key]
        if revision is not None and git("cat-file", "-t", revision).strip() != b"commit":
            raise ValueError(f"O2 {key} is not a Git commit")
    if strict or require_clean_commit_blob:
        revision = recorded["analysis_executable_commit"]
        # For local pre-commit replays only, allow the checked-out revision
        # plus edits. The recorded hashes must still match both files on disk.
        local = not require_clean_commit_blob and revision == git("rev-parse", "HEAD").decode().strip()
        for path in files:
            blob = git("show", f"{revision}:{path.relative_to(repo).as_posix()}")
            if sha256(blob).hexdigest() != recorded["analysis_module_sha256"][path.name] and not local:
                raise ValueError(f"O2 analysis_module_sha256 differs from committed {path.name}")


def _verify_provenance(receipt, strict, archive_commit, analysis_commit, world_digest, bank_digest,
                       require_clean_commit_blob):
    archive = receipt.get("archive", {})
    recorded = receipt["provenance"]
    if strict:
        if (receipt["N"] != 84 or archive.get("roots") != 84 or len(receipt["roots"]) != 84
                or receipt["primary_regime"] != R7):
            raise ValueError("publication requires the 84-root primary R7 panel")
        for name in ("without_ER", "with_ER"):
            classes = receipt["regimes"][R7][name]["equivalence_classes"]
            if not classes or any(not item["options"] or not item["member_actions"] for item in classes):
                raise ValueError(f"missing selected class witness for primary R7 {name}")
        if archive_commit is None and archive.get("partition") == "dev_criticality":
            archive_commit = TURN12
    for key, pin, name in (("source_archive_executable_commit", archive_commit, "archive"),
                           ("analysis_executable_commit", analysis_commit, "analysis")):
        revision = recorded[key]
        if strict or revision is not None or pin is not None:
            if (not isinstance(revision, str) or not re.fullmatch("[0-9a-fA-F]{40}", revision)
                    or len(set(revision.lower())) == 1
                    or pin is not None and revision != pin):
                raise ValueError(f"invalid O2 {key}")
            if strict and pin is None:
                raise ValueError(f"publication requires expected_{name}_commit")

    expected = _v2_provenance(receipt["roots"], receipt["actions"], archive,
                              analysis_commit=recorded["analysis_executable_commit"])
    for key, value in expected.items():
        if canonical_digest(recorded[key]) != canonical_digest(value):
            raise ValueError(f"O2 provenance mismatch for {key}")
    if world_digest is not None and expected["input_world_digest"] != world_digest:
        raise ValueError("unexpected O2 input_world_digest")
    if bank_digest is not None and expected["action_bank_digest"] != bank_digest:
        raise ValueError("unexpected O2 action_bank_digest")
    _verify_git_revisions(recorded, strict=strict, require_clean_commit_blob=require_clean_commit_blob)
    if strict:
        canonical_bank = canonical_digest([a.record() for a in action_bank()])
        if expected["action_bank_digest"] != canonical_bank:
            raise ValueError("publication requires the canonical 161-action R7 bank")
        if (archive.get("partition") != "dev_criticality" or archive_commit != TURN12
                or archive.get("source_manifest_digest") != DEV_MANIFEST_DIGEST):
            raise ValueError("unexpected DEV-Criticality-21 archive or source_manifest_digest")
        identities = [(r["root_id"], r["family_uid"], r["variant_uid"], r["mechanism"],
                       r["criticality_stratum"]) for r in receipt["roots"]]
        if canonical_digest(identities) != PANEL_DIGEST:
            raise ValueError("unexpected ordered DEV-Criticality-21 panel identities")
        worlds = [{k: v for k, v in r.items() if k not in ("b0_emg_trace", "brake_samples")}
                  for r in receipt["roots"]]
        if canonical_digest(worlds) != DEV_WORLD_DIGEST:
            raise ValueError("unexpected DEV-Criticality-21 root inputs or metadata")


def _action_from_record(record):
    action = Action(record["onset_tick"], record["dv"], record["capped"])
    if action.record() != record:
        raise ValueError("invalid bank action record")
    return action


def _verify_shared_branch(branch, groups, bank, bind, continuations):
    """Check supplied witnesses. Full-bank replay separately checks completeness."""
    classes = branch["equivalence_classes"]
    if len(classes) != len(groups):
        raise ValueError("incomplete equivalence classes")
    options = []
    for item, (tick, group) in zip(classes, groups):
        if item["root_ids"] != [r.root_id for r in group]:
            raise ValueError("incorrect equivalence class membership")
        for root in group:
            digest = canonical_digest(pre_decision_info_key(root, (), tick))
            if item.get("pre_decision_info_digest") != digest:
                raise ValueError(f"pre_decision_info_digest mismatch for root {root.root_id}")
        plans = {}
        for option in item["options"]:
            trials = []
            for root, member in zip(group, option["member_actions"], strict=True):
                action = _action_from_record(member["action"])
                if action not in bank:
                    raise ValueError("selected action outside the bank")
                trial = next((t for t in continuations(root, action)
                              if _member_action(root, t) == member), None)
                if trial is None or not trial.admissible(root, bind):
                    raise ValueError(f"invalid shared witness for root {root.root_id}")
                trials.append((root, trial))
            gain = sum(t.e_safe for _, t in trials)
            if gain != option["achieved_K"] or gain in plans:
                raise ValueError("inconsistent shared plan count")
            for (left, a), (right, b) in combinations(trials, 2):
                if not _compatible(left, right, a, b, _history_split(left, right)):
                    raise ValueError("incompatible class option")
            plans[gain] = trials
        if (bool(plans) != bool(item.get("member_actions"))
                or plans and any(item.get(k) != v for k, v in item["options"][-1].items())):
            raise ValueError("selected class witness disagrees with options")
        options.append(plans)

    # K may select the same joint witness repeatedly. Check every distinct
    # path across the entire panel, including pairs in different classes.
    checked = {}
    pairs = 0
    n = sum(len(group) for _, group in groups)
    mandatory = sum(r.m_safe for _, group in groups for r in group)
    if branch["K_M"] != mandatory or [p["K"] for p in branch["curve"]] != list(range(mandatory, n + 1)):
        raise ValueError("incomplete shared curve")
    for point in branch["curve"]:
        if point["U_shared_bank"] is None:
            continue  # No witness to check here. _verify_bank_replay checks every K.
        path = tuple(point["shared_class_gains"])
        if path not in checked:
            plan = [pair for table, k in zip(options, path, strict=True) for pair in table[k]]
            for (left, a), (right, b) in combinations(plan, 2):
                if not _compatible(left, right, a, b, _history_split(left, right)):
                    raise ValueError("incompatible selected shared actions")
                pairs += 1
            checked[path] = float(sum(Fraction(t.legacy) for _, t in plan)) / n
        if (sum(path) != point["shared_achieved_K"] or sum(path) < point["K"]
                or checked[path] != point["U_shared_bank"]):
            raise ValueError("shared curve disagrees with selected witnesses")
    return dict(checked_classes=len(classes), checked_members=n,
                distinct_shared_plans=len(checked), compatible_pairs=pairs)


def _bank_reports(regimes, historical):
    yield regimes[R7], R7, None, CONFIGURED
    yield regimes[ABS], ABS, None, CONFIGURED
    for age in (EXACT, UNKNOWN, WORST):
        yield regimes[R8][RAY][age], RAY, age, CONFIGURED
    yield regimes[R8][STRICT], STRICT, WORST, CONFIGURED
    yield historical, RAY, WORST, MEASURED


def _braking_sensitivity(roots, calibration):
    return dict(
        threshold_mps=LOW, nominal_low_mps2=BRAKE, strong_low_mps2=STRONG_LOW,
        high_brake_by_gear=[GEAR_ZERO_BRAKE, BRAKE],
        anonymous_legacy_samples_excluded=sum(
            "arm" not in sample for r in roots for sample in r.brake_samples),
        scope=("Fixed R7 pedal replay. Check extra front exposure at b_min and rear exposure "
               "at b_max. Retain nominal completion, timing, burden and all R7 constraints."),
        cell_axes=["speed_2mps_bin", "gear", "pedal_quartile", "previous_braking", "grade_deg"],
        calibration=[dict(cell=k, min_decel_mps2=lo, max_decel_mps2=hi, samples=n)
                     for k, (lo, hi, n) in calibration.items()])


def _verify_measured_channels(root, *, pinned_turn12=False):
    """Reconcile newly extracted state and command tapes with archived observations."""
    trace = root.b0_emg_trace
    speeds = trace.get("actual_speed_by_tick_mps")
    response = trace["brake_response_by_tick_mps2"]
    if (not _valid_response(speeds) or not 1 <= len(speeds) <= MAX_EPISODE_TICKS
            or len(speeds) != len(response)):
        raise ValueError("missing or misaligned measured speeds")
    minimum = trace.get("actual_min_speed_mps")
    if (max(speeds) > root.v_ref + 2.5 or abs(speeds[0] - root.b0_motion.speed_mps[0]) > .5
            or type(minimum) not in (int, float) or not abs(minimum - min(speeds)) <= EPS):
        raise ValueError("inconsistent measured speeds or minimum speed")
    length = trace.get("actual_ego_length_m")
    if type(length) not in (int, float) or not abs(length - root.ego_length_m) <= .15:
        raise ValueError("measured ego length disagrees with archived geometry")
    # The pinned launch-frame projections include 0.187679 m pedestrian
    # half-extents and cut-in half-widths up to 2.145949 m during rotation.
    hazard_min = .187679 if pinned_turn12 and root.mechanism == "occ_ped_dart" else .2
    width_max = 2.145949 if pinned_turn12 and root.mechanism == "adj_cut_in" else 2.
    pedals = trace["actual_applied_brake_by_tick"]
    samples = {s["interval_end_tick"]: s for s in root.brake_samples if s["arm"] == "B0_emg"}
    if any(t >= len(speeds) for t in samples):
        raise ValueError("B0_emg calibration interval outside measured speeds")
    centres = trace["actual_ego_center_by_tick_m"]
    for t, speed in enumerate(speeds):
        x, y = centres[t]
        ox, oy = trace["actual_hazard_center_by_tick_m"][t]
        hx, hy = trace["actual_ego_half_extents_by_tick_m"][t]
        rx, ry = trace["actual_hazard_half_extents_by_tick_m"][t]
        if (abs(2 * hx - root.ego_length_m) > .15 or not .5 <= hy <= 1.5
                or not hazard_min <= rx <= 6. or not hazard_min <= ry <= width_max):
            raise ValueError("nonphysical measured ego or hazard half-extents")
        lateral = abs(y - oy) - hy - ry
        gap = max(abs(x - ox) - hx - rx, lateral)
        # Centres have been translated into the launch frame.
        if (abs(lateral - trace["lateral_clearance_by_tick_m"][t]) > EPS
                or abs(gap - trace["actual_front_gap_by_tick_m"][t]) > EPS):
            raise ValueError("measured boxes disagree with archived clearances")
        if t:
            travel = .5 * DT * (speeds[t - 1] + speed)
            if abs(x - centres[t - 1][0] - travel) > .35:
                raise ValueError("measured longitudinal motion disagrees with speed")
            pressed = pedals[t - 1] > .01
            drop = max(0., (speeds[t - 1] - speed) / DT) if pressed else 0.
            if abs(drop - response[t]) > EPS:
                raise ValueError("measured pedal and speed disagree with archived braking")
            # The producer calibrates only intervals between two decisions.
            if t < len(pedals) and pressed and 0. < speeds[t - 1] <= LOW:
                expected = dict(arm="B0_emg", root_uid=root.root_uid, interval_end_tick=t,
                                speed_mps=speeds[t - 1], gear=trace["actual_applied_gear_by_tick"][t - 1],
                                pedal=pedals[t - 1], previous_pedal=pedals[t - 2] if t > 1 else 0.,
                                grade_deg=trace["actual_grade_by_tick"][0], decel_mps2=drop)
                if samples.pop(t, None) != expected:
                    raise ValueError("missing or mismatched B0_emg calibration interval")
    if samples:
        raise ValueError("unexpected B0_emg calibration intervals")


def _verify_publication_evidence(receipt, roots, audit, calibration, *,
                                 expected_arm_samples_digest=None, expected_measured_channels_digest=None):
    controllers = receipt["achieved_controller_points"]
    for arm in ARMS:
        k, cost = controllers[arm]["K"], controllers[arm]["c_n"]
        if (type(k) is not int or not 0 <= k <= len(roots)
                or type(cost) not in (float, int) or not 0. <= cost <= 10.):
            raise ValueError(f"invalid controller K or c_n for {arm}")
    if (controllers["B0_emg"]["K"] != sum(r.m_safe for r in roots)
            or controllers["B0_emg"]["ER_safe"] != sum(r.m_er_safe for r in roots)
            or controllers["B0"]["K"] != sum(r.b0_safe for r in roots)
            or canonical_digest(controllers) != DEV_CONTROLLER_DIGEST):
        raise ValueError("inconsistent DEV-Criticality-21 controller points")

    # Use the new replay of every M_safe root, independent of the supplied counts.
    count = audit["n_discrepancy_roots"]
    if count == 0 or audit["n_measured_attribution_roots"] != count:
        raise ValueError("publication requires complete measured factorial attribution")
    braking = _braking_sensitivity(roots, calibration)
    if not calibration or braking["anonymous_legacy_samples_excluded"]:
        raise ValueError("publication requires nonempty, arm-tagged brake calibration")
    if canonical_digest(receipt["braking_sensitivity"]) != canonical_digest(braking):
        raise ValueError("inconsistent brake calibration report")
    # _verify_provenance has already required TURN12 and its DEV manifest.
    if expected_arm_samples_digest is None:
        expected_arm_samples_digest = DEV_ARM_TAGGED_BRAKE_SAMPLES_DIGEST
    ordered = sorted(roots, key=lambda r: r.root_id)
    samples = [r.brake_samples for r in ordered]
    if canonical_digest(samples) != expected_arm_samples_digest:
        raise ValueError("brake calibration samples differ from the DEV archive")

    # Root defaults a missing trace to None. Publication requires an explicit
    # null for every unmeasured root as well as a trace on every M_safe root.
    if (any("b0_emg_trace" not in record for record in receipt["roots"])
            or any(r.m_safe != (r.b0_emg_trace is not None) for r in ordered)):
        raise ValueError("publication requires b0_emg_trace exactly on M_safe roots")
    measured = [r for r in ordered if r.b0_emg_trace is not None]
    all_measurements = [(r.root_id, r.b0_emg_trace) for r in measured]
    ids = {row["root_id"] for row in audit["roots"]}
    measurements = [(rid, trace) for rid, trace in all_measurements if rid in ids]
    if expected_measured_channels_digest is None:
        expected_measured_channels_digest = DEV_MEASURED_CHANNELS_WITH_COMMANDS_DIGEST
    if canonical_digest(measurements) != expected_measured_channels_digest:
        raise ValueError("measured factorial inputs differ from the DEV archive")
    pinned_turn12 = expected_measured_channels_digest == DEV_MEASURED_CHANNELS_WITH_COMMANDS_DIGEST
    if pinned_turn12:
        if canonical_digest(all_measurements) != DEV_ALL_MEASURED_CHANNELS_WITH_COMMANDS_DIGEST:
            raise ValueError("measured channels differ from the full DEV archive")
        original = [(rid, {k: v for k, v in trace.items() if k != "actual_brake_cmd_by_tick"})
                    for rid, trace in all_measurements]
        if (canonical_digest(original) != DEV_ALL_MEASURED_CHANNELS_DIGEST
                or canonical_digest([pair for pair in original if pair[0] in ids])
                != DEV_MEASURED_CHANNELS_DIGEST):
            raise ValueError("measured channels differ from the original DEV export")
    else:
        # Only the explicitly overridden synthetic fixture lacks replayable
        # state outside the discrepancy subset. Bind those legacy rows exactly.
        residual = [pair for pair in all_measurements if pair[0] not in ids]
        if canonical_digest(residual) == _LEGACY_NON_DISCREPANCY_DIGEST:
            measured = [r for r in measured if r.root_id in ids]
    for root in measured:
        _verify_measured_channels(root, pinned_turn12=pinned_turn12)


def _verify_bank_replay(receipt, roots, bank, calibration):
    """Re-solve from the input tapes, never from declared options or statuses.

    Identical deterministic tie breaking also binds unselected class gains,
    infeasible points, and the full cross-plant optimization to the bank.
    """
    bounds = [relaxation(r) for r in roots]
    if canonical_digest([r.get("relaxation") for r in receipt["roots"]]) != canonical_digest(bounds):
        raise ValueError("inconsistent root relaxation")
    follower_rows = [_follower_sensitivity(r) for r in roots]
    if canonical_digest(receipt["follower_sensitivity"]["roots"]) != canonical_digest(follower_rows):
        raise ValueError("inconsistent follower_sensitivity roots")

    expected = _v2_reports(roots, bounds, bank, calibration, follower_rows)
    for field, value in expected.items():
        if canonical_digest(receipt[field]) != canonical_digest(value):
            if field == "regimes":
                raise ValueError("inconsistent feasible class plan, feasibility curve or regime diagnostics")
            if field == "causal_gear_uncertainty_sensitivity":
                raise ValueError("inconsistent cross-plant gear witnesses or curve")
            raise ValueError(f"inconsistent O2 {field}")


def verify_o2_v2_receipt_consistency(
        receipt, *, strict_publication: bool = False, expected_archive_commit: str | None = None,
        expected_analysis_commit: str | None = None, expected_world_digest: str | None = None,
        expected_bank_digest: str | None = None, require_clean_commit_blob: bool = False,
        expected_arm_samples_digest: str | None = None, expected_measured_channels_digest: str | None = None):
    """Replay serialized policies and independently check omitted feasible counts.

    Publication requires an independent analysis commit pin, the full DEV panel,
    complete measured evidence and the canonical bank. Set require_clean_commit_blob
    to disallow local edits against HEAD, as the publication CLI does.
    The arm-sample and full-channel pin overrides are for synthetic tests only.
    """
    if (receipt.get("schema") != "o2-causal-frontier/2"
            or receipt.get("version") != "o2-longitudinal/2"):
        raise ValueError("expected an O2 v2 receipt")
    try:
        _verify_provenance(receipt, strict_publication, expected_archive_commit,
                           expected_analysis_commit, expected_world_digest, expected_bank_digest,
                           require_clean_commit_blob)
        worlds, actions = receipt["roots"], receipt["actions"]
        roots, bank = _validated_panel((root_from_receipt(w) for w in worlds),
                                       [_action_from_record(a) for a in actions])
        if receipt["N"] != len(roots):
            raise ValueError("wrong O2 panel size")
        calibration = calibrate_braking(roots)
        audit = m_safe_discrepancy_audit(roots)
        if strict_publication:
            _verify_publication_evidence(
                receipt, roots, audit, calibration, expected_arm_samples_digest=expected_arm_samples_digest,
                expected_measured_channels_digest=expected_measured_channels_digest)
        if canonical_digest(receipt["m_safe_discrepancy_audit"]) != canonical_digest(audit):
            raise ValueError("inconsistent factorial discrepancy audit")
        start = min((a.onset_tick for a in bank if a.dv), default=ONSET_TICKS[0])
        launches = {}
        for root in roots:
            launches.setdefault(pre_decision_info_key(root, (), 0), []).append(root)
        regimes = receipt["regimes"]
        historical = receipt["follower_sensitivity"]["measured_launch_target_ray_bank"]
        result = {}
        for report, model, age, target in _bank_reports(regimes, historical):
            if report["model"] != _BankReport(model, start, age, target).config:
                raise ValueError("incorrect O2 solver model")
            # Reject contradictory summaries before the expensive full-bank replay.
            if report["livelock_roots_count"] != len(report["livelock_certificates"]):
                raise ValueError("inconsistent livelock certificates")
            for name in ("without_ER", "with_ER"):
                key = f"admissible_{name.lower()}_count"
                feasible = sum(row[key] > 0 for row in report["rejection_attribution"])
                if report[name]["feasible_roots_count"] != feasible:
                    raise ValueError(f"inconsistent feasible_roots_count in {name}")

            def continuations(root, action):
                for trial in _continuations(root, action, model, follower_target=target,
                                            measurement_age=age or WORST):
                    yield _abs_sensitivity(root, trial, calibration, target) if model == ABS else trial

            groups = []
            for launch in launches.values():
                # A tied early delivery can require joint solution at launch.
                rows = [list(continuations(r, bank[0])) for r in launch]
                for key, group, _ in _issue_groups(launch, rows, start):
                    tick = start if key == pre_decision_info_key(group[0], (), start) else 0
                    groups.append((tick, group))

            for name in ("without_ER", "with_ER"):
                checks = _verify_shared_branch(report[name], groups, bank, name == "with_ER", continuations)
                if model == R7:
                    result[name] = checks

        _verify_bank_replay(receipt, roots, bank, calibration)
        if strict_publication:
            for name, checks in result.items():
                count = checks["distinct_shared_plans"]
                if (checks["checked_classes"] != 43 or checks["checked_members"] != 84
                        or count < 1 or checks["compatible_pairs"] != 3486 * count):
                    raise ValueError(f"incomplete primary R7 publication evidence for {name}")
        if receipt.get("consistency_verification", result) != result:
            raise ValueError("stored primary verification disagrees with replay")
        return result
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"malformed O2 v2 receipt: {error}") from error


def compute_frontier_v2(roots, *, controllers=None, bank=None, archive=None):
    """Finite-bank root and observation-conditioned optima on the same plant."""
    roots, bank = _validated_panel(roots, bank)
    bounds = [relaxation(r) for r in roots]
    worlds = [dict(_inputs(r, v2=True), relaxation=lb) for r, lb in zip(roots, bounds)]
    actions = [a.record() for a in bank]
    provenance = _v2_provenance(worlds, actions, archive or {}, analysis_commit=_analysis_commit())
    calibration = calibrate_braking(roots)
    reports = _v2_reports(roots, bounds, bank, calibration, [_follower_sensitivity(r) for r in roots])
    return dict(
        schema="o2-causal-frontier/2", version="o2-longitudinal/2", N=len(roots),
        actions=actions, roots=worlds, archive=archive or {}, provenance=provenance,
        achieved_controller_points=controllers or {},
        m_safe_discrepancy_audit=m_safe_discrepancy_audit(roots), **reports)


def _v2_reports(roots, bounds, bank, calibration, follower_rows):
    """Build every bank report and its interpretation from replayed inputs."""
    regimes, historical, gear = _v2_regimes(roots, bounds, bank, calibration)
    flatness = ("Under the universal E-contact veto only permitted noncompletion can change K. "
                "A minimizing shared plan completing all roots has the same cost at every threshold.")
    if all(p["shared_achieved_K"] == len(roots) for name in ("without_ER", "with_ER")
           for p in regimes[R7][name]["curve"]):
        flatness += (f" Both primary R7 branches achieve shared_achieved_K = {len(roots)} at the "
                     f"zero-contact minimum. U_shared_bank is constant from K = "
                     f"{regimes[R7]['without_ER']['K_M']} through {len(roots)}.")
    return dict(
        budget=BUDGET, primary_regime=R7,
        nominal_historical_plant="Primary R7 uses the fixed pre-ownership V5 gear for continuity.",
        causal_gear_uncertainty_sensitivity=gear,
        contact_veto_semantics=(
            "Trial.admissible vetoes E contact on every root at every K. Only permitted "
            "contact-free noncompletion can reduce the count of completed safe E outcomes."),
        k_flatness_note=flatness,
        hierarchy=["L_relax(K) <= C_root*(K) <= C_shared*(K)",
                   "C_root*(K) <= U_root_bank(K) <= U_shared_bank(K)",
                   "C_shared*(K) <= U_shared_bank(K)"],
        objective="Minimum root-mean legacy burden for at least K completed collision-free E twins",
        information_model=(
            "At issue t the policy observes v_ref, obs_delay_s, B0 speed, acceleration and "
            "occluder returns through t, and applied B0 brake, steering and available gear "
            "through t-1. Cruise holds launch speed during FIFO fill, then "
            "tracks B0[t] with a running maximum ceiling. V5 gear cannot distinguish histories. "
            "Commands agree until B0 histories or delivered threat/clear signals differ. "
            "Simultaneous clear signals remain indistinguishable. Tied threats use delivered "
            "near range and lateral position. No general CARLA deployability claim."),
        controller_scope="Empirical CARLA operating points in a different plant. No ordering assumed.",
        follower_sensitivity=dict(
            measured_launch_target_ray_bank=historical,
            action=Action(40, 8.).record(), regime=RAY, measurement_age=WORST,
            action_reference="Turn-14 v1 ego trajectory",
            quantity="minimum R gap in metres", primary_target=CONFIGURED,
            assumptions=("Measured launch initializes velocity. V1 holds the launch ceiling. "
                         "V2 uses the configured ceiling when available. The separate scripted "
                         "replay resets the target immediately to cruise as in the matrix runner. "
                         "All assume ideal tracking. Null indicates missing configuration."),
            roots=follower_rows),
        braking_sensitivity=_braking_sensitivity(roots, calibration),
        regimes=regimes)
