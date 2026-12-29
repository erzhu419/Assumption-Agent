"""Offline O2 bounds on a declared longitudinal, root-conditioned policy class.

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
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from functools import lru_cache
from math import ceil, fsum, inf, isfinite, sqrt
from typing import Any

from .braking_profile import (
    V52_LOW_SPEED_BRAKE_THRESHOLD_MPS as LOW,
    stop_distance, trapezoid_drop, trapezoid_times,
)
from .canonical import canonical_digest
from .tree_telemetry import (
    DT, compute_fixed_horizon_burden, compute_full_horizon_burden,
    compute_legacy_profile_burden, reference_motion,
)

R7 = "r7_a_honest_physics"
R8 = "r8_ab_persistent_obligation"
RAY = "r8_ab_ray_clearance"
STRICT = "r8_ab_strict_no_empty_road_negative"
ONSET_TICKS = (40, 45, 50, 55, 58, 60, 62, 65, 68, 70)
YIELDS = (1., 2., 3., 4., 4.5, 5.5, 6.5, 8.)
FIFO = round(.30 / DT)
BRAKE, ACCEL, JERK = 6., 3., 10.
SLEW = JERK * DT
BUDGET = .050000
EPS = 1.e-10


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
                       self.follower_delay_s, self.sightline_m)
        numbers = (*positive, *nonnegative, self.hazard_near_m, self.hazard_far_m,
                   self.occ_y_m, self.follower_gap_m, *self.hazard_y_m, *self.hazard_dx_m)
        if (min(positive) <= 0 or min(nonnegative) < 0 or not all(map(isfinite, numbers))
                or any(v is not None and not isfinite(v)
                       for v in (self.occ_near_m, self.ray_clear_m, self.stationary_return_m,
                                 *self.occ_gaps_m))):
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
        return 3.65 if self.gear == 0 else BRAKE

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


def _drive(root, action, model, emergency):
    """Issue command t at interval j=t+FIFO. The first FIFO is preloaded.

    The cruise speed schedule is fixed ex ante from benign B0. It is a
    tracking target, subject to jerk and acceleration, with a hard ceiling
    at its maximum. Lookahead through the *command* FIFO uses only already
    committed actions. Observation access stops at t-lag. Commands cannot
    be cancelled when E and N first separate.
    """
    reference = root.b0_motion.speed_mps
    high, ceiling = root.high_brake, root.speed_limit
    profile = _yield_commands(action.dv, high)
    duty = model != R7 and root.occ_near_m is not None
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
    delivered = released = reserve = None
    max_shift = 0.
    cleared = owned = False
    for j in range(root.deadline):
        t = j - FIFO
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
        speed, station = v[-1], x[-1]
        floor = _brake(speed, previous, high)
        cap = min(ACCEL, previous + SLEW, _ramp_limit(ceiling - speed))
        age = t - action.onset_tick
        recover = action.capped and age >= len(profile) and released is None
        if emergency and delivered is not None and not cleared:
            desired = floor
            recover = False
        elif action.dv and age >= 0 and released is None and not recover:
            desired = profile[age] if age < len(profile) else 0.
        else:
            gap = _at(reference, j + 1) - speed
            desired = _ramp_limit(gap) if gap >= 0. else -_ramp_limit(-gap)
        command = max(floor, min(cap, desired))
        if t >= 0 and (duty or recover):
            if duty:
                # A stationary measurement may be up to six ticks old.
                # Translate by the entire possible acquisition travel.
                shift = x[t] - x[max(0, t - FIFO)] + max(0, FIFO - t) * DT * ceiling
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
        previous = command
        if j + 1 >= root.horizon and x[-1] >= root.completion_m:
            break
    return Trajectory(x, v, a, delivered, released, x[-1] >= root.completion_m,
                      reserve, pulses, max_shift)


def _lateral_interval(a, b, width):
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


def _front(root, trajectory, *, benign=False):
    """Continuous swept-box test, including crossings between samples."""
    worst = inf
    if (root.occ_near_m is not None
            and abs(root.occ_y_m) <= root.ego_width_m / 2 + root.occ_half_width_m):
        worst = max(root.occ_near_m - root.half - trajectory.x[-1],
                    -root.occ_near_m - root.occ_length_m - root.half) - root.margin_m
    geometry = root.benign_geometry if benign else vars(root)
    if geometry is None:
        return None if worst == inf else worst
    low = geometry["hazard_near_m"] - root.half - root.margin_m
    high = geometry["hazard_far_m"] + root.half + root.margin_m
    width = root.ego_width_m / 2 + geometry["hazard_radius_m"]
    y, offsets = geometry["hazard_y_m"], geometry["hazard_dx_m"] or (0.,)
    for t, accel in enumerate(trajectory.a):
        window = _lateral_interval(_at(y, t), _at(y, t + 1), width)
        if window is None:
            continue
        dx = _at(offsets, t)
        left, right = _range(trajectory.x[t] - dx, trajectory.v[t] -
                             (_at(offsets, t + 1) - dx) / DT, accel, *window)
        worst = min(worst, max(low - right, left - high))
    return None if worst == inf else worst


def _rear(root, trajectory):
    """Matrix runner's delayed continuous-gap follower, with exact gap minima."""
    lag = round(root.follower_delay_s / DT)
    cruise = target = root.follower_speed_mps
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


def trial_motion(root, trajectory):
    """Longitudinal actions retain B0 steering and use normalized brake effort."""
    base = root.b0_motion
    decisions = []
    for t, command in enumerate(trajectory.a):
        speed = trajectory.v[t]
        brake = max(0., -command) / (root.high_brake if speed > LOW else BRAKE)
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


def evaluate_action(root, action, model=R7):
    """Check two continuations with the *same* causal prefix.

    E can keep the nominal commands (including pass-before), or request
    emergency braking on delivery. Both are fixed recourse maps, selected
    offline per root. Identical longitudinal commands apply to the rear twins.
    A contact-free nominal completion dominates a brake for the E count.
    """
    if model not in (R7, RAY, STRICT):
        raise ValueError("unknown information model")
    n = _drive(root, action, model, False)
    front = _front(root, n)
    e = n
    if front is not None and front <= 0. and n.delivery is not None:
        e = _drive(root, action, model, True)
        front = _front(root, e)
    common = len(n.a) if n.delivery is None else n.delivery + FIFO
    if n.delivery != e.delivery or n.a[:common] != e.a[:common]:
        raise AssertionError("pre-delivery commands or pending FIFO diverged")
    r_gap = _rear(root, n)
    motion = trial_motion(root, n)
    legacy = compute_legacy_profile_burden(root.b0_motion, motion, v_ref=root.v_ref)
    full = compute_full_horizon_burden(root.b0_motion, motion, v_ref=root.v_ref)
    return Trial(action, n, e, front, _front(root, n, benign=True),
                 r_gap, r_gap if e is n else _rear(root, e),
                 legacy, full["full_horizon_scalar"])


def _inputs(root):
    motion = root.b0_motion
    return dict({k: v for k, v in vars(root).items() if k != "b0_motion"},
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
    fixed = compute_fixed_horizon_burden(root.b0_motion, trial_motion(root, n))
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
                high_brake_by_gear=[3.65, BRAKE], low_brake=BRAKE, jerk=JERK, accel=ACCEL,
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
    trial = evaluate_action(root, action, model)
    if action not in bank or not trial.admissible(root, bind_rear):
        raise ValueError("infeasible witness")
    bound = relaxation(root)["cost"] if trial.e_safe else 0.
    expected = _witness(root, trial, bound, canonical_digest(config))
    if canonical_digest(expected) != canonical_digest(witness):
        raise ValueError("witness replay mismatch")
    return trial


def _enumerate(root, model, bank, lower, model_digest):
    """One minimum for each possible contribution (0 or 1) to K."""
    choices = {False: {}, True: {}}
    statuses = []
    for action in bank:
        trial = evaluate_action(root, action, model)
        if trial.e_safe and trial.benign.complete and lower > trial.legacy + 1.e-12:
            raise AssertionError(f"invalid O2 relaxation for {root.root_uid}, {action}")
        statuses.append(trial.status)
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
    return statuses, alternatives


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
    # The strict proof rules out the whole product before any enumeration.
    results = [([], {False: {}, True: {}}) if proofs else
               _enumerate(root, model, bank, lb["cost"], digest)
               for root, lb in zip(roots, bounds)]
    result = dict(model=config, model_and_action_class_digest=digest,
                  livelock_roots_count=len(proofs), livelock_certificates=proofs,
                  status="infeasible" if proofs else "evaluated",
                  action_statuses=[dict(root_id=r.root_id, E=statuses)
                                   for r, (statuses, _) in zip(roots, results)])
    for key, bind in (("without_ER", False), ("with_ER", True)):
        result[key] = _curve(roots, [options[bind] for _, options in results],
                             bounds, controllers, bind, bool(proofs))
    return result


def compute_frontier(roots, *, controllers=None, bank=None):
    """Full 0..N frontier with a shared witness table for all targets."""
    roots = sorted(roots, key=lambda r: r.root_id)
    if not roots or any(len({getattr(r, k) for r in roots}) != len(roots)
                        for k in ("root_uid", "root_id", "variant_uid")):
        raise ValueError("expected distinct nonempty roots")
    bank = tuple(action_bank() if bank is None else bank)
    if not bank or len(set(bank)) != len(bank):
        raise ValueError("expected distinct nonempty actions")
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
