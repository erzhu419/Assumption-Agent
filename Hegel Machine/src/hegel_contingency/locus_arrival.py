"""Stationary occlusion geometry in the ego-centred, lane-aligned scene frame.

The front channel can repeat startup measurements with current packet
timestamps. R8 bounds acquisition age independently of actuator delay.
The legacy live scan allowance is retained for R7 replay.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .braking_profile import V52_LOW_SPEED_BRAKE_THRESHOLD_MPS, V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2
from .lattice import CorridorObstacle, KinematicEnvelope, OccluderBox, _ROUND_OFF_M
from .revision_verifier import front_box_bounds
from .track_s import DT, TrackSObservation


OBSERVATION_AGE_S = (0., .30)
_LIVE_SCAN_ALLOWANCE_S = .20
_HISTORY_TICKS = round(OBSERVATION_AGE_S[1] / DT)
_EDGE_EPS_M = .05  # half the nominal 10 cm longitudinal pose allowance
_VAN_LENGTH_M = 5.5
# Observable tracks give only the near face. Allow a 6 m parked box at
# the far end, keeping the earlier 5.5 m face for stop-before decisions.
_VAN_LENGTH_UPPER_M = 6.
_VAN_RADIUS_M = 1.

# Pedestrian speed, near edge beyond the van, longitudinal span, lateral radius.
_CROSSINGS = (
    (1.5, 1., .8, .4),
    (2.8, 1., .8, .4),
    (3.2, 1., .8, .4),
)
_MAX_REACH_M = max(offset + span for _, offset, span, _ in _CROSSINGS)
_LATE_START_S = .30  # allow new starts over the next six decisions while occluded


@dataclass(frozen=True, slots=True)
class _EgoTick:
    end_ns: int
    duration_s: float
    start_speed: float
    speed: float
    accel: float

    def travel(self, duration):
        """Integrate the last duration seconds of this measured interval."""
        if not self.duration_s:
            return 0.
        return duration * (self.speed + .5 * (self.start_speed - self.speed) * duration / self.duration_s)


def _age_distance(history, brake, *, window_s=OBSERVATION_AGE_S[1]):
    remaining = window_s
    distance = 0.
    for tick in reversed(history):
        dt = min(tick.duration_s, remaining)
        distance += tick.travel(dt)
        remaining -= dt
        if remaining <= 0.:
            return distance
    # When history is short, bound unobserved travel backwards
    # from the first measured speed by the physical full-brake slope.
    first = history[0]
    return distance + remaining * (first.start_speed + .5 * max(brake, -first.accel) * remaining)


@dataclass(frozen=True, slots=True)
class LocusState:
    """Stationary box with separate association and visibility clocks.

    The feasible interval for the near edge is [s_near, s_far - van length].
    A fresh lane scan bounds crossing age even when the box is unobserved.
    """

    s_near: float
    s_far: float
    y_lo: float
    y_hi: float
    sign: int
    first_seen_ns: int
    last_seen_ns: int
    gap_censored: bool
    last_clear_ns: int
    occlusion_cleared: bool = False
    excess_age_s: float = 0.

    @property
    def onset_ns(self):
        return self.first_seen_ns - round(OBSERVATION_AGE_S[1] * 1e9)

    @property
    def _starting_edges(self):
        outer = self.y_hi if self.sign > 0 else self.y_lo
        return outer, outer

    def hidden_sweeps(self, now_ns, lateral_band):
        """Bound unseen motion since the oldest possible clear lane scan."""
        if self.occlusion_cleared:
            return
        age = self.excess_age_s + max(0., (now_ns - self.last_clear_ns) * 1.e-9)
        left, right = lateral_band
        inner, outer = self._starting_edges
        for speed, offset, span, radius in _CROSSINGS:
            vy = -self.sign * speed
            # Bound both the earliest emergence and a late outboard start.
            lead = inner - self.sign * radius
            trail = (outer - self.sign * radius) + self.sign * (2. * radius) - vy * _LATE_START_S
            if vy < 0.:
                lo, hi = max(left, lead + vy * age), trail
            else:
                lo, hi = trail, min(right, lead + vy * age)
            yield CorridorObstacle(
                self.s_near + _VAN_LENGTH_M + offset, self.s_far + offset + span,
                lo, hi, v_y=vy)


@dataclass(frozen=True, slots=True)
class _MeasuredLocus(LocusState):
    """R8-only fields keep the serialized R7 causal state unchanged."""

    locus_uid: str = ""
    # Remaining integer scan delays and edge intervals in the capture frame.
    lag_ranges: tuple[tuple[int, float, float], ...] = ()

    @property
    def _starting_edges(self):
        # The hidden centre can already be inboard of the outer edge at
        # capture. A ray blocked by the van must still reach its inner face.
        return (self.y_lo, self.y_hi) if self.sign > 0 else (self.y_hi, self.y_lo)


def _associate(loci, measurements, age_slack, length=_VAN_LENGTH_M):
    """One-to-one association by compatible stationary edge and lane side."""
    matched = set()
    for observation in measurements:
        best = None
        for i, old in enumerate(loci):
            if i in matched or old.sign != observation.sign:
                continue
            dy = .5 * abs(old.y_lo + old.y_hi - observation.y_lo - observation.y_hi)
            if dy > _VAN_RADIUS_M:
                continue
            # A repeated range can lag the translated box, then catch up
            # on the next live frame. Use the full age only for matching.
            separation = max(old.s_near - observation.s_far, observation.s_near - old.s_far) + length
            if separation > (0. if observation.gap_censored else age_slack) + _ROUND_OFF_M:
                continue
            score = (separation > _ROUND_OFF_M, abs(old.s_far - observation.s_far) + dy, i)
            if best is None or score < best:
                best = score
        if best is None:
            matched.add(len(loci))
            loci.append(observation)
            continue
        disjoint, _, i = best
        matched.add(i)
        old = loci[i]
        # Intersect consistent ranges. A disjoint positive range supersedes
        # a repeated startup packet, retaining only the live age allowance.
        near = observation.s_near if disjoint else max(old.s_near, observation.s_near)
        far = observation.s_far if disjoint else min(old.s_far, observation.s_far)
        loci[i] = replace(old,
                          s_near=near, s_far=far,
                          y_lo=min(old.y_lo, observation.y_lo), y_hi=max(old.y_hi, observation.y_hi),
                          occlusion_cleared=old.occlusion_cleared and observation.gap_censored,
                          last_seen_ns=observation.last_seen_ns, gap_censored=observation.gap_censored)


@dataclass(frozen=True, slots=True)
class ArrivalState:
    """Episode-local memory, including motion before any occluder is visible."""

    loci: tuple[LocusState, ...] = ()
    history: tuple[_EgoTick, ...] = ()
    age_distance_m: float = 0.
    lateral_band: tuple[float, float] = (0., 0.)
    rear_bumper: float = 0.

    def advance(self, obs: TrackSObservation, ego: KinematicEnvelope, *, age_containment: bool = False) -> ArrivalState:
        now = obs.decision_ns
        previous = self.history[-1] if self.history else None
        if previous and now <= previous.end_ns:
            raise ValueError("arrival state requires increasing observation times")
        dt = (now - previous.end_ns) * 1.e-9 if previous else 0.
        if age_containment:
            return _contained_advance(self, obs, ego, previous, dt)
        tick = _EgoTick(now, dt, previous.speed if previous else ego.v0, ego.v0, ego.a0)
        history = (*self.history, tick)[-_HISTORY_TICKS:]
        travel = tick.travel(dt)
        d_max = _age_distance(history, ego.max_decel)
        # Retire a fully cleared prior before it can absorb a new censored gap.
        rear, front, left, right = front_box_bounds(ego)
        loci = [replace(box, s_near=box.s_near - travel, s_far=box.s_far - travel)
                for box in self.loci if box.s_far - travel + _MAX_REACH_M >= rear - _ROUND_OFF_M]
        if any(p.sensor == "front" and p.capture_ns == now for p in obs.packets):
            excess_age_s = max(0., _LIVE_SCAN_ALLOWANCE_S - ego.rho)
            d_excess = _age_distance(history, ego.max_decel, window_s=excess_age_s)
            observations = []
            for track in obs.visible_front_tracks:
                if track.get("kind") != "occluder" or track["speed_mps"] > .5:
                    continue
                gap = track["gap_m"]
                y = ego.y0 + track.get("lateral_m", 0.)
                edge = .5 * ego.length + gap
                # At zero gap, only front-sector membership
                # bounds the observed centre from below.
                low = edge if gap else -.5 * _VAN_LENGTH_M
                observations.append(LocusState(
                    low - d_excess - _EDGE_EPS_M, edge + _VAN_LENGTH_M + _EDGE_EPS_M,
                    y - _VAN_RADIUS_M, y + _VAN_RADIUS_M, 1 if y >= 0. else -1, now, now, gap == 0.,
                    last_clear_ns=now))
            _associate(loci, observations, d_max - d_excess)
            # The solid can still be alongside after the shadow has cleared.
            loci = [replace(box, last_clear_ns=now, excess_age_s=excess_age_s,
                            occlusion_cleared=(box.occlusion_cleared or box.s_far + d_excess <= front
                                               or (box.s_near <= front and box.last_seen_ns != now)))
                    for box in loci]
        band = min(ego.y_min, ego.y0 + left), max(ego.y_max, ego.y0 + right)
        return ArrivalState(tuple(loci), history, d_max, band, rear)

    @property
    def solids(self) -> tuple[OccluderBox, ...]:
        # A crossing beyond the van can outlive the physical box on dropout.
        return tuple(OccluderBox(box.s_near, box.s_far, box.y_lo, box.y_hi)
                     for box in self.loci if box.s_far >= self.rear_bumper - _ROUND_OFF_M)

    def hidden_sweeps(self) -> tuple[CorridorObstacle, ...]:
        return tuple(o for box in self.loci for o in box.hidden_sweeps(self.history[-1].end_ns, self.lateral_band))

    def late_crossings(self):
        """Latest starts at the nearest admissible crossing for visibility replay.

        The centre of an inflated occupancy sweep represents only an
        intermediate pedestrian. Its sightline can clear too soon.
        """
        for box in self.loci:
            if box.occlusion_cleared:
                continue
            outer = box.y_hi if box.sign > 0 else box.y_lo
            for speed, offset, span, radius in _CROSSINGS:
                near = box.s_near + _VAN_LENGTH_M + offset
                yield CorridorObstacle(near, near + span, outer - radius, outer + radius,
                                       t_onset=_LATE_START_S, v_y=-box.sign * speed)


@dataclass(frozen=True, slots=True)
class _MeasuredTick(_EgoTick):
    lateral: float
    heading: float


@dataclass(frozen=True, slots=True)
class _ContainedArrival(ArrivalState):
    measurement_age_bound_s: float = OBSERVATION_AGE_S[1]
    retirements: tuple[tuple[str, str], ...] = ()


def _informative_negative(obs, ego, box, loci, history, distance, band):
    """Sufficient clear-scan condition in the straight-road observation model.

    Require a positive return beyond the entire region. Cover all possible
    acquisition poses, the front sector and the fan of rays through every
    remaining emergence position. Unknown or moving blockers veto the test.
    """
    if (not obs.visible_front_tracks or obs.visible_side_tracks or not ego.lane_geometry_valid
            or ego.lane_verifier_version != "actual_v1" or any(t.heading for t in history)):
        return False
    x_near = box.s_near + _VAN_LENGTH_M + min(o for _, o, _, _ in _CROSSINGS)
    x_far = box.s_far + _MAX_REACH_M + distance
    if any(t.get("kind") != "vehicle" or t["speed_mps"] or .5 * ego.length + t["gap_m"] <= x_far
           for t in obs.visible_front_tracks):
        return False
    camera = ego.box_offset_x + .5 * ego.length + .1
    y_lo = min(t.lateral for t in history)
    y_hi = max(t.lateral for t in history)
    radius = max(r for _, _, _, r in _CROSSINGS)
    low, high = min(box.y_lo - radius, band[0]), max(box.y_hi + radius, band[1])
    # Front-sector membership is measured from ego, not from the camera.
    if x_near <= max(camera, y_hi - low, high - y_lo) + _ROUND_OFF_M:
        return False
    for other in loci:
        far = other.s_far + distance
        if far < camera - _ROUND_OFF_M or other.s_near > x_far:
            continue
        fraction = min(1., max(0., (far - camera) / (x_near - camera)))
        ray_lo = y_lo + min(0., low - y_lo) * fraction
        ray_hi = y_hi + max(0., high - y_hi) * fraction
        if ray_lo <= other.y_hi + _ROUND_OFF_M and ray_hi >= other.y_lo - _ROUND_OFF_M:
            return False
    return True


def _travel_bound(history, ego, ticks):
    """Upper odometric integral, including either endpoint quadrature."""
    if not ticks:
        return 0.
    brake = ego.max_decel
    if history[0].start_speed <= V52_LOW_SPEED_BRAKE_THRESHOLD_MPS:
        brake = max(brake, V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2)
    return _age_distance(history, brake, window_s=min(ticks * DT, OBSERVATION_AGE_S[1])) + sum(
        .5 * t.duration_s * abs(t.speed - t.start_speed) for t in history[-ticks:])


def _stationary_lag(box, measurement, previous, history, ego):
    """Intersect every possible fixed FIFO lag with the observed range change.

    At lag k, consecutive captures are separated by the odometry interval
    ending k ticks ago. The FIFO repeats the first measurement until filled.
    A partial history starting at a nonzero clock cannot use this constraint.
    """
    upper = measurement.s_far - _VAN_LENGTH_UPPER_M
    lower = upper - 2. * _EDGE_EPS_M
    ranges = []
    for k, lo, hi in box.lag_ranges:
        if k < len(history) and history[-1-k].duration_s:
            tick = history[-1-k]
            lo -= tick.duration_s * max(tick.speed, tick.start_speed)
            hi -= tick.duration_s * min(tick.speed, tick.start_speed)
        elif history[0].end_ns != 0:
            lo, hi = lower, upper
        if lo <= upper + _ROUND_OFF_M and hi >= lower - _ROUND_OFF_M:
            ranges.append((k, max(lo - _ROUND_OFF_M, lower), min(hi + _ROUND_OFF_M, upper)))
    consistent = bool(ranges)
    if not consistent:
        # No evidence or no consistent match. Preserve both the propagated
        # prediction and the full new measurement while restarting the fit.
        ranges = [(k, lower, upper) for k in range(_HISTORY_TICKS + 1)]
        box = replace(box, s_near=min(previous.s_near, measurement.s_near),
                      s_far=max(previous.s_far, measurement.s_far))
    oldest = ranges[-1][0]
    distance = _travel_bound(history, ego, oldest)
    if consistent:
        box = replace(box, s_near=max(box.s_near, lower - distance))
    return replace(box, lag_ranges=tuple(ranges), excess_age_s=min(oldest * DT, OBSERVATION_AGE_S[1])), distance


def _contained_advance(state, obs, ego, previous, dt):
    now = obs.decision_ns
    tick = _MeasuredTick(now, dt, previous.speed if previous else ego.v0, ego.v0, ego.a0, ego.y0, ego.psi0)
    history = (*state.history, tick)[-(_HISTORY_TICKS + 1):]
    # Odometry ends at the decision, whereas the actuator FIFO starts there.
    age = OBSERVATION_AGE_S[1]
    distance = _travel_bound(history, ego, _HISTORY_TICKS)
    travel = tick.travel(dt)
    spread = .5 * dt * abs(tick.speed - tick.start_speed)
    rear, _, left, right = front_box_bounds(ego)
    band = min(ego.y_min, ego.y0 + left), max(ego.y_max, ego.y0 + right)
    retired, loci = [], []
    for old in state.loci:
        consecutive = old.last_seen_ns == previous.end_ns and all(
            not t.duration_s or abs(t.duration_s - DT) < 1.e-9 for t in history)
        box = replace(old, s_near=old.s_near - travel - spread, s_far=old.s_far - travel + spread,
                      lag_ranges=old.lag_ranges if consecutive else ())
        if box.s_far + _MAX_REACH_M < rear - _ROUND_OFF_M:
            if not box.occlusion_cleared:
                retired.append((box.locus_uid, "physical_clearance"))
        else:
            loci.append(box)

    fresh = any(p.sensor == "front" and p.capture_ns == now for p in obs.packets)
    if fresh:
        observations = []
        lo, hi = min(t.lateral for t in history), max(t.lateral for t in history)
        for i, track in enumerate(obs.visible_front_tracks):
            if track.get("kind") != "occluder" or track["speed_mps"] > .5:
                continue
            gap = track["gap_m"]
            y = track.get("lateral_m", 0.)
            edge = ego.box_offset_x + .5 * ego.length + gap
            low = edge if gap else -.5 * _VAN_LENGTH_UPPER_M
            observations.append(_MeasuredLocus(
                low - distance - _EDGE_EPS_M, edge + _VAN_LENGTH_UPPER_M + _EDGE_EPS_M,
                lo + y - _VAN_RADIUS_M, hi + y + _VAN_RADIUS_M, 1 if ego.y0 + y >= 0. else -1,
                now, now, gap == 0., last_clear_ns=now, excess_age_s=age, locus_uid=f"{now}/{i}"))
        # Even a repeated startup packet contains the full [0, age] range.
        # Intersect only overlapping stationary intervals. A disjoint range
        # is a new locus and must not erase a prior obligation.
        predicted = loci[0] if loci else None
        _associate(loci, observations, 0., _VAN_LENGTH_UPPER_M)
        for i, box in enumerate(loci):
            if box.last_seen_ns == now:
                if len(observations) == len(loci) == 1 and not box.gap_censored:
                    box, distance = _stationary_lag(box, observations[0], predicted or box, history, ego)
                else:
                    box = replace(box, lag_ranges=(), excess_age_s=age)
                loci[i] = replace(box, last_clear_ns=now)
            elif not box.occlusion_cleared and _informative_negative(obs, ego, box, loci, history, distance, band):
                loci[i] = replace(box, occlusion_cleared=True)
                retired.append((box.locus_uid, "informative_negative"))

    # A new IPC timestamp on an unrelated track does not refresh a lost box.
    bound = max((box.excess_age_s + (now - box.last_seen_ns) * 1.e-9
                 for box in loci if not box.occlusion_cleared),
                default=age if fresh else getattr(state, "measurement_age_bound_s", age) + dt)
    return _ContainedArrival(tuple(loci), history, distance, band, rear, bound, tuple(retired))
