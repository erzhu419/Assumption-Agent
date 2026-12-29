"""Stationary occlusion geometry in the ego-centred, lane-aligned scene frame.

The front channel can carry an older measurement even with a current packet
timestamp. A live range uses only the excess longitudinal age allowance.
Lateral emergence and travel across missing observations retain their full clocks.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .lattice import CorridorObstacle, KinematicEnvelope, OccluderBox, _ROUND_OFF_M
from .revision_verifier import front_box_bounds
from .track_s import DT, TrackSObservation


OBSERVATION_AGE_S = (0., .30)
_EXCESS_AGE_S = max(0., OBSERVATION_AGE_S[1] - .25)
_HISTORY_TICKS = round(OBSERVATION_AGE_S[1] / DT)
_EDGE_EPS_M = .05  # half the nominal 10 cm longitudinal pose allowance
_VAN_LENGTH_M = 5.5
_VAN_RADIUS_M = 1.

# (crossing speed, near edge beyond the van, longitudinal span, lateral
# radius). The car crosses broadside. Both shapes are centred 1.4 m past
# the van's far face, consistent with the original pedestrian geometry.
_CROSSINGS = (
    (1.5, 1., .8, .4),
    (2.8, 1., .8, .4),
    (3.2, 1., .8, .4),
    (6., .4, 2., 2.25),
    (8., .4, 2., 2.25),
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

    @property
    def onset_ns(self):
        return self.first_seen_ns - round(OBSERVATION_AGE_S[1] * 1e9)

    def hidden_sweeps(self, now_ns, lateral_band):
        """Bound unseen motion since the oldest possible clear lane scan."""
        if self.occlusion_cleared:
            return
        age = OBSERVATION_AGE_S[1] + max(0., (now_ns - self.last_clear_ns) * 1.e-9)
        left, right = lateral_band
        outer = self.y_hi if self.sign > 0 else self.y_lo
        for speed, offset, span, radius in _CROSSINGS:
            vy = -self.sign * speed
            # At capture the pedestrian centre or vehicle bumper is at the
            # outer edge. Keep delayed starts and clip only the outgoing edge.
            lead = outer - self.sign * (radius if speed < 6. else 0.)
            trail = lead + self.sign * (2. * radius) - vy * _LATE_START_S
            if vy < 0.:
                lo, hi = max(left, lead + vy * age), trail
            else:
                lo, hi = trail, min(right, lead + vy * age)
            yield CorridorObstacle(
                self.s_near + _VAN_LENGTH_M + offset, self.s_far + offset + span,
                lo, hi, v_y=vy)


def _associate(loci, measurements, age_slack):
    """One-to-one association by compatible stationary edge and lane side."""
    matched = set()
    for observation in measurements:
        best = None
        for i, old in enumerate(loci):
            if i in matched or old.sign != observation.sign:
                continue
            dy = .5 * abs(old.y_lo + old.y_hi - observation.y_lo - observation.y_hi)
            if dy > _VAN_RADIUS_M or old.s_near > observation.s_far - _VAN_LENGTH_M:
                continue
            # A repeated range can lag the translated box. Use the full
            # age only for association and prefer a live overlap.
            lagged = observation.s_near > old.s_far - _VAN_LENGTH_M
            if lagged and (observation.gap_censored or observation.s_near - age_slack > old.s_far - _VAN_LENGTH_M):
                continue
            score = (lagged, abs(old.s_far - observation.s_far) + dy, i)
            if best is None or score < best:
                best = score
        if best is None:
            matched.add(len(loci))
            loci.append(observation)
            continue
        lagged, _, i = best
        matched.add(i)
        old = loci[i]
        # Intersect the translated prior with the current range evidence.
        # Even a clamped gap has a finite lower bound from the front sector.
        loci[i] = replace(old,
                          s_near=old.s_near if lagged else max(old.s_near, observation.s_near),
                          s_far=min(old.s_far, observation.s_far),
                          y_lo=min(old.y_lo, observation.y_lo), y_hi=max(old.y_hi, observation.y_hi),
                          last_seen_ns=observation.last_seen_ns, gap_censored=observation.gap_censored)


@dataclass(frozen=True, slots=True)
class ArrivalState:
    """Episode-local memory, including motion before any occluder is visible."""

    loci: tuple[LocusState, ...] = ()
    history: tuple[_EgoTick, ...] = ()
    age_distance_m: float = 0.
    lateral_band: tuple[float, float] = (0., 0.)
    rear_bumper: float = 0.

    def advance(self, obs: TrackSObservation, ego: KinematicEnvelope) -> ArrivalState:
        now = obs.decision_ns
        previous = self.history[-1] if self.history else None
        if previous and now <= previous.end_ns:
            raise ValueError("arrival state requires increasing observation times")
        dt = (now - previous.end_ns) * 1.e-9 if previous else 0.
        tick = _EgoTick(now, dt, previous.speed if previous else ego.v0, ego.v0, ego.a0)
        history = (*self.history, tick)[-_HISTORY_TICKS:]
        travel = tick.travel(dt)
        d_max = _age_distance(history, ego.max_decel)
        # Retire a fully cleared prior before it can absorb a new censored gap.
        rear, front, left, right = front_box_bounds(ego)
        loci = [replace(box, s_near=box.s_near - travel, s_far=box.s_far - travel)
                for box in self.loci if box.s_far - travel + _MAX_REACH_M >= rear - _ROUND_OFF_M]
        if any(p.sensor == "front" and p.capture_ns == now for p in obs.packets):
            d_excess = _age_distance(history, ego.max_decel, window_s=_EXCESS_AGE_S)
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
            # A fresh scan can clear the far face with the same range allowance.
            loci = [replace(box, last_clear_ns=now,
                            occlusion_cleared=box.occlusion_cleared or box.s_far + d_excess <= front)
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
