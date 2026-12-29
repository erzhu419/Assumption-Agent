"""Stationary occlusion geometry in the ego-centred, lane-aligned scene frame.

The front channel can carry an older measurement even with a current packet
timestamp. Only past ego motion belongs in that range correction. Future
response and actuator delays remain on the verifier's trajectory clock.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .lattice import CorridorObstacle, KinematicEnvelope, OccluderBox, _ROUND_OFF_M
from .revision_verifier import front_box_bounds
from .track_s import DT, TrackSObservation


OBSERVATION_AGE_S = (0., .30)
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


def _age_distance(history, brake):
    remaining = OBSERVATION_AGE_S[1]
    distance = 0.
    for tick in reversed(history):
        dt = min(tick.duration_s, remaining)
        distance += tick.travel(dt)
        remaining -= dt
        if remaining <= 0.:
            return distance
    # Before six intervals are available, bound unobserved travel backwards
    # from the first measured speed by the physical full-brake slope.
    first = history[0]
    return distance + remaining * (first.start_speed + .5 * max(brake, -first.accel) * remaining)


@dataclass(frozen=True, slots=True)
class LocusState:
    """Envelope of a single stationary box and its absolute crossing clock.

    The feasible interval for the near edge is [s_near, s_far - van length].
    The latest observation time can precede the current propagation time.
    """

    s_near: float
    s_far: float
    y_lo: float
    y_hi: float
    sign: int
    first_seen_ns: int
    last_seen_ns: int
    gap_censored: bool

    @property
    def onset_ns(self):
        return self.first_seen_ns - round(OBSERVATION_AGE_S[1] * 1e9)

    def hidden_sweeps(self, now_ns, lateral_band):
        """Translate each absolute onset interval into one moving lateral band.

        The first start continues across dropouts. New starts remain possible
        while visibility is unresolved. At time zero the leading edge has
        already travelled for the full elapsed time and the trailing edge
        includes delayed starts. Extending the latter backwards before its
        start is conservative. Each nonzero speed gives a finite lateral exit
        even though the verifier may continue beyond its planning horizon.
        """
        elapsed = (now_ns - self.onset_ns) * 1.e-9
        left, right = lateral_band
        # Include all observed positions of the van's outer lateral edge.
        low = self.y_lo + (2. * _VAN_RADIUS_M if self.sign > 0 else 0.)
        high = self.y_hi - (2. * _VAN_RADIUS_M if self.sign < 0 else 0.)
        for speed, offset, span, radius in _CROSSINGS:
            vy = -self.sign * speed
            # Once the earliest start has fully exited on the opposite side,
            # only younger crossings can reach the lane or the measured ego
            # box. Clip that outgoing edge even for arbitrarily long holds.
            first, last = vy * elapsed, -vy * _LATE_START_S
            lo = max(left - radius, low + first) if vy < 0. else low + last
            hi = min(right + radius, high + first) if vy > 0. else high + last
            yield CorridorObstacle(
                self.s_near + _VAN_LENGTH_M + offset, self.s_far + offset + span,
                lo - radius, hi + radius, v_y=vy)


def _associate(loci, measurements):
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
            if not observation.gap_censored and observation.s_near > old.s_far - _VAN_LENGTH_M:
                continue
            score = (abs(old.s_far - observation.s_far) + dy, i)
            if best is None or score < best:
                best = score
        if best is None:
            matched.add(len(loci))
            loci.append(observation)
            continue
        _, i = best
        matched.add(i)
        old = loci[i]
        # Intersect the translated prior with the current range evidence.
        # A clamped reading supplies only an upper bound on the near edge.
        loci[i] = replace(old,
                          s_near=old.s_near if observation.gap_censored else max(old.s_near, observation.s_near),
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
        loci = [replace(box, s_near=box.s_near - travel, s_far=box.s_far - travel) for box in self.loci]
        observations = []
        if any(p.sensor == "front" and p.capture_ns == now for p in obs.packets):
            for track in obs.visible_front_tracks:
                if track.get("kind") != "occluder" or track["speed_mps"] > .5:
                    continue
                gap = track["gap_m"]
                y = ego.y0 + track.get("lateral_m", 0.)
                edge = .5 * ego.length + gap
                # On first sight at zero gap, only front-sector membership
                # bounds the observed centre from below.
                low = edge if gap else -.5 * _VAN_LENGTH_M
                observations.append(LocusState(
                    low - d_max - _EDGE_EPS_M, edge + _VAN_LENGTH_M + _EDGE_EPS_M,
                    y - _VAN_RADIUS_M, y + _VAN_RADIUS_M, 1 if y >= 0. else -1, now, now, gap == 0.))
        _associate(loci, observations)
        # A track disappearing or another actor becoming visible proves
        # nothing about the hidden zone. Wait for the entire reachable box.
        rear, _, left, right = front_box_bounds(ego)
        retained = tuple(box for box in loci if box.s_far + _MAX_REACH_M >= rear - _ROUND_OFF_M)
        band = min(ego.y_min, ego.y0 + left), max(ego.y_max, ego.y0 + right)
        return ArrivalState(retained, history, d_max, band)

    @property
    def solids(self) -> tuple[OccluderBox, ...]:
        return tuple(OccluderBox(box.s_near, box.s_far, box.y_lo, box.y_hi) for box in self.loci)

    def hidden_sweeps(self) -> tuple[CorridorObstacle, ...]:
        return tuple(o for box in self.loci for o in box.hidden_sweeps(self.history[-1].end_ns, self.lateral_band))
