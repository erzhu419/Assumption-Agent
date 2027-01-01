"""Observable crossing occupancy and joint stopping continuations for V6.2."""

from dataclasses import dataclass, replace
from math import ceil, cos, hypot, sin, tan
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from .actuator_envelope import (
    CARLA_DELAY_TICKS, BrakingPlantEnvelope, RolloutBank, _integrate, _triple,
    rollout_bank, stack_delay_banks,
)
from .curved_path import sample_path_pose_and_curvature
from .native_preview import CandidateAction
from .observations import CommandTuple, ObservationV6, TrackV6
from .swept_footprint import CLEAR, _follower, rear_horizon, verify_rollouts
from .visible_shield import _road_clearance, _terminal_reasons


# Four ticks for emergency brake buildup in the stopping-distance model.
# Physical rollout transport remains CARLA_DELAY_TICKS.
BRAKE_ONSET_LAG_S = .20
_H = .05
_TIMES = _H * np.arange(81)
_GRID = np.arange(0., 4.05, .10)
_ArcBank = Union[np.ndarray, Sequence[np.ndarray], RolloutBank, Sequence[RolloutBank]]


@dataclass(frozen=True)
class CrossingClearance:
    """Worst signed gap and largest dwell change across committed crossings."""

    admissible: bool = True
    reason: str = ""
    min_gap_m_or_s: float = CLEAR
    dwell_delta_s: float = 0.
    supported: bool = True


def _distance(bank):
    arc = np.zeros_like(bank.speed)
    increments = (bank.speed[..., :-1] + bank.speed[..., 1:]) * (bank.h / 2)
    np.cumsum(increments, axis=-1, out=arc[..., 1:])
    return arc


def _arcs(bank):
    """[plant/delay, candidate, time] travelled metres on the 20 Hz grid."""
    if isinstance(bank, RolloutBank):
        arc = _distance(bank)
        if bank.h != _H:
            raise ValueError("expected 20 Hz rollouts")
        if len(bank.t) < len(_TIMES):
            # RolloutBank covers the complete stop, then remains stationary.
            arc = np.pad(arc, ((0, 0), (0, 0), (0, len(_TIMES)-len(bank.t))), mode="edge")
        return arc[..., :len(_TIMES)]
    if len(bank) and isinstance(bank[0], RolloutBank):
        return np.concatenate([_arcs(b) for b in bank], axis=1)
    arc = np.asarray(bank, float)
    if arc.ndim not in (1, 2, 3) or arc.shape[-1] != len(_TIMES):
        raise ValueError("expected four seconds of 20 Hz arc lengths")
    return arc.reshape((1,) * (3-arc.ndim) + arc.shape)


def _near_path(ego, track, age, bounds):
    """Discard only tubes with disjoint enclosing boxes over all four seconds."""
    vx, vy = track.velocity_xy
    v = hypot(vx, vy)
    scale = _GRID[-1]*(v+track.vel_sigma_mps+_GRID[-1])/v
    margin = track.pos_sigma_m + max(age, track.observation_age_s)*v + .15
    radius = (hypot(ego.length_m, ego.width_m) +
              hypot(track.length_m+2*margin, track.width_m+2*margin))/2
    x, y = track.center_xy
    left, right, bottom, top = bounds
    return not (max(x, x+vx*scale) < left-radius or min(x, x+vx*scale) > right+radius
                or max(y, y+vy*scale) < bottom-radius or min(y, y+vy*scale) > top+radius)


def _zones(ego, track, age, arc, x, y, c, s):
    """Intersect a moving OBB with all sampled ego boxes at once.

    For each of the four separating axes, overlap constrains the actor's
    translation along its measured direction to one interval. Intersect
    these intervals *before* comparing with its swept displacement bounds.
    This also covers crossings between samples of the actor clock.
    """
    vx, vy = track.velocity_xy
    v = hypot(vx, vy)
    ux, uy = vx/v, vy/v
    a, b = ego.length_m/2, ego.width_m/2
    p, q = track.length_m/2, track.width_m/2
    ca, sa = cos(track.yaw_rad), sin(track.yaw_rad)
    inflation = track.pos_sigma_m + max(age, track.observation_age_s)*v + .15
    dx, dy = x-track.center_xy[0], y-track.center_xy[1]
    parallel, cross = np.abs(c*ca+s*sa), np.abs(s*ca-c*sa)
    lo, hi = np.zeros_like(arc), np.full_like(arc, np.inf)
    for projection, rate, extent in (
        (dx*c+dy*s, ux*c+uy*s, a+p*parallel+q*cross),
        (dy*c-dx*s, uy*c-ux*s, b+p*cross+q*parallel),
        (dx*ca+dy*sa, ux*ca+uy*sa, p+a*parallel+b*cross),
        (dy*ca-dx*sa, uy*ca-ux*sa, q+a*cross+b*parallel),
    ):
        radius = extent + inflation
        moving = np.abs(rate) > 1e-12
        divisor = np.where(moving, rate, 1.)
        left, right = (projection-radius)/divisor, (projection+radius)/divisor
        np.maximum(lo, np.minimum(left, right), out=lo, where=moving)
        np.minimum(hi, np.maximum(left, right), out=hi, where=moving)
        hi[(~moving) & (np.abs(projection) > radius)] = -1.

    # Integrate +/-2 m/s², saturating at rest. The intervening tube
    # includes constant velocity and both extremes of speed uncertainty.
    slow = max(0., v-track.vel_sigma_mps)
    dt = np.minimum(_GRID, slow/2.)
    near = dt*(slow-dt)
    far = _GRID*(v+track.vel_sigma_mps+_GRID)
    overlap = (lo <= hi) & (lo <= far[-1])
    if not overlap.any():
        return
    edges = np.flatnonzero(np.diff(overlap, prepend=False, append=False))
    for i, j in edges.reshape(-1, 2):
        # Entry and exit can occur anywhere between occupied and clear
        # samples. Enclose both intervals within the supported path.
        start = arc[i-1] if i else 0.
        end = arc[j] if j < len(arc) else arc[-1]
        first = np.searchsorted(far, lo[i:j].min(), side="left")
        last = np.searchsorted(near, hi[i:j].max(), side="right")
        yield start, end, _GRID[max(0, first-1)], _GRID[min(len(_GRID)-1, last)]


def _crossing_time(arc, target, *, exit_zone):
    """First entry or strict exit with interpolation, including stopped rows."""
    reached = arc > target if exit_zone else arc >= target
    k = reached.argmax(axis=-1)
    before = np.maximum(0, k-1)
    a = np.take_along_axis(arc, before[..., None], axis=-1)[..., 0]
    b = np.take_along_axis(arc, k[..., None], axis=-1)[..., 0]
    part = np.divide(target-a, b-a, out=np.zeros_like(a), where=b > a)
    return np.where(reached.any(axis=-1), (before+part)*_H, _TIMES[-1] if exit_zone else np.inf)


def _rear_stop_blocked(obs, followers, plant, delays):
    ego = obs.ego
    horizon = rear_horizon(followers, ego, obs.measurement_age_s)
    # Cheap reachability certificate for distant followers. For any
    # steering history, |yaw(s)| <= k*s. Integrating cos(yaw) >= 1-k²s²/2
    # bounds ego x from below, including the rollout's midpoint quadrature.
    pending = max(delays)*_H
    v = ego.speed_mps + 3.*pending
    b = plant.b_lower(ego.speed_mps, 1.)
    length = v*(pending+_H) + v*v/(2*b)
    k = tan(.7)/ego.wheelbase_m
    rear = min(0., length-k*k*length**3/6) - hypot(ego.length_m, ego.width_m)/2
    duration = pending + v/b + horizon + 7*_H

    def reachable(tr):
        speed = hypot(*tr.velocity_xy)
        age = max(obs.measurement_age_s, tr.observation_age_s)
        pad = .25 + tr.pos_sigma_m + speed*age + tr.vel_sigma_mps*(duration+age)
        final = tr.center_xy[0] + tr.velocity_xy[0]*(1.3+speed/10.)
        return final+hypot(tr.length_m+2*pad, tr.width_m+2*pad)/2 >= rear

    if not any(map(reachable, followers)):
        return False
    stop = (0., 1., obs.native_command[2])
    bank = stack_delay_banks([
        rollout_bank(obs.ego, obs.applied_command_history, (stop,), plant,
                     delay_ticks=d, rear_horizon_s=horizon) for d in delays])
    return bool(verify_rollouts(bank, obs.ego, followers, eps_hard=.25,
                                measurement_age_s=obs.measurement_age_s).rear_reason[0])


def evaluate_crossing_clearance(
    obs: ObservationV6, tracks: Sequence[TrackV6], reference_bank: _ArcBank,
    candidate_banks: _ArcBank, plant: BrakingPlantEnvelope, *,
    delay_ticks_set: Tuple[int, ...] = CARLA_DELAY_TICKS,
) -> Tuple[CrossingClearance, ...]:
    """Compare committed crossings on the supported native polyline only.

    Supply cumulative distances at 20 Hz (one row per candidate), or
    RolloutBank speed profiles. Match every plant/delay with its reference.
    """
    if isinstance(candidate_banks, RolloutBank):
        count = candidate_banks.speed.shape[1]
    elif isinstance(candidate_banks, np.ndarray):
        count = int(candidate_banks.size > 0) if candidate_banks.ndim == 1 else candidate_banks.shape[-2]
    elif candidate_banks and isinstance(candidate_banks[0], RolloutBank):
        count = sum(b.speed.shape[1] for b in candidate_banks)
    else:
        count = len(candidate_banks)
    ego, age = obs.ego, obs.measurement_age_s
    actors, followers = [], []
    for tr in tracks:
        if tr.velocity_valid and hypot(*tr.velocity_xy) >= .3:
            (followers if _follower(tr, ego, age) else actors).append(tr)
    path = obs.native_trajectory_xy or obs.route_waypoints_local
    length = 0.
    u = v = 0.
    for x, y in path:
        length += hypot(x-u, y-v)
        if not actors and length >= 1.:
            break
        u, v = x, y
    supported = len(path) >= 2 and length >= 1.
    clear = (CrossingClearance(supported=supported),)*count
    if not actors or not count:
        return clear
    if not supported:
        def closing(tr):
            x, y = tr.center_xy
            vx, vy = tr.velocity_xy
            return x*vx+y*vy < max(0., x*ego.speed_mps)

        if not any(map(closing, actors)):
            return clear
        slower = (_arcs(candidate_banks) < _arcs(reference_bank)-1e-9).any(axis=(0, 2))
        return tuple(CrossingClearance(False, "crossing_clearance/unsupported", supported=False)
                     if slow else clear[0] for slow in slower)

    px, py = zip((0., 0.), *path)
    bounds = (min(px), max(px), min(py), max(py))
    actors = [tr for tr in actors if _near_path(ego, tr, age, bounds)]
    if not actors:
        return clear
    arc = np.linspace(0., length, ceil(length/.5)+1)
    x, y, yaw, _ = sample_path_pose_and_curvature(path, arc)
    c, s = np.cos(yaw), np.sin(yaw)
    speed = ego.speed_mps
    stop = speed*(max(delay_ticks_set)*_H + BRAKE_ONSET_LAG_S) + speed**2/(2*plant.b_lower(speed, 1.))
    rear_blocked = None
    profiles = None
    reasons = [""]*count
    minimum, delta = np.full(count, CLEAR), np.full(count, -np.inf)
    for actor in actors:
        for start, end, arrival, departure in _zones(ego, actor, age, arc, x, y, c, s):
            if start > 0. and stop <= start:
                if rear_blocked is None:
                    rear_blocked = bool(followers) and _rear_stop_blocked(
                        obs, followers, plant, delay_ticks_set)
                if not rear_blocked:
                    continue
            if profiles is None:
                profiles = np.concatenate((_arcs(reference_bank), _arcs(candidate_banks)), axis=1)
            enter = _crossing_time(profiles, start, exit_zone=False)
            leave = (_crossing_time(profiles, end, exit_zone=True)
                     if end < length else np.full_like(enter, _TIMES[-1]))
            gap = np.maximum(enter-departure, arrival-leave)
            dwell = np.maximum(0., np.minimum(leave, departure+.5) - np.maximum(enter, arrival-.5))
            ref, other = gap[:, :1], gap[:, 1:]
            extra = dwell[:, 1:]-dwell[:, :1]
            np.minimum(minimum, other.min(axis=0), out=minimum)
            np.maximum(delta, extra.max(axis=0), out=delta)
            for mask, reason in (
                ((other < np.minimum(ref, 0.)-1e-9) | ((ref > 0.) & (other <= 0.)), "overlap"),
                ((ref > 0.) & (extra > 1e-9), "dwell"),
                ((leave[:, :1] < arrival) & (other < np.minimum(ref, .5)), "margin"),
            ):
                for j in np.flatnonzero(mask.any(axis=0)):
                    if not reasons[j]:
                        reasons[j] = "crossing_clearance/" + reason
    if profiles is None:
        return clear
    return tuple(CrossingClearance(not reason, reason, float(g), float(d))
                 for reason, g, d in zip(reasons, minimum, delta))


@dataclass(frozen=True)
class JointContinuation:
    admissible: bool
    reason: str
    witness_tail_id: str
    full_brake_reason: str
    sustained_partial_reason: str = ""


def _continue_pulses(obs, history, plant, commands, delay, waits, horizon, partial):
    """Splice the proposal at its scheduled tick, preserving the actual FIFO.

    The frozen rollout has no delayed voluntary switch or weak partial tail.
    Replay its 4-tick pulse and piecewise braking gains from the switch state.
    The partial pedal applies once to each plant, with no scaling of past
    commands. Extend the grid through the slowest stop plus follower reaction.
    """
    ego = obs.ego
    weak = plant.b_lower(ego.speed_mps, 1.)
    strong, low = plant.b_upper(7., 1.), plant.b_upper(0., 1.)
    # Replay the shared prefix once, ending before any unused native stop.
    fifo = tuple(history[-delay:]) if delay else ()
    missing = (min(1., max(0., ego.accel_mps2/3.)), 0., ego.steer_actual)
    prefix = (missing,)*(delay-len(fifo)) + fifo + (obs.native_command,)*int(waits.max())
    weak_v = strong_v = ego.speed_mps
    angle = ego.steer_actual
    step = 1.5*_H/.7
    states = [(weak_v, strong_v, angle)]
    for u in prefix:
        throttle, brake, steer = _triple(u)
        drive, pedal = _H*3.*throttle, _H*brake
        weak_v = max(0., weak_v+drive-weak*pedal)
        strong_v = max(0., strong_v+drive-(strong if strong_v > 6. else low)*pedal)
        angle += max(-step, min(step, steer-angle))
        states.append((weak_v, strong_v, angle))
    shared = np.asarray(states).T
    start = delay+waits
    rows = np.arange(len(commands))
    throttle, brake, steer = np.asarray([u.as_tuple() for u in commands]).T
    v = shared[:2, start]
    pulse = []
    for _ in range(4):
        gains = np.where(v[1] > 6., strong, low)
        v = np.maximum(0., v + _H*3.*throttle - np.array([weak*(_H*brake), gains*(_H*brake)]))
        pulse.append(v)

    pedal = brake if partial else np.ones_like(brake)
    stop = start+4 + np.ceil(v[0]/(weak*pedal*_H))
    ticks = np.arange(int(stop.max()) + 2 + ceil(horizon/_H))
    t = ticks*_H
    relative = ticks-start[:, None]
    elapsed = np.maximum(0., relative-4)*_H
    switch = _H*np.ceil(np.maximum(0., v[1]-6.)/(strong*pedal*_H))[:, None]
    speed = np.empty((2, len(rows), len(t)))
    speed[0] = np.maximum(0., v[0, :, None] - (weak*pedal)[:, None]*elapsed)
    speed[1] = np.maximum(0., v[1, :, None] - (strong*pedal)[:, None]*np.minimum(elapsed, switch)
                          - (low*pedal)[:, None]*np.maximum(0., elapsed-switch))
    initial = shared[2, start, None]
    reach = step*np.maximum(0., relative)
    steering = initial + np.clip(steer[:, None]-initial, -reach, reach)
    n = len(states)
    before = relative[:, :n] <= 0
    np.copyto(speed[..., :n], shared[:2, None, :], where=before)
    np.copyto(steering[:, :n], shared[2], where=before)
    for tick, velocity in enumerate(pulse, 1):
        speed[:, rows, start+tick] = velocity

    distance = (.5*_H)*(speed[..., :-1]+speed[..., 1:])
    mid = .35*(steering[:, :-1]+steering[:, 1:])
    yaw = _integrate(distance*np.tan(mid)/ego.wheelbase_m)
    angle = .5*(yaw[..., :-1]+yaw[..., 1:])
    return RolloutBank(t, _H, _integrate(distance*np.cos(angle)),
                       _integrate(distance*np.sin(angle)), yaw, speed,
                       np.broadcast_to(steering, speed.shape), np.diff(speed, axis=-1)/_H)


def _road(obs, bank, distance, eps, proposals, start):
    # Only transverse physical boundary segments use the open-loop prefix.
    if not obs.route_waypoints_local or not any(
            line.lane_class == "boundary" for line in obs.map_polylines):
        return _road_clearance(obs, bank, distance, eps, actions=proposals)
    result = np.empty(len(proposals))
    for k in np.unique(start):
        idx = np.flatnonzero(start == k)
        sub = replace(bank, **{key: getattr(bank, key)[:, idx] for key in
                              ("x", "y", "yaw", "speed", "steer", "accel")})
        result[idx] = _road_clearance(obs, sub, distance[:, idx], eps,
                                      actions=[proposals[i] for i in idx], prefix_ticks=k+4)
    return result


def _tail_reasons(obs, tracks, history, plant, proposals, delays, eps, waits, *, partial):
    horizon = rear_horizon(tracks, obs.ego, obs.measurement_age_s)
    commands = tuple(p.command for p in proposals)
    # A planned wait is a native driving prefix, separate from pedal transport.
    waiting = bool(waits.any())
    banks = []
    road = np.full(len(proposals), CLEAR)
    terminal = [""]*len(proposals)
    for d in delays:
        if partial or waiting:
            bank = _continue_pulses(obs, history, plant, commands, d, waits, horizon, partial)
        else:
            bank = rollout_bank(obs.ego, history, commands, plant, delay_ticks=d,
                                rear_horizon_s=horizon, strong_tail_commanded=False)
        banks.append(bank)
        distance = _distance(bank)
        np.minimum(road, _road(obs, bank, distance, eps, proposals, d+waits), out=road)
        causes = _terminal_reasons(obs, proposals, bank, distance, d)
        terminal = [a or b for a, b in zip(terminal, causes)]
    sweep = verify_rollouts(stack_delay_banks(banks), obs.ego, tracks, eps_hard=eps,
                            measurement_age_s=obs.measurement_age_s)
    reasons = [front or rear or ("road/boundary" if gap <= 0. else "") or cause
               for front, rear, gap, cause in zip(sweep.visible_reason, sweep.rear_reason, road, terminal)]
    # A shared bank pads every stop to the longest stop. With uncertain
    # follower speed the buffer keeps growing even when both have stopped.
    # Resolve a possible padding-only veto on this proposal's own horizon.
    if (len(proposals) > 1 and any(sweep.rear_reason)
            and any(t.vel_sigma_mps and _follower(t, obs.ego, obs.measurement_age_s) for t in tracks)):
        for j, reason in enumerate(reasons):
            if reason.startswith("rear/"):
                reasons[j], = _tail_reasons(obs, tracks, history, plant, (proposals[j],),
                                            delays, eps, waits[j:j+1], partial=partial)
    return tuple(reasons)


def verify_joint_continuations(
    obs: ObservationV6, tracks: Sequence[TrackV6], history: Sequence[CommandTuple],
    plant: BrakingPlantEnvelope, proposals: Sequence[CandidateAction], *,
    eps_hard: float = .25, delay_ticks_set: Tuple[int, ...] = CARLA_DELAY_TICKS,
    wait_delays_s: Optional[Sequence[float]] = None,
) -> Tuple[JointContinuation, ...]:
    """Batch independent proposals, requiring one common tail for all checks."""
    if not proposals:
        return ()
    waits = np.zeros(len(proposals), dtype=int)
    if wait_delays_s is not None:
        seconds = np.asarray(wait_delays_s)
        waits = np.rint(seconds/_H).astype(int)
        if (waits.shape != (len(proposals),) or (waits < 0).any()
                or not np.allclose(seconds, waits*_H)):
            raise ValueError("expected one nonnegative whole-tick wait per proposal")
    full = _tail_reasons(obs, tracks, history, plant, proposals, delay_ticks_set,
                         eps_hard, waits, partial=False)
    result = [JointContinuation(not cause, cause, "" if cause else "full_brake", cause)
              for cause in full]
    retry = [j for j, p in enumerate(proposals) if full[j] and .05 < p.command.brake < 1.]
    if retry:
        reasons = _tail_reasons(obs, tracks, history, plant, [proposals[j] for j in retry],
                                delay_ticks_set, eps_hard, waits[retry], partial=True)
        for j, cause in zip(retry, reasons):
            result[j] = JointContinuation(not cause, full[j] if cause else "",
                                          "" if cause else "sustained_partial", full[j], cause)
    return tuple(result)


def verify_joint_continuation(
    obs: ObservationV6, tracks: Sequence[TrackV6], history: Sequence[CommandTuple],
    plant: BrakingPlantEnvelope, proposal: CandidateAction, *, eps_hard: float = .25,
    delay_ticks_set: Tuple[int, ...] = CARLA_DELAY_TICKS,
) -> JointContinuation:
    """Certify one full or sustained-partial stopping tail under both plants."""
    return verify_joint_continuations(obs, tracks, history, plant, (proposal,), eps_hard=eps_hard,
                                      delay_ticks_set=delay_ticks_set)[0]
