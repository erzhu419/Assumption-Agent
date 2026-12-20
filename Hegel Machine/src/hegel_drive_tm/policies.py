"""Public sensing, delayed controllers and causal replay from physical reset."""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin, sqrt
from typing import NamedTuple, Optional

from .kinematics import Control, State, advance
from .scenarios import CAR, EGO, LIMIT, Plan, follow_dist, reference

FOLLOW_DELAY = 6
CLEAR_TICKS = 5
EMERGENCY_BRAKE = -5.

LOCK = {
    "sensor": "360 degree centre-to-centre ray against other motor boxes and "
              "static polygons, boundary blocks, sorted anonymous visible tracks",
    "track": "(x,y,heading) relative to ego centre, speed, observed length and width",
    "A": {"family": "IDM", "cruise": "reset speed", "time_gap_s": 1.25,
          "min_gap_m": 1.6, "free_a": 1.8, "comfortable_b": 2., "max_b": 3.,
          "power": 4, "perception_ticks": 0,
          "corridor": "front track with projected width overlapping ego lane",
          "tracking": "pure pursuit, rear axle, lookahead max(4 m, 0.9*v s)"},
    "actuator": "A and R use the same current public tracks and FIFO 1 tick, "
                "reference through command 20. Common saturation "
                "in jerk, speed, acceleration, curvature rate, curvature and friction",
    "R": {"brake": EMERGENCY_BRAKE, "clear_ticks": CLEAR_TICKS,
          "release": "on fifth consecutive clear tick", "perception_ticks": 0,
          "horizon_s": 1.5,
          "prediction": "linear CV tracks, ego CV on 15 straight 0.1 s legs, "
                        "intended curvature held, midpoint tangent, continuous "
                        "translated OBB SAT per leg, straight paths in one leg"},
    "yield": {"cue": "first mutually visible CV OBB threat to ego within 1.5 s",
              "delay_ticks": [4, 8], "vehicle_brake": -4.5, "ped_brake": -3.5,
              "duration": "remaining horizon, keep nominal steering within shield"},
    "follower": {"family": "delayed IDM behind ego",
                 "distance_m": "max(7.0, round(reset speed * 1.0 s, 1)), rear axle spacing",
                 "delay_ticks": FOLLOW_DELAY, "free_a": 1.6, "comfortable_b": 2.,
                 "max_b": 5., "min_gap_m": 1.5, "desired_speed": LIMIT,
                 "headway": "solve equilibrium at initial gap and reset speed",
                 "steering": "map feedforward through prefix then pure pursuit"},
    "wait": "visible in-lane obstacle ahead within 3 m bumper gap at <0.5 m/s "
            "through all ticks in [6,8]",
    "continuation": "unchanged controllers, queues and memory through 10 s",
}


class Track(NamedTuple):
    x: float
    y: float
    heading: float
    speed: float
    length: float
    width: float


@dataclass
class Replay:
    plan: Plan
    prefix: tuple
    fork: dict
    justified: bool
    log: list
    cue_tick: Optional[int]
    calls: dict


def _centre(state, body):
    return (state.x + body.offset * cos(state.theta),
            state.y + body.offset * sin(state.theta))


def _overlap(slabs, horizon):
    """Intersect the times when every one-dimensional projection overlaps."""
    lo, hi = 0., horizon
    for p, v, r in slabs:
        if (p > r and p+horizon*v > r) or (p < -r and p+horizon*v < -r):
            return False
        if abs(v) < 1e-12:
            if abs(p) > r:
                return False
        else:
            a, b = (-r-p)/v, (r-p)/v
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
            if lo > hi:
                return False
    return True


def _blocks(start, end, centre, theta, body):
    """Clip the finite sight line against a closed box in its local frame."""
    c, s = cos(theta), sin(theta)
    x, y = start[0] - centre[0], start[1] - centre[1]
    dx, dy = end[0] - start[0], end[1] - start[1]
    return _overlap(((c*x + s*y, c*dx + s*dy, body.length/2),
                     (c*y - s*x, c*dy - s*dx, body.width/2)), 1.)


def _visible(j, states, centres, bodies, ped, calls):
    # Reciprocity allows the opponent to use this same instantaneous ray.
    for k in range(1, len(states)):
        if k == j or (ped and k == 1):
            continue
        calls["geometry"] += 1
        if _blocks(centres[0], centres[j], centres[k], states[k].theta, bodies[k]):
            return False
    return True


def _observe(states, bodies, ped, calls):
    centres = tuple(_centre(x, b) for x, b in zip(states, bodies))
    tracks = {}
    c, s = cos(states[0].theta), sin(states[0].theta)
    for j in range(1, len(states)):
        if _visible(j, states, centres, bodies, ped, calls):
            x, y = centres[j][0] - centres[0][0], centres[j][1] - centres[0][1]
            tracks[j] = Track(c*x + s*y, c*y - s*x, states[j].theta - states[0].theta,
                              states[j].v, bodies[j].length, bodies[j].width)
    return tracks


def observe(states, bodies, ped=False):
    """The public interface exposes no order, identities or hidden memory."""
    return tuple(sorted(_observe(states, bodies, ped, {"geometry": 0}).values()))


def _cv_hit(x, y, vx, vy, c, s, b, horizon):
    """Four continuous SAT overlap intervals for a relative linear sweep."""
    ca, sa = abs(c), abs(s)
    lon, lat = EGO.length/2, EGO.width/2
    length, width = b.length/2, b.width/2
    return _overlap(((x, vx, lon + length*ca + width*sa),
                     (y, vy, lat + length*sa + width*ca),
                     (x*c + y*s, vx*c + vy*s, length + lon*ca + lat*sa),
                     (y*c - x*s, vy*c - vx*s, width + lat*ca + lon*sa)), horizon)


def _risk(speed, kappa, track, calls):
    c, s = cos(track.heading), sin(track.heading)
    vx, vy = track.speed*c, track.speed*s
    x, y = track.x, track.y
    if abs(speed*kappa) < 1e-10:
        calls["geometry"] += 1
        return _cv_hit(x, y, vx - speed, vy, c, s, track, 1.5)
    # Bound displacement from the tangent by integrating the turning rate.
    # Include a half-step for the midpoint tangent and both footprint radii.
    reach = EGO.radius + (track.length + track.width)/2 + 1.2*speed**2*abs(kappa)
    dx, ux = x + EGO.offset, vx - speed
    time = min(1.5, max(0., -(dx*ux + y*vy)/max(1e-15, ux*ux + vy*vy)))
    if (dx + time*ux)**2 + (y + time*vy)**2 > reach*reach:
        return False
    delta = .1*speed*kappa
    x += EGO.offset
    for i in range(15):
        ct, st = cos((i+.5)*delta), sin((i+.5)*delta)
        calls["geometry"] += 1
        if _cv_hit(ct*x + st*y - EGO.offset, ct*y - st*x,
                   ct*vx + st*vy - speed, ct*vy - st*vx,
                   c*ct + s*st, s*ct - c*st, track, .1):
            return True
        x += .1*(vx - speed*ct)
        y += .1*(vy - speed*st)
    return False


def _lead(tracks):
    best = float("inf")
    velocity = 0.
    for track in tracks:
        if track.x <= 0:
            continue
        c, s = cos(track.heading), sin(track.heading)
        lon = abs(c)*track.length + abs(s)*track.width
        lat = abs(s)*track.length + abs(c)*track.width
        if 2*abs(track.y) <= EGO.width + lat:
            gap = track.x - (EGO.length + lon)/2
            if gap < best:
                best, velocity = gap, track.speed*c
    return best, velocity


def _idm(v, desired, gap, lead_speed, a, b, headway, minimum, max_b):
    closing = v*(v - lead_speed)/(2*sqrt(a*b))
    target_gap = minimum + max(0., v*headway + closing)
    return max(-max_b, a*(1 - (v/desired)**4 - (target_gap/max(.05, gap))**2))


def _pursuit(road, state, station, calls):
    # Local station update avoids nearest-branch jumps at crossing roads.
    x, y, h, _ = road.at(station, calls=calls)
    station += (state.x-x)*cos(h) + (state.y-y)*sin(h)
    x, y, _, _ = road.at(station + max(4., .9*state.v), calls=calls)
    dx, dy = x - state.x, y - state.y
    return station, 2*(dy*cos(state.theta) - dx*sin(state.theta))/max(1., dx*dx+dy*dy)


def shield(v, previous, a, kappa):
    """Saturate the next command using its actual activation speed."""
    a = max(-6., previous.a-1.2, min(3.5, previous.a+1.2, a, 2*(LIMIT-v)))
    low, high = max(-.22, previous.kappa-.05), min(.22, previous.kappa+.05)
    peak = max(v, v+.1*a)
    bound = sqrt(64.-a*a)/max(1., peak*peak)
    if low > bound or high < -bound:
        # Steering cannot unwind fast enough. Reduce the acceleration demand.
        k_min = max(low, -high, 0.)
        room = sqrt(max(0., 64.-(peak*peak*k_min)**2))
        a = max(previous.a-1.2, min(previous.a+1.2, max(-room, min(room, a))))
        peak = max(v, v+.1*a)
        bound = sqrt(64.-a*a)/max(1., peak*peak)
    return Control(a, max(low, -bound, min(high, bound, kappa)))


def _follow(leader_speed, speed, spacing, cruise):
    # Station spacing is axle to axle. IDM uses the free bumper gap.
    offset = EGO.offset - EGO.length/2 - CAR.offset - CAR.length/2
    headway = ((follow_dist(cruise) + offset)*sqrt(1.-(cruise/LIMIT)**4) - 1.5)/cruise
    return _idm(speed, LIMIT, spacing + offset, leader_speed, 1.6, 2., headway, 1.5, 5.)


def _public_fork(v, tracks):
    return {"ego_speed": v, "tracks": [
        [p.x, p.y, p.speed*cos(p.heading) - v, p.speed*sin(p.heading)] for p in tracks]}


def replay(block, eta, policy, regime):
    """Reconstruct from reset. The queue at takeover already contains tick 20."""
    if policy not in ("A", "R") or regime not in ("B0_commit", "B1_0.4", "B1_0.8"):
        raise ValueError("unlocked policy or opponent")
    delay = {"B0_commit": None, "B1_0.4": 4, "B1_0.8": 8}[regime]
    calls = {"geometry": 0, "dynamics": 0}
    plan = reference(block, eta, calls=calls)
    f = plan.follower
    states = [State(*row) for row in plan.reset.tolist()]
    controls = plan.commands.tolist()
    queue = Control(*controls[0][0])
    prior = [Control(0., 0.) for _ in states]
    past_follow, prefix, log = [], [], []
    cue, last_hazard = None, -100
    station = block.s0 + 2*block.speed
    spacing0 = follow_dist(block.speed)
    follower_station = station - spacing0
    justified = True
    for tick in range(100):
        ego = states[0]
        rays = _observe(states, plan.bodies, plan.ped, calls)
        tracks = tuple(sorted(rays.values()))
        if tick <= 20:
            prefix.append((tuple(states), tracks, queue))
        if tick == 20:
            fork = _public_fork(ego.v, tracks)
        gap, lead_speed = _lead(tracks)
        if 60 <= tick <= 80:
            justified &= gap <= 3. and abs(lead_speed) < .5
        target = _idm(ego.v, block.speed, gap, lead_speed, 1.8, 2., 1.25, 1.6, 3.)
        executed = [Control(*c[tick]) for c in controls]
        executed[0] = queue
        activation = advance(advance(ego, queue, .05), queue, .05)
        calls["dynamics"] += 2
        if tick < 20:
            queue = Control(*controls[0][tick+1])
        else:
            station, k = _pursuit(block.road, ego, station, calls)
            accel = target
            if policy == "R":
                intended = shield(activation.v, executed[0], accel, k)
                if any(_risk(ego.v, intended.kappa, p, calls) for p in tracks):
                    last_hazard = tick
                if tick - last_hazard < CLEAR_TICKS:
                    accel = EMERGENCY_BRAKE
            queue = shield(activation.v, executed[0], accel, k)
        if cue is None and 1 in rays and _risk(ego.v, 0., rays[1], calls):
            cue = tick
        if delay is not None and cue is not None and tick >= cue + delay:
            executed[1] = (Control(-3.5, 0.) if plan.ped else
                           shield(states[1].v, prior[1], -4.5, executed[1].kappa))
        if f >= 0:
            follower = states[f]
            # Until takeover, both trajectories are in cruise equilibrium.
            if tick >= 20:
                follower_station, steer = _pursuit(block.road, follower, follower_station, calls)
            spacing = station - follower_station if tick >= 20 else spacing0
            request = (_follow(ego.v, follower.v, spacing, block.speed)
                       if f in rays else 0.)
            past_follow.append(request)
            if tick >= 20:
                executed[f] = shield(follower.v, prior[f], past_follow[tick - FOLLOW_DELAY], steer)
        log.append(((ego, tracks), executed[0], (queue, target, last_hazard)))
        for i, command in enumerate(executed):
            plan.commands[i, tick] = (command.a, command.kappa)
            if i == 0:
                states[i] = activation
            elif i != plan.static:
                states[i] = advance(advance(states[i], command, .05), command, .05)
                calls["dynamics"] += 2
        prior = executed
    return Replay(plan, tuple(prefix), fork, justified, log, cue, calls)
