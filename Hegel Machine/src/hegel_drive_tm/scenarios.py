"""Fixed upstream behaviour family, public reset and branch evaluation."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely

from .kinematics import Body

EGO = Body(5.176, 2.297, 1.461)
CAR = Body(4.4, 1.8, 1.2)
WALKER = Body(.6, .6)
LIMIT = 16.
REGIMES = ("B0_commit", "B1_0.4", "B1_0.8")
MERGE = ("gap", "speed", "t_merge", "T_lc", "a")
NAMES = (MERGE,
         ("start_offset", "cruise", "t_step", "a_walk"),
         ("start_offset", "speed", "a"), MERGE)
TICKS = np.arange(101) * .1


def bounds(stratum, speed, width):
    if stratum in (0, 3):
        return ((-18., 32.), (max(3.5, speed - 4.), min(12., speed + 3.)),
                (1.4, 4.2), (2.2, 4.2), (-.6, .6))
    if stratum == 1:
        return ((width + .4, width + 5.5), (1., 4.), (.5, 4.5), (1.5, 4.))
    if stratum == 2:
        return ((6.5, 24.), (2., 7.5), (-.5, .5))
    raise ValueError("unknown stratum")


def operating_points(block):
    """Fixed order of separated encounters to screen before allocating a block."""
    if block.stratum == 1:
        yield (block.width + 3., 1.5, 4.2, 2.)
    elif block.stratum == 2:
        yield (21., 2.5, 0.)
    else:
        # Keep at least 8 m of longitudinal separation at ten seconds
        # on a straight. A trailing vehicle can also merge behind the follower.
        for gap, slower in ((12., 0.), (16., .75), (20., 1.), (-16., .5),
                            (-18., 1.), (-18., 2.), (-18., 3.)):
            if block.speed - slower >= block.box[1][0]:
                for onset in (3.5, 2., 4.2):
                    yield (gap, block.speed - slower, onset, 4., 0.)


def nominal(block):
    """Frozen before search. Synthetic roads use the first operating point."""
    return list(block.operating_point or next(operating_points(block)))


def follow_dist(speed):
    """One second of rear-axle spacing, with a seven metre floor."""
    return max(7., round(speed, 1))


def pose(road, station, offset=0., speed=0., angle=0., calls=None):
    x, y, h, _ = road.at(station, calls=calls)
    return (x - offset * math.sin(h), y + offset * math.cos(h), h + angle, speed)


def cross_station(block):
    return block.s0 + 4 * block.speed


def tracking(road, station, velocity, accel=0., lateral=None, calls=None):
    """Sample a quintic normal displacement on the mapped Frenet frame."""
    if lateral is None and accel == 0.:
        heading = road.interpolate(station + velocity * TICKS, 2, calls=calls)
        return np.diff(heading) / (.1 * velocity)
    width, start, duration = lateral or (0., 0., 1.)
    speeds = np.maximum(0., velocity + accel * TICKS)
    u = np.clip((TICKS - start) / duration, 0., 1.)
    offset = width * (1 - u**3 * (10 + u * (-15 + 6*u)))
    rate = -30 * width * (u * (1 - u)) ** 2 / duration
    angle = np.arcsin(np.clip(rate / np.maximum(speeds, 1e-9), -1., 1.))
    # v^2 = ((1 - k*d) ds/dt)^2 + (dd/dt)^2. Re-evaluate the
    # mapped curvature at the corrected stations before sampling yaw.
    along = speeds * np.cos(angle)
    s = station + (velocity + .5 * accel * TICKS) * TICKS
    for _ in range(2):
        k = road.interpolate(s, 3, calls=calls)
        ds = along / np.maximum(.1, 1. - k*offset)
        s[1:] = station + np.cumsum(.05 * (ds[:-1] + ds[1:]))
    heading = road.interpolate(s, 2, calls=calls) + angle
    distance = .05 * (speeds[:-1] + speeds[1:])
    return np.divide(np.diff(heading), distance, out=np.zeros_like(distance), where=distance > 0.)


def opponent(block, eta, calls=None):
    road, side, kind = block.road, block.side, block.stratum
    gap, speed = eta[:2]
    commands = np.zeros((100, 2))
    if kind in (0, 3):
        onset = max(2., eta[2]) if kind == 3 else eta[2]
        lateral = (side * block.width, onset, eta[3])
        start = block.s0 + gap
        initial = pose(road, start, lateral[0], speed, calls=calls)
        commands[:, 0] = eta[-1]
        commands[:, 1] = tracking(road, start, speed, eta[-1], lateral, calls=calls)
    else:
        initial = pose(road, cross_station(block), side * gap,
                       0. if kind == 1 else speed, -side * math.pi / 2, calls=calls)
        if kind == 1:
            onset = math.ceil(10 * eta[2] - 1e-10) * .1
            commands[:, 0] = np.diff(np.clip((TICKS - onset) * eta[3], 0., speed)) * 10
        else:
            commands[:, 0] = eta[2]
    return initial, commands


@dataclass
class Plan:
    reset: np.ndarray                 # actor x (x, y, heading, speed)
    commands: np.ndarray              # actor x controller tick x (a, curvature)
    bodies: tuple
    static: int = -1
    follower: int = -1
    ped: bool = False


def reference(block, eta, calls=None):
    """The committed driver has no access to A, R or a requested event."""
    if len(eta) != len(block.box) or not all(
            lo <= x <= hi for x, (lo, hi) in zip(eta, block.box)):
        raise ValueError("outside locked behavior box")
    speed, s, road = block.speed, block.s0, block.road
    other, requests = opponent(block, eta, calls=calls)
    ego = np.zeros_like(requests)
    ego[:, 1] = tracking(road, s, speed, calls=calls)
    reset = [pose(road, s, speed=speed, calls=calls), other]
    ped = block.stratum == 1
    bodies = [EGO, WALKER if ped else CAR]
    commands = [ego, requests]
    static = follower = -1
    if block.stratum in (1, 2):
        static = len(reset)
        edge = .8 if ped else 1.45
        x, y, h, _ = pose(road, cross_station(block), block.side * (block.box[0][1] + 1.7) / 2,
                          calls=calls)
        reset.append((x - (edge + 1.75) * math.cos(h),
                      y - (edge + 1.75) * math.sin(h), h, 0.))
        bodies.append(Body(3.5, block.box[0][1] - 1.7))
        commands.append(np.zeros_like(ego))
    if block.follower:
        follower = len(reset)
        reset.append(pose(road, s - follow_dist(speed), speed=speed, calls=calls))
        bodies.append(CAR)
        follow = np.zeros_like(ego)
        # Delayed IDM starts in exact equilibrium behind the reference.
        follow[:, 1] = tracking(road, s - follow_dist(speed), speed, calls=calls)
        commands.append(follow)
    return Plan(np.asarray(reset), np.array(commands), tuple(bodies), static, follower, ped)


def lawful(block, calls=None):
    """Crossing actor only. Extend the surveyed street through the full runout."""
    x, y, h, _ = pose(block.road, cross_station(block), calls=calls)
    a, b = math.cos(h), math.sin(h)
    w, length = (.75, 40.) if block.stratum == 1 else (1.5, 100.)
    return shapely.Polygon([(x + a*u - b*v, y + b*u + a*v)
                            for u, v in ((-w, -length), (w, -length), (w, length), (-w, length))])


def evaluate(block, eta):
    from .downstream import evaluate as evaluate_branches
    return evaluate_branches(block, eta)

