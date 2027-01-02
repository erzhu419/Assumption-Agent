"""Full-horizon brake and hold verification in CARLA (forward, right) metres."""

from dataclasses import dataclass, replace
import math
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PoststopSafetyV7:
    """The summary identifies the plant and actor at the global minimum gap.

    First conflict and minimum stopped gap are extrema across all four trials.
    Individual trials remain available to distinguish early and late stops.
    """

    safe: bool
    first_overlap_time_s: Optional[float]
    worst_overlap_time_s: Optional[float]
    min_obb_gap_m: float
    min_poststop_obb_gap_m: Optional[float]
    ego_stop_time_s: Optional[float]
    worst_actor_id: Optional[str]
    plant: str
    delay_ticks: int
    per_delay_plant: Tuple["PoststopSafetyV7", ...] = ()


def sat_gaps(x, y, yaw, t, obstacles):
    """Signed SAT separation of a 4.8 x 2 m ego and constant-velocity actors.

    The final axis indexes the supplied boxes. All preceding axes broadcast
    over the supplied poses and times, e.g. [maneuver, plant, time].
    """
    if not len(obstacles):
        return np.empty(np.broadcast(x, y, yaw, t).shape + (0,))
    ox, oy, vx, vy, angle, length, width = np.asarray([
        (*o.center_xy, *o.velocity_xy, o.yaw_rad, o.length_m, o.width_m)
        for o in obstacles
    ], dtype=float).T
    time = np.asarray(t)[..., None]
    return sat_separation(np.asarray(x)[..., None], np.asarray(y)[..., None],
                          np.asarray(yaw)[..., None], ox + vx*time, oy + vy*time,
                          angle, length, width)


def sat_separation(x, y, yaw, ox, oy, angle, length, width):
    """Signed four-axis gap between ego and an actor at broadcastable poses."""
    dx, dy = np.subtract(ox, x), np.subtract(oy, y)
    c, s = np.cos(yaw), np.sin(yaw)
    ca, sa = np.cos(angle), np.sin(angle)
    # Each projected radius is a sum of half-extents weighted by the
    # absolute direction cosines between actor and ego.
    ac = np.abs(c * ca + s * sa)
    asi = np.abs(s * ca - c * sa)
    a, b = length * .5, width * .5
    gap = np.asarray(np.abs(dx*c + dy*s) - (2.4 + a*ac + b*asi))
    np.maximum(gap, np.abs(dy*c - dx*s) - (1. + b*ac + a*asi), out=gap)
    np.maximum(gap, np.abs(dx*ca + dy*sa) - (a + 2.4*ac + asi), out=gap)
    np.maximum(gap, np.abs(dy*ca - dx*sa) - (b + ac + 2.4*asi), out=gap)
    return gap


_BRAKE = np.array([4.5, 8., 4.5, 8.])
_DELAY_S = np.array([0., 0., .05, .05])  # One control tick is always 50 ms.


def _stop_times(speed):
    return _DELAY_S + speed / _BRAKE if speed else np.zeros(4)


def brake_distances(speed_mps, t):
    """Arc length from brake request to each elapsed time, shape [4, time]."""
    delay, brake = _DELAY_S[:, None], _BRAKE[:, None]
    braking = np.minimum(np.maximum(t - delay, 0.), speed_mps / brake)
    # Capping only the braking time retains the stopped pose through H.
    return speed_mps * np.minimum(t, delay) + braking * (speed_mps - .5 * brake * braking)


def _poses(path, distance):
    """Follow path arc length, extrapolating the final tangent if needed."""
    points = np.vstack(((0., 0.), path))
    edges = np.diff(points, axis=0)
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    keep = lengths > 1e-8
    if not keep.any():
        # A stalled native prediction cannot stop a moving car instantly.
        return distance, np.zeros_like(distance), np.zeros_like(distance)
    points = points[np.r_[True, keep]]
    edges, lengths = edges[keep], lengths[keep]
    arc = np.r_[0., lengths.cumsum()]
    excess = np.maximum(distance - arc[-1], 0.)
    x = np.interp(distance, arc, points[:, 0]) + excess * (edges[-1, 0] / lengths[-1])
    y = np.interp(distance, arc, points[:, 1]) + excess * (edges[-1, 1] / lengths[-1])
    headings = np.unwrap(np.r_[0., np.arctan2(edges[:, 1], edges[:, 0])])
    yaw = np.interp(distance, np.r_[0., arc[1:] - .5 * lengths], headings)
    return x, y, yaw


def braking_rollouts(trajectory_xy, speed_mps, *, dt=.05, horizon_s=5.):
    """Return times, x, y, yaw and a stopped mask for the four brake trials.

    Rows are weak and strong with zero delay, then weak and strong with one
    tick of coasting. The path is spatial and may omit the ego origin.
    """
    path = np.asarray(trajectory_xy, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 2 or not np.isfinite(path).all()
            or not math.isfinite(speed_mps) or speed_mps < 0.
            or dt not in (.05, .1) or not 4. <= horizon_s <= 6.):
        raise ValueError("expected a finite XY path, nonnegative speed and a 4–6 s forecast")
    t = np.arange(math.ceil(horizon_s / dt) + 1) * dt
    t[-1] = horizon_s
    distance = brake_distances(speed_mps, t)
    stopped = t >= _stop_times(speed_mps)[:, None]
    return (t, *_poses(path, distance), stopped)


def verify_trajectory_poststop_safety(trajectory_xy, speed_mps, obstacles, *,
                                      dt=.05, horizon_s=5., margin=.25):
    """Require a complete safe stop in every trial, including the hold to H."""
    if not math.isfinite(margin) or margin < 0.:
        raise ValueError("expected a nonnegative clearance margin")
    actors = tuple(o for o in obstacles if o.classification not in ("traffic_sign", "traffic_light"))
    t, x, y, yaw, stopped = braking_rollouts(trajectory_xy, speed_mps, dt=dt, horizon_s=horizon_s)
    gaps = sat_gaps(x, y, yaw, t, actors)
    reports = []
    for i, stop in enumerate(_stop_times(speed_mps)):
        stop_time = float(stop) if stopped[i, -1] else None
        first = worst = actor = post = None
        minimum = math.inf
        if actors:
            trial = gaps[i]
            k, j = divmod(int(trial.argmin()), len(actors))
            minimum, worst, actor = float(trial[k, j]), float(t[k]), actors[j].track_id
            if minimum < margin:
                first = float(t[(trial < margin).argmax() // len(actors)])
            if stop_time is not None:
                post = float(trial[stopped[i].argmax():].min())
        reports.append(PoststopSafetyV7(
            stop_time is not None and minimum >= margin, first, worst, minimum,
            post, stop_time, actor, ("weak", "strong")[i % 2], i // 2))
    worst_trial = min(reports, key=lambda r: r.min_obb_gap_m)
    return replace(
        worst_trial, safe=all(r.safe for r in reports),
        first_overlap_time_s=min((r.first_overlap_time_s for r in reports
                                  if r.first_overlap_time_s is not None), default=None),
        min_poststop_obb_gap_m=min((r.min_poststop_obb_gap_m for r in reports
                                   if r.min_poststop_obb_gap_m is not None), default=None),
        per_delay_plant=tuple(reports))
