"""Continuous verification of piecewise linearly interpolated CARLA box poses.

The public distance is Euclidean outside and signed SAT penetration inside.
The batch filter can certify separation using just the largest SAT gap, a
lower bound on Euclidean separation. Only ambiguous intervals need refinement.
"""

from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, sin
from typing import Tuple

import numpy as np


# A finite sentinel for no interacting hypothesis, including in JSON.
CLEAR = 1e6


@dataclass(frozen=True)
class OBB:
    center_xy: Tuple[float, float]
    yaw_rad: float
    length_m: float
    width_m: float

    def __post_init__(self):
        if (len(self.center_xy) != 2 or self.length_m <= 0 or self.width_m <= 0
                or not all(map(isfinite, (*self.center_xy, self.yaw_rad,
                                         self.length_m, self.width_m)))):
            raise ValueError("invalid oriented box")


def _box(b):
    if isinstance(b, OBB):
        return b
    if hasattr(b, "center_xy"):
        return OBB(b.center_xy, b.yaw_rad, b.length_m, b.width_m)
    x, y, yaw, length, width = b
    return OBB((x, y), yaw, length, width)


def _radius(b):
    return 0.5 * hypot(b.length_m, b.width_m)


def _vertex_distance(x, y, c, s, a, b):
    # Corners of B expressed in A's two-axis frame.
    ax, ay = a.length_m / 2, a.width_m / 2
    best = float("inf")
    for i in (-b.length_m / 2, b.length_m / 2):
        for j in (-b.width_m / 2, b.width_m / 2):
            dx = max(0.0, abs(x + c*i - s*j) - ax)
            dy = max(0.0, abs(y + s*i + c*j) - ay)
            best = min(best, dx*dx + dy*dy)
    return best


def obb_signed_distance(box_a, box_b) -> float:
    """Accept OBB, TrackV6 or (x, y, yaw, length, width) in metres/radians."""
    a, b = _box(box_a), _box(box_b)
    dx, dy = b.center_xy[0] - a.center_xy[0], b.center_xy[1] - a.center_xy[1]
    ca, sa, cb, sb = cos(a.yaw_rad), sin(a.yaw_rad), cos(b.yaw_rad), sin(b.yaw_rad)
    x, y = dx*ca + dy*sa, dy*ca - dx*sa
    u, v = dx*cb + dy*sb, dy*cb - dx*sb
    c, s = cos(b.yaw_rad - a.yaw_rad), sin(b.yaw_rad - a.yaw_rad)
    ac, ass = abs(c), abs(s)
    gap = max(abs(x) - (a.length_m + ac*b.length_m + ass*b.width_m)/2,
              abs(y) - (a.width_m + ass*b.length_m + ac*b.width_m)/2,
              abs(u) - (b.length_m + ac*a.length_m + ass*a.width_m)/2,
              abs(v) - (b.width_m + ass*a.length_m + ac*a.width_m)/2)
    if gap <= 1e-12:
        return min(0.0, gap)
    # A closest pair of disjoint polygons contains at least one vertex.
    return min(_vertex_distance(x, y, c, s, a, b),
               _vertex_distance(-u, -v, c, -s, b, a)) ** 0.5


def _middle(a, b):
    return OBB(((a.center_xy[0] + b.center_xy[0])/2,
                (a.center_xy[1] + b.center_xy[1])/2),
               (a.yaw_rad + b.yaw_rad)/2, a.length_m, a.width_m)


def _refine(a, aa, b, bb, g0, g1, m0, m1, bound, depth):
    low = min(g0, g1)
    if low <= 0:
        return low
    if low > bound/2 or depth == 0:
        # An unresolved leaf is unsafe, even with two positive endpoints.
        return low - bound/2
    am, bm, mm = _middle(a, aa), _middle(b, bb), (m0 + m1)/2
    gm = obb_signed_distance(am, bm) - mm
    if gm <= 0:
        return gm
    left = _refine(a, am, b, bm, g0, gm, m0, mm, bound/2, depth-1)
    if left <= 0:
        return left
    return min(left, _refine(am, aa, bm, bb, gm, g1, mm, m1, bound/2, depth-1))


def swept_obb_clearance(a0, a1, b0, b1, *, eps_hard=0.0, max_depth=8) -> float:
    """Certify one interval. Supply continuous (unwrapped) endpoint headings."""
    a, aa, b, bb = map(_box, (a0, a1, b0, b1))
    if (type(max_depth) is not int or not 0 <= max_depth <= 16
            or not isfinite(eps_hard) or eps_hard < 0
            or any((p.length_m, p.width_m) != (q.length_m, q.width_m)
                   for p, q in ((a, aa), (b, bb)))):
        raise ValueError("invalid swept interval")
    # L*h is relative translation plus each body's maximum vertex travel
    # due to rotation. The closest sample is at most half an interval away.
    bound = (hypot(*(aa.center_xy[i] - a.center_xy[i] - bb.center_xy[i]
                     + b.center_xy[i] for i in (0, 1)))
             + _radius(a)*abs(aa.yaw_rad-a.yaw_rad) + _radius(b)*abs(bb.yaw_rad-b.yaw_rad))
    return _refine(a, aa, b, bb, obb_signed_distance(a, b)-eps_hard,
                   obb_signed_distance(aa, bb)-eps_hard, eps_hard, eps_hard,
                   bound, max_depth)


@dataclass(frozen=True)
class MotionHypothesis:
    name: str
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    margin: np.ndarray


def _wholly_aft(track, ego=None, measurement_age_s=0.0):
    """The actor's entire uncertain footprint lies behind the rear bumper."""
    h_par = (track.length_m * abs(cos(track.yaw_rad))
             + track.width_m * abs(sin(track.yaw_rad))) / 2
    age = max(track.observation_age_s, measurement_age_s)
    eps_aft = track.pos_sigma_m + (hypot(*track.velocity_xy) * age if track.velocity_valid else 0.)
    ego_length = 4.8 if ego is None else ego.length_m
    return track.center_xy[0] + h_par + eps_aft <= -ego_length / 2


def _follower(track, ego=None, measurement_age_s=0.0):
    return (_wholly_aft(track, ego, measurement_age_s)
            and abs(track.center_xy[1]) < 1.5 + track.width_m / 2
            and track.classification in ("vehicle", "cyclist")
            and track.velocity_valid and track.velocity_xy[0] > 0.3
            and abs(track.velocity_xy[1]) < 0.5 * track.velocity_xy[0])


def rear_horizon(tracks, ego=None, measurement_age_s=0.0):
    return max([1.3] + [1.3 + hypot(*t.velocity_xy)/5.0 for t in tracks
                        if _follower(t, ego, measurement_age_s)])


def motion_hypotheses(track, times, *, measurement_age_s=0.0, ego=None):
    """Project visible tracks from capture, including age and velocity uncertainty.

    An aligned follower coasts for 1.3 s then brakes at 5 m/s². Extrapolating
    that same vehicle at constant speed forever would veto every eventual stop.
    """
    t = np.asarray(times, dtype=float)
    age = max(track.observation_age_s, measurement_age_s)
    x, y = track.center_xy
    yaw = np.full_like(t, track.yaw_rad)
    margin = track.pos_sigma_m + track.vel_sigma_mps*(age + t)
    if not track.velocity_valid:
        speed = max(1.5, hypot(*(track.velocity_xy or (0., 0.))))
        return (MotionHypothesis("unknown_velocity", x + 0*t, y + 0*t, yaw,
                                 margin + speed*(age+t)),)
    vx, vy = track.velocity_xy
    speed = hypot(vx, vy)
    # Cover any unobserved displacement since capture in either direction.
    margin += speed*age
    if _follower(track, ego, measurement_age_s):
        delay = np.clip(t-1.3, 0.0, speed/5.0)
        scale = np.minimum(t, 1.3) + delay*(1.0 - 2.5*delay/speed)
        return (MotionHypothesis("rear_follower", x+vx*scale, y+vy*scale, yaw, margin),)
    result = []
    if speed <= 0.3:
        result.append(MotionHypothesis("stationary", x + 0*t, y + 0*t, yaw, margin))
        if speed == 0:
            return tuple(result)
    xx, yy = x + vx*t, y + vy*t
    result.append(MotionHypothesis("constant_velocity", xx, yy, yaw, margin))
    if track.classification == "pedestrian":
        # Both signs of a 20-degree heading perturbation fit in this disc.
        result.append(MotionHypothesis("crossing_pedestrian", xx, yy, yaw,
                                       margin + (0.35*speed + 0.15)*t))
    elif track.classification in ("vehicle", "cyclist", "unknown") and speed > 0.3:
        if not (vx < -0.3 and abs(y) > 2.2):
            dt = np.minimum(t, speed/6.0)
            scale = dt*(1.0 - 3.0*dt/speed)
            result.append(MotionHypothesis("braking_lead", x+vx*scale, y+vy*scale, yaw, margin))
        # Latent intent belongs to the occlusion model. Only extrapolate
        # observed encroachment, counting the measured lateral speed once.
        inward = -1.0 if y > 0.0 else (1.0 if y < 0.0 else 0.0)
        v_in = inward * vy
        sin_in = inward * sin(track.yaw_rad)
        if (x + track.length_m / 2.0 > -1.0 and abs(y) > 0.5
                and vx > 1.0 and abs(vy) < 0.7 * vx
                and (v_in > 0.35 or sin_in > 0.14)):
            rate = min(1.5, max(0.5, v_in + 0.35))
            shift = inward * np.minimum(min(abs(y), 2.5), rate * t)
            angle = inward * atan2(rate, max(0.5, speed)) * np.minimum(t, 1.0)
            result.append(MotionHypothesis("lateral_cut_in", xx, y+shift, yaw+angle, margin))
    return tuple(result)


def comfort_buffer(speed):
    """A standstill allowance, plus speed headway above the launch range."""
    return 2.25 + 0.3*np.maximum(0.0, speed - 1.25)


@dataclass(frozen=True)
class SweepResult:
    visible: np.ndarray
    rear: np.ndarray
    impact_speed: np.ndarray
    initial_clearance: np.ndarray
    peak_deficit: np.ndarray
    final_deficit: np.ndarray
    visible_reason: Tuple[str, ...]
    rear_reason: Tuple[str, ...]
    rear_lateral_conflict: np.ndarray


def _nearby(track, bounds, duration, age):
    """Expanded swept AABB of the whole arc against all track hypotheses."""
    x, y = track.center_xy
    vx, vy = track.velocity_xy or (0.0, 0.0)
    speed = hypot(vx, vy)
    age = max(age, track.observation_age_s)
    padding = _radius(track) + track.pos_sigma_m + track.vel_sigma_mps*(duration+age)
    if not track.velocity_valid:
        padding += max(1.5, speed)*(duration+age)
    else:
        padding += speed*age
        if track.classification == "pedestrian":
            padding += (0.35*speed + 0.15)*duration
        elif speed > 0.3:
            padding += min(3.5, 1.5*duration)
    left, right, bottom, top = bounds
    return not (max(x, x+vx*duration) < left-padding
                or min(x, x+vx*duration) > right+padding
                or max(y, y+vy*duration) < bottom-padding
                or min(y, y+vy*duration) > top+padding)


def _gaps(bank, ego, track, motion, c, s, rotation, eps):
    dx, dy = motion.x-bank.x, motion.y-bank.y
    ct, st = np.cos(motion.yaw), np.sin(motion.yaw)
    ac, ass = np.abs(c*ct+s*st), np.abs(s*ct-c*st)
    a, b = ego.length_m/2, ego.width_m/2
    p, q = track.length_m/2, track.width_m/2
    g = np.abs(dx*c + dy*s) - (a + p*ac + q*ass)
    lat_gap = np.abs(dy*c - dx*s) - (b + q*ac + p*ass)
    np.maximum(g, lat_gap, out=g)
    np.maximum(g, np.abs(dx*ct + dy*st) - (p + a*ac + b*ass), out=g)
    np.maximum(g, np.abs(dy*ct - dx*st) - (q + b*ac + a*ass), out=g)
    margin = motion.margin + eps
    g -= margin
    lat_gap -= margin
    bound = (np.hypot(np.diff(dx), np.diff(dy)) + rotation
             + _radius(track)*np.abs(np.diff(motion.yaw)) + np.abs(np.diff(margin)))
    samples = np.minimum(g[..., :-1], g[..., 1:])
    lower = samples - 0.5*bound
    # Already colliding rows require no separation proof. Preserve signed
    # penetration for mitigation and find the earliest possible impact.
    ambiguous = (lower <= 0) & (samples > 0)
    if np.any(ambiguous):
        # With fixed headings, a common separating axis at both endpoints
        # certifies the entire affine interval. This handles parallel traffic
        # with a tiny constant side gap without deep recursive subdivision.
        if not np.any(rotation) and not np.any(np.diff(motion.yaw)):
            for projection, extent in ((dx*c+dy*s, a+p*ac+q*ass),
                                       (dy*c-dx*s, b+q*ac+p*ass)):
                for sign in (-1, 1):
                    side = sign*projection - extent - margin
                    certificate = np.minimum(side[..., :-1], side[..., 1:])
                    np.maximum(lower, certificate, out=lower)
            ambiguous &= lower <= 0
        ambiguous &= np.minimum.accumulate(g[..., :-1], axis=-1) > 0
        for i, j, k in zip(*np.nonzero(ambiguous)):
            def ego_box(r):
                return OBB((bank.x[i, j, r], bank.y[i, j, r]), bank.yaw[i, j, r],
                           ego.length_m, ego.width_m)

            def actor_box(r):
                return OBB((motion.x[r], motion.y[r]), motion.yaw[r],
                           track.length_m, track.width_m)

            lower[i, j, k] = _refine(
                ego_box(k), ego_box(k+1), actor_box(k), actor_box(k+1),
                g[i, j, k], g[i, j, k+1], margin[k], margin[k+1], bound[i, j, k], 8)
    return g, lower, samples, lat_gap


def verify_rollouts(bank, ego, tracks, *, eps_hard=0.05, measurement_age_s=0.0):
    """Conjoin all hypotheses across weak and strong braking, including sides."""
    if eps_hard < 0 or not isfinite(eps_hard):
        raise ValueError("invalid hard buffer")
    n = bank.x.shape[1]
    front, rear = np.full(n, CLEAR), np.full(n, CLEAR)
    rear_lateral_conflict = np.zeros(n, dtype=bool)
    lateral_excursion = None
    impact, peak, final = np.zeros(n), np.zeros(n), np.zeros(n)
    initial = np.full(n, CLEAR)
    front_reason, rear_reason = [""]*n, [""]*n
    c, s = np.cos(bank.yaw), np.sin(bank.yaw)
    rotation = _radius(ego)*np.abs(np.diff(bank.yaw))
    buffers = comfort_buffer(bank.speed)
    interval_buffers = np.maximum(buffers[..., 1:], buffers[..., :-1])
    # Extra stationary tail after complete stop exists for rear-follower
    # reaction. Front/crossing actors are checked through each candidate's own
    # complete stop (with at least 1.0 s lookahead for standstill launches).
    front_active = ((bank.speed[..., :-1] > 0.0) | (bank.speed[..., 1:] > 0.0)
                    | (bank.t[1:] <= 1.0 + 1e-9))
    front_pts = (bank.speed > 0.0) | (bank.t <= 1.0 + 1e-9)
    front_last = front_pts.shape[-1] - 1 - np.argmax(front_pts[..., ::-1], axis=-1)
    padding = _radius(ego) + eps_hard + buffers.max()
    bounds = (bank.x.min()-padding, bank.x.max()+padding,
              bank.y.min()-padding, bank.y.max()+padding)
    for index, track in enumerate(tracks):
        if not _nearby(track, bounds, bank.t[-1], measurement_age_s):
            continue
        # Only aligned followers qualify for the non-braking rear exemption.
        # A turn can sweep a rear corner into any other nearby actor.
        follower = _follower(track, ego, measurement_age_s)
        minima, reasons = (rear, rear_reason) if follower else (front, front_reason)
        for motion in motion_hypotheses(track, bank.t, measurement_age_s=measurement_age_s, ego=ego):
            g, lower, samples, lat_gap = _gaps(bank, ego, track, motion, c, s, rotation, eps_hard)
            eval_lower = lower if follower else np.where(front_active, lower, CLEAR)
            worst = eval_lower.min(axis=(0, 2))
            if follower and np.any(worst <= 0):
                # Test each plant and delay through the end of its own
                # conflicting interval, including a turn that straightens out.
                if lateral_excursion is None:
                    lateral_excursion = np.logical_or.accumulate(
                        np.abs(bank.y) > 0.35, axis=-1)[..., 1:]
                rear_lateral_conflict |= np.any((lower <= 0) & lateral_excursion, axis=(0, 2))
            hit = np.flatnonzero((worst <= 0) & (worst < minima))
            if hit.size:
                who = track.track_id if track.track_id is not None else str(index)
                for j in hit:
                    reasons[j] = ("rear" if follower else "visible") + "/" + who + "/" + motion.name
            np.minimum(minima, worst, out=minima)
            if not follower:
                # Each steering candidate sweeps its own corridor. Use the
                # same tracks and sampled gaps for all three headway metrics.
                headway = np.where(front_pts, lat_gap, CLEAR).min(axis=(0, 2)) < 0.45
                np.minimum(initial, g[0, 0, 0], out=initial, where=headway)
                deficit = np.where(front_active, interval_buffers - samples, 0.0)
                np.maximum(peak, deficit.max(axis=(0, 2)), out=peak, where=headway)
                g_end = np.take_along_axis(g, front_last[..., None], axis=-1)[..., 0]
                b_end = np.take_along_axis(buffers, front_last[..., None], axis=-1)[..., 0]
                np.maximum(final, (b_end - g_end).max(axis=0), out=final, where=headway)
                if np.any(worst <= 0):
                    speeds = np.maximum(bank.speed[..., :-1], bank.speed[..., 1:])
                    np.maximum(impact, np.where(eval_lower <= 0, speeds, 0.0).max(axis=(0, 2)),
                               out=impact)
    return SweepResult(front, rear, impact, initial, peak, final,
                       tuple(front_reason), tuple(rear_reason), rear_lateral_conflict)
