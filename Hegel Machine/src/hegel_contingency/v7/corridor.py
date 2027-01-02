"""Route-relative geometry and classification from navigation and perception."""
from dataclasses import dataclass
import math

import numpy as np

from .observations import ObservationV7, STATIC_OBSTRUCTIONS


@dataclass(frozen=True)
class CorridorSituationV7:
    # All lateral bounds are signed offsets from the route, positive right.
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    kappa: np.ndarray
    y_left_road: np.ndarray
    y_right_road: np.ndarray
    y_left_lane: np.ndarray
    y_right_lane: np.ndarray
    opposing_left: np.ndarray
    opposing_right: np.ndarray
    l0: float
    navigation_valid: bool
    legal_hold: bool
    native_corridor_blocked: bool
    progress_stalled: bool
    obstruction_start_s: float
    obstruction_end_s: float

    def project(self, xy):
        return _project(xy, self.s, self.x, self.y, self.heading)


def _project(xy, s, x, y, heading):
    """Closest sample plus sub-sample projection along its tangent."""
    xy = np.asarray(xy)
    px, py = xy[..., 0], xy[..., 1]
    i = ((px[..., None] - x) ** 2 + (py[..., None] - y) ** 2).argmin(axis=-1)
    c, sn = np.cos(heading[i]), np.sin(heading[i])
    dx, dy = px - x[i], py - y[i]
    return s[i] + c * dx + sn * dy, c * dy - sn * dx


def _smooth(a):
    # Linear endpoint extension preserves the tangent at the start of a pass.
    n = min(6, len(a) - 1)
    extended = np.concatenate((2 * a[0] - a[n:0:-1], a, 2 * a[-1] - a[-2:-n-2:-1]))
    weights = np.arange(1., n + 2.)
    return np.convolve(extended, np.r_[weights, weights[-2::-1]] / (n + 1)**2, "valid")


def _stations(points):
    segments = np.diff(points, axis=0)
    span = np.hypot(*segments.T)
    # Keep s=0 on the original lane even when the ego moved into another lane.
    station = np.r_[0., np.cumsum(span)]
    tangent = segments / span[:, None]
    projected = -np.sum(points[:-1] * tangent, axis=1)
    closest = points[:-1] + np.clip(projected, 0., span)[:, None] * tangent
    j = np.argmin(np.sum(closest**2, axis=1))
    station -= station[j] + projected[j]
    return station


def _unsupported_reference():
    # Local axes still allow a stop-line/obstacle decision without a route.
    axis = np.arange(0., 28.5, .5)
    zero = np.zeros_like(axis)
    return axis, axis, zero, zero, zero, False


def _reference(nav, lines):
    points = np.asarray(nav.navigation_waypoints_local, dtype=float)
    if points.ndim == 2 and points.shape[1] == 2 and len(points):
        points = points[np.isfinite(points).all(axis=1)]
        if len(points):
            points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0., axis=1)]]
    else:
        points = ()
    target = np.asarray(nav.local_command_xy, dtype=float)
    if len(points) < 2:
        if target.shape == (2,) and np.isfinite(target).all() and target[0] > 0.:
            points = np.array([[0., 0.], target])
        elif len(points) and points[0, 0] > 0.:
            points = np.array([[0., 0.], points[0]])
    valid = nav.command_near in range(1, 7) and len(points) >= 2
    if valid:
        station = _stations(points)
        valid = station[0] <= 10. and station[-1] >= 1. and points[-1, 0] > 0.
    if not valid:
        return _unsupported_reference()
    if station[0] > 0.:
        start = points[0] - station[0] * (points[1] - points[0]) / (station[1] - station[0])
        points = np.vstack((start, points))
        station = np.r_[0., station]
    length = min(60., station[-1])
    s = np.linspace(0., length, math.ceil(length * 2) + 1)
    x, y = (_smooth(np.interp(s, station, a)) for a in points.T)
    heading = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    centers = [line for line in lines if line.kind == "centerline"]
    if centers:
        # Only fuse a map center that agrees with the requested route.
        weight = np.zeros_like(s)
        delta = np.zeros_like(s)
        for line, offset in _markings(centers, s, x, y, heading):
            use = np.abs(offset) <= 1.2
            weight[use] += line.confidence
            delta[use] += line.confidence * offset[use]
        correction = _smooth(delta / (2. + weight))
        x -= correction * np.sin(heading)
        y += correction * np.cos(heading)
        heading = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    # Fix the initial normal and remeasure arc length after smoothing.
    along = x[0] * math.cos(heading[0]) + y[0] * math.sin(heading[0])
    x[0] -= along * math.cos(heading[0])
    y[0] -= along * math.sin(heading[0])
    s = np.r_[0., np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    if np.any(np.diff(s) < 1.e-6):
        # A backtracking route can collapse onto itself after smoothing.
        return _unsupported_reference()
    return s, x, y, heading, np.gradient(heading, s), True


def _markings(lines, s, x, y, heading):
    if not lines:
        return
    points = np.concatenate([line.points_xy for line in lines])
    # One batched projection for all vertices, with tangent refinement.
    samples = np.r_[np.arange(0, len(s) - 1, 3), len(s) - 1]
    along, across = _project(points, s[samples], x[samples], y[samples], heading[samples])
    i = 0
    for line in lines:
        j = i + len(line.points_xy)
        a, b = along[i:j], across[i:j]
        i = j
        if len(a) < 2 or not np.isfinite(a).all():
            continue
        if a[0] > a[-1]:
            a, b = a[::-1], b[::-1]
        if a[-1] - a[0] < 2. or np.ptp(b) > .5 * (a[-1] - a[0]):
            continue
        if np.any(np.diff(a) < 0.):
            order = np.argsort(a)
            a, b = a[order], b[order]
        offset = np.interp(s, a, b)
        # Allow projection roundoff only at the measured far endpoint.
        offset[s > a[-1] + 1.e-9] = np.nan
        # The near edge of a camera marking may start just ahead of the axle.
        if a[0] > 4.:
            offset[s < a[0]] = np.nan
        yield line, offset


def _bounds(lines, s, x, y, heading):
    geometry = [line for line in lines if line.kind in
                ("broken_divider", "double_solid", "solid_boundary", "centerline")]
    markings = list(_markings(geometry, s, x, y, heading))
    if not markings:
        absent = np.full_like(s, np.nan)
        no = np.zeros_like(s, dtype=bool)
        return absent, absent, absent, absent, no, no
    offsets = np.array([offset for _, offset in markings])
    kinds = np.array([line.kind for line, _ in markings])[:, None]
    centers = kinds == "centerline"

    def side(sign):
        d = sign * offsets
        dividers = np.where((d > 0.) & ~centers, d, np.inf)
        nearest = dividers.min(axis=0)
        at_edge = dividers == nearest
        solid = (at_edge & (kinds == "solid_boundary")).any(axis=0)
        opposing = (at_edge & (kinds == "double_solid")).any(axis=0) & ~solid
        outer = np.where(d > nearest + .2, d, np.inf)
        # A neighbouring center confirms a single adjoining lane. Its far
        # edge cannot extend beyond a measured solid marking.
        width = np.where(np.isfinite(nearest), nearest, 0.)
        adjacent = np.where(centers, 2. * outer - width, outer).min(axis=0)
        road = np.where(solid | ~np.isfinite(adjacent), nearest,
                        np.minimum(adjacent, nearest + 4.5))
        return sign * road, sign * nearest, opposing

    left, ll, opp_l = side(-1)
    right, lr, opp_r = side(1)
    valid = (lr - ll >= 2.5) & (lr - ll <= 5.5)
    bounds = (left, right, ll, lr)
    for bound in bounds:
        bound[~valid] = np.nan
    opp_l &= valid
    opp_r &= valid
    # Bridge short occlusions only between two measured cross-sections.
    measured = np.flatnonzero(valid)
    for k in np.flatnonzero(np.diff(measured) > 1):
        i, j = measured[k:k + 2]
        if s[j] - s[i] > 10.:
            continue
        gap = slice(i + 1, j)
        t = (s[gap] - s[i]) / (s[j] - s[i])
        for bound in bounds:
            bound[gap] = bound[i] + t * (bound[j] - bound[i])
        opp_l[gap] = opp_l[i] | opp_l[j]
        opp_r[gap] = opp_r[i] | opp_r[j]
    return left, right, ll, lr, opp_l, opp_r


def build_corridor(obs: ObservationV7) -> CorridorSituationV7:
    s, x, y, heading, kappa, valid = _reference(obs.navigation, obs.map_polylines)
    l0 = float(x[0] * np.sin(heading[0]) - y[0] * np.cos(heading[0]))
    bounds = _bounds(obs.map_polylines, s, x, y, heading)
    stop_lines = set()
    for line in obs.map_polylines:
        if line.kind in ("traffic_light_line", "stop_sign_line"):
            forward = np.asarray(line.points_xy)[:, 0]
            if forward.min() < 18. and forward.max() > 0.:
                stop_lines.add(line.kind)

    light = moving = queued = False
    intervals = []
    if obs.obstacles:
        along, lateral = _project([o.center_xy for o in obs.obstacles], s, x, y, heading)
        tangent = np.interp(along, s, heading)
        for o, a, b, h in zip(obs.obstacles, along, lateral, tangent):
            if o.classification == "traffic_light" and o.center_xy[0] > 0.:
                light = True
            yaw = o.yaw_rad - h
            c, sn = abs(math.cos(yaw)), abs(math.sin(yaw))
            radius = .5 * (c * o.length_m + sn * o.width_m)
            half_width = .5 * (sn * o.length_m + c * o.width_m)
            if abs(b) > 1.25 + half_width or a + radius < -2.65:
                continue
            if o.classification in STATIC_OBSTRUCTIONS:
                intervals.append((a - radius, a + radius, a))
            if 0. < a < 18.:
                moving |= o.classification == "moving_vehicle"
                queued |= o.classification == "stationary_vehicle" and abs(b) < .8

    start = end = math.inf
    ahead = False
    if intervals:
        intervals.sort()
        start, end, center = intervals[0]
        ahead = 0. < center < 28.
        for near, far, center in intervals[1:]:
            if near - end > 5.3:  # enough space for the ego OBB and both margins
                break
            end = max(end, far)
            ahead |= 0. < center < 28.
    clear = valid and ahead and end + 2.65 < s[-1]
    native = np.asarray(obs.native_trajectory_xy)
    stopped = obs.speed_mps < .5 and (not len(native) or math.dist(native[0], native[-1]) < 1.)
    hold = "stop_sign_line" in stop_lines or ("traffic_light_line" in stop_lines and
            (light or (stopped and (queued or (moving and not clear)))))
    stalled = valid and s[-1] > 5. and obs.progress_m < .75 and obs.speed_mps < .4 and not hold
    return CorridorSituationV7(
        s, x, y, heading, kappa, *bounds, l0, bool(valid), bool(hold),
        bool(clear and not hold), bool(stalled), float(start), float(end))
