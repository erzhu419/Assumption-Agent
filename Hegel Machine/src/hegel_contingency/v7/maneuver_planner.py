"""Candidate A. Spatial paths use route station, dynamics use traveled arc length."""
from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

from .corridor import build_corridor
from .observations import STATIC_OBSTRUCTIONS
from .poststop_verifier import (
    brake_distances, sat_gaps, sat_separation, verify_trajectory_poststop_safety,
)


_MARGIN = .25
_OFFSETS = np.array([-2., -2.8, -3.5, -4.2, 2., 2.8, 3.5])
_SPEEDS = np.array([3., 5., 7.])
_TIME = np.arange(61) * .1
_OBSERVE_S = .4
_RETURN_LENGTH = 11.5


@dataclass(frozen=True)
class ManeuverPlanV7:
    maneuver: str
    trajectory_xy: np.ndarray
    target_speed_mps: float
    maneuver_owner: str
    verified_return_or_abort: bool
    verified_progress_recovery: bool
    legal_hold: bool
    min_obb_gap_m: float
    contingencies: Tuple[str, ...] = ()


def _quintic(z):
    z = np.clip(z, 0., 1.)
    return z**3 * (10. + z * (-15. + 6.*z))


def _motion(speed, target, t):
    """Integrate a cubic velocity ramp, limiting acceleration and jerk analytically."""
    dv = target - speed
    duration = np.maximum(1.5 * abs(dv) / np.where(dv > 0., 2.25, 4.5),
                          np.sqrt(6. * abs(dv) / 5.))
    duration = np.maximum(duration, .1)
    z = np.minimum(t / duration, 1.)
    v = speed + dv * z*z * (3. - 2.*z)
    d = speed*t + dv * (duration*z**3*(1. - .5*z) + np.maximum(t - duration, 0.))
    jerk_cost = 12. * dv**2 / duration**3
    return d, v, jerk_cost


def _minimum(gaps):
    return float(gaps.min()) if gaps.size else math.inf


def _footprint(heading_error):
    return np.abs(np.cos(heading_error)) + 2.4 * np.abs(np.sin(heading_error))


def _road_support(road):
    ok = np.isfinite(road.y_left_road) & np.isfinite(road.y_right_road)
    if not ok[0]:
        return 0.
    return float(road.s[-1 if ok.all() else np.argmax(~ok)-1])


def _path_geometry(x, y):
    dx, dy = np.diff(x, axis=-1), np.diff(y, axis=-1)
    arc = np.cumsum(np.hypot(dx, dy), axis=-1)
    arc = np.concatenate((np.zeros_like(x[..., :1]), arc), axis=-1)
    angle = np.unwrap(np.arctan2(dy, dx), axis=-1)
    yaw = np.concatenate((angle[..., :1], .5 * (angle[..., :-1] + angle[..., 1:]),
                          angle[..., -1:]), axis=-1)
    return arc, yaw


@dataclass
class _Path:
    name: str
    xy: np.ndarray
    arc: np.ndarray
    yaw: np.ndarray
    lateral: np.ndarray
    target: float
    offset: float
    opposing: bool
    cost: float

    def pose(self, distance):
        return tuple(np.interp(distance, self.arc, a)
                     for a in (self.xy[:, 0], self.xy[:, 1], self.yaw))


def _screen(road, speed, static, departure, clear, returning, committed_offset):
    """Screen 7 lateral paths x 3 speeds together, sharing all spatial tests."""
    s = road.s
    end = clear + _RETURN_LENGTH
    if end + 2.4 > _road_support(road):
        return []
    offsets = np.array([0.]) if returning else _OFFSETS
    # Match the observed heading as well as lateral position when replanning partway
    # through either quintic. The Hermite correction and its first two derivatives
    # vanish at the join. On entry in a centered straight lane it is identically zero.
    length = _RETURN_LENGTH if returning else departure
    z = np.minimum(s / length, 1.)
    slope = -math.tan(road.heading[0]) * (1. - road.l0 * road.kappa[0])
    lateral = (road.l0 + (offsets[:, None] - road.l0) * _quintic(z)
               + slope * length * z * (1.-z)**3 * (1.+3.*z))
    if not returning:
        lateral *= 1. - _quintic((s - clear) / _RETURN_LENGTH)
    x = road.x - lateral * np.sin(road.heading)
    y = road.y + lateral * np.cos(road.heading)
    x[:, 0] = y[:, 0] = 0.
    arc, yaw = _path_geometry(x, y)
    width = _footprint(yaw - road.heading)
    use = s <= end + .5
    inside = ((lateral - width >= road.y_left_road + .05) &
              (lateral + width <= road.y_right_road - .05))
    opposing = (((lateral - width < road.y_left_lane) & road.opposing_left) |
                ((lateral + width > road.y_right_lane) & road.opposing_right)).any(axis=1)
    valid = inside[:, use].all(axis=1)
    if committed_offset and not returning:
        valid &= offsets == committed_offset
    if not valid.any():
        return []
    # Traffic beyond the return is handled by the next native decision.
    if static:
        gaps = sat_gaps(x[valid][:, use], y[valid][:, use], yaw[valid][:, use], 0., static)
        valid[valid] = gaps.min(axis=(1, 2)) >= _MARGIN
    curvature = np.abs(np.diff(yaw, axis=1)) / np.maximum(np.diff(arc, axis=1), .01)
    peak = curvature[:, use[1:]].max(axis=1)
    valid &= peak <= .225
    # Conservative peak lateral acceleration over the velocity ramp and cruise.
    feasible = valid[:, None] & (peak[:, None] * np.maximum(speed, _SPEEDS)**2 <= 4.)
    distances, _, jerk = _motion(speed, _SPEEDS, 6.)
    advance = np.minimum(distances, end)
    cost = -advance + .05 * jerk + .35 * np.abs(offsets[:, None])
    # Retain lateral diversity before filling the remaining slots by cost.
    indices = sorted(zip(*np.nonzero(feasible)), key=lambda ij: cost[ij])
    best = {}
    for i, j in indices:
        best.setdefault(i, (i, j))
    keep = list(best.values())[:5]
    keep.extend(pair for pair in indices if pair not in keep)
    result = []
    for i, j in keep[:5]:
        name = "return" if returning else ("bypass-left" if offsets[i] < 0. else "bypass-right")
        result.append(_Path(name, np.column_stack((x[i], y[i])), arc[i], yaw[i], lateral[i],
                            float(_SPEEDS[j]), float(offsets[i]), bool(opposing[i]), float(cost[i, j])))
    return result


def _occlusion(road, obstacles):
    """Location and width of the nearest occluding vehicle's far edge."""
    occluders = [o for o in obstacles if o.occluder_capable and
                 o.classification == "stationary_vehicle"]
    if not occluders:
        return None
    s, l = road.project(np.array([o.center_xy for o in occluders]))
    for i in np.argsort(s):
        o = occluders[i]
        edge = s[i] + .5 * o.length_m + .4
        if not 0. < edge < road.s[-1] or abs(l[i]) > 4.5:
            continue
        return edge, l[i], o.width_m
    return None


def _pedestrian(road, edge, side, time):
    s, l, width = edge
    h = np.interp(s, road.s, road.heading)
    # Begin just inside the silhouette. At reveal the pedestrian's center
    # has cleared the parked vehicle's lateral edge by 0.39 m.
    offset = l + side * (.5*width - .25 + 1.6*time)
    x = np.interp(s, road.s, road.x) - np.sin(h)*offset
    y = np.interp(s, road.s, road.y) + np.cos(h)*offset
    return x, y, h + math.pi/2, .65, .55


def _sight_limit(road):
    # Bound sight through a bend by the first 45-degree change of tangent.
    bend = np.flatnonzero(abs(road.heading - road.heading[0]) > math.pi/4)
    return min(_road_support(road), road.s[bend[0]] if bend.size else road.s[-1])


def _oncoming(road, side, sight, time):
    """A 10 m/s oncoming car follows the opposing lane from the sight limit."""
    station = sight - 10. * time
    h = np.interp(station, road.s, road.heading)
    divider = road.y_left_lane if side < 0 else road.y_right_lane
    offset = np.interp(station, road.s, divider) + side * 1.75
    x = np.interp(station, road.s, road.x) - offset * np.sin(h)
    y = np.interp(station, road.s, road.y) + offset * np.cos(h)
    beyond = np.minimum(station, 0.)
    return x + beyond*np.cos(h), y + beyond*np.sin(h), h + math.pi, 4.8, 2.


def _refuge(road, path, stop):
    """All four stops must be fully on the home side of the conflict."""
    station = np.interp(stop, path.arc, road.s)
    l = np.interp(stop, path.arc, path.lateral)
    return _inside_lane(road, station, l, np.interp(stop, path.arc, path.yaw))


def _inside_lane(road, station, lateral, yaw):
    width = _footprint(yaw - np.interp(station, road.s, road.heading))
    return bool(((lateral - width >= np.interp(station, road.s, road.y_left_lane)) &
                 (lateral + width <= np.interp(station, road.s, road.y_right_lane))).all())


def _verify_pass(path, road, speed, actors, clear, side, sight, edge, elapsed):
    """Verify the nominal return and, for each emergence, return or brake in refuge.

    The return can be farther away than the 6 s forecast when starting from rest.
    Continue checking the nominal path until the entire return has been driven.
    """
    end = np.interp(clear + _RETURN_LENGTH, road.s, path.arc)
    distance, velocity, _ = _motion(speed, path.target, _TIME)
    time = _TIME
    if end > distance[-1]:
        time = np.arange(61 + math.ceil((end - distance[-1]) / (.1 * path.target))) * .1
        distance, velocity, _ = _motion(speed, path.target, time)
    if distance[-1] > path.arc[-1] or np.interp(distance[-1], path.arc, road.s) > _road_support(road):
        return None
    pose = path.pose(distance)
    nominal = _minimum(sat_gaps(*pose, time, actors))
    if nominal < _MARGIN:
        return None
    losses = [1. / (.25 + nominal)]
    branches = ["nominal:return"]
    hidden = []
    if elapsed < _OBSERVE_S:
        if path.opposing:
            hidden.append(("opposing", _oncoming(road, side, sight, time + elapsed)))
        if edge is not None:
            hidden.append(("pedestrian", _pedestrian(road, edge, side, time + elapsed)))
    # The brake branch inherits the same position, heading, speed and elapsed
    # time as nominal through t_obs. No separate clairvoyant departure is allowed.
    brake_pose = None
    observe = int(np.searchsorted(time, _OBSERVE_S - elapsed))
    for name, other in hidden:
        gap = sat_separation(*pose, *other)
        minimum = float(gap.min())
        branch = "return"
        if minimum < _MARGIN:
            if gap[:observe+1].min() < _MARGIN:
                return None
            if brake_pose is None:
                since = np.maximum(time - time[observe], 0.)
                d = distance[observe] + brake_distances(velocity[observe], since)
                d[:, :observe] = distance[:observe]
                if not _refuge(road, path, d[:, -1]):
                    return None
                brake_pose = path.pose(d)
                if _minimum(sat_gaps(*brake_pose, time, actors)) < _MARGIN:
                    return None
            minimum = float(sat_separation(*brake_pose, *other).min())
            if minimum < _MARGIN:
                return None
            branch = "abort"
        losses.append(1. / (.25 + minimum))
        branches.append(name + ":" + branch)
    # Empirical upper-tail CVaR at alpha=.5, with fractional boundary mass.
    tail = len(losses) * .5
    ordered = sorted(losses, reverse=True)
    n = int(tail)
    risk = (sum(ordered[:n]) + (tail-n)*ordered[n]) / tail
    return path.cost + .5*risk, nominal, tuple(branches)


def _native(road, obs, actors):
    """Unmodified 0.5 s VAD waypoints, with a brake tail after the last sample."""
    xy = np.asarray(obs.native_trajectory_xy)
    steps = np.vstack(((0., 0.), xy))
    arc, yaw = _path_geometry(*steps.T)
    target = float((arc[-1] - arc[1]) / 2.5)
    if target < .4:
        report = verify_trajectory_poststop_safety(xy, obs.speed_mps, actors, horizon_s=6., dt=.1)
        return report.safe, 0., report.min_obb_gap_m
    times = np.arange(7) * .5
    t = _TIME[:31]
    x, y, h = (np.interp(t, times, values) for values in (steps[:, 0], steps[:, 1], yaw))
    if road.navigation_valid:
        s, l = road.project(np.column_stack((x, y)))
        w = _footprint(h - np.interp(s, road.s, road.heading))
        left = np.where(road.opposing_left, road.y_left_lane, road.y_left_road)
        right = np.where(road.opposing_right, road.y_right_lane, road.y_right_road)
        if np.any((l - w < np.interp(s, road.s, left)) | (l + w > np.interp(s, road.s, right))):
            return False, target, -math.inf
    minimum = _minimum(sat_gaps(x, y, h, t, actors))
    if minimum >= _MARGIN and actors:
        # Account for the stopping distance; the predictor ending is not a stop.
        d = brake_distances(2.*(arc[-1] - arc[-2]), _TIME[30:] - 3.)
        minimum = min(minimum, _minimum(sat_gaps(x[-1] + d*np.cos(h[-1]), y[-1] + d*np.sin(h[-1]),
                                                  h[-1], _TIME[30:], actors)))
    return minimum >= _MARGIN, target, minimum


def _lane_path(road, length):
    """Recover from the observed lateral error without a discontinuity at ego."""
    z = np.minimum(road.s / length, 1.)
    slope = -math.tan(road.heading[0]) * (1. - road.l0 * road.kappa[0])
    l = road.l0 * (1. - _quintic(z)) + slope * length * z * (1.-z)**3 * (1.+3.*z)
    xy = np.column_stack((road.x - l*np.sin(road.heading), road.y + l*np.cos(road.heading)))
    arc, yaw = _path_geometry(*xy.T)
    return _Path("wait", xy, arc, yaw, l, 0., 0., False, 0.)


def _approach_stop(road, speed, actors, path, profiles):
    """Follow or steer home at reduced speed, then brake and hold through H."""
    support = _road_support(road)
    curvature = abs(np.diff(path.yaw)) / np.maximum(.01, np.diff(path.arc))
    width = _footprint(path.yaw - road.heading)
    inside = ((path.lateral - width >= road.y_left_road) &
              (path.lateral + width <= road.y_right_road))
    for cruise, k in profiles:
        distance, v, _ = _motion(speed, cruise, _TIME[:k+1])
        stop = distance[-1] + brake_distances(v[-1], _TIME[k:] - _TIME[k])
        if (v[-1]/4.5 + .05 > 6. - _TIME[k] or stop.max() > path.arc[-1]
                or not _refuge(road, path, stop[:, -1])):
            continue
        end = int(np.searchsorted(path.arc, stop.max()))
        peak = curvature[:max(1, end)].max()
        if (road.s[end] > support or not inside[:end+1].all() or peak > .225
                or peak * max(speed, cruise)**2 > 4.):
            continue
        d = np.concatenate((np.broadcast_to(distance[:k], (4, k)), stop), axis=1)
        gap = _minimum(sat_gaps(*path.pose(d), _TIME, actors))
        if gap >= _MARGIN:
            return cruise, gap
    return None


class ManeuverPlannerV7:
    """Plan one tick. The owner persists through the clear and return phases."""

    def __init__(self):
        self.maneuver_owner = "NATIVE"
        self._offset = self._travel = self._clear = self._departure = 0.
        self._last_distance = 0.
        self._recovery_pending = False
        self._departed = False
        self._frame = self._root_frame = 0
        self._sight = self._root_station = 0.
        self._edge = None

    def _forecast(self, road, actors, active):
        """Condition a commitment's emergence events on fresh lane observations.

        Compare locations in route coordinates, independent of detection order.
        Fresh occlusion, a new blind bend, or no progress keeps a full prefix.
        """
        sight = _sight_limit(road)
        edge = _occlusion(road, actors)
        location = None if edge is None else (edge[0] + self._travel, edge[1])
        new_edge = location is not None and (
            self._edge is None or math.dist(location, self._edge) > 1.)
        if (not active or new_edge or sight + self._travel < self._sight - 1.
                or self._travel - self._root_station < .05):
            self._root_frame = self._frame
            self._root_station = self._travel
            self._sight = sight + self._travel
            self._edge = location
        # At reveal both arrivals are inside observed space. Any such detection
        # now participates in the nominal SAT check, including after a stop.
        elapsed = max(0., (self._frame - self._root_frame) * .05)
        return min(sight, self._sight - self._travel), edge, elapsed

    def plan(self, obs):
        road = build_corridor(obs)
        actors = tuple(o for o in obs.obstacles if o.classification not in
                       ("traffic_light", "traffic_sign"))
        speed = obs.speed_mps
        # Anchor every decision, also during committed ownership.
        native_ok, desired, native_gap = _native(road, obs, actors)
        native_xy = np.asarray(obs.native_trajectory_xy)
        active = self.maneuver_owner in ("BYPASS_COMMITTED", "RETURNING")
        self._frame = obs.capture_frame if obs.capture_frame is not None else self._frame + 1
        if active:
            ds = max(0., obs.distance_m - self._last_distance)
            self._travel += ds * max(0., math.cos(road.heading[0])) / max(
                .5, 1. - road.l0 * road.kappa[0])
            self._departed |= road.l0 * math.copysign(1., self._offset) > 1.
        self._last_distance = obs.distance_m
        centered = abs(road.l0) < .25 and abs(road.heading[0]) < .12
        supported = road.navigation_valid and _road_support(road) > 5.
        if (self.maneuver_owner == "RETURNING" and centered and supported and
                self._travel > self._clear and native_ok and not road.legal_hold):
            self.maneuver_owner = "NATIVE"
            recovered = self._recovery_pending and self._departed
            self._recovery_pending = False
            return ManeuverPlanV7("native", native_xy, desired, "NATIVE", True, recovered,
                                  False, native_gap)
        if (self.maneuver_owner == "ABORTING" and speed < .4
                and _inside_lane(road, 0., road.l0, 0.)):
            self.maneuver_owner = "NATIVE"
        # A feasible advancing native has priority over a small gain in route
        # distance. A stopped VAD alone never licenses motion on an open road.
        if (self.maneuver_owner == "NATIVE" and native_ok and not road.legal_hold
                and (desired >= .75 or not road.native_corridor_blocked)):
            return ManeuverPlanV7("native", native_xy, desired, "NATIVE", False, False,
                                  False, native_gap)

        lane = _lane_path(road, _RETURN_LENGTH)
        stop = verify_trajectory_poststop_safety(lane.xy, speed, actors, horizon_s=6., dt=.1)
        if not road.legal_hold and supported and (active or road.native_corridor_blocked):
            # A cluster keeps its far edge through a perception dropout. Extend it
            # when a new object is seen abutting the original obstruction.
            if active:
                clear = max(0., self._clear - self._travel)
                if road.obstruction_start_s <= clear + 2.5:
                    clear = max(clear, road.obstruction_end_s + 3.)
                departure = max(5., self._departure - self._travel)
                offset = self._offset
            else:
                self._travel = 0.
                clear = road.obstruction_end_s + 3.
                departure = min(12., max(8., road.obstruction_start_s - .25))
                offset = 0.
            returning = active and clear <= .05
            forecast = self._forecast(road, actors, active)
            static = tuple(o for o in actors if o.classification in STATIC_OBSTRUCTIONS)
            paths = _screen(road, speed, static, departure, clear, returning, offset)
            choices = []
            for path in paths:
                side = math.copysign(1., offset or path.offset)
                checked = _verify_pass(path, road, speed, actors, clear, side, *forecast)
                if checked is not None:
                    cost, gap, branches = checked
                    choices.append((cost, path, gap, branches))
            if choices:
                cost, path, gap, branches = min(choices, key=lambda item: item[0])
                # A stop incurs six seconds of dwell. Preserve native when its
                # route progress lies within a 1.5 m regularization margin.
                native_cost = -float(road.project(native_xy[-1])[0]) + (6. if desired < .4 else 0.)
                if not active and native_ok and native_cost <= cost + 1.5:
                    return ManeuverPlanV7("native", native_xy, desired, "NATIVE", False,
                                          False, False, native_gap)
                if not active:
                    self._departure, self._travel, self._offset = departure, 0., path.offset
                    self._recovery_pending = road.native_corridor_blocked or road.progress_stalled
                    self._departed = False
                self._clear = self._travel + clear
                self.maneuver_owner = "RETURNING" if returning else "BYPASS_COMMITTED"
                return ManeuverPlanV7(path.name, path.xy, path.target, self.maneuver_owner,
                                      True, False, False, gap, branches)

        if (not road.legal_hold and supported and self.maneuver_owner == "NATIVE"
                and desired >= .75 and not native_ok):
            follow = _approach_stop(road, speed, actors, lane,
                                    ((.7*desired, 15), (.4*desired, 15)))
            if follow:
                cruise, gap = follow
                return ManeuverPlanV7("follow", lane.xy, cruise, "NATIVE", True, False, False, gap)
        abort = self.maneuver_owner != "NATIVE"
        refuge = True
        if abort:
            self.maneuver_owner = "ABORTING"
            self._recovery_pending = False
            # A collision-free stop astride opposing traffic is not a refuge.
            distance = brake_distances(speed, _TIME[-1:])[:, 0]
            refuge = supported and distance.max() <= lane.arc[-1] and _refuge(road, lane, distance)
            if not refuge and supported and not road.legal_hold and speed > .5:
                # Use the shortest feasible decelerating return behind the blocker.
                retreat = _lane_path(road, max(6., 5.8*math.sqrt(abs(road.l0))))
                # A half-second of coasting can span the entire refuge between
                # clearing the divider and reaching the parked car's rear.
                profiles = ((.75*speed, k) for k in range(1, 36))
                escape = _approach_stop(road, speed, actors, retreat, profiles)
                if escape:
                    cruise, gap = escape
                    return ManeuverPlanV7("abort", retreat.xy, cruise, "ABORTING", True,
                                          False, False, gap, ("nominal:abort",))
        return ManeuverPlanV7("abort" if abort else "wait", lane.xy, 0., self.maneuver_owner,
                              stop.safe and refuge, False, road.legal_hold, stop.min_obb_gap_m)

