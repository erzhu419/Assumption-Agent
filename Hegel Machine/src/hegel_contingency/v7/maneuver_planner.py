"""Candidate A. Spatial paths use route station, dynamics use traveled arc length."""
from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

from .corridor import _smooth, build_corridor
from .observations import STATIC_OBSTRUCTIONS
from .poststop_verifier import (
    brake_distances, sat_gaps, sat_separation, verify_trajectory_poststop_safety,
)


_MARGIN = .25
_OFFSETS = np.array([-2., -2.8, -3.5, -4.2, 2., 2.8, 3.5])
_HOLD_OFFSET_M = 1.2
_NATIVE_HAZARDS = STATIC_OBSTRUCTIONS + ("pedestrian", "cyclist")
_SPEEDS = np.array([3., 5., 7.])
_RETURN_SPEEDS = np.array([2., 3., 4.5, 6.5])
_TIME = np.arange(61) * .1
_OBSERVE_S = .4
_RETURN_LENGTH = 11.5
_COMPACT_RETURN_LENGTH = 9.5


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


def _home_center(road):
    """Smooth the measured lane midpoint in route-relative coordinates."""
    center = .5 * (road.y_left_lane + road.y_right_lane)
    finite = np.isfinite(center)
    if not finite.any():
        return np.zeros_like(road.s)
    return _smooth(np.interp(road.s, road.s[finite], center[finite]))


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


def _screen(road, speed, static, departure, clear, returning, committed_offset,
            return_length=_RETURN_LENGTH, *, hold_only=False):
    """Screen lateral paths across speeds, sharing all spatial tests."""
    s = road.s
    end = clear + return_length
    if end + 2.4 > _road_support(road):
        return []
    offsets = np.array([0.]) if returning else _OFFSETS
    length = return_length if returning else departure
    if hold_only:
        offsets = np.array([road.l0])
    elif not returning and abs(road.l0) >= _HOLD_OFFSET_M:
        # Only the hold can settle early. A lane change still needs room to
        # finish its lateral shift within the curvature and acceleration limits.
        if road.l0 not in offsets:
            offsets = np.append(offsets, float(road.l0))
        short = max(2.5, min(departure, max(3., road.obstruction_start_s - 2.)))
        length = np.where(offsets[:, None] == road.l0, short, departure)
    # Match the observed heading as well as lateral position when replanning partway
    # through either quintic. The Hermite correction and its first two derivatives
    # vanish at the join. On entry in a centered straight lane it is identically zero.
    z = np.minimum(s / length, 1.)
    slope = -math.tan(road.heading[0]) * (1. - road.l0 * road.kappa[0])
    home = _home_center(road)
    target = home[None, :] if returning else offsets[:, None]
    lateral = (road.l0 + (target - road.l0) * _quintic(z)
               + slope * length * z * (1.-z)**3 * (1.+3.*z))
    if not returning:
        w_ret = _quintic((s - clear) / return_length)
        lateral = lateral * (1. - w_ret) + home[None, :] * w_ret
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
        valid &= (offsets * committed_offset > 0.) & (
            (abs(offsets - committed_offset) <= 1.) | (offsets == road.l0))
    if not valid.any():
        return []
    # The speed-dependent braking tail is checked in _verify_pass.
    if static:
        gaps = sat_gaps(x[valid][:, use], y[valid][:, use], yaw[valid][:, use], 0., static)
        valid[valid] = gaps.min(axis=(1, 2)) >= _MARGIN
    curvature = np.abs(np.diff(yaw, axis=1)) / np.maximum(np.diff(arc, axis=1), .01)
    peak = curvature[:, use[1:]].max(axis=1)
    valid &= peak <= .225
    # Conservative peak lateral acceleration over the velocity ramp and cruise.
    speeds = _RETURN_SPEEDS if returning or committed_offset else _SPEEDS
    feasible = valid[:, None] & (peak[:, None] * np.maximum(speed, speeds)**2 <= 4.)
    distances, _, jerk = _motion(speed, speeds, 6.)
    advance = np.minimum(distances, end)
    cost = -advance + .05 * jerk + .35 * np.abs(offsets[:, None])
    if committed_offset and not returning:
        cost += .5 * np.abs(offsets[:, None] - committed_offset)
    # Retain lateral diversity before filling the remaining slots by cost.
    indices = sorted(zip(*np.nonzero(feasible)), key=lambda ij: cost[ij])
    best = {}
    for i, j in indices:
        best.setdefault(i, (i, j))
    keep = list(best.values())[:5]
    keep.extend(pair for pair in indices if pair not in keep)
    result = []
    for i, j in keep[:5]:
        name = "return" if returning or hold_only else ("bypass-left" if offsets[i] < 0. else "bypass-right")
        result.append(_Path(name, np.column_stack((x[i], y[i])), arc[i], yaw[i], lateral[i],
                            float(speeds[j]), float(offsets[i]), bool(opposing[i]), float(cost[i, j])))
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
        if not 2.4 < edge < road.s[-1] or abs(l[i]) > 4.5:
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


def _verify_pass(path, road, speed, actors, clear, side, sight, edge, elapsed,
                 return_length=_RETURN_LENGTH, *, allow_escape=False):
    """Verify the nominal return and, for each emergence, return or brake in refuge.

    Drive through the return even if it takes longer than six seconds. After
    merging, verify a full stop and hold for the remainder of the forecast.
    """
    end = np.interp(clear + return_length, road.s, path.arc)
    distance, velocity, _ = _motion(speed, path.target, _TIME)
    time = _TIME
    if end > distance[-1]:
        time = np.arange(61 + math.ceil((end - distance[-1]) / (.1 * path.target))) * .1
        distance, velocity, _ = _motion(speed, path.target, time)
    # Switch to braking exactly at completion, reserving the front overhang
    # at the end of measured road. Both distances are in traveled arc metres.
    k = np.searchsorted(distance, end)
    arrival = np.interp(end, distance, time)
    v_end = np.interp(end, distance, velocity)
    duration = max(6. - arrival, .05 + v_end / 4.5)
    brake_time = np.linspace(0., duration, 1 + math.ceil(10. * duration))
    stop = end + brake_distances(v_end, brake_time)
    support_arc = np.interp(_road_support(road) - 2.4, road.s, path.arc)
    if stop.max() > support_arc or not _refuge(road, path, stop[:, -1]):
        return None
    # Share the cruise prefix across plants, keeping all samples in time order
    # for the common observation and emergency-brake branches below.
    time = np.concatenate((time[:k], np.repeat(arrival + brake_time, len(stop))))
    distance = np.concatenate((distance[:k], stop.T.ravel()))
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
        if minimum < _MARGIN and gap[:observe+1].min() >= _MARGIN:
            if brake_pose is None:
                since = np.maximum(time - time[observe], 0.)
                d = distance[observe] + brake_distances(velocity[observe], since)
                d[:, :observe] = distance[:observe]
                if _refuge(road, path, d[:, -1]):
                    brake_pose = path.pose(d)
                    if _minimum(sat_gaps(*brake_pose, time, actors)) < _MARGIN:
                        return None
            if brake_pose is not None:
                minimum = float(sat_separation(*brake_pose, *other).min())
                branch = "abort"
        if minimum < _MARGIN:
            if allow_escape and name == "opposing":
                # Defer this return and still verify any pedestrian emergence.
                branches.append("opposing:escape")
                continue
            return None
        losses.append(1. / (.25 + minimum))
        branches.append(name + ":" + branch)
    if "opposing:escape" in branches:
        # Compare escapes only with each other, by time to complete the merge.
        return arrival, nominal, tuple(branches)
    # Empirical upper-tail CVaR at alpha=.5, with fractional boundary mass.
    tail = len(losses) * .5
    ordered = sorted(losses, reverse=True)
    n = int(tail)
    risk = (sum(ordered[:n]) + (tail-n)*ordered[n]) / tail
    return path.cost + .5*risk, nominal, tuple(branches)


def _native(road, obs, actors, native_owner):
    """Check imminent conflicts in open traffic and full stop safety elsewhere."""
    xy = np.asarray(obs.native_trajectory_xy)
    steps = np.vstack(((0., 0.), xy))
    arc, yaw = _path_geometry(*steps.T)
    target = float((arc[-1] - arc[1]) / 2.5)
    if target < .4:
        report = verify_trajectory_poststop_safety(xy, obs.speed_mps, actors, horizon_s=6., dt=.1)
        return report.safe, 0., report.min_obb_gap_m
    times = np.arange(7) * .5
    imminent_only = native_owner and not road.native_corridor_blocked and not road.legal_hold
    if imminent_only:
        # Native owns gap acceptance in moving traffic. Keep the first 0.8 s
        # of visible pedestrian, cyclist and static-obstacle conflicts.
        actors = tuple(o for o in actors if o.classification in _NATIVE_HAZARDS)
    t = _TIME[:9] if imminent_only else _TIME[:31]
    x, y, h = (np.interp(t, times, values) for values in (steps[:, 0], steps[:, 1], yaw))
    if road.navigation_valid:
        s, l = road.project(np.column_stack((x, y)))
        w = _footprint(h - np.interp(s, road.s, road.heading))
        left = np.interp(s, road.s, np.where(road.opposing_left, road.y_left_lane, road.y_left_road))
        right = np.interp(s, road.s, np.where(road.opposing_right, road.y_right_lane, road.y_right_road))
        if np.any((np.isfinite(left) & (l - w < left)) | (np.isfinite(right) & (l + w > right))):
            return False, target, -math.inf
    minimum = _minimum(sat_gaps(x, y, h, t, actors))
    if not imminent_only and minimum >= _MARGIN and actors:
        # Account for the stopping distance; the predictor ending is not a stop.
        d = brake_distances(2.*(arc[-1] - arc[-2]), _TIME[30:] - 3.)
        minimum = min(minimum, _minimum(sat_gaps(x[-1] + d*np.cos(h[-1]), y[-1] + d*np.sin(h[-1]),
                                                  h[-1], _TIME[30:], actors)))
    return minimum >= _MARGIN, target, minimum


def _lane_path(road, length):
    """Recover from the observed lateral error without a discontinuity at ego."""
    z = np.minimum(road.s / length, 1.)
    slope = -math.tan(road.heading[0]) * (1. - road.l0 * road.kappa[0])
    home = _home_center(road)
    l = (road.l0 + (home - road.l0) * _quintic(z)
         + slope * length * z * (1.-z)**3 * (1.+3.*z))
    xy = np.column_stack((road.x - l*np.sin(road.heading), road.y + l*np.cos(road.heading)))
    arc, yaw = _path_geometry(*xy.T)
    return _Path("wait", xy, arc, yaw, l, 0., 0., False, 0.)


def _approach_stop(road, speed, actors, path, profiles, *, max_stop_s=math.inf):
    """Follow or steer home at reduced speed, then brake and hold through H."""
    support = _road_support(road)
    # Convert the latest allowed route station to the distance traveled along this path.
    stop_limit = np.interp(max_stop_s, road.s, path.arc)
    curvature = abs(np.diff(path.yaw)) / np.maximum(.01, np.diff(path.arc))
    width = _footprint(path.yaw - road.heading)
    inside = ((path.lateral - width >= road.y_left_road) &
              (path.lateral + width <= road.y_right_road))
    for cruise, k in profiles:
        distance, v, _ = _motion(speed, cruise, _TIME[:k+1])
        stop = distance[-1] + brake_distances(v[-1], _TIME[k:] - _TIME[k])
        if (v[-1]/4.5 + .05 > 6. - _TIME[k] or stop.max() > stop_limit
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

    def plan(self, obs, *, road=None):
        if road is None:
            road = build_corridor(obs)
        actors = tuple(o for o in obs.obstacles if o.classification not in
                       ("traffic_light", "traffic_sign"))
        speed = obs.speed_mps
        off_home_lane = not _inside_lane(road, 0., road.l0, 0.)
        if self.maneuver_owner == "ABORTING" and speed < .4 and not off_home_lane:
            self.maneuver_owner = "NATIVE"
            self._recovery_pending = False
        # Keep odometry and the original clearance station across a transient abort.
        active = self.maneuver_owner != "NATIVE"
        # Anchor every decision, also during committed ownership.
        native_ok, desired, native_gap = _native(road, obs, actors, not active)
        native_xy = np.asarray(obs.native_trajectory_xy)
        self._frame = obs.capture_frame if obs.capture_frame is not None else self._frame + 1
        if active:
            ds = max(0., obs.distance_m - self._last_distance)
            self._travel += ds * max(0., math.cos(road.heading[0])) / max(
                .5, 1. - road.l0 * road.kappa[0])
            self._departed |= road.l0 * math.copysign(1., self._offset) > 1.
        self._last_distance = obs.distance_m
        home = _home_center(road)
        centered = abs(road.l0 - float(home[0])) < .25 and abs(road.heading[0]) < .12
        support = _road_support(road)
        supported = road.navigation_valid and support > 5.
        if (self.maneuver_owner == "RETURNING" and centered and supported and
                native_ok and not road.legal_hold):
            self.maneuver_owner = "NATIVE"
            recovered = self._recovery_pending and self._departed and bool(self._travel > self._clear)
            self._recovery_pending = False
            return ManeuverPlanV7("native", native_xy, desired, "NATIVE", True, recovered,
                                  False, native_gap)
        # A feasible advancing native has priority over a small gain in route
        # distance. A stopped VAD alone never licenses motion on an open road.
        if (self.maneuver_owner == "NATIVE" and native_ok and not road.legal_hold
                and (desired >= .75 or not road.native_corridor_blocked)):
            return ManeuverPlanV7("native", native_xy, desired, "NATIVE", False, False,
                                  False, native_gap)

        aborting = self.maneuver_owner == "ABORTING"
        replan = active or road.native_corridor_blocked
        retry_hold = aborting and road.native_corridor_blocked and abs(road.l0) >= _HOLD_OFFSET_M
        if aborting and road.native_corridor_blocked:
            replan = retry_hold or speed < .5
        if not road.legal_hold and supported and replan:
            # A cluster keeps its far edge through a perception dropout. Extend it
            # when a new object is seen abutting the original obstruction.
            if active:
                clear = max(0., self._clear - self._travel)
                if road.obstruction_start_s <= clear + 2.5 or (aborting and road.native_corridor_blocked):
                    clear = max(clear, road.obstruction_end_s + 3.)
                # After an interrupted shift, anchor the retry at the measured
                # position while retaining the original clearance station.
                offset = road.l0 if retry_hold else self._offset
            else:
                self._travel = 0.
                clear = road.obstruction_end_s + 3.
                floor = 7.5 if road.obstruction_start_s < 8. else 8.
                departure = min(12., max(floor, road.obstruction_start_s - .25))
                # A wider shift can still need 8 m to meet the curvature limit.
                departures = (departure, 8.) if departure < 8. else (departure,)
                offset = 0.
            # A rear interval can still straddle station zero during a merge.
            # Check it against the actual return path, without restarting departure.
            resume_return = (self.maneuver_owner in ("ABORTING", "RETURNING")
                             and not road.native_corridor_blocked)
            returning = active and (clear <= 1. or resume_return)
            if returning:
                clear = 0.
            elif active:
                # A shrinking departure can exceed the curvature limit mid-turn.
                d_rem = max(5., self._departure - self._travel)
                departures = (d_rem,) + tuple(d for d in (7.5, 9.) if d > d_rem)
            forecast = self._forecast(road, actors, active)
            static = tuple(o for o in actors if o.classification in STATIC_OBSTRUCTIONS)
            hold_only = False
            escapes = []

            def verified_choices(return_length):
                choices = []
                for shift in ((return_length,) if returning else departures):
                    paths = _screen(road, speed, static, shift, clear, returning, offset,
                                    return_length=return_length, hold_only=hold_only)
                    for path in paths:
                        side = math.copysign(1., offset or path.offset or road.l0)
                        checked = _verify_pass(path, road, speed, actors, clear, side, *forecast,
                                               return_length=return_length,
                                               allow_escape=returning and off_home_lane)
                        if checked is not None:
                            cost, gap, branches = checked
                            pool = escapes if "opposing:escape" in branches else choices
                            pool.append((cost, path, gap, branches, shift))
                    if choices:
                        break
                return choices

            if returning:
                lengths = (_RETURN_LENGTH,)
                if abs(road.l0) < 2.2:
                    compact = max(6.5, 5.8 * math.sqrt(abs(road.l0)))
                    lengths = (compact, _COMPACT_RETURN_LENGTH, _RETURN_LENGTH)
                for length in lengths:
                    choices = verified_choices(length)
                    if choices:
                        break
                bumper = road.obstruction_end_s
                if not choices and abs(road.l0) >= .8 and math.isfinite(bumper) and -2.4 < bumper < 4.:
                    # Hold the measured offset until the rear clears the bumper.
                    returning = False
                    hold_only = True
                    clear, offset = bumper + 2.6, road.l0
                    departures = (3.,)
            if not returning:
                first, second = _RETURN_LENGTH, _COMPACT_RETURN_LENGTH
                if clear + _RETURN_LENGTH + 3.8 > support:
                    first, second = second, first
                choices = verified_choices(first) or verified_choices(second)
            if not choices and escapes:
                returning = True
                choices = escapes
            if choices:
                cost, path, gap, branches, departure = min(choices, key=lambda item: item[0])
                # Escaping after losing sight of the obstacle before the recorded
                # clearance station is still a retreat from an interrupted pass.
                if (aborting and "opposing:escape" in branches and self._clear - self._travel > 1.
                        and not math.isfinite(road.obstruction_end_s)):
                    return ManeuverPlanV7("abort", path.xy, path.target, "ABORTING", True,
                                          False, False, gap, branches)
                # A stop incurs six seconds of dwell. Preserve native when its
                # route progress lies within a 1.5 m regularization margin.
                native_cost = -float(road.project(native_xy[-1])[0]) + (6. if desired < .4 else 0.)
                if not active and native_ok and native_cost <= cost + 1.5:
                    return ManeuverPlanV7("native", native_xy, desired, "NATIVE", False,
                                          False, False, native_gap)
                if not active:
                    self._departure = departure
                    self._recovery_pending = road.native_corridor_blocked or road.progress_stalled
                    self._departed = False
                if not returning:
                    self._offset = path.offset
                    self._clear = self._travel + clear
                # A short hold stays in the return phase so the next tick can merge immediately.
                self.maneuver_owner = "RETURNING" if returning or hold_only else "BYPASS_COMMITTED"
                return ManeuverPlanV7(path.name, path.xy, path.target, self.maneuver_owner,
                                      True, False, False, gap, branches)

        lane = _lane_path(road, _RETURN_LENGTH)
        if not road.legal_hold and supported and self.maneuver_owner == "NATIVE":
            follow = None
            # Both returns have failed here. Stage even if the compact estimate
            # fit, provided the route continues far enough to gain visibility.
            if (road.native_corridor_blocked and desired < .75 and road.obstruction_start_s > 5.7
                    and road.obstruction_end_s + 3. + _RETURN_LENGTH + 4.4 > support
                    and road.obstruction_end_s + 3. + _COMPACT_RETURN_LENGTH + 2.4 <= road.s[-1]):
                follow = _approach_stop(road, speed, actors, lane, ((2.5, 10), (1.5, 10), (1.5, 6)),
                                        max_stop_s=road.obstruction_start_s - 5.2)
            elif desired >= .75 and not native_ok:
                follow = _approach_stop(road, speed, actors, lane,
                                        ((.7*desired, 15), (.4*desired, 15)))
            if follow:
                cruise, gap = follow
                return ManeuverPlanV7("follow", lane.xy, cruise, "NATIVE", True, False, False, gap)
        refuge = True
        if active:
            self.maneuver_owner = "ABORTING"
            # A collision-free stop astride opposing traffic is not a refuge.
            distance = brake_distances(speed, _TIME[-1:])[:, 0]
            refuge = supported and distance.max() <= lane.arc[-1] and _refuge(road, lane, distance)
            if (not refuge or off_home_lane) and supported and not road.legal_hold:
                # A stopped ego may need to move forward to reach the home lane.
                retreat = _lane_path(road, max(6., 5.8*math.sqrt(abs(road.l0))))
                # A half-second of coasting can span the entire refuge between
                # clearing the divider and reaching the parked car's rear.
                cruises = (.75*speed,) if speed > .5 else ()
                if speed < 3.:
                    cruises += (2., 3.)
                profiles = ((cruise, k) for cruise in cruises for k in range(1, 36))
                escape = _approach_stop(road, speed, actors, retreat, profiles)
                if escape:
                    cruise, gap = escape
                    return ManeuverPlanV7("abort", retreat.xy, cruise, "ABORTING", True,
                                          False, False, gap, ("nominal:abort",))
        stop = verify_trajectory_poststop_safety(lane.xy, speed, actors, horizon_s=6., dt=.1)
        return ManeuverPlanV7("abort" if active else "wait", lane.xy, 0., self.maneuver_owner,
                              stop.safe and refuge, False, road.legal_hold, stop.min_obb_gap_m)

