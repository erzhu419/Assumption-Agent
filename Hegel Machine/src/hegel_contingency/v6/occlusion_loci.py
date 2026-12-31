"""Observable shadow edges, crossing support and continuous conflict windows.

All geometry is in the capture ego frame (forward, right). Loci describe
uncertainty about a crossing or intent. They are never added to the track set.
"""

from dataclasses import dataclass
from math import atan2, copysign, cos, hypot, inf, isfinite, pi, sin, sqrt
from typing import Optional, Tuple

import numpy as np

from .observations import ObservationV6, XY


VISIBLE = "VISIBLE"
OCCLUDED_WITH_SUPPORT = "OCCLUDED_WITH_SUPPORT"
UNKNOWN_GEOMETRY = "UNKNOWN_GEOMETRY"
Intervals = Tuple[Tuple[float, float], ...]
EMERGENCE_GRID_S = (0., .35, .70, 1.05, 1.40, 1.80)


@dataclass(frozen=True)
class OcclusionLocus:
    locus_id: str
    occluder_track_id: Optional[str]
    emergence_xy: XY
    conflict_xy: XY
    path_arc_s_m: float
    lateral_side: int
    hazard_class: str
    support_status: str
    occluder_moving: bool
    occluder_speed_mps: float
    angular_width_rad: float
    edge_angular_rate_radps: float
    max_emergence_speed_mps: float
    conflict_radius_m: float
    prior_prob_bounds: Tuple[float, float]
    edge_xy: Optional[XY] = None
    edge_velocity_xy: XY = (0., 0.)
    track_index: int = -1


# Crossing speed, conflict-disc radius and probability interval. These are
# model assumptions shared across arms, independent of the continuation.
_CROSSINGS = {
    "pedestrian": (2.5, .75, (.02, .20)),
    "cyclist": (5.5, .9, (.01, .10)),
    "crossing_vehicle": (10., 1.25, (.02, .20)),
}


def _path(obs):
    """Nondegenerate arc segments, extending only the final tangent."""
    x = y = arc = 0.
    segments = []
    for xx, yy in obs.native_trajectory_xy or obs.route_waypoints_local:
        length = hypot(xx-x, yy-y)
        if length > 1.e-8:
            segments.append((x, y, (xx-x)/length, (yy-y)/length, arc, length))
            x, y, arc = xx, yy, arc+length
    if not segments:
        return [(0., 0., 1., 0., 0., inf)]
    segments[-1] = segments[-1][:-1] + (inf,)
    return segments


def _project(path, point):
    """Return station, signed lateral displacement and tangent."""
    best = inf
    for x, y, c, s, arc, length in path:
        dx, dy = point[0]-x, point[1]-y
        along, lateral = dx*c+dy*s, dy*c-dx*s
        ds = min(length, max(0., along))
        error = (ds-along)**2 + lateral**2
        if error < best:
            best = error
            result = arc+ds, lateral, c, s
    return result


def _at(path, station):
    for x, y, c, s, arc, length in path:
        if station < arc+length:
            return x+c*(station-arc), y+s*(station-arc)


def _cone(track):
    """Extreme corner rays unwrapped about the centre bearing."""
    x, y = track.center_xy
    c, s = cos(track.yaw_rad), sin(track.yaw_rad)
    rays = []
    for u in (-track.length_m/2, track.length_m/2):
        for v in (-track.width_m/2, track.width_m/2):
            a, b = x+c*u-s*v, y+s*u+c*v
            rays.append((atan2(x*b-y*a, x*a+y*b), (a, b)))
    lo, hi = min(rays), max(rays)
    return lo[1], hi[1], hi[0]-lo[0], max(p[0] for _, p in rays)


def _intersection(origin, direction, start, end):
    """Ray parameter at a polyline segment, including collinear support."""
    x, y = start[0]-origin[0], start[1]-origin[1]
    dx, dy = direction
    u, v = end[0]-start[0], end[1]-start[1]
    det = dx*v-dy*u
    if abs(det) < 1.e-10:
        norm = dx*dx+dy*dy
        if norm > 0 and abs(x*dy-y*dx) < 1.e-8:
            a, b = (x*dx+y*dy)/norm, ((x+u)*dx+(y+v)*dy)/norm
            if max(a, b) >= 0:
                return max(0., min(a, b))
        return inf
    if -1.e-9 <= (x*dy-y*dx)/det <= 1.+1.e-9:
        return (x*v-y*u)/det
    return inf


def _map_segments(obs):
    for line in obs.map_polylines:
        if (line.confidence >= .35 and line.observation_age_s <= .5
                and line.lane_class != "stop_line"):
            for a, b in zip(line.points_xy, line.points_xy[1:]):
                yield line.lane_class, a, b


def _ingress(segments, conflict, emergence):
    direction = emergence[0]-conflict[0], emergence[1]-conflict[1]
    return {kind for kind, a, b in segments
            if -.000001 <= _intersection(conflict, direction, a, b) <= 1.000001}


def classify_support(obs, track, emergence_xy, conflict_xy, *, intent=False, regions=None):
    """Classify a proposed emergence site against the observed OBB and map.

    Intersect the segment from the sensor to the site with each local
    OBB slab. A ray outside the shadow, or ending before it, is visible.
    Visible lane changes test motion support directly, without a shadow.
    """
    if (track.confidence < .35 or max(obs.measurement_age_s, track.observation_age_s) > .5):
        return UNKNOWN_GEOMETRY
    if not intent:
        x, y = track.center_xy
        dx, dy = emergence_xy
        c, s = cos(track.yaw_rad), sin(track.yaw_rad)
        start, end = 0., 1.
        for origin, ray, half in ((x*c+y*s, dx*c+dy*s, track.length_m/2),
                                  (y*c-x*s, dy*c-dx*s, track.width_m/2)):
            if abs(ray) <= 1.e-10:
                if abs(origin) > half+1.e-10:
                    return VISIBLE
                continue
            lo, hi = (origin-half)/ray, (origin+half)/ray
            start, end = max(start, min(lo, hi)), min(end, max(lo, hi))
        if start > end+1.e-9:
            return VISIBLE
        if start <= 0.:
            return UNKNOWN_GEOMETRY
    if regions is None:
        regions = _ingress(_map_segments(obs), conflict_xy, emergence_xy)
    distance = (abs(track.center_xy[1]) if intent else
                hypot(emergence_xy[0]-conflict_xy[0], emergence_xy[1]-conflict_xy[1]))
    # Permit a crossing into the known lane from its directly adjacent
    # strip. A remote object and an unrelated lane line are insufficient.
    if obs.ego.geometry_valid and distance <= 1.5*obs.ego.lane_width_m:
        return OCCLUDED_WITH_SUPPORT
    if "ped_crossing" in regions or (regions and distance <= 5.25):
        return OCCLUDED_WITH_SUPPORT
    return UNKNOWN_GEOMETRY


def _closing(track, tracks, ego_speed, horizon):
    x, y = track.center_xy
    vx, vy = track.velocity_xy
    if -copysign(1., y)*vy > .15:
        return True
    if vx <= .3:
        return False
    if ego_speed-vx > .5 and x <= horizon*(ego_speed-vx):
        return True
    for other in tracks:
        if (other is track or not other.velocity_valid
                or other.classification not in ("vehicle", "static")):
            continue
        dx = other.center_xy[0]-x
        closing = vx-other.velocity_xy[0]
        gap = dx-(other.length_m+track.length_m)/2
        if (closing > .5 and dx > 0 and gap <= horizon*closing
                and abs(y-other.center_xy[1]) < (track.width_m+other.width_m)/2):
            return True
    return False


def extract_occlusion_loci(obs: ObservationV6, horizon_s=4.) -> Tuple[OcclusionLocus, ...]:
    """Intersect reachable shadow exits and visible lane-change intents.

    A visible ray contributes no occlusion locus. Ambiguous geometry on an
    actual shadow remains in the output, with no authorization to act on it.
    The horizon uses a permissive +3 m/s² ego approach bound.
    """
    if not isfinite(horizon_s) or horizon_s <= 0.:
        raise ValueError("expected positive horizon")
    ego, path, segments = obs.ego, _path(obs), tuple(_map_segments(obs))
    limit = ego.length_m/2 + horizon_s*(ego.speed_mps+1.5*horizon_s)
    loci = []
    for i, tr in enumerate(obs.tracks):
        x, y = tr.center_xy
        vx, vy = tr.velocity_xy if tr.velocity_valid else (0., 0.)
        speed = hypot(vx, vy)
        intent = (tr.classification == "vehicle" and speed > .3 and x > 0
                  and 1.2 <= abs(y) <= 4.8 and _closing(tr, obs.tracks, ego.speed_mps, horizon_s))
        if not (intent or tr.occluder_capable):
            continue
        lo, hi, angle, front = _cone(tr)
        if front <= 0.:
            continue
        station, lateral, c, s = _project(path, tr.center_xy)
        side = -1 if lateral < 0. else 1
        name = tr.track_id if tr.track_id is not None else str(i)

        def add(kind, emergence, conflict, arc, edge, regions, model):
            crossing_speed, radius, prior = model
            d = hypot(emergence[0]-conflict[0], emergence[1]-conflict[1])
            if not (0. < arc <= limit+radius and d <= horizon_s*crossing_speed+radius):
                return
            status = classify_support(obs, tr, emergence, conflict, intent=kind == "cut_in_vehicle",
                                      regions=regions)
            if status == VISIBLE:
                return
            if angle >= pi:
                status = UNKNOWN_GEOMETRY  # sensor inside an uncertain box
            a, b = edge
            rate = (a*vy-b*(vx-ego.speed_mps))/max(1.e-9, a*a+b*b) - ego.yaw_rate_radps
            loci.append(OcclusionLocus(
                name+"/"+kind, tr.track_id, emergence, conflict, arc, side, kind, status,
                speed > .3, speed, angle, rate, crossing_speed, radius, prior, edge, (vx, vy), i))

        if intent:
            # The observed centre is the starting point for the alternative
            # intent. Project forward during confirmation and lateral travel.
            travel = max(.05, abs(lateral)/max(2., abs(vy*c-vx*s)))
            arc = station + max(0., vx*c+vy*s)*(.10+travel)
            point = _at(path, arc)
            dist = hypot(point[0]-x, point[1]-y)
            if dist > 0.:
                add("cut_in_vehicle", tr.center_xy, point, arc, tr.center_xy,
                    _ingress(segments, point, tr.center_xy),
                    (dist/travel, tr.length_m/2, (.05, .35)))
        if not tr.occluder_capable:
            continue

        # The path-facing tangent, continued past the OBB by one crossing
        # strip. Prefer a measured crosswalk on that ray when available.
        edge = lo if side > 0 else hi
        if edge[0] <= 0.:
            edge = hi if side > 0 else lo
        norm = hypot(*edge)
        if norm < 1.e-8:
            continue
        tc, ts = cos(tr.yaw_rad), sin(tr.yaw_rad)
        extent = (abs(tc*c+ts*s)*tr.length_m + abs(tc*s-ts*c)*tr.width_m)/2
        tangent = edge[0]*c+edge[1]*s
        scale = ((x*c+y*s+extent+2.5)/tangent if tangent > .01 else 1.+2.5/norm)
        scale = max(1.+.1/norm, scale)
        crossings = (_intersection((0., 0.), edge, a, b)
                     for kind, a, b in segments if kind == "ped_crossing")
        scale = min((k for k in crossings if k >= 1. and abs(k-scale)*norm <= 8.),
                    key=lambda k: abs(k-scale), default=scale)
        emergence = scale*edge[0], scale*edge[1]
        arc = _project(path, emergence)[0]
        point = _at(path, arc)
        regions = _ingress(segments, point, emergence)
        if speed <= 1.5 or "ped_crossing" in regions:
            add("pedestrian", emergence, point, arc, edge, regions, _CROSSINGS["pedestrian"])
        if speed > .3:
            add("crossing_vehicle", emergence, point, arc, edge, regions,
                _CROSSINGS["crossing_vehicle"])
        if "divider" in regions:
            add("cyclist", emergence, point, arc, edge, regions, _CROSSINGS["cyclist"])
    return tuple(sorted(loci, key=lambda l: (l.path_arc_s_m, l.locus_id)))


def _union(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1]+1.e-12:
            result[-1] = result[-1][0], max(b, result[-1][1])
        else:
            result.append((float(a), float(b)))
    return tuple(result)


def _roots(a, b, c):
    """Real roots of a quadratic, including grazing contacts."""
    if a == 0.:
        return () if b == 0. else (-c/b,)
    d = b*b - 4.*a*c
    if d < -1.e-13*(b*b+abs(4.*a*c)):
        return ()
    q = -.5*(b+copysign(sqrt(max(0., d)), b))
    return (0.,) if not q else (q/a, c/q)


def _clip(x, y, xx, yy, h, a, b, r):
    """Clip one constant-twist arc against a box dilated by a disc.

    The stationary conflict centre, expressed in the moving ego frame,
    traces a circular arc of angle 2h or a straight line. Its rational
    quadratic parameter u has denominator D = 1 + 2(cos h-1)u(1-u).
    Both face-line distance and squared corner distance, multiplied by D,
    are quadratic. Thus even an entry and exit between samples are found.
    """
    dx, dy = xx-x, yy-y
    if not h and (not dy or max(abs(y), abs(yy)) <= b):
        off = max(abs(y)-b, 0.)
        if off > r:
            return ()
        bound = a + sqrt(max(0., r*r-off*off))
        if not dx:
            return ((0., 1.),) if abs(x) <= bound else ()
        p, q = (-bound-x)/dx, (bound-x)/dx
        start, end = max(0., min(p, q)), min(1., max(p, q))
        return ((start, end),) if start <= end else ()

    c, s = cos(h), sin(h)
    u, v = c*dx+s*dy, c*dy-s*dx
    d = 2.*(c-1.)
    knots = [0., 1.]

    def cut(f0, f1, derivative):
        linear = derivative + d*f0
        for t in _roots(f1-f0-linear, linear, f0):
            if 0. < t < 1.:
                knots.append(t)

    for sign in (-1., 1.):
        cut(x-sign*(a+r), xx-sign*(a+r), u)
        cut(y-sign*(b+r), yy-sign*(b+r), v)
        for other in (-1., 1.):
            p, q = x-sign*a, y-other*b
            cut(p*p+q*q-r*r, (p+dx)**2+(q+dy)**2-r*r, 2.*(p*u+q*v))

    def inside(t):
        scale = t/(1.+d*t*(1.-t))
        p = x+scale*(u+(dx-u)*t)
        q = y+scale*(v+(dy-v)*t)
        return hypot(max(0., abs(p)-a), max(0., abs(q)-b)) <= r+1.e-12

    def fraction(t):
        return atan2(t*s, 1.-t+t*c)/h if h else t

    knots.sort()
    # Keep exact tangencies as zero-duration closed intervals.
    hits = [(fraction(t), fraction(t)) for t in knots if inside(t)]
    hits.extend((fraction(p), fraction(q)) for p, q in zip(knots, knots[1:])
                if inside(.5*(p+q)))
    return _union(hits)


def _contact_rows(t, x, y, yaw, locus, length_m, width_m):
    """Batch broad phase. Clip only intervals whose endpoints do not certify."""
    a, b, r = length_m/2, width_m/2, locus.conflict_radius_m
    dx, dy = locus.conflict_xy[0]-x, locus.conflict_xy[1]-y
    c, s = np.cos(yaw), np.sin(yaw)
    p = (c*dx+s*dy).reshape(-1, t.size)
    q = (c*dy-s*dx).reshape(-1, t.size)
    distance = np.hypot(np.maximum(np.abs(p)-a, 0.), np.maximum(np.abs(q)-b, 0.))
    rows = [[] for _ in p]
    if t.size == 1:
        for i in np.flatnonzero(distance[:, 0] <= r):
            rows[i].append((t[0], t[0]))
        return rows
    half = -.5*np.diff(yaw.reshape(p.shape))
    if np.any(np.abs(half) > pi/2):
        half = (half+pi/2) % pi-pi/2
    chord = np.hypot(np.diff(p), np.diff(q))
    # For the shorter arc, sagitta <= chord*abs(h)/pi. Distance to a
    # convex box is convex on the chord, and 1-Lipschitz on the arc.
    d0, d1 = distance[:, :-1], distance[:, 1:]
    solid = np.maximum(d0, d1) + chord*np.abs(half)/pi <= r
    changes = np.diff(np.pad(solid.view(np.int8), ((0, 0), (1, 1))))
    starts, ends = np.nonzero(changes > 0), np.nonzero(changes < 0)
    for i, k, j in zip(starts[0], starts[1], ends[1]):
        rows[i].append((t[k], t[j]))
    # If an interval contains contact, d0+d1-2r <= arc length <= pi/2*chord.
    ambiguous = ~solid & (d0+d1 <= 2.*r + (pi/2)*chord + 1.e-12)
    ii, kk = np.nonzero(ambiguous)
    if ii.size > 32:
        # Piecewise-linear routes produce many fixed-heading crossings in
        # a bank of delayed brakes. Clip the straight, face-only segments
        # together, leaving turns and corner contacts to the arc solver.
        simple = ((half[ii, kk] == 0.) & (np.abs(q[ii, kk]) <= b)
                  & (np.abs(q[ii, kk+1]) <= b) & (p[ii, kk] != p[ii, kk+1]))
        i, k = ii[simple], kk[simple]
        x = p[i, k]
        dx = p[i, k+1]-x
        u, v = (-a-r-x)/dx, (a+r-x)/dx
        lo, hi = np.maximum(0., np.minimum(u, v)), np.minimum(1., np.maximum(u, v))
        hit = lo <= hi
        start, duration = t[k], t[k+1]-t[k]
        for row, left, right in zip(i[hit], (start+lo*duration)[hit], (start+hi*duration)[hit]):
            rows[row].append((left, right))
        ii, kk = ii[~simple], kk[~simple]
    for i, k in zip(ii, kk):
        bounds = _clip(float(p[i, k]), float(q[i, k]), float(p[i, k+1]), float(q[i, k+1]),
                       float(half[i, k]), a, b, r)
        start, duration = t[k], t[k+1]-t[k]
        for lo, hi in bounds:
            rows[i].append((start+lo*duration, start+hi*duration))
    return rows


def conflict_time_intervals(ego_poses, locus, *, length_m=4.8, width_m=2.) -> Intervals:
    """Closed OBB/disc contact union for chronological (time, x, y, yaw).

    Adjacent poses are joined by constant body twist with the shorter
    rotation. This specifies the continuous interpolation between samples.
    """
    poses = np.asarray(ego_poses, float)
    if (poses.ndim != 2 or not len(poses) or poses.shape[1] != 4
            or not np.isfinite(poses).all() or np.any(np.diff(poses[:, 0]) <= 0.)
            or not all(isfinite(x) and x > 0 for x in (length_m, width_m))):
        raise ValueError("expected chronological ego poses and positive extents")
    return _union(_contact_rows(*poses.T, locus, length_m, width_m)[0])


def _crossing_bounds(locus, emergence_s):
    x, y = locus.conflict_xy
    d = hypot(x-locus.emergence_xy[0], y-locus.emergence_xy[1])
    r, v = locus.conflict_radius_m, locus.max_emergence_speed_mps
    return emergence_s+max(0., d-r)/v, emergence_s+(d+r)/v


def physical_emergence_bank(locus, *, horizon_s=4.):
    """Path B physical worlds, shared by all actions and information clocks.

    Return parallel vectors of emergence, entry and exit times. Keep each
    crossing window intact even if the ego rollout ends during the crossing.
    """
    if not isfinite(horizon_s) or horizon_s <= 0.:
        raise ValueError("expected positive horizon")
    grid = np.asarray(EMERGENCE_GRID_S)
    emergence = grid[grid <= horizon_s]
    enter, leave = _crossing_bounds(locus, emergence)
    return emergence, enter, leave


def hidden_time_bounds(locus, reveal_s):
    """Path A assumes immediate emergence on reveal."""
    return _crossing_bounds(locus, reveal_s)


def hidden_time_intervals(locus, reveal_s, *, emergence_intervals=None, horizon_s=inf) -> Intervals:
    """Occupancy for a union of possible emergence windows at crossing speed.

    Emergence before reveal is excluded. With no windows supplied the
    hazard starts at reveal, matching the controller's two-world comparison.
    """
    if emergence_intervals is None:
        emergence_intervals = ((reveal_s, reveal_s),)
    enter, leave = hidden_time_bounds(locus, 0.)
    windows = []
    for start, end in emergence_intervals:
        if not start <= end:
            raise ValueError("invalid emergence interval")
        start = max(start, reveal_s)
        if start <= end and isfinite(start) and start+enter <= horizon_s:
            windows.append((start+enter, min(horizon_s, end+leave)))
    return _union(windows)


def signed_time_separation(ego_intervals, hidden_intervals) -> float:
    """Closest interval gap, zero at contact and negative for overlap."""
    return min((max(a-d, c-b) for a, b in ego_intervals for c, d in hidden_intervals),
               default=inf)


def _straight_gaps(t, x, y, yaw, locus, enter, leave, length_m, width_m, return_contact):
    """Exact single visit when the path is monotone and the disc chord fixed."""
    if np.any(yaw != yaw[..., :1]):
        return None
    along = x-locus.conflict_xy[0]
    cross = y-locus.conflict_xy[1]
    if np.any(yaw):
        c, s = np.cos(yaw[..., :1]), np.sin(yaw[..., :1])
        along, cross = c*along+s*cross, c*cross-s*along
    if np.any(along[..., 1:] < along[..., :-1]):
        return None
    # A lateral offset can vary freely within the half-width. Outside
    # that strip it must stay constant, including which side it is on.
    r = locus.conflict_radius_m
    if not np.any(np.abs(cross) > width_m/2):
        arm = r*r
    else:
        off = np.copysign(np.maximum(np.abs(cross)-width_m/2, 0.), cross)
        if np.any(off != off[..., :1]):
            return None
        arm = r*r-off[..., 0]**2
    span = length_m/2 + np.sqrt(np.maximum(0., arm))
    visits = (arm >= 0.) & (along[..., 0] <= span) & (along[..., -1] >= -span)
    if not visits.any():
        empty = np.full(along.shape[:-1] + (enter.shape[-1],), np.inf)
        return (empty, empty) if return_contact else empty
    # A plateau on either boundary is occupied in full. The exit is
    # therefore the last equality before the first strictly greater point.
    first = (along >= -span[..., None]).argmax(axis=-1)
    after = (along > span[..., None]).argmax(axis=-1)
    k = np.stack((first, after), axis=-1)
    j = np.maximum(k-1, 0)
    lo = np.take_along_axis(along, j, axis=-1)
    hi = np.take_along_axis(along, k, axis=-1)
    targets = np.stack((-span, span), axis=-1)
    part = np.divide(targets-lo, hi-lo, out=np.zeros_like(lo), where=hi > lo)
    crossings = t[j] + part*(t[k]-t[j])
    start = crossings[..., :1]
    end = np.where(after[..., None] > 0, crossings[..., 1:], t[-1])
    gaps = np.where(visits[..., None], np.maximum(start-leave, enter-end), np.inf)
    if return_contact:
        return gaps, np.where(gaps <= 0., np.maximum(start, enter), np.inf)
    return gaps


def _batch_gaps(t, x, y, yaw, locus, enter, leave, length_m, width_m, return_contact):
    """Compute ego occupancy once per trajectory, then compare all worlds."""
    t = np.asarray(t, float)
    x, y, yaw = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), yaw)
    gaps = _straight_gaps(t, x, y, yaw, locus, enter, leave, length_m, width_m, return_contact)
    if gaps is not None:
        return gaps
    rows = _contact_rows(t, x, y, yaw, locus, length_m, width_m)
    n = enter.shape[-1]
    shape = x.shape[:-1] + (n,)
    out = np.full((len(rows), n), np.inf)
    first = np.full_like(out, np.inf) if return_contact else None
    visits = [(i, lo, hi) for i, row in enumerate(rows) if row for lo, hi in _union(row)]
    if visits:
        # Each disconnected visit can independently be the first contact
        # or the closest approach, with a different answer in each world.
        indices, lo, hi = zip(*visits)
        idx = np.asarray(indices)
        a = np.broadcast_to(enter, shape).reshape(out.shape)[idx]
        b = np.broadcast_to(leave, shape).reshape(out.shape)[idx]
        start, end = np.asarray(lo)[:, None], np.asarray(hi)[:, None]
        sep = np.maximum(start-b, a-end)
        np.minimum.at(out, idx, sep)
        if return_contact:
            np.minimum.at(first, idx, np.where(sep <= 0., np.maximum(start, a), np.inf))
    return (out.reshape(shape), first.reshape(shape)) if return_contact else out.reshape(shape)


def signed_physical_gaps(t, x, y, yaw, locus, enter, leave, *, length_m=4.8, width_m=2.,
                         return_contact=False):
    """Path B signed gaps against fixed physical windows, shape (..., worlds).

    The optional first contact times have the same shape and are +inf for
    clear passes. Every trajectory is tested against every supplied window.
    """
    enter, leave = np.asarray(enter, float), np.asarray(leave, float)
    if (enter.ndim != 1 or enter.shape != leave.shape or not np.isfinite(leave).all()
            or not np.all((0. <= enter) & (enter <= leave))):
        raise ValueError("expected parallel vectors of crossing entry and exit times")
    return _batch_gaps(t, x, y, yaw, locus, enter, leave, length_m, width_m, return_contact)


def signed_conflict_gaps(t, x, y, yaw, locus, reveal_s, *, length_m=4.8, width_m=2.,
                         return_contact=False):
    """Path A temporal separation for trajectories sharing a time grid.

    Coordinates have shape (..., T). Each row has its own causal reveal time.
    Preserve disconnected visits even if the first visit is a safe pass.
    Optionally also return first contact times (+inf for separation).
    """
    enter, leave = hidden_time_bounds(locus, np.asarray(reveal_s)[..., None])
    result = _batch_gaps(t, x, y, yaw, locus, enter, leave, length_m, width_m, return_contact)
    if return_contact:
        return result[0][..., 0], result[1][..., 0]
    return result[..., 0]
