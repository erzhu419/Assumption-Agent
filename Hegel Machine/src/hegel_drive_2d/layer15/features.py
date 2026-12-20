"""Pre-decision NAVSIM measurements and a separate WoTE candidate interface."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import atan2, cos, hypot, sin

import numpy as np

from ..adapters.execution import Action, KinematicLimits


HEADS = ("nc", "dac", "ep", "ttc", "comfort")
WOTE = ("all_trajectory", "final_rewards", "im_rewards", "sim_rewards", "ego_status")
DT = .5
GAP_CAP = 100.
TTC_CAP = 30.


def deployable_shortlist(final_rewards, sim_rewards, k=15):
    """Interleave stable final, NC and EP ranks, then append every A2 proposal."""
    fr = np.asarray(final_rewards, dtype=float)
    sim = np.asarray(sim_rewards, dtype=float)
    if not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("Expected a nonnegative integer shortlist size")
    limit = min(k, 256)
    if (fr.ndim != 1 or len(fr) < limit or sim.shape != (len(fr), 5)
            or not np.isfinite(fr).all() or not np.isfinite(sim).all()):
        raise ValueError("Expected aligned finite WoTE heads with enough base candidates")
    # A stable final-reward sort puts the native argmax first, even on ties.
    orders = [np.argsort(-head, kind="stable") for head in (fr[:256], sim[:256, 0], sim[:256, 2])]
    chosen = {}
    for index in np.column_stack(orders).flat:
        if len(chosen) == limit:
            break
        chosen[index] = None
    return np.concatenate((np.fromiter(chosen, dtype=np.int64), np.arange(256, len(fr), dtype=np.int64)))


def _profile(poses, speed):
    delta = np.diff(poses, axis=1, prepend=np.zeros((len(poses), 1, 3)))
    distances = np.hypot(delta[..., 0], delta[..., 1])
    velocities = distances / DT
    accel = np.diff(velocities, axis=1, prepend=speed) / DT
    turns = np.abs(np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2])))
    return dict(speed_end=velocities[:, -1], peak_decel=np.maximum(0., -accel.min(axis=1)),
                max_lat_offset=np.abs(poses[..., 1]).max(axis=1),
                curvature=(turns / np.maximum(distances, .1)).max(axis=1))


def extract_deployable_wote_features(all_trajectory, final_rewards, im_rewards, sim_rewards, ego_status):
    """WoTE status_feature is command[4], vx, vy, ax, ay in the ego frame.

    Yaw is the velocity bearing. Its derivative estimates turn rate when moving.
    Neither quantity requires a map or an absolute heading.
    """
    poses, reward, im, sim, status = arrays = tuple(
        np.asarray(a, dtype=float) for a in
        (all_trajectory, final_rewards, im_rewards, sim_rewards, ego_status))
    n = len(poses)
    if (n < 2 or poses.shape != (n, 8, 3) or reward.shape != (n,) or im.shape != (n,)
            or sim.shape != (n, 5) or status.shape != (8,)
            or not all(np.isfinite(a).all() for a in arrays)):
        raise ValueError("Invalid WoTE features")
    vx, vy, ax, ay = status[4:]
    speed = hypot(vx, vy)
    profile = _profile(poses, speed)
    order = np.argsort(-reward, kind="stable")
    top = order[0]
    nc, dac, ep, ttc, comfort = sim.T
    pdm_hat = nc * dac * (5.0 * ep + 5.0 * ttc + 2.0 * comfort) / 12.0
    dist_base = np.linalg.norm(poses[:, :, :2] - poses[top, None, :, :2], axis=-1).mean(axis=-1)
    safe_ep = np.where((nc >= .9) & (dac >= .9), ep, -1.)
    probabilities = np.exp(reward[order[:16]] - reward[top])
    probabilities /= probabilities.sum()
    safety = np.minimum.reduce((nc, dac, ttc))
    # Compare normalized preferences on a common scale across the anchor set.
    utility = sim.mean(axis=1)
    disagreement = np.abs(im / max(im.sum(), 1e-12) - utility / max(utility.sum(), 1e-12))
    brake = safety[profile["speed_end"] < speed - 1.]
    coast = safety[np.abs(profile["speed_end"] - speed) <= 1.]
    scene = dict(speed=speed, accel=float(ax), yaw=atan2(vy, vx),
                 yaw_rate=float((vx * ay - vy * ax) / speed**2) if speed > .1 else 0.,
                 top_pdm=float(pdm_hat[top]),
                 pdm_headroom=float(pdm_hat.max() - pdm_hat[top]),
                 dac_headroom=float(dac.max() - dac[top]),
                 nc_headroom=float(nc.max() - nc[top]),
                 ep_headroom=max(0., float(safe_ep.max()) - float(ep[top])),
                 safe_fraction=float(np.mean(safety >= .9)),
                 entropy=float(-probabilities @ np.log(np.maximum(probabilities, 1e-30))),
                 score_gap=float(reward[top] - reward[order[1]]),
                 brake_spread=float(brake.mean() - coast.mean()) if brake.size and coast.size else 0.,
                 disagreement=float(.5 * disagreement.sum()))
    scene.update({f"command_{i}": float(status[i]) for i in range(4)})
    candidate = dict(profile, final_reward=reward, im_reward=im, safety=safety,
                     x_end_rel=poses[:, -1, 0] - poses[top, -1, 0],
                     pdm_hat=pdm_hat, dist_base=dist_base, disagreement=disagreement, expanded=np.zeros(n))
    for i, name in enumerate(HEADS):
        scene["top_" + name] = float(sim[top, i])
        candidate[name] = sim[:, i]
        candidate["margin_" + name] = sim[:, i] - sim[top, i]
    return {"scene": scene, "candidate": candidate}


def _expansions(anchors, speed):
    """Resample along each path, then check the realized motion at every interval."""
    limits = KinematicLimits()
    # Clock slowdown, braking to rest, and a smooth shift on either side of the path.
    changes = (Action("slow", 0., duration=4.), Action("brake", -2., duration=4.),
               Action("left", 0., .6, 4.), Action("right", 0., -.6, 4.))
    if not all(limits.feasible(speed, change) for change in changes):
        return np.empty((0, 8, 3), np.float32), np.empty(0, int)
    t = np.arange(9) * DT
    moving = np.minimum(t, speed / -changes[1].acceleration)
    brake = speed * moving + .5 * changes[1].acceleration * moving**2
    paths, parents = [], []
    for i, anchor in enumerate(anchors):
        xy = np.vstack(([0., 0.], anchor[:, :2]))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if arc[-1] < .1:
            continue
        # Slow the clock continuously from 1x to 0.6x without a speed discontinuity.
        slow = np.interp(t - .05 * t**2, t, arc)
        dist = np.stack((slow, np.minimum(brake, arc), arc, arc))
        coords = np.stack([np.interp(dist, arc, axis) for axis in xy.T], axis=-1)
        u = arc / arc[-1]
        normal = np.column_stack((-np.sin(anchor[:, 2]), np.cos(anchor[:, 2])))
        for k in (2, 3):
            shift = changes[k].lateral_offset * u[1:]**2 * (3 - 2 * u[1:])
            coords[k, 1:] += shift[:, None] * normal
        keep = np.any(np.abs(coords - xy) > 1e-5, axis=(1, 2))
        if arc[-1] < 3.:
            keep[2:] = False
        paths.extend(coords[keep])
        parents.extend([i] * int(keep.sum()))
    if not paths:
        return np.empty((0, 8, 3), np.float32), np.empty(0, int)
    xy = np.asarray(paths, dtype=np.float32)
    velocity = np.diff(xy.astype(float), axis=1) / DT
    vx, vy = velocity[..., 0], velocity[..., 1]
    speeds = np.hypot(vx, vy)
    accel = np.diff(speeds, axis=1, prepend=speed) / DT
    # During a stop, preserve the last moving heading instead of snapping to zero.
    angle = np.arctan2(vy, vx)
    for k in range(8):
        angle[:, k] = np.where(speeds[:, k] > 1e-4, angle[:, k], angle[:, k - 1] if k else 0.)
    turns = np.abs(np.diff(np.unwrap(angle, axis=1), axis=1, prepend=0.))
    lateral = turns * speeds / DT
    valid = np.all((speeds <= limits.max_speed) & (accel >= -limits.max_braking)
                   & (accel <= limits.max_acceleration) & (lateral <= limits.max_lateral_acceleration)
                   & (turns < np.pi / 2), axis=1)
    poses = np.concatenate((xy[:, 1:], angle[:, :, None]), axis=2).astype(np.float32)
    return poses[valid], np.asarray(parents)[valid]


def expand_a2_candidates(base_trajectories, ego_speed):
    """Return only feasible A2 additions for the supplied top anchors, shape (N, 8, 3)."""
    anchors = np.asarray(base_trajectories, dtype=float)
    if anchors.ndim != 3 or anchors.shape[1:] != (8, 3) or not np.isfinite(anchors).all():
        raise ValueError("Expected finite (N, 8, 3) anchors")
    return _expansions(anchors, float(ego_speed))[0]


def build_candidate_bank(all_trajectory, final_rewards, im_rewards, sim_rewards, ego_status, regime="A1"):
    """Return poses, original anchor IDs and features aligned on one candidate axis.

    Extensions inherit only their parent's WoTE predictions. The expanded flag
    distinguishes these proxies, and every motion feature is recomputed.
    """
    if regime not in ("A1", "A2"):
        raise ValueError("Expected A1 or A2")
    features = extract_deployable_wote_features(all_trajectory, final_rewards, im_rewards,
                                               sim_rewards, ego_status)
    poses = np.asarray(all_trajectory)
    parents = np.arange(len(poses))
    if regime == "A2":
        rewards = np.asarray(final_rewards)[:256]
        top = int(rewards.argmax())
        anchors = np.argsort(-rewards, kind="stable")[:4]
        speed = features["scene"]["speed"]
        additions, source = _expansions(poses[anchors].astype(float), speed)
        if len(additions):
            parents = np.r_[parents, anchors[source]]
            candidate = {name: values[parents] for name, values in features["candidate"].items()}
            motion = additions.astype(float)
            for name, values in _profile(motion, speed).items():
                candidate[name][len(poses):] = values
            candidate["dist_base"][len(poses):] = np.linalg.norm(
                motion[:, :, :2] - poses[top, None, :, :2], axis=-1).mean(axis=-1)
            candidate["x_end_rel"][len(poses):] = motion[:, -1, 0] - poses[top, -1, 0]
            candidate["expanded"][len(poses):] = 1.
            features["candidate"] = candidate
            poses = np.concatenate((poses, additions))
    return poses, parents, features


def field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


@dataclass(frozen=True, repr=False)
class _Prefix:
    """Restrict all root reads to a frozen allowlist before any feature computation."""

    _cache: object
    allowed = frozenset(("ego_state", "current_tracked_objects", "past_detections_tracks",
                         "drivable_area_map", "centerline", "route_lane_ids"))

    def __getattr__(self, name):
        if name not in self.allowed:
            raise RuntimeError(f"Denied non-prefix MetricCache field {name}")
        return field(self._cache, name)


def _pose(pose):
    if isinstance(pose, (tuple, list, np.ndarray)):
        return float(pose[0]), float(pose[1]), float(pose[2]) if len(pose) > 2 else 0.
    return tuple(float(field(pose, name, 0.)) for name in ("x", "y", "heading"))


def initial_ego(ego_state):
    """Return global rear-axle x, y, heading and speed in SI units."""
    if ego_state is None:
        raise ValueError("Missing ego state")
    pose = field(ego_state, "rear_axle", field(ego_state, "center", ego_state))
    dynamic = field(ego_state, "dynamic_car_state", ego_state)
    velocity = field(dynamic, "rear_axle_velocity_2d", field(ego_state, "velocity"))
    speed = hypot(*_pose(velocity)[:2]) if velocity is not None else field(dynamic, "speed", 0.)
    return (*_pose(pose), float(speed))


@dataclass(frozen=True)
class Track:
    token: str
    x: float
    y: float
    heading: float
    vx: float
    vy: float
    length: float
    width: float
    kind: str


def _objects(detections):
    # MetricCache stores [DetectionsTracks] -> TrackedObjects -> list of objects.
    nested = field(detections, "tracked_objects")
    if nested is not None:
        yield from _objects(nested)
    elif isinstance(detections, (list, tuple, np.ndarray)):
        for item in detections:
            yield from _objects(item)
    elif detections is not None:
        yield detections


def tracks(detections):
    """Flatten a single frame while retaining global positions and velocity vectors."""
    result = []
    for item in _objects(detections):
        box = field(item, "box", item)
        center = field(box, "center", field(item, "center", item))
        velocity = field(item, "velocity")
        vx, vy = (_pose(velocity)[:2] if velocity is not None
                  else (float(field(item, "vx", 0.)), float(field(item, "vy", 0.))))
        typ = field(item, "tracked_object_type", field(item, "type", field(item, "kind", "vehicle")))
        name = str(field(typ, "name", typ)).lower().split(".")[-1]
        if name in {"pedestrian", "bicycle", "cyclist", "vru", "motorcycle"}:
            kind = "vru"
        elif name in {"vehicle", "car", "truck", "bus"}:
            kind = "vehicle"
        else:
            kind = "static"
        token = field(item, "track_token", field(item, "token", field(item, "id", "")))
        result.append(Track(str(token or ""), *_pose(center), vx, vy,
                            float(field(box, "length", 4.5 if kind == "vehicle" else .6)),
                            float(field(box, "width", 1.8 if kind == "vehicle" else .6)), kind))
    return tuple(result)


def _road(prefix, x, y, c, s, front, rear, half_width):
    """Sample both shoulders every 25 cm at the front, axle and tail."""
    centerline = prefix.centerline
    points = field(centerline, "discrete_path", centerline)
    offset = 0.
    if isinstance(points, (list, tuple, np.ndarray)) and len(points):
        path = np.array([_pose(p)[:2] for p in points]) - [x, y]
        segment = np.diff(path, axis=0, append=path[-1:])
        projection = -(path * segment).sum(axis=1) / np.maximum(1e-12, (segment**2).sum(axis=1))
        offset = np.linalg.norm(path + segment * np.clip(projection, 0., 1.)[:, None], axis=1).min()
    area, route = prefix.drivable_area_map, prefix.route_lane_ids
    test = field(area, "points_in_polygons")
    if test is None:
        return dict(drivable_clearance=0., map_known=0., on_route=0., centerline_offset=float(offset))
    distances = np.arange(0., 10.25, .25)
    u, v = np.meshgrid([0., front, -rear], np.r_[distances, -distances])
    probes = np.column_stack(((x + c * u - s * v).ravel(), (y + s * u + c * v).ravel()))
    inside = np.asarray(test(probes), dtype=bool).reshape(-1, len(probes))
    valid = inside.any(axis=0).reshape(2, -1, 3).all(axis=(0, 2))
    clearance = max(0., np.cumprod(valid).sum() - 1.) * .25 - half_width
    lanes = set(route) if route is not None else set()
    on_route = any(here and token in lanes for here, token in zip(inside[:, 0], field(area, "tokens", ())))
    return dict(drivable_clearance=float(clearance), map_known=1., on_route=float(on_route),
                centerline_offset=float(offset))


def _ttc(gap, closing):
    return min(TTC_CAP, gap / closing) if closing > 0. and gap < GAP_CAP else TTC_CAP


def extract_gt_predecision_features(metric_cache):
    """Measure footprint gaps and constant-velocity conflicts from current and past frames."""
    prefix = _Prefix(metric_cache)
    ego = prefix.ego_state
    x, y, heading, speed = initial_ego(ego)
    c, s = cos(heading), sin(heading)
    params = field(field(ego, "car_footprint"), "vehicle_parameters")
    front, rear = field(params, "front_length", 4.05), field(params, "rear_length", 1.13)
    half_width = field(params, "width", 2.30) / 2
    out = _road(prefix, x, y, c, s, front, rear, half_width)
    out.update(speed=speed, front_gap=GAP_CAP, rear_gap=GAP_CAP, lateral_clearance=GAP_CAP,
               front_speed=0., rear_speed=0., front_closing=0., rear_closing=0.,
               vru_front_gap=GAP_CAP, vru_rear_gap=GAP_CAP, vru_lateral_gap=GAP_CAP,
               vru_front_closing=0., vru_rear_closing=0., vru_lateral_closing=0.,
               crossing_ttc=TTC_CAP, static_occluder_gap=GAP_CAP, dynamic_occluder_gap=GAP_CAP,
               lead_decel=0., lateral_closing=0.)
    past = prefix.past_detections_tracks
    previous = {p.token: p for p in tracks(past[-1]) if p.token} if past is not None and len(past) else {}
    for p in tracks(prefix.current_tracked_objects):
        dx, dy = p.x - x, p.y - y
        u, v = c * dx + s * dy, c * dy - s * dx
        vx, vy = c * p.vx + s * p.vy, c * p.vy - s * p.vx
        a, b = abs(cos(p.heading - heading)), abs(sin(p.heading - heading))
        half = (a * p.length + b * p.width) / 2
        lateral = max(0., abs(v) - (b * p.length + a * p.width) / 2 - half_width)
        gap = max(0., abs(u) - half - (front if u >= 0 else rear))
        if u >= 0. and lateral <= 4. and (p.width >= 1. or p.length >= 2.):
            key = "static_occluder_gap" if p.kind == "static" else "dynamic_occluder_gap"
            out[key] = min(out[key], gap)
        if p.kind == "static":
            continue
        old = previous.get(p.token)
        if lateral > 0. and gap < 15.:
            key = "vru_lateral_gap" if p.kind == "vru" else "lateral_clearance"
            if key == "vru_lateral_gap" and lateral < out[key]:
                out["vru_lateral_closing"] = -vy if v > 0. else vy
            out[key] = min(out[key], lateral)
            if old is not None:
                past_v = c * (old.y - y) - s * (old.x - x)
                out["lateral_closing"] = max(out["lateral_closing"], (abs(past_v) - abs(v)) / DT)
        if lateral > 0. and v * vy < 0.:
            crossing = lateral / abs(vy)
            along = u + (vx - speed) * crossing
            if -rear - half <= along <= front + half:
                out["crossing_ttc"] = min(out["crossing_ttc"], crossing)
        if lateral > .5:
            continue
        side = "front" if u >= 0. else "rear"
        closing = speed - vx if u >= 0. else vx - speed
        if p.kind == "vru":
            key = f"vru_{side}_gap"
            if gap < out[key]:
                out[key] = gap
                out[f"vru_{side}_closing"] = closing
        elif gap < out[side + "_gap"]:
            out[side + "_gap"] = gap
            out[side + "_speed"] = vx
            out[side + "_closing"] = closing
            if side == "front":
                out["lead_decel"] = (max(0., (c * old.vx + s * old.vy - vx) / DT)
                                     if old is not None else 0.)
    out["longitudinal_ttc"] = _ttc(out["front_gap"], out["front_closing"])
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Invalid pre-decision measurements")
    return out


# Controlled sensitivity levels: range sigma (m), speed sigma (m/s), dropout probability.
NOISE = {"low": (.25, .15, .05), "medium": (.75, .5, .15), "high": (2., 1., .35)}


def perturb_gt_features(gt_features, level, rng):
    """Drop related channels together. Supply a per-token seeded NumPy generator.

    Use a fixed draw order so equal seeds pair the same noise and occlusions
    across severity levels, even for empty corridors and missing tracks.
    """
    distance, velocity, dropout = NOISE["medium" if level == "med" else level]
    out = dict(gt_features)
    for key in ("front_gap", "rear_gap", "vru_front_gap", "vru_rear_gap", "vru_lateral_gap", "lateral_clearance",
                "static_occluder_gap", "dynamic_occluder_gap", "crossing_ttc"):
        cap = TTC_CAP if key == "crossing_ttc" else GAP_CAP
        sigma = distance / max(1., out["speed"]) if key == "crossing_ttc" else distance
        measured = float(np.clip(out[key] + rng.normal(0., sigma), 0., cap))
        if rng.random() < dropout or out[key] >= cap:
            measured = cap
        out[key] = measured
        closing = key.removesuffix("_gap") + "_closing"
        if closing in out:
            rate = out[closing] + rng.normal(0., velocity)
            out[closing] = rate if measured < cap else 0.
    for side, sign in (("front", -1), ("rear", 1)):
        speed = out["speed"] + sign * out[side + "_closing"]
        out[side + "_speed"] = speed if out[side + "_gap"] < GAP_CAP else 0.
    decel = max(0., out["lead_decel"] + rng.normal(0., velocity / DT))
    out["lead_decel"] = decel if out["front_gap"] < GAP_CAP else 0.
    out["longitudinal_ttc"] = _ttc(out["front_gap"], out["front_closing"])
    lateral = max(0., out["lateral_closing"] + rng.normal(0., velocity))
    out["lateral_closing"] = lateral if min(out["vru_lateral_gap"], out["lateral_clearance"]) < GAP_CAP else 0.
    if out["map_known"]:
        out["drivable_clearance"] += rng.normal(0., distance)
        out["centerline_offset"] = max(0., out["centerline_offset"] + rng.normal(0., .5 * distance))
    return out
