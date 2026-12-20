"""Read-only Halos replay. Only the evaluator receives a post-intervention trajectory."""
from __future__ import annotations

from dataclasses import dataclass
import json
import operator
from pathlib import Path
import re

import numpy as np

from ..adapters.execution import Action
from ..adapters.scene import Scene
from ..layer15._compat import load_cognition

load_cognition()
from ..runtime_policy import ActionSafetyShield
from . import clopper_pearson_upper


ARMS = ("LoggedEgo", "VectorBase_ConstVel", "VectorSharedShield", "HegelDrive2D_Vector")
UNAVAILABLE = "UNAVAILABLE_IN_VECTOR_MODE"
SHIELD = ActionSafetyShield()
SCALES = (0., .25, .5, .75, .9, 1., 1.1)
OFFSETS = (-1.2, -.6, .6, 1.2)
BASE = SCALES.index(1.)
STEPS = np.arange(1, 9) * .5
PROTOCOL = dict(
    protocol_label="vectorized_kinematic_replay_eval_non_visual",
    scope="Evaluation only. No end-to-end visual transfer. Results are not directly comparable "
          "to CrashTransfer's 3DGS visual rendering metric of 18.4%.",
    online_observations="t <= t_0 only. Rig pose, speed, acceleration and yaw rate, tracked 2D "
                        "cuboids and velocities in the decision-time ego frame.",
    intervention_time_rule="First rig sample at or after 1.5 s with 4 s left, or causal TTC "
                           "<= 3 s at or after 1 s with 2 s left, whichever occurs first.",
    candidate_bank="vectorized_kinematic_bank_non_visual",
    bank_spec="8 x 0.5 s. Extrapolate logged speed and curvature. Terminal speed scales "
              "0, .25, .5, .75, .9, 1, 1.1, plus offsets +/-0.6 and +/-1.2 m at scales 1 and .75. "
              "Screen longitudinal acceleration in [-8, 3] and absolute lateral acceleration <= 3 m/s².",
    missing_feature_abstention="Only ego_speed, ego_accel, front_min_ttc, front_min_gap and "
                               "closing_speed are shared predicates. WoTE heads and unsupported "
                               "actions are UNAVAILABLE_IN_VECTOR_MODE. Abstain to VectorSharedShield "
                               "(M_00_vec). Both selectors use G_action.",
    replay_metrics="Score up to 4 s of common logged traffic at 10 Hz plus rig and track timestamps, "
                   "including t_0. Oriented-box overlap, "
                   "minimum separating-axis clearance (100 m cap), constant-velocity TTC (30 s cap), "
                   "forward displacement, and fraction of clips within bank acceleration limits. "
                   "Binomial bounds are separate exact one-sided 95% limits.",
)


def check_license(halos_dir):
    try:
        guard = json.loads((Path(halos_dir) / "EVAL_ONLY_LICENSE_GUARD.json").read_bytes())
    except (OSError, ValueError) as exc:
        raise PermissionError("Missing or invalid Halos evaluation guard") from exc
    if not isinstance(guard, dict) or guard.get("eval_only_no_training") is not True:
        raise PermissionError("Halos requires eval_only_no_training=true")


@dataclass(frozen=True)
class SceneData:
    time: np.ndarray
    pose: np.ndarray
    centroid: np.ndarray
    dims: np.ndarray
    # Each track is a time-ordered matrix of (seconds, x, y, yaw, length, width).
    tracks: tuple


def _xyz(value, *, dimensions=False):
    if isinstance(value, dict):
        keys = ("x", "y", "z") if "x" in value else ("length", "width", "height")
        value = [value[k] for k in keys]
    arr = np.asarray(value, float)
    if arr.shape != (3,) or not np.isfinite(arr).all() or (dimensions and (arr <= 0.).any()):
        raise ValueError("Invalid rig box vector")
    return arr[:2]


def _tracks(chunk, origin):
    data = chunk["tracks_data"]
    ids, poses, timestamps, labels, flags = (
        data[k] for k in ("tracks_id", "tracks_poses", "tracks_timestamps_us",
                          "tracks_label_class", "tracks_flags"))
    dims = chunk["cuboidtracks_data"]["cuboids_dims"]
    if (any(not isinstance(column, list) for column in (ids, poses, timestamps, labels, flags, dims))
            or any(len(field) != len(ids) for field in (poses, timestamps, labels, flags, dims))):
        raise ValueError("Unaligned track columns")
    groups = {}
    for key, samples, times, label, flag, sizes in zip(ids, poses, timestamps, labels, flags, dims):
        if key in (None, "") or label in (None, "") or flag is None:
            raise ValueError("Missing track identifier, label or flags")
        # Support one row per detection or a time series per track ID.
        samples = np.atleast_2d(np.asarray(samples, float))
        times = np.atleast_1d(np.asarray(times))
        sizes = np.asarray(sizes, float)
        if sizes.shape not in ((3,), (1, 3), (len(samples), 3)):
            raise ValueError("Malformed track box dimensions")
        sizes = np.broadcast_to(sizes, (len(samples), 3))
        if (samples.shape != (len(times), 7) or times.ndim != 1 or times.dtype.kind not in "iu"
                or not np.isfinite(samples).all() or not np.isfinite(sizes).all() or (sizes <= 0).any()):
            raise ValueError("Invalid track pose, timestamp or dimensions")
        q = samples[:, 3:]
        norm = np.linalg.norm(q, axis=1)
        if (norm < 1e-8).any():
            raise ValueError("Invalid track quaternion")
        x, y, z, w = (q / norm[:, None]).T
        yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        rows = np.column_stack(((times.astype(np.int64)-origin)*1e-6, samples[:, :2], yaw, sizes[:, :2]))
        groups.setdefault(str(key), []).append(rows)
    tracks = []
    for key in sorted(groups):
        track = np.concatenate(groups[key])
        track = track[np.argsort(track[:, 0])]
        if (np.diff(track[:, 0]) <= 0).any():
            raise ValueError("Duplicate track timestamp")
        tracks.append(track)
    return tuple(tracks)


def load_scene(halos_dir, artifact_uuid):
    check_license(halos_dir)
    root = Path(halos_dir).resolve()
    if not artifact_uuid or Path(artifact_uuid).name != artifact_uuid or artifact_uuid == "..":
        raise ValueError("Invalid artifact UUID")
    scene = root / "releases" / "26.12" / "scenes" / artifact_uuid

    def read(name):
        path = (scene / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Scene outside Halos release")
        return json.loads(path.read_bytes())

    rig = read("rig_trajectories.json")["rig_trajectories"][0]
    bbox = rig["rig_bbox"]
    center, dims = _xyz(bbox["centroid"]), _xyz(bbox["dim"], dimensions=True)
    matrices = np.asarray(rig["T_rig_worlds"], float)
    times = np.asarray(rig["T_rig_world_timestamps_us"])
    if times.ndim != 1 or len(times) < 3:
        raise ValueError("Short rig sequence")
    if (times.dtype.kind not in "iu" or matrices.shape != (len(times), 4, 4)
            or not np.isfinite(matrices).all()
            or not np.allclose(matrices[:, 3], (0., 0., 0., 1.), atol=1e-5)):
        raise ValueError("Invalid rig geometry or timestamps")
    rot = matrices[:, :3, :3]
    if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-4) or (np.linalg.det(rot) <= 0).any():
        raise ValueError("Invalid rig rotation")
    times = times.astype(np.int64)
    if (np.diff(times) <= 0).any():
        raise ValueError("Non-increasing rig timestamps")
    yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    pose = np.column_stack((matrices[:, :2, 3], yaw))
    chunks = read("sequence_tracks.json")
    if not isinstance(chunks, dict) or not chunks:
        raise ValueError("Missing tracks chunk")
    return SceneData((times-times[0])*1e-6, pose, center, dims,
                     _tracks(next(iter(chunks.values())), times[0]))


def _axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), -2)


def _box_risk(delta, rel_velocity, axes, radii):
    """Swept separating-axis test with constant headings, vectorized over box pairs."""
    normals = axes.reshape(-1, 4, 2)
    half = (np.abs(normals @ normals.transpose(0, 2, 1)) * radii[:, None, :]).sum(axis=-1)
    center = np.einsum("nij,nj->ni", normals, delta)
    rate = np.einsum("nij,nj->ni", normals, rel_velocity)
    margin = np.abs(center) - half
    moving = np.abs(rate) > 1e-10
    denom = np.where(moving, rate, 1.)
    a, b = (-half-center)/denom, (half-center)/denom
    start = np.maximum(0., np.where(moving, np.minimum(a, b), -np.inf).max(axis=1))
    stop = np.where(moving, np.maximum(a, b), np.where(margin > 0., -np.inf, np.inf)).min(axis=1)
    return margin.max(axis=1), np.where(start <= stop, start, np.inf)


def _observe(scene, i):
    t = scene.time[i]
    pose = scene.pose[i]
    dt = np.diff(scene.time[max(0, i-2):i+1])
    dp = np.diff(scene.pose[max(0, i-2):i+1], axis=0)
    v = np.linalg.norm(dp[:, :2], axis=1) / dt
    speed = float(v[-1])
    accel = float((v[-1]-v[0]) / dt.mean())
    yaw_rate = float(np.arctan2(np.sin(dp[-1, 2]), np.cos(dp[-1, 2])) / dt[-1])
    axes = _axes(pose[2])
    obstacles = []
    for track in scene.tracks:
        j = track[:, 0].searchsorted(t, side="right") - 1
        if j < 0 or t-track[j, 0] > .5:
            continue
        current = track[j]
        velocity = np.zeros(2)
        if j:
            velocity = (current[1:3]-track[j-1, 1:3])/(current[0]-track[j-1, 0])
        xy = current[1:3] + (t-current[0])*velocity
        obstacles.append([*(axes @ (xy-pose[:2])-scene.centroid), current[3]-pose[2],
                          *current[4:], *(axes @ velocity)])
    front = rear = None
    front_speed = rear_speed = closing = 0.
    ttc = front_ttc = 30.
    lateral = 3.
    if obstacles:
        objects = np.asarray(obstacles)
        peer = _axes(objects[:, 2])
        both = np.concatenate((np.broadcast_to(np.eye(2), peer.shape), peer), axis=1)
        radii = np.column_stack((np.tile(scene.dims, (len(peer), 1)), objects[:, 3:5])) / 2
        _, times = _box_risk(objects[:, :2], objects[:, 5:] - (speed, 0.), both, radii)
        ttc = min(ttc, float(times.min()))
        gaps = np.abs(objects[:, :2]) - scene.dims/2 - np.einsum(
            "nji,nj->ni", np.abs(peer), objects[:, 3:5]/2)
        for obj, gap, when in zip(objects, gaps, times):
            if gap[1] > 0.:
                if gap[0] < 15.:
                    lateral = min(lateral, float(gap[1]))
                continue
            distance = max(0., float(gap[0]))
            if obj[0] >= 0.:
                front_ttc = min(front_ttc, float(when))
                if front is None or distance < front:
                    front, front_speed = distance, max(0., float(obj[5]))
                    closing = speed - float(obj[5])
            elif rear is None or distance < rear:
                rear, rear_speed = distance, max(0., float(obj[5]))
    features = dict(ego_speed=speed, ego_accel=accel, yaw_rate=yaw_rate, causal_ttc=ttc,
                    front_min_ttc=front_ttc, front_min_gap=100. if front is None else front,
                    closing_speed=closing)
    return features, Scene(speed, front, rear, front_speed, rear_speed, lateral, float(t))


def _intervene(scene):
    for i in range(1, len(scene.time)):
        t = scene.time[i]
        remaining = scene.time[-1] - t
        if t < 1. or remaining < 2.-1e-9:
            continue
        features, observation = _observe(scene, i)
        if (t >= 1.5 and remaining >= 4.-1e-9) or features["causal_ttc"] <= 3.:
            return i, features, observation
    raise ValueError("Insufficient horizon at causal intervention")


def _comfortable(paths, speed, dt=.5):
    delta = np.diff(paths, axis=-2, prepend=np.zeros_like(paths[..., :1, :]))
    speeds = np.linalg.norm(delta[..., :2], axis=-1)/dt
    accel = np.diff(speeds, axis=-1, prepend=speed)/dt
    lateral = speeds * np.abs(np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2])))/dt
    return ((accel >= -8.-1e-9) & (accel <= 3.+1e-9) & (lateral <= 3.+1e-9)).all(axis=-1)


def _bank(features):
    speed = features["ego_speed"]
    if not 0. <= speed <= SHIELD.limits.max_speed:
        raise ValueError("Rig speed outside the kinematic bank")
    scales = np.array(SCALES + (1.,)*4 + (.75,)*4)
    shifts = np.array((0.,)*7 + OFFSETS*2)
    acc = np.clip((scales-1)*speed/4., -8., min(3., (SHIELD.limits.max_speed-speed)/4.))
    arc = speed*STEPS + .5*acc[:, None]*STEPS**2
    curvature = np.full(len(acc), features["yaw_rate"]/speed if speed > .1 else 0.)
    # Reduce bend and lateral shift together when a requested primitive exceeds the
    # sampled envelope. Keep the 15 fixed slots even when some coincide at rest.
    shifts *= min(1., speed)
    u = STEPS/4.
    for _ in range(24):
        angle = arc * curvature[:, None]
        shift = shifts[:, None]*(u*u*(3.-2.*u))
        x = arc*np.sinc(angle/np.pi) - shift*np.sin(angle)
        y = arc*np.sinc(angle/(2.*np.pi))*np.sin(angle/2.) + shift*np.cos(angle)
        heading = np.arctan2(np.diff(y, prepend=0.), np.diff(x, prepend=0.))
        paths = np.stack((x, y, heading), axis=-1)
        invalid = ~_comfortable(paths, speed)
        if not invalid.any():
            actions = [Action(str(i), float(a), float(d), 4.) for i, (a, d) in enumerate(zip(acc, shifts))]
            return paths, actions
        curvature[invalid] *= .5
        shifts[invalid] *= .5
    raise ValueError("No feasible kinematic bank")


def candidate_bank(features):
    return _bank(features)[0]


_SHARED = {"ego_speed", "ego_accel", "front_min_ttc", "front_min_gap", "closing_speed"}
_OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_EXPRESSION = re.compile(r"(?:public\.)?(\w+)\s*(<=|>=|<|>)\s*([-+0-9.eE]+)")


def _shared_key(name):
    return {"speed": "ego_speed", "accel": "ego_accel"}.get(name, name)


def _rules(policy):
    # In E8, keys are sensor channels. Expression slots alone are ambiguous,
    # e.g. public.front_gap is actually top_nc on the WoTE chart.
    if "regimes" in policy:
        policy = policy["regimes"]["A1"]["audit"]["D"]
    elif "tree_D" in policy:
        policy = policy["tree_D"]
    predicates = policy.get("selected", policy.get("predicates"))
    if isinstance(predicates, dict):
        predicates = [dict(spec, feature=key) if isinstance(spec, dict)
                      else dict(feature=key, expression=spec) for key, spec in predicates.items()]
    if not isinstance(predicates, list):
        raise ValueError("Expected frozen D predicates")
    rules = []
    for spec in predicates:
        if isinstance(spec, str):
            spec = dict(feature=spec)
        name = spec.get("feature", spec.get("name"))
        if not isinstance(name, str) or not name:
            raise ValueError("Invalid predicate name")
        key, op, threshold = _shared_key(name), spec.get("op"), spec.get("threshold")
        if "expression" in spec:
            match = _EXPRESSION.fullmatch(str(spec["expression"]).strip())
            if match is None or _shared_key(match[1]) != key:
                key = None
            else:
                op, threshold = match[2], float(match[3])
        if (key not in _SHARED or op not in _OPS or not isinstance(threshold, (int, float))
                or not np.isfinite(threshold)):
            key = None
        rules.append((name, key, op, threshold, spec.get("action")))
    return rules, policy.get("decisions", {})


def predicate_status(policy):
    rules, _ = _rules(policy)
    result = {}
    for i, (name, key, *_) in enumerate(rules):
        result[name if name not in result else f"{name}#{i}"] = "EXECUTABLE" if key else UNAVAILABLE
    return result


def _select(features, scene, actions, policy):
    # Minimum-effort shield repair, with minimum clearance deficit if no action passes.
    risk = [SHIELD.risk(action, scene) for action in actions]
    allowed = [i for i, deficit in enumerate(risk) if deficit == 0.]
    shield = min(range(len(actions)), key=lambda i: (
        risk[i], abs(actions[i].acceleration), abs(actions[i].lateral_offset), i != BASE))
    rules, decisions = _rules(policy)
    bits = tuple(_OPS[op](features[key], threshold) if key else None
                 for _, key, op, threshold, _ in rules)
    # Never coerce unavailable evidence to False or translate WoTE experts
    # into imitation scores. Require an explicit released vector action slot.
    preferred = None
    if None not in bits:
        preferred = decisions.get(str(bits))
        if preferred is None:
            preferred = next((rule[-1] for bit, rule in zip(bits, rules) if bit and rule[-1] is not None), None)
    abstained = type(preferred) is not int or preferred not in range(len(actions))
    chosen = shield if abstained or preferred not in allowed else preferred
    picks = dict(VectorBase_ConstVel=BASE, VectorSharedShield=shield, HegelDrive2D_Vector=chosen)
    return dict(selections=picks, predicate_status=predicate_status(policy), predicate_bits=bits,
                abstained=abstained, shield_veto=not abstained and chosen != preferred,
                no_feasible_action=not allowed)


def _plan(scene, policy):
    i, features, observation = _intervene(scene)
    paths, actions = _bank(features)
    info = _select(features, observation, actions, policy)
    return i, paths, dict(t0=float(scene.time[i]), features=features, **info)


def decide(scene, policy):
    """Decision record without any suffix-dependent replay metrics."""
    return _plan(scene, policy)[2]


def _sample(times, poses, query):
    return np.column_stack([np.interp(query, times, np.unwrap(x) if i == 2 else x)
                            for i, x in enumerate(poses.T)])


def _traffic(scene, times):
    # Only scoring interpolates between logged detections. Never invent tracks
    # beyond their recorded lifespan.
    rows = []
    for track in scene.tracks:
        j = np.flatnonzero((times >= track[0, 0]-1e-9) & (times <= track[-1, 0]+1e-9))
        if len(j):
            states = _sample(track[:, 0], track[:, 1:], times[j])
            velocity = np.zeros((len(j), 2))
            if len(j) > 1:
                velocity[1:] = np.diff(states[:, :2], axis=0) / np.diff(times[j])[:, None]
                velocity[0] = velocity[1]
            rows.append(np.column_stack((j, states, velocity)))
    return np.concatenate(rows) if rows else np.empty((0, 8))


def _score(knots, poses, times, origin, scene, traffic, speed):
    collision, clearance, ttc = False, 100., 30.
    ego = _sample(knots, poses, times)
    control = _sample(knots, poses, STEPS[STEPS <= times[-1]+1e-9])
    if len(traffic):
        world_axes = _axes(ego[:, 2]+origin[2])
        center = ego[:, :2] @ _axes(origin[2]) + origin[:2] + scene.centroid @ world_axes
        velocity = np.diff(center, axis=0) / np.diff(times)[:, None]
        velocity = np.vstack((velocity[0], velocity))
        j = traffic[:, 0].astype(int)
        axes = np.concatenate((world_axes[j], _axes(traffic[:, 3])), axis=1)
        radii = np.column_stack((np.tile(scene.dims, (len(j), 1)), traffic[:, 4:6])) / 2
        gap, when = _box_risk(traffic[:, 1:3]-center[j], traffic[:, 6:]-velocity[j], axes, radii)
        collision = bool((gap <= 0.).any())
        clearance, ttc = max(0., min(clearance, float(gap.min()))), min(ttc, float(when.min()))
    return dict(collision=collision, min_clearance_m=clearance, min_ttc_s=ttc,
                progress_m=float(ego[-1, 0]), comfort=bool(_comfortable(control, speed)))


def evaluate_scene(scene, policy):
    """Score four arms against identical exogenous traffic after freezing both selections."""
    i, paths, decision = _plan(scene, policy)
    start = scene.time[i]
    horizon = min(4., scene.time[-1]-start)
    # Keep off-grid detections, including a track observed for one frame only.
    # Sorting the joint grid happens strictly after the decision.
    grid = np.linspace(start, start+horizon, int(np.ceil(horizon * 10))+1)
    knots = np.concatenate([grid, scene.time[i:], *(t[:, 0] for t in scene.tracks)])
    knots = np.sort(knots[(knots >= start) & (knots <= start+horizon)])
    knots = knots[np.r_[True, np.diff(knots) > 1e-9]]
    times = knots - start
    traffic = _traffic(scene, knots)
    origin = scene.pose[i]
    # Preserve the original rig knots, including motion between 0.5 s controls.
    logged = scene.pose[i:] - origin
    logged[:, :2] = logged[:, :2] @ _axes(origin[2]).T
    arms = {"LoggedEgo": (scene.time[i:]-start, logged)}
    for name, j in decision["selections"].items():
        arms[name] = np.r_[0., STEPS], np.vstack((np.zeros(3), paths[j]))
    scores = {k: _score(knots, poses, times, origin, scene, traffic, decision["features"]["ego_speed"])
              for k, (knots, poses) in arms.items()}
    return dict(decision, horizon_s=horizon, arms=scores)


def _aggregate(rows, status):
    valid = [r for r in rows if "arms" in r]
    n = len(valid)
    summaries = {}
    for arm in ARMS:
        scores = [r["arms"][arm] for r in valid]
        k = sum(s["collision"] for s in scores)
        averages = {key: sum(s[key] for s in scores)/n if n else None
                    for key in ("min_clearance_m", "min_ttc_s", "progress_m", "comfort")}
        summaries[arm] = dict(collisions=k, collision_rate=k/n if n else None,
                              collision_lcb95=1.-clopper_pearson_upper(n-k, n) if n else None,
                              collision_ucb95=clopper_pearson_upper(k, n), **averages)
    executable = sum(s == "EXECUTABLE" for s in status.values())
    abstentions = sum(r["abstained"] for r in valid)
    return dict(n_total=len(rows), n_evaluated=n, n_excluded=len(rows)-n,
                predicate_count=len(status), executable_predicates=executable,
                predicate_coverage=executable/len(status) if status else None,
                abstention_count=abstentions, abstention_rate=abstentions/n if n else None,
                shield_veto_count=sum(r["shield_veto"] for r in valid),
                no_feasible_action_count=sum(r["no_feasible_action"] for r in valid), arms=summaries)


def summarize(rows, status):
    tags = sorted({tag for row in rows for tag in row["scenario_tags"]})
    return dict(**_aggregate(rows, status), predicate_status=status,
                exclusions=[r for r in rows if "arms" not in r],
                by_scenario_tag={tag: _aggregate([r for r in rows if tag in r["scenario_tags"]], status)
                                 for tag in tags})
