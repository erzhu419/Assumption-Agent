"""Offline paired DEV audit of post-distinction recovery on the frozen V5 prefix.

Only scan_clearance processes the online evidence. Twin comparisons, geometry
from snapshots and costs against B0 are independent offline checks. Decision t
sees the current ego and the *delivered* front channel. Its command cannot
affect speed before t + FIFO + 1 in the specified recovery model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import gzip
from hashlib import sha256
import math
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import unquote

from . import tree_telemetry as telemetry
from .canonical import canonical_digest
from .causal_frontier_o2 import ACCEL, BRAKE, FIFO, SLEW, _ramp_limit, _rear
from .firewall import assert_no_forbidden_eval_path
from .ipc_protocol import decode_msg, encode_msg, validate_step
from .receipts import ActuationFIFOV4
from .tree_telemetry import DT

SCHEMA = "v5-causal-recovery-audit/1"
REQUIRED_RECOVERY = 0.052301909185
PREHISTORY, HORIZON, DEADLINE = 70, 157, 310
WORLDS = ("N", "E", "R", "E_R")
ARMS = ("B0", "B0_emg", "V4.2", "V5_full")
DEV = "dev_criticality"
MANIFEST = "a1c9deb2bf6e785794e9cf50afb260db050545b6aaa2bdfd612a9a8188a62575"
# Ordered identities from the published DEV-only O2 v2 ledger.
PANEL_DIGEST = "33a55a822e287bde131b58af2d3cdada9502d015e77103df6445c20503f3cd70"
TURN12 = "a7c6ba678401ce7281c5eb985a811c9f35a2db5b"
TURN15 = "ecf3dc706b33b43cca779c25efa309104ed90ff5"

# Digests of the *entire* frozen seal.sources maps (49 and 54 entries).
# Only this exact field can contain source names such as selection_v4.py.
SOURCE_HASHES = {
    TURN12: "7aecbe89b3d69afd5573ffbfd09cb5bc05ace5f69036c7a693f04038b2778a4e",
    TURN15: "558f6dbe734101b496c91bd5f3da011668d746185402ab223573236e20769833",
}
# HEGEL_TREE identifies several different policies in the raw shards.
# Bind the worker settings and backend too, independently of the filename.
POLICIES = {
    TURN12: {
        "B0": "a7d8a520473c075a530e8602da2d3a61d74750acee13b8c7bb4381135081c9f7",
        "B0_emg": "65d488abab6e8330ec5a3b6a066a81ab2b91cc8b459498efc2d49af8fa92af6a",
        "V4.2": "4b7e9bba31cff72e69cdbd610555f258e13c9617789c260a66ca314f3c68faa2",
        "V5_full": "591727d6c7312ecec5add9812d43ebb43948d01ac47c5b4fd45aa6758edae6f8",
        "empty_v3_T1": "7de4bb2c0029b1c91ae1c62ba4541d247c82457b9f9855c639bf623bb8660e96",
        "V5_mem": "8e2a5cfceb52ac6c88b81d0e687ddb772982e2d5f7550cd3e62a79ad8f163f06",
        "V5_mem_latch": "97ec8a09056c7b3959566680e834c8f06cec6300f0e1e38658e8b65da246967f",
        "V5_phys": "990b16ba40c12909efcac89ae8220430968c578101dc3667a11efc07d20cba53",
    },
    TURN15: {
        "B0": "3f4f5a75dae62aa0ee95276c83494ce4400a80a1e2728f3f0fd48302579adaf0",
        "B0_emg": "893b40f432ba825cc3dee0c47e39b493de623c644b092e0b666b541a97d4aca4",
        "V4.2": "f1ce944c0b98e30bebc31f25554fc7f817d1f27c35b5a288309e0006f506b6a3",
        "V5_full": "94e5e36dc23878fc13fd19179aa57780729e31cc0af2b3fd41f146fe2d685b7b",
        "empty_v3_T1": "bc414eb07739dc18e511257b93881f4b48a97515284b68b2bd1db4ff3d4cb7be",
        "B5": "f524310cf94df2fabc2d655292ca631161565e8acdfbf3261c5fc56eb5b379cb",
        "R7_A": "b5f786ee55b06cd3725ca10b263e153292d5c8155b06f198fac104cf376daf7d",
    },
}
FORBIDDEN = re.compile(
    r"replication[\W_]*sealed|unopened[\W_]*confirmation|cert[\W_]*cohort|"
    r"fresh[\W_]*selection|(?:^|[\W_])(?:selection(?:[\W_]*v\d+)?|certification)(?=$|[\W_])|"
    r"town[\W_]*0*11|(?:sealed|regime)[\W_]*t(?![a-z0-9])|track[\W_]*n(?![a-z0-9])|"
    r"bench[\W_]*2[\W_]*drive[\W_]*(?:220|0\.0\.4[\W_]*val)|halos", re.I)


@lru_cache(maxsize=8192)
def _check_text(value):
    while "%" in value:
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded
    if FORBIDDEN.search(value):
        raise ValueError("FIREWALL_VIOLATION: forbidden cohort or path")


def validate_dev_path(path):
    path = Path(path)
    _check_text(str(path))
    assert_no_forbidden_eval_path(path)
    _check_text(str(path.resolve()))
    return path


def _shards(directory):
    for path in sorted(validate_dev_path(directory).iterdir()):
        validate_dev_path(path)
        if path.is_symlink():
            raise ValueError("FIREWALL_VIOLATION: symlink inside DEV archive")
        if path.is_dir():
            yield from _shards(path)
        elif (path.name.endswith((".jsonl", ".jsonl.gz")) and path.name.removesuffix(".gz")
              not in ("episode_manifest.jsonl", "decision_sidecar.jsonl", "outcome_sidecar.jsonl")):
            yield path


def _check_document(row):
    if row.get("root", {}).get("partition") != DEV or row.get("regime") not in WORLDS:
        raise ValueError("FIREWALL_VIOLATION: expected DEV-Criticality and a non-T regime")
    seal = row.get("seal", {})
    commit = seal.get("code_commit")
    if commit not in SOURCE_HASHES or canonical_digest(seal.get("sources")) != SOURCE_HASHES[commit]:
        raise ValueError("FIREWALL_VIOLATION: unrecognized frozen source inventory")
    stack = [row]
    while stack:
        record = stack.pop()
        if isinstance(record, dict):
            if record.get("partition", DEV) != DEV or record.get("regime", "N") not in WORLDS:
                raise ValueError("FIREWALL_VIOLATION: inconsistent partition or regime")
            for key, value in record.items():
                if record is seal and key == "sources":
                    continue
                _check_text(key)
                if key.endswith("_path") and isinstance(value, str):
                    validate_dev_path(value)
                if type(value) in (dict, list, str):
                    stack.append(value)
        elif isinstance(record, list):
            stack.extend(v for v in record if type(v) in (dict, list, str))
        elif len(record) != 64 or not re.fullmatch("[0-9a-f]{64}", record):
            _check_text(record)


def read_dev_episodes(paths):
    """Preflight the complete shard inventory before opening its first row."""
    for path in [validate_dev_path(p) for p in paths]:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        row = decode_msg(line)
                        _check_document(row)
                    except ValueError as error:
                        raise ValueError(f"{path}:{number}: {error}") from error
                    yield row


def _validate_episode(row, arm):
    root, run = row["root"], row["run"]
    expected = "HEGEL_TREE" if arm in ("V4.2", "V5_full") else arm
    if (row["arm"] != expected or run["config"]["arm"] != expected
            or root.get("source_manifest_digest") != MANIFEST or run["source_manifest_digest"] != MANIFEST
            or run["criticality_profile"] != root["criticality_profile"]
            or run["controller_speed_limit_mps"] != root["criticality_profile"]["ego_speed_mps"]
            or run["prehistory_s"] != 3.5 or root["prehistory_s"] != 3.5
            or run["follower_cohort"] != "continuous_gap_delayed"
            or run["versions"] != {"client": "0.9.15", "server": "0.9.15"}):
        raise ValueError("unbound archive configuration or manifest")
    if arm == "V5_full":
        for flag in ("enable_owned_revision", "enable_protective_handoff", "enable_track_memory",
                     "enable_v5_hidden_physics", "enable_v5_locus_latch", "enable_v5_unified_initiation"):
            if run["config"].get(flag) is not True or row["seal"]["settings"].get(flag) is not True:
                raise ValueError("V5_full configuration does not match the frozen policy")
    timeline, decisions = run["timeline"], run["decisions"]
    start = timeline["observation_start_frame"]
    delay = root["criticality_profile"]["obs_delay_s"]
    if (timeline.get("obs_delay_s", 0.) != delay or timeline.get("obs_delay_ticks", 0) != round(delay / DT)
            or not decisions or len(decisions) != row["metrics"]["ticks"]
            or any(d["frame"] != start + t or d["applied_frame"] != start + t + 1
                   for t, d in enumerate(decisions))):
        raise ValueError("invalid delivery or feedback clock")
    safe = not run["collisions"] and not row["metrics"]["timeout"] and all(
        row["metrics"][k] is True for k in ("completed", "legal", "script_executed", "follower_tracking_ok"))
    if row["safe"] is not safe:
        raise ValueError("contradictory safety outcome")
    if arm == "V5_full":
        ActuationFIFOV4.from_row(row).verify(decisions)
        for t, step in enumerate(decisions):
            validate_step(step["observation"], last_ns=(t - 1) * 50_000_000)
            if step["observation"]["decision_ns"] != t * 50_000_000:
                raise ValueError("non-contiguous observation clock")


def gate_verdict(strict, oracle):
    if strict >= REQUIRED_RECOVERY:
        return "PASS_TO_BOUNDED_MECHANISM"
    if oracle >= REQUIRED_RECOVERY:
        return "ORACLE_ONLY_FEASIBLE"
    return "STOP_INSUFFICIENT_RECOVERABLE_BURDEN"


@dataclass
class Clearance:
    owned: int | None = None
    release: int | None = None
    threat: int | None = None
    passed: int | None = None
    sightline: int | None = None
    clear: int | None = None
    kind: str = "none"
    eligible: int | None = None
    # All admissible issue times, before imposing an information split.
    holding: list[int] = field(default_factory=list)


def _holding(receipt):
    monitor = receipt.get("monitor_record") or {}
    return (receipt["phase"] in ("PREPARING", "COMMITTED")
            and not receipt.get("emergency_active")
            and "emergency" not in receipt.get("arbitration_reason", "").lower()
            and not monitor.get("override_applied") and not monitor.get("unresolved_conflict")
            and receipt.get("trigger_reason") != "stale_observation"
            and receipt["u_selected"]["throttle"] == 0.
            and not receipt["u_selected"].get("hand_brake")
            and not receipt["u_selected"].get("reverse"))


def _fresh(obs):
    if not obs or not obs.get("ego", {}).get("geometry_valid"):
        return False
    now = obs["decision_ns"]
    fresh = {p["sensor"] for p in obs.get("packets", ())
             if p["capture_ns"] == now and p["arrival_ns"] == now}
    return ({"front", "lidar", "speed"} <= fresh and obs.get("visible_front_tracks") is not None
            and obs.get("visible_side_tracks") is not None)


def _threat(track, half_width):
    # A moving side return can enter the corridor. No derived velocity, role
    # or future movement label is needed. Allow genuinely parked lookalikes.
    radius = .4 if track.get("kind") == "pedestrian" else 1.1
    return (abs(track.get("lateral_m", 0.)) <= half_width + radius
            or track["speed_mps"] > .1)


def scan_clearance(decisions, obs_delay_ticks):
    """Single forward pass. No twin, score, evaluator timeline or ID inputs.

    The IPC timestamp is refreshed on delivery. Only tracks/cues are delayed.
    Use lower-endpoint odometry up to the capture, never to the current ego,
    to propagate a stationary box. A gap of zero is a censored near face.
    Once an incoming track has been seen this one-locus detector cannot
    retire it on a later dropout. Ownership is required to arm the signal.
    """
    result = Clearance()
    travel, previous = [], None
    corner = None
    for t, step in enumerate(decisions):
        receipt = step["receipt"]
        phase = receipt["phase"]
        if result.owned is None and phase in ("PREPARING", "COMMITTED", "PHYSICAL_FALLBACK"):
            result.owned = t
        if result.owned is not None and result.release is None and phase in ("RECOVERING", "BASE"):
            result.release = t
        obs = step.get("observation")
        if not _fresh(obs):
            # A lost scan could have contained the only distinguishing return.
            previous, corner = None, None
            travel.append(0.)
            continue
        ego = obs["ego"]
        v = ego["speed_mps"] * math.cos(ego.get("relative_heading_rad", 0.))
        travel.append(0. if previous is None else travel[-1] + DT * min(previous, v))
        previous = v
        width = ego["ego_half_width_m"]
        tracks = obs["visible_front_tracks"]
        if any(_threat(tr, width) for tr in tracks + obs["visible_side_tracks"]):
            if result.threat is None:
                result.threat = t
        if result.owned is not None and result.release is None and _holding(receipt):
            result.holding.append(t)
        if result.threat is not None or t < obs_delay_ticks:
            continue
        x = travel[t - obs_delay_ticks]
        vans = [tr for tr in tracks if tr.get("kind") == "occluder"]
        if len(vans) > 1:
            corner = None
            continue
        if vans:
            van = vans[0]
            gap = van["gap_m"]
            if gap > 0. or corner is None:
                # LocusArrival's conservative 6 m x 2 m box. The outermost
                # ray reaches the first crossing 6.5 m beyond the near face.
                y = abs(van["lateral_m"])
                inner, outer = max(0., y - 1.), max(y + 1. + .4, width)
                corner = x + gap + .05 + 6. - .5 * inner / (outer - inner) - .1
            if gap <= 0. and result.passed is None:
                result.passed = t
        ray = corner is not None and x >= corner
        if ray and result.sightline is None:
            result.sightline = t
        if result.owned is None:
            continue
        # A dropped track alone never certifies an empty road.
        evidence = ray or (vans and vans[0]["gap_m"] <= 0.)
        if result.clear is None and evidence:
            result.clear = t
            result.kind = ("delivered_sightline_cleared_no_threat" if ray
                           else "delivered_occluder_cleared_no_threat")
        if evidence and result.eligible is None and result.holding[-1:] == [t]:
            result.eligible = t
    if result.release is not None and result.clear is None:
        result.kind = "incumbent_already_released"
    return result


def _distinction(left, right):
    """The oracle sees *only* delivered observation differences on the common clock."""
    for t, (a, b) in enumerate(zip(left, right)):
        x, y = a["observation"], b["observation"]
        if encode_msg(x) != encode_msg(y):
            return t, sorted(k for k in x.keys() | y.keys()
                             if k not in x or k not in y or canonical_digest(x[k]) != canonical_digest(y[k]))
    return None, []


def _premature(signal, split):
    # The threat latch prevents clearance on or after a delivered hazard.
    return signal.clear is not None and (signal.threat is None or signal.clear < signal.threat
                                         or split is None or signal.clear < split)


def fifo_prefix_hash(decisions, stop):
    """Include every bit of both commands on [0, stop), excluding t feedback."""
    return canonical_digest([{k: step["receipt"][k] for k in ("u_applied", "u_selected")}
                             for step in decisions[:stop]])


def _scores(base, trial, v_ref):
    return (telemetry.compute_legacy_profile_burden(base, trial, v_ref=v_ref),
            telemetry.compute_full_horizon_burden(base, trial, v_ref=v_ref)["full_horizon_scalar"])


def _remaining(base, trial, v_ref, tick):
    """Slice numerators only. The denominators remain the original two horizons."""
    if tick is None:
        return 0., 0.
    paired = min(base.ticks, trial.ticks)

    def cost(n, effort_end):
        lost = math.fsum(max(0., base.speed_mps[t] - trial.speed_mps[t]) for t in range(tick, n))
        brake = math.fsum(max(0., trial.brake[t] - base.brake[t]) for t in range(tick, effort_end))
        steer = math.fsum(abs(trial.steer[t] - base.steer[t]) for t in range(tick, effort_end))
        return lost / (n * v_ref) + brake / n + steer / n

    return cost(HORIZON, PREHISTORY), cost(paired, paired)


def _box(actor, yaw):
    """Project the actual bounding box (including offset) onto the approach."""
    a = math.radians(actor["yaw"]) - yaw
    c, s = math.cos(a), math.sin(a)
    dx, dy, _ = actor["box_offset"]
    hx, hy, _ = actor["extent"]
    x, y = actor["x"], actor["y"]
    return (x * math.cos(yaw) + y * math.sin(yaw) + c * dx - s * dy,
            y * math.cos(yaw) - x * math.sin(yaw) + s * dx + c * dy,
            abs(c) * hx + abs(s) * hy, abs(s) * hx + abs(c) * hy)


def _boxes(run):
    start = run["timeline"]["observation_start_frame"]
    frames = {s["frame"] - start: {a["actor_id"]: a for a in s["actors"]}
              for s in run["snapshots"] if s["frame"] >= start}
    yaw = math.radians(frames[0][run["actors"]["ego"]]["yaw"])
    return {role: [_box(frames[t][actor_id], yaw) for t in range(len(run["decisions"]))]
            for role, actor_id in run["actors"].items()}


def retrospective_e_proxy_clear_tick(b0_e, b0_n, nominal_ego):
    """Historical O2 upper-bound reference only. Never called by the detector."""
    timeline = b0_e["timeline"]
    start = timeline["observation_start_frame"]
    if timeline["first_los_frame"] is None or timeline["launch_frame"] is None:
        return None
    los = timeline["first_los_frame"] - start
    onset = timeline["launch_frame"] - start
    ego = _boxes(b0_e)["ego"]
    boxes = _boxes(b0_n)
    x, _, half, _ = boxes["ego"][0]
    van, _, size, _ = boxes["van"][0]
    reveal = min(ego[los][0] - ego[0][0], max(0., van + size - x - half))
    delay = timeline.get("obs_delay_ticks", 0)
    return next((t + delay for t in range(onset, len(nominal_ego) - delay)
                 if nominal_ego[t][0] - nominal_ego[0][0] >= reveal), None)


def _front_margin(boxes, tick, stations):
    """Swept separating-axis lower bound against every N actor, including the van.

    Longitudinal motion is monotone. Enclose each interpolated obstacle over
    the whole interval. A parked, laterally disjoint van has positive clearance
    even while its longitudinal projection overlaps the ego.
    """
    _, y, hx, hy = boxes["ego"][tick]
    worst = math.inf
    for role, tape in boxes.items():
        if role in ("ego", "rear"):
            continue
        for i, (left, right) in enumerate(zip(stations, stations[1:]), tick):
            a, b = tape[min(i, len(tape) - 1)], tape[min(i + 1, len(tape) - 1)]
            dx = max(min(a[0], b[0]) - right, left - max(a[0], b[0])) - hx - max(a[2], b[2])
            dy = max(min(a[1], b[1]) - y, y - max(a[1], b[1])) - hy - max(a[3], b[3])
            worst = min(worst, max(dx, dy))
    return None if worst == math.inf else worst


def _follower(run):
    """Replay the R gap follower at its measured launch separation and configured cruise."""
    first = run["decisions"][0]["observation"]
    rear = first["visible_rear_tracks"]
    if len(rear) != 1 or run["timeline"]["rear_response_delay_s"] != run["follower_response_delay_s"]:
        raise ValueError("missing or inconsistent R follower")
    return SimpleNamespace(follower_gap_m=rear[0]["gap_m"], follower_speed_mps=rear[0]["speed_mps"],
                           follower_delay_s=run["follower_response_delay_s"],
                           follower_cruise_speed_mps=run["criticality_profile"]["rear_speed_mps"])


def _rear_margin(follower, speeds):
    # Same continuous inter-sample minima and delayed feedback as O2. Use
    # speed differences for the measured prefix, never reported future gears.
    motion = SimpleNamespace(v=speeds, a=[(b - a) / DT for a, b in zip(speeds, speeds[1:])])
    return _rear(follower, motion, follower_target="scripted_target_velocity")


@dataclass
class Suffix:
    stations: list
    speeds: list
    accelerations: list


def fastest_release(prefix, speed, station, v_ref, completion):
    """Maximal feasible speeds under the longitudinal cap and discrete slew.

    The last six offers are fixed by the prefix. Ramp up as fast as possible
    until the remaining speed budget forces a ramp down to zero acceleration.
    The cap map v -> v + dt * ramp_limit(v_ref - v) is nondecreasing (slope
    1 - 1/n on each n-tick segment). Hence this ramp maximizes every speed
    sample and minimizes forced braking, for any B0 scoring tape. A violated
    slew floor implies no continuation. Never clip away an infeasible ramp.
    """
    if len(prefix) < FIFO or not 0. <= speed <= v_ref:
        return None
    pending = [step["receipt"]["u_selected"] for step in prefix[-FIFO:]]
    queue = [ACCEL * u["throttle"] - BRAKE * u["brake"] for u in pending]
    if (any(u.get("reverse") or u.get("hand_brake") for u in pending)
            or any(abs(b - a) > SLEW + 1.e-10 for a, b in zip(queue, queue[1:]))):
        return None
    trace = Suffix([station], [speed], [])
    for i in range(DEADLINE - len(prefix)):
        if i < FIFO:
            a = queue[i]
        else:
            previous = trace.accelerations[-1]
            a = min(ACCEL, previous + SLEW, _ramp_limit(v_ref - speed))
            if a < previous - SLEW - 1.e-10:
                return None
        after = speed + DT * a
        if not (-BRAKE <= a <= ACCEL and -1.e-10 <= after <= v_ref + 1.e-10):
            return None
        after = min(v_ref, max(0., after))
        station += .5 * DT * (speed + after)
        trace.stations.append(station)
        trace.accelerations.append(a)
        trace.speeds.append(after)
        speed = after
        if len(prefix) + i + 1 >= HORIZON and station >= completion:
            return trace
    return None


@dataclass
class Estimate:
    legacy: float
    full: float
    front: float | None
    rear: float
    start: int | None = None
    suffix: Suffix | None = None


def _release(run, boxes, t):
    ego = run["decisions"][t]["observation"]["ego"]
    # Straight-line lateral continuation must fit within the delivered lane.
    radius = ego["ego_half_width_m"] + abs(ego.get("ego_box_offset_y_m", 0.))
    if abs(ego["lateral_offset_m"]) + radius >= .5 * ego["lane_width_m"]:
        return None
    finish = boxes["ego"][0][0] + 56. + run["reference_m"] - run["origin_m"]
    return fastest_release(run["decisions"][:t], ego["speed_mps"], boxes["ego"][t][0],
                           run["controller_speed_limit_mps"], finish)


def _r_continuation(run, follower, tick):
    """R owns its own prefix. Never splice N commands into a different R history."""
    motion = telemetry.reference_motion(run)
    incumbent = _rear_margin(follower, motion.speed_mps)
    if tick is not None:
        boxes = _boxes(run)
        suffix = _release(run, boxes, tick)
        if suffix is not None:
            front = _front_margin(boxes, tick, suffix.stations)
            recovered = _rear_margin(follower, motion.speed_mps[:tick] + suffix.speeds)
            if recovered >= incumbent and recovered > 0. and (front is None or front > 0.):
                return incumbent, recovered, tick
    return incumbent, incumbent, None


def _candidate(run, boxes, follower, base, motion, t):
    """Construct the witness before looking at the scoring tape or checking margins."""
    suffix = _release(run, boxes, t)
    if suffix is None:
        return None
    front = _front_margin(boxes, t, suffix.stations)
    rear = _rear_margin(follower, motion.speed_mps[:t] + suffix.speeds)
    # This is a longitudinal intervention only. Preserve the incumbent's
    # steering contribution on paired ticks. No future pedal or gear is used.
    decisions = run["decisions"][:t]
    for i, (a, v) in enumerate(zip(suffix.accelerations, suffix.speeds), t):
        pedal = max(0., -a / BRAKE)
        steer = motion.steer[min(i, motion.ticks - 1)]
        decisions.append(dict(observation=dict(ego=dict(speed_mps=v, accel_mps2=a)),
                              receipt=dict(u_applied=dict(brake=pedal, steer=steer))))
    recovered = telemetry.reference_motion(dict(decisions=decisions, prehistory_s=3.5, completed=True))
    return Estimate(*_scores(base, recovered, run["controller_speed_limit_mps"]), front, rear, t, suffix)


def _best(incumbent, candidate):
    if (candidate is not None and candidate.legacy < incumbent.legacy
            and candidate.rear > 0. and (candidate.front is None or candidate.front > 0.)):
        return candidate
    return incumbent


def audit_root(base_run, runs):
    """Score a validated B0 N and four V5 traces. No scenario metadata is needed."""
    n = runs["N"]
    steps = n["decisions"]
    delay = n["timeline"].get("obs_delay_ticks", 0)
    scans = {k: scan_clearance(run["decisions"], run["timeline"].get("obs_delay_ticks", 0))
             for k, run in runs.items()}
    nominal, rear = scans["N"], scans["R"]
    split, channels = _distinction(steps, runs["E"]["decisions"])
    rear_split, _ = _distinction(runs["R"]["decisions"], runs["E_R"]["decisions"])
    early = _premature(scans["E"], split)
    early_rear = _premature(scans["E_R"], rear_split)
    # The twin can veto a rule. It can never move a premature tick forward
    # to the first successful one or supply a missing N clearance.
    unsafe = {s.kind for s, fired in ((scans["E"], early), (scans["E_R"], early_rear)) if fired}
    for signal, threat, difference in ((nominal, scans["E"], split), (rear, scans["E_R"], rear_split)):
        if signal.clear is not None and (difference is None or signal.clear < difference
                                        or threat.threat is None or signal.clear < threat.threat):
            unsafe.add(signal.kind)
    verified = not unsafe
    eligible = nominal.eligible if verified else None
    base, motion = map(telemetry.reference_motion, (base_run, n))
    if min(base.ticks, motion.ticks) < HORIZON:
        raise ValueError("incomplete nominal scoring horizon")
    v_ref = n["controller_speed_limit_mps"]
    boxes, follower = _boxes(n), _follower(runs["R"])
    measured = [box[0] for box in boxes["ego"]]
    incumbent = Estimate(*_scores(base, motion, v_ref), _front_margin(boxes, 0, measured),
                         _rear_margin(follower, motion.speed_mps))
    remaining, remaining_full = _remaining(base, motion, v_ref, eligible)
    released, released_full = _remaining(base, motion, v_ref, nominal.release)

    # The earliest observation difference opens the oracle's choice set.
    # Waiting with the exact incumbent remains legal. In particular a later
    # splice can have a more favorable pending FIFO than the earliest one.
    strict = oracle = threat_oracle = incumbent
    status = "NOT_ELIGIBLE"
    relaxed = incumbent.legacy
    for t in nominal.holding:
        if (split is None or t < split or t >= HORIZON) and t != eligible:
            continue
        candidate = _candidate(n, boxes, follower, base, motion, t)
        if t == eligible:
            strict = _best(incumbent, candidate)
            if candidate is None:
                status = "INFEASIBLE_CONTINUATION"
            elif strict is candidate:
                status = "VERIFIED"
            elif candidate.legacy < incumbent.legacy:
                status = "MARGIN_VETO"
            else:
                status = "INCUMBENT_NO_WORSE"
        if split is not None and t >= split:
            oracle = _best(oracle, candidate)
            if scans["E"].threat is not None and t >= scans["E"].threat:
                threat_oracle = _best(threat_oracle, candidate)
            if candidate is not None:
                relaxed = min(relaxed, candidate.legacy)
    if relaxed < oracle.legacy:
        raise ValueError("front/rear constraint binds: unconstrained ramp cannot certify the oracle optimum")
    if strict.legacy < oracle.legacy:
        raise AssertionError("strict witness missing from the oracle choice set")
    r_before, r_after, r_start = _r_continuation(runs["R"], follower, rear.eligible if verified else None)
    prefix_end = eligible if eligible is not None else len(steps)
    return dict(
        obs_delay_ticks=delay, actuation_delay_ticks=n["timeline"].get("actuation_delay_ticks", 0),
        first_ownership_tick=nominal.owned, first_actual_recovery_tick=nominal.release,
        first_causal_clear_tick=nominal.clear if verified else None,
        clearance_evidence_kind=nominal.kind if verified else "E_UNSAFE_CLEARANCE",
        first_recovery_eligible_tick=eligible, raw_n_clear_tick=nominal.clear,
        unsafe_evidence_kinds=sorted(unsafe), raw_evidence_kind=nominal.kind,
        occluder_passed_delivered=nominal.passed, sightline_cleared_delivered=nominal.sightline,
        first_e_threat_tick=scans["E"].threat, first_e_r_threat_tick=scans["E_R"].threat,
        first_e_clear_tick=scans["E"].clear, first_e_r_clear_tick=scans["E_R"].clear,
        first_r_clear_tick=rear.clear, first_r_recovery_eligible_tick=rear.eligible if verified else None,
        r_recovery_tick=r_start, recovery_status=status,
        false_early_clear_on_E=early, false_early_clear_on_E_R=early_rear,
        oracle_distinction_tick=split, oracle_distinction_channels=channels,
        r_e_r_distinction_tick=rear_split, oracle_recovery_tick=oracle.start,
        v5_legacy_cost=incumbent.legacy, v5_full_horizon_cost=incumbent.full,
        remaining_legacy_cost=remaining, remaining_full_horizon_cost=remaining_full,
        remaining_legacy_cost_after_incumbent_release=released,
        remaining_full_horizon_cost_after_incumbent_release=released_full,
        sunk_legacy_cost_before_incumbent_release=incumbent.legacy - released,
        legacy_cost_while_eligible_before_release=max(0., remaining - released),
        best_verified_recovery_cost=strict.legacy, best_verified_full_horizon_cost=strict.full,
        maximum_recoverable_cost=incumbent.legacy - strict.legacy,
        maximum_recoverable_full_horizon_cost=incumbent.full - strict.full,
        optimistic_oracle_recoverable_cost=incumbent.legacy - oracle.legacy,
        optimistic_oracle_full_horizon_recoverable_cost=incumbent.full - oracle.full,
        threat_delivery_oracle_recoverable_cost=incumbent.legacy - threat_oracle.legacy,
        front_margin_min=strict.front, incumbent_front_margin_min=incumbent.front,
        rear_margin_min=r_after, incumbent_rear_margin_min=r_before,
        modeled_r_margin_min=r_after, modeled_incumbent_r_margin_min=r_before,
        rear_margin_delta=r_after - r_before, n_with_r_follower_margin_min=strict.rear,
        n_with_r_follower_margin_delta=strict.rear - incumbent.rear,
        incumbent_n_with_r_follower_margin_min=incumbent.rear,
        oracle_front_margin_min=oracle.front, oracle_n_with_r_follower_margin_min=oracle.rear,
        fifo_prefix_hash=fifo_prefix_hash(steps, prefix_end), fifo_prefix_ticks=prefix_end,
        incumbent_hash=fifo_prefix_hash(steps, len(steps)), incumbent_ticks=len(steps),
        incumbent_preserved=strict.start is None,
        recovery_accelerations_mps2=strict.suffix.accelerations if strict.suffix else [],
        oracle_fifo_prefix_hash=fifo_prefix_hash(steps, oracle.start) if oracle.start is not None else None,
        oracle_accelerations_mps2=oracle.suffix.accelerations if oracle.suffix else [])


def _ledger_row(root, cells):
    runs = {w: cells["V5_full", w]["run"] for w in WORLDS}
    base = cells["B0", "N"]["run"]
    row = audit_root(base, runs)
    # Attach identities, reference outcomes and the retrospective diagnostic
    # only after both optimizations have finished.
    identity = {k: root[k] for k in ("root_id", "family_uid", "variant_uid", "mechanism", "criticality_stratum")}
    uid = root.get("root_uid") or "root-" + canonical_digest(identity)
    row.update(identity, root_uid=uid, stratum=root["criticality_stratum"],
               retrospective_e_proxy_clear_tick=retrospective_e_proxy_clear_tick(
                   cells["B0", "E"]["run"], base, _boxes(runs["N"])["ego"]),
               observed_r_margin_min=cells["V5_full", "R"]["metrics"]["min_rear_gap_m"],
               paired_safe={arm: {w: cells[arm, w]["safe"] for w in WORLDS} for arm in ARMS})
    if row["r_recovery_tick"] is None:
        # With no change on R the measured gap remains available in full.
        row["rear_margin_min"] = row["incumbent_rear_margin_min"] = row["observed_r_margin_min"]
    row["reference_costs"] = {}
    for arm in ARMS[:-1]:
        legacy, full = _scores(telemetry.reference_motion(base),
                               telemetry.reference_motion(cells[arm, "N"]["run"]),
                               runs["N"]["controller_speed_limit_mps"])
        row["reference_costs"][arm] = dict(legacy=legacy, full=full)
    return row


def _exclude_unsafe_rules(ledger):
    """One premature twin disqualifies the same rule everywhere on the panel."""
    banned = {kind for row in ledger for kind in row["unsafe_evidence_kinds"]}
    for row in ledger:
        if row["raw_evidence_kind"] not in banned:
            continue
        original_rear = row.get("observed_r_margin_min", row["incumbent_rear_margin_min"])
        row.update(clearance_evidence_kind="E_UNSAFE_CLEARANCE", first_causal_clear_tick=None,
                   first_recovery_eligible_tick=None, recovery_status="E_UNSAFE_CLEARANCE",
                   remaining_legacy_cost=0., remaining_full_horizon_cost=0.,
                   legacy_cost_while_eligible_before_release=0., incumbent_preserved=True,
                   best_verified_recovery_cost=row["v5_legacy_cost"],
                   best_verified_full_horizon_cost=row["v5_full_horizon_cost"],
                   maximum_recoverable_cost=0., maximum_recoverable_full_horizon_cost=0.,
                   front_margin_min=row["incumbent_front_margin_min"],
                   rear_margin_min=original_rear, rear_margin_delta=0., incumbent_rear_margin_min=original_rear,
                   modeled_r_margin_min=row["modeled_incumbent_r_margin_min"],
                   n_with_r_follower_margin_min=row["incumbent_n_with_r_follower_margin_min"],
                   n_with_r_follower_margin_delta=0., r_recovery_tick=None,
                   fifo_prefix_hash=row["incumbent_hash"], fifo_prefix_ticks=row["incumbent_ticks"],
                   recovery_accelerations_mps2=[])


def _summary(ledger):
    def total(key):
        return math.fsum(row[key] for row in ledger)

    strict = total("maximum_recoverable_cost")
    oracle = total("optimistic_oracle_recoverable_cost")
    return dict(
        roots=len(ledger), required_recovery=REQUIRED_RECOVERY, gate_verdict=gate_verdict(strict, oracle),
        v5_legacy_mean=total("v5_legacy_cost") / len(ledger),
        v5_full_horizon_mean=total("v5_full_horizon_cost") / len(ledger),
        strict_causal_recoverable_sum=strict, optimistic_oracle_recoverable_sum=oracle,
        threat_delivery_oracle_recoverable_sum=total("threat_delivery_oracle_recoverable_cost"),
        strict_full_horizon_recoverable_sum=total("maximum_recoverable_full_horizon_cost"),
        optimistic_oracle_full_horizon_recoverable_sum=total("optimistic_oracle_full_horizon_recoverable_cost"),
        remaining_legacy_cost_after_incumbent_release=total("remaining_legacy_cost_after_incumbent_release"),
        sunk_legacy_cost_before_incumbent_release=total("sunk_legacy_cost_before_incumbent_release"),
        eligible_roots=sum(r["first_recovery_eligible_tick"] is not None for r in ledger),
        improved_roots=sum(not r["incumbent_preserved"] for r in ledger),
        v5_safe={w: sum(r["paired_safe"]["V5_full"][w] for r in ledger) for w in WORLDS},
        unsafe_evidence_kinds=sorted({k for r in ledger for k in r["unsafe_evidence_kinds"]}),
        false_early_clear_on_E_count=sum(r["false_early_clear_on_E"] for r in ledger),
        false_early_clear_on_E_R_count=sum(r["false_early_clear_on_E_R"] for r in ledger),
        excluded_unsafe_clearances=sum(r["clearance_evidence_kind"] == "E_UNSAFE_CLEARANCE" for r in ledger))


def _compact_cell(row, arm, world):
    """Retain neither raw ray logs nor unrelated worlds' sensor histories."""
    cell = dict(safe=row["safe"])
    if arm == "V5_full" or world == "N" or (arm, world) == ("B0", "E"):
        run = row["run"]
        cell["run"] = {k: run[k] for k in ("timeline", "decisions", "prehistory_s", "controller_speed_limit_mps",
                                           "criticality_profile", "follower_response_delay_s", "reference_m",
                                           "origin_m", "actors")}
        if (arm, world) in (("B0", "E"), ("B0", "N"), ("V5_full", "N"), ("V5_full", "R")):
            cell["run"]["snapshots"] = run["snapshots"]
    if (arm, world) == ("V5_full", "R"):
        cell["metrics"] = row["metrics"]
    return cell


def audit_archive(directory):
    """Stream paired roots, discarding raw snapshots and rays after each join."""
    pending, scenarios, seen, failures = {}, {}, set(), []
    commit = None
    ledger = []
    for row in read_dev_episodes(_shards(directory)):
        root, seal = row["root"], row["seal"]
        rid, world = row["root_id"], row["regime"]
        commit = commit or seal["code_commit"]
        if (commit != seal["code_commit"] or type(rid) is not int or row["timing"] != "exogenous"
                or scenarios.setdefault(rid, root) != root
                or any(row[k] != root[k] for k in ("root_id", "family_uid", "variant_uid", "mechanism"))):
            raise ValueError("mixed archive revisions or inconsistent twin identity")
        digest = canonical_digest(seal)
        arm = next((name for name, pin in POLICIES[commit].items() if digest == pin), None)
        if arm is None:
            raise ValueError("unknown policy seal")
        if row["status"] == "FAIL":
            failures.append(dict(root_id=rid, arm=arm, regime=world, attempt_uid=row["attempt_uid"]))
            continue
        if row["status"] != "PASS" or (rid, arm, world) in seen:
            raise ValueError("invalid status or duplicate PASS cell")
        seen.add((rid, arm, world))
        if arm not in ARMS:
            continue
        _validate_episode(row, arm)
        cells = pending.setdefault(rid, {})
        cells[arm, world] = _compact_cell(row, arm, world)
        if len(cells) == len(ARMS) * len(WORLDS):
            ledger.append(_ledger_row(root, pending.pop(rid)))
    if (pending or len(scenarios) != 84 or len(ledger) != 84
            or len({r["root_uid"] for r in ledger}) != 84 or len({r["variant_uid"] for r in ledger}) != 84
            or len({r["family_uid"] for r in ledger}) != 21):
        raise ValueError("incomplete or duplicate DEV-Criticality-21 panel")
    ledger.sort(key=lambda r: r["root_id"])
    if canonical_digest([(r["root_id"], r["family_uid"], r["variant_uid"], r["mechanism"], r["stratum"])
                         for r in ledger]) != PANEL_DIGEST:
        raise ValueError("unexpected DEV-Criticality-21 panel identities")
    _exclude_unsafe_rules(ledger)
    archive = dict(partition=DEV, code_commit=commit, source_manifest_digest=MANIFEST,
                   sources_sha256=SOURCE_HASHES[commit], panel_digest=PANEL_DIGEST, pass_episodes=len(seen),
                   policy_seal_digests={a: POLICIES[commit][a] for a in ARMS}, retained_failures=failures)
    receipt = dict(schema=SCHEMA, archive=archive, ledger=ledger, summary=_summary(ledger),
                   analysis_module_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   model=dict(dt_s=DT, recovery_fifo_ticks=FIFO, legacy_ticks=HORIZON,
                              prehistory_ticks=PREHISTORY, acceleration_limits_mps2=[-BRAKE, ACCEL],
                              slew_mps2=SLEW, slew_scope="within the fixed FIFO and through the release",
                              steering="unchanged on matched V5 ticks",
                              fifo="last six selected commands, independent of measured actuation delay",
                              rear="measured if R unchanged, modeled for R recovery and N follower stress check",
                              full_horizon="paired progress, brake and steer for the legacy-optimal choice",
                              oracle="rootwise best admissible holding tick from first IPC N/E difference",
                              threat_delivery_oracle="sensitivity requiring a delivered E threat as well",
                              retrospective_e_proxy_clear_tick="offline E geometry reference only"))
    return dict(receipt, sha256=canonical_digest(receipt))
