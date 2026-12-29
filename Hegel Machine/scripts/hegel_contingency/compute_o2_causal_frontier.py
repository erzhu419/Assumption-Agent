r"""Offline O2 frontier from exogenous DEV CARLA matrix shards.

From the Hegel Machine directory, with PYTHONPATH=src:scripts, run

    python3 scripts/hegel_contingency/compute_o2_causal_frontier.py \
        --archive /path/to/v5_dev_ablation_a7c6ba6/crit_v1 \
        --output /tmp/frontier.json --ledger /tmp/paired-n.json \
        --v2-output /tmp/frontier-v2.json

Alternatively repeat --shard for individual .jsonl[.gz] files. The archive
directory must contain only one DEV panel. The raw rows already embed their
scenario and source manifest digest. An optional --manifest pins them to a
DEV-only export containing sha256 and scenarios. Never pass a mixed manifest.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hegel_contingency import causal_frontier_o2 as o2, tree_telemetry as telemetry
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.causal_frontier_o2 import ARMS, TURN12, validate_dev_path
from hegel_contingency.ipc_protocol import decode_msg


PARTITIONS = ("dev_criticality", "discover", "dev_stress")
# policy_seal() inventories the whole package, including modules named
# after sealed partitions. Pin only the matching source entries at TURN12.
TURN12_SOURCE_HASHES = {
    "cert_cohort_adapter.py": "c04b87ce1d3b227b1a1c4e2a07d904970d1fcc9b848eae4ac2ec27e30cba5c5b",
    "track_n_vad.py": "9a6301c982618e39809fb1525e23fa1f2de147006a468d9249ab3264296d1f0c",
    "certification.py": "95294b81e29ca09f61cdd782ed0f5633b92792155d1dc4f8c623525364b656de",
    "selection_v3.py": "4c788f8e0c3cf9f89d3cab3c463cee77d985e6f721b741557b2f88e925fe2a0b",
}
SIDECARS = ("episode_manifest.jsonl", "decision_sidecar.jsonl", "outcome_sidecar.jsonl")
WORLDS = ("E", "E_R", "N", "R")
HAZARD_ROLE = {"occ_ped_dart": "pedestrian", "occ_cross_emerg": "cross",
               "lead_hard_brake": "lead", "adj_cut_in": "cut_in"}


def _check_document(doc, partition, *, episode=False):
    # Allow only exact frozen source entries in a labelled DEV episode.
    # No data path, cohort field, or arbitrary value receives this exemption.
    if partition not in PARTITIONS:
        raise ValueError("FIREWALL_VIOLATION: only DEV panels are admissible")
    sources = None
    if episode:
        if doc.get("root", {}).get("partition") != partition:
            raise ValueError("FIREWALL_VIOLATION: missing or wrong DEV root partition")
        if doc.get("seal", {}).get("code_commit") == TURN12:
            sources = doc["seal"].get("sources")
    pending = [doc]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if item.get("partition", partition) != partition:
                raise ValueError("FIREWALL_VIOLATION: inconsistent DEV partition")
            if item.get("regime") == "T":
                raise ValueError("FIREWALL_VIOLATION: regime T is not DEV")
            for key, value in item.items():
                if (item is sources and key in TURN12_SOURCE_HASHES
                        and value == TURN12_SOURCE_HASHES[key]):
                    continue
                o2._check_dev_text(key)
                if key.endswith("_path") and isinstance(value, str):
                    validate_dev_path(value)
                if isinstance(value, (str, list, dict)):
                    pending.append(value)
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            o2._check_dev_text(item)


def _decoded_rows(paths):
    """Check the entire supplied path list before opening even the first file."""
    for path in [validate_dev_path(p) for p in paths]:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    yield decode_msg(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def read_dev_episodes(paths, partition="dev_criticality"):
    """Expose only labelled, verified DEV rows, including retained retries."""
    if partition not in PARTITIONS:
        raise ValueError("FIREWALL_VIOLATION: only DEV panels are admissible")
    for row in _decoded_rows(paths):
        _check_document(row, partition, episode=True)
        yield row


def _archive_shards(directory):
    """Descend only after checking directory names. Avoid symlink cycles."""
    for path in sorted(validate_dev_path(directory).iterdir()):
        validate_dev_path(path)
        if path.is_symlink():
            raise ValueError("FIREWALL_VIOLATION: unexpected symlink inside DEV archive")
        if path.is_dir():
            yield from _archive_shards(path)
        elif (path.name.endswith((".jsonl", ".jsonl.gz"))
              and path.name.removesuffix(".gz") not in SIDECARS):
            yield path


def _arm(row):
    # Raw batch files use HEGEL_TREE for multiple policies. Derive labels
    # from the actual worker configuration, independently of filenames.
    name = row["arm"]
    if name in ARMS:
        return name
    if name in ("V5_mem", "V5_phys", "V5_mem_latch"):
        return None
    if name != "HEGEL_TREE":
        raise ValueError(f"unknown archived arm {name}")
    config = row["run"]["config"]
    if (config.get("library_version") != "v3" or config.get("enable_v52_shared_profile")
            or config.get("arm", name) != name):
        raise ValueError("unexpected tree configuration in V5 DEV archive")
    if "seal" in row:
        for key in ("library_version", "enable_owned_revision", "enable_protective_handoff",
                    "enable_track_memory", "enable_v5_locus_latch", "enable_v5_unified_initiation",
                    "enable_v5_hidden_physics"):
            if row["seal"]["settings"].get(key) != config.get(key):
                raise ValueError("controller configuration disagrees with the archived policy seal")
    if config.get("enable_v5_unified_initiation"):
        return "V5_full"
    if any(config.get(k) for k in ("enable_v5_hidden_physics", "enable_track_memory",
                                    "enable_v5_locus_latch")):
        return None
    if config.get("enable_owned_revision") and config.get("enable_protective_handoff"):
        return "V4.2"
    if not config.get("enable_owned_revision") and not config.get("enable_protective_handoff"):
        return "empty_v3_T1"
    raise ValueError("unrecognized tree revision")


def _box(actor, yaw):
    """Centre and projected half extents in the straight approach basis."""
    angle = math.radians(actor["yaw"]) - yaw
    c, s = math.cos(angle), math.sin(angle)
    dx, dy, _ = actor["box_offset"]
    hx, hy, _ = actor["extent"]
    return (math.cos(yaw) * actor["x"] + math.sin(yaw) * actor["y"] + c * dx - s * dy,
            math.cos(yaw) * actor["y"] - math.sin(yaw) * actor["x"] + s * dx + c * dy,
            abs(c) * hx + abs(s) * hy, abs(c) * hy + abs(s) * hx)


def _actor_tape(snapshots, actor_id, yaw, x0, y0):
    boxes = [_box(snapshots[t][actor_id], yaw) for t in range(min(snapshots), max(snapshots) + 1)]
    near = [x - hx - x0 for x, _, hx, _ in boxes]
    # Enclose yaw changes with the largest measured longitudinal and
    # lateral projection while preserving each measured crossing near face.
    return dict(hazard_near_m=near[0], hazard_far_m=near[0] + 2 * max(b[2] for b in boxes),
                hazard_radius_m=max(b[3] for b in boxes), hazard_y_m=tuple(b[1] - y0 for b in boxes),
                hazard_dx_m=tuple(x - near[0] for x in near))


def _follower_cruise(run, profile):
    """Only explicit follower targets qualify. The posted limit belongs to ego."""
    config = run.get("config") or {}
    for settings in (profile, run.get("criticality_profile"), run.get("profile"),
                     run.get("follower_control"), config.get("follower_control"), config, run):
        if isinstance(settings, dict):
            for key in ("rear_speed_mps", "follower_cruise_speed_mps", "cruise_speed_mps"):
                if settings.get(key) is not None:
                    return settings[key]
    return None


def _brake_tape(decisions, key):
    brakes = tuple((d["receipt"].get(key) or {}).get("brake") for d in decisions)
    return brakes if all(map(o2._valid_pedal, brakes)) else None


def _brake_samples(run, *, arm, root_uid):
    """Pair low-speed pedals with measured interval drops on intact DEV E runs.

    The straight approach's launch pitch is a grade proxy. Using instantaneous
    pitch during a stop would mix suspension dive into the conditioning variable.
    """
    if arm not in ARMS or not root_uid:
        raise ValueError("brake calibration requires an archived arm and root identity")
    decisions = run["decisions"]
    if arm == "B0_emg" and _brake_tape(decisions, "u_applied") is None:
        return  # Neither the pedal nor its history can be inferred from speed.
    start = run["timeline"]["observation_start_frame"]
    ego = run["actors"]["ego"]
    grade = next((a.get("pitch") for s in run["snapshots"] if s["frame"] == start
                  for a in s["actors"] if a["actor_id"] == ego), None)
    previous = 0.
    for before, after in zip(decisions, decisions[1:]):
        speed = before["observation"]["ego"]["speed_mps"]
        command = before["receipt"]["u_applied"]
        pedal = command["brake"]
        if 0. < speed <= o2.LOW and pedal > .01:
            drop = speed - after["observation"]["ego"]["speed_mps"]
            yield dict(arm=arm, root_uid=root_uid, interval_end_tick=before["applied_frame"] - start,
                       speed_mps=speed, gear=command["gear"], pedal=pedal,
                       previous_pedal=previous, grade_deg=grade,
                       decel_mps2=max(0., drop / telemetry.DT))
        previous = pedal


def _emergency_trace(run, mechanism):
    """B0_emg E clocks relative to the first observation, including prehistory.

    Decision t acts over [t,t+1] absent a physical delay. The runner records
    u_applied as feedback on the right endpoint. A brake response is the
    first measured speed drop under an applied pedal above the runner's .01
    threshold. Report the emergency override separately from cruise PID.

    Speeds and pitch are state samples. Brake, gear and signed acceleration
    at index t describe [t,t+1]. Brake response and calibration sample clocks
    use the interval end t+1. Only complete intervals have measured drops.
    """
    timeline = run["timeline"]
    start = timeline["observation_start_frame"]
    decisions = run["decisions"]
    brakes = _brake_tape(decisions, "u_applied")
    commands = _brake_tape(decisions, "u_selected")
    if brakes is None or commands is None:
        return None
    delay = timeline.get("actuation_delay_ticks", 0)
    los = timeline["first_los_frame"]
    # The runner holds frame zero until the observation FIFO fills. A
    # recorded null delivery remains null, even if physical LOS occurred.
    delivered = timeline.get("first_delivered_los_frame", los)
    if "first_delivered_los_frame" not in timeline and los is not None and los > start:
        predicted = los + timeline.get("obs_delay_ticks", 0)
        delivered = predicted if predicted <= decisions[-1]["frame"] else None
    ids = run["actors"]
    hazard = ids[HAZARD_ROLE[mechanism]]
    snapshots = {s["frame"]: {a["actor_id"]: a for a in s["actors"]}
                 for s in run["snapshots"] if start <= s["frame"] <= decisions[-1]["applied_frame"]}
    terminal = start + len(decisions)
    for frame in range(start, terminal + int(terminal in snapshots)):
        for actor_id in (ids["ego"], hazard):
            actor = snapshots.get(frame, {}).get(actor_id, {})
            if (any(actor.get(k) is None for k in ("x", "y", "yaw"))
                    or any(len(actor.get(k) or ()) != 3 or None in actor[k]
                           for k in ("extent", "box_offset"))):
                return None
    yaw = math.radians(snapshots[start][ids["ego"]]["yaw"])
    speeds = [float(d["observation"]["ego"]["speed_mps"]) for d in decisions]
    if terminal in snapshots:
        last = snapshots[terminal][ids["ego"]]
        speeds.append(math.hypot(last["vx"], last["vy"], last["vz"]))
    if len(speeds) > o2.MAX_EPISODE_TICKS:
        raise ValueError("B0_emg measurements exceed the episode horizon")
    # Express both centres in the launch frame. Retain projected dimensions
    # separately so a lateral intervention cannot silently change box widths.
    x0, y0, _, _ = _box(snapshots[start][ids["ego"]], yaw)
    ego_centres, hazard_centres, ego_extents, hazard_extents = [], [], [], []
    lateral, gaps, grades = [], [], []
    for tick in range(len(speeds)):
        actors = snapshots[start + tick]
        grades.append(actors[ids["ego"]].get("pitch"))
        x, y, hx, hy = _box(actors[ids["ego"]], yaw)
        other_x, other_y, ox, oy = _box(actors[hazard], yaw)
        ego_centres.append((x - x0, y - y0))
        hazard_centres.append((other_x - x0, other_y - y0))
        ego_extents.append((hx, hy))
        hazard_extents.append((ox, oy))
        lateral.append(abs(y - other_y) - hy - oy)
        gaps.append(max(abs(x - other_x) - hx - ox, lateral[-1]))
    nearest = snapshots[start + gaps.index(min(gaps))]
    decision = emergency = applied = response = None
    gears = tuple(d["receipt"]["u_applied"]["gear"] for d in decisions)
    accel = tuple((v1 - v0) / telemetry.DT for v0, v1 in zip(speeds, speeds[1:]))
    brake_ends = []
    decel = [0.] * len(speeds)
    for t, step in enumerate(decisions):
        receipt = step["receipt"]
        pedal = commands[t]
        if pedal > .01:
            if decision is None:
                decision = t
            base = (receipt.get("u_base") or {}).get("brake")
            if emergency is None and (receipt.get("emergency_active") is True
                                      or receipt.get("arbitration_reason") == "visible_emergency"
                                      or (base is not None and pedal > base + .01)):
                emergency = t
        if brakes[t] > .01:
            endpoint = step["applied_frame"] - start
            if applied is None:
                applied = endpoint
            if endpoint < len(speeds):
                brake_ends.append(endpoint)
                decel[endpoint] = max(0., -accel[t])
                if response is None and decel[endpoint] > 0.:
                    response = endpoint
    return dict(
        physical_los_tick=None if los is None else los - start,
        delivered_obs_tick=None if delivered is None else delivered - start,
        actuation_delay_ticks=delay, first_b0_emg_brake_decision_tick=decision,
        first_emergency_decision_tick=emergency, first_applied_brake_tick=applied,
        first_measured_brake_response_tick=response, actual_min_front_gap_m=min(gaps),
        actual_min_speed_mps=min(speeds), actual_peak_decel_mps2=max(decel),
        actual_speed_by_tick_mps=tuple(speeds), actual_grade_by_tick=tuple(grades),
        actual_ego_center_by_tick_m=tuple(ego_centres),
        actual_hazard_center_by_tick_m=tuple(hazard_centres),
        actual_ego_half_extents_by_tick_m=tuple(ego_extents),
        actual_hazard_half_extents_by_tick_m=tuple(hazard_extents),
        actual_brake_cmd_by_tick=commands, actual_applied_brake_by_tick=brakes,
        actual_applied_gear_by_tick=gears,
        actual_longitudinal_accel_by_tick=accel,
        actual_brake_interval_end_ticks=tuple(brake_ends),
        actual_brake_interval_start_speed=tuple(speeds[t - 1] for t in brake_ends),
        actual_brake_interval_end_speed=tuple(speeds[t] for t in brake_ends),
        actual_ego_length_m=2 * _box(nearest[ids["ego"]], yaw)[2],
        actual_hazard_length_m=2 * _box(nearest[hazard], yaw)[2],
        first_lateral_overlap_tick=next((i for i, y in enumerate(lateral) if y <= 0.), None),
        first_overlap_tick=next((i for i, g in enumerate(gaps) if g <= 0.), None),
        first_contact_tick=min((h["frame"] - start for h in run["collisions"]), default=None),
        brake_response_by_tick_mps2=tuple(decel), lateral_clearance_by_tick_m=tuple(lateral),
        actual_front_gap_by_tick_m=tuple(gaps))


def _geometry(run, mechanism, regime, arm):
    start = run["timeline"]["observation_start_frame"]
    ids = run["actors"]
    snapshots = {s["frame"]: {a["actor_id"]: a for a in s["actors"]}
                 for s in run["snapshots"] if s["frame"] >= start}
    initial = snapshots[start]
    ego = initial[ids["ego"]]
    yaw = math.radians(ego["yaw"])
    x0, y0, hx, hy = _box(ego, yaw)
    if regime == "E_R":
        follower = initial[ids["rear"]]
        xf, _, hf, _ = _box(follower, yaw)
        return dict(follower_speed_mps=math.hypot(follower["vx"], follower["vy"], follower["vz"]),
                    follower_gap_m=x0 - hx - xf - hf, follower_delay_s=run["follower_response_delay_s"])
    frames = range(start, start + len(run["decisions"]))
    egos = [_box(snapshots[t][ids["ego"]], yaw) for t in frames]
    stations = tuple(box[0] - x0 for box in egos)
    actor_id = ids[HAZARD_ROLE[mechanism]]
    if regime == "N":
        if arm == "V5_full":
            return dict(stations=stations)
        if run["collisions"]:
            raise ValueError("collision-contaminated B0 benign trajectory")
        vans = [_box(snapshots[t][ids["van"]], yaw) for t in frames]
        van, y, half, width = vans[0]
        gaps = tuple(v[0] - v[2] - e[0] - e[2] for v, e in zip(vans, egos))
        # A parked non-emerging lookalike can supply a positive return only
        # if its near face is beyond the entire virtual crossing. Do not
        # certify empty-road impossibility in that case or for a lead.
        empty = mechanism != "lead_hard_brake"
        if mechanism in ("adj_cut_in", "occ_cross_emerg"):
            for t in frames:
                actor = snapshots[t][actor_id]
                x, _, radius, _ = _box(actor, yaw)
                if x - radius > van - half + 7.8 and not any(actor[k] for k in ("vx", "vy", "vz")):
                    empty = False
                    break
        return dict(stations=stations, s_occ_m=gaps, occ_near_m=van - half - x0, occ_y_m=y - y0,
                    launch_grade_deg=ego.get("pitch"),
                    occ_length_m=2 * half, occ_half_width_m=width, empty_road=empty,
                    benign_geometry=_actor_tape(snapshots, actor_id, yaw, x0, y0),
                    ego_length_m=2 * hx, ego_width_m=2 * hy,
                    completion_m=56. + run["reference_m"] - run["origin_m"])
    timeline = run["timeline"]
    los = timeline["first_los_frame"]
    if timeline["launch_frame"] not in frames:
        raise ValueError("missing measured E launch")
    geometry = dict(onset=timeline["launch_frame"] - start)
    if los in frames and all(hit["frame"] > los for hit in run["collisions"]):
        geometry.update(sightline_m=stations[los - start], los_tick=los - start)
    # After impact the saved actor state may describe a struck pedestrian.
    # Use an intact E trace with the identical exogenous launch clock.
    if not run["collisions"]:
        geometry["hazard"] = _actor_tape(snapshots, actor_id, yaw, x0, y0)
    return geometry


def _root_identity(scenario):
    # The original matrix predates root_uid. Bind every sample and paired
    # world to the same scenario independently of attempt and frame IDs.
    identity = dict(root_id=scenario["root_id"], family_uid=scenario["family_uid"],
                    variant_uid=scenario["variant_uid"], mechanism=scenario["mechanism"],
                    criticality_stratum=scenario.get("criticality_stratum", "discover"))
    identity["root_uid"] = scenario.get("root_uid") or "root-" + canonical_digest(identity)
    return identity


def _cell(row, arm):
    """Compact a verified episode immediately, so CARLA rays are never pooled."""
    run, metrics = row["run"], row["metrics"]
    decisions, regime = run["decisions"], row["regime"]
    start = run["timeline"]["observation_start_frame"]
    if (not 1 <= len(decisions) <= o2.MAX_EPISODE_TICKS
            or len(decisions) != metrics.get("ticks", len(decisions))
            or any(d["frame"] != start + t or d["applied_frame"] != start + t + 1
                   for t, d in enumerate(decisions))):
        raise ValueError("invalid decision or actuation clock")
    safe = (not run["collisions"] and not metrics["timeout"] and all(
        metrics[k] is True for k in ("completed", "legal", "script_executed", "follower_tracking_ok")))
    if row["safe"] is not safe:
        raise ValueError("contradictory safety outcome")
    root = row["root"]
    profile = root.get("criticality_profile", {})
    v_ref = run["controller_speed_limit_mps"]
    timeline = run["timeline"]
    if (root["prehistory_s"] != 3.5 or run["prehistory_s"] != root["prehistory_s"]
            or v_ref != profile.get("ego_speed_mps", 13.)
            or run.get("criticality_profile", profile) != profile
            or timeline.get("obs_delay_s", 0.) != profile.get("obs_delay_s", 0.)
            or timeline.get("obs_delay_ticks", 0) != round(profile.get("obs_delay_s", 0.) / telemetry.DT)):
        raise ValueError("inconsistent reference speed or clock")
    if (run["follower_cohort"] not in ("continuous_gap_delayed", "late_attentive")
            or timeline.get("follower_cohort", run["follower_cohort"]) != run["follower_cohort"]
            or (regime in ("E_R", "R") and (
                run["follower_response_delay_s"] is None
                or timeline["rear_response_delay_s"] != run["follower_response_delay_s"]))):
        raise ValueError("missing or unsupported gap follower")
    cell = dict(safe=safe, collisions=len(run["collisions"]), v_ref=v_ref,
                initial_speed=decisions[0]["observation"]["ego"]["speed_mps"],
                completed=metrics["completed"], timeout=metrics["timeout"])
    if regime == "N":
        cell["motion"] = telemetry.reference_motion(dict(run, metrics=metrics))
        if arm in ("B0", "V5_full"):
            cell["geometry"] = _geometry(run, root["mechanism"], regime, arm)
            cell["gears"] = tuple(d["receipt"]["u_applied"]["gear"] for d in decisions)
        if arm == "B0":
            if len(decisions) < 157 or not safe:
                raise ValueError("incomplete B0 reference speed trajectory")
            cell["occ_gaps_m"] = tuple(
                next((track["gap_m"] for track in d["observation"]["visible_front_tracks"]
                      if track.get("kind") == "occluder"), None) for d in decisions)
        if arm == "V5_full":
            phases = [d["receipt"]["phase"] for d in decisions]
            owned = next((t for t, p in enumerate(phases)
                          if p in ("PREPARING", "COMMITTED", "PHYSICAL_FALLBACK")), None)
            cell["gear_tick"] = max(0, (owned if owned is not None else 70) - 1)
            cell["gear"] = cell["gears"][cell["gear_tick"]]
            cell["actual_release_tick"] = next((t for t, p in enumerate(phases)
                                                if owned is not None and t > owned
                                                and p in ("RECOVERING", "BASE")), None)
    elif (regime == "E" and arm in ("B0", "V5_full")) or (regime == "E_R" and arm == "B0"):
        cell["geometry"] = _geometry(run, root["mechanism"], regime, arm)
    if regime == "E_R" and arm == "B0":
        cell["geometry"]["follower_cruise_speed_mps"] = _follower_cruise(run, profile)
    if regime == "E" and not run["collisions"]:
        cell["brake_samples"] = tuple(_brake_samples(
            run, arm=arm, root_uid=_root_identity(root)["root_uid"]))
        if arm == "B0_emg" and safe:
            cell["b0_emg_trace"] = _emergency_trace(run, root["mechanism"])
    return cell


def _extract_root(scenario, worlds):
    base, trial = worlds["N"]["B0"], worlds["N"]["V5_full"]
    geometry = base["geometry"].copy()
    geometry.pop("stations")
    gaps = geometry.pop("s_occ_m")
    e = worlds["E"]
    reveal = e["B0"]["geometry"]
    if "sightline_m" not in reveal:
        raise ValueError("missing pre-contact B0 sightline")
    if any(c["initial_speed"] != base["initial_speed"] for cells in worlds.values() for c in cells.values()):
        raise ValueError("different initial ego speeds in paired trials")
    source = "V5_full" if "hazard" in e["V5_full"]["geometry"] else "B0"
    if "hazard" not in e[source]["geometry"] or reveal["onset"] != e["V5_full"]["geometry"]["onset"]:
        raise ValueError("missing clean twin trajectory with common exogenous launch")
    delay = scenario.get("criticality_profile", {}).get("obs_delay_s", 0.)
    identity = _root_identity(scenario)
    trial["root"] = identity
    # Keep V5's pre-ownership gear for historical replay only. The
    # prospective plant consumes B0 applied gear at decision t+1.
    root = o2.Root(
        **identity, **geometry, **e[source]["geometry"]["hazard"], **worlds["E_R"]["B0"]["geometry"],
        gear=trial["gear"], b0_motion=base["motion"], v_ref=base["v_ref"],
        m_safe=e["B0_emg"]["safe"], b0_safe=e["B0"]["safe"],
        m_er_safe=worlds["E_R"]["B0_emg"]["safe"], obs_delay_s=delay,
        sightline_m=reveal["sightline_m"], hazard_onset_tick=reveal["onset"],
        occ_gaps_m=base["occ_gaps_m"],
        b0_emg_trace=e["B0_emg"].get("b0_emg_trace"),
        brake_samples=tuple(sample for arm in ARMS for sample in e[arm].get("brake_samples", ())),
        metadata=dict(hazard_trajectory_arm=source, b0_raw_los_tick=reveal["los_tick"],
                      b0_launch_tick=reveal["onset"], b0_los_station_m=reveal["sightline_m"],
                      v5_gear_tick=trial["gear_tick"], b0_gears=base["gears"], s_occ_m=gaps))
    # Apply the same station clock to V5's own measured N motion. Do not
    # infer clearance from an absent return or use the B0 reveal frame.
    trial["earliest_verified_clear_tick"] = next((
        t + root.lag for t, x in enumerate(trial["geometry"]["stations"])
        if t + root.lag < trial["motion"].ticks and t >= root.hazard_onset_tick and x >= root.reveal_m), None)
    return root


def _score_n(worlds):
    panel = worlds["N"]
    base = panel["B0"]["motion"]
    for cell in panel.values():
        trial, v_ref = cell["motion"], cell["v_ref"]
        cell["fixed"] = telemetry.compute_fixed_horizon_burden(base, trial)
        cell["legacy_burden"] = telemetry.compute_legacy_profile_burden(base, trial, v_ref=v_ref)
        cell["full_horizon_burden"] = telemetry.compute_full_horizon_burden(
            base, trial, v_ref=v_ref)["full_horizon_scalar"]


def paired_ledger(panel):
    """V5 minus V4.2, with both compared to the same observed B0 N motion."""
    ledger = []
    for _, worlds in sorted(panel.items()):
        n = worlds["N"]
        trial, parent = n["V5_full"], n["V4.2"]
        row = dict(trial["root"], gear=trial["gear"], v_ref=trial["v_ref"],
                   earliest_verified_clear_tick=trial["earliest_verified_clear_tick"],
                   actual_release_tick=trial["actual_release_tick"])
        for world in ("E", "E_R"):
            row["paired_" + world.replace("_", "") + "_status"] = {
                arm: {k: cell[k] for k in ("safe", "collisions", "completed", "timeout")}
                for arm, cell in worlds[world].items()}
        for name, key in (("speed_deficit_m", "speed_deficit_m"),
                          ("prehistory_brake_s", "prehistory_extra_brake_s"),
                          ("prehistory_steer_s", "prehistory_steer_delta_s")):
            row["delta_" + name] = trial["fixed"][key] - parent["fixed"][key]
            row[name + "_vs_b0"] = trial["fixed"][key]
        for name in ("legacy_burden", "full_horizon_burden"):
            row[name + "_v5"], row[name + "_v42"] = trial[name], parent[name]
            row[name + "_b0"] = n["B0"][name]
            row["delta_" + name] = trial[name] - parent[name]
            row["delta_" + name + "_vs_b0"] = trial[name] - n["B0"][name]
        ledger.append(row)
    return ledger


def aggregate_controllers(panel):
    """Keep every observed point, including ineligible or regressing arms."""
    def safe_set(regime, name):
        return {rid for rid, worlds in panel.items() if worlds[regime][name]["safe"]}

    b0 = safe_set("E", "B0")
    m, m_er = (safe_set(w, "B0_emg") for w in ("E", "E_R"))
    controllers = {}
    for arm in ARMS:
        e, er = (safe_set(w, arm) for w in ("E", "E_R"))
        harm_b0 = b0 - e
        extra = harm_b0 - (b0 - m)
        zero, er_zero = (sum(worlds[w][arm]["collisions"] == 0 for worlds in panel.values())
                         for w in ("E", "E_R"))
        n_ok, r_ok = (len(safe_set(w, arm)) for w in ("N", "R"))
        eligible = not (m - e or extra) and n_ok == r_ok == zero == len(panel)
        n = [worlds["N"][arm] for worlds in panel.values()]
        controllers[arm] = dict(
            K=len(e), ER_safe=len(er), delta_ER_vs_M=len(er) - len(m_er),
            H_M=sorted(m - e), H_B0=sorted(harm_b0), extra_H_B0=sorted(extra),
            H_M_ER=sorted(m_er - er), E_zero_collision=zero, ER_zero_collision=er_zero, N_ok=n_ok, R_ok=r_ok,
            eligible=eligible, rear_eligible=eligible and er_zero == len(panel) and not (m_er - er),
            c_n=math.fsum(c["legacy_burden"] for c in n) / len(n),
            full_n=math.fsum(c["full_horizon_burden"] for c in n) / len(n))
    return controllers


def analyze_episodes(rows, *, expected_roots=84, partition="dev_criticality", audit=None, manifest=None):
    """Pair a stream from read_dev_episodes. Keep retained retries out of K."""
    panel, scenarios, policies = {}, {}, {}
    failures = []
    declared = None
    if manifest is not None:
        _check_document(manifest, partition)
        if any(s.get("partition") != partition for s in manifest["scenarios"]):
            raise ValueError("FIREWALL_VIOLATION: expected DEV-only manifest")
        declared = {s["root_id"]: s for s in manifest["scenarios"]}
        if len(declared) != len(manifest["scenarios"]):
            raise ValueError("duplicate DEV manifest root")
    stack = None
    for row in rows:
        _check_document(row, partition, episode=True)
        rid, world, root = row["root_id"], row["regime"], row["root"]
        if (type(rid) is not int or rid != root["root_id"] or world not in WORLDS
                or row["timing"] != "exogenous" or scenarios.setdefault(rid, root) != root
                or any(k in row and row[k] != root[k] for k in ("family_uid", "variant_uid", "mechanism"))):
            raise ValueError("inconsistent DEV root or world identity")
        if row["status"] == "FAIL":
            failures.append(dict(root_id=rid, regime=world, arm=row["arm"], attempt_uid=row["attempt_uid"]))
            continue
        if row["status"] != "PASS":
            raise ValueError("invalid episode status")
        run = row["run"]
        digest = run["source_manifest_digest"]
        if (not re.fullmatch("[0-9a-f]{64}", digest)
                or digest != root.get("source_manifest_digest", digest)
                or declared is not None and (rid not in declared or digest != manifest["sha256"]
                    or any(root.get(k) != v for k, v in declared[rid].items()))):
            raise ValueError("unbound DEV manifest")
        seal = row.get("seal", {})
        if "seal" in row and seal.get("code_commit") != TURN12:
            raise ValueError("unexpected CARLA controller revision for V5 ablation")
        current = (root["partition"], digest, seal.get("code_commit"), run.get("versions"),
                   run["follower_cohort"])
        if stack is not None and stack != current:
            raise ValueError("inconsistent CARLA stack or source manifest")
        stack = current
        arm = _arm(row)
        if arm is None:
            continue
        policy = canonical_digest(seal)
        if policies.setdefault(arm, policy) != policy:
            raise ValueError("mixed controller revisions")
        cells = panel.setdefault(rid, {}).setdefault(world, {})
        if arm in cells:
            raise ValueError("duplicate PASS episode")
        cells[arm] = _cell(row, arm)
    if (not panel or len(panel) != expected_roots or panel.keys() != scenarios.keys()
            or declared is not None and panel.keys() != declared.keys()
            or any(set(worlds) != set(WORLDS) or any(set(c) != set(ARMS) for c in worlds.values())
                   for worlds in panel.values())):
        raise ValueError("incomplete DEV panel")
    roots = [_extract_root(scenarios[rid], panel[rid]) for rid in sorted(panel)]
    if (len({r.root_uid for r in roots}) != len(roots)
            or len({r.variant_uid for r in roots}) != len(roots)):
        raise ValueError("duplicate root or variant identity")
    for worlds in panel.values():
        _score_n(worlds)
    ledger = paired_ledger(panel)
    controllers = aggregate_controllers(panel)
    total = math.fsum(r["delta_legacy_burden"] for r in ledger)
    target = len(panel) * (controllers["V5_full"]["c_n"] - controllers["V4.2"]["c_n"])
    if not math.isclose(total, target, abs_tol=1.e-12, rel_tol=0.):
        raise AssertionError("paired ledger does not reconcile")
    if audit is not None:
        audit.update(partition=stack[0], source_manifest_digest=stack[1], code_commit=stack[2],
                     source_type="turn12_matrix" if stack[2] else "unsealed_input",
                     follower_cohort=stack[4], policy_seal_digests=policies, roots=len(roots),
                     retained_failures=failures, ledger_digest=canonical_digest(ledger),
                     delta_legacy_burden_sum=total, scaled_controller_difference=target,
                     clearance_basis="V5 N measured stations, E LOS or van clearance, plus delivery lag",
                     release_basis="first RECOVERING or BASE after ownership",
                     gear_basis=("Historical V5 N last applied before ownership, else last "
                                 "prehistory tick. Prospective prefix uses B0 N gear through t-1."))
    return roots, controllers, ledger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--shard", type=Path, action="append")
    parser.add_argument("--partition", choices=PARTITIONS, default="dev_criticality")
    parser.add_argument("--manifest", type=Path, help="optional DEV-only scenario export")
    parser.add_argument("--expected-roots", type=int, help="default 84 criticality, 48 discover, 72 stress")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--v2-output", type=Path, help="also publish the verified 84-root shared frontier")
    args = parser.parse_args(argv)
    expected = args.expected_roots
    if expected is None:
        expected = {"dev_criticality": 84, "discover": 48, "dev_stress": 72}[args.partition]
    if args.manifest:
        validate_dev_path(args.manifest)
    paths = list(_archive_shards(args.archive)) if args.archive else args.shard
    outputs = [args.output, args.ledger]
    if args.v2_output:
        outputs.append(args.v2_output)
    for path in [*paths, *outputs]:
        validate_dev_path(path)
    if len({p.resolve() for p in outputs}) != len(outputs) or any(p.exists() for p in outputs):
        raise ValueError("choose distinct new output files")
    manifest = None
    if args.manifest:
        manifest = decode_msg(args.manifest.read_bytes())
    audit = {}
    roots, controllers, ledger = analyze_episodes(
        _decoded_rows(paths), partition=args.partition,
        expected_roots=expected, audit=audit, manifest=manifest)
    receipt = o2.compute_frontier(roots, controllers=controllers)
    receipt["archive"] = audit
    payloads = [receipt, ledger]
    if args.v2_output:
        v2 = o2.compute_frontier_v2(roots, controllers=controllers, archive=audit)
        v2["consistency_verification"] = o2.verify_o2_v2_receipt_consistency(
            v2, strict_publication=True, expected_archive_commit=TURN12,
            expected_analysis_commit=o2._analysis_commit(), require_clean_commit_blob=True)
        payloads.append(v2)
    for path, payload in zip(outputs, payloads, strict=True):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False, indent=2)
            stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
