"""Offline Bench2Drive external registration, partitioning and paired evaluation.

Run this file with --help. Registration JSON inputs use the keyword arguments
of build_external_registration, excluding the signing key and official XML.
The seed belongs in a separate hex file. Pin the public key independently when
verifying an externally supplied registration. No command starts CARLA.

Metric definitions follow Thinklab-SJTU/Bench2Drive, tools/merge_route_json.py,
tools/ability_benchmark.py and tools/efficiency_smoothness_benchmark.py.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil, fsum, isfinite
from pathlib import Path
import re
from statistics import fmean
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hegel_contingency._ed25519_v3 import ed25519_public_key_from_seed, ed25519_sign, ed25519_verify
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.contracts import _digest
from hegel_contingency.firewall import _bounds, _distance, _point, _segments, normalize_town
from hegel_contingency.ipc_protocol import decode_msg
from hegel_contingency.tree_promotion import _frozen_workers_v43


SCHEMA = "bench2drive-external-registration/1"
ROUTE_COUNT = 220
CARLA_ARMS = ("CARLA_BASIC", "CARLA_BEHAVIOR_NORMAL", "CARLA_BEHAVIOR_CAUTIOUS")
VALID_ROUTE_STATUSES = frozenset({
    "Completed",
    "Perfect",
    "Failed - Agent got blocked",
    "Failed - Agent deviated from the route",
    "Failed - Route timed out",
    "Failed - TickRuntime",
})
INFRACTIONS = (
    "collisions_pedestrian", "collisions_vehicle", "collisions_layout", "red_light",
    "stop_infraction", "outside_route_lanes", "route_dev", "route_timeout", "vehicle_blocked",
)
PREDECLARED_METRICS = (
    "driving_score", "success_rate", "route_completion", "infraction_penalty",
    "collision_breakdown", "ability_scores", "driving_efficiency", "driving_smoothness",
    "overlay_activation_rate", "trigger_rate", "emergency_rate", "mean_plan_ms",
    "p95_plan_ms", "mean_step_ms", "mean_speed_mps", "delta_ds", "delta_sr", "delta_rc",
    "wins_sr", "losses_sr", "ties_sr", "delta_collisions_ped", "delta_collisions_veh",
    "delta_collisions_layout", "delta_mean_speed_mps", "slowdown_burden_ratio",
)
# A scenario can contribute to several axes. Repeated names within one
# upstream membership list still contribute only once to that axis.
ABILITY = {
    "Merging": {
        "CrossingBicycleFlow", "EnterActorFlow", "HighwayExit", "InterurbanActorFlow", "HighwayCutIn",
        "InterurbanAdvancedActorFlow", "MergerIntoSlowTrafficV2", "MergerIntoSlowTraffic",
        "NonSignalizedJunctionLeftTurn", "NonSignalizedJunctionRightTurn", "NonSignalizedJunctionLeftTurnEnterFlow",
        "ParkingExit", "SequentialLaneChange", "SignalizedJunctionLeftTurn", "SignalizedJunctionRightTurn",
        "SignalizedJunctionLeftTurnEnterFlow",
    },
    "Overtaking": {
        "Accident", "AccidentTwoWays", "ConstructionObstacle", "ConstructionObstacleTwoWays",
        "HazardAtSideLaneTwoWays", "HazardAtSideLane", "ParkedObstacleTwoWays", "ParkedObstacle",
        "VehicleOpensDoorTwoWays",
    },
    "Emergency_Brake": {
        "BlockedIntersection", "DynamicObjectCrossing", "HardBreakRoute", "OppositeVehicleTakingPriority",
        "OppositeVehicleRunningRedLight", "ParkingCutIn", "PedestrianCrossing", "ParkingCrossingPedestrian",
        "StaticCutIn", "VehicleTurningRoute", "VehicleTurningRoutePedestrian", "ControlLoss",
    },
    "Give_Way": {"InvadingTurn", "YieldToEmergencyVehicle"},
    "Traffic_Signs": {
        "BlockedIntersection", "OppositeVehicleTakingPriority", "OppositeVehicleRunningRedLight",
        "PedestrianCrossing", "VehicleTurningRoute", "VehicleTurningRoutePedestrian", "EnterActorFlow",
        "CrossingBicycleFlow", "NonSignalizedJunctionLeftTurn", "NonSignalizedJunctionRightTurn",
        "NonSignalizedJunctionLeftTurnEnterFlow", "SignalizedJunctionLeftTurn", "SignalizedJunctionRightTurn",
        "SignalizedJunctionLeftTurnEnterFlow", "T_Junction", "VanillaNonSignalizedTurn",
        "VanillaSignalizedTurnEncounterGreenLight", "VanillaSignalizedTurnEncounterRedLight",
        "VanillaNonSignalizedTurnEncounterStopsign",
    },
}


def _read(path):
    return decode_msg(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _routes(path):
    root = ET.parse(path).getroot()
    routes = {}
    for route in root.findall("route"):
        rid = route.get("id", "")
        if not re.fullmatch(r"[\w.-]+", rid) or not route.get("town", "").strip():
            raise ValueError("route requires an ID and town")
        if rid in routes:
            raise ValueError(f"duplicate XML route ID {rid}")
        routes[rid] = route
    if not routes:
        raise ValueError("empty Bench2Drive XML")
    return root, routes


def parse_bench2drive_xml(xml_path) -> list[dict]:
    _, routes = _routes(xml_path)
    return [dict(route_id=rid, town=r.attrib["town"],
                 scenario_types=[s.attrib["type"] for s in r.findall("./scenarios/scenario")])
            for rid, r in routes.items()]


def _route_geometry(route) -> dict:
    town = normalize_town(route.attrib["town"])
    nodes = route.findall("./waypoints/position") or route.findall("./waypoint")
    waypoints = tuple(_point(p.get("x"), p.get("y")) for p in nodes if "x" in p.attrib and "y" in p.attrib)
    if not waypoints:
        raise ValueError(f"route {route.attrib.get('id', '?')} missing waypoint coordinates")
    triggers = []
    for elem in route.findall("./scenarios//*"):
        if "x" in elem.attrib and "y" in elem.attrib:
            triggers.append(_point(elem.get("x"), elem.get("y")))
    return dict(town=town, waypoints=waypoints, wp_bounds=_bounds(waypoints), triggers=tuple(triggers))


def _box_gap(b1, b2) -> float:
    dx = max(0., b1[0] - b2[1], b2[0] - b1[1])
    dy = max(0., b1[2] - b2[3], b2[2] - b1[3])
    return dx if dy == 0. else (dy if dx == 0. else (dx * dx + dy * dy) ** 0.5)


def _polyline_distance(pts_a, bounds_a, pts_b, bounds_b, cutoff=float("inf")) -> float:
    if _box_gap(bounds_a, bounds_b) >= cutoff:
        return float("inf")
    best = cutoff
    for a, b in _segments(pts_a):
        for c, d in _segments(pts_b):
            dist = _distance(a, b, c, d)
            if dist < best:
                best = dist
                if best == 0.:
                    return 0.
    return best


def _geom_min_distance(dev_geom, ref_polylines, ref_triggers, best=float("inf")) -> float:
    for ref_bounds, ref_pts in ref_polylines:
        dist = _polyline_distance(dev_geom["waypoints"], dev_geom["wp_bounds"], ref_pts, ref_bounds, best)
        if dist < best:
            best = dist
    for trig in dev_geom["triggers"]:
        t_pts = (trig,)
        t_bounds = (trig[0], trig[0], trig[1], trig[1])
        for ref_bounds, ref_pts in ref_polylines:
            dist = _polyline_distance(t_pts, t_bounds, ref_pts, ref_bounds, best)
            if dist < best:
                best = dist
        for rtrig in ref_triggers:
            dist = ((trig[0] - rtrig[0]) ** 2 + (trig[1] - rtrig[1]) ** 2) ** 0.5
            if dist < best:
                best = dist
    for rtrig in ref_triggers:
        rt_pts = (rtrig,)
        rt_bounds = (rtrig[0], rtrig[0], rtrig[1], rtrig[1])
        dist = _polyline_distance(dev_geom["waypoints"], dev_geom["wp_bounds"], rt_pts, rt_bounds, best)
        if dist < best:
            best = dist
    return best


def _index_xml_geometry(xml_path):
    _, routes = _routes(xml_path)
    polylines, triggers = defaultdict(list), defaultdict(list)
    for route in routes.values():
        geom = _route_geometry(route)
        polylines[geom["town"]].append((geom["wp_bounds"], geom["waypoints"]))
        triggers[geom["town"]].extend(geom["triggers"])
    return routes, polylines, triggers


def _index_manifest_geometry(manifest_paths):
    polylines = defaultdict(list)
    sha256s = {}
    for path in manifest_paths:
        p = Path(path)
        sha256s[str(p)] = _sha(p)
        data = _read(p)
        corridors = data.get("corridors")
        if not isinstance(corridors, list) or not corridors:
            raise ValueError(f"manifest {p} has no corridors list")
        for item in corridors:
            town = normalize_town(item["town"])
            pts = []
            upstream = item.get("upstream_extension")
            if isinstance(upstream, dict) and upstream.get("route"):
                pts.extend(_point(pt[0], pt[1]) for pt in upstream["route"])
            if item.get("route"):
                pts.extend(_point(pt[0], pt[1]) for pt in item["route"])
            if not pts:
                raise ValueError(f"corridor in {p} missing route points")
            poly = tuple(pts)
            polylines[town].append((_bounds(poly), poly))
    return polylines, sha256s


def assert_routes_disjoint_from_official(
    dev_xml_path,
    official_xml_path,
    *,
    min_clearance_m: float = 100.0,
    excluded_xmls=(),
    excluded_manifests=(),
) -> dict:
    if not isfinite(min_clearance_m) or min_clearance_m < 0:
        raise ValueError("invalid min_clearance_m")
    _, dev = _routes(dev_xml_path)
    official, off_polys, off_trigs = _index_xml_geometry(official_xml_path)
    overlap = sorted(dev.keys() & official.keys())
    if overlap:
        raise ValueError(f"dev route IDs overlap official XML: {overlap}")
    ex_polys, ex_trigs = defaultdict(list), defaultdict(list)
    ex_xml_shas = {}
    for ex_path in excluded_xmls:
        ex_routes, polys, trigs = _index_xml_geometry(ex_path)
        ex_xml_shas[str(ex_path)] = _sha(ex_path)
        ex_overlap = sorted(dev.keys() & ex_routes.keys())
        if ex_overlap:
            raise ValueError(f"dev route IDs overlap excluded XML {ex_path}: {ex_overlap}")
        for town, items in polys.items():
            ex_polys[town].extend(items)
        for town, items in trigs.items():
            ex_trigs[town].extend(items)
    cohort_polys, manifest_shas = _index_manifest_geometry(excluded_manifests)

    min_off = float("inf")
    min_ex = float("inf")
    min_cohort = float("inf")
    for rid, route in dev.items():
        geom = _route_geometry(route)
        town = geom["town"]
        d_off = _geom_min_distance(geom, off_polys.get(town, ()), off_trigs.get(town, ()))
        if d_off < min_off:
            min_off = d_off
        if min_clearance_m > 0 and d_off < min_clearance_m:
            raise ValueError(
                f"FIREWALL_VIOLATION: dev route {rid} ({town}) official clearance {d_off:.4f} m < {min_clearance_m:.4f} m"
            )
        if excluded_xmls:
            d_ex = _geom_min_distance(geom, ex_polys.get(town, ()), ex_trigs.get(town, ()))
            if d_ex < min_ex:
                min_ex = d_ex
            if min_clearance_m > 0 and d_ex < min_clearance_m:
                raise ValueError(
                    f"FIREWALL_VIOLATION: dev route {rid} ({town}) excluded XML clearance {d_ex:.4f} m < {min_clearance_m:.4f} m"
                )
        if excluded_manifests:
            d_coh = _geom_min_distance(geom, cohort_polys.get(town, ()), ())
            if d_coh < min_cohort:
                min_cohort = d_coh
            if min_clearance_m > 0 and d_coh < min_clearance_m:
                raise ValueError(
                    f"FIREWALL_VIOLATION: dev route {rid} ({town}) cohort clearance {d_coh:.4f} m < {min_clearance_m:.4f} m"
                )
    return dict(
        dev_count=len(dev),
        official_count=len(official),
        overlap_count=0,
        overlap_ids=[],
        min_clearance_m=float(min_clearance_m),
        min_official_clearance_m=min_off if isfinite(min_off) else None,
        min_excluded_xml_clearance_m=min_ex if isfinite(min_ex) else None,
        min_cohort_clearance_m=min_cohort if isfinite(min_cohort) else None,
        dev_xml_sha256=_sha(dev_xml_path),
        official_xml_sha256=_sha(official_xml_path),
        excluded_xml_sha256s=ex_xml_shas,
        excluded_manifest_sha256s=manifest_shas,
    )


def _write_routes(root, routes, path, *inputs):
    target = Path(path)
    if any(target.resolve() == Path(src).resolve() or target.exists() and target.samefile(src)
           for src in inputs):
        raise ValueError("refusing to overwrite input XML")
    out = ET.Element(root.tag, root.attrib)
    out.extend(child for child in root if child.tag != "route")
    out.extend(routes)
    target.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(out).write(target, encoding="utf-8", xml_declaration=True)


def filter_disjoint_xml(
    source_xml,
    official_xml,
    out_xml,
    max_routes=None,
    *,
    min_clearance_m: float = 100.0,
    excluded_xmls=(),
    excluded_manifests=(),
    prefer_max_clearance: bool = False,
) -> dict:
    if max_routes is not None and (type(max_routes) is not int or max_routes < 1):
        raise ValueError("expected positive max_routes")
    if not isfinite(min_clearance_m) or min_clearance_m < 0:
        raise ValueError("invalid min_clearance_m")
    root, source = _routes(source_xml)
    official, off_polys, off_trigs = _index_xml_geometry(official_xml)
    ex_ids = set(official.keys())
    ex_polys, ex_trigs = defaultdict(list), defaultdict(list)
    for ex_path in excluded_xmls:
        ex_routes, polys, trigs = _index_xml_geometry(ex_path)
        ex_ids.update(ex_routes.keys())
        for town, items in polys.items():
            ex_polys[town].extend(items)
        for town, items in trigs.items():
            ex_trigs[town].extend(items)
    cohort_polys, _ = _index_manifest_geometry(excluded_manifests)

    candidates = []
    for rid, route in source.items():
        if rid in ex_ids:
            continue
        geom = _route_geometry(route)
        town = geom["town"]
        d_off = _geom_min_distance(geom, off_polys.get(town, ()), off_trigs.get(town, ()))
        if min_clearance_m > 0 and d_off < min_clearance_m:
            continue
        d_ex = _geom_min_distance(geom, ex_polys.get(town, ()), ex_trigs.get(town, ())) if excluded_xmls else float("inf")
        if min_clearance_m > 0 and d_ex < min_clearance_m:
            continue
        d_coh = _geom_min_distance(geom, cohort_polys.get(town, ()), ()) if excluded_manifests else float("inf")
        if min_clearance_m > 0 and d_coh < min_clearance_m:
            continue
        candidates.append((min(d_off, d_ex, d_coh), route))
    if prefer_max_clearance:
        candidates.sort(key=lambda item: item[0], reverse=True)
    kept = [route for _, route in candidates[:max_routes]]
    if not kept:
        raise ValueError("no disjoint routes")
    _write_routes(root, kept, out_xml, source_xml, official_xml, *excluded_xmls)
    return assert_routes_disjoint_from_official(
        out_xml,
        official_xml,
        min_clearance_m=min_clearance_m,
        excluded_xmls=excluded_xmls,
        excluded_manifests=excluded_manifests,
    )


def split_xml_balanced(official_xml_path, out_dir, num_shards) -> list[dict]:
    """Continuous round robin across town blocks balances both town and shard totals."""
    root, routes = _routes(official_xml_path)
    if type(num_shards) is not int or not 1 <= num_shards <= len(routes):
        raise ValueError("expected between one and route_count shards")
    towns = defaultdict(list)
    for route in routes.values():
        towns[route.attrib["town"]].append(route)
    ordered = [r for town in sorted(towns) for r in towns[town]]
    shards, ids = [], []
    for i in range(num_shards):
        path = Path(out_dir) / f"shard_{i:03d}.xml"
        _write_routes(root, ordered[i::num_shards], path, official_xml_path)
        rows = parse_bench2drive_xml(path)
        part = [row["route_id"] for row in rows]
        ids.extend(part)
        shards.append(dict(shard=i, path=str(path), count=len(part), route_ids=part,
                           town_counts=dict(Counter(row["town"] for row in rows))))
    if Counter(ids) != Counter(routes.keys()):
        raise ValueError("shards do not partition official route IDs exactly once")
    return shards


def _official(xml_path, *, require_complete=True):
    routes = {row["route_id"]: row for row in parse_bench2drive_xml(xml_path)}
    if require_complete and len(routes) != ROUTE_COUNT:
        raise ValueError(f"expected {ROUTE_COUNT} official XML routes, found {len(routes)}")
    return routes


def _state_audit():
    return dict(sensor_only_compliant=False, sensors=["sensor.speedometer"], apis=[
        "AutonomousAgent.set_global_plan", "AutonomousAgent.get_metric_info", "CarlaDataProvider.get_world",
        "CarlaDataProvider.get_map", "World.get_actors", "World.get_map", "World.cast_ray",
        "World.ground_projection", "Map.get_waypoint",
        "GlobalRoutePlanner.trace_route", "Waypoint.lane_width", "Waypoint.is_junction",
        "Actor.id", "Actor.attributes.role_name", "Actor.type_id", "Actor.bounding_box", "Actor.get_transform",
        "Actor.get_location", "Actor.get_velocity", "Actor.get_acceleration", "Actor.get_angular_velocity",
        "Vehicle.get_speed_limit", "Vehicle.is_at_traffic_light", "Vehicle.get_traffic_light_state",
        "Vehicle.get_traffic_light", "TrafficLight.get_stop_waypoints", "BasicAgent.get_global_planner",
        "BasicAgent.set_global_plan", "BasicAgent.run_step", "BehaviorAgent.set_target_speed", "BehaviorAgent.run_step",
    ])


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _check_registration(reg):
    if (reg.get("schema") != SCHEMA or reg.get("carla_version") != "0.9.15"
            or reg.get("track") not in ("B2D-S", "B2D-N") or reg.get("expected_route_count") != ROUTE_COUNT
            or reg.get("no_tuning_on_official_results") is not True
            or reg.get("predeclared_metrics") != list(PREDECLARED_METRICS)):
        raise ValueError("invalid external registration protocol")
    embargo = reg.get("outcome_embargo_policy")
    if (not _text(reg.get("controller_commit")) or not _text(reg.get("separate_storage_root"))
            or not (_text(embargo) or isinstance(embargo, dict) and embargo)):
        raise ValueError("missing controller, storage or embargo declaration")
    audit = reg.get("input_access_audit")
    if (not isinstance(audit, dict) or audit.get("sensor_only_compliant") is not (reg["track"] == "B2D-N")
            or not all(isinstance(audit.get(k), list) and all(map(_text, audit[k])) for k in ("apis", "sensors"))
            or not audit["sensors"] or (reg["track"] == "B2D-S" and not audit["apis"])):
        raise ValueError("input access audit disagrees with track")
    if reg["track"] == "B2D-N" and any(api.startswith(("World.", "Actor.", "Vehicle.", "CarlaDataProvider."))
                                       for api in audit["apis"]):
        raise ValueError("state access in sensor-only input audit")
    for key in ("official_xml_sha256", "expected_route_ids_digest", "bench2drive_repo_digest", "public_key_hex"):
        _digest(reg.get(key))
    for key in ("frozen_controller_digests", "adapter_digests", "bench2drive_file_digests"):
        pins = reg.get(key)
        if not isinstance(pins, dict) or not pins or not all(map(_text, pins)):
            raise ValueError(f"missing {key}")
        for digest in pins.values():
            _digest(digest)
    files = reg["bench2drive_file_digests"]
    if (not any("evaluator" in p for p in files) or not any("scenario_runner" in p for p in files)
            or files.get("official_xml") != reg["official_xml_sha256"]):
        raise ValueError("missing evaluator, scenario_runner or XML pin")
    roster = reg.get("comparator_roster")
    if not isinstance(roster, dict) or not roster:
        raise ValueError("empty comparator roster")
    for name, entry in roster.items():
        if not _text(name) or not isinstance(entry, dict) or type(entry.get("seed")) is not int:
            raise ValueError("expected arm entries with integer seeds")
        for key in ("config_digest", "settings_digest"):
            _digest(entry.get(key))
        if "tree_sha256" in entry:
            _digest(entry["tree_sha256"])


def build_external_registration(official_xml_path, *, signing_key: bytes | str, controller_commit: str,
                                frozen_controller_digests: dict, bench2drive_file_digests: dict,
                                comparator_roster: dict, separate_storage_root: str | Path,
                                outcome_embargo_policy: str | dict, adapter_digests: dict | None = None,
                                bench2drive_repo_digest: str | None = None, track: str = "B2D-S",
                                input_access_audit: dict | None = None) -> dict:
    """Bind raw file SHA-256s, a name-keyed roster and the canonical sorted ID list.

    Supply evaluator and scenario_runner file pins. By default the repository
    digest commits to that file manifest plus the XML. Arm config_digest covers
    the complete parsed adapter config. A B2D-N audit must be supplied explicitly.
    """
    routes = _official(official_xml_path)
    seed = bytes.fromhex(signing_key) if isinstance(signing_key, str) else signing_key
    if track == "B2D-N" and (input_access_audit is None or adapter_digests is None):
        raise ValueError("B2D-N requires its own adapter digests and input audit")
    if adapter_digests is None:
        adapter_digests = {name: _sha(Path(__file__).with_name(name))
                           for name in ("b2d_state_agent.py", "b2d_external_eval.py")}
    if input_access_audit is None and track == "B2D-S":
        input_access_audit = _state_audit()
    files = dict(bench2drive_file_digests)
    xml_sha = _sha(official_xml_path)
    if files.setdefault("official_xml", xml_sha) != xml_sha:
        raise ValueError("wrong official XML digest")
    if bench2drive_repo_digest is None:
        bench2drive_repo_digest = canonical_digest(files)
    reg = deepcopy(dict(
        schema=SCHEMA, track=track, input_access_audit=input_access_audit, controller_commit=controller_commit,
        frozen_controller_digests=frozen_controller_digests, adapter_digests=adapter_digests,
        bench2drive_repo_digest=bench2drive_repo_digest, bench2drive_file_digests=files,
        official_xml_sha256=xml_sha, expected_route_count=ROUTE_COUNT,
        expected_route_ids_digest=canonical_digest(sorted(routes)), carla_version="0.9.15",
        comparator_roster=comparator_roster, predeclared_metrics=list(PREDECLARED_METRICS),
        no_tuning_on_official_results=True, separate_storage_root=(
            str(separate_storage_root) if isinstance(separate_storage_root, Path) else separate_storage_root),
        outcome_embargo_policy=outcome_embargo_policy, public_key_hex=ed25519_public_key_from_seed(seed).hex(),
    ))
    _check_registration(reg)
    reg["signature"] = ed25519_sign(seed, bytes.fromhex(canonical_digest(reg))).hex()
    return reg


def verify_external_registration(reg, public_key_hex=None) -> bool:
    """Raise on tampering, a different pinned signer or an invalid declaration."""
    unsigned = dict(reg)
    signature = unsigned.pop("signature", None)
    _check_registration(unsigned)
    key = unsigned["public_key_hex"]
    if public_key_hex is not None and public_key_hex != key:
        raise ValueError("registration public key mismatch")
    if (not isinstance(signature, str) or not re.fullmatch("[0-9a-f]{128}", signature)
            or not ed25519_verify(bytes.fromhex(key), bytes.fromhex(canonical_digest(unsigned)),
                                  bytes.fromhex(signature))):
        raise ValueError("invalid Ed25519 registration signature")
    return True


def _number(value, name):
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError(f"invalid {name}")
    return value


def _index_records(result_jsons, routes, strict):
    if isinstance(result_jsons, (str, Path)):
        result_jsons = [result_jsons]
    indexed = {}
    unfinished = []
    for path in result_jsons:
        shard = _read(path)
        checkpoint = shard.get("_checkpoint")
        records = checkpoint.get("records") if isinstance(checkpoint, dict) else None
        if not isinstance(records, list):
            raise ValueError(f"missing _checkpoint.records in {path}")
        if (shard.get("entry_status", "Finished") != "Finished"
                or "progress" in checkpoint and checkpoint["progress"] != [len(records), len(records)]):
            if strict:
                raise ValueError(f"failed or incomplete evaluation in {path}")
            unfinished.append(str(path))
        for record in records:
            raw = record.get("route_id") if isinstance(record, dict) else None
            if not _text(raw):
                raise ValueError("missing route ID")
            match = re.fullmatch(r"RouteScenario_(.+)_rep0", raw)
            rid = match[1] if match else raw
            if rid not in routes:
                raise ValueError(f"extra or invalid route ID {raw}")
            if rid in indexed:
                raise ValueError(f"duplicate route ID {rid}")
            status = record.get("status")
            if not _text(status) or strict and status not in VALID_ROUTE_STATUSES:
                raise ValueError(f"failed or incomplete route {rid}, status {status!r}")
            indexed[rid] = record
    missing = sorted(routes.keys() - indexed.keys())
    if not indexed or strict and missing:
        raise ValueError(f"missing route IDs {missing}")
    return indexed, missing, unfinished


def _efficiency(messages):
    percentages = []
    for message in messages:
        match = re.search(r"\b\d+\.?\d*%", message) if isinstance(message, str) else None
        if not match:
            raise ValueError("invalid min_speed_infractions percentage")
        value = float(match[0][:-1])
        if value <= 1000.:
            percentages.append(value)
    return fmean(percentages) if percentages else None


def _route_result(route, record):
    scores, infractions = record.get("scores"), record.get("infractions")
    if (not isinstance(scores, dict) or not isinstance(infractions, dict)
            or not all(isinstance(v, list) for v in infractions.values())):
        raise ValueError(f"malformed scores or infractions on route {route['route_id']}")
    success = record["status"] in ("Completed", "Perfect") and not any(
        v for k, v in infractions.items() if k != "min_speed_infractions")
    return dict(
        **route, status=record["status"], success=success,
        driving_score=_number(scores.get("score_composed"), "score_composed"),
        route_completion=_number(scores.get("score_route"), "score_route"),
        infraction_penalty=_number(scores.get("score_penalty"), "score_penalty"),
        collision_breakdown={key: len(infractions.get(key, ())) for key in INFRACTIONS},
        driving_efficiency=_efficiency(infractions.get("min_speed_infractions", ())),
        junction_completion=record.get("junction_completion"),
    )


def _ability_scores(rows):
    """The upstream sign axis counts both route success and junction passage.

    Plain leaderboard JSON lacks the 1 m first-junction index. Keep the
    scenario-only result explicitly identified until that evidence is available.
    An empty axis has no denominator and is left undefined.
    """
    samples = {axis: [] for axis in ABILITY}
    junctions, missing = [], []
    for rid, row in rows.items():
        scenario = next(iter(row["scenario_types"]), None)
        for axis, scenarios in ABILITY.items():
            if scenario in scenarios:
                samples[axis].append(row["success"])
        if scenario not in ABILITY["Traffic_Signs"]:
            continue
        violations = row["collision_breakdown"]
        threshold = row["junction_completion"]
        if violations["stop_infraction"] or violations["red_light"]:
            junctions.append(False)
        elif threshold is None:
            missing.append(rid)
        else:
            junctions.append(row["route_completion"] / 100. > _number(threshold, "junction_completion"))
    if not missing:
        samples["Traffic_Signs"].extend(junctions)
    scores = {axis: fmean(values) if values else None for axis, values in samples.items()}
    scores["mean"] = fmean(scores.values()) if None not in scores.values() else None
    return scores, missing


def _smoothness(metrics):
    """Bench2Drive's strict comfort bounds, in non-overlapping 20-frame segments."""
    import numpy as np
    from scipy.signal import savgol_filter

    if len(metrics) < 3 or any(str(i) not in metrics for i in range(len(metrics))):
        raise ValueError("expected at least three contiguous metric frames")
    frames = [metrics[str(i)] for i in range(len(metrics))]
    results = []
    for i in range(0, len(frames), 20):
        segment = frames[i:i + 20]
        if len(segment) < 20 and i:
            break

        def vectors(name):
            values = np.asarray([row[name] for row in segment], dtype=float)
            if values.shape != (len(segment), 3) or not np.isfinite(values).all():
                raise ValueError(f"invalid metric vector {name}")
            return values

        def smooth(values, derivative=0):
            return savgol_filter(values, min(7, len(values)), 2, deriv=derivative, delta=.1)

        acc = vectors("acceleration")[:, :2]
        lon = smooth((acc * vectors("forward_vector")[:, :2]).sum(axis=1))
        lat = smooth((acc * vectors("right_vector")[:, :2]).sum(axis=1))
        magnitude = smooth(np.linalg.norm(acc, axis=1))
        angular = vectors("angular_velocity")[:, 2]
        turns = np.rint(np.diff(angular, prepend=angular[0]) / (2 * np.pi))
        yaw = smooth(angular - 2 * np.pi * np.cumsum(turns))
        # Upstream applies the same order-zero yaw filter for both yaw bounds.
        results.append(bool(np.all((lon > -4.05) & (lon < 2.40) & (abs(lat) < 4.89)
                                   & (abs(smooth(magnitude, 1)) < 8.37) & (abs(smooth(lon, 1)) < 4.13)
                                   & (abs(yaw) < 1.93) & (abs(yaw) < .95))))
    return fmean(results)


def _sidecar_name(record, rid):
    name = record.get("save_name", record["route_id"])
    if not _text(name) or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"invalid save_name on route {rid}")
    if name.startswith("RouteScenario_") and not re.match(rf"RouteScenario_{re.escape(rid)}_rep0(?:_|$)", name):
        raise ValueError(f"save_name disagrees with route {rid}")
    return name


def _verify_worker(data, name, roster, arm):
    if (not _text(arm) or data.get("arm_name") != arm or data.get("save_name") != name
            or data.get("track", "B2D-S") != "B2D-S"):
        raise ValueError(f"wrong telemetry identity for {name}")
    entry = roster.get(arm) if roster is not None else None
    if roster is not None and (entry is None or entry["config_digest"] != data.get("config_digest")):
        raise ValueError(f"unregistered arm or wrong config_digest for {name}")
    summary = data.get("summary", {})
    if not isinstance(summary, dict):
        raise ValueError(f"malformed telemetry summary for {name}")
    ack = data.get("worker_ack", summary.get("worker_ack"))
    if summary.get("worker_ack", ack) != ack:
        raise ValueError(f"inconsistent worker_ack for {name}")
    if arm in CARLA_ARMS:
        if ack is not None:
            raise ValueError("CARLA comparator unexpectedly declared a worker")
        return
    # Standalone runs use the independent frozen pins, never the first
    # telemetry file as an authority for subsequent workers.
    expected = entry["settings_digest"] if entry else _frozen_workers_v43()["settings_digest"].get(arm)
    worker_arm = "HEGEL_TREE" if arm in ("empty_v3_T1", "V4.2", "V5_full") else arm
    if (not expected or not isinstance(ack, dict) or ack.get("ok") is not True
            or ack.get("arm", worker_arm) != worker_arm
            or ack.get("settings_digest") != expected or data.get("expected_settings_digest") not in (None, expected)):
        raise ValueError(f"missing worker_ack or settings_digest mismatch for {name}")
    if entry and "tree_sha256" in entry and ack.get("tree_sha256") != entry["tree_sha256"]:
        raise ValueError(f"worker tree_sha256 mismatch for {name}")


def _add_telemetry(data, row, totals, plans):
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"missing telemetry steps for {row['route_id']}")
    counts = Counter(total_steps=len(steps))
    for i, step in enumerate(steps):
        if not isinstance(step, dict) or step.get("step", i) != i:
            raise ValueError("noncontiguous telemetry steps")
        for key, count in (("overlay_override", "override_steps"), ("trigger_activate", "trigger_activate_steps"),
                           ("emergency_active", "emergency_active_steps")):
            if type(step.get(key)) is not bool:
                raise ValueError(f"missing or invalid {key}")
            counts[count] += step[key]
        for key in ("plan_ms", "step_ms", "speed_mps"):
            counts[key] += _number(step.get(key), key)
        plans.append(step["plan_ms"])
    summary = data.get("summary", {})
    for key in ("total_steps", "override_steps", "trigger_activate_steps", "emergency_active_steps"):
        if summary.get(key, counts[key]) != counts[key]:
            raise ValueError(f"telemetry {key} disagrees with steps")
    row.update(mean_speed_mps=counts["speed_mps"] / len(steps), total_steps=len(steps))
    if data.get("junction_completion") is not None:
        if row["junction_completion"] not in (None, data["junction_completion"]):
            raise ValueError(f"inconsistent junction evidence for route {row['route_id']}")
        row["junction_completion"] = data["junction_completion"]
    totals.update(counts)


def _telemetry_result(totals, plans):
    n = totals["total_steps"]
    return dict(total_steps=n, override_steps=totals["override_steps"],
                overlay_activation_rate=totals["override_steps"] / n,
                trigger_rate=totals["trigger_activate_steps"] / n, emergency_rate=totals["emergency_active_steps"] / n,
                mean_plan_ms=fmean(plans), p95_plan_ms=sorted(plans)[ceil(.95 * n) - 1],
                mean_step_ms=totals["step_ms"] / n, mean_speed_mps=totals["speed_mps"] / n)


def _bind_registration(registration, public_key_hex, routes, xml_sha):
    if registration is None:
        if public_key_hex is not None:
            raise ValueError("a pinned public key requires a registration")
        return None
    if isinstance(registration, (str, Path)):
        registration = _read(registration)
    verify_external_registration(registration, public_key_hex)
    if (registration["official_xml_sha256"] != xml_sha
            or registration["expected_route_ids_digest"] != canonical_digest(sorted(routes))):
        raise ValueError("official XML does not match registration")
    return registration


def merge_and_score_b2d_arm(result_jsons, official_xml_path, *, telemetry_dir=None, metric_dir=None,
                            require_complete=True, registration=None, arm_name=None, public_key_hex=None,
                            junction_completions=None) -> dict:
    """Score a bijection, or explicitly request a partial engineering preview.

    Supply telemetry from the MAP adapter or junction_completions keyed by XML
    ID for the second Traffic_Signs criterion. A registration pins the arm's
    config and settings. Standalone telemetry requires frozen worker settings.
    """
    routes = _official(official_xml_path, require_complete=require_complete)
    xml_sha = _sha(official_xml_path)
    reg = _bind_registration(registration, public_key_hex, routes, xml_sha)
    roster = reg["comparator_roster"] if reg else None
    if reg and telemetry_dir is not None and reg["track"] != "B2D-S":
        raise ValueError("state adapter telemetry cannot be used for B2D-N")
    records, missing, unfinished = _index_records(result_jsons, routes, require_complete)
    rows, totals, plans, names = {}, Counter(), [], set()
    config_digests = set()
    for rid in sorted(records):
        record = records[rid]
        row = _route_result(routes[rid], record)
        if telemetry_dir is not None or metric_dir is not None:
            name = _sidecar_name(record, rid)
            if name in names:
                raise ValueError(f"duplicate save_name {name}")
            names.add(name)
        if telemetry_dir is not None:
            path = Path(telemetry_dir) / f"{name}_telemetry.json"
            if not path.is_file():
                raise ValueError(f"missing telemetry for route {rid}")
            data = _read(path)
            if arm_name is None:
                arm_name = data.get("arm_name")
            _verify_worker(data, name, roster, arm_name)
            config_digests.add(data.get("config_digest"))
            _add_telemetry(data, row, totals, plans)
        if metric_dir is not None:
            metrics = _read(Path(metric_dir) / name / "metric_info.json")
            if "total_steps" in row and row["total_steps"] != len(metrics):
                raise ValueError(f"metric and telemetry length mismatch on route {rid}")
            row["driving_smoothness"] = _smoothness(metrics)
        if junction_completions is not None and rid in junction_completions:
            threshold = junction_completions[rid]
            if row["junction_completion"] not in (None, threshold):
                raise ValueError(f"inconsistent junction evidence for route {rid}")
            row["junction_completion"] = threshold
        rows[rid] = row
    if len(config_digests) > 1:
        raise ValueError("mixed arm configurations")
    if reg and arm_name not in roster:
        raise ValueError("expected a registered arm_name")
    abilities, missing_junctions = _ability_scores(rows)
    efficiencies = [r["driving_efficiency"] for r in rows.values() if r["driving_efficiency"] is not None]
    report = dict(
        arm_name=arm_name, official_xml_sha256=xml_sha, route_count=len(rows), missing_route_ids=missing,
        unfinished_shards=unfinished, complete=not missing and not unfinished and len(rows) == ROUTE_COUNT and all(
            r["status"] in VALID_ROUTE_STATUSES for r in rows.values()),
        driving_score=fmean(r["driving_score"] for r in rows.values()),
        route_completion=fmean(r["route_completion"] for r in rows.values()),
        infraction_penalty=fmean(r["infraction_penalty"] for r in rows.values()),
        success_rate=fmean(r["success"] for r in rows.values()),
        collision_breakdown={k: sum(r["collision_breakdown"][k] for r in rows.values()) for k in INFRACTIONS},
        driving_efficiency=fmean(efficiencies) if efficiencies else None, efficiency_route_count=len(efficiencies),
        ability_scores=abilities, missing_junction_route_ids=missing_junctions,
        traffic_signs_scoring="scenario_only" if missing_junctions else "scenario_and_junction",
        per_route=rows,
    )
    report["ability_scores_exact"] = not missing_junctions and abilities["mean"] is not None
    if reg:
        report.update(registration_digest=canonical_digest(reg), track=reg["track"])
    if telemetry_dir is not None:
        report.update(_telemetry_result(totals, plans))
    if metric_dir is not None:
        report["driving_smoothness"] = fmean(r["driving_smoothness"] for r in rows.values())
    return report


def paired_route_comparison(base_report, cand_report) -> dict:
    """Equal-route candidate minus base deltas, with total event-count changes.

    Slowdown is sum(max(base_speed - candidate_speed, 0)) / sum(base_speed)
    over paired route means. Faster routes cannot cancel another route's loss.
    Speed comparisons are undefined without complete speed data on both arms.
    """
    base, cand = base_report["per_route"], cand_report["per_route"]
    ids = sorted(base)
    if not ids or ids != sorted(cand):
        raise ValueError("expected identical nonempty paired route IDs")
    for key in ("official_xml_sha256", "registration_digest", "track"):
        if base_report.get(key) != cand_report.get(key):
            raise ValueError(f"pair disagrees on {key}")
    deltas, speeds = {}, []
    for rid in ids:
        a, b = base[rid], cand[rid]
        if a["route_id"] != rid or b["route_id"] != rid:
            raise ValueError("miskeyed paired route")
        speed = None
        if "mean_speed_mps" in a and "mean_speed_mps" in b:
            speed = b["mean_speed_mps"] - a["mean_speed_mps"]
            speeds.append((a["mean_speed_mps"], speed))
        events = {k: b["collision_breakdown"][k] - a["collision_breakdown"][k] for k in INFRACTIONS[:3]}
        deltas[rid] = dict(delta_ds=b["driving_score"] - a["driving_score"],
                           delta_sr=int(b["success"]) - int(a["success"]),
                           delta_rc=b["route_completion"] - a["route_completion"],
                           delta_collisions_ped=events["collisions_pedestrian"],
                           delta_collisions_veh=events["collisions_vehicle"],
                           delta_collisions_layout=events["collisions_layout"], delta_mean_speed_mps=speed)
    sr = Counter(row["delta_sr"] for row in deltas.values())
    report = {k: fmean(d[k] for d in deltas.values()) for k in ("delta_ds", "delta_sr", "delta_rc")}
    for key in ("delta_collisions_ped", "delta_collisions_veh", "delta_collisions_layout"):
        report[key] = sum(d[key] for d in deltas.values())
    speed_delta = slowdown = None
    if len(speeds) == len(ids):
        speed_delta = fmean(d for _, d in speeds)
        denominator = fsum(v for v, _ in speeds)
        if denominator > 0:
            slowdown = fsum(max(0., -d) for _, d in speeds) / denominator
    return dict(report, route_count=len(ids), wins_sr=sr[1], losses_sr=sr[-1], ties_sr=sr[0],
                delta_mean_speed_mps=speed_delta, slowdown_burden_ratio=slowdown, per_route=deltas)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-disjoint-val", metavar="SOURCE_XML", help="filter to --out-xml")
    mode.add_argument("--split-xml", metavar="OUT_DIR", help="write balanced shards of --official-xml")
    mode.add_argument("--build-registration", metavar="SPEC_JSON", help="sign a registration with --signing-key-file")
    mode.add_argument("--verify-registration", metavar="REG_JSON", help="optionally check --official-xml as well")
    mode.add_argument("--score-arm", metavar="SHARD_JSON", nargs="+")
    mode.add_argument("--compare-arms", nargs=2, metavar=("BASE_JSON", "CAND_JSON"))
    parser.add_argument("--official-xml")
    parser.add_argument("--out-xml")
    parser.add_argument("--max-routes", type=int)
    parser.add_argument("--min-clearance-m", type=float, default=100.0)
    parser.add_argument("--excluded-xml", action="append", default=[])
    parser.add_argument("--excluded-manifest", action="append", default=[])
    parser.add_argument("--prefer-max-clearance", action="store_true")
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--signing-key-file", type=Path, help="file containing the hex Ed25519 seed")
    parser.add_argument("--public-key-hex", help="independently pinned signer")
    parser.add_argument("--registration", help="signed roster to bind during --score-arm")
    parser.add_argument("--arm-name", help="check telemetry arm or identify a registered arm")
    parser.add_argument("--telemetry-dir")
    parser.add_argument("--metric-dir")
    parser.add_argument("--junction-completions", help="JSON of first-junction clearance fractions by route ID")
    parser.add_argument("--allow-partial", action="store_true", help="engineering preview only")
    parser.add_argument("--out", type=Path, help="write report JSON here instead of stdout")
    args = parser.parse_args(argv)
    xml = args.official_xml
    if not xml and not (args.verify_registration or args.compare_arms):
        parser.error("--official-xml is required for this action")
    try:
        if args.make_disjoint_val:
            if not args.out_xml:
                parser.error("--out-xml is required")
            result = filter_disjoint_xml(
                args.make_disjoint_val,
                xml,
                args.out_xml,
                args.max_routes,
                min_clearance_m=args.min_clearance_m,
                excluded_xmls=args.excluded_xml,
                excluded_manifests=args.excluded_manifest,
                prefer_max_clearance=args.prefer_max_clearance,
            )
        elif args.split_xml:
            result = split_xml_balanced(xml, args.split_xml, args.num_shards)
        elif args.build_registration:
            if not args.signing_key_file:
                parser.error("--signing-key-file is required")
            result = build_external_registration(xml, signing_key=args.signing_key_file.read_text().strip(),
                                                 **_read(args.build_registration))
        elif args.verify_registration:
            reg = _read(args.verify_registration)
            if xml:
                _bind_registration(reg, args.public_key_hex, _official(xml), _sha(xml))
            else:
                verify_external_registration(reg, args.public_key_hex)
            result = dict(verified=True, registration_digest=canonical_digest(reg), public_key_hex=reg["public_key_hex"])
        elif args.score_arm:
            result = merge_and_score_b2d_arm(
                args.score_arm, xml, telemetry_dir=args.telemetry_dir, metric_dir=args.metric_dir,
                registration=args.registration, arm_name=args.arm_name, public_key_hex=args.public_key_hex,
                require_complete=not args.allow_partial,
                junction_completions=_read(args.junction_completions) if args.junction_completions else None)
        else:
            result = paired_route_comparison(*map(_read, args.compare_arms))
        encoded = json.dumps(result, allow_nan=False, sort_keys=True, indent=2)
        if args.out:
            args.out.write_text(encoded + "\n", encoding="utf-8")
        else:
            print(encoded)
    except (OSError, ValueError, TypeError, KeyError, ET.ParseError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
