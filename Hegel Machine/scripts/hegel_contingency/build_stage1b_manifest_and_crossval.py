"""Build, probe-carla-map (3.8 + CARLA), then verify-crossval (3.11).

For a replacement, run extract-town13-candidates (3.8 + CARLA), then
build-2c (3.11) against the archived manifest and failed receipt. Pin the
extraction SHA independently for both build-2c and build-2a. The reduced
design requires a replay proving all eight candidates were rejected.
Re-probe and verify the new manifest in both cases. No command uses a CARLA server.

Each command takes the same OpenDRIVE directory and both official route XMLs
in census order. The default trust anchor is the Turn-14 pure-Python census.
Supply an independently trusted canonical census SHA-256 for any other design.
All outputs must be new files. A failed geometry check writes a diagnostic
receipt and exits 1. A passing verify-crossval prints the packet SHA and the
canonical registration digest. Independently review and commit its
geometry_evidence_bundle under docs/hegel_contingency/geometry_evidence_v4/
as <manifest_sha256>.json before registration.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import unquote
import xml.etree.ElementTree as ET


_ROOT = Path(__file__).resolve().parents[2]
_CENSUS = (_ROOT / "docs/hegel_contingency/turn14_receipts"
           / "t14_selection_v4_offline_geometry_census_receipt.json")
_CENSUS_SHA256 = "f421f6b01b2cbf6592f79d17c027b507f1a26f689cd59cc374d907631205339b"
_CARLA_CENSUS = _CENSUS.with_name("t14_selection_v4_carla_map_offline_census_receipt.json")
_CARLA_CENSUS_FILE_SHA256 = "0f8672b990ac812e7880bdb261b3aa0101b527cfdc26a300fa81f9875639cb82"
TURN14_CARLA_CENSUS_SHA256 = "ba3105a0a156e6cbe7c668190921147bd98ae098a733cd891aff823f8ada97c4"
TURN14_CARLA_SOURCE = "carla_map_v2_candidates_offline"
TURN14_TOWN13_UIDS = (
    "corridor-caa96124a0f2087565b417610febbd0e30ba6ebca05dbd6a8a688fab622ee1e9",
    "corridor-28552913b03386bc4f96e9d8cf2c72b503bfd523d2bf3845bded00aa64165340",
    "corridor-040bf94cc68863ac800e688adda33e1ca3f822363e5bc68552d4d8fa644e25ec",
    "corridor-c099545e08794e958a67d3c22af07bc6d651377325c35311d173f5ca83b0a6d5",
    "corridor-29b0949bc2b8c393ba89b9d1437f8e72fb05e0eebc86b873f41f8ab85c87caa0",
    "corridor-b8d5d3b4cfb032ac35c13673e3a8dcc5f5c53fb034a7dc640f2822fee35ac363",
    "corridor-962578ab7162906d4a79a4fb2d45128b72cb810717c9649a7cd6c93ce8a07ac5",
    "corridor-5d31e306f0402ff1aa45025da6f02fbe6cd93adcff1608053d267938d5a4a5d3",
)
_PROBE_SCHEMA = "selection-v4-carla-map-probe/2"
_CROSSVAL_SCHEMA = "selection-v4-carla-map-crossval/2"
_CANDIDATE_SCHEMA = "selection-v4-carla-map-town13-candidates/2"
_TOWNS = {"Town11": 7, "Town12": 2, "Town13": 6}
_DESIGNS = {
    "stage_1b_15": ("selection-v4/1", "opendrive", _TOWNS),
    "stage_1b_15_2c": ("selection-v4/2", "opendrive+carla_map_linked", {"Town11": 6, "Town12": 2, "Town13": 7}),
    "stage_1b_12_2a": ("selection-v4/2", "opendrive", {"Town11": 6, "Town12": 2, "Town13": 4}),
}
_MAPS = {*_TOWNS, "Town10HD", "Town15", *("Town%02d" % i for i in range(1, 8))}


# The 3.8 process cannot import the selection package. Keep its file gate
# and JSON encoding consistent with selection_v4 and ipc_protocol.
def _check_path(path, suffix):
    for name in (path, path.resolve()):
        label = unquote(str(name)).casefold()
        if (re.search(r"episode|shard|result|outcome(?![-_ ]?blind)|rollout|forensic|halos_eval_only|halos-366"
                      r"|(?<![a-z0-9])(?:sealed[-_ ]?t|track[-_ ]?n)(?![a-z0-9])", label)
                or suffix != ".xml" and ("bench2drive220" in label or "bench2drive_0.0.4_val" in label)
                or suffix and name.suffix.lower() != suffix):
            raise ValueError("FIREWALL_VIOLATION: disallowed geometry path %s" % path)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _digest(obj):
    return sha256(_canonical(obj).encode("utf-8")).hexdigest()


def _object(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate JSON key")
    return obj


def _read_sealed(path, schema):
    _check_path(path, ".json")
    data = json.loads(path.read_bytes(), object_pairs_hook=_object)
    expected = schema if isinstance(schema, tuple) else (schema,)
    if (not isinstance(data, dict) or data["schema"] not in expected
            or type(data["simulator_rollouts_executed"]) is not int or data["simulator_rollouts_executed"] != 0
            or data["sha256"] != _digest({k: v for k, v in data.items() if k != "sha256"})):
        raise ValueError("invalid sealed offline %s document" % (schema,))
    return data


def _town(name):
    leaf = name.strip().replace("\\", "/").split("/")[-1].partition(".")[0]
    match = re.fullmatch(r"town(\d+)(hd)?(?:_opt)*", leaf, re.I)
    if not match:
        raise ValueError("invalid CARLA town %s" % name)
    return "Town%02d%s" % (int(match[1]), "HD" if match[2] else "")


def _maps(args):
    if args.xodr_dir:
        _check_path(args.xodr_dir, None)
        pairs = [(p.stem, p) for p in sorted(args.xodr_dir.rglob("*.xodr"))]
    else:
        pairs = []
        for item in args.xodr:
            name, _, path = item.partition("=")
            if not path:
                raise ValueError("expected --xodr TOWN=PATH")
            pairs.append((name, Path(path)))
    maps, seen = {}, set()
    for name, path in pairs:
        _check_path(path, ".xodr")
        town = _town(name)
        for spelling in (path, path.resolve()):
            if re.fullmatch(r"town\d+(hd)?(?:_opt)*", spelling.stem, re.I) and _town(spelling.stem) != town:
                raise ValueError("OpenDRIVE town mismatch")
        if (args.xodr_dir and town in maps and maps[town].stem != path.stem
                and maps[town].read_bytes() == path.read_bytes()):
            continue  # Byte-identical CARLA TownNN and TownNN_Opt aliases.
        if town in maps or path.resolve() in seen:
            raise ValueError("duplicate OpenDRIVE town or file for %s" % town)
        maps[town] = path
        seen.add(path.resolve())
    if args.command == "extract-town13-candidates" and set(maps) == {"Town13"}:
        return maps
    if set(maps) != _MAPS:
        raise ValueError("all 12 Turn-14 OpenDRIVE towns required")
    return maps


def _road_queries(nodes):
    """Yield XYZ and vertex status in XML order, filling XY chords at <= 1 m."""
    points = [(float(p.attrib["x"]), float(p.attrib["y"]), float(p.get("z", "0"))) for p in nodes]
    yield points[0], True
    for a, b in zip(points, points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        steps = max(1, math.ceil(math.sqrt(dx*dx + dy*dy)))
        for i in range(1, steps):
            yield tuple(u + (v-u)*i/steps for u, v in zip(a, b)), False
        yield b, True


def _official_points(paths, pins):
    """Preserve document, route and waypoint order for road-ID replay."""
    towns = {town: [] for town in _TOWNS}
    for path, pin in zip(paths, pins):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("official route XML pin mismatch")
        for route in ET.fromstring(raw).findall("route"):
            town = _town(route.attrib["town"])
            if town in towns:
                nodes = route.findall("waypoints/position") or route.findall("waypoint")
                if not nodes:
                    raise ValueError("missing official route waypoints")
                towns[town].append(_road_queries(nodes))
    return towns


def _project(carla, road_map, point):
    x, y, z = point
    return road_map.get_waypoint(carla.Location(x=x, y=y, z=z), project_to_road=True,
                                 lane_type=carla.LaneType.Driving)


def _official_projection(carla, road_map, point, is_vertex):
    wp = _project(carla, road_map, point)
    if wp is None:
        return dict(road_id=None, lane_id=None, xyz=None, dist_m=None, is_vertex=is_vertex)
    p = wp.transform.location
    xyz = [p.x, p.y, p.z]
    return dict(road_id=wp.road_id, lane_id=wp.lane_id, xyz=xyz,
                dist_m=math.dist(point, xyz), is_vertex=is_vertex)


def _record(carla, w):
    if w is None:
        return None
    transform = w.transform
    p, r = transform.location, transform.rotation
    return dict(road_id=w.road_id, lane_id=w.lane_id, driving=w.lane_type == carla.LaneType.Driving,
                width_m=w.lane_width, xyz=[p.x, p.y, p.z], yaw_deg=r.yaw, pitch_deg=r.pitch)


def _sample(carla, wp, index, sign):
    def successors(w):
        return [_record(carla, other) for other in w.next(5.0)]

    adjacent, adjacent_next = None, []
    if wp is not None and 28 <= index <= 32:  # Base points 13..17 after the 15-point extension.
        adjacent = wp.get_right_lane() if sign > 0 else wp.get_left_lane()
        if adjacent is not None:
            # Across a centreline, the neighbour travels toward decreasing sample indices.
            last = 28 if adjacent.lane_id * wp.lane_id < 0 else 32
            if index != last:
                adjacent_next = successors(adjacent)
    return dict(waypoint=_record(carla, wp), next=successors(wp) if wp is not None and index < 40 else [],
                adjacent=_record(carla, adjacent), adjacent_next=adjacent_next)


def _angle(a, b=0.):
    return abs((a - b + 180.) % 360. - 180.)


def _offset(origin, point):
    dx, dy = (point["xyz"][i] - origin["xyz"][i] for i in (0, 1))
    yaw = math.radians(origin["yaw_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    return dx*c + dy*s, dy*c - dx*s


def _driving(point):
    return (point and point["driving"] and point["lane_id"] and point["width_m"] >= 2.8
            and _angle(point["pitch_deg"]) <= 2.)


def _straight(origin, point, distance):
    along, across = _offset(origin, point)
    return (_driving(point) and abs(along - distance) <= .5 and abs(across) <= .45
            and _angle(point["yaw_deg"], origin["yaw_deg"]) <= 1.5)


def _matches(point, target):
    return (_driving(point) and point["road_id"] == target["road_id"] and point["lane_id"] == target["lane_id"]
            and math.dist(point["xyz"], target["xyz"]) <= .45
            and _angle(point["yaw_deg"], target["yaw_deg"]) <= 1.5)


def _link(carla, start, end):
    """Identify the unique 1 m chain bridging one 5 m interval, including connectors."""
    if start is None or end is None:
        return []
    origin, target = _record(carla, start), _record(carla, end)
    if not any(_matches(_record(carla, wp), origin) for wp in end.previous(5.)):
        return []
    chains = [(start, [])]
    for distance in range(1, 5):
        extended = []
        for current, chain in chains:
            for wp in current.next(1.):
                point = _record(carla, wp)
                if _straight(origin, point, distance):
                    extended.append((wp, chain + [point]))
        chains = extended
    paths = [chain for wp, chain in chains
             if any(_matches(_record(carla, p), target) for p in wp.next(1.))]
    # A fork that rejoins before the next sample has an ambiguous road inventory.
    return paths[0] if len(paths) == 1 else []


def _windows(carla, road_map):
    """Replay the Turn-14 _v2_candidates producer with a 15-point extension.

    Follow its heading/road/lane/station tie break and paved-footprint test.
    Strict linked-road checks come later so they cannot hide a census row.
    """
    for start in road_map.generate_waypoints(5.):
        origin = _record(carla, start)
        if not _driving(origin):
            continue
        path = [start]
        for i in range(1, 41):
            choices = path[-1].next(5.)
            if not choices:
                break
            wp = min(choices, key=lambda w: (_angle(w.transform.rotation.yaw, origin["yaw_deg"]),
                                             w.road_id, w.lane_id, w.s))
            if not _straight(origin, _record(carla, wp), 5.*i):
                break
            path.append(wp)
        if len(path) != 41:
            continue
        for sign in (-1, 1):
            for wp in path[28:33]:
                adj = wp.get_right_lane() if sign > 0 else wp.get_left_lane()
                if not adj or adj.lane_type != carla.LaneType.Driving or adj.lane_width < 2.8:
                    break
                _, across = _offset(_record(carla, wp), _record(carla, adj))
                if not 2.9 <= sign * across <= 4.5:
                    break
            else:
                yield path, sign


def _raw_candidates(carla, road_map):
    found = {}
    count = 0
    for path, sign in _windows(carla, road_map):
        count += 1
        route = [_record(carla, wp)["xyz"] for wp in path[15:]]
        uid = "corridor-" + _digest(["Town13", route, sign])
        if uid not in TURN14_TOWN13_UIDS:
            continue
        observation = dict(sign=sign, samples=[_sample(carla, wp, i, sign) for i, wp in enumerate(path)],
                           links=[_link(carla, a, b) for a, b in zip(path, path[1:])])
        if found.setdefault(uid, observation) != observation:
            raise ValueError("ambiguous Turn-14 reconstruction of " + uid)
    if set(found) != set(TURN14_TOWN13_UIDS):
        raise ValueError("missing Turn-14 Town13 observations: " + str(sorted(set(TURN14_TOWN13_UIDS)-set(found))))
    audit = [dict(corridor_uid=uid, observation_sha256=_digest(found[uid]),
                  missing_link_intervals=[i for i, link in enumerate(found[uid]["links"]) if not link])
             for uid in TURN14_TOWN13_UIDS]
    return dict(candidates=[found[uid] for uid in TURN14_TOWN13_UIDS], turn14_audit=audit, candidate_windows=count)


def _turn14_carla_census():
    # The Turn-14 map producer used canonical_digest, unlike the pure-XODR
    # packet. Authenticate the archived bytes and canonical field together.
    _check_path(_CARLA_CENSUS, ".json")
    raw = _CARLA_CENSUS.read_bytes()
    if sha256(raw).hexdigest() != _CARLA_CENSUS_FILE_SHA256:
        raise ValueError("unexpected Turn-14 CARLA census bytes")
    historical = json.loads(raw, object_pairs_hook=_object)
    if (historical["schema"] != "selection-v4-carla-map-offline-census/1"
            or type(historical["simulator_rollouts_executed"]) is not int
            or historical["simulator_rollouts_executed"] != 0
            or historical["sha256"] != TURN14_CARLA_CENSUS_SHA256
            or historical["candidate_source"] != TURN14_CARLA_SOURCE
            or tuple(historical["per_town"]["Town13"]["corridor_uids"]) != TURN14_TOWN13_UIDS):
        raise ValueError("wrong Turn-14 CARLA census or producer")
    return historical


def _extract(census, maps, official_xmls):
    import carla

    town = "Town13"
    historical = _turn14_carla_census()
    pin = census["opendrive_sha256_by_town"][town]
    stats = historical["per_town"][town]
    if (historical["opendrive_sha256_by_town"][town] != pin
            or any(historical[k] != census[k] for k in ("official_xml_sha256", "excluded_manifests"))):
        raise ValueError("wrong Turn-14 CARLA external pins")
    raw = maps[town].read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("OpenDRIVE pin mismatch for Town13")
    points = _official_points(official_xmls, census["official_xml_sha256"])[town]
    road_map = carla.Map(town, raw.decode("utf-8"))
    projections = [[_official_projection(carla, road_map, p, vertex) for p, vertex in route] for route in points]
    data = dict(schema=_CANDIDATE_SCHEMA, town=town, simulator_rollouts_executed=0, opendrive_sha256=pin,
                official_xml_sha256=census["official_xml_sha256"], official_road_ids=projections,
                turn14_census_sha256=historical["sha256"], candidate_source=historical["candidate_source"],
                **_raw_candidates(carla, road_map))
    if data["candidate_windows"] != stats["candidate_windows"]:
        raise ValueError("incomplete Turn-14 candidate enumeration")
    data["sha256"] = _digest(data)
    return data


def _probe(manifest, census, maps, official_xmls):
    rows = manifest["corridors"]
    mode = manifest["stage_mode"]
    schema, source, counts = _DESIGNS[mode]
    if (manifest["schema"] != schema or manifest["candidate_source"] != source
            or "dry_run" in manifest or Counter(row["town"] for row in rows) != counts
            or any(manifest[k] != census[k] for k in ("official_xml_sha256", "opendrive_sha256_by_town",
                                                      "excluded_manifests", "firewall_policy"))
            or len(manifest["official_xml_sha256"]) != 2
            or set(manifest["opendrive_sha256_by_town"]) != _MAPS):
        raise ValueError("wrong Stage 1B manifest or external pins")
    roster = [(town, uid) for town in _TOWNS for uid in census["per_town"][town]["corridor_uids"]]
    slots = [(town, uid, "S%d" % (i % 3)) for i, (town, uid) in enumerate(roster)]
    if mode == "stage_1b_15_2c":
        slots[4] = ("Town13", rows[4]["corridor_uid"], "S1")
    elif mode == "stage_1b_12_2a":
        slots = [slot for i, slot in enumerate(slots) if i not in (4, 12, 14)]
    if ([(r["town"], r["corridor_uid"], r["criticality_stratum"]) for r in rows] != slots
            or len({r["corridor_uid"] for r in rows}) != len(rows)):
        raise ValueError("corridor roster differs from the trusted census")
    points = _official_points(official_xmls, census["official_xml_sha256"])
    import carla

    projections, corridors = {}, []
    for town, path in sorted(maps.items()):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != census["opendrive_sha256_by_town"][town]:
            raise ValueError("OpenDRIVE pin mismatch for %s" % town)
        if town not in _TOWNS:
            continue
        road_map = carla.Map(town, raw.decode("utf-8"))
        projections[town] = [[_official_projection(carla, road_map, p, vertex) for p, vertex in route]
                             for route in points[town]]
        for row in rows:
            if row["town"] != town:
                continue
            extension, route = row["upstream_extension"]["route"], row["route"]
            if (len(extension) != 15 or len(route) != 26 or row["sign"] not in (-1, 1)
                    or row["corridor_uid"] != "corridor-" + _digest([town, route, row["sign"]])):
                raise ValueError("invalid Stage 1B corridor")
            waypoints = [_project(carla, road_map, p) for p in extension + route]
            samples = [_sample(carla, wp, i, row["sign"]) for i, wp in enumerate(waypoints)]
            observation = dict(town=town, corridor_uid=row["corridor_uid"], samples=samples)
            if mode == "stage_1b_15_2c" and row is rows[4]:
                observation["links"] = [_link(carla, a, b) for a, b in zip(waypoints, waypoints[1:])]
            corridors.append(observation)
        del road_map
    data = dict(schema=_PROBE_SCHEMA, simulator_rollouts_executed=0,
                manifest_sha256=manifest["sha256"], opendrive_sha256_by_town=census["opendrive_sha256_by_town"],
                official_xml_sha256=census["official_xml_sha256"], official_road_ids=projections, corridors=corridors)
    data["sha256"] = _digest(data)
    return data


def _run(args):
    _check_path(args.output, ".json")
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("refusing to overwrite %s" % args.output)
    if len(args.official_xml) != 2:
        raise ValueError("supply both official XMLs")
    for path in args.official_xml:
        _check_path(path, ".xml")
    census = _read_sealed(args.census_json, "selection-v4-offline-geometry-census/1")
    if census["sha256"] != args.expected_census_sha256:
        raise ValueError("wrong external census SHA-256")
    maps = _maps(args)
    if args.command == "extract-town13-candidates":
        return _extract(census, maps, args.official_xml)
    if args.command in ("probe-carla-map", "verify-crossval"):
        manifest = _read_sealed(args.manifest_json, ("selection-v4/1", "selection-v4/2"))
    if args.command == "probe-carla-map":
        return _probe(manifest, census, maps, args.official_xml)

    sys.path.insert(0, str(_ROOT / "src"))
    from hegel_contingency import selection_v4 as design

    options = dict(official_xmls=args.official_xml, xodr_by_town=maps, census=census,
                   expected_census_sha256=args.expected_census_sha256)
    if args.command == "verify-crossval":
        probe = _read_sealed(args.carla_probe_json, _PROBE_SCHEMA)
        receipt = design.cross_validate_selection_v4_corridors(manifest, lambda _: probe, **options)
        if receipt.get("schema") != _CROSSVAL_SCHEMA:
            raise ValueError("expected %s receipt" % _CROSSVAL_SCHEMA)
        return receipt
    fixtures = args.town11_noncert
    if len(fixtures) not in (1, 2):
        raise ValueError("supply a Town11 directory, JSON bundle or fixture pair")
    for path in fixtures:
        _check_path(path, None if len(fixtures) == 1 else ".json")
    for path in (args.dev_manifest_v2, args.dev_criticality_v1, args.cert_cohort_n120, args.fresh_selection_v3):
        _check_path(path, ".json")
    sources = [design.load_exclusion_source_v4(name, source) for name, source in (
        ("dev_manifest_v2", args.dev_manifest_v2),
        ("dev_criticality_v1", args.dev_criticality_v1),
        ("cert_cohort_n120_v1", args.cert_cohort_n120),
        ("town11_noncert_bb67939", fixtures[0] if len(fixtures) == 1 else fixtures),
        ("fresh_selection_v3", args.fresh_selection_v3),
    )]
    options["excluded_manifests"] = sources
    if args.command == "build":
        return design.build_stage1b_manifest(**options)
    options.update(archived_manifest=_read_sealed(args.archived_manifest_json, "selection-v4/1"),
                   failed_crossval=_read_sealed(args.failed_crossval_json, _CROSSVAL_SCHEMA))
    options.update(candidates=_read_sealed(args.candidates_json, _CANDIDATE_SCHEMA),
                   expected_candidates_sha256=args.expected_candidates_sha256)
    if args.command == "build-2a":
        return design.build_stage1b_manifest_2a(**options)
    return design.build_stage1b_manifest_2c(auto_fallback=args.auto_fallback, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="extract and replay the sealed Stage 1B design", allow_abbrev=False)
    extract = commands.add_parser("extract-town13-candidates", allow_abbrev=False,
                                  help="collect linked candidates and official projections with offline carla.Map")
    build_2c = commands.add_parser("build-2c", help="replace slot 4 with a strict Town13 corridor", allow_abbrev=False)
    build_2a = commands.add_parser("build-2a", help="remove original slots 4, 12 and 14", allow_abbrev=False)
    probe = commands.add_parser("probe-carla-map", help="collect raw offline CARLA waypoints", allow_abbrev=False)
    verify = commands.add_parser("verify-crossval", help="replay external pins and seal margins", allow_abbrev=False)
    for command in (build, extract, build_2c, build_2a, probe, verify):
        maps = command.add_mutually_exclusive_group(required=True)
        maps.add_argument("--xodr-dir", type=Path, help="recursively discover all 12 Town*.xodr files")
        maps.add_argument("--xodr", action="append", metavar="TOWN=PATH",
                          help="repeat for all 12 towns (extraction also accepts Town13 alone)")
        command.add_argument("--official-xml", type=Path, action="extend", nargs="+", required=True,
                             help="bench2drive220.xml and bench2drive_0.0.4_val.xml in census order")
        command.add_argument("--census-json", type=Path, default=_CENSUS, help="default is the Turn-14 census")
        command.add_argument("--expected-census-sha256", default=_CENSUS_SHA256,
                             help="independently trusted canonical census seal (default %(default)s)")
    for command in (build, build_2c, build_2a):
        command.add_argument("--dev-manifest-v2", type=Path, required=True)
        command.add_argument("--dev-criticality-v1", type=Path, required=True)
        command.add_argument("--cert-cohort-n120", type=Path, required=True)
        command.add_argument("--town11-noncert", type=Path, required=True, action="extend", nargs="+",
                             help="fixture directory, combined JSON or two fixture JSONs")
        command.add_argument("--fresh-selection-v3", type=Path, required=True)
        command.add_argument("--output-manifest-json", type=Path, required=True, dest="output")
    extract.add_argument("--output-candidates-json", type=Path, required=True, dest="output")
    for command in (build_2c, build_2a):
        command.add_argument("--archived-manifest-json", type=Path, required=True)
        command.add_argument("--failed-crossval-json", type=Path, required=True)
        command.add_argument("--candidates-json", type=Path, required=True)
        command.add_argument("--expected-candidates-sha256", required=True,
                             help="independently committed extraction digest for the eight Turn-14 windows")
    build_2c.add_argument("--auto-fallback", action="store_true",
                          help="build 2A only when no eligible Town13 candidate survives")
    for command in (probe, verify):
        command.add_argument("--manifest-json", type=Path, required=True)
    probe.add_argument("--output-probe-json", type=Path, required=True, dest="output")
    verify.add_argument("--carla-probe-json", type=Path, required=True)
    verify.add_argument("--output-receipt-json", type=Path, required=True, dest="output")
    args = parser.parse_args(argv)
    try:
        data = _run(args)
        summary = {k: data[k] for k in ("schema", "sha256", "simulator_rollouts_executed")}
        if args.command == "extract-town13-candidates":
            summary["n_candidates"] = len(data["candidates"])
        if "stage_mode" in data:
            summary["stage_mode"] = data["stage_mode"]
        if args.command == "verify-crossval":
            from hegel_contingency import selection_v4 as design

            summary["packet_sha256"] = data["sha256"]
            summary["all_passed"] = data.get("all_passed") is True
            if "all_15_passed" in data:
                summary["all_15_passed"] = data["all_15_passed"]
            if summary["all_passed"]:
                canonical = design.canonical_geometry_receipt_v4(data)
                summary["canonical_registration_digest"] = canonical["sha256"]
                summary["geometry_evidence_bundle"] = design.geometry_evidence_bundle_v4(canonical)
        encoded = _canonical(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(encoded + "\n")
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, ImportError, RuntimeError,
            ET.ParseError) as exc:
        parser.error(str(exc))
    print(_canonical(summary))
    return 0 if summary.get("all_passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
