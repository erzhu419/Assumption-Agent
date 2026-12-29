"""Run build (3.11), probe-carla-map (3.8 + CARLA), then verify-crossval (3.11).

Each command takes the same OpenDRIVE directory and both official route XMLs
in census order. The default trust anchor is the Turn-14 pure-Python census.
Supply an independently trusted canonical census SHA-256 for any other design.
All outputs must be new files. A failed geometry check writes a diagnostic
receipt and exits 1. Only a passing receipt supplies a digest for pre-lock use.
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
_PROBE_SCHEMA = "selection-v4-carla-map-probe/2"
_CROSSVAL_SCHEMA = "selection-v4-carla-map-crossval/2"
_TOWNS = {"Town11": 7, "Town12": 2, "Town13": 6}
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
    if (not isinstance(data, dict) or data["schema"] != schema
            or type(data["simulator_rollouts_executed"]) is not int or data["simulator_rollouts_executed"] != 0
            or data["sha256"] != _digest({k: v for k, v in data.items() if k != "sha256"})):
        raise ValueError("invalid sealed offline %s document" % schema)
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


def _sample(carla, wp, index, sign):
    def record(w):
        if w is None:
            return None
        transform = w.transform
        p, r = transform.location, transform.rotation
        return dict(road_id=w.road_id, lane_id=w.lane_id, driving=w.lane_type == carla.LaneType.Driving,
                    width_m=w.lane_width, xyz=[p.x, p.y, p.z], yaw_deg=r.yaw, pitch_deg=r.pitch)

    def successors(w):
        return [record(other) for other in w.next(5.0)]

    adjacent, adjacent_next = None, []
    if wp is not None and 28 <= index <= 32:  # Base points 13..17 after the 15-point extension.
        adjacent = wp.get_right_lane() if sign > 0 else wp.get_left_lane()
        if adjacent is not None:
            # Across a centreline, the neighbour travels toward decreasing sample indices.
            last = 28 if adjacent.lane_id * wp.lane_id < 0 else 32
            if index != last:
                adjacent_next = successors(adjacent)
    return dict(waypoint=record(wp), next=successors(wp) if wp is not None and index < 40 else [],
                adjacent=record(adjacent), adjacent_next=adjacent_next)


def _probe(manifest, census, maps, official_xmls):
    rows = manifest["corridors"]
    if (manifest["stage_mode"] != "stage_1b_15" or manifest["candidate_source"] != "opendrive"
            or "dry_run" in manifest or Counter(row["town"] for row in rows) != _TOWNS
            or any(manifest[k] != census[k] for k in ("official_xml_sha256", "opendrive_sha256_by_town",
                                                      "excluded_manifests", "firewall_policy"))
            or len(manifest["official_xml_sha256"]) != 2
            or set(manifest["opendrive_sha256_by_town"]) != _MAPS):
        raise ValueError("wrong Stage 1B manifest or external pins")
    for town in _TOWNS:
        uids = [row["corridor_uid"] for row in rows if row["town"] == town]
        if uids != census["per_town"][town]["corridor_uids"]:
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
            samples = [_sample(carla, _project(carla, road_map, p), i, row["sign"])
                       for i, p in enumerate(extension + route)]
            corridors.append(dict(town=town, corridor_uid=row["corridor_uid"], samples=samples))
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
    if args.command != "build":
        manifest = _read_sealed(args.manifest_json, "selection-v4/1")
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
    return design.build_stage1b_manifest(excluded_manifests=sources, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="extract and replay the sealed Stage 1B design", allow_abbrev=False)
    probe = commands.add_parser("probe-carla-map", help="collect raw offline CARLA waypoints", allow_abbrev=False)
    verify = commands.add_parser("verify-crossval", help="replay external pins and seal margins", allow_abbrev=False)
    for command in (build, probe, verify):
        maps = command.add_mutually_exclusive_group(required=True)
        maps.add_argument("--xodr-dir", type=Path, help="recursively discover all 12 Town*.xodr files")
        maps.add_argument("--xodr", action="append", metavar="TOWN=PATH", help="repeat for all 12 towns")
        command.add_argument("--official-xml", type=Path, action="extend", nargs="+", required=True,
                             help="bench2drive220.xml and bench2drive_0.0.4_val.xml in census order")
        command.add_argument("--census-json", type=Path, default=_CENSUS, help="default is the Turn-14 census")
        command.add_argument("--expected-census-sha256", default=_CENSUS_SHA256,
                             help="independently trusted canonical census seal (default %(default)s)")
    build.add_argument("--dev-manifest-v2", type=Path, required=True)
    build.add_argument("--dev-criticality-v1", type=Path, required=True)
    build.add_argument("--cert-cohort-n120", type=Path, required=True)
    build.add_argument("--town11-noncert", type=Path, required=True, action="extend", nargs="+",
                       help="fixture directory, combined JSON or two fixture JSONs")
    build.add_argument("--fresh-selection-v3", type=Path, required=True)
    build.add_argument("--output-manifest-json", type=Path, required=True, dest="output")
    for command in (probe, verify):
        command.add_argument("--manifest-json", type=Path, required=True)
    probe.add_argument("--output-probe-json", type=Path, required=True, dest="output")
    verify.add_argument("--carla-probe-json", type=Path, required=True)
    verify.add_argument("--output-receipt-json", type=Path, required=True, dest="output")
    args = parser.parse_args(argv)
    try:
        data = _run(args)
        encoded = _canonical(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(encoded + "\n")
    except (OSError, ValueError, KeyError, TypeError, OverflowError, ImportError, RuntimeError, ET.ParseError) as exc:
        parser.error(str(exc))
    summary = {k: data[k] for k in ("schema", "sha256", "simulator_rollouts_executed")}
    if args.command == "verify-crossval":
        summary["all_15_passed"] = data["all_15_passed"]
        if data["all_15_passed"]:
            summary["external_geometry_replay_digest"] = data["sha256"]
    print(_canonical(summary))
    return 0 if data.get("all_15_passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
