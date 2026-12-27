"""Outcome-blind Fresh Selection-24. No shard, policy or simulator access.

The four sealed design documents are replay witnesses. No episode evidence
is read. Both source identities and their full geometry projections are bound
to the selection manifest, including the unused certification reserves.
"""
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import re
from typing import NamedTuple
import xml.etree.ElementTree as ET

from . import cert_cohort_adapter as cert
from . import dev_criticality_v1 as critical
from . import dev_manifest_v2 as dev2
from .dev_criticality_v1 import (
    GEOMETRY_PREHISTORY_S, PREHISTORY_S, STRATA, build_crossed_scenarios_criticality_v1,
)
from .firewall import (
    OfficialFirewall, _bounds, _point_distance, _segments, assert_no_forbidden_eval_path, normalize_town,
)
from .ipc_protocol import decode_msg, encode_msg, make_packet_digest


SCHEMA = "fresh-selection-v3/1"
_LAUNCH_DISTANCE_TOL_M = 1e-3
S2_EXTENSION_POINTS = math.ceil(STRATA["S2"]["ego_speed_mps"] * GEOMETRY_PREHISTORY_S / 5.)
# CARLA 0.9.15 LibCarla/source/carla/road/SignalType.cpp, SignalType::IsTrafficLight.
_TRAFFIC_LIGHT_TYPES = {"1000001", "1000002", "F", "W", "A"} | {
    str(code) for code in range(1000007, 1000021)
}
_DEV, _CRIT = "dev_manifest_v2", "dev_criticality_v1"
_CERT, _TOWN11 = "cert_cohort_n120_v1", "town11_noncert_bb67939"
_PRIMARY, _RESERVE = "certification_primary_sealed", "certification_reserve_sealed"
_MIN_EXTENSION_POINTS = {
    **dict.fromkeys((*dev2.PARTITIONS, "noncert"), dev2._extension_points(PREHISTORY_S)),
    **dict.fromkeys((*critical.PARTITIONS, _PRIMARY, _RESERVE),
                    math.ceil(STRATA["S2"]["ego_speed_mps"] * PREHISTORY_S / 5.)),
    "selection_v3": S2_EXTENSION_POINTS,
}
PARTITION_COUNTS = {
    _DEV: dict(discover=12, selection=4, unopened_confirmation=12, reserve=1),
    _CRIT: dict(dev_criticality=24, replication_sealed=12),
    _CERT: {_PRIMARY: 120, _RESERVE: 11}, _TOWN11: dict(noncert=2),
}
EXCLUDED_COUNTS = {k: sum(v.values()) for k, v in PARTITION_COUNTS.items()}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _xy(p):
    if not isinstance(p, (list, tuple)) or len(p) not in (2, 3) or not all(map(_finite, p)):
        raise ValueError("invalid map point")
    return tuple(p[:2])


def _town(row):
    town = normalize_town(row["town"])
    upstream = row.get("upstream_extension", {})
    if (not re.fullmatch(r"Town[0-9]{2,}(HD)?", town)
            or normalize_town(upstream.get("town", town)) != town):
        raise ValueError("invalid or inconsistent map town")
    return town


def _road_ids(row):
    roads = dev2._all(row, "road_ids")
    for part in (row, row.get("upstream_extension", {})):
        roads.extend(part.get("family_road_ids", ()))
        if "road_id" in part:
            roads.append(part["road_id"])
    if not roads or any(type(r) is not int for r in roads):
        raise ValueError("invalid or absent road IDs")
    return sorted(set(roads))


def validate_launch_geometry_v3(row, ego_speed_mps, prehistory_s):
    """Check the actual 3-D approach from the matrix launch to base waypoint 9."""
    route, n = cert._physical_route(row)
    required = ego_speed_mps * prehistory_s
    minimum = _MIN_EXTENSION_POINTS.get(row.get("partition"), math.ceil(required / 5.))
    if n < minimum or len(row["route"]) < 26:
        raise ValueError("insufficient upstream extension or base route")
    extra = row["upstream_extension"]
    for key in ("road_ids", "rotations", "lane_widths"):
        if ((key in row or key in extra)
                and (not isinstance(extra.get(key), (list, tuple)) or len(extra[key]) != n)):
            raise ValueError("inconsistent upstream samples for " + key)

    # The matrix starts at extended waypoint 9 and advances start_m by
    # arc length. Only the remaining distance to the original waypoint 9
    # is available for prehistory. Include the join between both legs.
    start_m = 5. * n - required
    if start_m < 0.:
        raise ValueError("insufficient upstream extension for launch station")
    lengths = [math.dist(route[i], route[i + 1]) for i in range(n + 9)]
    available = math.fsum(lengths[9:]) - start_m
    if not math.isfinite(available) or available + _LAUNCH_DISTANCE_TOL_M < required:
        raise ValueError(f"insufficient upstream extension for launch: {available} m < {required} m")
    if (any(d <= 0. or not math.isfinite(d) for d in lengths)
            or len({tuple(point[:2]) for point in route[:n + 1]}) != n + 1):
        raise ValueError("collapsed upstream approach")


def exclusion_geometry_row(row):
    """Retain the full base and approach separately, including family road IDs."""
    extra = row.get("upstream_extension", {})
    uid = row.get("corridor_uid")
    if (not isinstance(uid, str) or not uid.strip() or len(row.get("route", ())) < 26
            or not row.get("road_ids") or not extra.get("route") or not extra.get("road_ids")):
        raise ValueError("incomplete exclusion geometry")
    # An unassigned reserve must support any stratum if it is ever needed.
    default = "S2" if row.get("partition") == _RESERVE else "S0"
    profile = STRATA[row.get("criticality_stratum") or default]
    validate_launch_geometry_v3(row, profile["ego_speed_mps"], profile["prehistory_s"])
    return dict(town=_town(row), corridor_uid=uid, road_ids=_road_ids(row),
                route=[list(p) for p in row["route"]],
                upstream_extension=dict(route=[list(p) for p in extra["route"]],
                                        road_ids=list(extra["road_ids"])))


def _read_source(source, *, keep_bytes=False):
    if isinstance(source, dict):
        return source
    assert_no_forbidden_eval_path(source)
    raw = Path(source).read_bytes()
    # The cert adapter assigns matrix roots to the byte digest of the JSON
    # file. Preserve the exact string as well as checking its canonical seal.
    return dict(source_json=raw.decode("utf-8")) if keep_bytes else decode_msg(raw)


def _cert_source(source):
    if "source_json" in source:
        if set(source) != {"source_json"}:
            raise ValueError("ambiguous certification source file")
        raw = source["source_json"].encode("utf-8")
        return decode_msg(raw), sha256(raw).hexdigest()
    return source, None


def _restore_cert_source(data):
    """Undo the adapter's expansion before verifying a preloaded cohort.

    Only entries reproducible from their canonical input are accepted. For
    lossy projections (e.g. reordered ranks), supply the original file.
    """
    metadata = {"canonical_sha256", "file_sha256", "assignment_digest", "scenarios", "corridors"}
    source = {k: v for k, v in data.items() if k not in metadata}
    source["sha256"] = data["canonical_sha256"]
    if "selection_rank" in data["primary_slots"][0]:
        source["corridors"] = []
        for key, partition in (("primary_slots", _PRIMARY), ("reserves", _RESERVE)):
            for slot in source.pop(key):
                row = {k: v for k, v in slot.items() if k != "instances"}
                source["corridors"].append(dict(row, partition=partition))
    elif make_packet_digest({k: v for k, v in source.items() if k != "sha256"}) != source["sha256"]:
        # The synthetic slot layout can omit the generated mechanism keys.
        generated = {"variant_uid", "twin_uid", "root_id"}
        for key in ("primary_slots", "reserves"):
            source[key] = [dict(slot, instances=[
                {k: v for k, v in instance.items() if k not in generated}
                for instance in slot["instances"]]) for slot in source[key]]
    return source


def certification_projection_v3(source):
    """Rebuild the exact runnable projection without dropping the ordered reserves."""
    data, file_digest = _cert_source(_read_source(source, keep_bytes=True))
    if "qc_failures" in data or "source_sha256" in data:
        raise ValueError("requires the original unopened certification cohort")
    preloaded = "assignment_digest" in data
    if preloaded:
        if file_digest is not None:
            raise ValueError("expected original certification source file")
        file_digest = data.get("file_sha256")
        if file_digest is not None and not re.fullmatch("[0-9a-f]{64}", file_digest):
            raise ValueError("invalid certification file digest")
        original = _restore_cert_source(data)
    else:
        original = data
    if "counts" in original:
        counts = original["counts"]
        expected = {"primary_families": 120, "reserve_families": 11}
        if "scenarios" in counts:
            expected["scenarios"] = 480
        if any(type(counts.get(k)) is not int or counts[k] != n for k, n in expected.items()):
            raise ValueError("wrong certification counts")
    cohort = cert.validate_cert_cohort_manifest(original, expected_reserve_count=11)
    if file_digest is not None:
        cohort.update(sha256=file_digest, file_sha256=file_digest)
        cohort["assignment_digest"] = cert._assignment_digest(cohort)
    if preloaded and make_packet_digest(data) != make_packet_digest(cohort):
        raise ValueError("changed certification projection")
    return cohort


def _verified_source(name, documents):
    if name == _TOWN11:
        if len(documents) != 2 or documents[0]["sha256"] >= documents[1]["sha256"]:
            raise ValueError("expected two canonical Town11 fixtures")
        rows = []
        for doc in documents:
            if (len(doc["corridors"]) != 1 or doc["sha256"] != make_packet_digest(
                    {k: v for k, v in doc.items() if k != "sha256"})):
                raise ValueError("invalid Town11 fixture seal")
            row = doc["corridors"][0]
            if _town(row) != "Town11" or not row.get("family_road_ids"):
                raise ValueError("invalid Town11 fixture town or family roads")
            rows.append(dict(row, partition="noncert"))
        digest = make_packet_digest(sorted(d["sha256"] for d in documents))
    elif name == _CERT:
        cohort = certification_projection_v3(documents)
        rows = [dict(r, partition=p) for p, slots in (
            (_PRIMARY, cohort["primary_slots"]), (_RESERVE, cohort["reserves"])) for r in slots]
        digest = cohort["sha256"]
    else:
        data = (dev2 if name == _DEV else critical)._verify(documents)
        rows, digest = data["corridors"], data["sha256"]
    partitions = {p: sorted(r["corridor_uid"] for r in rows if r["partition"] == p)
                  for p in PARTITION_COUNTS[name]}
    if (len(rows) != EXCLUDED_COUNTS[name] or len({r["corridor_uid"] for r in rows}) != len(rows)
            or {p: len(uids) for p, uids in partitions.items()} != PARTITION_COUNTS[name]):
        raise ValueError("invalid exclusion partition membership for " + name)
    # Requiring the base arrays also makes their upstream counterparts
    # mandatory in validate_launch_geometry_v3 before projection.
    for row in rows:
        for key in ("rotations", "lane_widths"):
            if not isinstance(row.get(key), (list, tuple)) or len(row[key]) != len(row["route"]):
                raise ValueError("inconsistent base samples for " + key)
    geometry = sorted(map(exclusion_geometry_row, rows), key=lambda r: r["corridor_uid"])
    return dict(name=name, sha256=digest, corridor_count=len(rows), corridors=geometry,
                geometry_sha256=make_packet_digest(geometry), partition_corridor_uids=partitions,
                source_documents=documents)


def load_exclusion_source_v3(name, path_or_docs):
    """Read a frozen JSON source, or both Town11 fixtures, and validate every role."""
    try:
        if name not in EXCLUDED_COUNTS:
            raise ValueError("unknown exclusion source")
        if name == _TOWN11:
            if not isinstance(path_or_docs, (tuple, list)):
                raise ValueError("expected a pair of Town11 fixtures")
            docs = sorted(map(_read_source, path_or_docs), key=lambda d: d["sha256"])
        else:
            docs = _read_source(path_or_docs, keep_bytes=name == _CERT)
        return _verified_source(name, docs)
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError("malformed exclusion source " + str(name)) from exc


def _exclusions(sources):
    """Rebuild claimed geometry and partition bindings from sealed documents."""
    geometry, records, ids, documents, partitions = {}, {}, set(), {}, {}
    for source in sources:
        name = source["name"]
        if name not in EXCLUDED_COUNTS or name in records:
            raise ValueError("unknown or duplicate exclusion source")
        original = source["source_documents"]
        # Replaying a published manifest never opens paths from its contents.
        if (name == _TOWN11 and (not isinstance(original, list)
                                or any(not isinstance(doc, dict) for doc in original))
                or name != _TOWN11 and not isinstance(original, dict)):
            raise ValueError("missing embedded source documents")
        expected = _verified_source(name, original)
        if make_packet_digest(expected) != make_packet_digest(source):
            raise ValueError("unverified exclusion projection")
        documents[name] = original
        partitions[name] = expected["partition_corridor_uids"]
        geometry[name] = expected["corridors"]
        records[name] = {k: expected[k] for k in ("name", "sha256", "corridor_count", "geometry_sha256")}
        ids.update(row["corridor_uid"] for row in geometry[name])
    if (set(records) != set(EXCLUDED_COUNTS) or len(ids) != 198
            or len({pin["sha256"] for pin in records.values()}) != len(EXCLUDED_COUNTS)):
        raise ValueError("expected all four exclusions with 198 unique corridor UIDs")
    cohort, _ = _cert_source(documents[_CERT])
    if (documents[_CRIT]["excluded_manifest_sha256"] != records[_DEV]["sha256"]
            or cohort["excluded_dev_v2_sha256"] != records[_DEV]["sha256"]
            or cohort["excluded_dev_crit_v1_sha256"] != records[_CRIT]["sha256"]):
        raise ValueError("inconsistent historical source exclusions")
    verify_certification_disjointness_v3(geometry[_CERT], geometry)
    return [records[k] for k in EXCLUDED_COUNTS], geometry, partitions, documents


def _map_xml(road_maps):
    """Capture each Map once so the inventory and pin cover the same bytes."""
    result = {}
    for town, road_map in road_maps:
        key = normalize_town(town)
        if key in result:
            raise ValueError("duplicate OpenDRIVE map")
        if normalize_town(road_map.name) != key:
            raise ValueError("OpenDRIVE town mismatch")
        export = getattr(road_map, "to_opendrive", None)
        if not callable(export):
            raise ValueError("OpenDRIVE XML export required for static map")
        xml = export()
        if not isinstance(xml, (str, bytes)):
            raise ValueError("invalid OpenDRIVE XML export")
        result[key] = xml.encode("utf-8") if isinstance(xml, str) else xml
    return result


def opendrive_traffic_light_landmarks(road_maps):
    """Use the same XML signals and coordinates for discovery and verification."""
    return opendrive_xml_traffic_light_landmarks(_map_xml(road_maps))


def _xodr_bytes(source):
    if isinstance(source, bytes):
        return source
    if isinstance(source, str) and source.lstrip().startswith("<"):
        return source.encode("utf-8")
    if hasattr(source, "read"):
        if getattr(source, "name", None):
            assert_no_forbidden_eval_path(source.name)
        raw = source.read()
        return raw.encode("utf-8") if isinstance(raw, str) else raw
    assert_no_forbidden_eval_path(source)
    return Path(source).read_bytes()


def _signal_point(road, signal):
    """Read inertial XY or evaluate signed lateral offset on a line or arc."""
    position = signal.find("positionInertial")
    if position is not None or "x" in signal.attrib:
        node = signal if position is None else position
        x, y = (float(node.attrib[k]) for k in ("x", "y"))
    else:
        s, t = (float(signal.attrib[k]) for k in ("s", "t"))
        tol = 1e-6
        segments = [g for g in road.findall("planView/geometry") if float(g.attrib["s"]) <= s + tol]
        if not segments:
            raise ValueError("missing OpenDRIVE signal geometry")
        g = max(segments, key=lambda g: float(g.attrib["s"]))
        x, y, heading, start, length = (float(g.attrib[k]) for k in ("x", "y", "hdg", "s", "length"))
        distance = s - start
        if not -tol <= distance <= length + tol:
            raise ValueError("traffic light outside OpenDRIVE geometry")
        distance = min(max(distance, 0.), length)
        if g.find("line") is not None:
            x, y = x + distance * math.cos(heading), y + distance * math.sin(heading)
        elif g.find("arc") is not None:
            curvature = float(g.find("arc").attrib["curvature"])
            if not curvature:
                raise ValueError("invalid OpenDRIVE arc")
            end = heading + curvature * distance
            x += (math.sin(end) - math.sin(heading)) / curvature
            y += (math.cos(heading) - math.cos(end)) / curvature
            heading = end
        else:
            raise ValueError("unsupported traffic-light geometry without positionInertial")
        x, y = x - t * math.sin(heading), y + t * math.cos(heading)
    # OpenDRIVE is right handed. CARLA world maps use the opposite Y axis.
    return _xy((x, -y))


def _xodr_inventory(xodr_by_town):
    lights, pins = {}, {}
    try:
        for name, source in xodr_by_town.items():
            town = normalize_town(name)
            raw = _xodr_bytes(source)
            root = ET.fromstring(raw)
            if root.tag != "OpenDRIVE" or town in pins:
                raise ValueError("invalid or duplicate OpenDRIVE map")
            pins[town] = sha256(raw).hexdigest()
            lights[town] = [_signal_point(road, signal) for road in root.findall("road")
                            for signal in road.findall("signals/signal")
                            if signal.get("type") in _TRAFFIC_LIGHT_TYPES]
        return lights, pins
    except (KeyError, TypeError, ET.ParseError) as exc:
        raise ValueError("malformed OpenDRIVE map or traffic light") from exc


def opendrive_xml_traffic_light_landmarks(xodr_by_town):
    """Regenerate static CARLA-world XYs directly from local OpenDRIVE XML."""
    return _xodr_inventory(xodr_by_town)[0]


def _firewall(official_xmls):
    documents = [dev2._official_bytes(xml) for xml in official_xmls]
    _, digest = dev2._firewall([BytesIO(doc) for doc in documents])
    firewall = OfficialFirewall([BytesIO(doc) for doc in documents], min_clearance_m=150.,
                                allow_unlisted_towns=True)
    return (firewall, digest), [sha256(doc).hexdigest() for doc in documents]


def _check_official(base, cached, official, allowed):
    """Replay on XML input, otherwise verify the pinned geometry receipt."""
    town = base["town"]
    if official is None:
        digest, count = cached["official_routes_sha256"], cached["official_routes_checked"]
        if not re.fullmatch("[0-9a-f]{64}", digest) or type(count) is not int or count < 0:
            raise ValueError("invalid official route receipt")
    else:
        firewall, digest = official
        route, rotations = (dev2._all(base, key) for key in ("route", "rotations"))
        for edge in (0., -6., 6.):
            firewall.assert_dev_segment_allowed(town, [
                (x - edge * math.sin(math.radians(yaw)), y + edge * math.cos(math.radians(yaw)))
                for (x, y, _), (_, yaw, _) in zip(route, rotations)])
        count = len(firewall.routes.get(town, ()))
    if not count and town not in allowed:
        raise ValueError("FIREWALL_VIOLATION: unlisted town without explicit allowlist")
    receipt = dict(town=town, normalized_town=town, min_clearance_m=150., passed=True,
                   official_routes_checked=count, official_routes_sha256=digest,
                   geometry_sha256=make_packet_digest(base))
    if cached is not None and make_packet_digest(cached) != make_packet_digest(receipt):
        raise ValueError("changed official firewall receipt")
    return receipt


def _candidate(row, official, allowed):
    """Check both the 26-point lane and the approach at S2's full geometry speed."""
    town, sign = _town(row), row["sign"]
    extra = row.get("upstream_extension", {})
    n, upstream = len(row["route"]), len(extra.get("route", ()))
    if n < 26 or (n > 26 and extra):
        raise ValueError("ambiguous or missing lane geometry")
    if n + upstream < 26 + S2_EXTENSION_POINTS:
        raise ValueError("insufficient upstream extension for 4.5 s at S2")
    if (type(sign) is not int or sign not in (-1, 1)
            or any(not _finite(row[k]) or not 2.9 <= row[k] * sign <= 4.5
                   for k in ("adjacent_m", "emergence_m"))):
        raise ValueError("invalid adjacent or emergence lane")
    base = dict(town=town, sign=sign, adjacent_m=row["adjacent_m"],
                emergence_m=row["emergence_m"], upstream_extension={})
    for key in ("route", "rotations", "lane_widths", "road_ids"):
        if len(row[key]) != n or len(extra.get(key, ())) != upstream:
            raise ValueError("inconsistent upstream and lane samples")
        values = dev2._all(row, key)
        base[key] = values[-26:]
        base["upstream_extension"][key] = values[:-26]
    route, rotations, widths = (dev2._all(base, key) for key in ("route", "rotations", "lane_widths"))
    x0, y0, _ = route[0]
    heading = rotations[0][1]
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    for i, ((x, y, z), (pitch, yaw, roll), width) in enumerate(zip(route, rotations, widths)):
        if (not all(map(_finite, (x, y, z, pitch, yaw, roll, width))) or width < 2.8
                or abs(c * (x - x0) + s * (y - y0) - 5. * i) > .5
                or abs(c * (y - y0) - s * (x - x0)) > .45
                or abs((pitch + 180.) % 360. - 180.) > 2.
                or abs((yaw - heading + 180.) % 360. - 180.) > 1.5):
            raise ValueError("expected straight paved 5 m corridor samples")
    roads = _road_ids(row)
    if roads != _road_ids(base):
        raise ValueError("road set inconsistent with sampled lane and upstream extension")
    validate_launch_geometry_v3(dict(base, partition="selection_v3"), STRATA["S2"]["ego_speed_mps"], PREHISTORY_S)
    receipt = _check_official(base, row.get("firewall"), official, allowed)
    return dict(base, corridor_uid=dev2._corridor_uid(base), firewall=receipt,
                family_road_ids=roads, family_uid="family-" + make_packet_digest([town, roads]),
                pre_inspected_smoke=False, reopened_confirmation=False, partition="selection_v3")


class _Path(NamedTuple):
    town: str
    uid: str
    points: tuple
    bounds: tuple
    roads: frozenset


def _path(row):
    points = tuple(map(_xy, dev2._all(row, "route")))
    return _Path(_town(row), row["corridor_uid"], points, _bounds(points), frozenset(_road_ids(row)))


def _clear(path, others, minimum, witness=None):
    """Direct point pairs only. Bounds prune pairs unable to improve the exact minimum."""
    left, right, bottom, top = path.bounds
    best = minimum if witness is None else witness.get("distance_m", math.inf)
    for other in others:
        if path.uid == other.uid:
            return False
        if path.town != other.town:
            continue
        if path.roads & other.roads:
            return False
        x0, x1, y0, y1 = other.bounds
        if max(x0 - right, left - x1, y0 - top, bottom - y1) >= best:
            continue
        for i, (x, y) in enumerate(path.points):
            for j, (u, v) in enumerate(other.points):
                distance = math.hypot(x - u, y - v)
                if distance < minimum:
                    return False
                if witness is not None and distance < best:
                    best = distance
                    witness.update(distance_m=best, corridor_uid=path.uid, other_uid=other.uid,
                                   sample_index=i, other_sample_index=j)
    return True


def verify_certification_disjointness_v3(cert_rows, geometry):
    """Compare every primary and reserve with all prior cohorts and one another."""
    blocked = [_path(row) for name in (_DEV, _CRIT, _TOWN11) for row in geometry[name]]
    minimum = cert._MIN_CORRIDOR_SEPARATION_M
    for row in cert_rows:
        path = _path(row)
        if not _clear(path, blocked, minimum):
            raise ValueError(f"certification corridor shares roads or violates {minimum:g} m clearance: {path.uid}")
        blocked.append(path)


def _build(corridors, sources, official, landmarks, minimum, light_minimum, *,
           official_pins, map_pins, allowed_unlisted_towns):
    allowed = sorted({normalize_town(town) for town in allowed_unlisted_towns})
    if (any(not re.fullmatch(r"Town[0-9]{2,}(HD)?", town) for town in allowed)
            or len(official_pins) != 2 or len(set(official_pins)) != 2
            or any(not re.fullmatch("[0-9a-f]{64}", pin) for pin in (*official_pins, *map_pins.values()))):
        raise ValueError("invalid town firewall policy or XML pins")
    if not _finite(minimum) or minimum < 150. or not _finite(light_minimum) or light_minimum < 40.:
        raise ValueError("invalid geometric or traffic-light clearance threshold")
    pins, geometry, partitions, documents = _exclusions(sources)
    blocked = [_path(row) for name in EXCLUDED_COUNTS for row in geometry[name]]
    lights = {}
    for town, points in landmarks.items():
        key = normalize_town(town)
        if key in lights:
            raise ValueError("duplicate traffic-light map")
        lights[key] = sorted(map(_xy, points))

    candidates = []
    for row in corridors:
        if (row.get("pre_inspected_smoke", False) is not False
                or row.get("reopened_confirmation", False) is not False):
            continue
        try:
            candidates.append(_candidate(row, official, allowed))
        except ValueError as exc:
            if not str(exc).startswith(("FIREWALL_VIOLATION:", "insufficient upstream extension")):
                raise

    # Geometry fixes the order, including a tie between two extension lengths
    # of the same physical fixture. Never discard an exclusion as a duplicate.
    candidates.sort(key=lambda r: (r["town"], r["corridor_uid"], make_packet_digest(r)))
    rows, selected = [], []
    excluded_witness, mutual_witness = {}, {}
    for row in candidates:
        path = _path(row)
        if not lights.get(path.town):
            raise ValueError("missing static OpenDRIVE traffic-light inventory")
        external, mutual = dict(excluded_witness), dict(mutual_witness)
        if (not _clear(path, blocked, minimum, external)
                or not _clear(path, selected, minimum, mutual)):
            continue
        # A light between samples can be closer than either endpoint.
        distance = min(_point_distance(p, a, b) for p in lights[path.town]
                       for a, b in _segments(path.points))
        if distance < light_minimum:
            continue
        excluded_witness, mutual_witness = external, mutual
        row.update(traffic_light_clearance_m=distance, criticality_stratum=tuple(STRATA)[len(rows) % 3])
        rows.append(row)
        selected.append(path)
        if len(rows) == 24:
            break
    if len(rows) != 24:
        raise ValueError("insufficient independent firewalled families for Fresh Selection-24")
    if len({r["firewall"]["official_routes_sha256"] for r in rows}) != 1:
        raise ValueError("inconsistent official route identities")
    lights = {p.town: lights[p.town] for p in selected}
    witnesses = [w["distance_m"] for w in (excluded_witness, mutual_witness) if w]
    reserves = partitions[_CERT][_RESERVE]
    borrowed = {p.uid for p in selected}.intersection(reserves)
    if borrowed:
        raise ValueError("certification reserve borrowed for Selection")
    counts = {name: {role: len(uids) for role, uids in roles.items()}
              for name, roles in partitions.items()}
    proof = dict(mode="A", excluded_manifest_digests={p["name"]: p["sha256"] for p in pins},
                 partition_counts=counts, partition_corridor_uids=partitions,
                 cert_primary_corridor_uids=partitions[_CERT][_PRIMARY],
                 cert_reserve_corridor_uids=reserves,
                 total_unique_excluded_corridor_uids=len(blocked), borrowed_cert_reserves=len(borrowed),
                 shared_road_ids=[], min_clearance_m=minimum,
                 min_clearance_witnessed_m=min(witnesses, default=None),
                 excluded_witness=excluded_witness or None, mutual_witness=mutual_witness or None,
                 min_traffic_light_clearance_m=light_minimum,
                 traffic_light_clearance_witnessed_m=min(r["traffic_light_clearance_m"] for r in rows),
                 traffic_light_landmarks_sha256=make_packet_digest(lights),
                 exclusion_geometry_sha256=make_packet_digest(geometry))
    data = dict(schema=SCHEMA, geometry_prehistory_s=GEOMETRY_PREHISTORY_S, prehistory_s=PREHISTORY_S,
                strata_spec=STRATA, excluded_manifests=pins, exclusion_geometry=geometry,
                exclusion_sources=documents, official_xml_sha256=official_pins,
                firewall_policy=dict(allowed_unlisted_towns=allowed),
                opendrive_sha256_by_town={town: map_pins[town] for town in lights},
                traffic_light_landmarks=lights, exclusion_proof=proof, corridors=rows,
                n_families=24, n_roots=96, episodes_per_arm=384, logical_arm_cells=1920)
    data["corridor_sha256"] = make_packet_digest(data)
    scenarios = build_crossed_scenarios_criticality_v1(rows)
    data.update(scenarios=scenarios, scenario_sha256=make_packet_digest(
        dict(corridor_sha256=data["corridor_sha256"], scenarios=scenarios)))
    data["sha256"] = make_packet_digest(data)
    return decode_msg(encode_msg(data))


def build_fresh_selection_v3_manifest(corridors, *, excluded_manifests, official_xmls,
                                      xodr_by_town=None, opendrive_sha256_by_town=None,
                                      traffic_light_landmarks=None, allowed_unlisted_towns=(),
                                      min_clearance_m=150., min_traffic_light_clearance_m=40.):
    """Cross 24 firewalled approaches, using XML or a pinned CARLA map inventory."""
    if official_xmls is None:
        raise ValueError("official route XMLs required for construction")
    try:
        official, official_pins = _firewall(official_xmls)
        if xodr_by_town is not None:
            points, pins = _xodr_inventory(xodr_by_town)
            if (opendrive_sha256_by_town is not None and opendrive_sha256_by_town != pins
                    or traffic_light_landmarks is not None and traffic_light_landmarks != points):
                raise ValueError("OpenDRIVE XML disagrees with declared provenance or lights")
            traffic_light_landmarks, opendrive_sha256_by_town = points, pins
        if not opendrive_sha256_by_town:
            raise ValueError("OpenDRIVE XML SHA-256 required")
        return _build(corridors, excluded_manifests, official, traffic_light_landmarks,
                      min_clearance_m, min_traffic_light_clearance_m, official_pins=official_pins,
                      map_pins=opendrive_sha256_by_town, allowed_unlisted_towns=allowed_unlisted_towns)
    except (AttributeError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("invalid Fresh Selection geometry inputs") from exc


def discover_fresh_selection_v3_manifest(road_maps, official_xmls, *, candidate_fn, excluded_manifests,
                                         allowed_unlisted_towns=(), opendrive_sha256_by_town=None,
                                         min_clearance_m=150., min_traffic_light_clearance_m=40.):
    """Build from local (town, CARLA Map) pairs and the matrix waypoint search."""
    maps = tuple(road_maps)
    rows = (dict(row, town=town) for town, road_map in maps
            for row in candidate_fn(road_map, S2_EXTENSION_POINTS))
    return build_fresh_selection_v3_manifest(
        rows, official_xmls=official_xmls, excluded_manifests=excluded_manifests,
        opendrive_sha256_by_town=opendrive_sha256_by_town, allowed_unlisted_towns=allowed_unlisted_towns,
        xodr_by_town=_map_xml(maps), min_clearance_m=min_clearance_m,
        min_traffic_light_clearance_m=min_traffic_light_clearance_m)


def verify_fresh_selection_v3_manifest(manifest, *, official_xmls=None, xodr_by_town=None,
                                       expected_excluded_digests=None):
    """Replay every source and clearance, optionally regenerating both XML inventories."""
    try:
        if (manifest["schema"] != SCHEMA or manifest["sha256"] != make_packet_digest(
                {k: v for k, v in manifest.items() if k != "sha256"})):
            raise ValueError("invalid Fresh Selection manifest seal")
        proof = manifest["exclusion_proof"]
        if (expected_excluded_digests is not None
                and expected_excluded_digests != proof["excluded_manifest_digests"]):
            raise ValueError("wrong excluded manifest pins")
        sources = [dict(pin, corridors=manifest["exclusion_geometry"][pin["name"]],
                        partition_corridor_uids=proof["partition_corridor_uids"][pin["name"]],
                        source_documents=manifest["exclusion_sources"][pin["name"]])
                   for pin in manifest["excluded_manifests"]]
        official, official_pins = ((None, manifest["official_xml_sha256"]) if official_xmls is None
                                   else _firewall(official_xmls))
        landmarks, pins = ((manifest["traffic_light_landmarks"], manifest["opendrive_sha256_by_town"])
                           if xodr_by_town is None else _xodr_inventory(xodr_by_town))
        expected = _build(manifest["corridors"], sources, official, landmarks,
                          proof["min_clearance_m"], proof["min_traffic_light_clearance_m"],
                          official_pins=official_pins, map_pins=pins,
                          allowed_unlisted_towns=manifest["firewall_policy"]["allowed_unlisted_towns"])
        if expected["sha256"] != manifest["sha256"]:
            raise ValueError("invalid Fresh Selection geometry, proof, stratum or crossed design")
        return manifest
    except (AttributeError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("incomplete Fresh Selection manifest") from exc
