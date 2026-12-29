"""Outcome-blind Selection-v4. Only designs, map XML and offline geometry observations enter here.

The OpenDRIVE census samples lanes in travel order in the CARLA world frame.
The linked replacement uses a separate offline waypoint and connector probe.
The census reports a maximal greedy packing. Global optimality is unknown.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import re
from typing import NamedTuple
from urllib.parse import unquote
import xml.etree.ElementTree as ET

from . import dev_manifest_v2 as dev2
from . import selection_v3 as v3
from .canonical import canonical_digest
from .dev_criticality_v1 import (
    GEOMETRY_PREHISTORY_S, PREHISTORY_S, STRATA, build_crossed_scenarios_criticality_v1,
)
from .firewall import (
    OfficialFirewall, _bounds, _distance, _point_distance, _segments, assert_no_forbidden_eval_path,
    assert_official_xml_path, normalize_town,
)
from .ipc_protocol import decode_msg, encode_msg, make_packet_digest
from .selection_v3 import S2_EXTENSION_POINTS, validate_launch_geometry_v3


SCHEMA_V4 = "selection-v4/1"
SCHEMA_V4_2 = "selection-v4/2"
CENSUS_SCHEMA = "selection-v4-offline-geometry-census/1"
PROBE_SCHEMA = "selection-v4-carla-map-probe/2"
CROSSVAL_SCHEMA = "selection-v4-carla-map-crossval/2"
CANDIDATES_SCHEMA = "selection-v4-carla-map-town13-candidates/1"
ARCHIVED_MANIFEST_SHA256 = "d3f64c2b5051f7173e1b7cd4e9890462b47144d1165412723b59ce9f8a84eab0"
FAILED_CROSSVAL_SHA256 = "5e8c8dcb7eacdf8788cc066521d454c97bec686fbe48e5639c2a0bee2772cb8c"
_MIXED = "stage_1b_15_2c"
_FALLBACK = "stage_1b_12_2a"
_REMOVED = {_MIXED: (4,), _FALLBACK: (4, 12, 14)}
STAGE_1B_FAMILIES = {"Town11": 7, "Town12": 2, "Town13": 6}
STAGE_1B_ROSTERS = {
    "stage_1b_15": STAGE_1B_FAMILIES,
    _MIXED: {"Town11": 6, "Town12": 2, "Town13": 7},
    _FALLBACK: {"Town11": 6, "Town12": 2, "Town13": 4},
}
_STAGE_1B_MAPS = {*(f"Town{i:02d}" for i in range(1, 8)), "Town10HD", "Town15", *STAGE_1B_FAMILIES}
# Only the original census can assign new strata. Revisions require an authenticated archive.
STAGES = {"stage_1a_24": 24, "stage_1b_15": 15}
_FRESH = "fresh_selection_v3"
EXCLUDED_COUNTS = {**v3.EXCLUDED_COUNTS, _FRESH: 24}
_TOWN = re.compile(r"Town[0-9]{2,}(HD)?")
_EVIDENCE = re.compile(r"episode|shard|result|outcome(?![-_ ]?blind)|rollout|forensic"
                       r"|(?<![a-z0-9])(?:sealed[-_ ]?t|track[-_ ]?n)(?![a-z0-9])")
_TOL = 1e-6


def check_geometry_path(path, suffix):
    """Check both names before opening anything. Only route XML gets the XML exception."""
    path = Path(path)
    (assert_official_xml_path if suffix == ".xml" else assert_no_forbidden_eval_path)(path)
    for name in (path, path.resolve()):
        if _EVIDENCE.search(unquote(str(name)).casefold()):
            raise ValueError(f"FIREWALL_VIOLATION: evidence path {path}")
        if suffix and name.suffix.lower() != suffix:
            raise ValueError(f"FIREWALL_VIOLATION: expected {suffix} geometry file")
    return path


def _town(name):
    town = normalize_town(name)
    if not _TOWN.fullmatch(town):
        raise ValueError("invalid map town")
    return town


def _map_bytes(town, source):
    if not (isinstance(source, bytes) or isinstance(source, str) and source.lstrip().startswith("<")):
        name = getattr(source, "name", None) if hasattr(source, "read") else source
        if name is not None:
            path = check_geometry_path(name, ".xodr")
            for spelling in (path, path.resolve()):
                label = normalize_town(spelling.stem)
                if _TOWN.fullmatch(label) and label != town:
                    raise ValueError("OpenDRIVE town mismatch")
    return v3._xodr_bytes(source)


def _official_sources(official_xmls):
    documents = tuple(official_xmls)
    for source in documents:
        name = getattr(source, "name", None) if hasattr(source, "read") else source
        if name is not None:
            check_geometry_path(name, ".xml")
    return documents


def _official(official_xmls):
    return v3._firewall(_official_sources(official_xmls))


def _numbers(node, *keys):
    values = tuple(float(node.attrib[k]) for k in keys)
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite OpenDRIVE geometry")
    return values


def _cubic(coeffs, u):
    a, b, c, d = coeffs
    return ((d*u + c)*u + b)*u + a, (3*d*u + 2*c)*u + b


def _profile(nodes, key="s"):
    return sorted(_numbers(n, key, "a", "b", "c", "d") for n in nodes)


def _evaluate(records, s):
    i = bisect_right(records, (s, math.inf)) - 1
    if i < 0:
        return 0., 0.
    record = records[i]
    return _cubic(record[1:], s - record[0])


# Eight-point Gauss-Legendre quadrature on intervals with bounded heading change.
_GAUSS = ((.1834346424956498, .3626837833783620), (.5255324099163290, .3137066458778873),
          (.7966664774136267, .2223810344533745), (.9602898564975363, .1012285362903763))


def _integral(f, end, parts):
    half = end / (2 * parts)
    midpoints = ((2*i + 1)*half for i in range(parts))
    return half * math.fsum(w * (f(mid - half*x) + f(mid + half*x))
                            for mid in midpoints for x, w in _GAUSS)


def _poly3_parameter(coeffs, distance):
    """Invert arc length for a non-parametric v(u) using safeguarded Newton steps."""
    def speed(u):
        return math.hypot(1., _cubic(coeffs, u)[1])

    low, high = 0., distance
    u = distance / speed(0.)
    for _ in range(40):
        error = _integral(speed, u, max(1, math.ceil(u / 10.))) - distance
        if abs(error) < 1e-10:
            break
        if error > 0:
            high = u
        else:
            low = u
        step = u - error / speed(u)
        u = step if low < step < high else (low + high) / 2
    return u


def _reference(g, station):
    """Return inertial x, y, heading, d(heading)/ds and planar speed."""
    start, x, y, h, length = _numbers(g, "s", "x", "y", "hdg", "length")
    ds = station - start
    if length <= 0 or not -_TOL <= ds <= length + _TOL or len(g) != 1:
        raise ValueError("missing or ambiguous OpenDRIVE geometry")
    ds = min(length, max(0., ds))
    shape = g[0]
    if shape.tag == "line":
        return x + ds*math.cos(h), y + ds*math.sin(h), h, 0., 1.
    if shape.tag == "arc":
        k, = _numbers(shape, "curvature")
        if not k:
            raise ValueError("zero OpenDRIVE arc curvature")
        half = .5*k*ds
        chord = 2*math.sin(half)/k
        return x + chord*math.cos(h + half), y + chord*math.sin(h + half), h + k*ds, k, 1.
    if shape.tag == "spiral":
        k0, k1 = _numbers(shape, "curvStart", "curvEnd")
        rate = (k1 - k0) / length

        def angle(u):
            return h + (k0 + .5*rate*u)*u

        parts = max(1, math.ceil(ds * max(abs(k0), abs(k1))))
        x += _integral(lambda u: math.cos(angle(u)), ds, parts)
        y += _integral(lambda u: math.sin(angle(u)), ds, parts)
        return x, y, angle(ds), k0 + rate*ds, 1.
    if shape.tag == "poly3":
        v_coeff = _numbers(shape, "a", "b", "c", "d")
        u_coeff = (0., 1., 0., 0.)
        p = _poly3_parameter(v_coeff, ds)
        dp = 1. / math.hypot(1., _cubic(v_coeff, p)[1])
    elif shape.tag == "paramPoly3":
        u_coeff = _numbers(shape, "aU", "bU", "cU", "dU")
        v_coeff = _numbers(shape, "aV", "bV", "cV", "dV")
        dp = {"normalized": 1./length, "arcLength": 1.}[shape.get("pRange", "normalized")]
        p = ds * dp
    else:
        raise ValueError("unsupported OpenDRIVE planView primitive")
    u, du = _cubic(u_coeff, p)
    v, dv = _cubic(v_coeff, p)
    speed = math.hypot(du, dv)
    if speed == 0:
        raise ValueError("undefined OpenDRIVE tangent")
    ddu, ddv = (2*q[2] + 6*q[3]*p for q in (u_coeff, v_coeff))
    dh = dp * (du*ddv - dv*ddu) / speed**2
    c, s = math.cos(h), math.sin(h)
    return x + c*u - s*v, y + s*u + c*v, h + math.atan2(dv, du), dh, dp*speed


def _lights(root):
    # The shared implementation handles inertial, line and arc signals, including
    # sub-micrometre segment boundary rounding. Extend only its unsupported cases.
    for road in root.iterfind("road"):
        for signal in road.iterfind("signals/signal"):
            if signal.get("type") not in v3._TRAFFIC_LIGHT_TYPES:
                continue
            try:
                yield v3._signal_point(road, signal)
            except ValueError as exc:
                if not str(exc).startswith("unsupported traffic-light geometry"):
                    raise
                s, t = _numbers(signal, "s", "t")
                g = max((g for g in road.iterfind("planView/geometry") if float(g.get("s")) <= s + _TOL),
                        key=lambda g: float(g.get("s")))
                x, y, h, _, _ = _reference(g, s)
                yield v3._xy((x - t*math.sin(h), -(y + t*math.cos(h))))


def _lanes(section):
    """Lane widths use section-local sOffset, unlike road-relative laneOffset."""
    lanes = {}
    for side, sign in (("right", -1), ("left", 1)):
        for lane in section.iterfind(side + "/lane"):
            number = int(lane.attrib["id"])
            if number in lanes or number * sign <= 0:
                raise ValueError("invalid or duplicate lane ID")
            lanes[number] = lane.get("type"), _profile(lane.iterfind("width"), "sOffset")
    return lanes


def _lane_centres(lanes, ds, offset):
    centres = {}
    for side in (-1, 1):
        t, dt = offset
        number = side
        while number in lanes:
            kind, records = lanes[number]
            width, derivative = _evaluate(records, ds)
            if not records or ds < records[0][0] or width < -_TOL:
                break  # Never infer a lane centre through an unknown inner width.
            half, slope = side * width / 2, side * derivative / 2
            centres[number] = kind, width, t + half, dt + slope
            t, dt = t + 2*half, dt + 2*slope
            number += side
    return centres


def _samples(road, count):
    geometries = sorted(road.iterfind("planView/geometry"), key=lambda g: float(g.attrib["s"]))
    starts = [float(g.attrib["s"]) for g in geometries]
    sections = sorted(road.iterfind("lanes/laneSection"), key=lambda n: float(n.attrib["s"]))
    section_starts = [float(n.attrib["s"]) for n in sections]
    lanes = [_lanes(n) for n in sections]
    elevations = _profile(road.iterfind("elevationProfile/elevation"))
    offsets = _profile(road.iterfind("lanes/laneOffset"))
    paths = {}
    # Negative lanes follow increasing s under RHT. Reversing travel also
    # reverses pitch and swaps the driver's left/right in the inertial frame.
    rule = {"RHT": 1, "LHT": -1}[road.get("rule", "RHT")]
    for i in range(count):
        s = i * 5.
        section = bisect_right(section_starts, s) - 1
        if section < 0:
            continue
        centres = _lane_centres(lanes[section], s - section_starts[section], _evaluate(offsets, s))
        if not centres:
            continue
        j = bisect_right(starts, s + _TOL) - 1
        if j < 0:
            raise ValueError("missing planView at lane station")
        x, y, h, dh, speed = _reference(geometries[j], s)
        z, gradient = _evaluate(elevations, s)
        pitch = math.degrees(math.atan(gradient))
        if abs(pitch) > 2.:
            continue
        for number, (kind, width, t, dt) in centres.items():
            if kind != "driving" or width < 2.8 or speed - t*dh <= 0:
                continue
            direction = rule if number < 0 else -rule
            delta = math.atan2(dt, speed - t*dh)
            yaw = (0. if direction == 1 else 180.) - math.degrees(h + delta)
            point = [x - t*math.sin(h), -(y + t*math.cos(h)), z]
            rotation = [direction*pitch, (yaw + 180.) % 360. - 180., 0.]
            adjacent = {}
            for sign in (-1, 1):
                neighbour = number - direction*sign or -number
                if neighbour not in centres:
                    continue
                lane_type, w, other, _ = centres[neighbour]
                distance = direction * (t - other) * math.cos(delta)
                if lane_type in ("driving", "shoulder") and w >= 2.8 and 2.9 <= sign*distance <= 4.5:
                    adjacent[sign] = distance
            key = number, direction
            if key not in paths:
                paths[key] = [None] * count
            paths[key][i] = point, rotation, width, adjacent
    for number, direction in sorted(paths):
        yield paths[number, direction][::direction]


def _straight(window):
    (x0, y0, _), (_, heading, _), _, _ = window[0]
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    for i, ((x, y, _), (_, yaw, _), _, _) in enumerate(window):
        if (abs(c*(x-x0) + s*(y-y0) - 5.*i) > .5 or abs(c*(y-y0) - s*(x-x0)) > .45
                or abs((yaw - heading + 180.) % 360. - 180.) > 1.5):
            return False
    return True


def _windows(town, road, extension):
    length, = _numbers(road, "length")
    size = 26 + extension
    count = 1 + math.floor((length + _TOL) / 5.)
    if count < size:
        return
    road_id = int(road.attrib["id"])
    for samples in _samples(road, count):
        for start in range(count - size + 1):
            window = samples[start:start + size]
            if None in window or not _straight(window):
                continue
            # Continuous pavement over the actor footprints, 20..40 m from
            # the ego launch anchor (base point 9), as in the waypoint search.
            neighbours = [p[3] for p in window[extension + 13:extension + 18]]
            for sign in (-1, 1):
                if not all(sign in side for side in neighbours):
                    continue
                arrays = dict(route=[p[0] for p in window], rotations=[p[1] for p in window],
                              lane_widths=[p[2] for p in window], road_ids=[road_id]*size)
                row = dict(town=town, sign=sign, adjacent_m=neighbours[2][sign], emergence_m=neighbours[3][sign],
                           upstream_extension={k: v[:extension] for k, v in arrays.items()},
                           **{k: v[extension:] for k, v in arrays.items()})
                try:
                    validate_launch_geometry_v3(row, STRATA["S2"]["ego_speed_mps"], PREHISTORY_S)
                except ValueError:
                    continue
                yield row


def _parse(raw):
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("invalid OpenDRIVE XML") from exc
    if root.tag != "OpenDRIVE":
        raise ValueError("expected OpenDRIVE XML")
    return root


def _roads(root):
    roads = {}
    for road in root.iterfind("road"):
        if road.get("junction") == "-1":
            number = int(road.attrib["id"])
            if number in roads:
                raise ValueError("duplicate OpenDRIVE road ID")
            roads[number] = road
    return sorted(roads.items())


def extract_xodr_corridor_candidates(town, xodr_bytes, *, extension_points=S2_EXTENSION_POINTS):
    """Return all straight split windows. Exclusion and light checks occur during selection."""
    if type(extension_points) is not int or extension_points < S2_EXTENSION_POINTS:
        raise ValueError("at least 15 extension points required for S2")
    town = _town(town)
    root = _parse(_map_bytes(town, xodr_bytes))
    try:
        return [row for _, road in _roads(root) for row in _windows(town, road, extension_points)]
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed OpenDRIVE geometry") from exc


def _fixture_pair(value):
    if isinstance(value, (str, Path)):
        path = check_geometry_path(value, None)
        if path.is_dir():
            # Never glob arbitrary JSON in a directory containing other evidence.
            value = sorted(p for p in path.glob("*.json")
                           if re.fullmatch(r"(?:fixtures?|town11_noncert|f\d+).*", p.stem, re.I))
        else:
            raw = check_geometry_path(path, ".json").read_bytes()
            value = decode_msg(b'{"fixtures":' + raw + b'}')["fixtures"]
            if isinstance(value, list) and any(not isinstance(d, dict) for d in value):
                raise ValueError("expected embedded Town11 fixture documents")
    if isinstance(value, dict):
        value = value.get("fixtures", value.get("source_documents"))
        if not isinstance(value, list) or any(not isinstance(d, dict) for d in value):
            raise ValueError("expected embedded Town11 fixture documents")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("expected two Town11 fixture documents")
    return [v if isinstance(v, dict) else check_geometry_path(v, ".json") for v in value]


def _fresh_source(doc):
    if not isinstance(doc, dict):
        raise ValueError("expected embedded Fresh Selection-v3 source")
    v3.verify_fresh_selection_v3_manifest(doc)
    rows = sorted(map(v3.exclusion_geometry_row, doc["corridors"]), key=lambda r: r["corridor_uid"])
    return dict(name=_FRESH, sha256=doc["sha256"], corridor_count=len(rows), corridors=rows,
                geometry_sha256=make_packet_digest(rows), source_documents=doc,
                partition_corridor_uids={"selection_v3": [r["corridor_uid"] for r in rows]})


def load_exclusion_source_v4(name, path_or_docs):
    """Check canonical document seals, retaining the cert adapter's exact file identity."""
    if name not in EXCLUDED_COUNTS:
        raise ValueError("unknown exclusion source")
    if name == v3._TOWN11:
        source = _fixture_pair(path_or_docs)
    elif isinstance(path_or_docs, dict):
        source = path_or_docs
    else:
        source = check_geometry_path(path_or_docs, ".json")
    if name == _FRESH:
        return _fresh_source(v3._read_source(source))
    return v3.load_exclusion_source_v3(name, source)


class _Exclusions(NamedTuple):
    pins: list
    geometry: dict
    partitions: dict
    documents: dict
    paths: list


def _exclusions(sources):
    # Recompute every projection from its embedded document. Neither replay nor
    # verification interprets strings nested in a document as filesystem paths.
    by_name = {}
    for source in sources:
        name = source["name"]
        if name not in EXCLUDED_COUNTS or name in by_name:
            raise ValueError("unknown or duplicate exclusion source")
        by_name[name] = source
    if set(by_name) != set(EXCLUDED_COUNTS):
        raise ValueError("all five exclusion sources required")
    pins, geometry, partitions, documents = v3._exclusions([by_name[k] for k in v3.EXCLUDED_COUNTS])
    fresh = _fresh_source(by_name[_FRESH]["source_documents"])
    if make_packet_digest(fresh) != make_packet_digest(by_name[_FRESH]):
        raise ValueError("unverified Fresh Selection-v3 projection")
    retired = fresh["source_documents"]
    # A file-backed certificate uses SHA-256 of the exact JSON bytes. A v3
    # built in memory can instead bind the same document's canonical seal.
    for pin in pins:
        name = pin["name"]
        historical = retired["exclusion_proof"]["excluded_manifest_digests"][name]
        if name == v3._CERT and "source_json" in documents[name] and (
                "source_json" not in retired["exclusion_sources"][name]):
            historical_match = historical == v3._cert_source(documents[name])[0]["sha256"]
        else:
            historical_match = historical == pin["sha256"]
        if (not historical_match or make_packet_digest(retired["exclusion_geometry"][name])
                != pin["geometry_sha256"]):
            raise ValueError("inconsistent prior exclusions in Fresh Selection-v3")
    pins.append({k: fresh[k] for k in ("name", "sha256", "corridor_count", "geometry_sha256")})
    geometry[_FRESH] = fresh["corridors"]
    partitions[_FRESH] = fresh["partition_corridor_uids"]
    documents[_FRESH] = retired
    paths = [v3._path(row) for rows in geometry.values() for row in rows]
    if (len({p.uid for p in paths}) != 222 or len(paths) != 222
            or len({p["sha256"] for p in pins}) != 5):
        raise ValueError("expected 222 unique excluded corridors and five distinct pins")
    return _Exclusions(pins, geometry, partitions, documents, paths)


def _policy(allowed, cap, priority, minimum, light_minimum):
    if (not v3._finite(minimum) or minimum < 150.
            or not v3._finite(light_minimum) or light_minimum < 40.):
        raise ValueError("invalid corridor or traffic-light clearance")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("per_town_cap must be a positive integer")
    order = list(map(_town, priority))
    if len(order) != len(set(order)):
        raise ValueError("duplicate town priority")
    return dict(allowed_unlisted_towns=sorted(set(map(_town, allowed))),
                per_town_cap=cap, town_priority=order)


def _light_distance(path, lights):
    left, right, bottom, top = path.bounds
    best = math.inf
    for x, y in lights:
        if max(left - x, x - right, bottom - y, y - top) >= best:
            continue
        for a, b in _segments(path.points):
            best = min(best, _point_distance((x, y), a, b))
    return best


def _balanced(pools, policy):
    """Round-robin independent same-town packings, breaking ties by priority then name."""
    priority = policy["town_priority"]
    towns = [t for t in priority if t in pools] + sorted(set(pools) - set(priority))
    return [pools[t][i] for i in range(max((len(p) for p in pools.values()), default=0))
            for t in towns if i < len(pools[t])]


def _proof(rows, exclusions, lights, minimum, light_minimum):
    pins, geometry, partitions, _, blocked = exclusions
    external, mutual, chosen = {}, {}, []
    roles = partitions[v3._CERT]
    for row in rows:
        path = v3._path(row)
        if (not v3._clear(path, blocked, minimum, external)
                or not v3._clear(path, chosen, minimum, mutual)):
            raise ValueError("shared road IDs or clearance violation")
        chosen.append(path)
    used = {p.uid for p in chosen}
    if used.intersection(roles[v3._PRIMARY] + roles[v3._RESERVE]):
        raise ValueError("borrowed certification corridor")
    return dict(
        mode="B", excluded_manifest_digests={pin["name"]: pin["sha256"] for pin in pins},
        partition_counts={name: {k: len(v) for k, v in parts.items()} for name, parts in partitions.items()},
        partition_corridor_uids=partitions, cert_primary_corridor_uids=roles[v3._PRIMARY],
        cert_reserve_corridor_uids=roles[v3._RESERVE], total_unique_excluded_corridor_uids=len(blocked),
        borrowed_cert_primaries=0, borrowed_cert_reserves=0, shared_road_ids=[],
        min_clearance_m=minimum, excluded_witness=external or None, mutual_witness=mutual or None,
        min_clearance_witnessed_m=min((w["distance_m"] for w in (external, mutual) if w), default=None),
        min_traffic_light_clearance_m=light_minimum,
        traffic_light_clearance_witnessed_m=min((r["traffic_light_clearance_m"] for r in rows), default=None),
        traffic_light_landmarks_sha256=make_packet_digest(lights),
        exclusion_geometry_sha256=make_packet_digest(geometry))


class _Scan(NamedTuple):
    rows: list
    exclusions: _Exclusions
    policy: dict
    official_pins: list
    map_pins: dict
    lights: dict
    minimum: float
    light_minimum: float
    candidate_source: str

    def available(self):
        cap = self.policy["per_town_cap"]
        if cap is None:
            return self.rows
        counts, available = Counter(), []
        for row in self.rows:
            town = row["town"]
            if counts[town] < cap:
                available.append(row)
                counts[town] += 1
        return available

    def proof(self, rows):
        return _proof(rows, self.exclusions, self.lights, self.minimum, self.light_minimum)


def _manifest(stage, scan):
    if stage not in STAGES:
        raise ValueError("unknown selection stage")
    rows, n = scan.available(), STAGES[stage]
    if len(rows) < n:
        raise ValueError(f"insufficient independent firewalled families: {len(rows)} of {n}")
    # Assign strata in town blocks so a three-town round robin cannot confound
    # town with stratum. Preserve the geometry order within each town.
    chosen = [dict(row, partition="selection_v4", criticality_stratum=tuple(STRATA)[i % 3])
              for i, row in enumerate(sorted(rows[:n], key=lambda r: r["town"]))]
    if len({r["firewall"]["official_routes_sha256"] for r in chosen}) != 1:
        raise ValueError("inconsistent official route identities")
    data = dict(schema=SCHEMA_V4, stage_mode=stage, simulator_rollouts_executed=0,
                candidate_source=scan.candidate_source,
                geometry_prehistory_s=GEOMETRY_PREHISTORY_S, prehistory_s=PREHISTORY_S, strata_spec=STRATA,
                excluded_manifests=scan.exclusions.pins, exclusion_geometry=scan.exclusions.geometry,
                exclusion_sources=scan.exclusions.documents, official_xml_sha256=scan.official_pins,
                firewall_policy=scan.policy, opendrive_sha256_by_town=scan.map_pins,
                traffic_light_landmarks=scan.lights, exclusion_proof=scan.proof(chosen),
                corridors=chosen, n_families=n, n_roots=4*n, episodes_per_arm=16*n, logical_arm_cells=80*n)
    return _seal_manifest(data, build_crossed_scenarios_criticality_v1(chosen))


def _seal_manifest(data, scenarios):
    data["corridor_sha256"] = make_packet_digest(data)
    data.update(scenarios=scenarios, scenario_sha256=make_packet_digest(
        dict(corridor_sha256=data["corridor_sha256"], scenarios=scenarios)))
    data["sha256"] = make_packet_digest(data)
    return decode_msg(encode_msg(data))


def _rank(row):
    # Same key for supplied and extracted candidates. Compare coordinates
    # before rotations or offsets, ignoring any non-geometric metadata.
    return (v3._road_ids(row), row["sign"], tuple(map(tuple, dev2._all(row, "route"))),
            tuple(map(tuple, dev2._all(row, "rotations"))), dev2._all(row, "lane_widths"),
            dev2._all(row, "road_ids"), row["adjacent_m"], row["emergence_m"])


def _pack(town, windows, official, policy, lights, excluded, minimum, light_minimum, stats):
    """Try alternatives on a road until one passes. Then all its other windows conflict."""
    chosen, paths = [], []
    occupied = {road for path in excluded for road in path.roads}
    allowed = policy["allowed_unlisted_towns"]
    for row in windows:
        stats["candidate_windows"] += 1
        if row.get("pre_inspected_smoke", False) is not False or row.get("reopened_confirmation", False) is not False:
            stats["inspected"] += 1
            continue
        roads = v3._road_ids(row)
        if occupied.intersection(roads):
            stats["shared_road"] += 1
            continue
        if not lights:
            stats["missing_lights"] += 1
            continue
        if official and not official[0].routes.get(town) and town not in allowed:
            stats["official_firewall"] += 1
            continue
        # Cheap sample/road pruning before hashing, continuous official checks,
        # and the exact light distance. Never accept on the basis of a box.
        path = v3._path(dict(row, corridor_uid=""))
        if not v3._clear(path, excluded, minimum):
            stats["exclusion_clearance"] += 1
            continue
        if not v3._clear(path, paths, minimum):
            stats["peer_clearance"] += 1
            continue
        try:
            candidate = v3._candidate(row, official, allowed)
        except ValueError as exc:
            if str(exc).startswith("FIREWALL_VIOLATION:"):
                stats["official_firewall"] += 1
                continue
            if str(exc).startswith("insufficient upstream extension"):
                stats["insufficient_launch"] += 1
                continue
            raise
        distance = _light_distance(path, lights)
        if distance < light_minimum:
            stats["traffic_light"] += 1
            continue
        paths.append(v3._path(candidate))
        occupied.update(roads)
        chosen.append(dict(candidate, traffic_light_clearance_m=distance))
    return chosen


def _maps(xodr_by_town):
    maps = {}
    for name, source in xodr_by_town.items():
        town = _town(name)
        if town in maps:
            raise ValueError("duplicate OpenDRIVE town")
        maps[town] = source
    if not maps:
        raise ValueError("OpenDRIVE XML required")
    return maps


def _scan(corridors, excluded_manifests, official_xmls, xodr_by_town, policy, minimum, light_minimum,
          *, replay=None):
    exclusions = _exclusions(excluded_manifests)
    historical = exclusions.documents[_FRESH]
    origin = "opendrive" if corridors is None else "provided"
    if replay is not None:
        origin = replay["candidate_source"]
        if origin not in ("opendrive", "provided"):
            raise ValueError("invalid candidate source")
        if origin == "opendrive" and xodr_by_town is not None and official_xmls is not None:
            corridors = None  # Replay discovery and selection over every pinned town.
    if official_xmls is None:
        if replay is None:
            raise ValueError("both official XMLs required")
        official, official_pins = None, replay["official_xml_sha256"]
    else:
        official, official_pins = _official(official_xmls)
        official[0].min_clearance_m = minimum
    if sorted(official_pins) != sorted(historical["official_xml_sha256"]):
        raise ValueError("official route XML pins differ from the retired design")
    grouped = defaultdict(list)
    if corridors is not None:
        for row in corridors:
            grouped[v3._town(row)].append(row)
    if xodr_by_town is None:
        if replay is None:
            raise ValueError("OpenDRIVE XML required")
        maps = _maps(replay["opendrive_sha256_by_town"])
    else:
        maps = _maps(xodr_by_town)
    if grouped.keys() - maps.keys():
        raise ValueError("missing OpenDRIVE map")
    inventories, map_pins, pools, breakdown = {}, {}, {}, {}
    for town in sorted(maps):
        if xodr_by_town is None:
            pin = replay["opendrive_sha256_by_town"][town]
            if not re.fullmatch(r"[0-9a-f]{64}", pin):
                raise ValueError("invalid OpenDRIVE pin")
            lights = sorted(map(v3._xy, replay["traffic_light_landmarks"][town]))
        else:
            raw = _map_bytes(town, maps[town])
            pin = sha256(raw).hexdigest()
            root = _parse(raw)
            lights = sorted(_lights(root))
        inventories[town], map_pins[town] = lights, pin
        stats = dict.fromkeys(("candidate_windows", "shared_road", "inspected", "missing_lights",
                               "official_firewall", "exclusion_clearance", "peer_clearance",
                               "insufficient_launch", "traffic_light"), 0)
        if corridors is None:
            roads = _roads(root)
            stats.update(total_roads=len(root.findall("road")), nonjunction_roads=len(roads),
                         official_routes=len(official[0].routes.get(town, ())), traffic_lights=len(lights))
            windows = (r for _, road in roads
                       for r in sorted(_windows(town, road, S2_EXTENSION_POINTS), key=_rank))
        else:
            windows = sorted(grouped[town], key=_rank)
        blocked = [p for p in exclusions.paths if p.town == town]
        pools[town] = _pack(town, windows, official, policy, lights, blocked, minimum, light_minimum, stats)
        stats["greedy_independent_families"] = len(pools[town])
        stats["corridor_uids"] = [r["corridor_uid"] for r in pools[town]]
        breakdown[town] = stats
        if corridors is None:
            del roads  # Release the previous town's XML nodes before parsing the next.
        if xodr_by_town is not None:
            root.clear()
    return _Scan(_balanced(pools, policy), exclusions, policy, official_pins, map_pins,
                 inventories, minimum, light_minimum, origin), breakdown


def build_selection_v4_manifest(corridors=None, *, excluded_manifests, official_xmls, xodr_by_town,
                                stage_mode="stage_1a_24", allowed_unlisted_towns=(), per_town_cap=None,
                                town_priority=(), min_clearance_m=150., min_traffic_light_clearance_m=40.):
    """Select from supplied static candidates or extract directly from each supplied map."""
    try:
        policy = _policy(allowed_unlisted_towns, per_town_cap, town_priority,
                         min_clearance_m, min_traffic_light_clearance_m)
        inputs, _ = _scan(corridors, excluded_manifests, official_xmls, xodr_by_town, policy,
                          min_clearance_m, min_traffic_light_clearance_m)
        return _manifest(stage_mode, inputs)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("invalid Selection-v4 geometry inputs") from exc


def verify_selection_v4_manifest(manifest, *, official_xmls=None, xodr_by_town=None,
                                 expected_excluded_digests=None):
    """Rebuild the full sealed design, optionally replaying both XML inventories."""
    try:
        if (manifest["schema"] not in (SCHEMA_V4, SCHEMA_V4_2) or manifest["sha256"] != make_packet_digest(
                {k: v for k, v in manifest.items() if k != "sha256"})):
            raise ValueError("invalid Selection-v4 seal")
        proof = manifest["exclusion_proof"]
        if expected_excluded_digests is not None and expected_excluded_digests != proof["excluded_manifest_digests"]:
            raise ValueError("wrong excluded manifest pins")
        sources = [dict(pin, corridors=manifest["exclusion_geometry"][pin["name"]],
                        partition_corridor_uids=proof["partition_corridor_uids"][pin["name"]],
                        source_documents=manifest["exclusion_sources"][pin["name"]])
                   for pin in manifest["excluded_manifests"]]
        minimum, light_minimum = proof["min_clearance_m"], proof["min_traffic_light_clearance_m"]
        policy = manifest["firewall_policy"]
        checked = _policy(policy["allowed_unlisted_towns"], policy["per_town_cap"],
                          policy["town_priority"], minimum, light_minimum)
        if manifest["schema"] == SCHEMA_V4_2:
            expected = _replay_revision(manifest, sources, official_xmls, xodr_by_town, checked,
                                        minimum, light_minimum)
        else:
            inputs, _ = _scan(manifest["corridors"], sources, official_xmls, xodr_by_town, checked,
                              minimum, light_minimum, replay=manifest)
            expected = _manifest(manifest["stage_mode"], inputs)
        if manifest["sha256"] != expected["sha256"]:
            raise ValueError("invalid Selection-v4 geometry, proof or crossed design")
        return manifest
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("incomplete Selection-v4 manifest") from exc


def compute_offline_geometry_census_v4(*, xodr_by_town, official_xmls, excluded_manifests,
                                       allowed_unlisted_towns=(), per_town_cap=None, town_priority=(),
                                       min_clearance_m=150., min_traffic_light_clearance_m=40.,
                                       include_draft=False):
    """Count every supplied map. Optionally return (sealed receipt, unsigned draft or None)."""
    try:
        policy = _policy(allowed_unlisted_towns, per_town_cap, town_priority,
                         min_clearance_m, min_traffic_light_clearance_m)
        inputs, breakdown = _scan(None, excluded_manifests, official_xmls, xodr_by_town, policy,
                                  min_clearance_m, min_traffic_light_clearance_m)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("invalid offline geometry census inputs") from exc
    count = len(inputs.available())
    stage = next((mode for mode, n in STAGES.items() if count >= n), None)
    recommendation = {"stage_1a_24": "STAGE_1A_24_FEASIBLE", "stage_1b_15": "STAGE_1B_15_FALLBACK",
                      None: "INSUFFICIENT_FAMILIES"}[stage]
    receipt = dict(schema=CENSUS_SCHEMA, simulator_rollouts_executed=0, per_town=breakdown,
                   greedy_independent_families=len(inputs.rows), families_after_cap=count,
                   recommendation=recommendation, stage_mode=stage, firewall_policy=policy,
                   excluded_manifests=inputs.exclusions.pins, official_xml_sha256=inputs.official_pins,
                   opendrive_sha256_by_town=inputs.map_pins, exclusion_proof=inputs.proof(inputs.rows))
    receipt["sha256"] = make_packet_digest(receipt)
    if not include_draft:
        return receipt
    draft = None
    if stage:
        draft = _manifest(stage, inputs)
        del draft["sha256"]
        draft["dry_run"] = True
    return receipt, draft


def _seal_matches(document, expected):
    return (document["sha256"] == expected
            and make_packet_digest({k: v for k, v in document.items() if k != "sha256"}) == expected)


def _stage_1b_inputs(census, expected, xodr_by_town, official_xmls):
    """Take one immutable snapshot for discovery, external replay and distance checks."""
    if (not _seal_matches(census, expected) or census["schema"] != CENSUS_SCHEMA
            or census["stage_mode"] != "stage_1b_15" or type(census["simulator_rollouts_executed"]) is not int
            or census["simulator_rollouts_executed"] != 0
            or set(census["opendrive_sha256_by_town"]) != _STAGE_1B_MAPS
            or set(census["per_town"]) != _STAGE_1B_MAPS
            or any(len(stats["corridor_uids"]) != STAGE_1B_FAMILIES.get(town, 0)
                   for town, stats in census["per_town"].items())):
        raise ValueError("expected pinned Stage 1B 12-town census")
    pins = {p["name"]: p["sha256"] for p in census["excluded_manifests"]}
    if (set(pins) != set(EXCLUDED_COUNTS) or len(set(pins.values())) != 5
            or census["exclusion_proof"]["excluded_manifest_digests"] != pins):
        raise ValueError("expected five independent exclusion pins")
    xml = [dev2._official_bytes(doc) for doc in _official_sources(official_xmls)]
    if len(xml) != 2 or [sha256(doc).hexdigest() for doc in xml] != census["official_xml_sha256"]:
        raise ValueError("wrong official XML pins")
    maps = _maps(xodr_by_town)
    if set(maps) != _STAGE_1B_MAPS:
        raise ValueError("expected all 12 OpenDRIVE maps")
    for town, source in maps.items():
        maps[town] = _map_bytes(town, source)
        if sha256(maps[town]).hexdigest() != census["opendrive_sha256_by_town"][town]:
            raise ValueError(f"wrong OpenDRIVE pin for {town}")
    return maps, xml, pins


def _replay_stage_1b(manifest, census, maps, xml, pins):
    rows = manifest["corridors"]
    mode = manifest["stage_mode"]
    slots = [uid for town in STAGE_1B_FAMILIES for uid in census["per_town"][town]["corridor_uids"]]
    if mode == _FALLBACK:
        slots = [uid for i, uid in enumerate(slots) if i not in _REMOVED[mode]]
    elif mode == _MIXED and len(rows) == 15:
        slots[4] = rows[4]["corridor_uid"]
    if (mode not in STAGE_1B_ROSTERS
            or manifest["schema"] != (SCHEMA_V4_2 if mode in _REMOVED else SCHEMA_V4)
            or manifest["candidate_source"] != ("opendrive+carla_map_linked" if mode == _MIXED else "opendrive")
            or manifest["excluded_manifests"] != census["excluded_manifests"]
            or manifest["firewall_policy"] != census["firewall_policy"]
            or Counter(r["town"] for r in rows) != STAGE_1B_ROSTERS[mode]
            or Counter(r["criticality_stratum"] for r in rows) != dict.fromkeys(STRATA, len(slots)//3)
            or [r["corridor_uid"] for r in rows] != slots
            or any(len(r["upstream_extension"]["route"]) != 15 or len(r["route"]) != 26 for r in rows)):
        raise ValueError("design differs from pinned Stage 1B roster")
    # Full regeneration also checks the zero count, all 222 projections and
    # partitions, launch geometry, crossed roots and every derived seal.
    return verify_selection_v4_manifest(manifest, official_xmls=map(BytesIO, xml), xodr_by_town=maps,
                                        expected_excluded_digests=pins)


def build_stage1b_manifest(*, excluded_manifests, official_xmls, xodr_by_town, census, expected_census_sha256):
    """Build only the single-road design identified by the independent census."""
    try:
        maps, xml, pins = _stage_1b_inputs(census, expected_census_sha256, xodr_by_town, official_xmls)
        sources = list(excluded_manifests)
        if {s["name"]: s["sha256"] for s in sources} != pins:
            raise ValueError("wrong excluded manifest pins")
        manifest = build_selection_v4_manifest(
            excluded_manifests=sources, official_xmls=map(BytesIO, xml), xodr_by_town=maps,
            stage_mode="stage_1b_15", **census["firewall_policy"])
        return _replay_stage_1b(manifest, census, maps, xml, pins)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("incomplete Stage 1B inputs") from exc


def _verify_archive(archive, failed, census):
    """Authenticate both original documents before considering a replacement."""
    if (not _seal_matches(archive, ARCHIVED_MANIFEST_SHA256)
            or not _seal_matches(failed, FAILED_CROSSVAL_SHA256)
            or failed["schema"] != CROSSVAL_SCHEMA or failed["stage_mode"] != "stage_1b_15"
            or failed["simulator_rollouts_executed"] != 0 or failed["all_15_passed"] is not False
            or failed["manifest_sha256"] != archive["sha256"] or failed["census_sha256"] != census["sha256"]
            or failed["minimums"] != _MINIMUMS or failed["maximums"] != _MAXIMUMS
            or failed["excluded_manifest_digests"] != archive["exclusion_proof"]["excluded_manifest_digests"]
            or any(failed[k] != archive[k] for k in ("official_xml_sha256", "opendrive_sha256_by_town"))
            or len(failed["corridors"]) != 15 or len(archive["corridors"]) != 15):
        raise ValueError("wrong Turn-15 archived manifest or failed cross-validation receipt")
    for i, row in enumerate(archive["corridors"]):
        report = failed["corridors"][i]
        if (not _seal_matches(report, report["sha256"]) or report["passed"] is not (i != 4)
                or any(row[k] != report[k] for k in ("town", "corridor_uid", "family_uid"))
                or report["stratum"] != row["criticality_stratum"]):
            raise ValueError("wrong archived corridor identity or outcome")
        if i != 4:
            _check_geometry_corridor_v4(report, _MINIMUMS, _MAXIMUMS)
        elif (row["town"] != "Town11" or row["criticality_stratum"] != "S1" or v3._road_ids(row) != [269]
              or report["failures"] != ["shared_road_ids"]
              or report["shared_road_ids"] != dict(official=[269], excluded=[], peers=[])):
            raise ValueError("expected the sole Town11 road 269 rejection at slot 04")


def _revision(archive, exclusions, replacement=None):
    """Keep the original slot order and root IDs, including gaps in the 12-family fallback."""
    mode = _MIXED if replacement else _FALLBACK
    retained = [i for i in range(15) if i not in _REMOVED[mode]]
    revision = dict(archived_manifest_sha256=ARCHIVED_MANIFEST_SHA256,
                    failed_crossval_sha256=FAILED_CROSSVAL_SHA256, retained_slots=retained,
                    removed_corridors=[archive["corridors"][i] for i in _REMOVED[mode]])
    rows = [archive["corridors"][i] for i in retained]
    scenarios = [s for s in archive["scenarios"] if s["root_id"]//4 in retained]
    if replacement:
        row, observation, digest = replacement
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid Town13 candidate source digest")
        revision.update(town13_candidates_sha256=digest, linked_observation=observation)
        rows.insert(4, row)
        new = build_crossed_scenarios_criticality_v1([row])
        scenarios[16:16] = [dict(s, root_id=16+s["root_id"]) for s in new]
    n = len(rows)
    if (Counter(r["town"] for r in rows) != STAGE_1B_ROSTERS[mode]
            or Counter(r["criticality_stratum"] for r in rows) != dict.fromkeys(STRATA, n//3)
            or len({r["family_uid"] for r in rows}) != n or len(scenarios) != 4*n):
        raise ValueError("revised Stage 1B slots changed")
    data = {k: v for k, v in archive.items() if k not in ("sha256", "scenario_sha256", "scenarios", "corridor_sha256")}
    proof = archive["exclusion_proof"]
    data.update(schema=SCHEMA_V4_2, stage_mode=mode, revision=revision, corridors=rows, n_families=n,
                n_roots=4*n, episodes_per_arm=16*n, logical_arm_cells=80*n,
                candidate_source="opendrive+carla_map_linked" if replacement else "opendrive",
                exclusion_proof=_proof(rows, exclusions, archive["traffic_light_landmarks"],
                                       proof["min_clearance_m"], proof["min_traffic_light_clearance_m"]))
    return _seal_manifest(data, scenarios)


def _replay_revision(manifest, sources, official_xmls, xodr_by_town, policy, minimum, light_minimum):
    # Restore the dropped corridors so even XML-free registration can verify
    # the pinned archive. Compare the complete revised seal in the caller.
    mode, revision = manifest["stage_mode"], manifest["revision"]
    rows = list(manifest["corridors"])
    if mode == _MIXED:
        rows.pop(4)
    for slot, removed in zip(_REMOVED[mode], revision["removed_corridors"], strict=True):
        rows.insert(slot, removed)
    xml = None if official_xmls is None else [dev2._official_bytes(s) for s in _official_sources(official_xmls)]
    maps = None if xodr_by_town is None else {k: _map_bytes(k, v) for k, v in _maps(xodr_by_town).items()}
    inputs, _ = _scan(rows, sources, map(BytesIO, xml) if xml else None, maps, policy, minimum, light_minimum,
                      replay=dict(manifest, candidate_source="opendrive"))
    archive = _manifest("stage_1b_15", inputs)
    if archive["sha256"] != ARCHIVED_MANIFEST_SHA256:
        raise ValueError("revised design does not reconstruct the pinned Stage 1B archive")
    if mode == _FALLBACK:
        return _revision(archive, inputs.exclusions)
    observation = revision["linked_observation"]
    candidate = _linked_candidate(observation, archive)
    if candidate is None:
        raise ValueError("invalid linked-road candidate")
    winner = _select_replacement([(candidate, observation)], archive, inputs.exclusions, maps, xml)
    if winner is None:
        raise ValueError("ineligible linked-road candidate")
    return _revision(archive, inputs.exclusions, (*winner, revision["town13_candidates_sha256"]))


def _revision_inputs(archived_manifest, failed_crossval, excluded_manifests,
                     official_xmls, xodr_by_town, census, expected_census_sha256):
    _verify_archive(archived_manifest, failed_crossval, census)
    maps, xml, pins = _stage_1b_inputs(census, expected_census_sha256, xodr_by_town, official_xmls)
    exclusions = _exclusions(excluded_manifests)
    if exclusions.pins != archived_manifest["excluded_manifests"]:
        raise ValueError("wrong archived exclusion pins")
    _replay_stage_1b(archived_manifest, census, maps, xml, pins)
    return exclusions, maps, xml


def build_stage1b_manifest_2a(*, archived_manifest, failed_crossval, **inputs):
    """Apply the deterministic strict 12-family fallback to the original sealed archive."""
    try:
        exclusions, _, _ = _revision_inputs(archived_manifest, failed_crossval, **inputs)
        return _revision(archived_manifest, exclusions)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("incomplete Stage 1B 2A inputs") from exc


def build_stage1b_manifest_2c(*, archived_manifest, failed_crossval, candidates, auto_fallback=False, **inputs):
    """Replace slot 04 with the first eligible ranked Town13 window, or optionally build 2A."""
    try:
        exclusions, maps, xml = _revision_inputs(archived_manifest, failed_crossval, **inputs)
        windows = _town13_windows(candidates, archived_manifest)
        winner = _select_replacement(windows, archived_manifest, exclusions, maps, xml,
                                     candidates["official_road_ids"])
        if winner is None:
            if auto_fallback is not True:
                raise ValueError("no eligible Town13 replacement")
            return _revision(archived_manifest, exclusions)
        return _revision(archived_manifest, exclusions, (*winner, candidates["sha256"]))
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("incomplete Stage 1B 2C inputs") from exc


def _probe_waypoint(wp):
    fields = {"xyz", "road_id", "lane_id", "driving", "width_m", "yaw_deg", "pitch_deg"}
    if (not isinstance(wp, dict) or set(wp) != fields or type(wp["driving"]) is not bool
            or type(wp["road_id"]) is not int or type(wp["lane_id"]) is not int
            or not isinstance(wp["xyz"], list) or len(wp["xyz"]) != 3
            or not all(map(v3._finite, (*wp["xyz"], wp["width_m"], wp["yaw_deg"], wp["pitch_deg"])))):
        raise ValueError("malformed map waypoint")


def _probe_samples(row, observation):
    """Require raw observations, including all successor alternatives. No verdicts."""
    samples = observation["samples"]
    fields = {"town", "corridor_uid", "samples"}
    if "link_road_ids" in row:
        fields.add("links")
        links = observation.get("links")
        if not isinstance(links, list) or len(links) != 40:
            raise ValueError("expected 40 linked waypoint intervals")
        for link in links:
            if not isinstance(link, list) or len(link) not in (0, 4):
                raise ValueError("invalid linked waypoint interval")
            for wp in link:
                _probe_waypoint(wp)
    if (set(observation) != fields
            or observation["town"] != row["town"] or observation["corridor_uid"] != row["corridor_uid"]
            or not isinstance(samples, list) or len(samples) != 41):
        raise ValueError("incomplete or mismatched map corridor")
    for i, sample in enumerate(samples):
        if set(sample) != {"waypoint", "next", "adjacent", "adjacent_next"}:
            raise ValueError("unexpected map sample fields")
        wp, adj = sample["waypoint"], sample["adjacent"]
        for item in (wp, adj):
            if item is not None:
                _probe_waypoint(item)
        for key in ("next", "adjacent_next"):
            if not isinstance(sample[key], list):
                raise ValueError("missing successor list")
            for item in sample[key]:
                _probe_waypoint(item)
        if ((i == 40 and sample["next"]) or (not 28 <= i <= 32 and adj is not None)
                or (adj is None and sample["adjacent_next"])):
            raise ValueError("unexpected map observations outside requested stations")
    return samples


def _angle(a, b=0.):
    return abs((a - b + 180.) % 360. - 180.)


def _local(origin, xyz):
    dx, dy = (xyz[i] - origin["xyz"][i] for i in (0, 1))
    yaw = math.radians(origin["yaw_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    return dx*c + dy*s, dy*c - dx*s


def _successor_error(choices, target):
    """An arbitrary nonempty next(5) is insufficient at a fork."""
    if target is None:
        return None
    return min((math.dist(wp["xyz"], target["xyz"]) for wp in choices
                if wp["driving"] and wp["road_id"] == target["road_id"] and wp["lane_id"] == target["lane_id"]
                and wp["width_m"] >= 2.8 and _angle(wp["yaw_deg"], target["yaw_deg"]) <= 1.5
                and _angle(wp["pitch_deg"]) <= 2.), default=None)


def _launch_distance(points):
    # Extended index 9 plus start_m is the physical launch. Base point 9
    # (extended index 24) is the target. Include the split at indices 14/15.
    required = STRATA["S2"]["ego_speed_mps"] * PREHISTORY_S
    return math.fsum(math.dist(points[i], points[i+1]) for i in range(9, 24)) - (15*5. - required)


def _lane_changes(waypoints):
    # OpenDRIVE lane numbering is local to a road. At a road change the
    # successor must match the new road AND lane, including across lane zero.
    return any(a and b and a["road_id"] == b["road_id"] and a["lane_id"] != b["lane_id"]
               for a, b in zip(waypoints, waypoints[1:]))


def _sample_metrics(row, samples):
    route, rotations, roads = (dev2._all(row, k) for k in ("route", "rotations", "road_ids"))
    waypoints = [s["waypoint"] for s in samples]
    failures = set()
    if any(wp is None for wp in waypoints):
        failures.add("missing_waypoint")
    if _lane_changes(waypoints):
        failures.add("driving_lane")
    widths, errors, drifts, longitudinal, yaws, pitches, successors = [], [], [], [], [], [], []
    for i, wp in enumerate(waypoints):
        if wp is None:
            continue
        if not wp["driving"] or not wp["lane_id"] or wp["road_id"] != roads[i]:
            failures.add("driving_lane")
        widths.append(wp["width_m"])
        errors.append(math.dist(wp["xyz"], route[i]))
        pitches.append(_angle(wp["pitch_deg"]))
        yaws.append(_angle(wp["yaw_deg"], rotations[i][1]))
        if waypoints[0] is not None:
            along, lateral = _local(waypoints[0], wp["xyz"])
            drifts.append(abs(lateral))
            longitudinal.append(abs(along - i*5.))
            yaws.append(_angle(wp["yaw_deg"], waypoints[0]["yaw_deg"]))
        if i < 40:
            target = waypoints[i+1]
            error = _successor_error(samples[i]["next"], target)
            if error is None:
                failures.add("connectedness")
            else:
                successors.append(error)
            if target is not None:
                dx, dy = _local(wp, target["xyz"])
                yaws.extend((_angle(wp["yaw_deg"], target["yaw_deg"]), abs(math.degrees(math.atan2(dy, dx)))))
    projected = [wp["xyz"] for wp in waypoints] if len(widths) == 41 else None
    metrics = dict(waypoints=len(widths), matched_successors=len(successors), extension_points=15,
                   min_lane_width_m=min(widths, default=None), max_projection_residual_m=max(errors, default=None),
                   max_lateral_drift_m=max(drifts, default=None), max_station_error_m=max(longitudinal, default=None),
                   max_yaw_error_deg=max(yaws, default=None), max_pitch_deg=max(pitches, default=None),
                   max_next_residual_m=max(successors, default=None),
                   manifest_launch_distance_m=_launch_distance(route),
                   launch_distance_m=_launch_distance(projected) if projected else None)
    metrics.update(_adjacent_metrics(row, samples, failures))
    return metrics, failures


def _adjacent_metrics(row, samples, failures):
    offsets, widths, errors, z_errors, successors, yaws, pitches = [], [], [], [], [], [], []
    direction = None
    for i in range(28, 33):
        wp = samples[i]["waypoint"]
        adj = samples[i]["adjacent"]
        if wp is None or adj is None:
            failures.add("missing_adjacent")
            continue
        # OpenDRIVE lane zero is the centre line. Only -1 and +1 are
        # neighbours across it, with opposite directions of travel.
        lane, other = wp["lane_id"], adj["lane_id"]
        step = -1 if lane * other < 0 else 1
        neighbours = {lane, other} == {-1, 1} if step < 0 else abs(lane-other) == 1
        if (not adj["driving"] or not other or adj["road_id"] != wp["road_id"]
                or not neighbours or direction not in (None, step)):
            failures.add("adjacent_lane")
        direction = step
        yaws.append(_angle(adj["yaw_deg"], wp["yaw_deg"] + (180. if step < 0 else 0.)))
        pitches.append(_angle(adj["pitch_deg"]))
        along, across = _local(wp, adj["xyz"])
        offsets.append(row["sign"] * across)
        widths.append(adj["width_m"])
        errors.append(abs(along))
        z_errors.append(abs(adj["xyz"][2] - wp["xyz"][2]))
        if i in (30, 31):
            errors.append(abs(across - row["adjacent_m" if i == 30 else "emergence_m"]))
        if 28 <= i + step <= 32:
            error = _successor_error(samples[i]["adjacent_next"], samples[i+step]["adjacent"])
            if error is not None:
                successors.append(error)
        elif samples[i]["adjacent_next"]:
            raise ValueError("unexpected adjacent successor at end of footprint")

    if _lane_changes([s["adjacent"] for s in samples]):
        failures.add("adjacent_lane")
    if len(successors) != 4:
        failures.add("adjacent_connectedness")
    return dict(adjacent_waypoints=len(offsets), matched_adjacent_successors=len(successors),
                min_adjacent_width_m=min(widths, default=None), max_adjacent_error_m=max(errors, default=None),
                max_adjacent_z_error_m=max(z_errors, default=None),
                min_adjacent_offset_m=min(offsets, default=None), max_adjacent_offset_m=max(offsets, default=None),
                max_adjacent_yaw_error_deg=max(yaws, default=None), max_adjacent_pitch_deg=max(pitches, default=None),
                max_adjacent_next_residual_m=max(successors, default=None))


def _replay_lights(root):
    """Evaluate every light directly from the external XML, including non-candidate roads."""
    for road in root.findall("road"):
        for signal in road.findall("signals/signal"):
            if signal.get("type") not in v3._TRAFFIC_LIGHT_TYPES:
                continue
            position = signal.find("positionInertial")
            if position is not None or "x" in signal.attrib:
                x, y = _numbers(signal if position is None else position, "x", "y")
            else:
                s, t = _numbers(signal, "s", "t")
                geometry = max((g for g in road.findall("planView/geometry") if float(g.attrib["s"]) <= s + _TOL),
                               key=lambda g: float(g.attrib["s"]))
                x, y, heading, _, _ = _reference(geometry, s)
                x, y = x - t*math.sin(heading), y + t*math.cos(heading)
            yield v3._xy((x, -y))


_PROJECTION_TOL = .5
_PROJECTION_ERROR = "probe official projection contradicts OpenDRIVE geometry"


def _driving_segments(road):
    """Sample entire driving lanes, including bends, junctions and short lane sections.

    The 5 m discovery mesh filters steep and narrow lanes and stops short of
    fractional road ends. Official projections need the unfiltered geometry.
    """
    length, = _numbers(road, "length")
    plan = sorted(road.iterfind("planView/geometry"), key=lambda g: float(g.attrib["s"]))
    starts = [float(g.attrib["s"]) for g in plan]
    elevations = _profile(road.iterfind("elevationProfile/elevation"))
    offsets = _profile(road.iterfind("lanes/laneOffset"))
    breaks = set(starts) | {r[0] for r in elevations + offsets}
    sections = sorted(road.iterfind("lanes/laneSection"), key=lambda n: float(n.attrib["s"]))
    ends = [float(n.attrib["s"]) for n in sections[1:]] + [length]
    for section, end in zip(sections, ends):
        start, = _numbers(section, "s")
        lanes = _lanes(section)
        stations = {start + i for i in range(math.ceil(end - start))}
        stations.add(end)
        stations.update(s for s in breaks if start < s < end)
        stations.update(start + w[0] for _, widths in lanes.values() for w in widths if start + w[0] < end)
        previous = {}
        for s in sorted(stations):
            index = bisect_right(starts, s + _TOL) - 1
            if index < 0:
                raise ValueError("missing planView at lane station")
            x, y, h, _, _ = _reference(plan[index], s)
            z, _ = _evaluate(elevations, s)
            centres = _lane_centres(lanes, s - start, _evaluate(offsets, s))
            current = {}
            for number, (kind, width, t, _) in centres.items():
                if kind != "driving":
                    continue
                point = (x - t*math.sin(h), -(y + t*math.cos(h)), z, width / 2)
                current[number] = point
                if number in previous and max(previous[number][3], point[3]) > 0:
                    yield number, previous[number], point
            previous = current


class _DrivingRoad:
    """Prune by road bounds, then by short blocks of each driving lane."""

    def __init__(self, road):
        self.neighbours = {int(link.attrib["elementId"]) for link in road.findall("link/*")
                           if link.get("elementType") == "road"}
        lanes = defaultdict(list)
        self.max_half_width = 0.
        for number, a, b in _driving_segments(road):
            lanes[number].append((a, b))
            self.max_half_width = max(self.max_half_width, a[3], b[3])
        if not lanes:
            raise ValueError(_PROJECTION_ERROR)
        self.blocks = defaultdict(list)
        corners = []
        for number, segments in lanes.items():
            for i in range(0, len(segments), 8):
                block = segments[i:i+8]
                bounds = _bounds(p[:2] for pair in block for p in pair)
                self.blocks[number].append((bounds, block))
                left, right, bottom, top = bounds
                corners.extend(((left, bottom), (right, top)))
        self.bounds = _bounds(corners)

    def _nearby(self, point, radius, lane_id=None):
        """Yield the 3D distance and local half-width at each nearby segment's closest point."""
        x, y, z = point
        left, right, bottom, top = self.bounds
        if x < left-radius or x > right+radius or y < bottom-radius or y > top+radius:
            return
        for number, blocks in self.blocks.items():
            if lane_id is not None and number != lane_id:
                continue
            for (x0, x1, y0, y1), block in blocks:
                if x < x0-radius or x > x1+radius or y < y0-radius or y > y1+radius:
                    continue
                for a, b in block:
                    dx, dy, dz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
                    u, v, w = x-a[0], y-a[1], z-a[2]
                    span = dx*dx + dy*dy + dz*dz
                    fraction = min(1., max(0., (u*dx + v*dy + w*dz)/span)) if span else 0.
                    distance = math.hypot(u - fraction*dx, v - fraction*dy, w - fraction*dz)
                    yield distance, a[3] + fraction*(b[3]-a[3])

    def on_lane(self, point, lane_id):
        return any(d <= _PROJECTION_TOL for d, _ in self._nearby(point, _PROJECTION_TOL, lane_id))

    def footprint_distance(self, point, projected_m):
        projection_limit = projected_m + 1e-9
        radius = max(self.max_half_width + _PROJECTION_TOL, projection_limit)
        best = None
        for distance, half_width in self._nearby(point, radius):
            if distance + _PROJECTION_TOL < projected_m:
                raise ValueError(_PROJECTION_ERROR)
            # Retain closer or tied candidates even outside the expanded footprint.
            if distance <= half_width + _PROJECTION_TOL or distance <= projection_limit:
                best = distance if best is None else min(best, distance)
        return best


def _official_queries(nodes):
    """Rebuild the probe's ordered XYZ queries and vertex flags from pinned XML."""
    points = [(float(p.attrib["x"]), float(p.attrib["y"]), float(p.get("z", "0"))) for p in nodes]
    if not all(math.isfinite(p[2]) for p in points):
        raise ValueError("non-finite official route elevation")
    yield points[0], True
    for a, b in zip(points, points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        steps = max(1, math.ceil(math.sqrt(dx*dx + dy*dy)))
        for i in range(1, steps):
            yield tuple(u + (v-u)*i/steps for u, v in zip(a, b)), False
        yield b, True


class _OfficialRoads(NamedTuple):
    ids: set
    vertices: set
    infill: set
    distances: dict


def _projection_distance(obs, point, vertex, driving):
    if (not isinstance(obs, dict) or set(obs) != {"road_id", "lane_id", "xyz", "dist_m", "is_vertex"}
            or obs["is_vertex"] is not vertex):
        raise ValueError("invalid official waypoint projection")
    if obs["road_id"] is None and obs["lane_id"] is None and obs["xyz"] is None and obs["dist_m"] is None:
        return None  # A recorded get_waypoint miss fails the whole town.
    if (type(obs["road_id"]) is not int or type(obs["lane_id"]) is not int
            or not v3._finite(obs["dist_m"]) or obs["dist_m"] < 0.
            or not isinstance(obs["xyz"], list) or len(obs["xyz"]) != 3
            or not all(map(v3._finite, obs["xyz"]))):
        raise ValueError("invalid official waypoint projection")
    distance = math.dist(point, obs["xyz"])
    if (abs(distance - obs["dist_m"]) > 1e-3
            or not driving(obs["road_id"]).on_lane(obs["xyz"], obs["lane_id"])):
        raise ValueError(_PROJECTION_ERROR)
    return distance


def _official_roads(town, xml, projections, root, candidate_ids, *, geometry=None):
    # Junctions can receive official projections even though discovery excludes them.
    roads = {}
    for road in root.iterfind("road"):
        if "id" in road.attrib:
            number = int(road.attrib["id"])
            if number in roads:
                raise ValueError("duplicate OpenDRIVE road ID")
            roads[number] = road
    if geometry is None:
        geometry = {}

    def driving(number):
        if number not in roads:
            raise ValueError(_PROJECTION_ERROR)
        if number not in geometry:
            geometry[number] = _DrivingRoad(roads[number])
        return geometry[number]

    candidates = {number: driving(number) for number in candidate_ids}
    hits = _OfficialRoads(set(), set(), set(), {})

    def record(number, vertex, distance):
        hits.ids.add(number)
        (hits.vertices if vertex else hits.infill).add(number)
        hits.distances[number] = min(distance, hits.distances.get(number, math.inf))

    routes = [r for doc in xml for r in ET.fromstring(doc) if _town(r.attrib["town"]) == town]
    if not isinstance(projections, list) or len(projections) != len(routes):
        raise ValueError("missing official route projections")
    for route, observations in zip(routes, projections):
        nodes = route.findall("waypoints/position") or route.findall("waypoint")
        for node in [route] + nodes:
            for key in ("road_id", "roadId"):
                if key in node.attrib:
                    number = int(node.attrib[key])
                    hits.ids.add(number)
                    if node is not route:
                        hits.vertices.add(number)
        if not isinstance(observations, list):
            raise ValueError("missing official waypoint projections")
        for (point, vertex), obs in zip(_official_queries(nodes), observations, strict=True):
            projected = _projection_distance(obs, point, vertex, driving)
            if projected is None:
                hits.ids.add(None)
                projected = 0.
            else:
                record(obs["road_id"], vertex, projected)
            # The probe may have picked a different road at a junction. Check
            # every candidate independently, including when projection failed.
            for number, road in candidates.items():
                distance = road.footprint_distance(point, projected)
                if distance is not None:
                    record(number, vertex, distance)
    return hits


def _dense_waypoints(samples, links):
    for sample, interval in zip(samples[:-1], links, strict=True):
        yield sample["waypoint"]
        yield from interval
    yield samples[-1]["waypoint"]


def _link_failures(row, samples, links, geometry):
    """Check the 1 m substeps independently of the 5 m successor observations."""
    failures = set()
    points = list(_dense_waypoints(samples, links))
    if len(points) != 201 or not all(points):
        return {"missing_link"}
    if ([[wp["road_id"] for wp in link] for link in links] != row["link_road_ids"]
            or sorted({wp["road_id"] for wp in points}) != row["family_road_ids"]):
        failures.add("linked_road_ids")
    if _lane_changes(points):
        failures.add("linked_lane")
    for i, wp in enumerate(points):
        along, lateral = _local(points[0], wp["xyz"])
        if (not wp["driving"] or not wp["lane_id"] or wp["width_m"] < 2.8
                or abs(along - i) > .5 or abs(lateral) > .45 or _angle(wp["pitch_deg"]) > 2.
                or _angle(wp["yaw_deg"], points[0]["yaw_deg"]) > 1.5):
            failures.add("linked_geometry")
        if i and abs(math.dist(points[i-1]["xyz"], wp["xyz"]) - 1.) > .45:
            failures.add("linked_connectedness")
        if geometry is not None:
            number, previous = wp["road_id"], points[i-1]["road_id"]
            if number not in geometry or not geometry[number].on_lane(wp["xyz"], wp["lane_id"]):
                failures.add("linked_opendrive_lane")
            elif i and previous != number and previous in geometry:
                # A direct road link (including a junction connector's back
                # link) is needed even when two centre lines happen to meet.
                if previous not in geometry[number].neighbours and number not in geometry[previous].neighbours:
                    failures.add("linked_opendrive_continuity")
    return failures


def _polylines(row, samples, links=None):
    """Both the locked coordinates and a complete independent projection must clear."""
    route, rotations = (dev2._all(row, k) for k in ("route", "rotations"))
    paths = [(tuple(map(v3._xy, route)), tuple(r[1] for r in rotations))]
    points = [s["waypoint"] for s in samples]
    if all(points):
        measured = (tuple(v3._xy(w["xyz"]) for w in points), tuple(w["yaw_deg"] for w in points))
        if measured != paths[0]:
            paths.append(measured)
        if links is not None and all(links):
            dense = list(_dense_waypoints(samples, links))
            paths.append((tuple(v3._xy(w["xyz"]) for w in dense), tuple(w["yaw_deg"] for w in dense)))
    return paths


def _continuous_minimum(paths, others):
    """Exact segment pairs. Prune only when box separation cannot improve the minimum."""
    best = math.inf
    candidates = [(_bounds(other), other) for other in others]
    for points in paths:
        left, right, bottom, top = _bounds(points)
        for (x0, x1, y0, y1), other in candidates:
            if max(x0-right, left-x1, y0-top, bottom-y1) >= best:
                continue
            for a, b in _segments(points):
                for c, d in _segments(other):
                    best = min(best, _distance(a, b, c, d))
    return best if candidates else None


def _official_edges(paths):
    for points, yaws in paths:
        yield points
        for edge in (-6., 6.):
            yield tuple((x-edge*math.sin(math.radians(yaw)), y+edge*math.cos(math.radians(yaw)))
                        for (x, y), yaw in zip(points, yaws))


# A positive margin is safe. Missing observations always fail. A town can
# legitimately have no historical corridors or no routes in either official XML.
_MINIMUMS = dict(min_lane_width_m=2.8, min_adjacent_width_m=2.8, min_adjacent_offset_m=2.9,
                 manifest_launch_distance_m=56., launch_distance_m=56., traffic_light_clearance_m=40.,
                 excluded_clearance_m=150., peer_clearance_m=150., official_clearance_m=150.)
_MAXIMUMS = dict(max_projection_residual_m=.45, max_lateral_drift_m=.45, max_station_error_m=.5,
                 max_yaw_error_deg=1.5, max_pitch_deg=2., max_next_residual_m=.45, max_adjacent_offset_m=4.5,
                 max_adjacent_yaw_error_deg=1.5, max_adjacent_pitch_deg=2.,
                 max_adjacent_error_m=.45, max_adjacent_z_error_m=.75, max_adjacent_next_residual_m=.45)


def _observed_roads(row, samples, links=None):
    return (set(v3._road_ids(row))
            | {s["waypoint"]["road_id"] for s in samples if s["waypoint"] is not None}
            | {wp["road_id"] for link in links or () for wp in link})


def _corridor_report(row, samples, paths, historical, official, official_roads, lights, peer_roads,
                     *, links=None, geometry=None):
    town, uid = row["town"], row["corridor_uid"]
    metrics, failures = _sample_metrics(row, samples)
    if None in official_roads.ids:
        failures.add("missing_official_road")
    roads = _observed_roads(row, samples, links)
    if links is not None:
        failures.update(_link_failures(row, samples, links, geometry))
    shared = dict(excluded=sorted(roads & {road for p in historical for road in p.roads}),
                  peers=sorted(roads & peer_roads), official=sorted(roads & official_roads.ids))
    if any(shared.values()):
        failures.add("shared_road_ids")
    centrelines = [points for points, _ in paths[uid]]
    metrics.update(
        traffic_light_clearance_m=min((_point_distance(light, a, b) for points in centrelines
                                        for a, b in _segments(points) for light in lights), default=None),
        excluded_clearance_m=_continuous_minimum(centrelines, (p.points for p in historical)),
        peer_clearance_m=_continuous_minimum(centrelines, (points for other, pair in paths.items()
                                                          if other != uid for points, _ in pair)),
        official_clearance_m=_continuous_minimum(_official_edges(paths[uid]), official))
    margins = {}
    for limits, sign in ((_MINIMUMS, 1), (_MAXIMUMS, -1)):
        for key, limit in limits.items():
            value = metrics[key]
            margins[key] = None if value is None else sign * (value - limit)
            if value is None and ((key == "excluded_clearance_m" and not historical)
                                  or (key == "official_clearance_m" and not official)):
                continue
            if value is None or margins[key] < 0.:
                failures.add(key)
    report = dict(town=town, corridor_uid=uid, family_uid=row["family_uid"], stratum=row["criticality_stratum"],
                  metrics=metrics, margins=margins, shared_road_ids=shared, traffic_lights_checked=len(lights),
                  official_shared_vertex_road_ids=sorted(roads & official_roads.vertices),
                  official_shared_infill_road_ids=sorted(roads & official_roads.infill),
                  official_min_projection_distance_m_by_road={
                      str(r): official_roads.distances.get(r) for r in shared["official"]},
                  official_routes_checked=len(official), excluded_checked=len(historical), peers_checked=len(paths)-1,
                  failures=sorted(failures), passed=not failures)
    if links is not None:
        report.update(traversed_road_ids=sorted(roads), connector_samples_checked=sum(map(len, links)))
    report["sha256"] = make_packet_digest(report)
    return report


def _linked_candidate(observation, archive):
    """Derive the complete corridor from raw measurements, never a caller's road inventory."""
    if (set(observation) != {"samples", "links", "sign"} or type(observation["sign"]) is not int
            or observation["sign"] not in (-1, 1)):
        raise ValueError("invalid raw Town13 corridor")
    links = observation["links"]
    identity = dict(town="Town13", corridor_uid=None)
    samples = _probe_samples(dict(identity, link_road_ids=True),
                             dict(identity, samples=observation["samples"], links=links))
    points = [s["waypoint"] for s in samples]
    if not all(points) or not all(links) or not all(s["adjacent"] for s in samples[28:33]):
        return None
    offsets = [_local(points[i], samples[i]["adjacent"]["xyz"])[1] for i in (30, 31)]
    arrays = dict(route=[wp["xyz"] for wp in points],
                  rotations=[[wp["pitch_deg"], wp["yaw_deg"], 0.] for wp in points],
                  lane_widths=[wp["width_m"] for wp in points], road_ids=[wp["road_id"] for wp in points])
    base = dict(town="Town13", sign=observation["sign"], adjacent_m=offsets[0], emergence_m=offsets[1],
                upstream_extension={k: v[:15] for k, v in arrays.items()},
                **{k: v[15:] for k, v in arrays.items()})
    # Reuse the archive's authenticated route count and XML identity. Distances
    # and official road IDs are checked on the new geometry in _select_replacement.
    reference = next(r for r in archive["corridors"] if r["town"] == "Town13")
    base["firewall"] = dict(reference["firewall"], geometry_sha256=make_packet_digest(base))
    try:
        row = v3._candidate(base, None, archive["firewall_policy"]["allowed_unlisted_towns"])
    except ValueError:
        return None
    roads = sorted({wp["road_id"] for wp in _dense_waypoints(samples, links)})
    return dict(row, partition="selection_v4", criticality_stratum="S1",
                link_road_ids=[[wp["road_id"] for wp in interval] for interval in links],
                family_road_ids=roads, family_uid="family-" + make_packet_digest(["Town13", roads]))


def _town13_windows(document, archive):
    """Read either raw observations or the producer's lossless interned tables."""
    fields = {"schema", "sha256", "simulator_rollouts_executed", "town", "opendrive_sha256",
              "official_xml_sha256", "official_road_ids", "candidates"}
    if (set(document) not in (fields, fields | {"sample_table", "link_table"})
            or document["schema"] != CANDIDATES_SCHEMA or not _seal_matches(document, document["sha256"])
            or document["town"] != "Town13" or type(document["simulator_rollouts_executed"]) is not int
            or document["simulator_rollouts_executed"] != 0 or not isinstance(document["candidates"], list)
            or document["opendrive_sha256"] != archive["opendrive_sha256_by_town"]["Town13"]
            or document["official_xml_sha256"] != archive["official_xml_sha256"]
            or not isinstance(document["official_road_ids"], list)):
        raise ValueError("invalid sealed Town13 candidate file or external pins")

    def lookup(indices, table):
        if (not isinstance(table, list) or not isinstance(indices, list)
                or any(type(i) is not int or not 0 <= i < len(table) for i in indices)):
            raise ValueError("invalid raw waypoint index")
        return [table[i] for i in indices]

    occupied = {r for group in [archive["corridors"], *archive["exclusion_geometry"].values()]
                for row in group if row["town"] == "Town13" for r in v3._road_ids(row)}
    for obs in document["candidates"]:
        if "sample_table" in document:
            obs = dict(obs, samples=lookup(obs["samples"], document["sample_table"]),
                       links=lookup(obs["links"], document["link_table"]))
        # The raw file can contain many thousands of overlapping windows.
        # Reject known road conflicts before building any waypoint geometry.
        if any(s["waypoint"] and s["waypoint"]["road_id"] in occupied for s in obs["samples"]):
            continue
        row = _linked_candidate(obs, archive)
        if row is not None and not occupied.intersection(row["family_road_ids"]):
            yield row, obs


def _select_replacement(windows, archive, exclusions, maps, xml, projections=None):
    town = "Town13"
    historical = [p for p in exclusions.paths if p.town == town]
    peers = [r for r in archive["corridors"] if r["town"] == town]
    peer_roads = {n for row in peers for n in v3._road_ids(row)}
    paths = {row["corridor_uid"]: [(tuple(map(v3._xy, dev2._all(row, "route"))), ())]
             for row in peers}
    lights = archive["traffic_light_landmarks"][town]
    firewall = OfficialFirewall(map(BytesIO, xml)) if xml else None
    routes = firewall.routes.get(town, ()) if firewall else ()
    blocked = historical + [v3._path(r) for r in peers]

    def plausible_windows():
        # Prune obvious conflicts before indexing thousands of overlapping
        # windows. Admission still requires the complete continuous replay.
        for row, obs in windows:
            path = v3._path(row)
            if (not v3._clear(path, blocked, _MINIMUMS["excluded_clearance_m"])
                    or _light_distance(path, lights) < _MINIMUMS["traffic_light_clearance_m"]):
                continue
            if routes:
                try:
                    firewall.assert_dev_segment_allowed(town, path.points)
                except ValueError as exc:
                    if not str(exc).startswith("FIREWALL_VIOLATION:"):
                        raise
                    continue
            yield row, obs

    ranked = sorted(plausible_windows(), key=lambda pair: (_rank(pair[0]), make_packet_digest(pair[1])))
    hits, geometry = _OfficialRoads(set(), set(), set(), {}), None
    if maps is not None:
        root = _parse(maps[town])
        ids = {n for row, _ in ranked for n in row["family_road_ids"]}
        geometry = {}
        # Raw projections are mandatory at build and again from a fresh,
        # independently sealed probe at cross-validation. During manifest-only
        # replay, recheck the selected road geometry wherever XML is supplied.
        if projections is not None:
            hits = _official_roads(town, xml, projections, root, ids, geometry=geometry)
            if None in hits.ids:
                raise ValueError("missing official Town13 projection")
        else:
            geometry = {int(r.attrib["id"]): _DrivingRoad(r) for r in root.iterfind("road")
                        if int(r.attrib["id"]) in ids}
        root.clear()
    for row, obs in ranked:
        uid = row["corridor_uid"]
        if uid in paths or hits.ids.intersection(row["family_road_ids"]):
            continue
        samples, links = obs["samples"], obs["links"]
        combined = {**paths, uid: _polylines(row, samples, links)}
        report = _corridor_report(row, samples, combined, historical, routes, hits, lights, peer_roads,
                                  links=links, geometry=geometry)
        if report["passed"]:
            return dict(row, traffic_light_clearance_m=report["metrics"]["traffic_light_clearance_m"]), obs
    return None


def _crossval_reports(manifest, probe, maps, xml):
    required = {"schema", "sha256", "manifest_sha256", "simulator_rollouts_executed",
                "opendrive_sha256_by_town", "official_xml_sha256", "official_road_ids", "corridors"}
    if (set(probe) != required or probe["schema"] != PROBE_SCHEMA or not _seal_matches(probe, probe["sha256"])
            or type(probe["simulator_rollouts_executed"]) is not int or probe["simulator_rollouts_executed"] != 0
            or probe["manifest_sha256"] != manifest["sha256"]
            or any(probe[k] != manifest[k] for k in ("opendrive_sha256_by_town", "official_xml_sha256"))
            or set(probe["official_road_ids"]) != set(STAGE_1B_FAMILIES)
            or not isinstance(probe["corridors"], list)):
        raise ValueError("incomplete, unsealed or mismatched offline map probe")
    # The map process serializes by town. This is not the slot order after
    # replacing Town11 #04 with a Town13 corridor.
    order = [r["corridor_uid"] for r in manifest["corridors"]]
    observed = {obs["corridor_uid"]: obs for obs in probe["corridors"]}
    if (len(order) != len(set(order)) or len(observed) != len(probe["corridors"])
            or set(order) != set(observed)):
        raise ValueError("expected unique, identical manifest and probe corridor UIDs")
    official = OfficialFirewall(map(BytesIO, xml)).routes
    excluded = [v3._path(r) for group in manifest["exclusion_geometry"].values() for r in group]
    reports = {}
    for town in STAGE_1B_FAMILIES:
        root = _parse(maps[town])
        lights = list(_replay_lights(root))
        routes = official.get(town, ())
        candidate_ids = {n for row in manifest["corridors"] if row["town"] == town for n in v3._road_ids(row)}
        geometry = {}
        road_ids = _official_roads(town, xml, probe["official_road_ids"][town], root, candidate_ids,
                                   geometry=geometry)
        root.clear()
        historical = [p for p in excluded if p.town == town]
        pairs = []
        for row in manifest["corridors"]:
            if row["town"] == town:
                obs = observed[row["corridor_uid"]]
                pairs.append((row, _probe_samples(row, obs), obs.get("links")))
        paths = {r["corridor_uid"]: _polylines(r, samples, links) for r, samples, links in pairs}
        for row, samples, links in pairs:
            peers = {road for peer, obs, steps in pairs if peer is not row
                     for road in _observed_roads(peer, obs, steps)}
            reports[row["corridor_uid"]] = _corridor_report(
                row, samples, paths, historical, routes, road_ids, lights, peers, links=links, geometry=geometry)
    return [reports[uid] for uid in order]


def cross_validate_selection_v4_corridors(manifest, map_probe_fn, *, official_xmls, xodr_by_town,
                                           census, expected_census_sha256):
    """Replay the pinned design and verify a sealed raw probe returned by map_probe_fn(manifest).

    Malformed/incomplete evidence raises ValueError. Observed geometry failures
    yield a sealed negative receipt. Only a passing receipt may be bound at lock.
    """
    try:
        maps, xml, pins = _stage_1b_inputs(census, expected_census_sha256, xodr_by_town, official_xmls)
        _replay_stage_1b(manifest, census, maps, xml, pins)
        probe = map_probe_fn(decode_msg(encode_msg(manifest)))
        reports = _crossval_reports(manifest, probe, maps, xml)
        proof = manifest["exclusion_proof"]
        receipt = dict(schema=CROSSVAL_SCHEMA, simulator_rollouts_executed=0, stage_mode=manifest["stage_mode"],
                       manifest_sha256=manifest["sha256"], census_sha256=expected_census_sha256,
                       carla_map_probe_sha256=probe["sha256"], excluded_manifest_digests=pins,
                       opendrive_sha256_by_town=manifest["opendrive_sha256_by_town"],
                       official_xml_sha256=manifest["official_xml_sha256"],
                       total_unique_excluded_corridor_uids=proof["total_unique_excluded_corridor_uids"],
                       borrowed_cert_reserves=proof["borrowed_cert_reserves"],
                       minimums=_MINIMUMS, maximums=_MAXIMUMS, corridors=reports)
        passed = all(r["passed"] for r in reports)
        if len(reports) == 15:
            receipt["all_15_passed"] = passed
        if CROSSVAL_SCHEMA.endswith("/2"):
            receipt["all_passed"] = passed
        receipt["sha256"] = make_packet_digest(receipt)
        return decode_msg(encode_msg(receipt))
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("invalid Stage 1B cross-validation data") from exc


def geometry_inventory_v4(manifest):
    """Project the verified selection design into the observations required per corridor."""
    corridors = manifest["corridors"]
    towns = Counter(row["town"] for row in corridors)
    excluded = Counter(row["town"] for group in manifest["exclusion_geometry"].values() for row in group)
    allowed = manifest["firewall_policy"]["allowed_unlisted_towns"]
    inventory = {}
    for row in corridors:
        town, firewall = row["town"], row["firewall"]
        # Selection-v3's firewall replays official_routes_checked against the XML
        # when supplied. Preserve that independent count for manifest-free gates.
        official = firewall.get("official_routes_checked", firewall.get("official_route_count"))
        lights = len(manifest["traffic_light_landmarks"][town])
        if (type(official) is not int or official < 0 or not official and town not in allowed
                or firewall.get("official_route_count", official) != official or not lights):
            raise ValueError("invalid geometry inventory for " + town)
        inventory[row["corridor_uid"]] = dict(
            town=town, family_uid=row["family_uid"], stratum=row["criticality_stratum"],
            peers_checked=towns[town] - 1, excluded_checked=excluded[town],
            traffic_lights_checked=lights, official_routes_checked=official)
        if "link_road_ids" in row:
            inventory[row["corridor_uid"]].update(
                traversed_road_ids=row["family_road_ids"], connector_samples_checked=160)
    return inventory


def _check_geometry_corridor_v4(row, minimums, maximums):
    """Replay the passing conditions of _corridor_report."""
    metrics, margins = row.get("metrics"), row.get("margins")
    if (not isinstance(metrics, dict) or not isinstance(margins, dict)
            or row.get("failures") != [] or row.get("passed") is not True
            or row.get("shared_road_ids") != dict(excluded=[], official=[], peers=[])
            or row.get("official_shared_vertex_road_ids") != []
            or row.get("official_shared_infill_road_ids") != []
            or row.get("official_min_projection_distance_m_by_road") != {}):
        raise ValueError("incomplete or failed geometry corridor")
    counts = dict(waypoints=41, matched_successors=40, extension_points=15,
                  adjacent_waypoints=5, matched_adjacent_successors=4)
    checks = ("excluded_checked", "official_routes_checked", "peers_checked", "traffic_lights_checked")
    if (any(type(metrics.get(k)) is not int or metrics[k] != n for k, n in counts.items())
            or any(type(row.get(k)) is not int or row[k] < 0 for k in checks)
            or not row["traffic_lights_checked"] or not row["peers_checked"]):
        raise ValueError("incomplete geometry observations")
    # Only these clearances may be absent, in towns with no corresponding routes.
    optional = {"excluded_clearance_m": "excluded_checked", "official_clearance_m": "official_routes_checked"}
    for limits, sign in ((minimums, 1), (maximums, -1)):
        for key, limit in limits.items():
            if key not in metrics or key not in margins:
                raise ValueError("missing geometry metric or margin")
            value, margin = metrics[key], margins[key]
            if key in optional and row[optional[key]] == 0:
                if value is not None or margin is not None:
                    raise ValueError("geometry clearance without corresponding routes")
                continue
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0
                    or margin != sign * (value - limit)):
                raise ValueError("invalid geometry metric or margin: " + key)


def verify_canonical_geometry_receipt_v4(receipt):
    """Verify canonical seals and producer thresholds, retaining failed reports for diagnostics."""
    if not isinstance(receipt, dict) or receipt.get("schema") != CROSSVAL_SCHEMA:
        raise ValueError("invalid Stage 1B geometry replay schema")
    if receipt.get("sha256") != canonical_digest({k: v for k, v in receipt.items() if k != "sha256"}):
        raise ValueError("invalid geometry replay seal")
    rows, minimums, maximums = receipt.get("corridors"), receipt.get("minimums"), receipt.get("maximums")
    z = "max_adjacent_z_error_m"
    mode = receipt.get("stage_mode")
    if (mode not in STAGE_1B_ROSTERS or type(receipt.get("simulator_rollouts_executed")) is not int
            or receipt["simulator_rollouts_executed"] != 0 or not isinstance(rows, list)
            or len(rows) != sum(STAGE_1B_ROSTERS[mode].values())
            or minimums != _MINIMUMS or not isinstance(maximums, dict)
            or type(maximums.get(z)) not in (int, float) or not 0 <= maximums[z] <= .75
            or maximums != dict(_MAXIMUMS, max_adjacent_z_error_m=maximums[z])):
        raise ValueError("invalid Stage 1B geometry replay or thresholds")
    for row in rows:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(k), str) and row[k] for k in ("corridor_uid", "family_uid"))
                or row.get("sha256") != canonical_digest({k: v for k, v in row.items() if k != "sha256"})):
            raise ValueError("invalid geometry corridor seal or identity")
        if row.get("passed") is False:
            if not isinstance(row.get("failures"), list) or not row["failures"]:
                raise ValueError("missing geometry corridor failure evidence")
        else:
            try:
                _check_geometry_corridor_v4(row, minimums, maximums)
            except OverflowError as exc:
                raise ValueError("out-of-range geometry metric") from exc
    if (len({r["corridor_uid"] for r in rows}) != len(rows)
            or len({r["family_uid"] for r in rows}) != len(rows)):
        raise ValueError("duplicate geometry corridor or family")
    if mode in _REMOVED:
        if (Counter(r.get("town") for r in rows) != STAGE_1B_ROSTERS[mode]
                or Counter(r.get("stratum") for r in rows) != dict.fromkeys(STRATA, len(rows)//3)):
            raise ValueError("invalid revised geometry roster")
        if mode == _MIXED and rows[4]["passed"]:
            roads = rows[4].get("traversed_road_ids")
            if (rows[4].get("connector_samples_checked") != 160 or not isinstance(roads, list)
                    or not roads or any(type(r) is not int for r in roads) or roads != sorted(set(roads))):
                raise ValueError("incomplete linked geometry report")
    passed = all(row["passed"] for row in rows)
    if ((len(rows) == 15 and receipt.get("all_15_passed") is not passed)
            or (len(rows) == 12 and "all_15_passed" in receipt)
            or ((mode in _REMOVED or "all_passed" in receipt) and receipt.get("all_passed") is not passed)):
        raise ValueError("inconsistent geometry replay outcome")
