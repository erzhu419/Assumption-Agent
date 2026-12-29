"""Outcome-blind Selection-v4. Only design documents and static map XML enter here.

All stations are in OpenDRIVE reference-line metres. Lanes are sampled once per
road, in travel order, and projected into the same CARLA world frame as v3.
The census reports a maximal greedy packing. Global optimality is unknown.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
import re
from typing import NamedTuple
from urllib.parse import unquote
import xml.etree.ElementTree as ET

from . import dev_manifest_v2 as dev2
from . import selection_v3 as v3
from .dev_criticality_v1 import (
    GEOMETRY_PREHISTORY_S, PREHISTORY_S, STRATA, build_crossed_scenarios_criticality_v1,
)
from .firewall import (
    _point_distance, _segments, assert_no_forbidden_eval_path, assert_official_xml_path, normalize_town,
)
from .ipc_protocol import decode_msg, encode_msg, make_packet_digest
from .selection_v3 import S2_EXTENSION_POINTS, validate_launch_geometry_v3


SCHEMA_V4 = "selection-v4/1"
CENSUS_SCHEMA = "selection-v4-offline-geometry-census/1"
STAGES = {"stage_1a_24": 24, "stage_1b_15": 15}
_FRESH = "fresh_selection_v3"
EXCLUDED_COUNTS = {**v3.EXCLUDED_COUNTS, _FRESH: 24}
_TOWN = re.compile(r"Town[0-9]{2,}(HD)?")
_EVIDENCE = re.compile(r"episode|shard|result|outcome(?![-_ ]?blind)|rollout|forensic")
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


def _official(official_xmls):
    documents = tuple(official_xmls)
    for source in documents:
        name = getattr(source, "name", None) if hasattr(source, "read") else source
        if name is not None:
            check_geometry_path(name, ".xml")
    return v3._firewall(documents)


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
    data["corridor_sha256"] = make_packet_digest(data)
    scenarios = build_crossed_scenarios_criticality_v1(chosen)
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
        if (manifest["schema"] != SCHEMA_V4 or manifest["sha256"] != make_packet_digest(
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
