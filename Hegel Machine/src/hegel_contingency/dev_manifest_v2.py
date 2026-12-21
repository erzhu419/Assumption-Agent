"""Firewalled DEV corridors and their crossed scenarios for the 3.8 evaluator.

The caller supplies the CARLA waypoint search. Only plain data survive discovery.
The 26-point fixture keeps its ego anchor at index 9. Earlier samples, in travel
order, precede route[0] and belong to the same firewall and family checks.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .firewall import (
    OfficialFirewall, assert_no_forbidden_eval_path, assert_official_xml_path, normalize_town,
    parse_official_route_xml,
)
from .ipc_protocol import decode_msg, encode_msg, make_packet_digest


SCHEMA = "dev-roots/2"
TOWNS = ("Town06", "Town15", "Town12", "Town13")
MECHANISMS = ("occ_ped_dart", "adj_cut_in", "lead_hard_brake", "occ_cross_emerg")
PARTITIONS = ("discover", "selection", "unopened_confirmation", "reserve")
_SAMPLES = ("route", "rotations", "lane_widths", "road_ids")


def _extension_points(seconds):
    if (type(seconds) not in (float, int) or not math.isfinite(seconds)
            or (seconds != 0 and seconds < 3.5)):
        raise ValueError("prehistory_s must be zero or at least 3.5 seconds")
    return math.ceil(13. * seconds / 5.)


def _official_bytes(source):
    """Hash and parse the same bytes, including when given an open stream."""
    stream = hasattr(source, "read")
    name = getattr(source, "name", None) if stream else source
    if isinstance(name, (str, bytes, os.PathLike)):
        assert_official_xml_path(name)
    data = source.read() if stream else Path(source).read_bytes()
    if not data or not data.strip():
        raise ValueError("empty official route XML")
    return data.encode("utf-8") if isinstance(data, str) else data


def _route_identity(document):
    """Ignore XML spelling and route order, preserving ordered points within a route."""
    towns = parse_official_route_xml(BytesIO(document))
    normalized = {
        town: sorted(tuple((x or 0., y or 0.) for x, y in route) for route in routes)
        for town, routes in towns.items()
    }
    return make_packet_digest(normalized), sum(map(len, towns.values()))


def _firewall(official_xmls, *, allow_synthetic_xml=False):
    sources = tuple(official_xmls)
    if len(sources) != 2:
        raise ValueError("both official Bench2Drive XMLs required")
    if type(allow_synthetic_xml) is not bool:
        raise ValueError("allow_synthetic_xml must be a boolean")
    documents = tuple(_official_bytes(source) for source in sources)
    if not allow_synthetic_xml and len({sha256(data).digest() for data in documents}) != 2:
        raise ValueError("expected two distinct official XML SHA-256 digests")
    if not allow_synthetic_xml:
        identities, counts = zip(*map(_route_identity, documents))
        if len(set(identities)) != 2:
            raise ValueError("expected two distinct official XML parsed-route digests")
        # One source must cover Bench2Drive220, with a separate multi-route
        # validation set. Count parsed routes, independent of XML file order.
        smaller, larger = sorted(counts)
        if smaller < 2 or larger < 220:
            raise ValueError("implausible official route counts for Bench2Drive220 and validation")
    firewall = OfficialFirewall([BytesIO(data) for data in documents], min_clearance_m=150.)
    return firewall, make_packet_digest(dict(firewall.routes))


def _all(row, key):
    return list(row.get("upstream_extension", {}).get(key, ())) + list(row[key])


def _roads(row):
    roads = _all(row, "road_ids") if "road_ids" in row else []
    if "road_id" in row:
        roads.append(row["road_id"])
    return set(roads).union(row.get("family_road_ids", ()))


def _corridor_uid(row):
    # The physical fixture keeps its name when the history window is extended.
    return "corridor-" + make_packet_digest([normalize_town(row["town"]), row["route"],
                                             row.get("sign")])


def _check_upstream(row, seconds):
    """Even a partial geometry record must support the requested history."""
    distances = []
    if "straight_upstream_m" in row:
        distances.append(row["straight_upstream_m"])
    if "route" in row:
        points = _all(row, "route")
        if not points:
            raise ValueError("empty corridor")
        # The full fixture reserves the last 16 steps for the downstream 80 m.
        anchor = points[-17] if len(row["route"]) >= 26 else points[-1]
        distances.append(math.hypot(anchor[0] - points[0][0], anchor[1] - points[0][1]))
    if not distances:
        raise ValueError("missing upstream approach geometry")
    for distance in distances:
        if (not math.isfinite(distance)
                or distance + (.05 if seconds == 0 else .001) < 45. + 13. * seconds):
            raise ValueError("insufficient straight upstream distance")


def _check_geometry(row, seconds):
    """Normalize an extended polyline or an explicitly split fixture."""
    needed = _extension_points(seconds)
    size = len(row["route"])
    extra = row.get("upstream_extension", {})
    if size < 26 or (size > 26 and extra):
        raise ValueError("invalid corridor or ambiguous extension")
    if size > 26:
        extra = {k: row[k][:-26] for k in _SAMPLES}
    n = len(extra.get("route", ()))
    if n < needed:
        raise ValueError("insufficient upstream extension for prehistory")
    base = dict(town=normalize_town(row["town"]), sign=row["sign"],
                adjacent_m=row["adjacent_m"], emergence_m=row["emergence_m"])
    if (base["town"] not in TOWNS or type(base["sign"]) is not int or base["sign"] not in (-1, 1)
            or any(not 2.9 <= base[k] * base["sign"] <= 4.5 for k in ("adjacent_m", "emergence_m"))):
        raise ValueError("invalid DEV town or adjacent lane")
    for key in _SAMPLES:
        if len(row[key]) != size or len(extra.get(key, ())) != n:
            raise ValueError("inconsistent corridor samples")
        base[key] = list(row[key][-26:])
    base["upstream_extension"] = {k: list(extra.get(k, ())) for k in _SAMPLES}
    route, rotations, widths, roads = (_all(base, k) for k in _SAMPLES)
    if any(type(r) is not int for r in roads):
        raise ValueError("invalid road IDs")
    x0, y0, _ = route[0]
    heading = rotations[0][1]
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    for i, (point, rotation, width) in enumerate(zip(route, rotations, widths)):
        x, y, z = point
        pitch, yaw, roll = rotation
        along = c * (x - x0) + s * (y - y0)
        across = c * (y - y0) - s * (x - x0)
        if (not all(math.isfinite(v) for v in (x, y, z, pitch, yaw, roll, width))
                or width < 2.8 or abs(along - 5. * i) > .5 or abs(across) > .45
                or abs((pitch + 180.) % 360. - 180.) > 2.
                or abs((yaw - heading + 180.) % 360. - 180.) > 1.5):
            raise ValueError("expected straight paved 5 m corridor samples")
    _check_upstream(base, seconds)
    return base


def _checked_corridor(row, seconds, exclusion):
    base = _check_geometry(row, seconds)
    route, rotations = _all(base, "route"), _all(base, "rotations")
    if exclusion is not None:
        firewall, official_digest = exclusion
        check = firewall.assert_dev_segment_allowed
        check(base["town"], [base["route"][9][:2]])
        receipt = check(base["town"], [point[:2] for point in route])
        for edge in (-6., 6.):
            check(base["town"], [
                (x - edge * math.sin(math.radians(yaw)), y + edge * math.cos(math.radians(yaw)))
                for (x, y, _), (_, yaw, _) in zip(route, rotations)])
        receipt.update(official_routes_sha256=official_digest, geometry_sha256=make_packet_digest(base))
        if "firewall" in row and receipt != row["firewall"]:
            raise ValueError("cached corridor firewall receipt changed")
    else:
        receipt = row.get("firewall", {})
        if (receipt.get("passed") is not True or receipt.get("min_clearance_m") != 150.
                or receipt.get("normalized_town") != base["town"]
                or receipt.get("official_routes_checked", 0) <= 0
                or not receipt.get("official_routes_sha256")
                or receipt.get("geometry_sha256") != make_packet_digest(base)):
            raise ValueError("missing or stale firewall receipt")
    base.update(firewall=receipt, corridor_uid=_corridor_uid(base))
    for key in ("pre_inspected_smoke", "reopened_confirmation"):
        if type(row.get(key, False)) is not bool:
            raise ValueError("expected a boolean inspection flag")
        base[key] = row.get(key, False)
    if "family_road_ids" in row:
        base["family_road_ids"] = row["family_road_ids"]
    return base


def _components(rows):
    """Find all transitive overlaps before selecting representatives or splitting."""
    parents = list(range(len(rows)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def connect(i, j):
        parents[root(j)] = root(i)

    roads, cells = {}, defaultdict(dict)
    for i, row in enumerate(rows):
        town = normalize_town(row["town"])
        for road_id in _roads(row):
            connect(i, roads.setdefault((town, road_id), i))
        # A 25 m grid limits comparisons to neighbouring cells. Repeated
        # waypoint samples in sliding windows have identical neighbours.
        for x, y, *_ in _all(row, "route"):
            a, b = math.floor(x / 25.), math.floor(y / 25.)
            cell = cells[town, a, b]
            if (x, y) in cell:
                connect(i, cell[x, y])
                continue
            for u in range(a - 1, a + 2):
                for v in range(b - 1, b + 2):
                    for (px, py), j in cells.get((town, u, v), {}).items():
                        if (x - px) ** 2 + (y - py) ** 2 < 625.:
                            connect(i, j)
            cell[x, y] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    return groups.values()


def _balanced(rows, limit, prefix=()):
    """Fill the least represented available town, with fixed town tie order."""
    pools = {town: [] for town in TOWNS}
    for row in reversed(rows):
        pools[row["town"]].append(row)
    counts = Counter(r["town"] for r in prefix)
    selected = []
    for _ in range(min(limit, len(rows))):
        town = min((t for t in TOWNS if pools[t]), key=lambda t: counts[t])
        selected.append(pools[town].pop())
        counts[town] += 1
    return selected


def deduplicate_corridors(corridors, *, max_corridors=29, pre_inspected_smoke=()):
    """Keep the best-ranked candidate in each same-town connected component."""
    if type(max_corridors) is not int or max_corridors < 1:
        raise ValueError("max_corridors must be a positive integer")
    rows = []
    for row in corridors:
        town = normalize_town(row["town"])
        if town not in TOWNS:
            raise ValueError("unsupported DEV town")
        rows.append(dict(row, town=town, corridor_uid=row.get("corridor_uid") or _corridor_uid(row)))
    chosen, inspected = [], set(pre_inspected_smoke)
    unknown = inspected.copy()
    for group in _components(rows):
        roads = sorted(set().union(*(_roads(r) for r in group)))
        smoke = [r for r in group if r.get("pre_inspected_smoke") or r["corridor_uid"] in inspected]
        best = (smoke or group)[0]
        uid = "family-" + make_packet_digest([best["town"], roads or best["corridor_uid"]])
        unknown.discard(uid)
        unknown.difference_update(r["corridor_uid"] for r in group)
        chosen.append(dict(best, family_uid=uid, family_road_ids=roads,
                           pre_inspected_smoke=bool(smoke) or uid in inspected,
                           reopened_confirmation=any(r.get("reopened_confirmation") for r in group)))
    if unknown:
        raise ValueError("unknown smoke corridor or family")
    pinned = [r for r in chosen if r["pre_inspected_smoke"] or r["reopened_confirmation"]]
    if len(pinned) > max_corridors:
        raise ValueError("max_corridors would discard inspected families")
    others = [r for r in chosen if not r["pre_inspected_smoke"] and not r["reopened_confirmation"]]
    return pinned + _balanced(others, max_corridors - len(pinned), pinned)


def discover_corridors(road_maps, official_xmls, *, candidate_fn, max_corridors=29, prehistory_s=3.5,
                       pre_inspected_smoke=(), allow_synthetic_xml=False):
    """Check best-first candidates and pin families overlapping old DEV12 smoke rows."""
    exclusion = _firewall(official_xmls, allow_synthetic_xml=allow_synthetic_xml)
    extension_points = _extension_points(prehistory_s)
    accepted, seen = [], set()
    for town, road_map in road_maps:
        town = normalize_town(town)
        if town not in TOWNS or town in seen:
            raise ValueError("expected distinct supported DEV towns")
        seen.add(town)
        for row in candidate_fn(road_map, extension_points):
            try:
                accepted.append(_checked_corridor(dict(row, town=town), prehistory_s, exclusion))
            except ValueError as exc:
                if not str(exc).startswith(("FIREWALL_VIOLATION:", "insufficient straight upstream")):
                    raise
    for row in overlapping_smoke_corridors(accepted, pre_inspected_smoke):
        row["pre_inspected_smoke"] = True
    result = deduplicate_corridors(accepted, max_corridors=max_corridors)
    if not result:
        raise ValueError("no eligible firewalled DEV corridors")
    return result


def overlapping_smoke_corridors(corridors, pre_inspected_smoke):
    """Legacy rows identify exposed families without adding geometry to the new pool."""
    legacy = [dict(r, route=r.get("route", ()), legacy_smoke=True) for r in pre_inspected_smoke]
    if legacy:
        if any(not r["route"] and not _roads(r) for r in legacy):
            raise ValueError("missing inspected smoke geometry")
        for group in _components(list(corridors) + legacy):
            if any(r.get("legacy_smoke") for r in group):
                yield from (r for r in group if not r.get("legacy_smoke"))


def partition_corridors(corridors, *, pre_inspected_smoke=(), reopened_confirmation_families=()):
    """Assign whole families once. Reopening never causes a replacement draw."""
    rows = sorted(corridors, key=lambda r: r["corridor_uid"])
    families = {r["family_uid"] for r in rows}
    ids = {r["corridor_uid"] for r in rows}
    if (not rows or len(ids) != len(rows) or len(families) != len(rows)
            or any(r["town"] not in TOWNS for r in rows)):
        raise ValueError("expected distinct DEV corridors and families")
    inspected, reopened = set(pre_inspected_smoke), set(reopened_confirmation_families)
    reopened.update(r["family_uid"] for r in rows if r.get("reopened_confirmation"))
    if inspected.difference(ids, families) or reopened.difference(families):
        raise ValueError("unknown smoke corridor or reopened family")
    pinned, remaining = [], []
    for row in rows:
        pin = (row.get("pre_inspected_smoke", False) or row["corridor_uid"] in inspected
               or row["family_uid"] in inspected)
        (pinned if pin else remaining).append(dict(row, pre_inspected_smoke=pin))
    discover = min(len(rows), max(12, len(pinned)))
    selection = min(4, max(0, len(rows) - discover - 12))
    result = []
    for name, count in zip(PARTITIONS, (discover - len(pinned), selection, 12, len(rows))):
        initial = pinned if name == "discover" else []
        chunk = initial + _balanced(remaining, count, initial)
        taken = {r["family_uid"] for r in chunk}
        remaining = [r for r in remaining if r["family_uid"] not in taken]
        for row in chunk:
            opened = row["family_uid"] in reopened
            result.append(dict(row, partition="discover" if opened else name, reopened_confirmation=opened))
    return result


def build_crossed_scenarios(corridors, *, prehistory_s=3.5):
    """Bind four mechanisms to each compatible corridor, before timing/regime twins."""
    _extension_points(prehistory_s)
    scenarios = []
    for row in corridors:
        _check_upstream(row, prehistory_s)
        for mechanism in MECHANISMS:
            variant = "variant-" + make_packet_digest([row["corridor_uid"], mechanism, prehistory_s])
            scenarios.append(dict(root_id=len(scenarios), town=row["town"], family_uid=row["family_uid"],
                                  corridor_uid=row["corridor_uid"], partition=row["partition"],
                                  mechanism=mechanism, variant_uid=variant, prehistory_s=prehistory_s,
                                  twin_uid="twin-" + make_packet_digest([variant, "timing"])))
    return scenarios


def build_manifest_v2(corridors, *, prehistory_s=3.5, pre_inspected_smoke=(),
                      reopened_confirmation_families=(), official_xmls=None, max_corridors=29,
                      allow_synthetic_xml=False):
    """Seal independently auditable geometry and its dependent crossed design."""
    exclusion = (_firewall(official_xmls, allow_synthetic_xml=allow_synthetic_xml)
                 if official_xmls is not None else None)
    rows = [_checked_corridor(row, prehistory_s, exclusion) for row in corridors]
    if len({r["firewall"]["official_routes_sha256"] for r in rows}) != 1:
        raise ValueError("expected one official firewall for all corridors")
    rows = deduplicate_corridors(rows, max_corridors=max_corridors, pre_inspected_smoke=pre_inspected_smoke)
    rows = partition_corridors(rows, reopened_confirmation_families=reopened_confirmation_families)
    ledger = sorted(r["family_uid"] for r in rows if r["reopened_confirmation"])
    data = dict(schema=SCHEMA, prehistory_s=prehistory_s, corridors=rows,
                reopened_confirmation_families=ledger)
    data["corridor_sha256"] = make_packet_digest(data)
    scenarios = build_crossed_scenarios(rows, prehistory_s=prehistory_s)
    data.update(scenarios=scenarios, scenario_sha256=make_packet_digest(
        dict(corridor_sha256=data["corridor_sha256"], scenarios=scenarios)))
    data["sha256"] = make_packet_digest(data)
    return decode_msg(encode_msg(data))


def _verify(data, official_xmls=None, *, allow_synthetic_xml=False):
    if (data.get("schema") != SCHEMA
            or data.get("sha256") != make_packet_digest({k: v for k, v in data.items() if k != "sha256"})):
        raise ValueError("invalid dev-roots/2 manifest seal")
    try:
        expected = build_manifest_v2(data["corridors"], prehistory_s=data["prehistory_s"],
                                     reopened_confirmation_families=data["reopened_confirmation_families"],
                                     official_xmls=official_xmls, max_corridors=len(data["corridors"]),
                                     allow_synthetic_xml=allow_synthetic_xml)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("invalid corridor manifest") from exc
    if data["sha256"] != expected["sha256"]:
        raise ValueError("invalid corridor or crossed scenario seal")
    return data


def reopen_confirmation_families(manifest, family_uids):
    """Move inspected or revision-used families to discover and keep all root IDs."""
    _verify(manifest)
    ledger = set(manifest["reopened_confirmation_families"])
    eligible = {r["family_uid"] for r in manifest["corridors"] if r["partition"] == "unopened_confirmation"}
    opened = set(family_uids)
    if opened.difference(eligible, ledger):
        raise ValueError("can only reopen confirmation families")
    return build_manifest_v2(manifest["corridors"], prehistory_s=manifest["prehistory_s"],
                             max_corridors=len(manifest["corridors"]),
                             reopened_confirmation_families=ledger.union(opened))


def load_manifest_v2(path, *, official_xmls=None, allow_synthetic_xml=False):
    """Verify both seals. Pass the two XMLs for a live geometry recheck."""
    assert_no_forbidden_eval_path(path)
    return _verify(decode_msg(Path(path).read_text(encoding="utf-8")), official_xmls,
                   allow_synthetic_xml=allow_synthetic_xml)


@contextmanager
def _save_lock(directory):
    # POSIX shards must not both validate against the same obsolete ledger.
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def save_manifest_v2(path, manifest):
    """Atomically publish a sealed design, allowing only ledger advances in place."""
    assert_no_forbidden_eval_path(path)
    path = Path(path)
    _verify(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _save_lock(path.parent):
        if path.exists():
            old = load_manifest_v2(path)
            if old["sha256"] == manifest["sha256"]:
                return
            expected = reopen_confirmation_families(old, manifest["reopened_confirmation_families"])
            if expected["sha256"] != manifest["sha256"]:
                raise ValueError("cannot change a frozen design or roll back reopened confirmation families")
        stream = NamedTemporaryFile(dir=path.parent, delete=False)
        temp = Path(stream.name)
        try:
            with stream:
                stream.write(encode_msg(manifest).encode("utf-8"))
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
