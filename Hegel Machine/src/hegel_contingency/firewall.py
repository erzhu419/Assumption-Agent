"""Official route geometry is read only to exclude it from DEV encounters."""
import math
import os
from pathlib import Path
import re
from types import MappingProxyType
from urllib.parse import unquote
import xml.etree.ElementTree as ET


_FORBIDDEN = ("bench2drive220", "bench2drive_0.0.4_val", "halos_eval_only", "halos-366")


def assert_no_forbidden_eval_path(path):
    """Check both the supplied name and the destination of a possible symlink."""
    path = Path(path)
    for name in (path, path.resolve()):
        decoded = unquote(str(name)).casefold()
        if any(marker in decoded for marker in _FORBIDDEN):
            raise ValueError("FIREWALL_VIOLATION: evaluation-only DEV input %s" % path)


def _town(name):
    # CARLA map names can be Unreal asset paths, e.g. /Game/Carla/Maps/Town01_Opt.
    if not isinstance(name, str):
        raise ValueError("missing CARLA town")
    leaf = name.strip().replace("\\", "/").split("/")[-1].partition(".")[0]
    leaf = re.sub(r"(?:_opt)+$", "", leaf, flags=re.I)
    if not leaf:
        raise ValueError("empty CARLA town")
    match = re.fullmatch(r"town(\d+)(hd)?", leaf, flags=re.I)
    if match:
        return "Town%02d%s" % (int(match[1]), "HD" if match[2] else "")
    return leaf.casefold()


def _point(x, y):
    x, y = float(x), float(y)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("nonfinite route coordinate")
    return x, y


def parse_official_route_xml(xml_path):
    """Return an immutable town -> routes -> ordered (x, y) points mapping.

    Keep separate routes separate even if their IDs coincide in two XML files.
    Classic leaderboard XML uses direct waypoint children instead of positions.
    """
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise ValueError("invalid official route XML") from exc
    towns = {}
    if root.tag != "routes" or not len(root):
        raise ValueError("expected a nonempty official routes document")
    for route in root:
        if route.tag != "route":
            raise ValueError("unexpected child of routes")
        town = _town(route.get("town"))
        containers = route.findall("waypoints")
        nodes = route.findall("waypoint")
        if containers:
            if len(containers) != 1 or nodes or any(p.tag != "position" for p in containers[0]):
                raise ValueError("ambiguous official waypoint encoding")
            nodes = list(containers[0])
        if not nodes or any("x" not in p.attrib or "y" not in p.attrib for p in nodes):
            raise ValueError("missing official waypoints or coordinates")
        points = tuple(_point(p.get("x"), p.get("y")) for p in nodes)
        towns.setdefault(town, []).append(points)
    return MappingProxyType({k: tuple(v) for k, v in towns.items()})


def _segments(points):
    # A singleton is a valid zero-length segment.
    return zip(points, points[1:] or points)


def _point_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    x, y = p[0] - a[0], p[1] - a[1]
    dot = x * dx + y * dy
    if dot <= 0:
        return math.hypot(x, y)
    if dot >= dx * dx + dy * dy:
        return math.hypot(p[0] - b[0], p[1] - b[1])
    return abs(x * dy - y * dx) / math.hypot(dx, dy)


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _distance(a, b, c, d):
    # An interior crossing can be missed even when all four endpoints are far
    # away. Otherwise a closest pair always includes at least one endpoint.
    if (_cross(a, b, c) * _cross(a, b, d) < 0
            and _cross(c, d, a) * _cross(c, d, b) < 0):
        return 0.
    return min(_point_distance(a, c, d), _point_distance(b, c, d),
               _point_distance(c, a, b), _point_distance(d, a, b))


class OfficialFirewall:
    assert_no_forbidden_eval_path = staticmethod(assert_no_forbidden_eval_path)

    def __init__(self, official_xml_paths, min_clearance_m=150.):
        if not math.isfinite(min_clearance_m) or min_clearance_m < 0:
            raise ValueError("invalid official route clearance")
        self.min_clearance_m = float(min_clearance_m)
        if isinstance(official_xml_paths, (str, os.PathLike)):
            official_xml_paths = (official_xml_paths,)
        towns = {}
        for path in official_xml_paths:
            for town, routes in parse_official_route_xml(path).items():
                towns.setdefault(town, []).extend(routes)
        if not towns:
            raise ValueError("no official route XML supplied")
        self.routes = MappingProxyType({k: tuple(v) for k, v in towns.items()})

    def assert_dev_segment_allowed(self, town, points_xy):
        """Check the continuous DEV polyline against each official polyline."""
        key = _town(town)
        points = tuple(_point(x, y) for x, y in points_xy)
        if not points:
            raise ValueError("empty DEV segment")
        routes = self.routes.get(key, ())
        if routes:
            minimum = min(_distance(a, b, c, d) for route in routes
                          for c, d in _segments(route) for a, b in _segments(points))
            if not math.isfinite(minimum) or minimum < self.min_clearance_m:
                raise ValueError("FIREWALL_VIOLATION: %s official distance %.9g m, need %.9g m"
                                 % (key, minimum, self.min_clearance_m))
        return dict(town=town, normalized_town=key, min_clearance_m=self.min_clearance_m,
                    official_routes_checked=len(routes), passed=True)
