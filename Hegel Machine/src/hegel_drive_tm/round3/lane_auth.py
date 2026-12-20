"""Route-directed lane authorization, independent of drivable-area checks."""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Optional

import numpy as np
import shapely
from scipy.spatial import cKDTree

from .. import allowlist, verifier
from ..allowlist import _require
from ..road import _pieces

PACK = allowlist.DATA / "disc_train_35_lane_auth_pack.json.gz"
MANIFEST = allowlist.DATA / "disc_train_35_lane_auth_manifest.json"
MANIFEST_SHA256 = "5ac37e751425712b65dceda8d9eb2a8b2402bdf0f4a3a3a7fc6654b22bd13fb7"


def manifest():
    _require(not allowlist.DATA.is_symlink() and not MANIFEST.is_symlink(),
             "redirected lane authorization manifest")
    geometry = allowlist.manifest()
    data = MANIFEST.read_bytes()
    _require(sha256(data).hexdigest() == MANIFEST_SHA256, "lane manifest hash mismatch")
    m = json.loads(data)
    _require(m["schema_version"] == "hegel_tm_lane_auth_v1" and
             m["allowlist_policy"] == "ONLY_35_DISC_TRAIN_PARENT_TRIPS" and
             m["pack_filename"] == PACK.name, "lane manifest schema")
    _require(m["geometry_pack_sha256"] == geometry["pack_sha256"] and
             m["allowed_parent_trips"] == geometry["allowed_parent_trips"],
             "lane authorization outside discovery geometry")
    return m


class _LaneIndex:
    """Retain compact serialized rows so workers can share pages after fork."""

    def __init__(self, raw, m):
        # The pinned compact JSON puts the roots array last. Decode one row
        # at a time to avoid materializing millions of nested coordinate lists.
        header, delim, rows = raw.partition(',"roots":[')
        _require(delim and rows.endswith("]}"), "lane pack layout")
        meta = json.loads(header + "}")
        for field in ("schema_version", "allowlist_policy", "allowed_parent_trips",
                      "geometry_pack_sha256", "n_roots", "excluded_splits"):
            _require(meta[field] == m[field], "lane pack provenance " + field)
        decoder = json.JSONDecoder()
        start = 0
        self.rows = {}
        parents = set()
        while start < len(rows) - 2:
            row, end = decoder.raw_decode(rows, start)
            token, parent = row["token"], row["parent_trip"]
            _require(token not in self.rows and parent in m["allowed_parent_trips"]
                     and row["log_name"].startswith(parent + "_"), "unrecognized lane donor")
            _require(rows[end] in ",]", "malformed lane pack")
            parents.add(parent)
            self.rows[token] = rows[start:end]
            start = end + 1
        _require(len(self.rows) == m["n_roots"] and parents == set(m["allowed_parent_trips"]),
                 "lane pack incomplete")

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, token):
        return json.loads(self.rows[token])

    def get(self, token):
        return self[token] if token in self.rows else None


@lru_cache(maxsize=1)
def _sealed_index(version):
    m = manifest()
    data = PACK.read_bytes()
    _require(len(data) == m["pack_size_bytes"] and sha256(data).hexdigest() == m["pack_sha256"],
             "lane pack hash mismatch")
    return _LaneIndex(gzip.decompress(data).decode("utf8"), m)


def load_pack(path=PACK):
    _require(Path(path).absolute() == PACK, "only the sealed lane pack is permitted")
    stamps = []
    for file in (allowlist.DATA, allowlist.MANIFEST, MANIFEST, PACK):
        _require(not file.is_symlink(), "redirected lane authorization input")
        s = file.stat()
        stamps.append((s.st_dev, s.st_ino, s.st_ctime_ns, s.st_size))
    return _sealed_index(tuple(stamps))


@dataclass(frozen=True)
class Lane:
    id: str
    polygon: object
    baseline: np.ndarray
    left_id: Optional[str] = None
    right_id: Optional[str] = None
    outgoing_ids: tuple = ()
    incoming_ids: tuple = ()
    roadblock_id: Optional[str] = None
    kind: str = "lane"

    def permits(self, other):
        return (self.id == other.id or other.id in (self.left_id, self.right_id)
                or other.id in self.outgoing_ids
                or bool(self.roadblock_id and self.roadblock_id == other.roadblock_id))


class LaneAuth:
    """Only directed, authorized polygons can contribute to the union."""

    def __init__(self, token, lanes, route_lane_ids=(), route_roadblock_ids=(), ego_map_pose=(),
                 map_name="", map_version=""):
        self.token = token
        self.lanes = tuple(lanes)
        self.route_lane_ids = tuple(route_lane_ids)
        self.route_roadblock_ids = tuple(route_roadblock_ids)
        self.ego_map_pose = tuple(ego_map_pose)
        self.map_name = map_name
        self.map_version = map_version
        shapes = [lane.polygon for lane in self.lanes]
        self.union = shapely.union_all(shapes)
        self.unknown = not self.lanes or self.union.is_empty or not self.union.is_valid
        shapely.prepare(self.union)
        shapely.prepare(shapes)
        self.index = shapely.STRtree(shapes)
        self.transitions = np.asarray([[a.permits(b) for b in self.lanes] for a in self.lanes])


def _lane(record):
    parts = []
    for p in record["polygons"]:
        poly = shapely.Polygon(p["ext"], p["ints"])
        parts.extend(_pieces(poly if poly.is_valid else shapely.make_valid(poly)))
    baseline = np.asarray(record["baseline"], dtype=float)
    _require(len(parts) > 0 and baseline.ndim == 2 and baseline.shape[1] == 3 and
             len(baseline) >= 2 and np.isfinite(baseline).all(), "missing lane geometry")
    return Lane(record["id"], shapely.union_all(parts), baseline,
                record["left_id"], record["right_id"], tuple(record["outgoing_ids"]),
                tuple(record["incoming_ids"]), record["roadblock_id"], record["kind"])


@lru_cache(maxsize=64)
def _mapped(index, token, parent):
    record = index.get(token)
    if not record or not record["authorized_lanes"]:
        return LaneAuth(token, ())
    _require(record["parent_trip"] == parent, "wrong parent for lane donor")
    lanes = [_lane(row) for row in record["authorized_lanes"]]
    _require(len({lane.id for lane in lanes}) == len(lanes) and
             all(lane.id in record["route_lane_ids"] for lane in lanes), "unlisted route lane")
    return LaneAuth(token, lanes, record["route_lane_ids"], record["route_roadblock_ids"],
                    record["ego_map_pose"], record["map_name"], record["map_version"])


@lru_cache(maxsize=32)
def _synthetic(block):
    x, y, h = block.road.lut[:, :3].T
    xy = np.column_stack((x, y))
    normal = np.column_stack((-np.sin(h), np.cos(h)))
    offsets = [0.]
    if block.stratum in (0, 3):
        offsets.append(block.side * block.width)
    lanes = []
    width = block.width
    for i, d in enumerate(offsets):
        left = xy + (d + width/2) * normal
        right = xy + (d - width/2) * normal
        polygon = shapely.Polygon(np.concatenate((left, right[::-1])))
        adjacent = str(1-i) if len(offsets) == 2 else None
        to_left = block.side * (1-2*i) > 0
        lanes.append(Lane(str(i), polygon, np.column_stack((xy+d*normal, h)),
                          adjacent if to_left else None, None if to_left else adjacent,
                          roadblock_id="synthetic"))
    return LaneAuth(block.token, lanes, [lane.id for lane in lanes], ("synthetic",))


def for_block(block):
    if block.token.startswith("synthetic-"):
        return _synthetic(block)
    return _mapped(load_pack(), block.token, block.parent)


def _swept(area, rows, body):
    """Prove containment of each constant-curvature arc, including stop/dwell.

    Bisect by angle (distance on straights). Relative to the arc midpoint,
    translation is bounded by half the chord divided by cos(turn/4), and
    every corner rotates at most body.radius * abs(turn)/2. The bound also
    holds on a final arc truncated at the exact contact time.
    """
    if len(rows) == 1:
        return bool(shapely.covers(area, verifier.polygon(rows[0], body)))
    p, q = rows[:-1, :3], rows[1:, :3]
    for _ in range(22):
        delta = q[:, :2] - p[:, :2]
        turn = q[:, 2] - p[:, 2]
        turn = np.arctan2(np.sin(turn), np.cos(turn))
        m = p.copy()
        normal = np.column_stack((-delta[:, 1], delta[:, 0]))
        m[:, :2] += .5 * (delta - np.tan(turn[:, None]/4)*normal)
        m[:, 2] += .5*turn
        radius = .5*(np.hypot(*delta.T)/np.cos(turn/4) + body.radius*np.abs(turn))
        c, s = np.cos(m[:, 2:3]), np.sin(m[:, 2:3])
        x = (radius[:, None]+body.length/2)*[1, 1, -1, -1] + body.offset
        y = (radius[:, None]+body.width/2)*[1, -1, -1, 1]
        bound = shapely.polygons(np.stack((m[:, :1]+c*x-s*y, m[:, 1:2]+s*x+c*y), axis=2))
        tight = ~shapely.covers(area, bound)
        if not tight.any():
            return True
        # Reject an explicit excursion before subdividing the uncertain arcs.
        if (tight.sum() > 4096 or
                not shapely.covers(area, shapely.polygons(verifier.vertices(m[tight], body))).all()):
            return False
        p, q = np.vstack((p[tight], m[tight])), np.vstack((m[tight], q[tight]))
    return False


def _directed(lane, points, headings):
    """Project onto the nearest baseline segment, unwrapping local headings."""
    line = lane.baseline
    if len(line) > 100:
        # Dense synthetic circular baselines have uniform angular spacing.
        _, idx = cKDTree(line[:, :2]).query(points)
        segments = np.clip(idx[:, None] + [-1, 0], 0, len(line)-2)
    else:
        segments = np.arange(len(line)-1)[None, :]
    diff = np.diff(line[:, :2], axis=0)[segments]
    norm = (diff**2).sum(axis=2)
    d = points[:, None, :] - line[segments, :2]
    alpha = np.clip((d*diff).sum(axis=2)/np.where(norm, norm, 1.), 0., 1.)
    nearest = ((d-alpha[:, :, None]*diff)**2).sum(axis=2).argmin(axis=1)
    h = np.unwrap(line[:, 2])
    idx = np.broadcast_to(segments, alpha.shape)[np.arange(len(points)), nearest]
    directed = h[idx] + alpha[np.arange(len(points)), nearest]*np.diff(h)[idx]
    error = headings - directed
    return np.abs(np.arctan2(np.sin(error), np.cos(error))) <= np.pi/3


def check_ego_lane_authorization(lane_auth, ego_trace, body, dt):
    """Check the independent lane endpoint on the certified path through tau."""
    if lane_auth is None or lane_auth.unknown:
        return False, "lane_auth_unknown", True
    rows = np.asarray(ego_trace, dtype=float)
    if (not 0. < dt <= .05 or rows.ndim != 2 or rows.shape[1] != 4 or not len(rows)
            or not np.isfinite(rows).all()):
        return False, "invalid_lane_trace", False
    if not _swept(lane_auth.union, rows, body):
        return False, "lane_containment", False

    xy = rows[:, :2]
    h = rows[:, 2]
    center = xy + body.offset*np.column_stack((np.cos(h), np.sin(h)))
    points = np.vstack((xy, center))
    candidates = lane_auth.index.query(shapely.box(*points.min(axis=0), *points.max(axis=0)))
    occupied = np.zeros((len(rows), len(candidates)), dtype=bool)
    for col, index in enumerate(candidates):
        lane = lane_auth.lanes[index]
        inside = np.flatnonzero(shapely.intersects_xy(lane.polygon, *points.T))
        if len(inside):
            ticks = inside % len(rows)
            good = _directed(lane, points[inside], h[ticks])
            occupied[ticks[good], col] = True
    if not occupied.any(axis=1).all():
        return False, "lane_heading", False
    # Keep a reachable set so straddling two unrelated polygons for one
    # tick cannot legalize a jump from one to the other.
    reachable = candidates[occupied[0]]
    for i in np.flatnonzero((occupied[:-1] != occupied[1:]).any(axis=1)) + 1:
        target = candidates[occupied[i]]
        reachable = target[lane_auth.transitions[np.ix_(reachable, target)].any(axis=0)]
        if not len(reachable):
            return False, "lane_transition", False
    return True, None, False
