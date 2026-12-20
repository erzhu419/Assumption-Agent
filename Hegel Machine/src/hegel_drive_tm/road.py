"""Mapped route interpolation, local coordinates and independent exact road areas."""
from __future__ import annotations

from bisect import bisect_right
from math import cos, sin

import numpy as np
import shapely


def _pieces(geometry):
    if geometry.geom_type == "Polygon":
        if geometry.area > 0:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _pieces(part)


def _drive_area(root):
    polygons = []
    repaired = 0
    for p in root["drivable_polygons"]:
        geom = shapely.Polygon(p["ext"], p["ints"])
        if not geom.is_valid:
            # Millimetre export rounding can collapse tiny rings. Keep
            # polygonal parts only, never buffer outward or fill real holes.
            geom = shapely.make_valid(geom)
            repaired += 1
        polygons.extend(_pieces(geom))
    area = shapely.union_all(polygons)
    if area.is_empty or not area.is_valid:
        raise ValueError("no valid mapped drivable area")
    return area, repaired


class Road:
    """The station coordinate is the donor arc length in metres, positive d left.

    Scalar interpolation avoids array allocation. Vector interpolation and
    projection share the same unwrapped heading convention. Exact validation
    uses the prepared area. The metre-spaced profile only guides proposals.
    Meter at the method boundary so a projection and its nested interpolation
    both count. As with vectorized SAT, each station in a batch costs one call.
    """

    def __init__(self, s, centerline, area, repaired=0):
        self.s = np.asarray(s, dtype=float)
        self.s_min, self.s_max = float(self.s[0]), float(self.s[-1])
        self.lut = np.asarray(centerline, dtype=float).copy()
        if self.lut.shape != (len(self.s), 4) or not np.all(np.diff(self.s) > 0):
            raise ValueError("invalid centreline")
        self.lut[:, 2] = np.unwrap(self.lut[:, 2])
        self.area, self.repaired = area, repaired
        shapely.prepare(self.area)
        self._rows = self.lut.tolist()
        self._s = self.s.tolist()
        self._delta = np.diff(self.lut[:, :2], axis=0)
        self._lensq = (self._delta ** 2).sum(axis=1)
        self._profile = None

    def __setstate__(self, state):
        # The workers receive WKB geometry without its process-local index.
        self.__dict__.update(state)
        shapely.prepare(self.area)

    @classmethod
    def from_root(cls, root):
        return cls(root["s_rel"], root["centerline"], *_drive_area(root))

    @classmethod
    def synthetic(cls, kappa=0.0):
        s = np.linspace(-50., 150., 1001 if kappa else 2)
        theta = kappa * s
        scale = s * np.sinc(theta / (2 * np.pi))
        x, y = scale * np.cos(theta / 2), scale * np.sin(theta / 2)
        lut = np.column_stack((x, y, theta, np.full_like(x, kappa)))
        left = np.column_stack((x - 14 * np.sin(theta), y + 14 * np.cos(theta)))
        right = np.column_stack((x + 14 * np.sin(theta), y - 14 * np.cos(theta)))
        road = cls(s, lut, shapely.Polygon(np.concatenate((left, right[::-1]))))
        road._profile = np.full((2, 201), 14.)
        road._profile[:, [0, -1]] = 0.
        return road

    def interpolate(self, s, column, calls=None):
        """Sample one component of the centreline for feedforward tracking."""
        if calls is not None:
            calls["geometry"] += np.size(s)
        return np.interp(s, self.s, self.lut[:, column])

    def at(self, s, calls=None):
        if isinstance(s, (int, float)):
            if calls is not None:
                calls["geometry"] += 1
            i = bisect_right(self._s, s) - 1
            if i < 0:
                return tuple(self._rows[0])
            if i >= len(self._rows) - 1:
                return tuple(self._rows[-1])
            f = (s - self._s[i]) / (self._s[i + 1] - self._s[i])
            x, y, h, k = self._rows[i]
            u, v, a, b = self._rows[i + 1]
            return x + f * (u - x), y + f * (v - y), h + f * (a - h), k + f * (b - k)
        if calls is not None:
            calls["geometry"] += np.size(s)
        return tuple(np.interp(s, self.s, v) for v in self.lut.T)

    def project(self, x: float, y: float, calls=None):
        """Project to the closest line segment, including at route end caps."""
        if calls is not None:
            calls["geometry"] += 1
        x0, y0 = self.lut[:-1, :2].T
        dx, dy = self._delta.T
        f = np.clip(((x - x0) * dx + (y - y0) * dy) / self._lensq, 0., 1.)
        i = np.argmin((x - x0 - f * dx) ** 2 + (y - y0 - f * dy) ** 2)
        s = float(self.s[i] + f[i] * (self.s[i + 1] - self.s[i]))
        u, v, h, k = self.at(s, calls=calls)
        return s, (y - v) * cos(h) - (x - u) * sin(h), h, k

    def index(self):
        """Ray distances to the first boundary on either side, capped at 32 m."""
        if self._profile is not None:
            return self
        s = np.minimum(self.s_max, self.s_min + np.arange(int(np.ceil(self.s_max - self.s_min)) + 1))
        x, y, h, _ = self.at(s)
        xy = np.column_stack((x, y))
        normal = np.column_stack((-np.sin(h), np.cos(h)))
        inside = shapely.contains_xy(self.area, x, y)
        boundary = self.area.boundary
        shapely.prepare(boundary)
        profile = []
        for sign in (1, -1):
            rays = shapely.linestrings(np.stack([xy, xy + sign * 32 * normal], axis=1))
            # GEOS can return a Z EMPTY for disjoint rays, which raises an
            # invalid-operation warning in Shapely 2.0.0. Keep the 32 m
            # cap for those rays and construct only actual intersections.
            valid = inside & shapely.intersects(boundary, rays)
            distances = np.full(len(s), 32.)
            if valid.any():
                intersections = shapely.intersection(rays[valid], boundary)
                distances[valid] = shapely.distance(shapely.points(xy[valid]), intersections)
                if not np.isfinite(distances[valid]).all():
                    raise ArithmeticError("unresolved road boundary intersection")
            distances[~inside] = 0.
            profile.append(distances)
        self._profile = np.array(profile)
        return self

    def clearance(self, s, calls=None):
        if self._profile is None:
            raise RuntimeError("call Road.index() during setup")
        if calls is not None:
            calls["geometry"] += np.size(s)
        if isinstance(s, (int, float)):
            if s < self.s_min or s > self.s_max:
                return 0., 0.
            i = int(s - self.s_min + .5)
            return float(self._profile[0, i]), float(self._profile[1, i])
        s = np.asarray(s)
        i = np.clip((s - self.s_min + .5).astype(int), 0, self._profile.shape[1] - 1)
        return tuple(np.where((s < self.s_min) | (s > self.s_max), 0., v[i]) for v in self._profile)
