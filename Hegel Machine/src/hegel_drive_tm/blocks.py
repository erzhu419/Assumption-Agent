"""Freeze one use of each donor by a geometry-only assignment to opportunity slots."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, fields, replace

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment

from .allowlist import load_roots
from .road import Road
from .scenarios import bounds, cross_station, follow_dist, operating_points, reference, tracking

STRATA = ("straight_lateral_merge", "occluded_ped_crossing", "occluded_veh_intersection",
          "curved_mapped_conflict")


class InsufficientGeometry(RuntimeError):
    """The requested disjoint assignment cannot be supported. HOLD the run."""


@dataclass(frozen=True)
class Block:
    token: str
    parent: str
    stratum: int
    road: Road
    s0: float
    speed: float
    side: int
    width: float
    follower: bool
    box: tuple
    log_name: str = ""
    timepoint: int = 0
    curvature: tuple = ()
    operating_point: tuple = ()

    def lock(self):
        lock = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "road"}
        lock.update(mechanism=STRATA[self.stratum], repaired_components=self.road.repaired)
        return lock


def _curved(p90, peak, turn):
    return (p90 >= .015) | (peak >= .030) | (turn >= .25)


def _strip(area, first, second):
    """Cumulative count of unsupported one-metre strip sections."""
    vertices = np.stack((first[:-1], first[1:], second[1:], second[:-1]), axis=1)
    valid = shapely.covers(area, shapely.polygons(vertices))
    return np.r_[0, np.cumsum(~valid)]


# Ego reset stations and crossing points lie on the metre grid. Round
# fractional follower clearances outward for the strip test only.
_GRID = np.arange(-15, 101)
_S0, _SPEED = (v.ravel() for v in np.meshgrid(np.arange(-13, 48),
                                              np.arange(9., 4., -.5)))
_START = _S0 + 15
_CROSS = _START + (4 * _SPEED).astype(int)
_END = _START + (10 * _SPEED).astype(int) + 5
_DIST = np.array([follow_dist(v) for v in _SPEED])
_FOLLOW = _START - np.ceil(_DIST).astype(int) - 2


def _feedforward(road, mask, stations):
    """Batch the zero-acceleration tracking law at actual command times.

    The first 55 commands include the complete prefix. Prefer resets with
    feasible continuation as well, even though the fixed horizon ends at 5.5 s.
    """
    speed = _SPEED[mask, None]
    k = tracking(road, stations[mask, None], speed)
    valid = (abs(k) <= .22) & ((k * speed**2)**2 <= 64.)
    valid[:, 1:] &= abs(np.diff(k, axis=1)) <= .05
    required, full = mask.copy(), mask.copy()
    required[mask] = valid[:, :55].all(axis=1)
    full[mask] = valid.all(axis=1)
    return required, full


def _survey(root):
    """Return one preferred reset for each eligible (stratum, follower) slot."""
    road = Road.from_root(root)
    x, y, h, k = road.at(_GRID)
    xy = np.column_stack((x, y))
    normal = np.column_stack((-np.sin(h), np.cos(h)))
    tangent = np.column_stack((np.cos(h), np.sin(h)))
    centre = _strip(road.area, xy + 1.25 * normal, xy - 1.25 * normal)
    usable = (_S0 - 2 >= road.s_min) & (_END - 15 <= road.s_max)
    usable &= centre[_START - 2] == centre[np.minimum(_END, len(_GRID) - 1)]
    if not np.any(usable):
        return {}
    usable, ego_full = _feedforward(road, usable, _S0)
    behind = (_FOLLOW - 15 >= road.s_min) & (centre[np.maximum(0, _FOLLOW)] == centre[_START])
    follower_ok, follower_full = _feedforward(road, usable & behind, _S0 - _DIST)
    # Classify the actual conflict interval at the mapped stations traversed
    # within the reference first-hit window. Reserve curved events for slot 3.
    kabs = np.abs(k)
    stats = np.zeros((len(_S0), 3))
    for v in np.unique(_SPEED[usable]):
        sel = usable & (_SPEED == v)
        lo, hi = int(2.3 * v), int(np.ceil(5.5 * v))
        rows = kabs[_START[sel, None] + np.arange(lo, hi + 1)]
        stats[sel] = np.column_stack((np.percentile(rows, 90, axis=1), rows.max(axis=1),
                                      (rows[:, :-1] + rows[:, 1:]).sum(axis=1) / 2))
    curved = _curved(*stats.T)
    c = root["curvature"]
    donor_curved = _curved(c["k_p90"], c["k_max"], c["total_turn_rad"])
    choices = {}
    cost = 3 * (9 - _SPEED) + .02 * abs(_S0)
    preferred_side = 1 if int(root["token"], 16) % 2 else -1

    def offer(stratum, mask, direction, width, extra_cost):
        for follower in (False, True):
            eligible = np.flatnonzero(mask & follower_ok if follower else mask)
            if not len(eligible):
                continue
            full = ego_full & follower_full if follower else ego_full
            costs = cost + extra_cost + 20 * (~full)
            i = eligible[np.argmin(costs[eligible])]
            key = stratum, follower
            item = (float(costs[i]), float(_S0[i]), float(_SPEED[i]), int(direction[i]),
                    float(width[i]), tuple(float(t) for t in stats[i]))
            if key not in choices or item[0] < choices[key][0]:
                choices[key] = item

    any_side = np.full(len(_S0), preferred_side)
    approach = np.r_[0, np.cumsum(kabs)]
    straight = usable & ~curved & ((approach[_CROSS + 1] - approach[_START]) < .22)
    # Cover the complete reset range [-18, 32] with rear overhang and
    # carry the strip through the crossing station plus the largest gap.
    # Every individual history still needs the exact swept road check.
    front = _CROSS + 32
    supported = (_S0 - 20 >= road.s_min) & (front - 15 <= road.s_max)
    for sign in (preferred_side, -preferred_side):
        edge = _strip(road.area, xy, xy + sign * 4.5 * normal)
        adjacent = supported & (edge[np.maximum(0, _START - 20)] ==
                                edge[np.minimum(front, len(_GRID) - 1)])
        direction = np.full(len(_S0), sign)
        lane = np.full(len(_S0), 3.4)
        offer(0, straight & adjacent, direction, lane, 50 * stats[:, 1])
        if donor_curved:
            offer(3, usable & curved & adjacent, direction, lane, 50 * stats[:, 1])
    if not np.any(usable & ~curved):
        return choices
    # Curbs are unlabelled in the export. Freeze a 3–6 m carriageway edge
    # from the nearest available side using the donor's clearance survey.
    clr = root["clearance"]
    l, r = (np.interp(_CROSS - 15, clr["s_probe"], clr[name]) for name in ("left_m", "right_m"))
    side = np.where(l == r, preferred_side, np.where(l < r, 1, -1))
    width = np.clip(np.minimum(l, r), 3., 6.)
    offer(1, usable & ~curved, side, width, 25 * stats[:, 1] + .1 * abs(width - 4.))
    # Require a mapped 18 m intersection core. The fixed lawful cross-street
    # corridor in scenarios extends this alignment through staging and runout.
    a, b = normal * 9., tangent * 1.05
    rectangles = np.stack((xy + a + b, xy + a - b, xy - a - b, xy - a + b), axis=1)
    wide = shapely.covers(road.area, shapely.polygons(rectangles))
    offer(2, usable & ~curved & wide[_CROSS], any_side, np.full(len(_S0), 6.), 25 * stats[:, 1])
    return choices


def _assignment(roots, parity):
    slots = [(stratum, (j + stratum + parity) % 2 == 0)
             for stratum in range(4) for j in range(5)]
    options = [_survey(r) for r in roots]
    costs = np.array([[o[slot][0] if slot in o else np.inf for o in options] for slot in slots])
    # Lazily validate the selected slots through the full nominal runout.
    # A rejected geometry is unavailable to every identical slot.
    accepted = {}
    while True:
        try:
            _, selected = linear_sum_assignment(costs)
        except ValueError:
            return ()
        for i, slot in zip(selected, slots):
            if (i, slot) in accepted:
                continue
            r = roots[i]
            _, s0, speed, side, width, curvature = options[i][slot]
            stratum, follower = slot
            block = Block(r["token"], r["parent_trip"], stratum, Road.from_root(r), s0,
                          speed, side, width, follower, bounds(stratum, speed, width),
                          r["log_name"], int(r["timepoint"]), curvature)
            frozen = _freeze_nominal(block)
            if frozen is None:
                costs[[s == slot for s in slots], i] = np.inf
                break
            accepted[i, slot] = frozen
        else:
            return [accepted[i, slot] for i, slot in zip(selected, slots)]


def _resets(block):
    yield block
    if block.stratum != 2:
        return
    # A mapped heading jump can fall between different controller ticks.
    # Refine the half-m/s grid while holding the surveyed street fixed.
    for delta in range(1, 11):
        for sign in (-1, 1):
            v = round(block.speed + sign * delta * .05, 2)
            start = cross_station(block) - 4*v
            behind = follow_dist(v) if block.follower else 0.
            if (not 4.5 <= v <= 9. or start - behind - 2 < block.road.s_min
                    or start + 10*v + 5 > block.road.s_max):
                continue
            s = start + np.arange(int(2.3*v), int(np.ceil(5.5*v)) + 1)
            k = abs(block.road.at(s)[3])
            stats = (np.percentile(k, 90), k.max(), (k[:-1] + k[1:]).sum()/2)
            if not _curved(*stats):
                yield replace(block, speed=v, s0=start, curvature=tuple(map(float, stats)))


def _freeze_nominal(block):
    """Check only mapped, open-loop motion. No policy or cue is simulated."""
    from .verifier import Status, check, counts

    for candidate in _resets(block):
        for eta in operating_points(candidate):
            plan = reference(candidate, eta)
            if check(candidate, plan, counts(), duration=10.).status == Status.VERIFIED:
                return replace(candidate, operating_point=eta)
    return None


def build_blocks(parents=25, per_stratum=5):
    """Prefixes use the same 20-slot matching as the full frozen allocation."""
    if not 1 <= parents <= 25 or not 1 <= per_stratum <= 5:
        raise ValueError("parents 1..25, per_stratum 1..5")
    donors = defaultdict(list)
    for r in load_roots():
        donors[r["parent_trip"]].append(r)
    blocks = []
    n = 0
    for parent in sorted(donors):
        if len(donors[parent]) < 20:
            continue
        roots = sorted(donors[parent], key=lambda r: r["token"])
        allocation = _assignment(roots, n)
        if not allocation:
            continue
        for j, block in enumerate(allocation):
            if j % 5 < per_stratum:
                block.road.index()
                blocks.append(block)
        n += 1
        if n == parents:
            return blocks
    raise InsufficientGeometry("only %d parents support all 20 disjoint slots" % n)
