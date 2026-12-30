"""Phase 1 spatial IEEE-14 and matched IEEE-30 preventive dispatch arenas.

Buses are one-based. An original outage indexes the branch table from zero.
Copy outages index the appended circuits in support order. PF, continuation
and modal results are numerical. Only the passive cuts and bounds are proofs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, lru_cache
from hashlib import sha256
from itertools import combinations, product
from math import inf, isfinite, lcm, nextafter, pi
from time import perf_counter, process_time
from typing import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
from numpy.random import Generator
from scipy.optimize import linprog, minimize

from bound_and_lift.arenas import arena3_grid as grid
from bound_and_lift.arenas.arena3_grid import (
    BASE, CAP, PSS, STOCK, VMAX, DAEPencil, LoadingMargin, Observation, PowerFlow,
    _CPU_MARGIN, _Deadline, _FailedTrial, _GridBox, _GridRow, _immutable, _init_highs,
    _screen, _slacks,
)
from bound_and_lift.core.engine import _StaticRouting
from bound_and_lift.core.interval import Scalar, _down, _exact, verified_conic_lower_bound
from bound_and_lift.core.types import (
    BoxBound, BoxSpec, Candidate, CertStatus, EvalResult, RefinementResult,
    ResourceCutRow, Support, ViolationCert,
)


# Covers accumulated Newton residuals (2e-11 pu) and slack tolerances (1e-9 pu).
TOL_MW = Fraction(1, 1000)
Edge = tuple[int, int, Scalar]


def _deficit(net_mw, edges, outage, region):
    """Recompute from the original circuits, independently of the flow graph."""
    imports = sum(c for k, (u, v, c) in enumerate(edges)
                  if k != outage and (u in region) != (v in region))
    return sum((net_mw[i] for i in region), Fraction(0)) - imports


def exact_mincut_deficit(net_mw: Mapping[int, Scalar], edges: Sequence[Edge],
                         outage: int | None = None) -> tuple[Fraction, frozenset[int]]:
    """Maximize net demand less surviving import capacity, including empty/full sets.

    The outage indexes a circuit in the original list, before grouping parallel
    edges. Both terminals exist even when all bus deficits have the same sign.
    """
    if outage is not None and not 0 <= outage < len(edges):
        raise ValueError("invalid original circuit outage")
    w = {i: _exact(x) for i, x in net_mw.items()}
    lines = tuple((u, v, _exact(c)) for u, v, c in edges)
    scale = lcm(*(x.denominator for x in w.values()), *(c.denominator for _, _, c in lines))
    cap = defaultdict(int)
    for i, x in w.items():
        if x > 0:
            cap["s", i] += int(x * scale)
        elif x < 0:
            cap[i, "t"] += int(-x * scale)
    for k, (u, v, c) in enumerate(lines):
        if c < 0 or u not in w or v not in w:
            raise ValueError("invalid circuit capacity or endpoint")
        if k != outage:
            rating = int(c * scale)
            cap[u, v] += rating
            cap[v, u] += rating
    graph = nx.DiGraph()
    graph.add_nodes_from(("s", "t", *w))
    graph.add_weighted_edges_from(((u, v, c) for (u, v), c in cap.items()), weight="capacity")
    value, (source, _) = nx.minimum_cut(graph, "s", "t", flow_func=nx.algorithms.flow.preflow_push)
    region = frozenset(source - {"s"})
    deficit = _deficit(w, lines, outage, region)
    assert deficit == sum(x for x in w.values() if x > 0) - Fraction(value, scale)
    return deficit, region


def separate_mincut(net_mw: Mapping[int, Scalar], edges: Sequence[Edge],
                    eligible: Sequence[int], copy: Mapping[int, str] | Sequence[str],
                    max_lines: int, supports: Sequence[Support], box_id: str, scope: str,
                    *, tol_mw: Fraction = TOL_MW) -> tuple[ResourceCutRow, ...]:
    """Prove rows over one preventive dispatch box, retaining every original branch."""
    if max_lines not in (1, 2) or tol_mw < 0:
        raise ValueError("invalid copy limit or MW tolerance")
    start = process_time()
    w = {i: _exact(x) for i, x in net_mw.items()}
    lines = tuple((u, v, _exact(c)) for u, v, c in edges)
    rows = []
    for e in (None, *eligible):
        deficit, union = exact_mincut_deficit(w, lines, e)
        if deficit <= tol_mw:
            continue
        # A copy can link two components after its original trips. It covers
        # each component individually, yet supplies nothing to their union.
        graph = nx.Graph()
        graph.add_nodes_from(union)
        graph.add_edges_from((u, v) for k, (u, v, _) in enumerate(lines)
                             if k != e and u in union and v in union)
        for region in (union, *(c for c in nx.connected_components(graph) if c != union)):
            rhs = _deficit(w, lines, e, region) - tol_mw
            if rhs <= 0:
                continue
            # An added copy of the failed original remains online.
            coeffs = {}
            for k in eligible:
                u, v, rating = lines[k]
                if (u in region) != (v in region):
                    coeffs[copy[k]] = int(rating) if rating.denominator == 1 else rating
            if e is None:
                if max_lines == 1:
                    coeffs = {}
                else:
                    # With up to two copies, each must cover the entire MW
                    # deficit by itself after the other copy trips.
                    coeffs = {key: 1 for key, c in coeffs.items() if c >= rhs}
                    rhs = 2
            excluded = tuple(s for s in supports if sum(coeffs.get(key, 0) for key in s) < rhs)
            buses = tuple(sorted(region))
            rows.append(_GridRow(
                f"{box_id}:out={e}:R={buses}", box_id, _down(1 - rhs), coeffs,
                2 if e is None and max_lines == 2 else _down(rhs), CertStatus.VERIFIED,
                "integer N-1 min-cut", process_time() - start,
                scope_fingerprint=scope, scope_meta={"outage": e, "buses": buses},
                excluded_supports=excluded,
            ))
            start = process_time()
    return tuple(rows)


# MATPOWER case30.m (Alsac & Stott, Ferrero et al.), in original table order.
# https://raw.githubusercontent.com/MATPOWER/matpower/master/data/case30.m
# Bus columns Pd, Qd, Gs, Bs, area.
BUS30 = (
    (0, 0, 0, 0, 1), (21.7, 12.7, 0, 0, 1), (2.4, 1.2, 0, 0, 1),
    (7.6, 1.6, 0, 0, 1), (0, 0, 0, 0.19, 1), (0, 0, 0, 0, 1),
    (22.8, 10.9, 0, 0, 1), (30, 30, 0, 0, 1), (0, 0, 0, 0, 1),
    (5.8, 2, 0, 0, 3), (0, 0, 0, 0, 1), (11.2, 7.5, 0, 0, 2),
    (0, 0, 0, 0, 2), (6.2, 1.6, 0, 0, 2), (8.2, 2.5, 0, 0, 2),
    (3.5, 1.8, 0, 0, 2), (9, 5.8, 0, 0, 2), (3.2, 0.9, 0, 0, 2),
    (9.5, 3.4, 0, 0, 2), (2.2, 0.7, 0, 0, 2), (17.5, 11.2, 0, 0, 3),
    (0, 0, 0, 0, 3), (3.2, 1.6, 0, 0, 2), (8.7, 6.7, 0, 0.04, 3),
    (0, 0, 0, 0, 3), (3.5, 2.3, 0, 0, 3), (0, 0, 0, 0, 3),
    (0, 0, 0, 0, 1), (2.4, 0.9, 0, 0, 3), (10.6, 1.9, 0, 0, 3),
)
# Bus, Pmax, Pmin, Qmax, Qmin in mpc.gen order, also used for x and gencost.
GEN30 = (
    (1, 80, 0, 150, -20), (2, 80, 0, 60, -20), (22, 50, 0, 62.5, -15),
    (27, 55, 0, 48.7, -15), (23, 30, 0, 40, -10), (13, 40, 0, 44.7, -15),
)
COST30 = (
    (0.02, 2), (0.0175, 1.75), (0.0625, 1), (0.00834, 3.25), (0.025, 3), (0.025, 3),
)
# From, to, r, x, total b, rateA, tap (MATPOWER 0 means unity).
BRANCH30 = (
    (1, 2, 0.02, 0.06, 0.03, 130, 0), (1, 3, 0.05, 0.19, 0.02, 130, 0),
    (2, 4, 0.06, 0.17, 0.02, 65, 0), (3, 4, 0.01, 0.04, 0, 130, 0),
    (2, 5, 0.05, 0.2, 0.02, 130, 0), (2, 6, 0.06, 0.18, 0.02, 65, 0),
    (4, 6, 0.01, 0.04, 0, 90, 0), (5, 7, 0.05, 0.12, 0.01, 70, 0),
    (6, 7, 0.03, 0.08, 0.01, 130, 0), (6, 8, 0.01, 0.04, 0, 32, 0),
    (6, 9, 0, 0.21, 0, 65, 0), (6, 10, 0, 0.56, 0, 32, 0),
    (9, 11, 0, 0.21, 0, 65, 0), (9, 10, 0, 0.11, 0, 65, 0),
    (4, 12, 0, 0.26, 0, 65, 0), (12, 13, 0, 0.14, 0, 65, 0),
    (12, 14, 0.12, 0.26, 0, 32, 0), (12, 15, 0.07, 0.13, 0, 32, 0),
    (12, 16, 0.09, 0.2, 0, 32, 0), (14, 15, 0.22, 0.2, 0, 16, 0),
    (16, 17, 0.08, 0.19, 0, 16, 0), (15, 18, 0.11, 0.22, 0, 16, 0),
    (18, 19, 0.06, 0.13, 0, 16, 0), (19, 20, 0.03, 0.07, 0, 32, 0),
    (10, 20, 0.09, 0.21, 0, 32, 0), (10, 17, 0.03, 0.08, 0, 32, 0),
    (10, 21, 0.03, 0.07, 0, 32, 0), (10, 22, 0.07, 0.15, 0, 32, 0),
    (21, 22, 0.01, 0.02, 0, 32, 0), (15, 23, 0.1, 0.2, 0, 16, 0),
    (22, 24, 0.12, 0.18, 0, 16, 0), (23, 24, 0.13, 0.27, 0, 16, 0),
    (24, 25, 0.19, 0.33, 0, 16, 0), (25, 26, 0.25, 0.38, 0, 16, 0),
    (25, 27, 0.11, 0.21, 0, 16, 0), (28, 27, 0, 0.4, 0, 65, 0),
    (27, 29, 0.22, 0.42, 0, 16, 0), (27, 30, 0.32, 0.6, 0, 16, 0),
    (29, 30, 0.24, 0.45, 0, 16, 0), (8, 28, 0.06, 0.2, 0.02, 32, 0),
    (6, 28, 0.02, 0.06, 0.01, 32, 0),
)

ZERO_R = frozenset(k for k, branch in enumerate(BRANCH30) if branch[2] == 0)
BRIDGES = frozenset({12, 15, 33})
ELIGIBLE = tuple(sorted(set(range(len(BRANCH30))) - ZERO_R - BRIDGES))
# Reactive stock in MVAr at 1 pu, separate from MATPOWER Bs. All G = 0.
# With 10-20 open, 18..20 import 1.05 * (14.9 + j5) through 16 MVA
# line 15-18 alone. Compensation inside that pocket is essential at CPF.
STOCK_SHUNTS = ((8, 20.), (19, 5.5))


@dataclass(frozen=True)
class _Table:
    pd: tuple[float, ...]
    qd: tuple[float, ...]
    shunts: tuple[tuple[int, float], ...]
    branches: tuple[tuple[int, int, float, float, float, int, float], ...]
    eligible: tuple[int, ...]
    gen_buses: tuple[int, ...]
    pmin: tuple[float, ...]
    pmax: tuple[float, ...]
    qmin: tuple[float, ...]
    qmax: tuple[float, ...]
    costs: tuple[tuple[float, float], ...]
    inertia: tuple[float, ...]
    pss_indices: tuple[int, ...]

    @property
    def edges(self):
        return tuple((i, j, c) for i, j, _, _, _, c, _ in self.branches)


def _case30():
    pd, qd, gs, bs, _ = zip(*BUS30)
    buses, pmax, pmin, qmax, qmin = zip(*GEN30)
    graph = nx.Graph((i, j) for i, j, *_ in BRANCH30)
    bridges = {frozenset(edge) for edge in nx.bridges(graph)}
    assert len(pd) == 30 and len(buses) == 6 and len(BRANCH30) == 41
    assert sum(Fraction(str(p)) for p in pd) == Fraction("189.2")
    assert sum(Fraction(str(q)) for q in qd) == Fraction("107.2")
    assert sum(pmax) == 335 and not any(gs)
    assert all(r >= 0 and c > 0 and t == 0 for _, _, r, _, _, c, t in BRANCH30)
    assert BRIDGES == {k for k, row in enumerate(BRANCH30) if frozenset(row[:2]) in bridges}
    assert ZERO_R == {10, 11, 12, 13, 14, 15, 35} and len(ELIGIBLE) == 33
    shunts = tuple((i, b) for i, b in enumerate(bs, 1) if b)
    assert shunts == ((5, .19), (24, .04))
    # MATPOWER specifies no dynamics. Assume uniform H=4 s, stock speed
    # stabilizers on the first three non-slack machines (buses 2, 22, 27).
    return _Table(pd, qd, shunts + STOCK_SHUNTS, BRANCH30, ELIGIBLE, buses,
                  pmin, pmax, qmin, qmax, COST30, (4.,)*6, (1, 2, 3))


def _case14():
    # Reuse the exact frozen native table, including its transformer ordering.
    t = grid._NATIVE
    rows = tuple((*line, c, 1.) for line, c in zip(grid.LINES, grid.RATINGS))
    rows += tuple((i, j, 0., x, 0., c, tap)
                  for (i, j, x, tap), c in zip(t.transformers, grid.RATINGS[16:]))
    return _Table(t.pd, t.qd, t.shunts, rows, grid.OUTAGES, grid.GEN_BUSES,
                  t.pmin, t.pmax, t.qmin, t.qmax, tuple((.01, b) for b in grid.B),
                  grid.H, (0, 1, 2))


CASE14, CASE30 = _case14(), _case30()
MODES = {"3_14s": "ieee14_spatial", "3_30_1": "ieee30_1p_2line", "3_30_2": "ieee30_2p_2line"}
REGIONS = ((2, 3, 4, 5), (6, 9, 10, 11), (12, 13, 14))


@dataclass(frozen=True)
class GridInstance:
    """Default case30 settings give the matched cut-check anchors."""

    arena: str
    instance_id: str = "anchor"
    scale: float = 1.
    north: float = 1.
    mid: float = 1.
    south: float = 1.
    m1: float = 1.10
    dp2: float = 3.25

    def __post_init__(self):
        if self.arena not in MODES:
            raise ValueError("unknown multi-topology arena")
        if not (.92 <= self.scale <= 1.06 and 1.06 <= self.m1 <= 1.18
                and all(.85 <= x <= 1.15 for x in (self.north, self.mid, self.south))
                and 0 <= self.dp2 <= 13):
            raise ValueError("invalid grid load parameters")


def generate_instances(split: str, n: int, seed: int, *, arena: str) -> list[GridInstance]:
    salt = {"phase1_dev": "phase1_dev_v1", "phase1_eval": "phase1_eval_v1"}.get(split, split)
    # Use the same physical and keyed search streams in the paired networks.
    family = "spatial14" if arena == "3_14s" else "paired30"
    rng = np.random.default_rng([seed, *family.encode(), *salt.encode()])
    draws = []
    for i in range(n):
        identity = f"{family}-{salt}-{seed}-{i}"
        if arena == "3_14s":
            s = float(rng.uniform(.92, 1.06))
            regions = map(float, rng.uniform(.85, 1.15, 3))
            draws.append(GridInstance(arena, identity, s, *regions))
        else:
            # An extra 20-30% of the (29, 30) nominal pocket. Q follows P.
            draws.append(GridInstance(arena, identity, m1=float(rng.uniform(1.06, 1.18)),
                                      dp2=float(rng.uniform(2.60, 3.90))))
    return draws


def _loads(table, instance):
    p, q = ([Fraction(str(x)) for x in column] for column in (table.pd, table.qd))
    if instance.arena == "3_14s":
        scales = (instance.north, instance.mid, instance.south)
        for region, factor in zip(REGIONS, scales):
            for i in region:
                p[i-1] *= _exact(factor)
                q[i-1] *= _exact(factor)
        # Clip aggregate demand to 238-264 MW without changing regional ratios.
        total = sum(p)
        scale = min(max(total * _exact(instance.scale), 238), 264) / total
        return tuple(x * scale for x in p), tuple(x * scale for x in q)
    m1 = Fraction(str(instance.m1))
    p[7] *= m1
    q[7] *= m1
    delta = Fraction(str(instance.dp2))
    if instance.arena == "3_30_1":
        p[9] += delta
        q[9] += delta * Fraction("2.8") / 13
    else:
        for i in (28, 29):
            p[i] *= 1 + delta / 13
            q[i] *= 1 + delta / 13
    return tuple(p), tuple(q)


@dataclass(frozen=True)
class _Network:
    ybus: np.ndarray
    ends: np.ndarray
    stamps: np.ndarray
    ratings: np.ndarray
    outage: int | None
    copies: tuple[int, ...]

    def flows(self, v):
        terminals = v[self.ends]
        currents = (self.stamps @ terminals[:, :, None]).squeeze(-1)
        return BASE * terminals * currents.conj()


@cache
def _branch_stamps(table):
    i, j, r, x, b, c, tap = np.array(table.branches).T
    t = np.where(tap == 0, 1., tap)
    y = 1 / (r + 1j*x)
    half = y + .5j*b
    stamps = np.array([[half / t**2, -y / t], [-y / t, half]]).transpose(2, 0, 1)
    ends = np.column_stack((i, j)).astype(int) - 1
    return _immutable(ends), _immutable(stamps), _immutable(c)


@lru_cache(maxsize=256)
def _network_template(table, copies, outage):
    ends, stamps, ratings = _branch_stamps(table)
    if copies:
        indices = [*range(len(ends)), *copies]
        ends, stamps, ratings = ends[indices], stamps[indices], ratings[indices]
    if outage is not None:
        if outage not in table.eligible and not len(table.branches) <= outage < len(ends):
            raise ValueError("invalid circuit outage")
        if not copies:
            stamps = stamps.copy()
        stamps[outage] = 0
    # Eligible originals are non-bridges. Added circuits never create islands.
    n = len(table.pd)
    ybus = np.zeros((n, n), complex)
    np.add.at(ybus, (ends[:, :, None], ends[:, None, :]), stamps)
    for bus, size in table.shunts:
        ybus[bus-1, bus-1] += 1j * size / BASE
    return _Network(_immutable(ybus), _immutable(ends), _immutable(stamps),
                    _immutable(ratings), outage, copies)


class _PowerEquations(grid._PowerEquations):
    """Polar equations sharing the native Newton corrector and tolerances.

    The state holds n-1 angles, n magnitudes, a dispatch increment and mu.
    Only the slack participates at mu=0. CPF distributes extra MW by headroom.
    """

    def __init__(self, table, network, demand, vset, pg, participation):
        super().__init__(table, network, demand, vset, pg, participation)
        self.buses = table.gen_buses
        self.gen = np.asarray(self.buses) - 1
        self.limits = np.zeros(len(self.gen), dtype=int)
        self.n = len(demand)
        self.mu_axis = np.zeros(2*self.n + 1)
        self.mu_axis[-1] = 1.

    def equations(self, state):
        n, gen = self.n, self.gen
        vm = state[n-1:2*n-1]
        if not (.3 < vm.min() and vm.max() < 1.7):
            raise ArithmeticError("Newton left high-voltage region")
        v = vm * np.exp(1j * np.r_[0., state[:n-1]])
        power = v * (self.net.ybus @ v).conj()
        injection = power + (1 + state[-1]) * self.demand
        pg = self.p0 + self.participation * state[-2]
        qg = injection[gen].imag
        pv = self.limits == 0
        residual = np.concatenate((injection.real, injection.imag))
        residual[gen] -= pg
        residual[n + gen] = np.where(
            pv, vm[gen] - self.vset, qg - np.where(self.limits > 0, self.qhi, self.qlo))
        cross = v[:, None] * (self.net.ybus * v).conj()
        diag = np.diag(power)
        da = 1j * (diag - cross)
        dv = (diag + cross) / vm
        jac = np.zeros((2*n+1, 2*n+1))
        jac[:n, :n-1], jac[n:2*n, :n-1] = da.real[:, 1:], da.imag[:, 1:]
        jac[:n, n-1:-2], jac[n:2*n, n-1:-2] = dv.real, dv.imag
        jac[gen, -2] = -self.participation
        jac[:n, -1], jac[n:2*n, -1] = self.demand.real, self.demand.imag
        reg = gen[pv]
        jac[n + reg] = 0
        jac[n + reg, n-1 + reg] = 1
        return residual, jac, v, pg, qg

    def switch(self, point):
        dv = abs(point.voltage[self.gen]) - self.vset
        q = point.qg / BASE
        gaps = np.where(self.limits == 0, np.maximum(q - self.qhi, self.qlo - q),
                        self.limits * dv)
        i = int(gaps.argmax())
        if gaps[i] > 1e-9:
            return i, (0 if self.limits[i] else (1 if q[i] > self.qhi[i] else -1))
        return None

    def apply(self, mu, change):
        i, side = change
        self.limits[i] = side
        self.events.append((mu, self.buses[i], side))

    def solve(self, warm=None, *, mu=0.):
        n = self.n
        state = np.zeros(2*n + 1)
        state[-1] = mu
        if warm is None:
            state[n-1:-2] = 1.
            state[n-1 + self.gen] = self.vset
        else:
            state[:n-1] = np.angle(warm.voltage[1:])
            state[n-1:-2] = abs(warm.voltage)
            state[-2] = warm.pg[0] / BASE - self.p0[0]
            self.limits[:] = warm.limits
        for _ in range(16):
            state, point, _ = self.correct(state, self.mu_axis)
            change = self.switch(point)
            if change is None:
                return point
            self.apply(mu, change)
        raise ArithmeticError("unresolved PV/PQ switches")


def _limit(table, pf):
    gaps = _slacks(table, pf)
    if gaps.min() >= -1e-9:
        return None
    i = int(gaps.argmin())
    n, g = len(table.pd), len(table.gen_buses)
    if i < 2*n:
        return f"V{'min' if i < n else 'max'} bus {i % n + 1}"
    i -= 2*n
    if i < 2*g:
        return f"P{'min' if i < g else 'max'} bus {table.gen_buses[i % g]}"
    return f"MVA branch {i-2*g}"


def _tangent(jac, mu_axis):
    direction = np.linalg.solve(jac, mu_axis)
    return direction / np.linalg.norm(direction)


def _continue(table, demand, pf):
    limit = _limit(table, pf)
    if limit:
        return LoadingMargin(pf, limit)
    # Pro-rata participation in *remaining* MW headroom (including losses)
    # shrinks all positive headrooms by the same factor. Units already at
    # Pmax have zero participation. The remaining units saturate together.
    room = np.maximum(table.pmax - pf.pg, 0.)
    if room.sum() <= 1e-9:
        return LoadingMargin(pf, "generation exhausted")
    eq = _PowerEquations(table, pf.network, demand, pf.vset, pf.pg, room / room.sum())
    eq.limits[:] = pf.limits
    eq.events.extend(pf.switches)
    state = np.r_[np.angle(pf.voltage[1:]), abs(pf.voltage), 0., 0.]
    normal = eq.mu_axis
    for _ in range(64):
        jac = eq.equations(state)[1]
        jac[-1] = normal
        tangent = _tangent(jac, eq.mu_axis)
        if tangent[-1] <= 0:
            return LoadingMargin(pf, "limit-induced reversal")
        step = min(.06, .025 / tangent[-1])
        # Bisect on arc length for switches, operational stops and changes
        # of sign of d(mu)/ds. A failed corrector is never proof of a fold.
        lo, hi = 0., step
        while True:
            trial, end, jac = eq.correct(state + step * tangent, tangent)
            change = eq.switch(end)
            limit = _limit(table, end)
            fold = _tangent(jac, eq.mu_axis)[-1] <= 0
            if end.mu >= .05 and not fold:
                target = trial.copy()
                target[-1] = .05
                _, final, _ = eq.correct(target, eq.mu_axis)
                if not eq.switch(final) and not _limit(table, final):
                    return LoadingMargin(final)
            if change or limit or fold or end.mu >= .05:
                hi = step
                if hi - lo < 1e-7:
                    break
            else:
                if step == hi:
                    break
                lo = step
            step = (lo + hi) / 2
        if change:
            eq.apply(end.mu, change)
            trial, end, _ = eq.correct(trial, eq.mu_axis)
        elif limit:
            return LoadingMargin(end, limit)
        elif fold:
            return LoadingMargin(end, fold_mu=end.mu)
        state, pf, normal = trial, end, tangent
    raise ArithmeticError("continuation step budget exhausted")


def _native_pencil(table, pf, demand, multipliers, constant_pq=False):
    """One-axis generators behind transient reactance, reinitialized at PF.

    Pm = Pe, Efd = E' + (Xd-X') Id, Vref = |Vg| + Efd/Ka. The AVR is
    biased at the actual terminal voltage after Q switching. The Q limits
    are steady-state constraints. Rotor angles and network phasors are in
    the first rotor's frame (one rotational symmetry, all generator speeds).
    Native assumptions: D=7 pu, Xd=1.8, X'=0.6, T'd=6.5 s, Ka=50,
    Ta=.03 s. Speed PSS = 20 * m * 5s/(1+5s) * (1+.23s)/(1+.025s).
    """
    xd, xp = 1.8, .6
    gen = np.array(table.gen_buses) - 1
    control = np.array(table.pss_indices)
    n, g, m = len(demand), len(gen), len(control)
    v = pf.voltage
    current = ((pf.pg + 1j * pf.qg) / (BASE * v[gen])).conj()
    emf = v[gen] + 1j * xp * current
    rotation = (emf[0] / abs(emf[0])).conjugate()
    v, emf, current = v * rotation, emf * rotation, current * rotation
    unit = emf / abs(emf)

    # Differentiate [relative angles, speed, E', Efd, wash, lag, Re V, Im V].
    nx_state = 4*g - 1 + 2*m
    eye = np.eye(nx_state + 2*n)
    angles, speed, eq, field, wash, lag, real, imag = np.split(
        eye, np.cumsum([g-1, g, g, g, m, m, n]))
    delta = np.vstack((np.zeros(len(eye)), angles))
    dv = real + 1j * imag
    de = unit[:, None] * eq + 1j * emf[:, None] * delta
    di = (de - dv[gen]) / (1j * xp)
    did = -((di - 1j * current[:, None] * delta) * unit.conj()[:, None]).imag
    dpe = (dv[gen] * current.conj()[:, None] + v[gen, None] * di.conj()).real
    dvm = ((v[gen].conj() / abs(v[gen]))[:, None] * dv[gen]).real
    highpass = speed[control] - wash
    ratio = .23 / .025
    pss = 20 * np.asarray(multipliers)[:, None] * (ratio * highpass + (1 - ratio) * lag)
    avr = -50 * dvm - field
    avr[control] += 50 * pss
    f = np.vstack((2*pi*60 * (speed[1:] - speed[0]), -dpe - 7*speed,
                   field - eq - (xd-xp)*did, avr, highpass, highpass - lag))
    mass = np.r_[np.ones(g-1), 2*np.array(table.inertia), np.full(g, 6.5), np.full(g, .03),
                 np.full(m, 5.), np.full(m, .025)]

    # KCL. Default load is an impedance matched at this equilibrium.
    # For the constant-PQ audit differentiate conj(S / V) instead.
    kcl = pf.network.ybus @ dv
    if constant_pq:
        kcl -= ((demand / v**2)[:, None] * dv).conj()
    else:
        kcl += (demand.conj() / abs(v)**2)[:, None] * dv
    kcl[gen] -= di
    algebraic = np.vstack((kcl.real, kcl.imag))
    return DAEPencil(f[:, :nx_state], f[:, nx_state:],
                     algebraic[:, :nx_state], algebraic[:, nx_state:], mass)


def _cost(table, pg):
    c2, c1 = np.asarray(table.costs).T
    return float((c2 * pg + c1) @ pg)


def _copper_plate(table, lo, hi, demand, kit):
    """Passive MW balance and exact tangents of each convex generator cost.

    The lossless economic dispatch proposes tangent points. HiGHS proposes
    a dual price. Neither approximation is trusted by the rational checker.
    """
    lo, hi = list(map(_exact, lo)), list(map(_exact, hi))
    demand, kit = _exact(demand), _exact(kit)
    costs = [(Fraction(str(a)), Fraction(str(b))) for a, b in table.costs]
    left, right = 0., max(float(2*a*u + b) for (a, b), u in zip(costs, hi))
    limits = tuple(zip(map(float, lo), map(float, hi)))
    for _ in range(32):
        price = (left + right) / 2
        dispatch = [min(u, max(l, (price - b) / (2*a)))
                    for (a, b), (l, u) in zip(table.costs, limits)]
        if sum(dispatch) < float(demand):
            left = price
        else:
            right = price
    t = list(map(_exact, dispatch))
    c = [2*a*x + b for (a, b), x in zip(costs, t)]
    c.append(kit - sum(a*x*x for (a, _), x in zip(costs, t)))
    balance = [1]*len(lo) + [0]
    ell, upper = [*lo, 1], [*hi, 1]
    _init_highs()
    result = linprog(np.array(c, float), A_ub=[np.negative(balance)], b_ub=[-float(demand)],
                     bounds=np.array([ell, upper], float).T, method="highs")
    dual = -float(result.ineqlin.marginals[0]) if result.success else 0.
    if not isfinite(dual) or dual < 0:
        dual = 0.
    checked = verified_conic_lower_bound(c, [], [], [balance], [demand], ell, upper, [], [dual])
    if not checked["valid"]:
        return BoxBound(0., CertStatus.VERIFIED, "nonnegative costs")
    bound = -checked["lower_bound"]
    residual = max(abs(float(a) - dual) for a in c[:-1])
    return BoxBound(bound, CertStatus.VERIFIED, "passive copper plate, exact tangent LP dual",
                    (nextafter(bound, -inf), bound), residual,
                    f"dual={dual!r}, kit >= {kit}, cost >= {checked['lower_bound_exact']}")


_CLASSES30 = {f"P2={p2},P22={p22}": (p2, p22) for p2, p22 in product((40, 60), (20, 35))}
_START30 = (44., 26., 12., 37., 1.078, 1.074, 1.055, 1.070, 1.090, 1.090)


class Arena3MultiTopology(grid.GridArena):
    """Share the native proof cache, scoped row filtering and rival protocol.

    Case14 x = (P6, P8, V1, V2, V3, V6, V8) as in Phase 0.
    Case30 x = (P1, P27, P23, P13, V1, V2, V22, V27, V23, V13).
    P1 is the reference schedule for Newton's slack adjustment. Only the
    solved P1 enters the constraints and costs. P2 and P3 or P22 are fixed
    by class and every non-slack schedule is preventive across outages.
    """

    def __init__(self, instance: GridInstance | str, *, cold_start: bool = False,
                 coverage_ranking: bool = False):
        if isinstance(instance, str):
            instance = GridInstance(instance)
        self.instance = instance
        self.arena_id = instance.arena
        self.model_version = f"native_{MODES[self.arena_id]}_dae"
        self.cold_start = cold_start
        self.coverage_ranking = coverage_ranking
        self.stock_controls_fixed = self.arena_id != "3_14s"
        self.max_lines = 2 if self.stock_controls_fixed else 1
        self.table = table = CASE30 if self.stock_controls_fixed else CASE14
        self.eligible = table.eligible
        self.copy = {k: f"line{table.branches[k][0]}-{table.branches[k][1]}" for k in self.eligible}
        self.gen = np.asarray(table.gen_buses) - 1
        self._mw, self._mvar = _loads(table, instance)
        self.demand = _immutable((np.array(self._mw, float) + 1j*np.array(self._mvar, float)) / BASE)
        if self.stock_controls_fixed:
            self.classes = _CLASSES30.copy()
            self.lo = np.array([0.]*4 + [.98]*6)
            self.hi = np.array([80., 55., 30., 40.] + [VMAX]*6)
            self.supports = tuple(s for n in range(3) for s in combinations(self.copy.values(), n))
            assert len(self.supports) == 562
        else:
            self.classes = grid._CLASSES.copy()
            self.lo, self.hi = grid._LO.copy(), grid._HI.copy()
            patterns = [tuple(k for k, enabled in zip(PSS, flags) if enabled)
                        for flags in product((False, True), repeat=3)]
            self.supports = tuple(pss + cap + line
                                  for pss in patterns
                                  for cap in [(), *((k,) for k in CAP.values())]
                                  for line in [(), *((k,) for k in self.copy.values())])
            assert len(self.supports) == 1224 and self._mw[0] == self._mw[6] == self._mw[7] == 0
        self._legal = frozenset(self.supports)
        n = len(table.branches)
        self._coverage_outages = (None, *self.eligible, *range(n, n+self.max_lines))
        if coverage_ranking:
            keys = sorted({key for s in self.supports for key in s})
            self._coverage_keys = tuple(f"__cov__:{e}:{k}" for e in self._coverage_outages for k in keys)
        self._scopes = {}
        for box_id in self.classes:
            scope = (self.model_version, table, self._mw, self._mvar, box_id, self._bounds(box_id),
                     self.supports)
            self._scopes[box_id] = sha256(repr(scope).encode()).hexdigest()
        self._separation_cache = {}

    def prewarm(self):
        _init_highs()
        _branch_stamps(self.table)

    def get_boxes(self):
        return [_GridBox(k, k, 0., CertStatus.VERIFIED, self.supports,
                         metadata={"dispatch": schedule, "model_version": self.model_version,
                                   "n_cont": len(self.lo)},
                         scope_fingerprint=self._scopes[k])
                for k, schedule in self.classes.items()]

    def _matches_box(self, box):
        return (box.box_id in self.classes and box.scope_fingerprint == self._scopes[box.box_id]
                and box.supports == self.supports
                and box.metadata.get("dispatch") == self.classes[box.box_id]
                and box.metadata.get("model_version") == self.model_version)

    def _bounds(self, box_id):
        lo, hi = list(self.table.pmin), list(self.table.pmax)
        lo[1:3] = hi[1:3] = self.classes[box_id]
        if self.table is CASE14:
            lo[3:] = (10, 10)
            hi[3:] = (50, 50)
        return tuple(Fraction(str(x)) for x in lo), tuple(Fraction(str(x)) for x in hi)

    def _net_mw(self, box_id):
        w = dict(enumerate(self._mw, 1))
        for bus, pmax in zip(self.table.gen_buses, self._bounds(box_id)[1]):
            w[bus] -= pmax
        return w

    def _separate_mincut(self, box_id, *, tol_mw=TOL_MW):
        rows = separate_mincut(self._net_mw(box_id), self.table.edges, self.eligible, self.copy,
                               self.max_lines, self.supports, box_id, self._scopes[box_id],
                               tol_mw=tol_mw)
        if self.table is CASE30:
            return rows
        # Phase 0 cross-contingency proof applies to spatial loads too.
        # With 1-2 open, losses on 1-5 bound imports by 100 - r*100^2/(100*1.1^2)
        # < 96 MW. With 7-9 open P8 <= 20 through 4-7. P6 <= 50 in both.
        # A single remote copy allows 200 MW and a local copy restores P8 <= 50.
        tick = process_time()
        rhs = sum(self._mw) - 166 - sum(self.classes[box_id]) - tol_mw
        if rhs <= 0:
            return rows
        coeffs = {self.copy[0]: 104, self.copy[1]: 104, self.copy[10]: 30}
        excluded = tuple(s for s in self.supports if sum(coeffs.get(k, 0) for k in s) < rhs)
        cross = _GridRow(f"{box_id}:cross-contingency", box_id, _down(1-rhs), coeffs,
                         _down(rhs), CertStatus.VERIFIED, "preventive P8 across outages",
                         process_time() - tick, scope_fingerprint=self._scopes[box_id],
                         scope_meta={"outages": (0, 10)}, excluded_supports=excluded)
        return (*rows, cross)

    def _separate(self, box_id):
        # Shared entry point for the inherited deferred and eager proof paths.
        return self._separate_mincut(box_id)

    def static_cut_mask(self, box: BoxSpec) -> frozenset[Support]:
        if not self._matches_box(box):
            raise ValueError("foreign grid proof scope")
        return frozenset(s for r in self._separate_mincut(box.box_id) for s in r.excluded_supports)

    def _charge(self, support, z=None):
        cost = 2 * len(STOCK) if self.stock_controls_fixed else 0
        for key in support:
            if key in PSS:
                cost += 2
            elif key in CAP.values():
                cost += 5 if z is None else z[key]
            else:
                cost += 40
        return cost

    def support_bound(self, box, support, resource_rows):
        if not self._matches_box(box) or support not in self._legal:
            return None
        if support not in self._survivors(box, (support,), resource_rows):
            return BoxBound(-inf, CertStatus.VERIFIED, "verified N-1 cut")
        return _copper_plate(self.table, *self._bounds(box.box_id), sum(self._mw), self._charge(support))

    def compute_box_bound(self, box, resource_rows, rng):
        if not self._matches_box(box):
            return BoxBound(0., CertStatus.VERIFIED, "nonnegative costs")
        live = self._survivors(box, box.supports, resource_rows)
        kit = min(map(self._charge, live), default=None)
        if kit is None:
            return BoxBound(-inf, CertStatus.VERIFIED, "empty verified N-1 cover")
        return _copper_plate(self.table, *self._bounds(box.box_id), sum(self._mw), kit)

    def candidate(self, box_id=None, x=None, *, copies=(), pss=STOCK, shunt=None):
        """Build a candidate in canonical device order. Copies index original branches."""
        if self.stock_controls_fixed:
            if shunt is not None or tuple(pss) != STOCK:
                raise ValueError("case30 controls are fixed")
            box_id = "P2=60,P22=20" if box_id is None else box_id
            x = _START30 if x is None else x
            z = {}
        else:
            if len(pss) != 3:
                raise ValueError("invalid PSS vector")
            box_id = "P2=45,P3=45" if box_id is None else box_id
            x = grid._START if x is None else x
            z = {k: v for k, v in zip(PSS, pss) if v}
            if shunt is not None:
                bus, size = shunt
                if bus not in CAP:
                    raise ValueError("invalid capacitor bus")
                z[CAP[bus]] = size
        if len(set(copies)) != len(copies) or not set(copies) <= self.copy.keys():
            raise ValueError("copies must be distinct eligible lines")
        z.update((self.copy[k], 1.) for k in sorted(copies))
        candidate = Candidate(box_id, tuple(z), tuple(x), z)
        self._check(candidate)
        return candidate

    def _check(self, c):
        if (c.box_id not in self.classes or c.support not in self._legal or set(c.support) != c.z.keys()
                or len(c.x) != len(self.lo) or not np.all((self.lo <= c.x) & (c.x <= self.hi))):
            raise ValueError("illegal grid design")
        for k, value in c.z.items():
            sizes = (.5, 1., 1.5) if k in PSS else (5., 10.) if k in CAP.values() else (1.,)
            if value not in sizes:
                raise ValueError(f"invalid size for {k}")

    def _start(self):
        # Do not give the search either pocket's line choices in advance.
        if self.stock_controls_fixed:
            return self.candidate()
        return self.candidate(copies=(10,), shunt=(14, 10))

    def sample_candidate(self, box, support, rng, ranking_hint=None):
        if not self.stock_controls_fixed:
            return super().sample_candidate(box, support, rng, ranking_hint)
        x = rng.uniform(self.lo, self.hi)
        return Candidate(box.box_id, support, tuple(map(float, x)), dict.fromkeys(support, 1.))

    def _copies(self, candidate):
        return tuple(k for k, key in self.copy.items() if key in candidate.z)

    def _outages(self, candidate):
        n = len(self.table.branches)
        return (*self.eligible, *range(n, n + len(self._copies(candidate))))

    def power_flow(self, candidate, outage=None, *, warm=None) -> PowerFlow:
        self._check(candidate)
        network = _network_template(self.table, self._copies(candidate), outage)
        if not self.stock_controls_fixed:
            for i, key in CAP.items():
                if key in candidate.z:
                    ybus = network.ybus.copy()
                    ybus[i-1, i-1] += 1j * candidate.z[key] / BASE
                    network = replace(network, ybus=_immutable(ybus))
        n = len(self.gen)
        schedule = candidate.x[:-n]
        if not self.stock_controls_fixed:
            schedule = (0., *schedule)
        pg = np.array((schedule[0], *self.classes[candidate.box_id], *schedule[1:]))
        participation = np.zeros(n)
        participation[0] = 1.
        eq = _PowerEquations(self.table, network, self.demand, np.array(candidate.x[-n:]),
                             pg, participation)
        return eq.solve(warm)

    def continuation(self, pf):
        return _continue(self.table, self.demand, pf)

    def linearize(self, candidate, pf):
        return _native_pencil(self.table, pf, self.demand, self._pss(candidate))

    def damping(self, candidate, pf):
        vgap = abs(abs(pf.voltage[self.gen]) - pf.vset)
        qgap = np.minimum(pf.qg - self.table.qmin, self.table.qmax - pf.qg)
        if np.any((vgap <= 1e-9) & (qgap <= 1e-7)):
            raise ArithmeticError("ambiguous PV/PQ boundary")
        return _screen(np.linalg.eigvals(self.linearize(candidate, pf).reduced()))

    def evaluate(self, candidate: Candidate, extract_cert: bool = True, *,
                 _end: float = inf) -> EvalResult:
        start, wall = process_time(), perf_counter()
        self._check(candidate)
        kit = self._charge(candidate.support, candidate.z)
        gross = self.no_solution_floor + kit
        cases, loadings, errors, bad = [], [], [], []
        h_ok = g_ok = True
        worst, severity, mode = None, -inf, "unsolved"
        base = None
        n = len(self.table.branches)
        copies = self._copies(candidate)
        repeated = {}
        for outage in (None, *self._outages(candidate)):
            if process_time() >= _end:
                raise _Deadline
            # Tripping a copy leaves the same admittance as tripping its
            # original. Preserve both observations and swap terminal labels.
            if outage is not None and outage >= n and copies[outage-n] in repeated:
                original = copies[outage-n]
                i = repeated[original]
                case = dict(cases[i], outage=outage)
                if case["first_limit"] == f"MVA branch {outage}":
                    case["first_limit"] = f"MVA branch {original}"
                cases.append(case)
                loading = list(loadings[i])
                loading[original], loading[outage] = loading[outage], loading[original]
                loadings.append(tuple(loading))
                bad.extend(case["bad_modes"])
                continue
            try:
                pf = self.power_flow(candidate, outage, warm=base)
                if outage is None:
                    base = pf
                    gross = -_cost(self.table, pf.pg)
                if process_time() >= _end:
                    raise _Deadline
                margin = self.continuation(pf)
                if process_time() >= _end:
                    raise _Deadline
                damping = self.damping(candidate, pf)
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                errors.append((outage, str(exc)))
                h_ok = g_ok = False
                continue
            slacks = _slacks(self.table, pf)
            operational = bool(slacks.min() >= -1e-9)
            secure = margin.secure and damping.stable
            h_ok &= operational
            g_ok &= secure
            bad.extend(damping.bad_modes)
            loading = abs(pf.flows).max(axis=1) / pf.network.ratings
            alpha = float(damping.modes.real.max())
            if outage in copies:
                repeated[outage] = len(cases)
            loadings.append(tuple(map(float, loading)))
            cases.append(dict(outage=outage, mismatch=pf.mismatch, mu=margin.point.mu,
                              first_limit=margin.first_limit, fold_mu=margin.fold_mu,
                              switches=margin.point.switches, min_zeta=damping.min_zeta,
                              alpha=alpha, n_modes=len(damping.modes), bad_modes=damping.bad_modes,
                              min_slack=float(slacks.min()), peak_mva_ratio=float(loading.max()),
                              voltage=tuple(map(float, abs(pf.voltage))),
                              violated=not (operational and secure)))
            score = max(-slacks.min(), .05 - margin.point.mu, .05 - damping.min_zeta, alpha)
            if score > severity:
                worst, severity = outage, score
                mode = margin.first_limit or ("fold" if margin.fold_mu is not None else "damping")

        status = CertStatus.UNKNOWN if errors else CertStatus.NUMERICAL
        extra = dict(model_version=self.model_version, cases=cases, errors=errors,
                     loading_by_outage=tuple(loadings), worst_outage=worst,
                     bad_modes=tuple(bad), mode="unsolved" if errors else mode)
        identity = (self._scopes[candidate.box_id], candidate.x, sorted(candidate.z.items()))
        key = sha256(repr(identity).encode()).hexdigest()[:20]
        ev = EvalResult(key, gross - kit, gross, kit, h_ok, g_ok, status, extra=extra)
        if extract_cert and not ev.feasible:
            ev.violation_cert = self.extract_violation_cert(candidate, ev)
        ev.wall_sec, ev.cpu_sec = perf_counter() - wall, process_time() - start
        return ev

    def extract_violation_cert(self, candidate, ev, derivative_cache=None):
        """Use every violated contingency. No routing score has proof status."""
        if ev.feasible:
            return None
        tick = process_time()
        data = ev.extra
        keys = list(self.copy.values())
        if not self.stock_controls_fixed:
            keys.extend((*PSS, *CAP.values()))
        scores = dict.fromkeys(keys, 0.)
        if self.coverage_ranking:
            # Both routers merge certificates by update. Reset even absent
            # copy contingencies and newly healthy outages to avoid stale hits.
            scores.update(dict.fromkeys(self._coverage_keys, 0.))
        for case, loading in zip(data["cases"], data["loading_by_outage"], strict=True):
            if not case["violated"]:
                continue
            e = case["outage"]
            stress = {key: max(0., loading[k] - .9) + float(e == k)
                      for k, key in self.copy.items()}
            if not self.stock_controls_fixed:
                stress.update({k: max(0., VMAX - case["voltage"][i-1]) for i, k in CAP.items()})
                stress.update(dict.fromkeys(PSS, float(bool(case["bad_modes"]))))
            for k, value in stress.items():
                scores[k] += value
                if self.coverage_ranking:
                    scores[f"__cov__:{e}:{k}"] = value
        return ViolationCert(data["mode"], candidate.box_id, candidate.support, data["bad_modes"],
                             scores, None, (), (), ev.status, process_time() - tick,
                             scope_fingerprint=self._scopes[candidate.box_id])

    def score_support(self, box_spec: BoxSpec, support: Support, scores: dict[str, float]) -> float:
        if not self.coverage_ranking:
            return sum(scores.get(k, 0.) for k in support)
        return sum(max((scores.get(f"__cov__:{e}:{k}", 0.) for k in support), default=0.)
                   for e in self._coverage_outages)

    def refine(self, box: BoxSpec, support: Support, start: Candidate | None, deadline_sec: float,
               active_constraints: Sequence[str] = (), rng: Generator | None = None,
               ranking_hint: dict[str, float] | None = None,
               extract_cert: bool = False) -> RefinementResult | None:
        """Keep the last fully screened endpoint and the best feasible observation."""
        t0 = process_time()
        end = t0 + deadline_sec
        if end <= t0:
            return None
        if start is None:
            rng = rng if rng is not None else np.random.default_rng()
            start = self.sample_candidate(box, support, rng, ranking_hint)
        if start.box_id != box.box_id or start.support != support:
            raise ValueError("grid refinement requires the requested box and support")
        outages = self._outages(start)
        active = [None, *(e for e in outages if f"outage={e}" in active_constraints)]
        observations = []
        offsets = []
        for observation in self._active_search(start, active, end):
            observations.append(observation)
            offsets.append(process_time() - t0)
        if not observations:
            return None
        c, ev = observations[-1]
        best, best_ev = max(((p, r) for p, r in observations if r.feasible),
                            key=lambda pair: pair[1].objective, default=(None, None))
        signature = None
        if not ev.feasible:
            signature = (box.box_id, support, ev.extra["worst_outage"], ev.extra["mode"])
            if extract_cert:
                ev.violation_cert = self.extract_violation_cert(c, ev)
        constraints = tuple(f"outage={e}" for e in active[1:])
        elapsed = process_time() - t0
        if elapsed > deadline_sec:
            return None
        return RefinementResult(c, ev, best, best_ev, tuple(observations), signature,
                                active_constraints=constraints, cpu_sec=elapsed,
                                observation_cpu_offsets=tuple(offsets))

    def run_feasible_first(self, deadline_sec: float, rng: Generator) -> Iterable[Observation]:
        """The engine alone scores the shared start. Standalone runs also start randomly."""
        end = process_time() + deadline_sec - _CPU_MARGIN
        boxes = self.get_boxes()
        incumbent, best = None, self.no_solution_floor
        while process_time() < end:
            if incumbent is None or rng.random() < .2:
                box = boxes[rng.integers(len(boxes))]
                support = self.supports[rng.integers(len(self.supports))]
                c = self.sample_candidate(box, support, rng)
            elif rng.random() < .5:
                c = self._exchange(incumbent, rng)
            else:
                # Only a fully rescored feasible move becomes a new center.
                step = rng.normal(-.035, .06, len(self.lo)) * (self.hi - self.lo)
                x = np.clip(incumbent.x + step, self.lo, self.hi)
                c = replace(incumbent, x=tuple(map(float, x)))
            try:
                ev = self.evaluate(c, extract_cert=False, _end=end)
            except _Deadline:
                return
            if ev.feasible and ev.objective > best:
                incumbent, best = c, ev.objective
            yield c, ev

    def _exchange(self, c, rng):
        """Exchange a single installed device or circuit."""
        pss = list(self._pss(c))
        shunt = next(((i, c.z[k]) for i, k in CAP.items() if k in c.z), None)
        copies = list(self._copies(c))
        edit = 0 if self.stock_controls_fixed else rng.integers(5)
        if edit == 0:
            if copies and (len(copies) == self.max_lines or rng.random() < .5):
                del copies[rng.integers(len(copies))]
            if rng.random() >= .2:
                choices = [k for k in self.eligible if k not in copies]
                copies.append(int(rng.choice(choices)))
        elif edit == 1:
            shunt = None if rng.random() < .3 else (
                int(rng.choice(tuple(CAP))), int(rng.choice((5, 10))))
        else:
            pss[edit-2] = float(rng.choice((0., .5, 1., 1.5)))
        return self.candidate(c.box_id, c.x, copies=copies, pss=pss, shunt=shunt)

    def _run_rival(self, end: float, rng: Generator, initial_bounds: dict[str, float],
                   live: dict[str, tuple[Support, ...]],
                   center: Candidate | None = None,
                   routing: _StaticRouting | None = None) -> Iterable[Observation]:
        boxes = sorted((b for b in self.get_boxes() if b.box_id in live),
                       key=lambda b: initial_bounds.get(b.box_id, b.initial_upper_bound), reverse=True)
        best, restart = self.no_solution_floor, 0
        warm = center  # A later exchange could undo the first move.
        exchange = center is not None
        while boxes and process_time() < end:
            c = self._exchange(center, rng) if exchange else None
            if c is None or c == center or c == warm or c.support not in live.get(c.box_id, ()):
                box = boxes[restart % len(boxes)]
                supports = live[box.box_id]
                support = supports[rng.integers(len(supports))]
                if routing is not None:
                    support = routing.choose(box.box_id, supports, support,
                                             arena=self, box_spec=box)
                c = self.sample_candidate(box, support, rng)
                restart += 1
            exchange = not exchange
            if center is None:
                center = c
            for point, ev in self._active_search(c, [None], end):
                if ev.feasible and ev.objective > best:
                    center, best = point, ev.objective
                yield point, ev

    def _sqp(self, c, active, reserve, end):
        """Propose a preventive dispatch. The inherited active search fully rescores it."""
        cache = {}
        copies = self._copies(c)
        n = len(self.table.branches)
        unique = dict.fromkeys(copies[e-n] if e is not None and e >= n else e for e in active)

        def decode(x):
            physical = np.clip(self.lo + x*(self.hi-self.lo), self.lo, self.hi)
            return replace(c, x=tuple(map(float, physical)))

        def values(x):
            if process_time() >= end:
                raise _Deadline
            key = tuple(x)
            if key in cache:
                return cache[key]
            point = decode(x)
            try:
                base = None
                constraints = []
                for e in unique:
                    if process_time() >= end:
                        raise _Deadline
                    pf = self.power_flow(point, e, warm=base)
                    if e is None:
                        base = pf
                    constraints.append(_slacks(self.table, pf))
                    if reserve:
                        # Target the actual +5% endpoint when continuation stopped.
                        # A uniform reserve on 16 MVA lines can be impossible.
                        room = np.maximum(self.table.pmax - pf.pg, 0.)
                        if room.sum() <= 1e-9:
                            raise _FailedTrial
                        eq = _PowerEquations(self.table, pf.network, self.demand, pf.vset,
                                             pf.pg, room / room.sum())
                        constraints.append(_slacks(self.table, eq.solve(pf, mu=.05)))
                cache[key] = _cost(self.table, base.pg) / 1000, np.concatenate(constraints)
            except (ArithmeticError, np.linalg.LinAlgError):
                raise _FailedTrial from None
            return cache[key]

        try:
            result = minimize(lambda x: values(x)[0], (c.x - self.lo) / (self.hi - self.lo),
                              bounds=[(0., 1.)]*len(self.lo), method="SLSQP",
                              constraints={"type": "ineq", "fun": lambda x: values(x)[1]},
                              options={"maxiter": 8, "eps": 1e-5, "ftol": 1e-6})
        except _FailedTrial:
            return c
        return decode(result.x) if np.isfinite(result.x).all() else c
