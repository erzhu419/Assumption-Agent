"""IEEE 14-bus preventive AC dispatch, line-only N-1 and stability co-design.

Native data are UW/MATPOWER case14 on 100 MVA, 60 Hz. Its branch ratings
are unspecified. Use the ANDES IEEE14 RAW ratings and winding classification
(7-8 is a unity-tap transformer here). The optional ANDES case has its own
loads, switched shunt initial positions, taps and limits. See
https://github.com/MATPOWER/matpower/blob/master/data/case14.m and
https://github.com/CURENT/andes/tree/master/andes/cases/ieee14.

Bus numbers are one-based. Outages index LINES from zero, with 16 reserved
for the added circuit. Candidate.x = (P6, P8, V1, V2, V3, V6, V8). Each
support names installed devices, z contains their sizes. Fixed stock PSS
are implicit even on the null path. Only the passive and preventive-dispatch
cuts and cost bounds are proofs. Equilibrium, continuation and modal tests
are numerical.
"""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import FrozenInstanceError, dataclass, replace
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product
from json import dumps
from math import inf, isfinite, lcm, nextafter, pi, sin
from pathlib import Path
from time import perf_counter, process_time
from typing import Iterable, Sequence

import numpy as np
from numpy.random import Generator
from scipy.optimize import OptimizeWarning, linprog, minimize

from bound_and_lift.core.engine import _keyed_rng, _StaticRouting
from bound_and_lift.core.interval import _exact, verified_conic_lower_bound
from bound_and_lift.core.types import (
    BoxBound, BoxSpec, Candidate, CertStatus, DelegateEvent, EvalResult, RefinementResult,
    ResourceCutRow, Support, ViolationCert,
)

BASE = 100
VMAX = 1.10
GEN_BUSES = (1, 2, 3, 6, 8)
GEN = np.array(GEN_BUSES) - 1
H = (4., 6.5, 5., 5., 5.)
B = (16, 24, 30, 32, 36)
PQ_BUSES = (4, 5, 9, 10, 11, 12, 13, 14)
# from, to, series r and x, total charging b
LINES = (
    (1, 2, .01938, .05917, .0528), (1, 5, .05403, .22304, .0492),
    (2, 3, .04699, .19797, .0438), (2, 4, .05811, .17632, .034),
    (2, 5, .05695, .17388, .0346), (3, 4, .06701, .17103, .0128),
    (4, 5, .01335, .04211, 0), (6, 11, .09498, .1989, 0),
    (6, 12, .12291, .25581, 0), (6, 13, .06615, .13027, 0),
    (7, 9, 0, .11001, 0), (9, 10, .03181, .0845, 0),
    (9, 14, .12711, .27038, 0), (10, 11, .08205, .19207, 0),
    (12, 13, .22092, .19988, 0), (13, 14, .17093, .34802, 0),
)
OUTAGES = tuple(range(len(LINES)))
PSS = ("pss1", "pss2", "pss3")
CAP = {i: f"cap{i}" for i in PQ_BUSES}
COPY = tuple(f"line{i}-{j}" for i, j, *_ in LINES)
STOCK = (1., 1., 1.)
RATINGS = (100,) * 16 + (20, 20, 50, 50)
ANDES_HASHES = (
    "de871c963e50c38d980552f138d54320a2d342a1cc8b31eb01f0fb5f0ce6c9e7",
    "4a59b2e203a312cb6ce44b282de26963974b387064c009a71f13f17fd941d106",
)


def dc_ac_maxima_counterexample() -> tuple[float, float]:
    """Active transfer limits in pu, X=1 and angle limited to 30 degrees."""
    return pi / 6, 1.04**2 * sin(pi / 6)


def parallel_line_counterexample() -> tuple[float, float]:
    """One-line end MVA in pu and required active power per parallel circuit."""
    return 2 * sin(pi / 12), .5 / 2


def _matched_case() -> tuple[str, str] | None:
    try:
        import andes
        raw, dyr = (andes.get_case(f"ieee14/ieee14.{ext}") for ext in ("raw", "dyr"))
        if tuple(sha256(Path(p).read_bytes()).hexdigest() for p in (raw, dyr)) == ANDES_HASHES:
            return raw, dyr
    except (ImportError, AttributeError, OSError):
        pass
    return None


@dataclass(frozen=True)
class _Table:
    pd: tuple[float, ...]
    qd: tuple[float, ...]
    shunts: tuple[tuple[int, int], ...]
    transformers: tuple[tuple[int, int, float, float], ...]
    pmin: tuple[float, ...]
    pmax: tuple[float, ...]
    qmin: tuple[float, ...]
    qmax: tuple[float, ...]


_NATIVE = _Table(
    (0, 21.7, 94.2, 47.8, 7.6, 11.2, 0, 0, 29.5, 9, 3.5, 6.1, 13.5, 14.9),
    (0, 12.7, 19, -3.9, 1.6, 7.5, 0, 0, 16.6, 5.8, 1.8, 1.6, 5.8, 5),
    ((9, 19),),
    ((4, 7, .20912, .978), (4, 9, .55618, .969),
     (5, 6, .25202, .932), (7, 8, .17615, 1.)),
    (0,) * 5, (332.4, 140, 100, 100, 100), (0, -40, 0, -6, -6), (10, 50, 40, 24, 24),
)
_RAW = _Table(
    (0, 21.7, 50, 47.8, 7.6, 15, 0, 0, 29.5, 9, 3.5, 6.1, 13.5, 20),
    (0, 12.7, 25, 10, 1.6, 7.5, 0, 0, 16.6, 5.8, 1.8, 1.6, 5.8, 7),
    ((9, 19), (14, 15)),
    ((4, 7, .20912, .99677), (4, 9, .55618, .99677),
     (6, 5, .25202, .99677), (8, 7, .17615, .99677)),
    (50, 10, 10, 10, 10), (200, 50, 50, 50, 50),
    (-50, -40, -10, -6, -6), (100, 15, 15, 10, 10),
)


@dataclass(frozen=True)
class _Network:
    ybus: np.ndarray
    ends: np.ndarray
    stamps: np.ndarray
    ratings: np.ndarray
    outage: int | None
    parallel: int | None
    shunt: tuple[int, float] | None

    def flows(self, v):
        terminals = v[self.ends]
        currents = (self.stamps @ terminals[:, :, None]).squeeze(-1)
        return BASE * terminals * currents.conj()


def _immutable(array):
    """Back shared arrays with immutable bytes, including views of their data."""
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@cache
def _network_template(table, parallel, outage):
    # Keep the two circuits distinct for both-end constraints and outages.
    edges = [(*line, 1.) for line in LINES]
    edges.extend((i, j, 0., x, 0., t) for i, j, x, t in table.transformers)
    ratings = RATINGS
    if parallel is not None:
        edges.append(edges[parallel])
        ratings = (*ratings, ratings[parallel])
    i, j, r, x, b, t = np.array(edges).T
    ends = np.column_stack((i, j)).astype(int) - 1
    y = 1 / (r + 1j*x)
    half = y + .5j*b
    stamps = np.array([[half / t**2, -y / t], [-y / t, half]]).transpose(2, 0, 1)
    if outage is not None:
        if outage not in OUTAGES and not (outage == 16 and parallel is not None):
            raise ValueError("invalid line outage")
        stamps[outage if outage < 16 else -1] = 0
    ybus = np.zeros((14, 14), complex)
    np.add.at(ybus, (ends[:, :, None], ends[:, None, :]), stamps)
    for bus, size in table.shunts:
        ybus[bus-1, bus-1] += 1j * size / BASE
    reached = np.arange(14) == 0
    for _ in range(13):
        reached |= (ybus[reached] != 0).any(axis=0)
        if reached.all():
            break
    else:
        raise ArithmeticError("islanded network")
    return _Network(_immutable(ybus), _immutable(ends), _immutable(stamps),
                    _immutable(np.array(ratings)), outage, parallel, None)


def _network(table, parallel, shunt, outage):
    net = _network_template(table, parallel, outage)
    if shunt is None:
        return net
    # A candidate capacitor changes just one diagonal, never the topology.
    bus, size = shunt
    ybus = net.ybus.copy()
    ybus[bus-1, bus-1] += 1j * size / BASE
    return replace(net, ybus=_immutable(ybus), shunt=shunt)


@cache
def _cut_matrices(table):
    """Topology only. Load and dispatch dependent separation stays in the arm."""
    sets = ((np.arange(1, 2**14 - 1)[:, None] >> np.arange(14)) & 1).astype(bool)
    i, j = np.array([(i-1, j-1) for i, j, *_ in (*LINES, *table.transformers)]).T
    crossing = sets[:, i] != sets[:, j]
    return _immutable(sets), _immutable(crossing), _immutable(crossing @ RATINGS)


@dataclass
class PowerFlow:
    network: _Network
    voltage: np.ndarray
    pg: np.ndarray
    qg: np.ndarray
    flows: np.ndarray
    mismatch: float
    vset: np.ndarray
    limits: np.ndarray  # -1 at Qmin, +1 at Qmax, 0 regulating
    mu: float
    switches: tuple[tuple[float, int, int], ...]


@dataclass
class LoadingMargin:
    point: PowerFlow
    first_limit: str | None = None
    fold_mu: float | None = None

    @property
    def secure(self):
        return self.first_limit is None and self.fold_mu is None and self.point.mu >= .05


_MU = np.eye(29)[-1]


class _PowerEquations:
    """Polar Newton system. Bus 1 fixes angle even when its Q hits a stop.

    State = 13 angles, 14 magnitudes, distributed generation increment,
    mu. The last equation fixes mu or defines a pseudo-arclength plane.
    """

    def __init__(self, table, network, demand, vset, pg, participation):
        self.net = network
        self.demand = demand
        self.vset = vset
        self.p0 = pg / BASE
        self.participation = participation
        self.qlo = np.array(table.qmin) / BASE
        self.qhi = np.array(table.qmax) / BASE
        self.limits = np.zeros(5, dtype=int)
        self.events = []

    def equations(self, state):
        vm = state[13:27]
        if not (.3 < vm.min() and vm.max() < 1.7):
            raise ArithmeticError("Newton left high-voltage region")
        v = vm * np.exp(1j * np.r_[0., state[:13]])
        power = v * (self.net.ybus @ v).conj()
        gen = power + (1 + state[-1]) * self.demand
        pg = self.p0 + self.participation * state[-2]
        qg = gen[GEN].imag
        pv = self.limits == 0
        residual = np.concatenate((gen.real, gen.imag))
        residual[GEN] -= pg
        residual[14 + GEN] = np.where(
            pv, vm[GEN] - self.vset,
            qg - np.where(self.limits > 0, self.qhi, self.qlo),
        )
        # dS/dtheta and dS/d|V| include the sending-bus factor.
        cross = v[:, None] * (self.net.ybus * v).conj()
        diag = np.diag(power)
        da = 1j * (diag - cross)
        dv = (diag + cross) / vm
        jac = np.zeros((29, 29))
        jac[:14, :13], jac[14:28, :13] = da.real[:, 1:], da.imag[:, 1:]
        jac[:14, 13:27], jac[14:28, 13:27] = dv.real, dv.imag
        jac[GEN, -2] = -self.participation
        jac[:14, -1], jac[14:28, -1] = self.demand.real, self.demand.imag
        reg = GEN[pv]
        jac[14 + reg] = 0
        jac[14 + reg, 13 + reg] = 1
        return residual, jac, v, pg, qg

    def correct(self, guess, normal):
        state = guess.copy()
        for _ in range(16):
            residual, jac, v, pg, qg = self.equations(state)
            jac[-1] = normal
            rhs = np.append(residual, normal @ (state - guess))
            mismatch = float(np.max(abs(rhs)))
            if mismatch < 2e-11:
                point = PowerFlow(self.net, v, BASE * pg, BASE * qg, self.net.flows(v),
                                  mismatch, self.vset, self.limits.copy(), float(state[-1]),
                                  tuple(self.events))
                return state, point, jac
            state -= np.linalg.solve(jac, rhs)
        raise ArithmeticError("Newton did not converge")

    def switch(self, point):
        """Return a violated Q or voltage complementarity condition."""
        dv = abs(point.voltage[GEN]) - self.vset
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
        self.events.append((mu, GEN_BUSES[i], side))

    def solve(self):
        state = np.zeros(29)
        state[13:27] = 1.
        state[13 + GEN] = self.vset
        for _ in range(16):
            state, point, _ = self.correct(state, _MU)
            change = self.switch(point)
            if change is None:
                return point
            self.apply(0., change)
        raise ArithmeticError("unresolved PV/PQ switches")


def _slacks(table, pf):
    v = abs(pf.voltage)
    return np.concatenate((v - .90, VMAX - v, (pf.pg - table.pmin) / BASE,
                           (table.pmax - pf.pg) / BASE,
                           (pf.network.ratings - abs(pf.flows).max(axis=1)) / BASE))


def _limit(table, pf):
    gaps = _slacks(table, pf)
    if gaps.min() >= -1e-9:
        return None
    i = int(gaps.argmin())
    if i < 28:
        return f"V{'min' if i < 14 else 'max'} bus {i % 14 + 1}"
    if i < 38:
        return f"P{'min' if i < 33 else 'max'} bus {GEN_BUSES[(i-28) % 5]}"
    return f"MVA branch {i-38}"


def _tangent(jac):
    direction = np.linalg.solve(jac, _MU)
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
    normal = _MU
    for _ in range(64):
        jac = eq.equations(state)[1]
        jac[-1] = normal
        tangent = _tangent(jac)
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
            fold = _tangent(jac)[-1] <= 0
            if end.mu >= .05 and not fold:
                target = trial.copy()
                target[-1] = .05
                _, final, _ = eq.correct(target, _MU)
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
            trial, end, _ = eq.correct(trial, _MU)
        elif limit:
            return LoadingMargin(end, limit)
        elif fold:
            return LoadingMargin(end, fold_mu=end.mu)
        state, pf, normal = trial, end, tangent
    raise ArithmeticError("continuation step budget exhausted")


@dataclass
class DAEPencil:
    fx: np.ndarray
    fy: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    mass: np.ndarray

    def reduced(self):
        if np.linalg.cond(self.gy) > 1e10:
            raise ArithmeticError("ill-conditioned algebraic Jacobian")
        return (self.fx - self.fy @ np.linalg.solve(self.gy, self.gx)) / self.mass[:, None]


def _native_pencil(pf, demand, multipliers, constant_pq):
    """One-axis generators behind transient reactance, reinitialized at PF.

    Pm = Pe, Efd = E' + (Xd-X') Id, Vref = |Vg| + Efd/Ka. The AVR is
    biased at the actual terminal voltage after Q switching. The Q limits
    are steady-state constraints. Rotor angles and network phasors are in
    the first rotor's frame (one rotational symmetry, all five speeds).
    Native assumptions: D=7 pu, Xd=1.8, X'=0.6, T'd=6.5 s, Ka=50,
    Ta=.03 s. Speed PSS = 20 * m * 5s/(1+5s) * (1+.23s)/(1+.025s).
    """
    xd, xp = 1.8, .6
    v = pf.voltage
    current = ((pf.pg + 1j * pf.qg) / (BASE * v[GEN])).conj()
    emf = v[GEN] + 1j * xp * current
    rotation = (emf[0] / abs(emf[0])).conjugate()
    v, emf, current = v * rotation, emf * rotation, current * rotation
    unit = emf / abs(emf)

    # Differentiate on the identity basis of [x, Re V, Im V]. Algebraic
    # variables are all 28 network coordinates, including generator buses.
    eye = np.eye(25 + 28)
    delta = np.vstack((np.zeros(53), eye[:4]))
    speed, eq, field = eye[4:9], eye[9:14], eye[14:19]
    wash, lag = eye[19:22], eye[22:25]
    dv = eye[25:39] + 1j * eye[39:]
    de = unit[:, None] * eq + 1j * emf[:, None] * delta
    di = (de - dv[GEN]) / (1j * xp)
    did = -((di - 1j * current[:, None] * delta) * unit.conj()[:, None]).imag
    dpe = (dv[GEN] * current.conj()[:, None] + v[GEN, None] * di.conj()).real
    dvm = ((v[GEN].conj() / abs(v[GEN]))[:, None] * dv[GEN]).real
    highpass = speed[:3] - wash
    ratio = .23 / .025
    pss = 20 * np.asarray(multipliers)[:, None] * (ratio * highpass + (1 - ratio) * lag)
    avr = -50 * dvm - field
    avr[:3] += 50 * pss
    f = np.vstack((2*pi*60 * (speed[1:] - speed[0]), -dpe - 7*speed,
                   field - eq - (xd-xp)*did, avr, highpass, highpass - lag))
    mass = np.r_[np.ones(4), 2*np.array(H), np.full(5, 6.5), np.full(5, .03),
                 np.full(3, 5.), np.full(3, .025)]

    # KCL. Default load is an impedance matched at this equilibrium.
    # For the constant-PQ audit differentiate conj(S / V) instead.
    kcl = pf.network.ybus @ dv
    if constant_pq:
        kcl -= ((demand / v**2)[:, None] * dv).conj()
    else:
        kcl += (demand.conj() / abs(v)**2)[:, None] * dv
    kcl[GEN] -= di
    g = np.vstack((kcl.real, kcl.imag))
    return DAEPencil(f[:, :25], f[:, 25:], g[:, :25], g[:, 25:], mass)


def _andes_modes(paths, pf, scale, multipliers, constant_pq):
    """Initialize the matched GENROU, governor, exciter and PSS equations."""
    import andes

    raw, dyr = paths
    ss = andes.load(raw, addfile=dyr, setup=False, no_output=True, default_config=True)
    net = pf.network
    if net.shunt:
        bus, size = net.shunt
        ss.add("Shunt", bus=bus, Sn=BASE, Vn=69 if bus <= 5 else 138, b=size/BASE)
    # Aggregate identical stamps only in the dynamic network. Thermal
    # checks always use the separate terminal powers of both circuits.
    for k in OUTAGES:
        count = 1 + int(net.parallel == k and net.outage != 16) - int(net.outage == k)
        if count == 0:
            ss.Line.u.v[k] = 0
        elif count == 2:
            ss.Line.r.v[k] /= 2
            ss.Line.x.v[k] /= 2
            ss.Line.b.v[k] *= 2
    ss.PQ.config.pq2z = 0
    ss.PQ.vcmp.enable = False
    if constant_pq:
        ss.PQ.config.p2p = ss.PQ.config.q2q = 1.
        ss.PQ.config.p2z = ss.PQ.config.q2z = 0.
    ss.setup()
    ss.PQ.p0.v[:] *= scale
    ss.PQ.q0.v[:] *= scale
    ss.Slack.v0.v[:] = abs(pf.voltage[0])
    ss.PV.v0.v[:] = abs(pf.voltage[GEN[1:]])
    ss.PV.p0.v[:] = pf.pg[1:] / BASE
    ss.ST2CUT.K1.v[:] *= multipliers[:2]
    ss.ST2CUT.K2.v[:] *= multipliers[:2]
    ss.IEEEST.KS.v[:] *= multipliers[2]
    ss.PFlow.config.tol = 1e-10
    ss.PFlow.run()
    v = ss.Bus.v.v * np.exp(1j * ss.Bus.a.v)
    if not ss.PFlow.converged or not np.allclose(v, pf.voltage, rtol=0., atol=1e-7):
        raise ArithmeticError("ANDES equilibrium mismatch")
    ss.TDS.init()
    if not ss.TDS.test_ok:
        raise ArithmeticError("DYR initialization failed")
    ss.j_update(models=ss.exist.pflow_tds)
    # ANDES folds zero time constants into G before the Schur complement.
    modes = np.linalg.eigvals(np.asarray(ss.EIG.calc_As()))
    k = abs(modes).argmin()
    if abs(modes[k]) > 1e-6:
        raise ArithmeticError("missing common rotor-angle mode")
    return np.delete(modes, k)


@dataclass
class Damping:
    modes: np.ndarray
    min_zeta: float
    bad_modes: tuple[complex, ...]

    @property
    def stable(self):
        return not self.bad_modes


def _screen(modes):
    if not np.isfinite(modes).all():
        raise ArithmeticError("nonfinite physical eigenvalue")
    freq = abs(modes.imag) / (2*pi)
    band = (.1 <= freq) & (freq <= 3.)
    zeta = -modes[band].real / abs(modes[band])
    bad = modes.real >= 0
    bad[band] |= zeta < .05
    return Damping(modes, float(zeta.min(initial=1.)), tuple(map(complex, modes[bad])))


@dataclass(frozen=True)
class GridInstance:
    load_scale: float = 1.
    instance_id: str = "grid-reference"

    def __post_init__(self):
        # Use one binary64 scale for the simulator, proof scopes and bounds.
        # Rebuild nested NumPy fractions before any comparisons or arithmetic.
        try:
            scale = float(_exact(self.load_scale))
        except OverflowError as exc:
            raise ValueError("load scale must be in [0.90, 1.10]") from exc
        if not .9 <= scale <= 1.1:
            raise ValueError("load scale must be in [0.90, 1.10]")
        object.__setattr__(self, "load_scale", scale)


def generate_instances(split: str, n: int, seed: int) -> list[GridInstance]:
    rng = np.random.default_rng([seed, *b"arena3_grid", *split.encode()])
    return [GridInstance(float(v), f"grid-{split}-{seed}-{i}")
            for i, v in enumerate(rng.uniform(.9, 1.1, n))]


def _down(exact):
    value = float(exact)
    return nextafter(value, -np.inf) if value > exact else value


@cache
def _init_highs():
    # Use the same thread limit as the runner for standalone arena clients.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected: .*threads.*",
                                OptimizeWarning)
        result = linprog([1.], bounds=[(0, 1)], method="highs", options={"threads": 1})
    if not result.success:
        raise RuntimeError(f"Cannot initialize HiGHS: {result.message}")


def _copper_plate(lo, hi, demand, kit):
    """Total generation >= load, for every passive layout, including none.

    A tangent at a proposed dispatch underestimates each quadratic by
    (P - t)^2/100. The fixed last coordinate includes the constant exactly.
    HiGHS only proposes a multiplier. Box residuals cover nonstationarity.
    """
    lo, hi = list(map(_exact, lo)), list(map(_exact, hi))
    demand, kit = _exact(demand), _exact(kit)
    t = list(lo)
    t[0] = max(lo[0], min(hi[0], demand - sum(lo[1:])))
    c = [b + a/50 for b, a in zip(B, t)] + [kit - sum(a*a for a in t)/100]
    g = [1]*5 + [0]
    ell, upper = [*lo, 1], [*hi, 1]
    _init_highs()
    result = linprog(np.array(c, float), A_ub=[np.negative(g)], b_ub=[-float(demand)],
                     bounds=np.array([ell, upper], float).T, method="highs")
    dual = -float(result.ineqlin.marginals[0]) if result.success else 0.
    if not isfinite(dual) or dual < 0:
        dual = 0.
    checked = verified_conic_lower_bound(c, [], [], [g], [demand], ell, upper, [], [dual])
    if not checked["valid"]:
        return BoxBound(0., CertStatus.VERIFIED, "nonnegative costs")
    bound = -checked["lower_bound"]
    residual = max(abs(float(a) - dual) for a in c[:-1])
    return BoxBound(bound, CertStatus.VERIFIED, "passive copper plate, exact tangent LP dual",
                    (nextafter(bound, -np.inf), bound), residual,
                    f"dual={dual!r}, kit >= {kit}, cost >= {checked['lower_bound_exact']}")


_CLASSES = {f"P2={p2},P3={p3}": (p2, p3) for p2, p3 in product((25, 45), repeat=2)}
_LO = np.array([10., 10.] + [.98]*5)
_HI = np.array([50., 50.] + [1.05]*5)
_START = (50., 44., 1.04, 1.04, 1.03, 1.04, 1.04)
# Leave room for an indivisible native contingency or subset scan to finish.
_CPU_MARGIN = .02
Observation = tuple[Candidate, EvalResult]


class _Scoped:
    """Make the grid proof identity write-once on the mutable core records."""

    def __setattr__(self, name, value):
        if name == "scope_fingerprint" and name in vars(self):
            raise FrozenInstanceError("cannot change a proof scope")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name == "scope_fingerprint":
            raise FrozenInstanceError("cannot delete a proof scope")
        super().__delattr__(name)


class _GridBox(_Scoped, BoxSpec):
    pass


class _GridRow(_Scoped, ResourceCutRow):
    pass


class GridArena:
    """Call prewarm() before a timed arm when using the engine directly."""

    arena_id = "3"
    units = "USD/h"
    no_solution_floor = -50_000.

    def __init__(self, instance: GridInstance = GridInstance(), *, backend: str = "native",
                 zero_existing_charge: bool = False, stock_controls_fixed: bool = False,
                 constant_pq_dynamics: bool = False, cold_start: bool = False):
        if backend not in ("auto", "native", "andes"):
            raise ValueError("unknown grid backend")
        self.paths = None if backend == "native" else _matched_case()
        if backend == "andes" and not self.paths:
            raise ValueError("verified ANDES IEEE14 RAW/DYR pair unavailable")
        self.backend = "andes" if self.paths else "native"
        self.model_version = "andes_ieee14_raw_dyr" if self.paths else "native_ieee14_5gen_dae"
        self.table = _RAW if self.paths else _NATIVE
        self.instance = instance
        self.zero_existing_charge = zero_existing_charge
        self.stock_controls_fixed = stock_controls_fixed
        self.constant_pq_dynamics = constant_pq_dynamics
        self.cold_start = cold_start
        self.demand = (np.array(self.table.pd) + 1j*np.array(self.table.qd)) * instance.load_scale / BASE
        # Table entries are exact decimal MW. The sampled scale is binary64.
        scale = _exact(instance.load_scale)
        self._mw = tuple(Fraction(str(p)) * scale for p in self.table.pd)
        patterns = [()] if stock_controls_fixed else [
            tuple(k for k, enabled in zip(PSS, flags) if enabled)
            for flags in product((False, True), repeat=3)
        ]
        self.supports = tuple(pss + cap + line
                              for pss in patterns
                              for cap in [(), *((k,) for k in CAP.values())]
                              for line in [(), *((k,) for k in COPY)])
        self._legal = frozenset(self.supports)
        self._scopes = {}
        for box_id, (p2, p3) in _CLASSES.items():
            scope = (self.model_version, self.backend, str(scale),
                     p2, p3, zero_existing_charge, stock_controls_fixed, box_id, self.supports)
            self._scopes[box_id] = sha256(dumps(scope, separators=(",", ":")).encode()).hexdigest()
        self._separation_cache: dict[str, tuple[ResourceCutRow, ...]] = {}

    def reset_proof_cache(self) -> None:
        """Discard dispatch-specific rows while retaining prewarmed grid data."""
        self._separation_cache.clear()

    def prewarm(self) -> None:
        """Initialize HiGHS and all fixed grid data before timed search."""
        _init_highs()
        for parallel in (None, *OUTAGES):
            for outage in (None, *OUTAGES):
                _network_template(self.table, parallel, outage)
            if parallel is not None:
                _network_template(self.table, parallel, 16)
        # All arms share immutable bus-set matrices before timing. Each pays for dispatch-dependent _separate.
        _cut_matrices(self.table)

    def get_boxes(self) -> list[BoxSpec]:
        return [_GridBox(k, k, 0., CertStatus.VERIFIED, self.supports,
                         metadata={"p2": p2, "p3": p3, "model_version": self.model_version},
                         scope_fingerprint=self._scopes[k])
                for k, (p2, p3) in _CLASSES.items()]

    def candidate(self, p2=45, p3=45, p6=50., p8=44., vset=_START[2:],
                  pss=STOCK, shunt=None, parallel=None) -> Candidate:
        """Construct a legal design. Shunt is (bus, MVAr), parallel indexes LINES."""
        if (p2, p3) not in _CLASSES.values() or len(pss) != 3:
            raise ValueError("invalid dispatch class or PSS vector")
        if self.stock_controls_fixed and tuple(pss) != STOCK:
            raise ValueError("stock controls are fixed")
        z = {} if self.stock_controls_fixed else {k: a for k, a in zip(PSS, pss) if a}
        if shunt is not None:
            if shunt[0] not in CAP:
                raise ValueError("capacitors require a PQ load bus")
            z[CAP[shunt[0]]] = shunt[1]
        if parallel is not None:
            if parallel not in OUTAGES:
                raise ValueError("only non-transformer lines may be copied")
            z[COPY[parallel]] = 1.
        candidate = Candidate(f"P2={int(p2)},P3={int(p3)}", tuple(z), (p6, p8, *vset), z)
        self._check(candidate)
        return candidate

    def _check(self, c):
        if (c.box_id not in _CLASSES or c.support not in self._legal or set(c.support) != c.z.keys()
                or len(c.x) != 7 or not np.all((_LO <= c.x) & (c.x <= _HI))):
            raise ValueError("illegal grid design")
        for k, v in c.z.items():
            sizes = (.5, 1., 1.5) if k in PSS else (1.,) if k in COPY else (5., 10.)
            if v not in sizes:
                raise ValueError(f"invalid device size for {k}")

    def is_legal_candidate(self, candidate: Candidate) -> bool:
        try:
            self._check(candidate)
        except (ValueError, TypeError, OverflowError):
            return False
        return True

    def _pss(self, c):
        return STOCK if self.stock_controls_fixed else tuple(c.z.get(k, 0.) for k in PSS)

    def _charge(self, support, z=None):
        fee = 0 if self.zero_existing_charge else 2
        cost = 3*fee if self.stock_controls_fixed else 0
        for k in support:
            if k in PSS:
                cost += fee
            elif k in COPY:
                cost += 40
            else:
                cost += 5 if z is None else int(z[k])
        return cost

    def sample_candidate(self, box: BoxSpec, support: Support, rng: Generator,
                         ranking_hint: dict[str, float] | None = None) -> Candidate:
        z = {}
        for k in support:
            if k in PSS:
                z[k] = float(rng.choice((.5, 1., 1.5)))
            elif k in COPY:
                z[k] = 1.
            else:
                z[k] = float(rng.choice((5, 10)))
        return Candidate(box.box_id, support, tuple(map(float, rng.uniform(_LO, _HI))), z)

    def power_flow(self, candidate: Candidate, outage: int | None = None) -> PowerFlow:
        self._check(candidate)
        parallel = next((i for i, k in enumerate(COPY) if k in candidate.z), None)
        shunt = next(((i, candidate.z[k]) for i, k in CAP.items() if k in candidate.z), None)
        network = _network(self.table, parallel, shunt, outage)
        pg = np.array([0., *_CLASSES[candidate.box_id], *candidate.x[:2]])
        return _PowerEquations(self.table, network, self.demand, np.array(candidate.x[2:]),
                               pg, np.array([1., 0., 0., 0., 0.])).solve()

    def continuation(self, pf: PowerFlow) -> LoadingMargin:
        return _continue(self.table, self.demand, pf)

    def linearize(self, candidate: Candidate, pf: PowerFlow) -> DAEPencil:
        if self.paths:
            raise ValueError("use damping() for the ANDES DYR pencil")
        return _native_pencil(pf, self.demand, self._pss(candidate), self.constant_pq_dynamics)

    def damping(self, candidate: Candidate, pf: PowerFlow) -> Damping:
        # At an exact Q switching boundary the two adjacent regulator
        # regimes need not share a linearization. Abstain there.
        vgap = abs(abs(pf.voltage[GEN]) - pf.vset)
        qgap = np.minimum(pf.qg - self.table.qmin, self.table.qmax - pf.qg)
        if np.any((vgap <= 1e-9) & (qgap <= 1e-7)):
            raise ArithmeticError("ambiguous PV/PQ boundary")
        if self.paths:
            modes = _andes_modes(self.paths, pf, self.instance.load_scale,
                                 self._pss(candidate), self.constant_pq_dynamics)
        else:
            modes = np.linalg.eigvals(self.linearize(candidate, pf).reduced())
        return _screen(modes)

    def _bounds(self, box_id):
        p2, p3 = _CLASSES[box_id]
        return ([Fraction(str(a)) for a in (self.table.pmin[0], p2, p3, 10, 10)],
                [Fraction(str(a)) for a in (self.table.pmax[0], p2, p3, 50, 50)])

    def _matches_box(self, box: BoxSpec) -> bool:
        # A matching box/row pair may itself have come from another arena.
        schedule = box.metadata.get("p2"), box.metadata.get("p3")
        return (box.box_id in self._scopes and box.scope_fingerprint == self._scopes[box.box_id]
                and box.supports == self.supports and schedule == _CLASSES[box.box_id]
                and box.metadata.get("model_version") == self.model_version)

    def _survivors(self, box: BoxSpec, supports: Iterable[Support],
                   resource_rows: Sequence[ResourceCutRow]) -> Iterable[Support]:
        """Use only supplied proofs. Exact exclusions can beat a rounded-down RHS."""
        excluded = set()
        rows = []
        if self._matches_box(box):
            for row in resource_rows:
                if (row.box_id != box.box_id or row.scope_fingerprint != box.scope_fingerprint
                        or row.status != CertStatus.VERIFIED):
                    continue
                excluded.update(row.excluded_supports)
                rhs = _exact(row.rhs)
                if rhs > 0:
                    rows.append(({k: _exact(v) for k, v in row.coeffs.items()}, rhs))
        for s in supports:
            if s not in excluded and all(sum(c.get(k, 0) for k in s) >= rhs for c, rhs in rows):
                yield s

    def support_bound(self, box: BoxSpec, support: Support,
                      resource_rows: Sequence[ResourceCutRow]) -> BoxBound | None:
        if not self._matches_box(box) or support not in self._legal:
            return None
        if support not in self._survivors(box, (support,), resource_rows):
            return BoxBound(-inf, CertStatus.VERIFIED, "verified N-1 / cross-contingency cut")
        return _copper_plate(*self._bounds(box.box_id), sum(self._mw), self._charge(support))

    def compute_box_bound(self, box: BoxSpec, resource_rows: Sequence[ResourceCutRow],
                          rng: Generator) -> BoxBound:
        # All sizes on an enabled PSS have the same price and the minimum
        # legal capacitor costs 5. Never separate new rows in a bound solve.
        live = self._survivors(box, box.supports, resource_rows)
        kit = min(map(self._charge, live), default=None)
        if kit is None:
            return BoxBound(-inf, CertStatus.VERIFIED, "empty verified N-1 cover")
        return _copper_plate(*self._bounds(box.box_id), sum(self._mw), kit)

    def prove_resource_rows(self, candidate: Candidate, cert: ViolationCert
                            ) -> tuple[ResourceCutRow, ...]:
        if cert.box_id != candidate.box_id or cert.support != candidate.support:
            return ()
        scope = self._scopes[candidate.box_id]
        cached = self._separation_cache.get(scope)
        if cached is None:
            rows = self._separate(candidate.box_id)
            self._separation_cache[scope] = rows
        else:
            rows = cached
        # Keep mutable core records private. A hit incurs no new separation CPU.
        return tuple(replace(row, coeffs=row.coeffs.copy(), scope_meta=row.scope_meta.copy(),
                             proof_sec=row.proof_sec if cached is None else 0.)
                     for row in rows)

    def _cross_contingency_excluded(self, box_id: str) -> tuple[Support, ...]:
        """Combine two single outages through the unchanged preventive P8."""
        if self.paths is not None:
            return ()
        assert self.table is _NATIVE and BASE == 100 and GEN_BUSES == (1, 2, 3, 6, 8)
        assert len(LINES) == 16 and {0, 10} <= set(OUTAGES)
        edges = [(i, j) for i, j, *_ in (*LINES, *_NATIVE.transformers)]
        assert [e for e in edges if 1 in e] == [(1, 2), (1, 5)]
        assert LINES[0][:2] == (1, 2) and LINES[1][:3] == (1, 5, .05403)
        assert LINES[10][:3] == (7, 9, 0) and _NATIVE.transformers[0][:2] == (4, 7)
        assert [e for e in edges if len({7, 8}.intersection(e)) == 1] == [(7, 9), (4, 7)]
        assert [e[:2] for e in _NATIVE.transformers if 8 in e[:2]] == [(7, 8)]
        assert all(8 not in e[:2] for e in LINES)
        assert all(r >= 0 for _, _, r, *_ in LINES)
        assert self._mw[0] == self._mw[6] == self._mw[7] == 0
        assert COPY == tuple(f"line{i}-{j}" for i, j, *_ in LINES)
        assert all(sum(k in COPY for k in s) <= 1 for s in self.supports)

        # Fixed and switchable shunts have G=0. PSS settings enter only
        # the dynamic pencil. Neither supplies MW to the preventive balance.
        net = _network_template(self.table, None, None)
        conductance = np.zeros_like(net.ybus.real)
        np.add.at(conductance, (net.ends[:, :, None], net.ends[:, None, :]), net.stamps.real)
        assert np.array_equal(net.ybus.real, conductance)
        assert all(np.array_equal(_network(self.table, None, (bus, size), None).ybus.real,
                                  conductance) for bus in CAP for size in (5, 10))

        # Trip 1-2. At sending power p the series loss on 1-5 is at
        # least r*p²/(BASE*Vmax²). The delivered upper bound increases
        # up to 100 MW. With either copy, sum the two surviving ratings.
        vmax = Fraction(str(VMAX))
        assert vmax == Fraction(11, 10) and RATINGS[:2] == (100, 100)
        assert Fraction(str(LINES[1][2])) == Fraction(5403, 100000)
        loss_factor = Fraction(5403, 100000) / (100 * Fraction(11, 10)**2)
        assert 2 * loss_factor * 100 < 1 and 100 - loss_factor * 100**2 < 96
        assert all(RATINGS[1] + RATINGS[k] == 200 == 96 + 104 for k in (0, 1))

        # Separately trip 7-9. The lossless 7-8 transformer and zero
        # local demand force P8 through 4-7 unless 7-9 was copied.
        assert RATINGS[16] == 20
        assert tuple(map(_exact, _HI[:2])) == (50, 50) == tuple(self._bounds(box_id)[1][3:])
        assert RATINGS[16] + 30 == 50 and 96 + 50 + RATINGS[16] == 166
        demand = sum(map(_exact, self._mw))
        assert demand == 259 * _exact(self.instance.load_scale)
        p2, p3 = _CLASSES[box_id]
        excluded = []
        for s in self.supports:
            remote = int("line1-2" in s or "line1-5" in s)
            local = int("line7-9" in s)
            if demand > 166 + p2 + p3 + 104 * remote + 30 * local:
                excluded.append(s)
        return tuple(excluded)

    def _separate(self, box_id: str) -> tuple[ResourceCutRow, ...]:
        """Separate over all nonempty proper bus sets in exact integer units.

        This is the unstressed N-1 problem. Nonslack schedules hold through
        outages, P6/P8 may be anywhere in their boxes, and the slack can
        reach nameplate. The extra circuit can survive its original's trip.
        Tripping the extra circuit leaves precisely the existing network.
        """
        start = process_time()
        scope = self._scopes[box_id]
        sets, crossing, capacity = _cut_matrices(self.table)
        caps = map(_exact, self._bounds(box_id)[1])
        net = list(map(_exact, self._mw))
        for i, p in zip(GEN, caps):
            net[i] -= p
        # The binary load scale can give a denominator above 2**53. Keep
        # even intermediate products as Python integers, never int64 MW.
        den = lcm(*(x.denominator for x in net))
        injections = np.array([int(x * den) for x in net], dtype=object)
        gap = sets @ injections - capacity.astype(object) * den
        rows = []
        for e in (*OUTAGES, 16):
            deficit = gap.copy()
            if e < 16:
                deficit[crossing[:, e]] += RATINGS[e] * den
            r = int(deficit.argmax())
            buses = tuple(int(k)+1 for k in np.flatnonzero(sets[r]))
            rhs = Fraction(int(deficit[r]), den)
            coeffs = {COPY[k]: RATINGS[k] for k in OUTAGES if crossing[r, k] and e < 16}
            # Compare exact MW before rounding the reported RHS. A copy of
            # the tripped original still crosses, but outage 16 removes it.
            excluded = tuple(s for s in self.supports
                             if sum(coeffs.get(k, 0) for k in s) < rhs) if rhs > 0 else ()
            rows.append(_GridRow(
                f"{scope}:out={e}:R={buses}", box_id,
                _down(1 - rhs), coeffs, _down(rhs), CertStatus.VERIFIED,
                "passive N-1 cut, exact MW balance", process_time() - start,
                f"outage={e}, buses={buses}, exact residual MW={rhs}",
                scope_fingerprint=scope, scope_meta={"outage": e, "buses": buses},
                excluded_supports=excluded,
            ))
            start = process_time()
        if self.paths is None:
            excluded = self._cross_contingency_excluded(box_id)
            rhs = sum(map(_exact, self._mw)) - 166 - sum(_CLASSES[box_id])
            rows.append(_GridRow(
                f"{scope}:cross-contingency", box_id, _down(1 - rhs),
                {"line1-2": 104, "line1-5": 104, "line7-9": 30}, _down(rhs),
                CertStatus.VERIFIED, "native cross-contingency preventive dispatch",
                process_time() - start,
                f"Separate trips of 1-2 and 7-9 share preventive P8. Exact residual MW={rhs}. "
                "Outage 16 trips only the copy, leaving all original circuits online.",
                scope_fingerprint=scope, scope_meta={"outages": (0, 10)},
                excluded_supports=excluded,
            ))
        return tuple(rows)

    def evaluate(self, candidate: Candidate, extract_cert: bool = True, *,
                 _end: float = inf) -> EvalResult:
        start, wall = process_time(), perf_counter()
        self._check(candidate)
        kit = self._charge(candidate.support, candidate.z)
        gross = self.no_solution_floor + kit
        cases, errors, bad = [], [], []
        h_ok = g_ok = True
        worst, severity = None, -1.
        has_copy = any(k in COPY for k in candidate.support)
        for outage in (None, *OUTAGES, *((16,) if has_copy else ())):
            if process_time() >= _end:
                raise _Deadline  # Never return a partially screened design.
            try:
                pf = self.power_flow(candidate, outage)
                if outage is None:
                    gross = -_cost(pf.pg)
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
            h_ok &= bool(slacks.min() >= -1e-9)
            g_ok &= margin.secure and damping.stable
            bad.extend(damping.bad_modes)
            loading = abs(pf.flows).max(axis=1) / pf.network.ratings
            cases.append(dict(outage=outage, mismatch=pf.mismatch, mu=margin.point.mu,
                              first_limit=margin.first_limit, fold_mu=margin.fold_mu,
                              switches=margin.point.switches, min_zeta=damping.min_zeta,
                              alpha=float(damping.modes.real.max()), n_modes=len(damping.modes),
                              min_slack=float(slacks.min()), peak_mva_ratio=float(loading.max())))
            score = max(-slacks.min(), .05 - margin.point.mu,
                        .05 - damping.min_zeta, damping.modes.real.max())
            if score > severity:
                worst, severity = (pf, margin, damping, loading), score

        status = CertStatus.UNKNOWN if errors else CertStatus.NUMERICAL
        extra = dict(model_version=self.model_version, cases=cases, errors=errors,
                     worst_outage=worst[0].network.outage if worst else None)
        if not (h_ok and g_ok):
            # Save the endpoint inputs for deferred routing without repeating
            # the contingency, continuation and modal solves.
            extra.update(mode="unsolved", bad_modes=tuple(bad))
            if worst is not None:
                pf, margin, damping, loading = worst
                extra.update(loading=tuple(map(float, loading)), unstable=not damping.stable,
                             voltage=tuple(map(float, abs(pf.voltage))))
                if not errors:
                    extra["mode"] = margin.first_limit or (
                        "fold" if margin.fold_mu is not None else "damping")
        identity = (self.model_version, self.instance.load_scale, candidate.box_id,
                    candidate.x, sorted(candidate.z.items()), self.constant_pq_dynamics,
                    self.stock_controls_fixed, self.zero_existing_charge)
        key = sha256(repr(identity).encode()).hexdigest()[:20]
        ev = EvalResult(key, gross - kit, gross, kit, h_ok, g_ok, status, extra=extra)
        if extract_cert and not ev.feasible:
            ev.violation_cert = self.extract_violation_cert(candidate, ev)
        ev.wall_sec, ev.cpu_sec = perf_counter() - wall, process_time() - start
        return ev

    def extract_violation_cert(self, candidate: Candidate, ev: EvalResult,
                               derivative_cache: dict | None = None, *,
                               include_scores: bool = True) -> ViolationCert | None:
        """Local stresses guide routing only. They never exclude a support."""
        if ev.feasible:
            return None
        tick = process_time()
        data, scores = ev.extra, {}
        if include_scores and "loading" in data:
            scores.update(zip(COPY, data["loading"]))
            outage = data["worst_outage"]
            if outage in OUTAGES:
                scores[COPY[outage]] += 1.
            scores.update({k: VMAX - data["voltage"][i-1] for i, k in CAP.items()})
            scores.update({k: float(data["unstable"]) for k in PSS})
        return ViolationCert(data["mode"], candidate.box_id, candidate.support, data["bad_modes"],
                             scores, None, (), (), ev.status, process_time() - tick,
                             scope_fingerprint=self._scopes[candidate.box_id])

    def _start(self):
        # Reinforce the export path from machine 8 past the 20 MVA
        # transformer at 4-7. Leave room at 7-8 for reactive power and CPF.
        return self.candidate(pss=STOCK, parallel=10, shunt=(14, 10))

    def warm_start_candidate(self) -> Candidate | None:
        return None if self.cold_start else self._start()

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
                step = rng.normal(-.035, .06, 7) * (_HI - _LO)
                c = replace(incumbent, x=tuple(map(float, np.clip(incumbent.x + step, _LO, _HI))))
            try:
                ev = self.evaluate(c, extract_cert=False, _end=end)
            except _Deadline:
                return
            if ev.feasible and ev.objective > best:
                incumbent, best = c, ev.objective
            yield c, ev

    def _exchange(self, c, rng):
        """Exchange one PSS setting, shunt location/size or parallel circuit."""
        pss = list(self._pss(c))
        shunt = next(((i, c.z[k]) for i, k in CAP.items() if k in c.z), None)
        line = next((i for i, k in enumerate(COPY) if k in c.z), None)
        edit = rng.integers(2 if self.stock_controls_fixed else 5)
        if edit == 0:
            shunt = None if rng.random() < .3 else (int(rng.choice(PQ_BUSES)), int(rng.choice((5, 10))))
        elif edit == 1:
            line = None if rng.random() < .2 else int(rng.choice(OUTAGES))
        else:
            pss[edit-2] = float(rng.choice((0., .5, 1., 1.5)))
        return self.candidate(*_CLASSES[c.box_id], *c.x[:2], c.x[2:], pss, shunt, line)

    def _sqp(self, c, active, reserve, end):
        """Local AC security OPF with shared preventive controls and active outages."""
        cache = {}

        def values(x):
            if process_time() >= end:
                raise _Deadline
            key = tuple(x)
            if key not in cache:
                point = replace(c, x=tuple(map(float, _LO + x*(_HI - _LO))))
                try:
                    flows = []
                    for e in active:
                        if process_time() >= end:
                            raise _Deadline
                        flows.append(self.power_flow(point, e))
                    constraints = np.concatenate([_slacks(self.table, pf) for pf in flows])
                    # Allow extra headroom if a previous continuation stopped
                    # early. Never use this local restriction in a proof.
                    if reserve:
                        for block in constraints.reshape(len(active), -1):
                            block[38:] -= reserve
                    cache[key] = _cost(flows[0].pg) / 1000, constraints
                except (ArithmeticError, np.linalg.LinAlgError):
                    raise _FailedTrial from None
            return cache[key]

        try:
            result = minimize(lambda x: values(x)[0], (c.x - _LO) / (_HI - _LO),
                              bounds=[(0., 1.)]*7, method="SLSQP",
                              constraints={"type": "ineq", "fun": lambda x: values(x)[1]},
                              options={"maxiter": 8, "eps": 1e-5, "ftol": 1e-6})
        except _FailedTrial:
            return c
        return replace(c, x=tuple(map(float, np.clip(_LO + result.x*(_HI - _LO), _LO, _HI))))

    def _active_search(self, c: Candidate, active: list[int | None],
                       end: float) -> Iterable[Observation]:
        """Rescore the start and up to four active-outage SQP proposals in full."""
        reserve = 0.
        try:
            for iteration in range(5):
                if process_time() >= end:
                    return
                ev = self.evaluate(c, extract_cert=False, _end=end)
                if process_time() >= end:
                    return
                yield c, ev
                if iteration == 0:
                    # Only reserve a return margin after a complete observation.
                    # The engine interprets an early None as support exhaustion.
                    end -= _CPU_MARGIN
                # Reserve the last measured rescore cost for the next proposal.
                solve_end = end - ev.cpu_sec
                if ev.status == CertStatus.UNKNOWN or iteration == 4 or process_time() >= solve_end:
                    return
                cases = ev.extra["cases"]
                # Add the most violated missing contingency. Once secure,
                # retain the most nearly binding one for economic redispatch.
                inactive = [s for s in cases if s["outage"] not in active]
                if inactive:
                    critical = min(inactive, key=lambda s: (s["mu"], s["min_slack"]))
                    active.append(critical["outage"])
                if any(s["min_slack"] >= -1e-7 and s["mu"] < .05 for s in cases):
                    reserve = min(.105, reserve + .035)
                if not self.stock_controls_fixed and any(s["min_zeta"] < .05 for s in cases):
                    # Gains may change, but a refinement cannot install absent devices.
                    c = replace(c, z={k: 1.5 if k in PSS else v for k, v in c.z.items()})
                c = self._sqp(c, active, reserve, solve_end)
        except _Deadline:
            return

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
        outages = (*OUTAGES, 16) if any(k in COPY for k in support) else OUTAGES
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

    def run_domain_rival(self, deadline_sec: float, rng: Generator,
                         initial_bounds: dict[str, float]) -> Iterable[Observation]:
        """Start randomly even standalone. Only the engine scores the warm start."""
        end = process_time() + deadline_sec - _CPU_MARGIN
        live = {box.box_id: box.supports for box in self.get_boxes()}
        yield from self._run_rival(end, rng, initial_bounds, live)

    def run_static_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float],
        *, instance_id: str | None = None, seed: int | None = None,
    ) -> Iterable[Observation | DelegateEvent]:
        """Report each timed separation before local search."""
        return self._run_static_rival(deadline_sec, rng, initial_bounds,
                                      instance_id=instance_id, seed=seed)

    def run_static_routed_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float],
        *, instance_id: str | None = None, seed: int | None = None,
    ) -> Iterable[Observation | DelegateEvent]:
        """Rank non-null restart supports while retaining all exchange opportunities."""
        return self._run_static_rival(deadline_sec, rng, initial_bounds,
                                      instance_id=instance_id, seed=seed, routed=True)

    def _run_static_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float],
        *, instance_id: str | None, seed: int | None, routed: bool = False,
    ) -> Iterable[Observation | DelegateEvent]:
        end = process_time() + deadline_sec - _CPU_MARGIN
        live = {}
        for box in self.get_boxes():
            start = process_time()
            if start >= end:
                return
            box_id = box.box_id
            rows = self._separate(box_id)
            proof_sec = process_time() - start
            survivors = tuple(self._survivors(box, box.supports, rows))
            if survivors:
                live[box_id] = survivors
            # Only exclusions validated by _survivors may inherit the local scope.
            excluded = tuple(sorted(set(box.supports).difference(survivors)))
            yield DelegateEvent(proof_sec=proof_sec, resource_rows=rows,
                                excluded_supports={box_id: excluded},
                                box_scopes={box_id: self._scopes[box_id]})
        # Use the charged design only as an exchange center, never as a trial.
        center = None if self.cold_start else self._start()
        base_id = self.arena_id if instance_id is None else instance_id
        base_seed = int(rng.integers(0, 2**31)) if seed is None else seed
        routing = _StaticRouting(self.extract_violation_cert) if routed else None
        for c, ev in self._run_rival(end, rng, initial_bounds, live, center, routing,
                                     restart_key=(base_id, base_seed),
                                     warm_neighbor=instance_id is None and seed is None):
            yield c, ev
            if routing is not None and not ev.feasible:
                yield routing.observe(c, ev, self._scopes[c.box_id])

    def _run_rival(self, end: float, rng: Generator, initial_bounds: dict[str, float],
                   live: dict[str, tuple[Support, ...]],
                   center: Candidate | None = None,
                   routing: _StaticRouting | None = None,
                   *, restart_key: tuple[str, int] | None = None,
                   warm_neighbor: bool = False) -> Iterable[Observation]:
        boxes = sorted((b for b in self.get_boxes() if b.box_id in live),
                       key=lambda b: initial_bounds.get(b.box_id, b.initial_upper_bound), reverse=True)
        by_id = {box.box_id: box for box in boxes}
        restarts = Counter()
        exchange_rng = rng if restart_key is None else np.random.default_rng(rng.integers(2**63))

        def sample(box, support):
            if restart_key is None:
                return self.sample_candidate(box, support, rng)
            key = (box.box_id, support)
            keyed = _keyed_rng(*restart_key, box.box_id, support, restarts[key])
            restarts[key] += 1
            return self.sample_candidate(box, support, keyed)

        best, restart = self.no_solution_floor, 0
        warm = center  # A later exchange could undo the first move.
        exchange = center is not None
        while boxes and process_time() < end:
            c = self._exchange(center, exchange_rng) if exchange else None
            if c is None or c == center or c == warm or c.support not in live.get(c.box_id, ()):
                box = boxes[restart % len(boxes)]
                supports = live[box.box_id]
                support = supports[rng.integers(len(supports))]
                if routing is not None:
                    support = routing.choose(box.box_id, supports, support,
                                             arena=self, box_spec=box)
                c = sample(box, support)
                restart += 1
            elif restart_key is not None and not warm_neighbor:
                # Exchanges select supports. Only standalone calls without a
                # search identity retain the original first warm neighbor.
                c = sample(by_id[c.box_id], c.support)
            warm_neighbor = False
            exchange = not exchange
            if center is None:
                center = c
            for point, ev in self._active_search(c, [None], end):
                if ev.feasible and ev.objective > best:
                    center, best = point, ev.objective
                yield point, ev


def _cost(pg):
    return float((.01 * pg + B) @ pg)


class _Deadline(Exception):
    pass


class _FailedTrial(Exception):
    pass
