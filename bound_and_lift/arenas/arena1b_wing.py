"""Arena 1B. Goland strip wing, two Wagner states per strip and vertical TMDs.

Candidate.x contains three zone gauges. Support strings are the original
free-node numbers, with active entries m_j, omega_j and zeta_j in Candidate.z.
Gauges and TMD parameters are binary64 coordinates. The mass bound and
successful box-wide contour proofs use verified arithmetic. Wing stability
witnesses remain NUMERICAL. Multi-speed aeroelastic Lyapunov certification
is future work.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from json import dumps
from math import inf, isqrt, nextafter, pi
from time import perf_counter, process_time
from typing import Iterator, Sequence

import numpy as np
from numpy.random import Generator
from scipy.linalg import eig
from scipy.optimize import minimize

from ..core import (
    BoxBound, BoxSpec, Candidate, CertStatus, EvalResult, ResourceCutRow, Support,
    ViolationCert,
)
from ..core.interval import S, Z, frac, pi_box, root

L, CHORD, MU, INERTIA, EI, GJ = 6.096, 1.8288, 35.71, 8.64, 9.77e6, 0.99e6
B, A, S_E = CHORD / 2, -0.34, 0.10 * CHORD * MU
WAGNER = ((0.165, 0.0455), (0.335, 0.3))
REQUIREMENTS = (125, 135, 145, 155, 165)
TIP_LIMIT, ALPHA_LIMIT = 0.03, -0.02
NODES = tuple(str(j) for j in range(1, 9))
SUPPORTS = ((),) + tuple((j,) for j in NODES) + tuple(combinations(NODES, 2))
TMD_BOUNDS = ((0.5, 3.0), (30.0, 130.0), (0.03, 0.20))
PARAMETERS = ("m", "omega", "zeta")
ZONE_EDGES = (0, 3, 6, 8)

# The element differences telescope within a zone. Keep decimal SI data
# exact for the dual, including the element length and the displacement cap.
_ELL = Fraction(str(L)) / 8
_ZONES = tuple(zip(ZONE_EDGES, ZONE_EDGES[1:]))
_MASSES = tuple(Fraction(str(MU)) * _ELL * (j - i) for i, j in _ZONES)
_WEIGHTS = tuple(3000 * _ELL**3 * ((8 - i)**3 - (8 - j)**3) / (3 * int(EI))
                 for i, j in _ZONES)
_LIMIT = Fraction(str(TIP_LIMIT))
MASS = np.array(_MASSES, dtype=float)
COMPLIANCE = np.array(_WEIGHTS, dtype=float)


@dataclass(frozen=True)
class WingInstance:
    rho: float = 1.02
    V_req: int = 145
    instance_id: str = "wing-reference"

    def __post_init__(self) -> None:
        object.__setattr__(self, "rho", float(self.rho))
        if not 0.95 <= self.rho <= 1.10 or self.V_req not in REQUIREMENTS:
            raise ValueError("invalid wing density or required speed")
        object.__setattr__(self, "V_req", int(self.V_req))


def generate_instances(split: str, n: int, seed: int) -> list[WingInstance]:
    """Reproducible, independent streams for differently named splits."""
    rng = np.random.default_rng([seed, *b"arena1b_wing", *split.encode()])
    return [WingInstance(float(rng.uniform(0.95, 1.10)), int(rng.choice(REQUIREMENTS)),
                         f"wing-{split}-{seed}-{i}") for i in range(n)]


@dataclass(frozen=True)
class TMD:
    node: int
    m: float
    omega: float
    zeta: float

    def __post_init__(self) -> None:
        if not isinstance(self.node, (int, np.integer)) or str(self.node) not in NODES:
            raise ValueError("expected a free node from 1 to 8")
        object.__setattr__(self, "node", int(self.node))
        for name in PARAMETERS:
            object.__setattr__(self, name, float(getattr(self, name)))
        if not all(
            lo <= x <= hi for x, (lo, hi) in zip(self.parameters, TMD_BOUNDS)
        ):
            raise ValueError("invalid TMD parameters")

    @property
    def parameters(self) -> tuple[float, float, float]:
        return self.m, self.omega, self.zeta


def _gauges(values: Sequence[float]) -> tuple[float, ...]:
    # NumPy can round the comparison limit to the input scalar's precision.
    gauges = tuple(map(float, values))
    if len(gauges) != 3 or not all(0.65 <= t <= 1.35 for t in gauges):
        raise ValueError("expected three legal zone gauges")
    return gauges


def _check_design(gauges: Sequence[float], tmds: Sequence[TMD]) -> tuple[float, ...]:
    if tuple(str(d.node) for d in tmds) not in SUPPORTS:
        raise ValueError("expected at most two distinct nodes in ascending order")
    return _gauges(gauges)


def _static(gauges: Sequence[float]) -> tuple[Fraction, Fraction]:
    """Exact compliance and structural mass at the binary64 gauges."""
    t = tuple(map(Fraction, _gauges(gauges)))
    return sum(a / x for a, x in zip(_WEIGHTS, t)), sum(m * x for m, x in zip(_MASSES, t))


def _devices(candidate: Candidate) -> tuple[TMD, ...]:
    expected = {f"{p}_{j}" for p in PARAMETERS for j in candidate.support}
    if candidate.support not in SUPPORTS or candidate.z.keys() != expected:
        raise ValueError("invalid support or inactive TMD parameters")
    return tuple(TMD(int(j), *(candidate.z[f"{p}_{j}"] for p in PARAMETERS))
                 for j in candidate.support)


def _shapes(x: float, length: float) -> tuple[np.ndarray, np.ndarray]:
    """Plunge and pitch, then curvature and twist rate, on the unit element."""
    h = length
    return (
        np.array([[1-3*x*x+2*x**3, h*x*(1-x)**2, 0, 3*x*x-2*x**3, h*x*x*(x-1), 0],
                  [0, 0, 1-x, 0, 0, x]]),
        np.array([[(12*x-6)/h**2, (6*x-4)/h, 0, (6-12*x)/h**2, (6*x-2)/h, 0],
                  [0, 0, -1/h, 0, 0, 1/h]]),
    )


@lru_cache(maxsize=3)
def _mesh(ne: int, exact: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit-gauge matrices per zone and the midpoint strip interpolation."""
    if ne not in (8, 16):
        raise ValueError("use the 8-element screen or 16-element audit")
    if exact:
        # Independent rational replay for the contour proof. Closed seven-point
        # Newton-Cotes and four-point Gauss both integrate through degree seven.
        length = Fraction(str(L)) / ne
        mu, inertia = Fraction(str(MU)), Fraction(str(INERTIA))
        coupling = mu * Fraction(str(CHORD)) / 10
        weights = (41, 216, 27, 272, 27, 216, 41)
        rule = [(Fraction(i, 6), Fraction(w, 840)) for i, w in enumerate(weights)]
        dtype = object
    else:
        length, mu, inertia, coupling = L / ne, MU, INERTIA, S_E
        rule = [((x + 1) / 2, w / 2) for x, w in zip(*np.polynomial.legendre.leggauss(4))]
        dtype = float
    mass, stiffness = np.zeros((2, 6, 6), dtype=dtype)
    for x, weight in rule:
        N, D = _shapes(x, length)
        mass += weight * length * N.T @ [[mu, coupling], [coupling, inertia]] @ N
        stiffness += weight * length * D.T @ np.diag([int(EI), int(GJ)]) @ D
    size = 3 * (ne + 1)
    M, K = np.zeros((2, 3, size, size), dtype=dtype)
    mid = np.zeros((2 * ne, size), dtype=dtype)
    midpoint = _shapes(Fraction(1, 2) if exact else 0.5, length)[0]
    for zone, (left, right) in enumerate(_ZONES):
        for e in range(left * (ne // 8), right * (ne // 8)):
            dofs = slice(3 * e, 3 * e + 6)
            M[zone, dofs, dofs] += mass
            K[zone, dofs, dofs] += stiffness
            mid[2*e:2*e+2, dofs] = midpoint
    # Remove h, h' and theta at the clamped root.
    result = M[:, 3:, 3:], K[:, 3:, 3:], mid[:, 3:]
    for array in result:
        array.flags.writeable = False
    return result


class WingModel:
    """One design. State order is displacement, velocity, then paired wake lags."""

    def __init__(self, gauges: Sequence[float] = (1., 1., 1.), tmds: Sequence[TMD] = (),
                 *, rho: float = 1.02, ne: int = 8):
        gauges = _check_design(gauges, tmds)
        self.gauges, self.tmds = gauges, tuple(tmds)
        self.rho, self.ne = rho, ne
        self.Mz, self.Kz, mid = _mesh(ne)
        extra = len(tmds)
        self.n = n = 3 * ne + extra
        self.M, self.K = (np.pad(np.tensordot(gauges, zones, axes=1), (0, extra))
                          for zones in (self.Mz, self.Kz))
        self.C = 0.3 * self.M + 4e-5 * self.K
        for i, device in enumerate(tmds, 3 * ne):
            self.M[i, i] = device.m
            # Absolute r, spring and dashpot acting on r - h at the same station.
            direction = np.zeros(n)
            direction[i], direction[self.port(device.node)] = 1.0, -1.0
            stamp = np.outer(direction, direction)
            self.K += device.m * device.omega**2 * stamp
            self.C += 2 * device.m * device.zeta * device.omega * stamp

        mid = np.pad(mid, ((0, 0), (0, extra)))
        self.H, self.T = mid[::2], mid[1::2]
        self.nc = pi * rho * B**2
        lift_acc = self.nc * (self.H - A * B * self.T)
        moment_acc = B * (0.5 + A) * lift_acc - self.nc * B * (
            0.5 * self.H + B * (0.125 - A / 2) * self.T)
        self.Me = self.M - self._forces(lift_acc, moment_acc)
        if not np.allclose(self.Me, self.Me.T):
            raise np.linalg.LinAlgError("asymmetric effective mass")
        np.linalg.cholesky(self.Me)
        identity = np.eye(2 * n + 2 * ne)
        self.q, self.v, self.lag = identity[:n], identity[n:2*n], identity[2*n:]
        self.theta = self.T @ self.q
        self.hdot, self.tdot = self.H @ self.v, self.T @ self.v
        self.internal = self.K @ self.q + self.C @ self.v

    def port(self, node: int) -> int:
        return 3 * (node * (self.ne // 8) - 1)

    def static_tip(self) -> float:
        """Independent FE displacement including the absolute TMD coordinates."""
        tip = self.port(8)
        load = np.zeros(self.n)
        load[tip] = 3000.0
        return float(np.linalg.solve(self.K, load)[tip])

    def _forces(self, lift: np.ndarray, moment: np.ndarray) -> np.ndarray:
        return (L / self.ne) * (-self.H.T @ lift + self.T.T @ moment)

    def _rhs(self, V: float) -> tuple[np.ndarray, np.ndarray]:
        w = V * self.theta + self.hdot + B * (0.5 - A) * self.tdot
        lift = (2 * pi * self.rho * V * B * (0.5*w + self.lag[::2] + self.lag[1::2])
                + self.nc * V * self.tdot)
        moment = B * (0.5 + A) * lift - self.nc * B * V * self.tdot
        zdot = np.empty_like(self.lag)
        for i, (coef, rate) in enumerate(WAGNER):
            zdot[i::2] = rate * V / B * (coef * w - self.lag[i::2])
        return self._forces(lift, moment) - self.internal, zdot

    def pencil(self, V: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (A, E) for A v = s E v, before solving for acceleration."""
        force, zdot = self._rhs(V)
        E = np.eye(self.q.shape[1])
        E[self.n:2*self.n, self.n:2*self.n] = self.Me
        return np.vstack((self.v, force, zdot)), E

    def state_matrix(self, V: float) -> np.ndarray:
        force, zdot = self._rhs(V)
        return np.vstack((self.v, np.linalg.solve(self.Me, force), zdot))

    def critical_root(self, V: float) -> complex:
        poles = np.linalg.eigvals(self.state_matrix(V))
        if not np.isfinite(poles).all():
            raise np.linalg.LinAlgError("nonfinite spectrum")
        return complex(poles[poles.real.argmax()])

    def _simple_mode(self, V: float):
        """Normalize the full pencil's left vector so that w* E v = 1."""
        poles, left, right = eig(self.state_matrix(V), left=True, right=True)
        k = poles.real.argmax()
        s = poles[k]
        others = np.delete(poles, k)
        scale = max(1., abs(s))
        pairing = np.vdot(left[:, k], right[:, k])
        # A conjugate pair has one real-part derivative. Do not differentiate
        # a multiple root, a badly conditioned root or a switch of leaders.
        if (abs(pairing) < 1e-9 or np.min(abs(others - s)) < 1e-6 * scale
                or np.any((abs(others.real - s.real) < 1e-7 * scale)
                          & (abs(others - s.conjugate()) > 1e-9 * scale))):
            return None
        # u* for E^{-1}A gives w* = u* E^{-1}. Only the momentum
        # rows of A and E depend on the structural and damper parameters.
        n = self.n
        w = np.linalg.solve(self.Me.T, left[n:2*n, k].conj()) / pairing
        return s, w, right[:n, k], right[n:2*n, k]

    def _gradient(self, mode) -> np.ndarray:
        """Real part of w* (A' - s E') v, in gauge then active TMD order."""
        s, w, q, v = mode
        n = 3 * self.ne
        force = self.Kz @ (q[:n] + 4e-5 * v[:n]) + self.Mz @ ((s + 0.3) * v[:n])
        result = list(-force @ w[:n])
        for r, device in enumerate(self.tmds, n):
            h = self.port(device.node)
            m, omega, zeta = device.parameters
            dk = np.array([omega**2, 2*m*omega, 0.])
            dc = np.array([2*zeta*omega, 2*m*zeta, 2*m*omega])
            change = -(w[r] - w[h]) * (dk * (q[r] - q[h]) + dc * (v[r] - v[h]))
            change[0] -= s * w[r] * v[r]
            result.extend(change)
        return np.real(result)

    def alpha_gradient(self, V: float) -> np.ndarray:
        mode = self._simple_mode(V)
        if mode is not None:
            return self._gradient(mode)
        # At a cluster use finite changes of the entire spectral abscissa.
        nodes = tuple(str(d.node) for d in self.tmds)
        x = np.array([*self.gauges, *(p for d in self.tmds for p in d.parameters)])
        base = self.critical_root(V).real
        gradient = np.empty_like(x, dtype=float)
        for j, (lo, hi) in enumerate(_bounds(nodes)):
            dx = (hi - lo) * 1e-5
            if x[j] + dx > hi:
                dx = -dx
            trial = x.astype(float)
            trial[j] += dx
            model = WingModel(trial[:3], _unpack(nodes, trial), rho=self.rho, ne=self.ne)
            gradient[j] = (model.critical_root(V).real - base) / dx
        return gradient

    def rank_ports(self, V: float, pole: complex) -> dict[str, float]:
        """Predicted decrease in alpha per kg. Never used as an exclusion."""
        omega = min(130., max(30., abs(pole.imag)))
        zeta = 0.1
        mode = self._simple_mode(V)
        if mode is not None:
            s, w, q, _ = mode
            spring = omega**2 + 2 * zeta * omega * s
            if abs(s**2 + spring) > 1e-8 * abs(spring):
                # Schur complement of a new absolute TMD per unit mass.
                stamp = s**2 * spring / (s**2 + spring)
                scores = {j: float((w[self.port(int(j))] * q[self.port(int(j))] * stamp).real)
                          for j in NODES}
                for d, derivative in zip(self.tmds, self._gradient(mode)[3::3]):
                    scores[str(d.node)] = float(-derivative)
                return scores

        # Test legal additions or exchanges. Recompute all modes including
        # new poles, without trying to match branches by imaginary part.
        scores = {}
        for j in NODES:
            device = TMD(int(j), 0.5, omega, zeta)
            keep = [d for d in self.tmds if d.node != device.node]
            trials = combinations(keep, min(len(keep), 1))
            alphas = []
            for others in trials:
                devices = sorted((*others, device), key=lambda d: d.node)
                trial = WingModel(self.gauges, devices, rho=self.rho, ne=self.ne)
                alphas.append(trial.critical_root(V).real)
            scores[j] = (pole.real - min(alphas)) / device.m
        return scores


def _bounds(support: Support) -> tuple[tuple[float, float], ...]:
    return ((0.65, 1.35),) * 3 + TMD_BOUNDS * len(support)


def _unpack(support: Support, x: Sequence[float]) -> tuple[TMD, ...]:
    return tuple(TMD(int(j), *x[i:i+3]) for j, i in zip(support, range(3, len(x), 3)))


_as_z = np.vectorize(Z, otypes=[object])


def _interval_pencil(instance: WingInstance, gauges: Sequence[Fraction]):
    """Reassemble the null pencil at V_req without floating-point coefficients."""
    V = int(instance.V_req)
    b, a, half = Fraction(str(CHORD)) / 2, Fraction(str(A)), Fraction(1, 2)
    mass, stiffness, mid = _mesh(8, exact=True)
    H, T = mid[::2], mid[1::2]
    eye = np.eye(64, dtype=int).astype(object)
    q, v, lag = eye[:24], eye[24:48], eye[48:]
    # Factor out pi*rho from all strip forces so only rational arrays enter
    # the interpolation products. Include both decimal and binary density.
    rho = (frac(str(instance.rho)), frac(instance.rho))
    scale = pi_box() * Z((min(x[0] for x in rho), max(x[1] for x in rho)))

    def forces(lift, moment):
        return _as_z(_ELL * (-H.T @ lift + T.T @ moment)) * scale

    la = b**2 * (H - a*b*T)
    ma = b*(half+a)*la - b**3 * (half*H + b*(Fraction(1, 8)-a/2)*T)
    td = T @ v
    w = V * (T @ q) + H @ v + b*(half-a)*td
    lift = 2*V*b*(half*w + lag[::2] + lag[1::2]) + b**2*V*td
    moment = b*(half+a)*lift - b**3*V*td
    zdot = np.empty_like(lag)
    for i, (coef, rate) in enumerate(WAGNER):
        zdot[i::2] = Fraction(str(rate))*V/b * (Fraction(str(coef))*w - lag[i::2])
    E = _as_z(eye)
    E[24:48, 24:48] = -forces(la, ma)
    pencil = np.vstack((_as_z(v), forces(lift, moment), _as_z(zdot)))
    changes = []
    for t, M, K in zip(gauges, mass, stiffness):
        C = Fraction("0.3") * M + Fraction("0.00004") * K
        dE, dA = _as_z(M), _as_z(np.hstack((-K, -C)))
        E[24:48, 24:48] += dE * Z(t)
        pencil[24:48, :48] += dA * Z(t)
        changes.append((dE, dA))
    return pencil, E, changes


def _modulus(z: Z) -> Fraction:
    return Fraction(isqrt(z.mag2()[1] * S) + 1, S)


def _project(left: np.ndarray, basis: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Compute left @ (basis @ right), skipping only exact interval zeros."""
    rows, products = [], []
    for i, row in enumerate(basis):
        cols = [j for j, z in enumerate(row) if z.x != (0, 0) or z.y != (0, 0)]
        if cols:
            rows.append(i)
            products.append(row[cols] @ right[cols])
    if not rows:
        return np.full((len(left), right.shape[1]), Z(), dtype=object)
    return left[:, rows] @ np.stack(products)


def _endpoints(box: BoxSpec) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo, hi = _gauges(box.metadata["lo"]), _gauges(box.metadata["hi"])
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError("reversed gauge interval")
    return lo, hi


def _contour_cover(instance: WingInstance, box: BoxSpec):
    """Enclose a disk about a forbidden pole using a diagonal comparison pencil.

    P and X are arbitrary constant preconditioners. On |s-c|=r compare
    P(sE-A)X with D(s)=diag(s-lambda). The latter has exactly one zero
    inside. A strict row norm below one for D^-1 times the difference
    also implies P and X are invertible, so no inverse is trusted.
    """
    endpoints = [(Fraction(l), Fraction(h)) for l, h in zip(*_endpoints(box))]
    mid = [(l+h)/2 for l, h in endpoints]
    widths = [(h-l)/2 for l, h in endpoints]
    model = WingModel(tuple(map(float, mid)), rho=instance.rho)
    V = instance.V_req
    poles, X = np.linalg.eig(model.state_matrix(V))
    k = poles.real.argmax()
    c = poles[k]
    if c.real <= 0:
        return None
    _, E = model.pencil(V)
    P = np.linalg.inv(E @ X)
    # Fast rejection only. If even the center contribution from a gauge
    # change is too large, skip the expensive outward interval replay.
    radius = Fraction(float(c.real)) / 2
    for h, M, K in zip(widths, model.Mz, model.Kz):
        trial = K @ X[:24] + ((c + 0.3)*M + 4e-5*K) @ X[24:48]
        if float(h) * sum(abs(P[k, 24:48] @ trial)) >= float(radius):
            return None

    P, X = _as_z(P.real, P.imag), _as_z(X.real, X.imag)
    center = Z(c.real, c.imag)
    diagonal = [center - Z(s.real, s.imag) for s in poles]
    distances = [radius if i == k else Fraction(isqrt(z.mag2()[0] * S), S) - radius
                 for i, z in enumerate(diagonal)]
    if min(distances) <= 0:
        return None
    A0, E0, changes = _interval_pencil(instance, mid)
    constant = _project(P, E0 * center - A0, X)
    slope = _project(P, E0, X)
    for i, z in enumerate(diagonal):
        constant[i, i] -= z
        slope[i, i] -= Z(1)

    def norms(matrix):
        return np.array([sum(map(_modulus, row)) for row in matrix], dtype=object)

    residual = norms(constant) + radius * norms(slope)
    for h, (dE, dA) in zip(widths, changes):
        if h:
            u = _project(P[:, 24:48], dE, X[24:48])
            v = _project(P[:, 24:48], dA, X[:48])
            residual += h * (norms(u * center - v) + radius * norms(u))
    a0 = nextafter(float(max(residual / distances)), inf)
    if a0 >= 1:
        return None

    # Add multiples of the kinematic rows s*q-v=0 to replace the dashpot
    # velocities by s*q. Eliminating r then stamps only the h column.
    # The disk has Re(s)>0. Each TMD pole is at least min(zeta*omega)
    # away. Use the binary64 limits themselves for both inequalities.
    limit = _modulus(center) + radius
    w_min, w_max = map(Fraction, TMD_BOUNDS[1])
    z_min, z_max = map(Fraction, TMD_BOUNDS[2])
    kappa = limit**2 * (w_max**2 + 2*z_max*w_max*limit) / (z_min*w_min)**2
    coeffs = {}
    for j in NODES:
        p = model.port(int(j))
        left = max(_modulus(u) / d for u, d in zip(P[:, 24+p], distances))
        right = sum(map(_modulus, X[p]))
        coeffs[j] = nextafter(float(kappa * left * right), inf)
    return a0, coeffs, f"V={V}, center={complex(c)}, radius={radius}"


def _mass_floor(box: BoxSpec, rows: Sequence[ResourceCutRow]) -> Fraction:
    """Each certified inequality implies max(a_j) * total mass >= rhs."""
    floor = Fraction(0)
    for row in rows:
        if (row.status != CertStatus.VERIFIED or row.box_id != box.box_id
                or row.scope_fingerprint != box.scope_fingerprint
                or not row.coeffs.keys() <= set(NODES) or not 0 <= row.a0 < 1
                or not 0 < row.rhs <= 1
                or not all(0 <= a < inf for a in row.coeffs.values())):
            continue
        largest = max(row.coeffs.values(), default=0)
        if largest > 0:
            rhs = min(Fraction(row.rhs), 1 - Fraction(row.a0))
            # A positive row requires at least one device. The same mass can
            # meet multiple rows, so only take the strongest single floor.
            floor = max(floor, Fraction(1, 2), rhs / Fraction(largest))
    return floor


def _compliance_bound(box: BoxSpec, floor: Fraction) -> BoxBound:
    lo, hi = _endpoints(box)
    # Bisection only proposes a nonnegative multiplier. It need not be exact.
    lower, upper = 0., max(MASS * np.square(hi) / COMPLIANCE)
    if sum(COMPLIANCE / lo) > TIP_LIMIT:
        for _ in range(54):
            nu = (lower + upper) / 2
            t = np.clip(np.sqrt(nu * COMPLIANCE / MASS), lo, hi)
            if sum(COMPLIANCE / t) > TIP_LIMIT:
                lower = nu
            else:
                upper = nu

    # Replay the clipped minimum with rational comparisons. In an interior
    # zone its value is exactly 2 sqrt(m nu A). Enclose that radical with
    # integer endpoints, never substituting an approximate primal cost.
    multiplier = Fraction(float(lower))
    low = high = floor - multiplier * _LIMIT
    for m, weight, left, right in zip(_MASSES, _WEIGHTS, lo, hi):
        a, b = Fraction(left), Fraction(right)
        c = multiplier * weight
        if m * a**2 < c < m * b**2:
            r0, r1 = root(frac(4 * m * c))
            low += Fraction(r0, S)
            high += Fraction(r1, S)
        else:
            t = a if c <= m * a**2 else b
            low += m * t + c / t
            high += m * t + c / t
    enclosure = nextafter(float(-high), -inf), nextafter(float(-low), inf)
    return BoxBound(enclosure[1], CertStatus.VERIFIED, "zone compliance dual",
                    enclosure, 0., f"nu={multiplier}, TMD mass floor={floor} kg")


def _screen(model: WingModel, V_req: int, step: float) -> dict:
    speeds = tuple(float(V) for V in np.arange(10, V_req + step / 2, step))
    poles = tuple(model.critical_root(V) for V in speeds)
    alphas = tuple(s.real for s in poles)
    worst = max(range(len(poles)), key=alphas.__getitem__)
    return dict(ne=model.ne, speed_step=step, speeds=speeds, alphas=alphas,
                max_alpha=alphas[worst], margin=ALPHA_LIMIT - alphas[worst],
                worst_speed=speeds[worst], critical_pole=poles[worst],
                violations=tuple(s for s in poles if s.real > ALPHA_LIMIT))


def audit_16el_halfstep(instance: WingInstance, candidate: Candidate) -> dict:
    """Numerical refinement at unchanged stations and 2.5 m/s speed increments."""
    model = WingModel(candidate.x, _devices(candidate), rho=instance.rho, ne=16)
    tip, _ = _static(model.gauges)
    audit = _screen(model, instance.V_req, 2.5)
    return dict(**audit, tip=float(tip), fe_tip=model.static_tip(),
                feasible=tip <= _LIMIT and audit["margin"] >= 0, status=CertStatus.NUMERICAL)


class _FixedScope:
    """Keep the shared dataclasses' scope write-once for wing proofs."""

    def __setattr__(self, name, value):
        if name == "scope_fingerprint" and name in vars(self):
            raise FrozenInstanceError("immutable wing proof scope")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name == "scope_fingerprint":
            raise FrozenInstanceError("immutable wing proof scope")
        super().__delattr__(name)


class _WingBox(_FixedScope, BoxSpec):
    pass


class _WingRow(_FixedScope, ResourceCutRow):
    pass


class WingArena:
    arena_id = "1B"
    model_version = "goland-wagner-8-v1"
    units = "kg"
    no_solution_floor = -300.0  # Even 1.35 * mu * L + two 3 kg TMDs is lighter.

    def __init__(self, instance: WingInstance, continuous_union: bool = False):
        self.instance = instance
        self.continuous_union = bool(continuous_union)
        self._failed_contours: set[str] = set()

    def prewarm(self) -> None:
        """Load read-only FEM and strip bases before starting an arm's clock."""
        _mesh(8)
        _mesh(16)
        _mesh(8, exact=True)

    def reset_proof_cache(self) -> None:
        self._failed_contours.clear()

    def _scope_fingerprint(self, name: str, lo: Sequence[float], hi: Sequence[float],
                           supports: tuple[Support, ...]) -> str:
        intervals = tuple((a.hex(), b.hex()) for a, b in zip(lo, hi))
        scope = (self.model_version, self.instance.rho.hex(), self.instance.V_req,
                 self.continuous_union, name, intervals, supports)
        return sha256(dumps(scope, separators=(",", ":")).encode()).hexdigest()

    def _box(self, name: str, lo: Sequence[float], hi: Sequence[float],
             supports: tuple[Support, ...] = SUPPORTS) -> BoxSpec:
        lo, hi = _gauges(lo), _gauges(hi)
        return _WingBox(name, name, 0., CertStatus.VERIFIED, supports,
                        metadata={"lo": lo, "hi": hi},
                        scope_fingerprint=self._scope_fingerprint(name, lo, hi, supports))

    def _box_id(self, gauges: Sequence[float]) -> str:
        # Both relaxations include the seam. Only light stock owns an exact tie.
        return "union" if self.continuous_union else "".join(
            "L" if t <= 1 else "H" for t in gauges)

    def _search_box(self, name: str) -> BoxSpec:
        stocks = "UUU" if self.continuous_union else name
        lo = tuple(1.0 if c == "H" else 0.65 for c in stocks)
        hi = tuple(1.0 if c == "L" else 1.35 for c in stocks)
        return self._box(name, lo, hi)

    def get_boxes(self) -> list[BoxSpec]:
        ids = ["union"] if self.continuous_union else map("".join, product("LH", repeat=3))
        return [self._search_box(name) for name in ids]

    def compute_box_bound(self, box: BoxSpec, resource_rows: Sequence[ResourceCutRow],
                          rng: Generator) -> BoxBound:
        # BoxSpec metadata can be copied or changed independently of its stamp.
        scope = self._scope_fingerprint(box.box_id, *_endpoints(box), box.supports)
        floor = _mass_floor(box, resource_rows) if box.scope_fingerprint == scope else Fraction(0)
        return _compliance_bound(box, floor)

    def candidate(self, gauges: Sequence[float], tmds: Sequence[TMD] = ()) -> Candidate:
        devices = sorted(tmds, key=lambda d: d.node)
        gauges = _check_design(gauges, devices)
        support = tuple(str(d.node) for d in devices)
        z = {f"{p}_{d.node}": x for d in devices
             for p, x in zip(PARAMETERS, d.parameters)}
        return Candidate(self._box_id(gauges), support, gauges, z)

    def sample_candidate(self, box: BoxSpec, support: Support, rng: Generator,
                         ranking_hint: dict[str, float] | None = None) -> Candidate:
        if support not in box.supports:
            raise ValueError("unsupported TMD placement")
        lo, hi = _endpoints(box)
        gauges = rng.uniform([nextafter(1., inf) if t == 1 else t for t in lo], hi)
        devices = [TMD(int(j), *(rng.uniform(a, b) for a, b in TMD_BOUNDS)) for j in support]
        return self.candidate(gauges, devices)

    def evaluate(self, candidate: Candidate, extract_cert: bool = True) -> EvalResult:
        start, wall = process_time(), perf_counter()
        devices = _devices(candidate)
        gauges = _check_design(candidate.x, devices)
        if candidate.box_id != self._box_id(gauges):
            raise ValueError("candidate does not belong to its canonical gauge box")
        tip, mass = _static(gauges)
        lift = sum((Fraction(d.m) for d in devices), Fraction(0))
        key = f"{self.instance.instance_id}/{candidate.box_id}/{gauges}/{devices}"
        cert = None
        status = CertStatus.NUMERICAL
        try:
            model = WingModel(gauges, devices, rho=self.instance.rho)
            info = _screen(model, self.instance.V_req, 5.)
            g_ok = info["margin"] >= 0
        except np.linalg.LinAlgError as exc:
            info, g_ok, status = {"error": str(exc)}, False, CertStatus.UNKNOWN
        if extract_cert and not g_ok and status == CertStatus.NUMERICAL:
            cert_start = process_time()
            pole, V = info["critical_pole"], info["worst_speed"]
            try:
                scores = model.rank_ports(V, pole)
            except np.linalg.LinAlgError:
                scores = {}
            box = self._search_box(candidate.box_id)
            cert = ViolationCert(
                "flutter" if pole.imag else "divergence", candidate.box_id, candidate.support,
                info["violations"], scores, None, (), (), CertStatus.NUMERICAL,
                process_time() - cert_start, f"Worst grid speed {V:g} m/s, ranking only",
                scope_fingerprint=box.scope_fingerprint,
            )
        return EvalResult(key, -float(mass + lift), -float(mass), float(lift),
                          tip <= _LIMIT, g_ok, status, cert, perf_counter() - wall,
                          process_time() - start, dict(**info, tip=float(tip)))

    def prove_resource_rows(self, candidate: Candidate,
                            cert: ViolationCert) -> tuple[ResourceCutRow, ...]:
        """Attempt one whole-box contour at the required terminal speed."""
        gauges = _check_design(candidate.x, _devices(candidate))
        if (candidate.box_id != cert.box_id or candidate.support != cert.support
                or candidate.box_id != self._box_id(gauges)):
            raise ValueError("violation certificate does not match the candidate")
        return (self._contour_row(self._search_box(candidate.box_id)),)

    def contour_subboxes(
        self, parent: BoxSpec, intervals: Sequence[tuple[Sequence[float], Sequence[float]]],
    ) -> Iterator[tuple[BoxSpec, ResourceCutRow]]:
        """Check restricted gauge intervals without changing the search partition.

        Each result applies only to its subbox, even when it shares the parent ID.
        """
        lower, upper = _endpoints(parent)
        for lo, hi in intervals:
            child = self._box(parent.box_id, lo, hi, parent.supports)
            if not all(l <= a <= b <= h for l, a, b, h in zip(lower, *_endpoints(child), upper)):
                raise ValueError("contour subbox outside its parent")
            yield child, self._contour_row(child)

    def _contour_row(self, box: BoxSpec) -> ResourceCutRow:
        start = process_time()
        scope = self._scope_fingerprint(box.box_id, *_endpoints(box), box.supports)
        cover = None
        cached = scope in self._failed_contours
        if not cached:
            try:
                cover = _contour_cover(self.instance, box)
            except (ArithmeticError, np.linalg.LinAlgError):
                pass
            if cover is None:
                self._failed_contours.add(scope)
        if cover is None:
            status, a0, coeffs, rhs = CertStatus.UNKNOWN, 1., {}, 0.
            notes = "No verified contour enclosure for these gauge and TMD intervals."
        else:
            a0, coeffs, notes = cover
            status, rhs = CertStatus.VERIFIED, nextafter(1 - a0, 0.)
        return _WingRow(f"{box.box_id}:V{self.instance.V_req}", box.box_id, a0,
                        coeffs, rhs, status, "matrix Rouché with interval pencil",
                        0. if cached else process_time() - start, notes, scope_fingerprint=scope)

    def run_feasible_first(self, deadline_sec: float, rng: Generator
                           ) -> Iterator[tuple[Candidate, EvalResult]]:
        """Backtrack from the last feasible design and interleave support swaps."""
        end = process_time() + deadline_sec
        incumbent = self.candidate((1.35,) * 3)
        value, step = self.no_solution_floor, 0.18
        trial = incumbent
        queue = list(SUPPORTS)
        while process_time() < end:
            ev = self.evaluate(trial, extract_cert=False)
            yield trial, ev
            if ev.feasible and ev.objective > value:
                incumbent, value = trial, ev.objective
                step = min(0.18, step * 1.25)
            elif trial.support == incumbent.support:
                step = max(0.003, step / 2)
            if not queue:
                queue = list(SUPPORTS)
                rng.shuffle(queue)
            swap = value == self.no_solution_floor or rng.random() < 0.5
            support = queue.pop() if swap else incumbent.support
            devices = []
            for j in support:
                if j in incumbent.support:
                    params = [incumbent.z[f"{p}_{j}"] for p in PARAMETERS]
                    changes = rng.normal([-0.12, 0., 0.], [0.16, 3., 0.015])
                    devices.append(TMD(int(j), *np.clip(params + changes, *zip(*TMD_BOUNDS))))
                else:
                    devices.append(TMD(int(j), rng.uniform(0.5, 3.), rng.uniform(60., 80.),
                                       rng.uniform(0.06, 0.18)))
            x = np.array(incumbent.x)
            if value > self.no_solution_floor:
                x = np.clip(x - step * rng.uniform(-0.25, 1., 3), 0.65, 1.35)
                # Recover compliance first by thickening the root zone.
                x[0] = max(x[0], COMPLIANCE[0] / (TIP_LIMIT - sum(COMPLIANCE[1:] / x[1:]))
                           + 1e-10)
            trial = self.candidate(x, devices)

    def run_domain_rival(self, deadline_sec: float, rng: Generator,
                         initial_bounds: dict[str, float]
                         ) -> Iterator[tuple[Candidate, EvalResult]]:
        """Continuous-gauge SQP with warm starts across all 37 supports."""
        end = process_time() + deadline_sec
        if deadline_sec <= 0:
            return
        ceiling = max(initial_bounds.values(), default=0.)
        best = self.candidate((1.,) * 3)
        ev = self.evaluate(best, extract_cert=False)
        yield best, ev
        value = ev.objective if ev.feasible else self.no_solution_floor
        model = WingModel(rho=self.instance.rho)
        V = self.instance.V_req
        pole = model.critical_root(V)
        scores = model.rank_ports(V, pole)
        order = [(), *sorted(SUPPORTS[1:], key=lambda s: -sum(scores[j] for j in s))]
        omega = min(100., max(65., abs(pole.imag)))
        if not ev.feasible:
            # Validate a damped fallback before entering a long SQP solve.
            devices = [TMD(int(j), 1.5, omega, 0.1) for j in order[1]]
            fallback = self.candidate((1.35,) * 3, devices)
            ev = self.evaluate(fallback, extract_cert=False)
            yield fallback, ev
            if ev.feasible:
                best, value = fallback, ev.objective
        sweep = 0
        while process_time() < end:
            for support in order:
                if process_time() >= end:
                    return
                start = list(best.x)
                for j in support:
                    if j in best.support:
                        start.extend(best.z[f"{p}_{j}"] for p in PARAMETERS)
                    else:
                        start.extend((1.5, omega, 0.1))
                if sweep:
                    start = [x + rng.normal() * 0.1 * (hi - lo)
                             for x, (lo, hi) in zip(start, _bounds(support))]
                try:
                    x = _sqp(self.instance, support, start, end, maxiter=6 if not sweep else 25)
                except _TimeLimit:
                    return
                except np.linalg.LinAlgError:
                    continue
                # Always recheck the returned parameters against the raw full grid,
                # including unsuccessful SQP exits. Solver success is not a witness.
                trial = self.candidate(x[:3], _unpack(support, x))
                ev = self.evaluate(trial, extract_cert=False)
                yield trial, ev
                if ev.feasible and ev.objective > value:
                    best, value = trial, ev.objective
            if value >= ceiling - 1e-8:
                return
            sweep += 1
            rng.shuffle(order)


class _TimeLimit(Exception):
    pass


def _sqp(instance: WingInstance, support: Support, start: Sequence[float], end: float,
         maxiter: int) -> np.ndarray:
    """Scale to a unit box. Recompute the leading mode at every grid speed."""
    lo, hi = np.array(_bounds(support)).T
    scale = hi - lo
    cost = np.r_[MASS, np.tile([1., 0., 0.], len(support))] / 100
    speeds = range(10, int(instance.V_req) + 1, 5)
    best = None

    def physical(y):
        return np.clip(lo + scale * y, lo, hi)

    def constraints(y, jacobian=False):
        nonlocal best
        x = physical(y)
        model = WingModel(x[:3], _unpack(support, x), rho=instance.rho)
        if jacobian:
            result = np.zeros((1 + len(speeds), len(x)))
            result[0, :3] = COMPLIANCE / (TIP_LIMIT * x[:3]**2)
        else:
            result = np.empty(1 + len(speeds))
            result[0] = 1 - sum(COMPLIANCE / x[:3]) / TIP_LIMIT - 1e-9
        for i, V in enumerate(speeds, 1):
            if process_time() >= end:
                raise _TimeLimit
            if jacobian:
                result[i] = -model.alpha_gradient(V) * 0.1
            else:
                result[i] = (ALPHA_LIMIT - model.critical_root(V).real - 1e-5) * 0.1
        if jacobian:
            return result * scale
        # The last iterate may have left feasibility at an iteration limit.
        if np.all(result >= 0) and (best is None or cost @ x < cost @ best):
            best = x
        return result

    result = minimize(
        lambda y: cost @ physical(y), np.clip((start - lo) / scale, 0., 1.),
        method="SLSQP", jac=lambda y: cost * scale, bounds=[(0., 1.)] * len(lo),
        constraints={"type": "ineq", "fun": constraints, "jac": lambda y: constraints(y, True)},
        options={"ftol": 1e-9, "maxiter": maxiter},
    )
    return physical(result.x) if best is None else best
