"""Open–open Rijke heater, in time units L/c0.

Port names "1" through "9" denote stations j/10. Candidate.z uses omega_pi_j,
zeta_j and b_j. Use RijkeBox.candidate to construct a design directly. Instance
parameters, coordinates and box endpoints are binary64, interpreted throughout
the physical model as their exact round-trip decimals.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import warnings
from collections import Counter
from dataclasses import FrozenInstanceError, dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from numbers import Real
from typing import Any, Iterator, Sequence

import numpy as np
from numpy.random import Generator
from scipy import linalg, optimize
from scipy.integrate import solve_ivp

from bound_and_lift.core import interval as iv
from bound_and_lift.core.engine import _keyed_rng, _StaticRouting
from bound_and_lift.core.interval import S, Z, frac, root
from bound_and_lift.core.types import (
    BoxBound, BoxSpec, Candidate, CertStatus, CutLogEntry, DelegateEvent, EvalResult,
    RefinementResult, ResourceCutRow, Support, ViolationCert,
)

N, R, C0 = 8, 12, 343
LIMIT = -0.01
PORTS = tuple(str(i) for i in range(1, 10))
SUPPORTS = tuple(s for k in range(3) for s in combinations(PORTS, k))
GEOMETRIES = tuple(product((0.8, 1.0, 1.2), (0.04, 0.06, 0.08)))
PARAMS = ("omega_pi", "zeta", "b")
Range = tuple[float, float]
Observation = tuple[Candidate, EvalResult]


@dataclass(frozen=True)
class RijkeInstance:
    tau_phys: float = 1/1715  # nominal tau = 1/5 at L = 1
    Gamma: float = 1.0
    instance_id: str = "rijke-reference"

    def __post_init__(self):
        # A frozen dataclass can still alias a mutable zero-dimensional array.
        for name in ("tau_phys", "Gamma"):
            value = getattr(self, name)
            if isinstance(value, np.ndarray) and value.ndim == 0:
                value = value.item()
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, Decimal)):
                raise TypeError(f"{name} must be a real scalar")
            try:
                object.__setattr__(self, name, float(value))
            except OverflowError as exc:
                raise ValueError(f"{name} must be finite") from exc
        if not (_inside(self.tau_phys, (0.45e-3, 0.75e-3)) and _inside(self.Gamma, (0.5, 2))):
            raise ValueError("delay or gain outside the Rijke instance domain")


def _rational(value: float | Fraction) -> Fraction:
    """Use the Python float's decimal spelling, never a NumPy scalar's."""
    if isinstance(value, Fraction):
        return Fraction(int(value.numerator), int(value.denominator))
    return Fraction(str(float(value)))


def _inside(value: float | Fraction, bounds: Range) -> bool:
    lo, hi = bounds
    return math.isfinite(value) and _rational(lo) <= _rational(value) <= _rational(hi)


def generate_instances(split: str, n: int, seed: int) -> list[RijkeInstance]:
    streams = {"dev": 0, "eval": 1, "dev_alt": 2}
    if split not in streams or n < 0:
        raise ValueError("expected dev, dev_alt or eval and a nonnegative count")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(streams[split],)))
    return [
        RijkeInstance(float(rng.uniform(0.45e-3, 0.75e-3)), float(rng.uniform(0.5, 2)),
                      f"rijke-{split}-{seed}-{i}")
        for i in range(n)
    ]


@dataclass(frozen=True)
class RijkeBox:
    """A complete search region, including the permitted device retuning."""
    L: float
    D: float
    q_frac: Range = (0.2, 1.0)
    xi_f: Range = (0.15, 0.40)
    max_ports: int = 2
    omega_pi: Range = (0.7, 3.3)
    zeta: Range = (0.04, 0.20)
    b: Range = (0.1, 0.6)

    def __post_init__(self):
        object.__setattr__(self, "L", float(self.L))
        object.__setattr__(self, "D", float(self.D))
        if ((self.L, self.D) not in GEOMETRIES or not isinstance(self.max_ports, int)
                or self.max_ports not in (0, 1, 2)):
            raise ValueError("invalid geometry or port count")
        for key in ("q_frac", "xi_f", *PARAMS):
            lo, hi = map(float, getattr(self, key))
            a, b = self.__dataclass_fields__[key].default
            if not a <= lo <= hi <= b:
                raise ValueError(f"illegal {key} interval")
            object.__setattr__(self, key, (lo, hi))

    @property
    def class_id(self) -> str:
        return f"L{self.L:g}-D{self.D:g}"

    @property
    def box_id(self) -> str:
        ranges = "/".join(f"{lo},{hi}" for lo, hi in self.ranges)
        return f"{self.class_id}/{self.max_ports}/{ranges}"

    @property
    def ranges(self) -> tuple[Range, ...]:
        return self.q_frac, self.xi_f, self.omega_pi, self.zeta, self.b

    @property
    def supports(self) -> tuple[Support, ...]:
        return tuple(s for s in SUPPORTS if len(s) <= self.max_ports)

    @property
    def Q_max(self) -> float:
        return min(500.0, 1.2 * 2 * math.pi * self.D**2 * 1005 * 60 / 4)

    @property
    def m0(self) -> float:
        return 2700 * math.pi * self.D * self.L * 0.001

    def candidate(self, q_frac: float, xi_f: float,
                  ports: dict[str, tuple[float, float, float]] | None = None) -> Candidate:
        """Each port value is (omega/pi, zeta, b)."""
        ports = ports or {}
        z = {f"{key}_{j}": float(v) for j, vals in ports.items()
             for key, v in zip(PARAMS, vals, strict=True)}
        return Candidate(self.box_id, tuple(sorted(ports)), (float(q_frac), float(xi_f)), z)

    def contains(self, c: Candidate) -> bool:
        return self._checked(c) is not None

    def _checked(self, c: Candidate) -> Candidate | None:
        """Validate and return the same binary64 snapshot used for computation."""
        if (c.box_id != self.box_id or c.support not in SUPPORTS
                or len(c.support) > self.max_ports or len(c.x) != 2
                or len(c.z) != 3 * len(c.support)):
            return None
        try:
            x = tuple(map(float, c.x))
            z = {key: float(v) for key, v in c.z.items()}
            if (all(_inside(v, bounds) for v, bounds in zip(x, self.ranges))
                    and all(_inside(z[f"{key}_{j}"], bounds)
                            for j in c.support for key, bounds in zip(PARAMS, self.ranges[2:]))):
                return Candidate(c.box_id, c.support, x, z)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        return None


_CLASSES = {b.class_id: b for b in (RijkeBox(*g) for g in GEOMETRIES)}


def _search_boxes(screen_dominated: bool, subdivide_q_xi: bool) -> Iterator[RijkeBox]:
    for box in _CLASSES.values():
        # Dynamics are independent of D. At fixed L the cross-multiplied
        # advantage of .06 is affine and positive at both legal mass endpoints.
        if screen_dominated and box.D != .06:
            continue
        if not subdivide_q_xi:
            yield box
            continue
        # Refine high heat input near the first mode's peak sin(2*pi*xi).
        # Keep the two flanks and the entire lower-Q part of the central strip.
        left, right = .2499, .2501
        split = .998
        yield replace(box, xi_f=(right, box.xi_f[1]))
        yield replace(box, xi_f=(box.xi_f[0], left))
        yield replace(box, xi_f=(left, right), q_frac=(box.q_frac[0], split))
        yield replace(box, xi_f=(left, right), q_frac=(split, box.q_frac[1]))


def _fingerprint(version: str, instance: RijkeInstance, box: RijkeBox) -> str:
    # Include tuning limits too. A fixed-frequency proof cannot cover retuning.
    physical = (instance.tau_phys, instance.Gamma, box.L, box.D)
    scope = (version, [str(_rational(v)) for v in physical],
             [[str(_rational(v)) for v in pair] for pair in box.ranges], box.supports)
    return hashlib.sha256(json.dumps(scope, separators=(",", ":")).encode()).hexdigest()


class _FixedScope:
    """Keep proof identity immutable while allowing the core's other fields to change."""

    def __setattr__(self, name, value):
        if name == "scope_fingerprint" and name in vars(self):
            raise FrozenInstanceError("cannot replace a proof scope")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name == "scope_fingerprint":
            raise FrozenInstanceError("cannot remove a proof scope")
        super().__delattr__(name)


class _ScopedBox(_FixedScope, BoxSpec):
    pass


class _ScopedRow(_FixedScope, ResourceCutRow):
    pass


@lru_cache(maxsize=256)
def _region(box_id: str) -> RijkeBox:
    # Standalone audits must reconstruct the domain without any search state.
    name, count, *ranges = box_id.split("/")
    base = _CLASSES[name]
    q, xi, omega, zeta, b = (tuple(map(float, pair.split(","))) for pair in ranges)
    return RijkeBox(base.L, base.D, q, xi, int(count), omega, zeta, b)


def rijke_matrix(n: int = N, r: int = R, beta: float = 0.7, tau: float = 0.2,
                 xi_f: float = 0.25, ports: Sequence[tuple[float, ...]] = ()) -> np.ndarray:
    """Linearization in (u, p, d, q1, y1, ...). Here ports use (xi, omega, zeta, b)."""
    j = np.arange(1, n + 1)
    k = math.pi * j
    u, p, d = slice(n), slice(n, 2*n), slice(2*n, 2*n+r)
    size = 2*n + r + 2*len(ports)
    A = np.zeros((size, size))
    A[u, p], A[p, u] = -np.diag(k), np.diag(k)
    A[p, p] = -np.diag(0.1*j**2 + 0.06*np.sqrt(j))
    A[p, d.stop-1] = beta * math.sqrt(1.5) * np.sin(k*xi_f)
    A[2*n, u] = (r/tau) * math.sqrt(2) * np.cos(k*xi_f)
    A[d, d] = (r/tau) * (np.eye(r, k=-1) - np.eye(r))
    for i, (xi, omega, zeta, b) in enumerate(ports):
        y = d.stop + 2*i + 1
        a = b * math.sqrt(2) * np.sin(k*xi)
        A[p, y], A[y, p] = -a, a
        A[y-1, y], A[y, y-1], A[y, y] = 1, -omega**2, -2*zeta*omega
    return A


def spectral_abscissa(A: np.ndarray) -> float:
    return float(np.linalg.eigvals(A).real.max())


def _matrix(instance: RijkeInstance, c: Candidate, n: int = N) -> np.ndarray:
    L = _region(c.box_id).L
    ports = [(int(j)/10, float(c.z[f"omega_pi_{j}"])*math.pi,
              float(c.z[f"zeta_{j}"]), float(c.z[f"b_{j}"])) for j in c.support]
    return rijke_matrix(n, R, float(instance.Gamma)*float(c.x[0]), C0*float(instance.tau_phys)/L,
                        float(c.x[1]), ports)


# Exact physical constants and outward enclosures. No trigonometric library
# rounding assumptions enter either the witness or contour proof.
_PI = iv.pi_box()
_RT2 = Z(root(frac(2)))
_SLOPE = Z(root(frac(3))) * Z(".5")
_W = [_PI * Z(j) for j in range(1, N+1)]
_DAMP = [Z(".1")*Z(j*j) + Z(".06")*Z(root(frac(j))) for j in range(1, N+1)]


def _span(bounds: Range) -> Z:
    return Z((frac(_rational(bounds[0]))[0], frac(_rational(bounds[1]))[1]))


def _outward(x: Fraction, upper: bool) -> float:
    f = float(x)
    if upper and f < x:
        return math.nextafter(f, math.inf)
    if not upper and f > x:
        return math.nextafter(f, -math.inf)
    return f


@lru_cache(maxsize=64)
def _physical(box: RijkeBox) -> tuple[Z, Z]:
    diameter = Z(_rational(box.D))
    cap = Z("1.2")*Z(2)*_PI*diameter*diameter*Z(1005)*Z(60)*Z(".25")
    mass = Z(2700)*_PI*diameter*Z(_rational(box.L))*Z(".001")
    return Z(tuple(min(v, 500*S) for v in cap.x)), mass


def _added_mass(c: Candidate) -> Fraction:
    return sum((_rational(c.z[f"b_{j}"])**2 for j in c.support), Fraction(0))/10


def _objective_interval(box: RijkeBox, q: float, extra_mass: Z) -> tuple[float, float]:
    cap, mass = _physical(box)
    lo, hi = (Z(_rational(q))*cap*(mass + extra_mass).inv()).x
    return _outward(Fraction(lo, S), False), _outward(Fraction(hi, S), True)


def _shapes(xi: Range) -> tuple[list[Z], list[Z]]:
    """Taylor at the midpoint, then Lipschitz inflation for each harmonic."""
    lo, hi = map(_rational, xi)
    x = _PI * Z((lo+hi)/2)
    # |x| < 3. Degree 39 Taylor remainder <= 3**40/40! for sin and cos.
    sin, cos, term = Z(), Z(1), Z(1)
    for i in range(1, 40):
        term = term*x*Z(Fraction(1, i))
        signed = term if i % 4 < 2 else -term
        if i % 2:
            sin = sin + signed
        else:
            cos = cos + signed
    err = frac(Fraction(3**40, math.factorial(40)))[1]
    sin, cos = sin + Z((-err, err)), cos + Z((-err, err))
    sj, cj = Z(), Z(1)
    s, c = [], []
    for w in _W:
        sj, cj = sj*cos + cj*sin, cj*cos - sj*sin
        radius = (w*Z((hi-lo)/2)).x[1]
        delta = Z((-radius, radius))
        s.append(_RT2*(sj + delta))
        c.append(_RT2*(cj + delta))
    return s, c


_PORT_SHAPES = [_shapes((i/10, i/10))[0] for i in range(1, 10)]


def _tau(instance: RijkeInstance, box: RijkeBox) -> Z:
    return Z(C0 * _rational(instance.tau_phys) / _rational(box.L))


def _shifted_matrix(instance: RijkeInstance, c: Candidate) -> list[list[iv.Interval]]:
    sf, cf = _shapes((c.x[1], c.x[1]))
    rate = Z(R) * _tau(instance, _region(c.box_id)).inv()
    gain = Z(_rational(instance.Gamma))*Z(_rational(c.x[0]))*_SLOPE
    end = 2*N + R
    n = end + 2*len(c.support)
    A = [[(0, 0)] * n for _ in range(n)]
    for i in range(N):
        A[i][N+i], A[N+i][i] = (-_W[i]).x, _W[i].x
        A[N+i][N+i] = (-_DAMP[i]).x
        A[N+i][end-1] = (gain*sf[i]).x
        A[2*N][i] = (rate*cf[i]).x
    for i in range(2*N, end):
        A[i][i] = (-rate).x
        if i > 2*N:
            A[i][i-1] = rate.x
    for k, j in enumerate(c.support):
        y = end + 2*k + 1
        w, zeta, b = (Z(_rational(c.z[f"{name}_{j}"])) for name in PARAMS)
        w = _PI*w
        A[y-1][y], A[y][y-1], A[y][y] = frac(1), (-w*w).x, (Z(-2)*zeta*w).x
        for i, a in enumerate(_PORT_SHAPES[int(j)-1]):
            A[y][N+i] = (b*a).x
            A[N+i][y] = iv.neg(A[y][N+i])
    for i in range(n):
        A[i][i] = iv.add(A[i][i], frac(".01"))
    return A


def _verify(instance: RijkeInstance, c: Candidate, alpha: float) -> CertStatus:
    if alpha < LIMIT:
        try:
            ok, margin = iv.verify_lyapunov_interval(_shifted_matrix(instance, c))
            if ok and margin > 0:
                return CertStatus.VERIFIED
        except (ArithmeticError, np.linalg.LinAlgError, TimeoutError):
            pass
    return CertStatus.NUMERICAL


def certify_rijke_feasible(instance: RijkeInstance, candidate: Candidate) -> CertStatus:
    """Certify a legal linear witness. UNKNOWN means no feasible witness was found."""
    try:
        candidate = _region(candidate.box_id)._checked(candidate)
        if candidate is None:
            return CertStatus.UNKNOWN
        alpha = spectral_abscissa(_matrix(instance, candidate))
    except (KeyError, ValueError, np.linalg.LinAlgError):
        return CertStatus.UNKNOWN
    return _verify(instance, candidate, alpha) if alpha <= LIMIT else CertStatus.UNKNOWN


@dataclass(frozen=True)
class _Contour:
    """One necessary row sum K_j b_j² >= 1, covering every legal support."""
    coeffs: tuple[float, ...]
    edges: int
    ratio_sq: float
    modulus_excluded: tuple[str, ...]
    _exclusions: dict[str, tuple[Support, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False)

    def exclusions(self, box: RijkeBox) -> tuple[Support, ...]:
        key = box.box_id
        if key not in self._exclusions:
            cap = _rational(box.b[1])**2
            self._exclusions[key] = tuple(
                s for s in box.supports
                if cap*sum(Fraction(self.coeffs[int(j)-1]) for j in s) < 1)
        return self._exclusions[key]


def _proposal(instance: RijkeInstance, box: RijkeBox, beta: Z):
    """Numerics choose a square and a linear comparator. Only integer tests decide."""
    tau = C0*float(instance.tau_phys)/box.L
    xi = sum(box.xi_f)/2
    gain = float(instance.Gamma)*sum(box.q_frac)/2
    roots = np.linalg.eigvals(rijke_matrix(beta=gain, tau=tau, xi_f=xi))
    s = complex(roots[roots.real.argmax()])
    if s.real <= 0:
        raise ArithmeticError("no proposed RHP root")
    # Replay the reference comparison, including its *wider* gain enclosure.
    if (box.max_ports == 1 and abs(s - (.106 + 3.368j)) < .002
            and 699*S//1000 <= beta.x[0] <= beta.x[1] <= 701*S//1000):
        return Z(".106", "3.368"), Z("2.38", "-2.585"), Z(".08"), _span((.699, .701)), 128

    j = np.arange(1, N+1)
    w = math.pi*j
    d = .1*j**2 + .06*np.sqrt(j)
    den = s*s + d*s + w*w
    terms = w*np.sin(2*w*xi)/den
    H = gain*math.sqrt(3)/2*(1 + s*tau/R)**(-R)
    slope = -H*np.sum(terms*((2*s+d)/den + tau/(1+s*tau/R)))
    return Z(s.real, s.imag), Z(slope.real, slope.imag), Z(min(.08, s.real/2)), beta, 32


def _edge_offsets(width: Z, n: int) -> Iterator[Z]:
    turn = Z(0, 1)
    for k in range(n):
        lo, hi = (frac(Fraction(2*i-n, n)) for i in (k, k+1))
        point = width*Z(1, (lo[0], hi[1]))
        for _ in range(4):
            point = turn*point
            yield point


def _magnitude(z: Z) -> Z:
    return Z(root(z.mag2()))


def _prove_contour(instance: RijkeInstance, box: RijkeBox, stop: float = math.inf) -> _Contour:
    """Matrix determinant lemma on the pressure pencil, with no unstable eliminations."""
    beta = Z(_rational(instance.Gamma))*_span(box.q_frac)
    center, slope, width, beta, n = _proposal(instance, box, beta)
    if width.x[0] <= 0 or center.x[0] <= width.x[1] or slope.mag2()[0] <= 0:
        raise ArithmeticError("invalid comparison square")
    sf, cf = _shapes(box.xi_f)
    cw = [w*c for w, c in zip(_W, cf)]
    base = iv._real_products(sf, cw)
    ports = [(iv._real_products(a, a), iv._real_products(a, sf), iv._real_products(cw, a))
             for a in _PORT_SHAPES]
    omega = _PI*_span(box.omega_pi)
    damping = Z(2)*omega*_span(box.zeta)
    lag_time = _tau(instance, box)*Z(Fraction(1, R))
    gain = beta*_SLOPE
    worst = Fraction(0)
    ratios = [Fraction(0)]*9
    directional = [0]*9
    majorants = [0]*9
    for offset in _edge_offsets(width, n):
        if time.process_time() >= stop:
            raise TimeoutError
        s = center + offset
        s2 = s*s
        inv = [(s2 + d*s + w*w).inv() for d, w in zip(_DAMP, _W)]
        lag = (Z(1) + s*lag_time).inv()
        H = gain
        for _ in range(R):
            H = H*lag
        F = Z(1) + H*iv._dot(base, inv)
        linear = slope*offset
        comparison = Fraction((F-linear).mag2()[1], linear.mag2()[0])
        if comparison >= 1:
            raise ArithmeticError("inconclusive base zero count")
        worst = max(worst, comparison)
        if box.max_ports == 0:
            continue
        inv_f = F.inv()
        if box.max_ports == 1:
            transfer = s2*(s2 + damping*s + omega*omega).inv()
            for j, (aa, af, ca) in enumerate(ports):
                G = transfer*(F*iv._dot(aa, inv) - H*iv._dot(af, inv)*iv._dot(ca, inv))
                ratios[j] = max(ratios[j], Fraction(G.mag2()[1], F.mag2()[0]))
                # Crossing F + theta b² G = 0 requires -G/F real and positive.
                direction = (-G)*inv_f
                if direction.y[0] <= 0 <= direction.y[1]:
                    directional[j] = max(directional[j], direction.x[1])
        else:
            # C_ij = <ai,aj> - H/F <ai,sf><cw,aj>. At a crossing
            # I + theta C diag(b² d) is singular, so its perturbation has
            # infinity norm >= 1. Bound each column over ALL receiving ports.
            # |d| = |s/(s+2*zeta*omega+omega²/s)| <= |s|/(Re s+2*zeta*omega).
            denom = s.x[0] + damping.x[0]
            transfer = Z((0, -(-_magnitude(s).x[1]*S // denom)))
            modal = [_magnitude(v) for v in inv]
            af_max = max(_magnitude(iv._dot(af, inv)).x[1] for _, af, _ in ports)
            common = _magnitude(H*inv_f)*Z((0, af_max))
            for j, (_, _, ca) in enumerate(ports):
                direct = sum((_magnitude(a)*v for a, v in zip(_PORT_SHAPES[j], modal)), Z())
                bound = transfer*(_RT2*direct + common*_magnitude(iv._dot(ca, inv)))
                majorants[j] = max(majorants[j], bound.x[1])

    coeffs = []
    for ratio, direction, majorant in zip(ratios, directional, majorants):
        if box.max_ports == 1 and direction:
            # Round the larger necessary b² floor DOWN as in the reference.
            milli = max(math.isqrt(10**6 * ratio.denominator // ratio.numerator),
                        1000*S // direction)
            coeff = Fraction(1000, milli) if milli else Fraction(direction, S)
        else:
            # No positive real direction rules out a singleton at any finite b.
            coeff = Fraction(majorant, S)
        coeffs.append(_outward(coeff, True))
    modulus = ()
    if box.max_ports == 1:
        b4 = _rational(box.b[1])**4
        modulus = tuple(j for j, ratio in zip(PORTS, ratios) if b4*ratio < 1)
    return _Contour(tuple(coeffs), 4*n, _outward(worst, True), modulus)


def _simple(values: np.ndarray, left: np.ndarray, right: np.ndarray, i: int) -> bool:
    gap = np.abs(values - values[i])
    gap[i] = math.inf
    return gap.min() > 1e-6*(1+abs(values[i])) and abs(np.vdot(left[:, i], right[:, i])) > 1e-7


def _clip(value: float, bounds: Range) -> float:
    return max(bounds[0], min(bounds[1], value))


def _eigenpairs(A: np.ndarray, cache: dict[str, Any] | None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (cache is not None and cache.get("A") is A
            and all(cache.get(k) is not None for k in ("values", "left", "right"))):
        return cache["values"], cache["left"], cache["right"]
    values, left, right = linalg.eig(A, left=True)
    if cache is not None:
        cache.update(A=A, values=values, left=left, right=right)
    return values, left, right


def _rank_ports(A: np.ndarray, box: RijkeBox,
                cache: dict[str, Any] | None = None) -> dict[str, float]:
    """Predict reduction of the worst violating real part. Never exclude by score."""
    values, left, right = _eigenpairs(A, cache)
    active = np.flatnonzero((values.real > LIMIT) & (values.imag >= 0))
    if not len(active):
        return {}
    alpha = float(values.real.max())
    trial = _clip(.12, box.zeta)
    freq = _clip(abs(values[values.real.argmax()].imag)/math.pi, box.omega_pi)*math.pi
    cluster = any(not _simple(values, left, right, i) for i in active)
    scores = {}
    for j in PORTS:
        a = math.sqrt(2)*np.sin(np.arange(1, N+1)*math.pi*int(j)/10)
        if cluster:
            # Finite change to the entire augmented pencil, including new poles.
            B = np.pad(A, ((0, 2), (0, 2)))
            B[N:2*N, -1], B[-1, N:2*N] = -.1*a, .1*a
            B[-2, -1], B[-1, -2], B[-1, -1] = 1, -freq**2, -2*trial*freq
            scores[j] = (alpha - spectral_abscissa(B))/.01
            continue
        predicted = []
        for i in active:
            s, w, v = values[i], left[:, i], right[:, i]
            transfer = s/(s*s + 2*trial*freq*s + freq**2)
            # Eliminate the new oscillator and differentiate in b² at zero.
            ds = -transfer*np.vdot(w[N:2*N], a)*(a @ v[N:2*N])/np.vdot(w, v)
            predicted.append(s.real + .01*ds.real)
        scores[j] = float((alpha - max(predicted))/.01)
    return scores


class RijkeArena:
    """Screen and subdivide the default domain. Explicit sub_boxes are used as given."""
    arena_id = "1A"
    model_version = "rijke-open-open-N8-r12-v1"
    units = "W/kg"
    no_solution_floor = 0.0

    def __init__(self, instance: RijkeInstance, sub_boxes: Sequence[RijkeBox] | None = None,
                 *, screen_dominated: bool = True, subdivide_q_xi: bool = True):
        self._instance = instance
        boxes = tuple(_search_boxes(screen_dominated, subdivide_q_xi)
                      if sub_boxes is None else sub_boxes)
        self._boxes = {box.box_id: box for box in boxes}
        if not boxes or len(self._boxes) != len(boxes):
            raise ValueError("expected nonempty, distinct Rijke boxes")
        self._scopes = {key: _fingerprint(self.model_version, instance, box)
                        for key, box in self._boxes.items()}
        self._proofs: dict[str, _Contour | None] = {}
        self._rows: dict[str, tuple[ResourceCutRow, ...]] = {}

    @property
    def instance(self) -> RijkeInstance:
        """Keep the physics fixed for the lifetime of the proof scopes."""
        return self._instance

    def reset_proof_cache(self) -> None:
        """Discard this arm's contour proofs and inconclusive attempts."""
        self._proofs.clear()
        self._rows.clear()

    def is_legal_candidate(self, candidate: Candidate) -> bool:
        box = self._boxes.get(candidate.box_id)
        return box is not None and box.contains(candidate)

    def get_boxes(self) -> list[BoxSpec]:
        return [
            _ScopedBox(
                box.box_id, box.class_id, _objective_interval(box, box.q_frac[1], Z())[1],
                CertStatus.VERIFIED, box.supports,
                metadata={"L": box.L, "D": box.D, "Q_max": box.Q_max, "m0": box.m0,
                          "q_frac": box.q_frac, "xi_f": box.xi_f},
                scope_fingerprint=self._scopes[box.box_id],
            )
            for box in self._boxes.values()
        ]

    def _is_verified_local_row(self, box_id: str, row: ResourceCutRow) -> bool:
        return (row.status == CertStatus.VERIFIED and row.box_id == box_id
                and row.scope_fingerprint == self._scopes[box_id])

    def _matching_proof(self, box: BoxSpec, rows: Sequence[ResourceCutRow]) -> _Contour | None:
        scope = self._scopes[box.box_id]
        proof = self._proofs.get(scope) if box.scope_fingerprint == scope else None
        if proof and any(self._is_verified_local_row(box.box_id, row)
                         and row.a0 == 0 and row.rhs == 1
                         and row.coeffs == dict(zip(PORTS, proof.coeffs)) for row in rows):
            return proof
        return None

    def compute_box_bound(self, box: BoxSpec, resource_rows: Sequence[ResourceCutRow],
                          rng: Generator) -> BoxBound:
        region = self._boxes[box.box_id]
        proof = self._matching_proof(box, resource_rows)
        floor = Fraction(0)
        method = "heater cap and shell mass"
        if proof:
            if len(proof.exclusions(region)) == len(region.supports):
                return BoxBound(-math.inf, CertStatus.VERIFIED, "Rouché excludes every support")
            # 1 <= sum K_j b_j² <= max K_j sum b_j². Pay the mass only once.
            floor = max(1/Fraction(max(proof.coeffs)), _rational(region.b[0])**2)/10
            method += " with Rouché repair mass floor"
        enclosure = _objective_interval(region, region.q_frac[1], Z(floor))
        return BoxBound(enclosure[1], CertStatus.VERIFIED, method, enclosure, 0.0,
                        f"minimum added mass >= {_outward(floor, False)} kg")

    def support_bound(self, box: BoxSpec, support: Support,
                      resource_rows: Sequence[ResourceCutRow]) -> BoxBound | None:
        """Minimize installed mass subject to the verified contour inequality."""
        region = self._boxes[box.box_id]
        if support not in region.supports:
            return None
        lo = _rational(region.b[0])**2
        cost = lo * len(support)
        proof = self._matching_proof(box, resource_rows)
        if proof is None:
            upper = _objective_interval(region, region.q_frac[1], Z(cost / 10))[1]
            return BoxBound(upper, CertStatus.VERIFIED, "mandatory device mass floor")

        # Each extra unit of b² costs the same. Fill the largest K first,
        # retaining the exact binary64 majorants from the outward proof.
        hi = _rational(region.b[1])**2
        coeffs = sorted((Fraction(proof.coeffs[int(j)-1]) for j in support), reverse=True)
        needed = Fraction(1) - lo * sum(coeffs, Fraction())
        for k in coeffs:
            if needed <= 0 or k <= 0:
                break
            extra = min(hi - lo, needed / k)
            needed -= k * extra
            cost += extra
        if needed > 0:
            return BoxBound(-math.inf, CertStatus.VERIFIED,
                            "Rouché fractional-knapsack infeasible support")
        enclosure = _objective_interval(region, region.q_frac[1], Z(cost / 10))
        return BoxBound(enclosure[1], CertStatus.VERIFIED,
                        "heater cap + Rouché fractional-knapsack support floor", enclosure, 0.0)

    def sample_candidate(self, box: BoxSpec | RijkeBox, support: Support, rng: Generator,
                         ranking_hint: dict[str, float] | None = None) -> Candidate:
        region = self._boxes[box.box_id]
        if support not in region.supports:
            raise ValueError("unsupported port combination")
        q, xi = rng.uniform(*region.q_frac), rng.uniform(*region.xi_f)
        ports = {}
        for j in support:
            # Mix full-domain draws with tunings near the first acoustic mode.
            w = rng.uniform(*region.omega_pi) if rng.random() < .5 else _clip(
                rng.uniform(.95, 1.15), region.omega_pi)
            ports[j] = (w, rng.uniform(*region.zeta), rng.uniform(*region.b))
        return region.candidate(q, xi, ports)

    def refine(self, box: BoxSpec, support: Support, start: Candidate | None,
               deadline_sec: float, active_constraints: Sequence[str] = (),
               rng: Generator | None = None, ranking_hint: dict[str, float] | None = None,
               extract_cert: bool = False) -> RefinementResult | None:
        """Run the adjoint epigraph solve and report its endpoint and best feasible trial."""
        t0 = time.process_time()
        stop = t0 + deadline_sec
        region = self._boxes[box.box_id]
        if support not in region.supports or deadline_sec <= 0:
            return None
        bounds = [region.q_frac, region.xi_f] + list(region.ranges[2:])*len(support)
        seed = region._checked(start) if start is not None and start.support == support else None
        if seed is not None:
            x = [*seed.x, *(seed.z[f"{key}_{j}"] for j in support for key in PARAMS)]
        else:
            if rng is None:
                rng = np.random.default_rng()
            if rng.random() < .5:
                x = [region.q_frac[0], region.xi_f[1]]
                for _ in support:
                    x.extend((_clip(rng.uniform(.95, 1.15), region.omega_pi),
                              _clip(.12, region.zeta), _clip(.45, region.b)))
            else:
                x = [rng.uniform(*b) for b in bounds]

        # Leave room to score both designs and, if requested, rank the ports.
        trace = _SQPTrace()
        local_stop = stop - (.003 if extract_cert else .0015)
        try:
            best = _sqp(self.instance, region, support, x, bounds, local_stop, trace)
        except (TimeoutError, np.linalg.LinAlgError):
            best = _unpack(region, support, x)
            trace.endpoint = best
        if time.process_time() >= stop:
            return None
        endpoint = trace.endpoint or best
        cache = trace.derivative_cache
        if trace.endpoint is not None and not cache:
            # SLSQP can stop before its first derivative or return a different
            # point from the last line-search trial.
            try:
                _eigenpairs(_matrix(self.instance, endpoint), cache)
            except np.linalg.LinAlgError:
                pass
            if time.process_time() >= stop:
                return None
        if cache:
            ev = self._evaluate(endpoint, False, verify=False, cache=cache)
            cache.update(candidate_id=ev.candidate_id,
                         scope_fingerprint=self._scopes[endpoint.box_id])
        else:
            ev = self.evaluate(endpoint, extract_cert=False)
        observations = [(endpoint, ev)]
        offsets = [time.process_time() - t0]
        feasible, score = (endpoint, ev) if ev.feasible else (None, None)
        if best != endpoint and time.process_time() < stop:
            trial = self.evaluate(best, extract_cert=False)
            observations.append((best, trial))
            offsets.append(time.process_time() - t0)
            if trial.feasible and (score is None or trial.objective > score.objective):
                feasible, score = best, trial

        signature = None
        active = ()
        if not ev.feasible and ev.status != CertStatus.UNKNOWN:
            modes = {round(abs(v.imag)/math.pi, 1) for v in cache.get("values", ())
                     if v.real > LIMIT}
            signature = (region.box_id, support, tuple(sorted(modes)), "alpha")
            active = ("alpha",)
            if extract_cert:
                if time.process_time() >= stop:
                    return None
                ev.violation_cert = self.extract_violation_cert(endpoint, ev, cache)
        elapsed = time.process_time() - t0
        if elapsed > deadline_sec:
            return None
        return RefinementResult(endpoint, ev, feasible, score, observations=tuple(observations),
                                observation_cpu_offsets=tuple(offsets), failure_signature=signature,
                                active_constraints=active, derivative_cache=cache, cpu_sec=elapsed)

    def evaluate(self, candidate: Candidate, extract_cert: bool = True) -> EvalResult:
        """Score every arm numerically. The engine requests proof separately."""
        return self._evaluate(candidate, extract_cert, verify=False)

    def _label(self, c: Candidate) -> str:
        return f"{self.instance.instance_id}/{c.box_id}/{c.x}/{sorted(c.z.items())}"

    def _evaluate(self, c: Candidate, extract_cert: bool, verify: bool,
                  cache: dict[str, Any] | None = None) -> EvalResult:
        start, wall = time.process_time(), time.perf_counter()
        box = self._boxes.get(c.box_id)
        if box is None or (checked := box._checked(c)) is None:
            return EvalResult(self._label(c), 0., 0., 0., False, False, CertStatus.UNKNOWN)
        c = checked
        label = self._label(c)
        try:
            if cache is None:
                A = _matrix(self.instance, c)
                cache = {"A": A, "values": np.linalg.eigvals(A), "candidate_id": label,
                         "scope_fingerprint": self._scopes[c.box_id]}
            values = cache["values"]
        except np.linalg.LinAlgError:
            return EvalResult(label, 0., 0., 0., True, False, CertStatus.UNKNOWN)
        alpha = float(values.real.max())
        valid = alpha <= LIMIT
        status = _verify(self.instance, c, alpha) if valid and verify else CertStatus.NUMERICAL
        Q = c.x[0]*box.Q_max
        mass = _added_mass(c)
        # Use the same downward objective rounding for every observation. Even
        # at the upper endpoint, a rounded Q/m0 must never escape its envelope.
        objective = _objective_interval(box, c.x[0], Z(mass))[0]
        gross = objective if c.is_null else _objective_interval(box, c.x[0], Z())[0]
        ev = EvalResult(label, objective, gross, gross-objective, True, valid, status,
                        extra={"alpha": alpha, "Q": Q, "lift_mass": float(mass)})
        if extract_cert and not valid:
            ev.violation_cert = self.extract_violation_cert(c, ev, cache)
        ev.wall_sec = time.perf_counter() - wall
        ev.cpu_sec = time.process_time() - start
        return ev

    def extract_violation_cert(self, candidate: Candidate, ev: EvalResult,
                               derivative_cache: dict[str, Any] | None = None, *,
                               include_scores: bool = True) -> ViolationCert | None:
        """Route an unstable endpoint without initiating a contour proof."""
        then = time.process_time()
        box = self._boxes.get(candidate.box_id)
        if (ev.feasible or not ev.h_ok or ev.status == CertStatus.UNKNOWN or box is None
                or (c := box._checked(candidate)) is None or ev.candidate_id != self._label(c)):
            return None
        scope = self._scopes[c.box_id]
        cache = derivative_cache
        if (cache is None or cache.get("candidate_id") != ev.candidate_id
                or cache.get("scope_fingerprint") != scope):
            cache = {}
        ranking = {}
        try:
            if include_scores or "values" not in cache:
                A = cache.get("A")
                if A is None:
                    A = _matrix(self.instance, c)
                if include_scores:
                    ranking = _rank_ports(A, box, cache)
                else:
                    cache["values"] = np.linalg.eigvals(A)
        except np.linalg.LinAlgError:
            if "values" not in cache:
                return None
        unstable = tuple(complex(s) for s in cache["values"] if s.real > LIMIT)
        rows = self._rows.get(scope, ())
        proof = None
        if rows and self._is_verified_local_row(c.box_id, rows[0]):
            proof = self._proofs.get(scope)
        excluded = proof.exclusions(box) if proof else ()
        return ViolationCert(
            "spectral abscissa", c.box_id, c.support, unstable, ranking, None, excluded, (),
            CertStatus.VERIFIED if proof else CertStatus.NUMERICAL, time.process_time() - then,
            scope_fingerprint=scope,
        )

    def certify_witness(self, candidate: Candidate, ev: EvalResult
                        ) -> tuple[CertStatus, float | None, float]:
        """Independently verify the observed design and bound its score from below."""
        start = time.process_time()
        status, lower = CertStatus.UNKNOWN, None
        box = self._boxes.get(candidate.box_id)
        c = box._checked(candidate) if box is not None else None
        if (ev.feasible and ev.status == CertStatus.NUMERICAL
                and c is not None and ev.candidate_id == self._label(c)):
            status = certify_rijke_feasible(self.instance, c)
            if status == CertStatus.VERIFIED:
                lower = _objective_interval(box, c.x[0], Z(_added_mass(c)))[0]
        return status, lower, time.process_time() - start

    def prove_resource_rows(self, candidate: Candidate, cert: ViolationCert
                            ) -> tuple[ResourceCutRow, ...]:
        box = self._boxes.get(candidate.box_id)
        if (box is None or not box.contains(candidate) or cert.box_id != candidate.box_id
                or cert.support != candidate.support or not cert.unstable_values):
            return ()
        key = self._scopes[box.box_id]
        if cert.scope_fingerprint != key:
            return ()
        rows = self._contour_rows(box)
        # Return the original rows for engine auditing, even when they cannot
        # authorize exclusions on this locally scoped certificate.
        if rows and self._is_verified_local_row(box.box_id, rows[0]):
            cert.status = CertStatus.VERIFIED
            cert.excluded_supports = rows[0].excluded_supports
        else:
            cert.status = CertStatus.UNKNOWN
            cert.excluded_supports = ()
        return rows

    def _contour_rows(self, box: RijkeBox, stop: float = math.inf) -> tuple[ResourceCutRow, ...]:
        """Share complete proof outcomes between requests within this arm."""
        key = self._scopes[box.box_id]
        elapsed = 0.
        if key not in self._rows:
            start = time.process_time()
            try:
                proof = _prove_contour(self.instance, box, stop)
            except (ArithmeticError, np.linalg.LinAlgError, TimeoutError):
                proof = None
            self._proofs[key] = proof
            self._rows[key] = () if proof is None else (self._contour_row(box, proof),)
            elapsed = time.process_time() - start
        # The core's row and its dictionaries are mutable, including on a miss.
        return tuple(replace(row, coeffs=row.coeffs.copy(), scope_meta=row.scope_meta.copy(),
                             proof_sec=elapsed) for row in self._rows[key])

    def _contour_row(self, box: RijkeBox, proof: _Contour) -> ResourceCutRow:
        method = "real-direction homotopy" if box.max_ports == 1 else "port matrix homotopy"
        notes = f"sum K_j b_j^2 >= 1, {proof.edges} edge boxes, squared ratio <= {proof.ratio_sq}"
        if box.max_ports == 1:
            notes += f", modulus alone excludes ports {proof.modulus_excluded}"
        return _ScopedRow(
            f"RHP/{self.instance.tau_phys}/{self.instance.Gamma}/{box.box_id}", box.box_id,
            0., dict(zip(PORTS, proof.coeffs)), 1., CertStatus.VERIFIED,
            f"integer interval Rouché and {method}", 0., notes,
            scope_fingerprint=self._scopes[box.box_id], excluded_supports=proof.exclusions(box),
        )

    def run_feasible_first(self, deadline_sec: float, rng: Generator) -> Iterator[Observation]:
        """Grow a feasible low-throughput seed with bracketed steps in Q."""
        stop = time.process_time() + deadline_sec
        first = True
        while time.process_time() < stop:
            for box in self._boxes.values():
                order = list(box.supports)
                rng.shuffle(order)
                order.sort(key=lambda s: (len(s), sum(abs(int(j)-5) for j in s)))
                for support in order:
                    xi = box.xi_f[1] if first else rng.uniform(*box.xi_f)
                    ports = {j: (_clip(1.05, box.omega_pi), _clip(.12, box.zeta), box.b[1])
                             if first else tuple(rng.uniform(*p) for p in box.ranges[2:])
                             for j in support}
                    lo, hi = box.q_frac
                    q = lo
                    bracketed = False
                    for step in range(10):
                        c = box.candidate(q, xi, ports)
                        if time.process_time() >= stop:
                            return
                        ev = self.evaluate(c, extract_cert=False)
                        yield c, ev
                        if ev.feasible:
                            lo = q
                        elif step == 0:
                            break  # no seed, try another tuning/support
                        else:
                            hi = q
                            bracketed = True
                        if hi-lo < 1e-4:
                            break
                        # Increase throughput from the last accepted point.
                        # Once a trial fails, bisect the remaining bracket.
                        q = (lo+hi)/2 if bracketed else min(hi, lo + .05*2**step)
            first = False

    def run_domain_rival(self, deadline_sec: float, rng: Generator,
                         initial_bounds: dict[str, float]) -> Iterator[Observation]:
        """Enumerate supports, exchanging devices from the best nearby SQP solution."""
        stop = time.process_time() + deadline_sec
        yield from self._exchange(stop, rng, initial_bounds)

    def run_static_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float],
        *, instance_id: str | None = None, seed: int | None = None,
    ) -> Iterator[Observation | DelegateEvent]:
        """Screen supports before device exchange, independently of observed failures."""
        return self._run_static_rival(deadline_sec, rng, initial_bounds,
                                      instance_id=instance_id, seed=seed)

    def run_static_routed_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float],
        *, instance_id: str | None = None, seed: int | None = None,
    ) -> Iterator[Observation | DelegateEvent]:
        """Use live violation scores to order the same screened device exchanges."""
        return self._run_static_rival(deadline_sec, rng, initial_bounds,
                                      instance_id=instance_id, seed=seed, routed=True)

    def _run_static_rival(
        self, deadline_sec: float, rng: Generator, initial_bounds: dict[str, float],
        *, instance_id: str | None, seed: int | None, routed: bool = False,
    ) -> Iterator[Observation | DelegateEvent]:
        t0 = time.process_time()
        stop = t0 + deadline_sec
        self.reset_proof_cache()
        # Keep a margin for the last indivisible contour edge and row assembly.
        proof_stop = stop - .002
        if time.process_time() >= proof_stop:
            return
        ceilings: dict[str, dict[Support, BoxBound]] = {}
        skipped: set[tuple[str, Support]] = set()

        def screen(box_id: str, threshold: float, witness_id: str | None
                   ) -> Iterator[DelegateEvent]:
            """Emit each decision once, including a box cut for a complete cover."""
            bounds = ceilings[box_id]
            scope = self._scopes[box_id]
            refs = tuple(row.row_id for row in self._rows[scope])
            cuts = []
            for support, bound in bounds.items():
                key = (box_id, support)
                if key in skipped:
                    continue
                if bound.upper_bound != -math.inf and not bound.upper_bound < threshold:
                    continue
                skipped.add(key)
                cuts.append(CutLogEntry(
                    cut_id=f"D_static:support:{len(skipped)}", model_version=self.model_version,
                    box_id=box_id, support=support, units=self.units, upper_bound=bound.upper_bound,
                    incumbent_value=threshold, incumbent_witness_id=witness_id,
                    rounding_enclosure=bound.rounding_enclosure,
                    relaxation_residual=bound.relaxation_residual, status=bound.status,
                    proof_method=bound.proof_method, shadow_only=False, children=(),
                    timestamp_cpu_sec=time.process_time() - t0, notes=bound.notes,
                    scope_fingerprint=scope, proof_refs=refs,
                ))
            if not cuts:
                return
            box_cuts = ()
            if all((box_id, s) in skipped for s in self._boxes[box_id].supports):
                box_cuts = (replace(
                    cuts[-1], cut_id=f"D_static:box:{box_id}", support=(),
                    upper_bound=max(b.upper_bound for b in bounds.values()),
                    proof_method="verified support bounds", rounding_enclosure=None,
                    relaxation_residual=None, timestamp_cpu_sec=time.process_time() - t0, notes="",
                ),)
            yield DelegateEvent(support_cuts=tuple(cuts), box_cuts=box_cuts)

        # Try the narrow high-Q tiles first. Explicit sub-boxes elsewhere can
        # also admit a contour, so give their base-zero tests the same chance.
        for spec in sorted(self.get_boxes(), key=lambda s: s.metadata["q_frac"][0], reverse=True):
            start = time.process_time()
            if start >= proof_stop:
                return
            box = self._boxes[spec.box_id]
            rows = self._contour_rows(box, proof_stop)
            # Inconclusive and interrupted contours also consume proof CPU.
            exclusions = {}
            if not rows:
                exclusions[spec.box_id] = ()
            elif self._is_verified_local_row(spec.box_id, rows[0]):
                exclusions[spec.box_id] = rows[0].excluded_supports
            yield DelegateEvent(proof_sec=time.process_time() - start, resource_rows=rows,
                                excluded_supports=exclusions,
                                box_scopes={spec.box_id: self._scopes[spec.box_id]})
            start = time.process_time()
            if start >= proof_stop:
                return
            ceilings[spec.box_id] = {}
            for support in spec.supports:
                if time.process_time() >= proof_stop:
                    break
                bound = self.support_bound(spec, support, rows)
                if bound and bound.status == CertStatus.VERIFIED:
                    ceilings[spec.box_id][support] = bound
            yield DelegateEvent(relaxation_sec=time.process_time() - start)
            yield from screen(spec.box_id, -math.inf, None)
            if time.process_time() >= proof_stop:
                return

        verified = -math.inf
        base_id = self.arena_id if instance_id is None else instance_id
        base_seed = int(rng.integers(0, 2**31)) if seed is None else seed
        routing = _StaticRouting(self.extract_violation_cert) if routed else None
        for c, ev in self._exchange(stop, rng, initial_bounds, skipped, routing,
                                    restart_key=(base_id, base_seed)):
            yield c, ev
            if routing is not None and not ev.feasible:
                yield routing.observe(c, ev, self._scopes[c.box_id])
            # Reserve time for the indivisible interval Lyapunov solve.
            if not ev.feasible or ev.objective <= verified or time.process_time() + .05 >= stop:
                continue
            status, lower, seconds = self.certify_witness(c, ev)
            if status != CertStatus.VERIFIED or lower is None or not math.isfinite(lower):
                yield DelegateEvent(proof_sec=seconds)
                continue
            yield DelegateEvent(proof_sec=seconds, witness_candidate=c,
                                witness_id=ev.candidate_id, witness_verified_value=lower,
                                witness_scope_fingerprint=self._scopes[c.box_id])
            if lower > verified:
                verified = lower
                for box_id in ceilings:
                    if time.process_time() >= stop:
                        return
                    yield from screen(box_id, verified, ev.candidate_id)

    def _exchange(self, stop: float, rng: Generator, initial_bounds: dict[str, float],
                  skipped: set[tuple[str, Support]] | None = None,
                  routing: _StaticRouting | None = None,
                  *, restart_key: tuple[str, int] | None = None,
                  ) -> Iterator[Observation]:
        boxes = sorted(self._boxes.values(), key=lambda b: initial_bounds[b.box_id], reverse=True)
        restarts = Counter()
        first = True
        while time.process_time() < stop:
            attempted = False
            for box in boxes:
                best = None
                best_value = -math.inf
                order = list(box.supports)
                if skipped is not None:
                    order = [s for s in order if (box.box_id, s) not in skipped]
                rng.shuffle(order)
                order.sort(key=len)
                visits = routing.ordered(box.box_id, order) if routing is not None else order
                for index, support in enumerate(visits):
                    now = time.process_time()
                    if now >= stop:
                        return
                    # A witness from this sweep may have eliminated the support.
                    if skipped is not None and (box.box_id, support) in skipped:
                        continue
                    attempted = True
                    bounds = [box.q_frac, box.xi_f] + list(box.ranges[2:])*len(support)
                    if restart_key is not None:
                        # A previous support's best design depends on the routed order.
                        key = (box.box_id, support)
                        keyed = _keyed_rng(*restart_key, box.box_id, support, restarts[key])
                        restarts[key] += 1
                        seed = self.sample_candidate(box, support, keyed)
                        start = [*seed.x, *(seed.z[f"{p}_{j}"] for j in support for p in PARAMS)]
                    else:
                        # The domain rival keeps shared devices and moves displaced ones.
                        x = [box.q_frac[0], box.xi_f[1]] if best is None else list(best.x)
                        displaced = [] if best is None else [j for j in best.support if j not in support]
                        for j in support:
                            source = j if best and j in best.support else None
                            if source is None and displaced:
                                source = displaced.pop()
                            if source:
                                x.extend(best.z[f"{p}_{source}"] for p in PARAMS)
                            else:
                                x.extend((1.05, .12, .45))
                        warm = first or (best is not None and rng.random() < .75)
                        start = [_clip(v, b) if warm else rng.uniform(*b)
                                 for v, b in zip(x, bounds)]
                    # Reserve rescoring time and a fair share for each untried
                    # support. Later sweeps can spend the remaining time freely.
                    share = .85*(stop-now)/(len(order)-index)
                    local_stop = min(stop, now + max(.0015, share)) if first else stop
                    if skipped is not None:
                        local_stop = min(local_stop, stop - .0015)
                        if now >= local_stop:
                            return
                    try:
                        c = _sqp(self.instance, box, support, start, bounds, local_stop)
                    except (TimeoutError, np.linalg.LinAlgError):
                        c = _unpack(box, support, start)
                    if time.process_time() >= stop:
                        return
                    ev = self.evaluate(c, extract_cert=False)
                    yield c, ev
                    if ev.feasible and ev.objective > best_value:
                        best, best_value = c, ev.objective
            if not attempted:
                return
            first = False


def _unpack(box: RijkeBox, support: Support, x: Sequence[float]) -> Candidate:
    return box.candidate(float(x[0]), float(x[1]),
                         {j: tuple(map(float, x[2+3*i:5+3*i])) for i, j in enumerate(support)})


def _pole_jacobian(instance: RijkeInstance, c: Candidate, stop: float,
                   cache: dict[str, Any] | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Leading real parts and w* A' v / (w* v), with a cluster finite-change fallback."""
    A = _matrix(instance, c)
    values, left, right = _eigenpairs(A, cache)
    indices = np.argsort(-values.real)[:4]
    poles = values[indices].real
    jac = np.empty((len(indices), 2+3*len(c.support)))
    k = math.pi*np.arange(1, N+1)
    q, xi = c.x
    p = slice(N, 2*N)
    end = 2*N+R
    for row, i in enumerate(indices):
        if not _simple(values, left, right, i):
            # Compare the whole ordered real spectrum, never assign eigenvectors
            # inside an unresolved cluster.
            box = _region(c.box_id)
            x = np.array([*c.x, *(c.z[f"{key}_{j}"] for j in c.support for key in PARAMS)])
            for col in range(len(x)):
                if time.process_time() >= stop:
                    raise TimeoutError
                trial = x.copy()
                trial[col] += 1e-6
                B = _matrix(instance, _unpack(box, c.support, trial))
                jac[:, col] = (np.sort(np.linalg.eigvals(B).real)[::-1][:4]-poles)/1e-6
            return poles, jac
        w, v = left[:, i].conj(), right[:, i]
        w = w/(w @ v)
        jac[row, 0] = ((w[p] @ A[p, end-1])*v[end-1]/q).real
        ds = instance.Gamma*q*math.sqrt(1.5)*k*np.cos(k*xi)
        dc = A[2*N, 2*N]*math.sqrt(2)*k*np.sin(k*xi)
        jac[row, 1] = ((w[p] @ ds)*v[end-1] + w[2*N]*(dc @ v[:N])).real
        for idx, j in enumerate(c.support):
            y = end+2*idx+1
            omega = math.pi*c.z[f"omega_pi_{j}"]
            zeta = c.z[f"zeta_{j}"]
            a = A[y, p]/c.z[f"b_{j}"]
            jac[row, 2+3*idx:5+3*idx] = (
                (-2*math.pi*w[y]*(omega*v[y-1] + zeta*v[y])).real,
                (-2*omega*w[y]*v[y]).real,
                (w[y]*(a @ v[p]) - (w[p] @ a)*v[y]).real,
            )
    return poles, jac


@dataclass
class _SQPTrace:
    endpoint: Candidate | None = None
    derivative_cache: dict[str, Any] = field(default_factory=dict)


def _sqp(instance: RijkeInstance, box: RijkeBox, support: Support, start: list[float],
         bounds: list[Range], stop: float, trace: _SQPTrace | None = None) -> Candidate:
    """Exact-penalty epigraph of max(0, alpha - target), with an interior buffer."""
    target = LIMIT - 1e-6
    best, best_value = None, -math.inf
    last = _unpack(box, support, start)

    def check_time(*_):
        if time.process_time() >= stop:
            raise TimeoutError

    def objective(x):
        check_time()
        b = x[4:-1:3]
        mass = box.m0 + .1*(b @ b)
        value = x[0]*box.m0/mass
        grad = np.zeros_like(x)
        grad[0], grad[4:-1:3], grad[-1] = -box.m0/mass, value*.2*b/mass, 20.
        return 20*x[-1]-value, grad

    @lru_cache(maxsize=1)
    def spectrum(x):
        nonlocal best, best_value, last
        c = _unpack(box, support, x)
        cache = {} if trace is not None else None
        poles, jac = _pole_jacobian(instance, c, stop, cache)
        if all(lo <= v <= hi for v, (lo, hi) in zip(x, bounds)):
            last = c
            if trace is not None:
                trace.derivative_cache = cache
            # The optimization target has a buffer. Retain all feasible trials,
            # including the seed and points visited during the line search.
            if poles[0] <= LIMIT:
                value = x[0]/(box.m0 + .1*sum(b*b for b in x[4::3]))
                if value > best_value:
                    best, best_value = c, value
        return poles, jac

    def constraints(x):
        check_time()
        poles = spectrum(tuple(x[:-1]))[0]
        return target + x[-1] - poles

    def derivative(x):
        check_time()
        jac = spectrum(tuple(x[:-1]))[1]
        return np.column_stack((-jac, np.ones(len(jac))))

    check_time()
    slack = max(0., spectrum(tuple(start))[0][0]-target)
    # SLSQP sometimes steps a few ulps past a bound. SciPy clips those
    # trial points, and the returned physical design is checked afresh.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Values in x were outside bounds during a "
                                "minimize step, clipping to bounds", RuntimeWarning,
                                module=r"scipy\.optimize\.")
        try:
            result = optimize.minimize(
                objective, [*start, slack], jac=True, method="SLSQP", callback=check_time,
                bounds=[*bounds, (0., None)],
                constraints={"type": "ineq", "fun": constraints, "jac": derivative},
                options={"maxiter": 35, "ftol": 1e-8},
            )
            endpoint = _unpack(box, support, [_clip(v, b) for v, b in zip(result.x, bounds)])
        except (TimeoutError, np.linalg.LinAlgError):
            endpoint = last
    if trace is not None:
        trace.endpoint = endpoint
        if endpoint != last:
            trace.derivative_cache.clear()
    return best if best is not None else endpoint


def audit_n16_and_kicks(instance: RijkeInstance, candidate: Candidate) -> dict:
    """Separate numerical fidelity audits, never part of the N=8 certificate.

    Integrate the eight N=8 disturbances as independent columns. Sample the
    acoustic energy every .01 on the final window, including both endpoints.
    """
    candidate = _region(candidate.box_id)._checked(candidate)
    if candidate is None:
        raise ValueError("illegal Rijke audit candidate")
    result = {"status": CertStatus.UNKNOWN, "passed": False}
    try:
        alpha16 = spectral_abscissa(_matrix(instance, candidate, n=16))
        result.update(alpha_n16=alpha16, n16_ok=alpha16 <= LIMIT)
        A = _matrix(instance, candidate)
        delay = 2*N + R - 1
        forcing = A[N:2*N, delay, None].copy() / (math.sqrt(3)/2)
        A[N:2*N, delay] = 0.
        kicks = tuple(product((1, 2), (.02, .2), (-1, 1)))
        initial = np.zeros((len(A), len(kicks)))
        for i, (j, amplitude, sign) in enumerate(kicks):
            initial[N+j-1, i] = sign*amplitude
        energy0 = np.sum(initial**2, axis=0)

        def rhs(t, state):
            X = state.reshape(initial.shape)
            Y = A @ X
            Y[N:2*N] += forcing*(np.sqrt(np.abs(1/3 + X[delay])) - math.sqrt(1/3))
            return Y.ravel()

        maxima = []
        for tol in (1e-7, 5e-8):
            sol = solve_ivp(rhs, (0., 500.), initial.ravel(), method="DOP853",
                            rtol=tol, atol=tol*1e-3, t_eval=np.linspace(450., 500., 5001))
            if not sol.success or not np.isfinite(sol.y).all():
                return result
            acoustic = sol.y.reshape(*initial.shape, -1)[:2*N]
            maxima.append((np.sum(acoustic**2, axis=0).max(axis=1)/energy0).tolist())
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return result
    kicks_ok = all(max(run) < .01 for run in maxima)
    result.update(status=CertStatus.NUMERICAL, passed=kicks_ok and result["n16_ok"],
                  kicks_ok=kicks_ok, kicks=kicks, tail_energy_ratios=maxima)
    return result
