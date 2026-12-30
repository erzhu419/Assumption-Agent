"""Arena 2, the Phase 0 behavioral CMOS small-signal model.

Conductances are in mS, capacitances in pF, resistances in kOhm and biases
in uA at 1.8 V. The polynomial variable is physical s / 1e9 (time in ns).
Decimal inputs are interpreted as printed, including catalog constants.
The proof covers this linear MNA model. Nonlinear BSIM4 bias solutions,
incremental stamps and frequency dependence require separate enclosures.
The sampled step audit is outside the proof.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import FrozenInstanceError, dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, islice, permutations
from typing import Iterator, Sequence

import numpy as np
from numpy.random import Generator
from scipy import signal

from bound_and_lift.core.interval import S, _exact, _positive_definite, frac, pi_box, root
from bound_and_lift.core.types import (
    BoxBound, BoxSpec, Candidate, CertStatus, EvalResult, ResourceCutRow, Support, ViolationCert,
)

CATALOG = ((10.0, 0.15, 0.07), (15.0, 0.20, 0.10), (20.0, 0.32, 0.18))
V_DD = 1.8
_GAIN_FLOORS = (35, 55, 70)
_PI_LO, _PI_HI = pi_box().x
_VERIFIED, _UNKNOWN = CertStatus.VERIFIED, CertStatus.UNKNOWN


def _q(x) -> F:
    # Preserve the model's printed-decimal convention for floating inputs.
    # Rebuild rational inputs before any arithmetic or range comparison.
    return _exact(str(x) if isinstance(x, (float, np.floating)) else x)


@dataclass(frozen=True)
class Arena2Instance:
    load_scale: float = 1.0
    gain_floor_db: float = 55.0
    # A subset permits replaying the single-load Phase 0 reference.
    load_corners_pf: tuple[float, ...] = (1.0, 2.0, 5.0)

    def __post_init__(self):
        if not 0.8 <= self.load_scale <= 1.2 or self.gain_floor_db not in _GAIN_FLOORS:
            raise ValueError("invalid load scale or gain floor")
        if not self.load_corners_pf or not set(self.load_corners_pf) <= {1, 2, 5}:
            raise ValueError("expected nominal load corners in {1, 2, 5} pF")

    @property
    def exact_loads(self) -> tuple[F, ...]:
        return tuple(_q(c) * _q(self.load_scale) for c in self.load_corners_pf)

    @property
    def loads_pf(self) -> tuple[float, ...]:
        return tuple(map(float, self.exact_loads))


def generate_instance(seed: int | Generator) -> Arena2Instance:
    rng = np.random.default_rng(seed)
    return Arena2Instance(float(rng.uniform(.8, 1.2)), float(rng.choice(_GAIN_FLOORS)))


def generate_instances(split: str, n: int, seed: int) -> list[Arena2Instance]:
    rng = np.random.default_rng([seed, *b"arena2_opamp", *split.encode()])
    return [generate_instance(rng) for _ in range(n)]


_CLASSES = {f"n{n}-c{k}": (n, k) for n in (1, 2, 3) for k in range(len(CATALOG))}


class _FixedScope:
    """The shared records are mutable. Bind their proof scope exactly once."""

    def __setattr__(self, name, value):
        if name == "scope_fingerprint" and name in vars(self):
            raise FrozenInstanceError("immutable proof scope")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name == "scope_fingerprint":
            raise FrozenInstanceError("immutable proof scope")
        super().__delattr__(name)


class _ScopedBox(_FixedScope, BoxSpec):
    pass


class _ScopedRow(_FixedScope, ResourceCutRow):
    pass


def _ports(n: int) -> dict[str, tuple[int, ...]]:
    """Branch incidence vectors, with node zero denoting ground."""
    nodes = range(1, n + 1)
    return {f"C{i}{j}": tuple(int(i == k) - int(j == k) for k in nodes)
            for i in nodes for j in (0, *range(i + 1, n + 1))}


@lru_cache(None)
def _supports(n: int) -> tuple[Support, ...]:
    active_options = ((), ("If",)) if n > 1 else ((),)
    return tuple(edges + active for size in range(3)
                 for edges in combinations(_ports(n), size) for active in active_options)


def make_candidate(currents_ua: Sequence[float], *, cell: int = 1,
                   edges: Sequence[tuple[int, int, float, float]] = (),
                   feedforward_ua: float = 0.) -> Candidate:
    """Use a zero-based catalog index and (node, node, pF, kOhm) edges.

    Candidate.x holds stage currents. Support Cij has sizes Cij and Rij in
    z. The optional If support is the last element and measures uA.
    """
    z = {}
    for i, j, c, r in edges:
        if i == 0 or (j != 0 and i > j):
            i, j = j, i
        key = f"C{i}{j}"
        if key in z or key not in _ports(len(currents_ua)):
            raise ValueError("invalid or duplicate RC edge")
        z[key], z["R" + key[1:]] = c, r
    support = tuple(sorted(k for k in z if k.startswith("C")))
    if feedforward_ua:
        support += ("If",)
        z["If"] = feedforward_ua
    return Candidate(f"n{len(currents_ua)}-c{cell}", support, tuple(currents_ua), z)


def _legal(c: Candidate) -> bool:
    n, _ = _CLASSES.get(c.box_id, (0, 0))
    if not n or len(c.x) != n or c.support not in _supports(n):
        return False
    edges = [k for k in c.support if k != "If"]
    if set(c.z) != set(c.support) | {"R" + k[1:] for k in edges}:
        return False
    if not all(math.isfinite(v) for v in (*c.x, *c.z.values())):
        return False
    currents = tuple(map(_q, c.x))
    ff = _q(c.z.get("If", 0))
    caps = tuple(_q(c.z[k]) for k in edges)
    resistances = tuple(_q(c.z["R" + k[1:]]) for k in edges)
    return (all(5 <= x <= 150 for x in currents) and 0 <= ff <= 50
            and sum(currents) + ff <= 250
            and all(F(1, 10) <= cap <= 3 for cap in caps) and sum(caps) <= 4
            and all(0 <= resistance <= 5 for resistance in resistances))


def _stamps(currents, cell, ff, load_pf):
    """The bare G, diagonal of C, and b. d selects the last node."""
    gm, go, cn = map(_q, CATALOG[cell])
    n = len(currents)
    bias = [_q(x) / 1000 for x in currents]
    g = [[F(0)] * n for _ in bias]
    caps, b = [cn] * n, [F(0)] * n
    caps[-1] += _q(load_pf)
    for i, x in enumerate(bias):
        g[i][i] = go * x
        if i:
            g[i][i - 1] = (gm if i == n - 1 else -gm) * x
    b[0] = gm * bias[0] * (1 if n == 1 else -1)
    if n > 1:
        b[-1] = gm * _q(ff) / 1000
    return g, caps, b


# Ascending integer polynomials. Both determinants use identical row scaling.
def _trim(p):
    end = len(p)
    while end > 1 and p[end - 1] == 0:
        end -= 1
    return tuple(p[:end])


def _determinant(matrix):
    @lru_cache(None)
    def minor(cols):
        if not cols:
            return (1,)
        row = matrix[len(matrix) - len(cols)]
        result = [0] * (len(cols) + 1)
        for j, col in enumerate(cols):
            a, b = row[col]
            if a or b:
                if j % 2:
                    a, b = -a, -b
                for k, value in enumerate(minor(cols[:j] + cols[j + 1:])):
                    result[k] += a * value
                    result[k + 1] += b * value
        return tuple(result)

    return _trim(minor(tuple(range(len(matrix)))))


def _pencil(c: Candidate, load_pf):
    """Cramer's rule with a current unknown for every series RC branch.

    The branch row is (1+sRC)i - sC u'v = 0. Thus each internal pole is
    restored exactly once, even for equal RC constants or a hidden mode.
    """
    n, cell = _CLASSES[c.box_id]
    g, caps, b = _stamps(c.x, cell, c.z.get("If", 0), load_pf)
    ports = _ports(n)
    edges = [k for k in c.support if k in ports]
    size = n + len(edges)
    matrix = [[(0, 0)] * size for _ in range(size)]
    b.extend([0] * len(edges))
    for i in range(n):
        for j in range(n):
            matrix[i][j] = (g[i][j], caps[i] if i == j else 0)
    for a, key in enumerate(edges, n):
        cap, res = _q(c.z[key]), _q(c.z["R" + key[1:]])
        matrix[a][a] = (1, cap * res)
        for j, u in enumerate(ports[key]):
            matrix[j][a] = (u, 0)
            matrix[a][j] = (0, -cap * u)
    scale = 1
    for i, row in enumerate(matrix):
        m = math.lcm(b[i].denominator, *(v.denominator for pair in row for v in pair))
        matrix[i] = [(int(a * m), int(d * m)) for a, d in row]
        b[i] = int(b[i] * m)
        scale *= m
    den = _determinant(matrix)
    for row, value in zip(matrix, b):
        row[n - 1] = (value, 0)
    return _determinant(matrix), den, scale


def transfer_polynomials(candidate: Candidate, load_pf: float):
    """Return N and D in scaled s, without pole-zero cancellation."""
    if not _legal(candidate) or not load_pf > 0:
        raise ValueError("invalid circuit or load")
    num, den, scale = _pencil(candidate, load_pf)
    return tuple(np.polynomial.Polynomial([v / scale for v in p]) for p in (num, den))


def _combine(a, b, factor=1):
    out = list(a) + [0] * max(0, len(b) - len(a))
    for i, x in enumerate(b):
        out[i] += factor * x
    return _trim(out)


def _product(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return _trim(out)


def _primitive(p):
    divisor = math.gcd(*p) or 1
    return tuple(x // divisor for x in p)


def _hurwitz(p) -> bool:
    """Exact Routh first-column test. A zero pivot fails strict stability."""
    if min(p) <= 0:
        return False
    a, b = p[::-2], p[-2::-2]
    while len(a) > 1:
        padded = b + (0,) * (len(a) - len(b))
        row = _primitive([b[0] * x - a[0] * y for x, y in zip(a[1:], padded[1:])])
        if row[0] <= 0:
            return False
        a, b = b, row
    return True


def _sturm(p):
    """Signed pseudo-remainders. All scaling factors are positive."""
    seq = [_primitive(p), _primitive([i * a for i, a in enumerate(p) if i])]
    while len(seq[-1]) > 1:
        r, d = seq[-2:]
        while len(r) >= len(d):
            lc = abs(d[-1])
            mult = r[-1] if d[-1] > 0 else -r[-1]
            r = _combine([x * lc for x in r], (0,) * (len(r) - len(d)) + d, -mult)
        if r == (0,):
            # Remove multiplicity before applying the endpoint convention.
            rem, quotient = list(seq[0]), [0] * (len(p) - len(d) + 1)
            for j in reversed(range(len(quotient))):
                quotient[j], residue = divmod(rem[j + len(d) - 1], d[-1])
                if residue:
                    raise ArithmeticError("nonintegral square-free quotient")
                for i, v in enumerate(d):
                    rem[j + i] -= v * quotient[j]
            return _sturm(tuple(quotient))
        seq.append(_primitive([-x for x in r]))
    return seq


_BITS = 96
_GRID = 1 << _BITS


def _at(p, x):
    value = p[-1]
    for a in p[-2::-1]:
        value = value * x + a
    return value


def _positive_roots(p):
    """Isolate every distinct x=omega²>0 in dyadic ticks, including tangencies."""
    if not any(p):
        raise ArithmeticError("identically zero crossing polynomial")
    while not p[0]:
        p = p[1:]
    if len(p) == 1:
        return []
    sturm = _sturm(p)
    # Transform x=t/GRID once so all evaluations use integers.
    polys = [tuple(v << (_BITS * (len(a) - 1 - i)) for i, v in enumerate(a))
             for a in sturm]

    def variations(t):
        signs = [v > 0 for a in polys if (v := _at(a, t))]
        return sum(x != y for x, y in zip(signs, signs[1:]))

    # Strict Cauchy upper bound. V(a)-V(b) counts roots in (a,b].
    end = (2 + max(map(abs, p)) // abs(p[-1])) * _GRID
    stack = [(0, end, variations(0), variations(end))]
    roots = []
    while stack:
        a, b, va, vb = stack.pop()
        if va == vb:
            continue
        if va - vb == 1:
            if _at(polys[0], b) == 0:
                a = b
            else:
                right_positive = _at(polys[0], b) > 0
                while b - a > 1:
                    mid = (a + b) // 2
                    v = _at(polys[0], mid)
                    if not v:
                        a = b = mid
                    elif (v > 0) == right_positive:
                        b = mid
                    else:
                        a = mid
            roots.append((a, b))
        else:
            if b - a <= 1:
                raise ArithmeticError("unresolved crossing cluster")
            mid = (a + b) // 2
            vm = variations(mid)
            stack.extend(((mid, b, vm, vb), (a, mid, va, vm)))
    return roots


def _nonnegative(p, interval):
    """Sign of p over a nonnegative dyadic root enclosure by interval Horner."""
    a, b = interval
    lo = hi = p[-1]
    for j, value in enumerate(p[-2::-1], 1):
        term = value << (j * _BITS)
        lo = lo * (a if lo >= 0 else b) + term
        hi = hi * (b if hi >= 0 else a) + term
    if lo < 0 <= hi:
        raise ArithmeticError("unresolved margin equality")
    return lo >= 0


def _parts(p):
    # p(jw) = even(x) + jw odd(x)
    signed = tuple(-v if i % 4 >= 2 else v for i, v in enumerate(p))
    return signed[::2], signed[1::2] or (0,)


def _real_product(a, b):
    return _combine(_product(a[0], b[0]), (0,) + _product(a[1], b[1]))


@dataclass(frozen=True)
class CornerResult:
    load_pf: float
    fu_mhz: float
    pm_deg: float
    gm_db: float
    unity_mhz: tuple[float, ...]
    open_stable: bool
    closed_stable: bool
    margins_ok: bool
    status: CertStatus
    reason: str = ""


def _corner(c, load):
    num, den, _ = _pencil(c, load)
    ol, cl = _hurwitz(den), _hurwitz(_combine(den, num))
    # D and D+N count internal modes, including hidden ones. When both
    # are Hurwitz the argument principle gives zero net Nyquist winding.
    try:
        n, d = _parts(num), _parts(den)
        nn, dd, re = _real_product(n, n), _real_product(d, d), _real_product(n, d)
        im = _combine(_product(n[1], d[0]), _product(n[0], d[1]), -1)
        unity = _positive_roots(_combine(nn, dd, -1))
        if not unity or num[0] <= den[0] or len(num) >= len(den):
            raise ArithmeticError("invalid DC or infinite-frequency endpoint")
        # At unity, cos(arg T) >= -1/2. At a negative-real crossing
        # 10 |N|² <= |D|². No floating-point angle enters a decision.
        phase_test, gain_test = _combine(dd, re, 2), _combine(dd, nn, -10)
        ok, pm, gm = True, 180., math.inf
        frequencies = []

        def response(interval):
            w = math.sqrt(sum(interval) / (2 * _GRID))
            z = 1j * w
            return _at(num, z) / _at(den, z)

        for interval in unity:
            ok &= _nonnegative(phase_test, interval)
            t = response(interval)
            pm = min(pm, 180 - abs(math.degrees(math.atan2(t.imag, t.real))))
            # Round the witness frequency down, including the pi conversion.
            w_lo = math.isqrt(interval[0] * _GRID)
            frequencies.append(math.nextafter(500 * S * w_lo / (_GRID * _PI_HI), 0.))
        for interval in _positive_roots(im):
            if not _nonnegative(re, interval):
                ok &= _nonnegative(gain_test, interval)
                gm = min(gm, -20 * math.log10(abs(response(interval))))
        return CornerResult(float(load), frequencies[0], pm, gm, tuple(frequencies),
                            ol, cl, ok, _VERIFIED)
    except (ArithmeticError, ValueError) as exc:
        return CornerResult(float(load), 0., 0., 0., (), ol, cl, False, _UNKNOWN, str(exc))


def analyze_corner(candidate: Candidate, load_pf: float) -> CornerResult:
    """Analyze one physical load. Infinite GM denotes no negative-real crossing."""
    if not _legal(candidate) or not load_pf > 0:
        raise ValueError("invalid circuit or load")
    return _corner(candidate, load_pf)


def _rayleigh_terms(currents, cell, ff, load):
    """Unscaled symmetric numerator A and bare diagonal capacitances."""
    g, caps, b = _stamps(currents, cell, ff, load)
    last = len(b) - 1
    nodes = range(len(b))
    a = [[(abs(g[i][j] - g[j][i]) + abs(b[i]) * (j == last)
           + abs(b[j]) * (i == last)) / 2 for j in nodes] for i in nodes]
    return a, caps


def _majorant(currents, cell, ff, load):
    """Enclose C^(-1/2) A C^(-1/2) in rad/ns, dropping passive RC terms."""
    a, caps = _rayleigh_terms(currents, cell, ff, load)
    return [[x * S / root(frac(ci * cj))[0] for x, cj in zip(row, caps)]
            for row, ci in zip(a, caps)]


def _upper(x: F) -> float:
    value = float(x)
    return math.nextafter(value, math.inf) if value < x else value


def _ceiling(matrix) -> float:
    # A proposed positive Perron vector tightens the row-sum bound. Check
    # Bv <= u v in rationals, so no eigensolver error enters the proof.
    weights = np.linalg.eigh(np.array(matrix, dtype=float))[1][:, -1]
    v = [max(1, round(abs(float(w)) * 10**14)) for w in weights]
    rho = max(sum(x * y for x, y in zip(row, v)) / w for row, w in zip(matrix, v))
    rho = min(rho, max(map(sum, matrix)))
    return _upper(rho * (500 * S) / _PI_LO)


def _compensated_ceiling(n, cell, ff, load, rows, upper):
    """Prove a common Rayleigh ceiling for active-only and RC repairs.

    At unity, x = |v| satisfies w x' C x <= x' A x. For fixed x >= 0 the
    RHS is affine and nondecreasing in the currents. Fill the 250 uA budget
    and check its vertices. All but one current are at a limit. No sum of
    n stage endpoints (5 or 150) lies in [200, 250], so If is at an endpoint
    too. The other stage endpoints must be 150 (and 5 for n=3).
    """
    def biases(active):
        return permutations((150, 100 - active) if n == 2 else (150, 95 - active, 5))

    # An If-only repair has no extra capacitance. It must instead cover
    # every row with If alone. This also bounds any RC design with If >= floor.
    floor = max((F(r.rhs) / F(r.coeffs["If"]) for r in rows if r.coeffs.get("If", 0) > 0),
                default=0)
    if not 0 < floor <= ff:
        return upper
    trial = max(
        _ceiling(_majorant(currents, cell, active, load))
        for active in (floor, ff) for currents in biases(active)
    )
    if trial >= upper:
        return upper

    # Below the floor an RC is mandatory. For any one installed branch u,
    # Im(y)/w = C_a/(1+(w R_a C_a)^2) >= delta. By the reverse triangle
    # inequality |u'v| >= |u'x|, so retain delta u u' in C. This gives no
    # spurious diagonal increase when the two node voltages coincide.
    w_max = F(upper) * _PI_HI / (500 * S)
    delta = F(1, 10) / (1 + (15 * w_max)**2)
    w = F(trial) * _PI_LO / (500 * S)
    # The floor endpoint was checked above. At If=0 prove positive
    # definiteness for every possible branch, dropping any second branch.
    for currents in biases(0):
        a, caps = _rayleigh_terms(currents, cell, 0, load)
        for u in _ports(n).values():
            gap = [[w * (caps[i] * (i == j) + delta * ui * uj) - a[i][j]
                    for j, uj in enumerate(u)] for i, ui in enumerate(u)]
            scale = math.lcm(*(v.denominator for row in gap for v in row))
            if not _positive_definite([[int(v * scale) for v in row] for row in gap]):
                return upper
    return trial


def rayleigh_majorant(candidate: Candidate, load_pf: float) -> np.ndarray:
    """Fixed-bias B in rad/ns, allowing arbitrary passive compensation."""
    if not _legal(candidate) or not load_pf > 0:
        raise ValueError("invalid circuit or load")
    m = _majorant(candidate.x, _CLASSES[candidate.box_id][1], candidate.z.get("If", 0), load_pf)
    return np.array([list(map(_upper, row)) for row in m])


def rayleigh_bound_mhz(candidate: Candidate, load_pf: float) -> float:
    if not _legal(candidate) or not load_pf > 0:
        raise ValueError("invalid circuit or load")
    return _ceiling(_majorant(candidate.x, _CLASSES[candidate.box_id][1],
                              candidate.z.get("If", 0), load_pf))


def _dc_gain(currents, cell, ff):
    gm, go, _ = map(_q, CATALOG[cell])
    k = gm / go
    return k ** len(currents) + k * _q(ff) / _q(currents[-1])


def _meets_gain(gain, floor_db):
    return gain > 0 and gain ** 20 >= 10 ** int(floor_db)


def _can_cover(support, rows):
    # Relax the shared caps here. Even individual maxima must cover each row.
    return all(sum(max(0, F(row.coeffs.get(k, 0))) * (50 if k == "If" else 3)
                   for k in support) >= F(row.rhs) for row in rows)


def _contour(n, cell, load):
    """Uniform Proposition A proof on a right half-disk of radius 256 rad/ns.

    For EACH allowed retune use its own bare reference Y + kappa b d'.
    Divide row i by g_i+s c_i. The normalized reference I+L has L a
    weighted cycle, determinant 1+kappa K^n/P, P=prod(1+s tau_i),
    K=gm/go, tau_i=c_i/g_i. On the entire contour we prove
    |P+kappa K^n| >= H/4, H=|kappa| K^n, hence |det| >= 1/5.
    The bare root count and all estimates below are uniform in the biases,
    so a0=0. No fixed-point failure is extrapolated to another bias.
    """
    if n not in (2, 3):
        return None
    gm, go, cn = map(_q, CATALOG[cell])
    k = gm / go
    strength = 1 if n == 2 else 2
    h = strength * k**n
    # |1+s tau_i| >= |s| tau_i on the arc and throughout its RHP exterior.
    # Thus the RHP roots counted below are inside the disk. Also bound
    # r=(sum tau_i)(sum 1/tau_i) by bounding each pair t+1/t.
    if (256 * cn * 1000 / (150 * go))**n <= 2 * h:
        return None
    ratio = 30 * (1 + load / cn)
    r = n + math.comb(n, 2) * (ratio + 1 / ratio)
    if n == 2:
        # Unit kappa, angle 53.13 degrees. For a s²+b s+c+i d, the
        # positive-real-part root criterion is a d² > b² c.
        kappa = "(3+4i)/5"
        if (4 * h / 5)**2 <= r * (1 + 3 * h / 5):
            return None
        # A gap < H/4 on jR would imply w² tau1 tau2 < 1+.85H
        # but |Im P| > .55H, whereas |Im P|² = w² tau1 tau2 r.
        if (1 + 17 * h / 20) * r >= (11 * h / 20)**2:
            return None
    else:
        kappa = "2"
        # Routh fails strictly for r < 1+H. A gap < H/4 would require
        # q=w² sum_{i<j} tau_i tau_j > 3H/4. But then
        # |Im P|² = w²(sum tau_i)²(q/r-1)² >= 3q(q/r-1)².
        q = 3 * h / 4
        if r >= 1 + h or q <= r or 3 * q * (q / r - 1)**2 <= (h / 4)**2:
            return None

    # Both paths from 1 to kappa stay strictly inside the specified PM or
    # GM. Feasibility precludes an imaginary-axis crossing or degree change.
    # The cycle inverse is sum_{j<n}(-L)^j / det. RC denominators have no
    # RHP poles, |s/(g_i+s c_i)| <= 1/c_i and |1+sRC| >= 1.
    inv = 5 * sum((strength * k)**j for j in range(n))
    coeffs = {key: _upper(inv * sum(map(abs, u)) / cn) for key, u in _ports(n).items()}
    coeffs["If"] = _upper(inv * strength * k / 5)
    return kappa, coeffs


def _adjoint_scores(c: Candidate, load, freq):
    """Insertion derivatives dT = lambda' (db - dY v) at a critical crossing."""
    n, cell = _CLASSES[c.box_id]
    g, caps, b = _stamps(c.x, cell, c.z.get("If", 0), load)
    s = 2j * math.pi * freq / 1000
    y = np.array(g, float) + s * np.diag(np.array(caps, float))
    ports = {name: np.array(u, float) for name, u in _ports(n).items()}
    for name, u in ports.items():
        if name in c.z:
            sc = s * float(c.z[name])
            y += np.outer(u, u) * sc / (1 + sc * float(c.z["R" + name[1:]]))
    v = np.linalg.solve(y, np.array(b, float))
    adj = np.linalg.solve(y.T, np.eye(n)[-1])
    # Score a 1 pF or 10 uA insertion by phase improvement and attenuation.
    deriv = {}
    for key, u in ports.items():
        rc = float(c.z.get(key, 0)) * float(c.z.get("R" + key[1:], 0))
        deriv[key] = -s * (adj @ u) * (u @ v) / (1 + s * rc)**2
    if n > 1:
        deriv["If"] = adj[-1] * CATALOG[cell][0] * .01
    scores = {}
    for key, delta in deriv.items():
        relative = delta / v[-1]
        phase = relative.imag if v[-1].imag < 0 else -relative.imag
        scores[key] = float(phase - .25 * relative.real)
    return scores


def _sizes(box_id, support, values):
    """Map bounded optimizer variables to a budget-feasible candidate.

    Only search proposals use this six-decimal resolution. Both the evaluator
    and the bounds cover continuous inputs. Project shared budgets in integers.
    """
    n, _ = _CLASSES[box_id]
    edges = [key for key in support if key != "If"]
    count = n + int("If" in support)
    scale = 10**6
    ticks = [round(float(x) * scale) for x in values]

    def project(group, minima, limit):
        floor = [round(x * scale) for x in minima]
        free, available = sum(group) - sum(floor), limit * scale - sum(floor)
        if free > available:
            group = [lo + (x - lo) * available // free for x, lo in zip(group, floor)]
        return [x / scale for x in group]

    bias = project(ticks[:count], [5] * n + [0] * (count - n), 250)
    caps = project(ticks[count::2], [.1] * len(edges), 4)
    z = {"If": bias[-1]} if count > n else {}
    for key, cap, res in zip(edges, caps, ticks[count + 1::2]):
        z[key], z["R" + key[1:]] = cap, res / scale
    return Candidate(box_id, support, tuple(bias[:n]), z)


def _bounds(n, support):
    return ([(5., 150.)] * n + ([(0., 50.)] if "If" in support else [])
            + [(.1, 3.), (0., 5.)] * sum(key != "If" for key in support))


def _start(box, support):
    n = box.metadata["n"]
    values = {1: [150.], 2: [10., 140.], 3: [5., 30., 150.]}[n]
    if "If" in support:
        values.append(10.)
    for key in support:
        if key != "If":
            cap = {"C12": 1.6, "C13": 1.6, "C23": .8}.get(key, .2)
            values.extend((cap, 0.))
    return values


def _diagnostic(arena, c, corners, gain_ok):
    started = time.process_time()
    scope = arena._scope(c.box_id, _supports(len(c.x)))
    worst = min(corners, key=lambda r: (r.open_stable and r.closed_stable, r.margins_ok,
                                        min(r.pm_deg / 60, r.gm_db / 10)))
    scores, poles = {}, ()
    if not gain_ok:
        mode = "DC gain"
    elif not worst.open_stable or not worst.closed_stable:
        mode = "open-loop poles" if not worst.open_stable else "closed-loop poles"
        num, den, _ = _pencil(c, worst.load_pf)
        poly = den if not worst.open_stable else _combine(den, num)
        poles = tuple(complex(p) for p in np.roots(poly[::-1]) if p.real >= 0)
    else:
        mode = "phase margin" if worst.pm_deg < 60 else "gain margin"
    try:
        scores = _adjoint_scores(c, worst.load_pf, worst.fu_mhz)
    except (ArithmeticError, np.linalg.LinAlgError):
        pass  # Ranking is optional, and never excludes a support.
    return ViolationCert(mode, c.box_id, c.support, poles, scores, None, (), (),
                         CertStatus.NUMERICAL, time.process_time() - started,
                         notes=f"load {worst.load_pf} pF", scope_fingerprint=scope)


class Arena2Adapter:
    """Nine stage-count/common-cell classes sharing a single instance."""

    arena_id = "arena2_opamp"
    model_version = "phase0-mna-v1"
    units = "MHz"
    no_solution_floor = -1.

    def __init__(self, instance: Arena2Instance = Arena2Instance()):
        self.instance = instance

    def prewarm(self) -> None:
        """Populate the shared immutable support families before a timed run."""
        for n in (1, 2, 3):
            _supports(n)

    def _scope(self, box_id: str, supports: tuple[Support, ...]) -> str:
        n, cell = _CLASSES.get(box_id, (0, 0))
        inst = self.instance
        # Use the same exact decimal interpretation as the MNA proof.
        scope = (self.model_version, str(_q(inst.load_scale)), str(_q(inst.gain_floor_db)),
                 tuple(str(_q(c)) for c in inst.load_corners_pf), n, cell, box_id, supports)
        return hashlib.sha256(json.dumps(scope, separators=(",", ":")).encode()).hexdigest()

    def get_boxes(self) -> list[BoxSpec]:
        # Coarse initial row sum: at most three 3 mS terms per entry, pi>3.
        return [_ScopedBox(key, key, _upper(9 * n * 500 / (6 * _q(CATALOG[cell][2]))),
                           _VERIFIED, _supports(n), metadata={"n": n, "cell": cell},
                           scope_fingerprint=self._scope(key, _supports(n)))
                for key, (n, cell) in _CLASSES.items()]

    def compute_box_bound(self, box: BoxSpec, resource_rows: Sequence[ResourceCutRow],
                          rng: Generator) -> BoxBound:
        n, cell = _CLASSES[box.box_id]
        # Reconstruct the local scope even if a caller replays a foreign
        # box and its matching row together, or changes the support family.
        scope = self._scope(box.box_id, box.supports)
        rows = [r for r in resource_rows if r.status == _VERIFIED and r.box_id == box.box_id
                and r.scope_fingerprint == box.scope_fingerprint == scope]
        live = [s for s in box.supports if _can_cover(s, rows)]
        if not live:
            return BoxBound(-math.inf, _VERIFIED, "Proposition A resource cover")
        ff = 50 if any("If" in s for s in live) else 0
        # DC gain is K^n + K If / I_n, so the maximum uses I_n=5.
        gain = _dc_gain([5] * n, cell, ff)
        if not _meets_gain(gain, self.instance.gain_floor_db):
            return BoxBound(-math.inf, _VERIFIED, "exact DC gain ceiling",
                            notes=f"maximum DC gain {gain}")
        # The largest load minimizes the entrywise majorant. Spend the
        # additional vertex solves on feedback after a verified null cut.
        load = max(self.instance.exact_loads)
        upper = _ceiling(_majorant([150] * n, cell, ff, load))
        method = "active Rayleigh majorant"
        if n > 1 and any(() in r.excluded_supports for r in rows):
            refined = _compensated_ceiling(n, cell, ff, load, rows, upper)
            if refined < upper:
                upper = refined
                method += " with shared current budget and RC branch enclosure"
        return BoxBound(upper, _VERIFIED, method,
                        (math.nextafter(upper, 0.), upper), 0.,
                        f"{len(live)} supports after cover, If <= {ff} uA")

    def sample_candidate(self, box: BoxSpec, support: Support, rng: Generator,
                         ranking_hint: dict[str, float] | None = None) -> Candidate:
        if support not in box.supports:
            raise ValueError("illegal support")
        limits = _bounds(box.metadata["n"], support)
        if rng.random() < .5:
            values = [min(hi, max(lo, v * rng.uniform(.6, 1.4) if v else rng.uniform(0, 1)))
                      for v, (lo, hi) in zip(_start(box, support), limits)]
        else:
            values = [rng.uniform(lo, hi) for lo, hi in limits]
        return _sizes(box.box_id, support, values)

    def evaluate(self, candidate: Candidate, extract_cert: bool = True) -> EvalResult:
        start, wall = time.process_time(), time.perf_counter()
        c = candidate
        key = f"{c.box_id}/{c.x}/{sorted(c.z.items())}"
        valid, ok, status, objective = _legal(c), False, _VERIFIED, 0.
        extra, cert = {}, None
        if valid:
            gain = _dc_gain(c.x, _CLASSES[c.box_id][1], c.z.get("If", 0))
            gain_ok = _meets_gain(gain, self.instance.gain_floor_db)
            corners = tuple(_corner(c, load) for load in self.instance.exact_loads)
            extra = {"corners": corners, "dc_gain_db": 20 * math.log10(gain),
                     "power_uw": V_DD * math.fsum((*c.x, c.z.get("If", 0)))}
            if any(r.status == _UNKNOWN for r in corners):
                status = _UNKNOWN
            else:
                objective = min(r.fu_mhz for r in corners)
                ok = gain_ok and all(r.open_stable and r.closed_stable and r.margins_ok
                                     for r in corners)
                if extract_cert and not ok:
                    cert = _diagnostic(self, c, corners, gain_ok)
        # Lift costs are hard caps, with no penalty in MHz.
        return EvalResult(key, objective, objective, 0., valid, ok, status, cert,
                          time.perf_counter() - wall, time.process_time() - start, extra)

    def prove_resource_rows(self, candidate: Candidate,
                            cert: ViolationCert) -> tuple[ResourceCutRow, ...]:
        started = time.process_time()
        box_id = candidate.box_id
        n, cell = _CLASSES.get(box_id, (0, 0))
        load = min(self.instance.exact_loads)
        result = None
        if cert.box_id == box_id and cert.support == candidate.support and _legal(candidate):
            result = _contour(n, cell, load)
        if result is None:
            kappa, coeffs, status = "unresolved", {}, _UNKNOWN
        else:
            kappa, coeffs = result
            status = _VERIFIED
        scope = self._scope(box_id, _supports(n))
        return (_ScopedRow(f"{box_id}/contour/{load}", box_id, 0., coeffs, 1., status,
                           "Proposition A, normalized cycle on RHP half-disk",
                           time.process_time() - started,
                           f"kappa={kappa}, load={load} pF, sizes in pF and uA",
                           scope_fingerprint=scope,
                           excluded_supports=((),) if status == _VERIFIED else ()),)

    def run_feasible_first(self, deadline_sec: float,
                           rng: Generator) -> Iterator[tuple[Candidate, EvalResult]]:
        """Start with heavy Miller compensation, then keep only feasible steps."""
        end = time.process_time() + deadline_sec
        boxes = self.get_boxes()
        seeds = {1: (), 2: ("C12",), 3: ("C13", "C23")}
        best = {}
        for box in sorted(boxes, key=lambda b: b.metadata["n"] != 2):
            if time.process_time() >= end:
                return
            support = seeds[box.metadata["n"]]
            c = _sizes(box.box_id, support, _start(box, support))
            ev = self.evaluate(c, extract_cert=False)
            if ev.feasible:
                best[box.box_id] = (ev.objective, c)
            yield c, ev
        while time.process_time() < end:
            box = boxes[int(rng.integers(len(boxes)))]
            value, incumbent = best.get(box.box_id, (self.no_solution_floor, None))
            if incumbent is None or rng.random() < .3:
                support = box.supports[int(rng.integers(len(box.supports)))]
                c = self.sample_candidate(box, support, rng)
            else:
                support = incumbent.support
                sizes = _values(incumbent)
                limits = _bounds(len(incumbent.x), support)
                j = int(rng.integers(len(sizes)))
                lo, hi = limits[j]
                sizes[j] = np.clip(sizes[j] + rng.normal(0, .05 * (hi - lo)), lo, hi)
                c = _sizes(box.box_id, support, sizes)
            ev = self.evaluate(c, extract_cert=False)
            if ev.feasible and ev.objective > value:
                best[box.box_id] = (ev.objective, c)
            yield c, ev

    def run_domain_rival(self, deadline_sec: float, rng: Generator,
                         initial_bounds: dict[str, float]) -> Iterator[tuple[Candidate, EvalResult]]:
        """Rank all insertions and stream every trial, including simplex steps."""
        stop = time.process_time() + deadline_sec
        best = self.no_solution_floor

        def observe(c):
            nonlocal best
            if time.process_time() >= stop:
                raise TimeoutError
            ev = self.evaluate(c, extract_cert=False)
            if ev.feasible and ev.status == _VERIFIED:
                best = max(best, ev.objective)
            # The engine bills even a late evaluation and decides whether
            # its completion time qualifies it for the incumbent.
            yield c, ev
            return ev

        boxes = [b for b in self.get_boxes() if initial_bounds[b.box_id] > self.no_solution_floor]
        ranked = {}
        try:
            for box in boxes:
                n = box.metadata["n"]
                bare = _sizes(box.box_id, (), _start(box, ()))
                ev = yield from observe(bare)
                if n == 1:
                    # Bare maximum bias dominates scalar passive shunts.
                    continue
                worst = min(ev.extra["corners"], key=lambda r: r.pm_deg)
                scores = _adjoint_scores(bare, worst.load_pf, worst.fu_mhz)
                ranked[box.box_id] = sorted(box.supports, reverse=True,
                                            key=lambda s: sum(scores[k] for k in s))
                seed = ("C12",) if n == 2 else ("C13", "C23")
                yield from observe(_sizes(box.box_id, seed, _start(box, seed)))

            # Interleave classes. No sign or sensitivity threshold drops a pair.
            first = True
            while any(initial_bounds[key] >= best for key in ranked):
                for j in range(max(map(len, ranked.values()))):
                    for box in boxes:
                        key = box.box_id
                        if j >= len(ranked.get(key, ())) or initial_bounds[key] < best:
                            continue
                        support = ranked[key][j]
                        starts = [_start(box, support)] if first else []
                        starts.append(_values(self.sample_candidate(box, support, rng)))
                        for sizes in starts:
                            yield from islice(_size_graph(key, support, sizes, observe), 32)
                first = False
        except TimeoutError:
            return


def _size_graph(key, support, start, observe):
    """Bounded Nelder-Mead with one yield per merit call, including shrinks."""
    def merit(x):
        trial = yield from observe(_sizes(key, support, x))
        if trial.feasible:
            return -trial.objective
        if trial.status == _UNKNOWN:
            return 1e6
        return 1 + sum(
            100 * (int(not r.open_stable) + int(not r.closed_stable))
            + max(0., 60 - r.pm_deg) + 4 * max(0., 10 - r.gm_db)
            for r in trial.extra["corners"]
        )

    lo, hi = np.array(_bounds(_CLASSES[key][0], support)).T
    x = np.asarray(start, dtype=float)
    simplex = np.tile(x, (len(x) + 1, 1))
    steps = np.where(x == 0, .00025, 1.05 * x)
    np.fill_diagonal(simplex[1:], np.where(steps > hi, 2 * hi - steps, steps))
    scores = np.empty(len(simplex))
    for i, point in enumerate(simplex):
        scores[i] = yield from merit(point)

    while True:
        order = scores.argsort()
        simplex, scores = simplex[order], scores[order]
        if (np.max(np.abs(simplex[1:] - simplex[0])) <= 1e-4
                and scores[-1] - scores[0] <= 1e-4):
            return
        center = simplex[:-1].mean(axis=0)
        direction = center - simplex[-1]
        reflected = np.clip(center + direction, lo, hi)
        score = yield from merit(reflected)
        if score < scores[0]:
            expanded = np.clip(center + 2 * direction, lo, hi)
            expansion = yield from merit(expanded)
            if expansion < score:
                reflected, score = expanded, expansion
        elif score >= scores[-2]:
            outside = score < scores[-1]
            contracted = np.clip(center + (.5 if outside else -.5) * direction, lo, hi)
            contraction = yield from merit(contracted)
            if (contraction <= score if outside else contraction < scores[-1]):
                reflected, score = contracted, contraction
            else:
                simplex[1:] = (simplex[1:] + simplex[0]) / 2
                for i in range(1, len(simplex)):
                    scores[i] = yield from merit(simplex[i])
                continue
        simplex[-1], scores[-1] = reflected, score


def _values(c):
    values = list(c.x)
    if "If" in c.support:
        values.append(c.z["If"])
    for key in c.support:
        if key != "If":
            values.extend((c.z[key], c.z["R" + key[1:]]))
    return values


def audit_step_response(instance: Arena2Instance, candidate: Candidate) -> dict:
    """Sample the 10 mV closed-loop response through 20/f_u at each load.

    Settling and overshoot are relative to the actual final value, including
    finite DC gain. Times use ns to match the polynomial scaling.
    """
    corners = []
    for load in instance.exact_loads:
        ac = analyze_corner(candidate, load)
        record = dict(load_pf=float(load), passed=False, settled=False, overshoot_pct=None)
        corners.append(record)
        if ac.status != _VERIFIED or not ac.closed_stable or ac.fu_mhz <= 0:
            continue
        num, den = transfer_polynomials(candidate, load)
        closed = den + num
        final = .010 * num.coef[0] / closed.coef[0]
        grid = np.linspace(0., 20_000 / ac.fu_mhz, 8001)
        # Supply the companion realization directly. TransferFunction
        # normalization can discard a small leading numerator coefficient
        # near the two-stage zero at infinity (gm2 Rz = 1).
        order = closed.degree()
        a = np.eye(order, k=1)
        a[-1] = -closed.coef[:-1] / closed.coef[-1]
        b = np.eye(order)[:, -1:]
        c = np.zeros((1, order))
        c[0, :len(num.coef)] = num.coef / closed.coef[-1]
        _, y = signal.step((a, b, c, [[0.]]), T=grid)
        if not np.all(np.isfinite(y)):
            continue
        error = .010 * y / final - 1
        overshoot = 100 * max(0., float(max(error)))
        settled = bool(np.max(np.abs(error[len(grid) // 2:])) <= .01)
        record.update(overshoot_pct=overshoot, settled=settled, final_v=float(final),
                      passed=settled and overshoot <= 10.)
    return {"passed": all(c["passed"] for c in corners), "corners": tuple(corners)}
