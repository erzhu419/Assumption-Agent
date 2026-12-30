"""Integer interval proofs for the Rijke fixture and exact conic dual bounds.

An interval (a, b) represents [a/S, b/S]. All proof decisions use integers
or rationals. NumPy only supplies a proposal for the Lyapunov certificate.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from math import inf, isqrt, nextafter
from operator import index
from typing import Any, Iterator, Sequence

import numpy as np

S = 10**24
Interval = tuple[int, int]
Scalar = int | float | Fraction | Decimal | str


def _exact(x: Scalar) -> Fraction:
    # Keep NumPy's fixed-width integers out of the rational arithmetic.
    if isinstance(x, Fraction):
        # Fraction(x) would retain any NumPy numerator or denominator.
        return Fraction(int(x.numerator), int(x.denominator))
    if isinstance(x, np.integer):
        x = int(x)
    if isinstance(x, np.floating):
        return Fraction(*x.as_integer_ratio())
    return Fraction(x)


def _down(x: Fraction) -> float:
    """Largest binary64 value at most x, including at overflow."""
    try:
        value = float(x)
    except OverflowError:
        return -inf if x < 0 else nextafter(inf, -inf)
    return nextafter(value, -inf) if value > x else value


def add(x: Interval, y: Interval) -> Interval:
    return x[0] + y[0], x[1] + y[1]


def neg(x: Interval) -> Interval:
    return -x[1], -x[0]


def mul(x: Interval, y: Interval) -> Interval:
    products = (x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1])
    return min(products) // S, -(-max(products) // S)


def root(x: Interval) -> Interval:
    if x[0] < 0:
        raise ValueError("negative radicand")
    return isqrt(x[0] * S), isqrt(x[1] * S) + 1


def sq(x: Interval) -> Interval:
    a, b = x
    lo = 0 if a <= 0 <= b else min(a * a, b * b) // S
    return lo, -(-max(a * a, b * b) // S)


def frac(x: Scalar) -> Interval:
    a = _exact(x) * S
    return a.numerator // a.denominator, -(-a.numerator // a.denominator)


class Z:
    """Rectangular complex interval with real and imaginary parts x and y."""

    __slots__ = ("x", "y")

    def __init__(self, x: Scalar | Interval = 0, y: Scalar | Interval = 0):
        self.x = x if isinstance(x, tuple) else frac(x)
        self.y = y if isinstance(y, tuple) else frac(y)

    def __add__(self, other: Z) -> Z:
        return Z(add(self.x, other.x), add(self.y, other.y))

    def __neg__(self) -> Z:
        return Z(neg(self.x), neg(self.y))

    def __sub__(self, other: Z) -> Z:
        return self + (-other)

    def __mul__(self, other: Z) -> Z:
        return Z(
            add(mul(self.x, other.x), neg(mul(self.y, other.y))),
            add(mul(self.x, other.y), mul(self.y, other.x)),
        )

    def mag2(self) -> Interval:
        return add(sq(self.x), sq(self.y))

    def inv(self) -> Z:
        a, b = self.mag2()
        if a <= 0:
            raise ArithmeticError("complex interval contains zero, refine the box")
        return Z(self.x, neg(self.y)) * Z((S * S // b, -(-S * S // a)))


def sinseq(cosx: Z, sinx: Z) -> list[Z]:
    """Enclose sin(j x) for the eight modes j = 1, ..., 8."""
    prev, cur = Z(), sinx
    out = []
    twice_cos = Z(2) * cosx
    for _ in range(8):
        out.append(cur)
        prev, cur = cur, twice_cos * cur - prev
    return out


def pi_box() -> Z:
    """Machin identity with alternating-series enclosures of atan(1/n)."""

    def atan(n: int) -> Z:
        t = sum(Fraction((-1) ** j, (2 * j + 1) * n ** (2 * j + 1)) for j in range(20))
        return Z((frac(t)[0], frac(t + Fraction(1, 41 * n**41))[1]))

    return Z(16) * atan(5) - Z(4) * atan(239)


def _positive_definite(p: list[list[int]]) -> bool:
    """Each unpivoted Bareiss pivot is a leading principal minor."""
    work = [row[:] for row in p]
    prev = 1
    for k, row in enumerate(work):
        pivot = row[k]
        if pivot <= 0:
            return False
        for i in range(k + 1, len(p)):
            for j in range(k + 1, len(p)):
                num = pivot * work[i][j] - work[i][k] * row[j]
                work[i][j], rem = divmod(num, prev)
                if rem:
                    raise ArithmeticError("non-exact Bareiss step")
        prev = pivot
    return True


def verify_lyapunov_interval(
    A_box: list[list[Interval]], scale: int = 5_000_000_000
) -> tuple[bool, float]:
    """Certify stability of every matrix in an already shifted interval box.

    The margin is for the symmetric proposal divided by 2*scale. A singular
    proposal solve or failed Sylvester test returns (False, 0.0). Failure to
    certify leaves stability unknown.
    """
    n = len(A_box)
    scale = index(scale)
    if scale <= 0 or not n or any(len(row) != n for row in A_box):
        raise ValueError("expected a positive scale and a nonempty square matrix")
    box = [[(index(lo), index(hi)) for lo, hi in row] for row in A_box]
    if any(lo > hi for row in box for lo, hi in row):
        raise ValueError("reversed matrix interval")

    # M'P + PM = -I at the midpoint, followed by integer symmetrization.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            m = np.array([[(a + b) / (2 * S) for a, b in row] for row in box])
            eye = np.eye(n)
            system = np.kron(m.T, eye) + np.kron(eye, m.T)
            trial = np.linalg.solve(system, -eye.ravel()).reshape(n, n)
            if not np.isfinite(trial).all():
                return False, 0.0
            p = [[round(float(a) * scale) for a in row] for row in trial + trial.T]
    except (np.linalg.LinAlgError, ArithmeticError):
        return False, 0.0

    if not _positive_definite(p):
        return False, 0.0

    # Exact product of an integer row with a scaled interval column.
    def product(row: list[int], column: tuple[Interval, ...]) -> Interval:
        lo = hi = 0
        for coeff, (a, b) in zip(row, column):
            if coeff < 0:
                a, b = b, a
            lo += coeff * a
            hi += coeff * b
        return lo, hi

    pa = [[product(row, col) for col in zip(*box)] for row in p]
    margins = []
    for i in range(n):
        residual = [neg(add(pa[i][j], pa[j][i])) for j in range(n)]
        radius = sum(max(abs(a), abs(b)) for j, (a, b) in enumerate(residual) if i != j)
        margins.append(residual[i][0] - radius)
    margin = min(margins)
    return margin > 0, _down(Fraction(margin, 2 * scale * S))


def _modes(pi: Z) -> tuple[list[Z], list[Z], list[Z], list[Z]]:
    """Modal frequencies, damping and heater shapes at x_f = 1/4."""
    w = [pi * Z(j) for j in range(1, 9)]
    damping = [Z(j * j) * Z(".1") + Z(root(frac(j))) * Z(".06") for j in range(1, 9)]
    rt2 = Z(root(frac(2)))
    sf = [Z(1), rt2, Z(1), Z(0), Z(-1), -rt2, Z(-1), Z(0)]
    cf = [Z(1), Z(0), Z(-1), -rt2, Z(-1), Z(0), Z(1), rt2]
    return w, damping, sf, cf


def _ports() -> list[list[Z]]:
    rt2 = Z(root(frac(2)))
    sn = (Z(root(frac(5))) - Z(1)) * Z(".25")  # sin(pi/10)
    cs = Z(root((Z(1) - sn * sn).x))
    snj = sinseq(cs, sn)
    csj = [Z(1), cs]
    for _ in range(7):
        csj.append(Z(2) * cs * csj[-1] - csj[-2])
    ports = [[rt2 * v for v in sinseq(csj[j], snj[j - 1])] for j in range(1, 9)]
    ports.append([v if i % 2 == 0 else -v for i, v in enumerate(ports[0])])
    return ports


def _edge_offsets(n: int) -> Iterator[Z]:
    half_width, rotate = Z(".08"), Z(0, 1)
    for p in range(n):
        lo = frac(Fraction(2 * p - n, n))[0]
        hi = frac(Fraction(2 * p + 2 - n, n))[1]
        offset = half_width * Z(1, (lo, hi))
        for _ in range(4):
            offset = rotate * offset
            yield offset


def _real_products(a: list[Z], b: list[Z]) -> list[Interval]:
    return [mul(x.x, y.x) for x, y in zip(a, b)]


def _dot(products: list[Interval], inverses: list[Z]) -> Z:
    """Sum a_j b_j / D_j with precomputed real modal products."""
    x = y = (0, 0)
    for ab, inv in zip(products, inverses):
        x = add(x, mul(ab, inv.x))
        y = add(y, mul(ab, inv.y))
    return Z(x, y)


def rijke_one_port_contour_cut(
    n: int = 128, beta_lo: str = ".699", beta_hi: str = ".701", b_max: str = "0.5"
) -> dict[str, Any]:
    """Certify a forbidden base root and necessary one-port repair resources.

    Fixed model with eight modes, twelve lag stages, heater at 1/4, port
    resonance pi and damping ratio .12. Only beta and real b in [0, b_max]
    vary. Floors are in port order, with None for exclusion at every finite
    coupling. Inconclusive base proofs raise ArithmeticError.
    """
    n = index(n)
    limit = _exact(b_max)
    if n < 1 or _exact(beta_lo) > _exact(beta_hi) or limit < 0:
        raise ValueError("invalid contour subdivision, beta interval or coupling")
    b2 = limit**2
    pi = pi_box()
    w, damping, sf, cf = _modes(pi)
    cw = [c * omega for c, omega in zip(cf, w)]
    base = _real_products(sf, cw)
    terms = [
        (_real_products(a, a), _real_products(a, sf), _real_products(cw, a))
        for a in _ports()
    ]
    gain = Z((frac(beta_lo)[0], frac(beta_hi)[1])) * Z(".5") * Z(root(frac(3)))
    center, slope = Z(".106", "3.368"), Z("2.38", "-2.585")
    worst_base = Fraction(0)
    ratios = [Fraction(0)] * 9
    directional = [0] * 9
    for offset in _edge_offsets(n):
        s = center + offset
        s2 = s * s
        iv = [(s2 + d * s + om * om).inv() for d, om in zip(damping, w)]
        lag = (Z(1) + s * Z(60).inv()).inv()
        H = gain
        for _ in range(12):
            H = H * lag
        # Rouché compares the base determinant factor F to a linear function
        # with one zero. All eliminated denominators have stable roots.
        F = Z(1) + H * _dot(base, iv)
        linear = slope * offset
        ratio = Fraction((F - linear).mag2()[1], linear.mag2()[0])
        if ratio >= 1:
            raise ArithmeticError("base root count inconclusive, refine the contour")
        worst_base = max(worst_base, ratio)
        inv_f, f2_lo = F.inv(), F.mag2()[0]
        transfer = s2 * (s2 + Z(".24") * pi * s + pi * pi).inv()
        for j, (aa, af, ca) in enumerate(terms):
            G = transfer * (F * _dot(aa, iv) - H * _dot(af, iv) * _dot(ca, iv))
            ratios[j] = max(ratios[j], Fraction(G.mag2()[1], f2_lo))
            # A crossing of F + b^2 G = 0 requires -G/F real and positive.
            direction = (-G) * inv_f
            if direction.y[0] <= 0 <= direction.y[1]:
                directional[j] = max(directional[j], direction.x[1])

    modulus = [j for j, r in enumerate(ratios, 1) if b2 * b2 * r < 1]
    excluded, floors = [], []
    for j, (r, d) in enumerate(zip(ratios, directional), 1):
        if j in modulus or b2 * d < S:
            excluded.append(j)
        if not d:
            floors.append(None)
        else:
            floors.append(max(isqrt(10**6 * r.denominator // r.numerator), 1000 * S // d))
    return {
        "certified_base_root": True,
        "max_base_ratio_sq": -_down(-worst_base),
        "modulus_excluded": modulus,
        "excluded_ports": excluded,
        "b2_floors_milli": floors,
        "n_edge_boxes": 4 * n,
    }


def rijke_witness_and_objective_check() -> dict[str, Any]:
    """Verify b=.5 at the center port and enclose the fixed-base optimum.

    The lower endpoint uses the witness. The upper endpoint independently
    replays the contour proof for the whole one-port family.
    """
    pi = pi_box()
    w, damping, sf, cf = _modes(pi)
    rt2 = Z(root(frac(2)))
    port = [rt2, Z(0), -rt2, Z(0)] * 2
    gain = Z((frac(".699")[0], frac(".701")[1])) * Z(root(frac(3))) * Z(".5")
    A = [[(0, 0)] * 30 for _ in range(30)]
    for i in range(8):
        A[i][i + 8] = neg(w[i].x)
        A[i + 8][i] = w[i].x
        A[i + 8][i + 8] = neg(damping[i].x)
        A[i + 8][27] = (gain * sf[i]).x
        A[16][i] = (Z(60) * cf[i]).x
        A[i + 8][29] = (Z("-.5") * port[i]).x
        A[29][i + 8] = neg(A[i + 8][29])
    for i in range(16, 28):
        A[i][i] = frac(-60)
        if i > 16:
            A[i][i - 1] = frac(60)
    A[28][29] = frac(1)
    A[29][28] = (-pi * pi).x
    A[29][29] = (Z("-.24") * pi).x
    for i in range(30):
        A[i][i] = add(A[i][i], frac(".01"))
    certified, margin = verify_lyapunov_interval(A)
    if not certified:
        raise ArithmeticError("inconclusive center-port Lyapunov proof")

    cut = rijke_one_port_contour_cut()
    floor = min(f for f in cut["b2_floors_milli"] if f is not None)
    qcap = Z("1.2") * Z(2) * pi * Z(".06") * Z(".06") * Z(1005) * Z(60) * Z(".25")
    if qcap.x[1] >= 500 * S:
        raise ArithmeticError("unexpected heater cap")
    mass = Z(2700) * pi * Z(".06") * Z(".001")
    q = Z(".7") * qcap
    lo = (q * (mass + Z(".025")).inv()).x[0]
    hi = (q * (mass + Z(Fraction(floor, 10_000))).inv()).x[1]
    # Round the objective endpoints outward to thousandths of W/kg.
    return {
        "certified": certified,
        "min_dominance_margin_scaled": margin,
        "alpha_upper_bound": -0.01,
        "objective_enclosure": [(lo * 1000 // S) / 1000, -(-hi * 1000 // S) / 1000],
        "units": "W/kg",
    }


def _check_dual(s: list[Fraction], cone: str, soc_blocks: Sequence[int] | None) -> None:
    if cone == "nonneg":
        if soc_blocks is not None or any(v < 0 for v in s):
            raise ValueError("expected a nonnegative dual without SOC blocks")
    elif cone == "soc":
        start = 0
        for size in ([len(s)] if soc_blocks is None else soc_blocks):
            stop = start + index(size)
            if stop <= start or stop > len(s):
                raise ValueError("invalid SOC block length")
            head = s[start]
            if head < 0 or head * head < sum(v * v for v in s[start + 1:stop]):
                raise ValueError("dual outside second-order cone")
            start = stop
        if start != len(s):
            raise ValueError("SOC blocks must cover the full dual")
    else:
        raise ValueError("unsupported dual cone")


def _endpoint(x: Scalar, lower: bool) -> Fraction | None:
    infinities = ("-inf", "-infinity") if lower else ("inf", "infinity", "+inf", "+infinity")
    return None if str(x).strip().lower() in infinities else _exact(x)


def verified_conic_lower_bound(
    c: Sequence[Scalar],
    A: Sequence[Sequence[Scalar]],
    b: Sequence[Scalar],
    G: Sequence[Sequence[Scalar]],
    h: Sequence[Scalar],
    ell: Sequence[Scalar],
    u: Sequence[Scalar],
    y: Sequence[Scalar],
    s: Sequence[Scalar],
    cone: str = "nonneg",
    *,
    soc_blocks: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Certify a cost lower bound for Ax=b, Gx-h in K, ell<=x<=u.

    Floats represent their exact binary values. Use strings or Decimals for
    decimal inputs. For K a product of second-order cones, pass consecutive
    block lengths in soc_blocks (default one block, time coordinate first).
    An infinite endpoint requires exact stationarity in that coordinate.
    """
    try:
        residual = [_exact(x) for x in c]
        dual = [_exact(x) for x in s]
        _check_dual(dual, cone, soc_blocks)
        bound = Fraction(0)
        for matrix, rhs, weights in ((A, b, y), (G, h, dual)):
            for row, target, weight in zip(matrix, rhs, weights, strict=True):
                if len(row) != len(residual):
                    raise ValueError("constraint width does not match the objective")
                multiplier = _exact(weight)
                bound += multiplier * _exact(target)
                for i, value in enumerate(row):
                    residual[i] -= multiplier * _exact(value)

        for r, lower, upper in zip(residual, ell, u, strict=True):
            lo = _endpoint(lower, lower=True)
            hi = _endpoint(upper, lower=False)
            if lo is None or hi is None:
                if r:
                    raise ValueError("infinite bound with nonzero residual")
            elif lo > hi:
                raise ValueError("lower bound exceeds upper bound")
            else:
                bound += min(lo * r, hi * r)
        return {
            "valid": True,
            "lower_bound": _down(bound),
            "lower_bound_exact": str(bound),
            "reason": "verified",
        }
    except (ArithmeticError, TypeError, ValueError) as exc:
        return {
            "valid": False,
            "lower_bound": -inf,
            "lower_bound_exact": "",
            "reason": str(exc),
        }
