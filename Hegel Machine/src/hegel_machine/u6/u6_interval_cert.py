"""Pure-stdlib, genuinely outward-enclosing interval & exact-rational certification engine
for Hegel Machine U6 (`U6_FROZEN_SPEC_v5`, Appendix C.2 & Round-5 Section 5).

Guarantees:
1. ZERO reliance on C libm transcendental functions (`math.exp/tanh/sin/sqrt` are NEVER
   used for certification enclosures).
2. All basic arithmetic (+, -, *, /, sqrt) uses IEEE-754-2008 correctly-rounded
   `decimal.Decimal` contexts (`prec=40`) under explicit `ROUND_FLOOR` / `ROUND_CEILING`.
3. Transcendental functions (`exp`, `tanh`, `sin`) use proved Lagrange Taylor-remainder
   enclosures evaluated strictly in directed-rounding `Decimal` arithmetic.
4. Generated float64 parameters preserve their exact binary rational value via
   `Fraction(float_val)` (never rounded decimal surrogates).
5. Acceptance compares squared lower bounds directly against exact `(301/1000)^2 =
   90601/1000000` (`Decimal("0.090601")`), and any displayed RMSE lower bound uses
   verified downward-rounded square root and downward float64 conversion.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from typing import Callable, Dict, List, Sequence, Tuple

from .u6_manifest import (
    FALSE_STAGE1_LINEAR_TYPES,
    POLYNOMIAL_TRUTH_TYPES,
    U6_FALSE_CERT_SQ_DEN,
    U6_FALSE_CERT_SQ_NUM,
)

# 40-digit directed-rounding IEEE-754-2008 decimal contexts + 100-digit exact product context
_CTX_DN = Context(prec=40, rounding=ROUND_FLOOR)
_CTX_UP = Context(prec=40, rounding=ROUND_CEILING)
_CTX_EXACT = Context(prec=100, rounding=ROUND_FLOOR)

CERT_SQ_THRESH_FRAC = Fraction(U6_FALSE_CERT_SQ_NUM, U6_FALSE_CERT_SQ_DEN)
CERT_SQ_THRESH_DEC = Decimal("0.090601")

# Rigorous 40-digit enclosure of pi: PI_LO < pi < PI_HI
PI_LO = Decimal("3.141592653589793238462643383279502884197")
PI_HI = Decimal("3.141592653589793238462643383279502884198")
ZERO_D = Decimal(0)
ONE_D = Decimal(1)
TWO_D = Decimal(2)

# Precomputed factorials for proved Taylor remainders
_FACT_DEC: Tuple[Decimal, ...] = tuple(Decimal(math.factorial(k)) for k in range(80))


def _dn_add(a: Decimal, b: Decimal) -> Decimal:
    return _CTX_DN.add(a, b)


def _up_add(a: Decimal, b: Decimal) -> Decimal:
    return _CTX_UP.add(a, b)


def _dn_sub(a: Decimal, b: Decimal) -> Decimal:
    return _CTX_DN.subtract(a, b)


def _up_sub(a: Decimal, b: Decimal) -> Decimal:
    return _CTX_UP.subtract(a, b)


def _dn_mul(a: Decimal, b: Decimal) -> Decimal:
    return _CTX_DN.multiply(a, b)


def _up_mul(a: Decimal, b: Decimal) -> Decimal:
    return _CTX_UP.multiply(a, b)


def _dn_div(a: Decimal, b: Decimal) -> Decimal:
    return _CTX_DN.divide(a, b)


def _up_div(a: Decimal, b: Decimal) -> Decimal:
    return _CTX_UP.divide(a, b)


def _dn_sqrt(a: Decimal) -> Decimal:
    """Directed downward square root verified in exact arithmetic: s*s <= a.

    Note: Python decimal.Context.sqrt() always uses ROUND_HALF_EVEN regardless of
    context rounding mode, so exact squaring + directed ULP adjustment is mandatory.
    """
    if a <= ZERO_D:
        return ZERO_D
    s = _CTX_DN.sqrt(a)
    while _CTX_EXACT.multiply(s, s) > a:
        s = _CTX_DN.next_minus(s)
    assert _CTX_EXACT.multiply(s, s) <= a
    return s


def _up_sqrt(a: Decimal) -> Decimal:
    """Directed upward square root verified in exact arithmetic: s*s >= a."""
    if a <= ZERO_D:
        return ZERO_D
    s = _CTX_UP.sqrt(a)
    while _CTX_EXACT.multiply(s, s) < a:
        s = _CTX_UP.next_plus(s)
    assert _CTX_EXACT.multiply(s, s) >= a
    return s


def dec_to_float_dn(d: Decimal) -> float:
    """Convert Decimal to IEEE-754 float64 guaranteed <= d."""
    if d == ZERO_D:
        return 0.0
    f = float(d)
    while Decimal.from_float(f) > d:
        f = math.nextafter(f, -math.inf)
    assert Decimal.from_float(f) <= d
    return 0.0 if f == 0.0 else f


def dec_to_float_up(d: Decimal) -> float:
    """Convert Decimal to IEEE-754 float64 guaranteed >= d."""
    if d == ZERO_D:
        return 0.0
    f = float(d)
    while Decimal.from_float(f) < d:
        f = math.nextafter(f, +math.inf)
    assert Decimal.from_float(f) >= d
    return 0.0 if f == 0.0 else f


def downward_sqrt_to_float(val_sq_lo: Decimal) -> float:
    """Directed downward square root converted downward to float64 with exact Fraction proof:
    Fraction(f)**2 <= Fraction(val_sq_lo)."""
    if val_sq_lo <= ZERO_D:
        return 0.0
    f = dec_to_float_dn(_dn_sqrt(val_sq_lo))
    val_frac = Fraction(val_sq_lo)
    while f > 0.0 and Fraction(f) * Fraction(f) > val_frac:
        f = math.nextafter(f, -math.inf)
    assert Fraction(f) * Fraction(f) <= val_frac
    return 0.0 if f == 0.0 else f


class DIV:
    """Directed-rounding 40-digit Decimal Interval [lo, hi]."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: Decimal, hi: Decimal | None = None) -> None:
        self.lo = lo
        self.hi = lo if hi is None else hi
        if self.lo > self.hi:
            raise ValueError(f"Invalid interval [{self.lo}, {self.hi}]")

    @staticmethod
    def from_str(s: str) -> "DIV":
        d = Decimal(s)
        return DIV(d, d)

    @staticmethod
    def from_int(n: int) -> "DIV":
        d = Decimal(n)
        return DIV(d, d)

    @staticmethod
    def from_fraction(f: Fraction) -> "DIV":
        num = Decimal(f.numerator)
        den = Decimal(f.denominator)
        return DIV(_dn_div(num, den), _up_div(num, den))

    @staticmethod
    def from_float_exact(x: float) -> "DIV":
        """Preserve exact binary float64 value via Fraction(float)."""
        return DIV.from_fraction(Fraction(float(x)))

    def __repr__(self) -> str:
        return f"DIV({self.lo}, {self.hi})"

    def __neg__(self) -> "DIV":
        return DIV(self.hi.copy_negate(), self.lo.copy_negate())

    def __add__(self, other: "DIV") -> "DIV":
        return DIV(_dn_add(self.lo, other.lo), _up_add(self.hi, other.hi))

    def __sub__(self, other: "DIV") -> "DIV":
        return DIV(_dn_sub(self.lo, other.hi), _up_sub(self.hi, other.lo))

    def __mul__(self, other: "DIV") -> "DIV":
        a, b = self.lo, self.hi
        c, d = other.lo, other.hi
        p_dn = (_dn_mul(a, c), _dn_mul(a, d), _dn_mul(b, c), _dn_mul(b, d))
        p_up = (_up_mul(a, c), _up_mul(a, d), _up_mul(b, c), _up_mul(b, d))
        return DIV(min(p_dn), max(p_up))

    def __truediv__(self, other: "DIV") -> "DIV":
        if other.lo <= ZERO_D <= other.hi:
            raise ZeroDivisionError(f"Interval division across zero: {other}")
        a, b = self.lo, self.hi
        c, d = other.lo, other.hi
        q_dn = (_dn_div(a, c), _dn_div(a, d), _dn_div(b, c), _dn_div(b, d))
        q_up = (_up_div(a, c), _up_div(a, d), _up_div(b, c), _up_div(b, d))
        return DIV(min(q_dn), max(q_up))

    def sq(self) -> "DIV":
        if self.lo >= ZERO_D:
            return DIV(_dn_mul(self.lo, self.lo), _up_mul(self.hi, self.hi))
        if self.hi <= ZERO_D:
            return DIV(_dn_mul(self.hi, self.hi), _up_mul(self.lo, self.lo))
        m = max(self.lo.copy_negate(), self.hi)
        return DIV(ZERO_D, _up_mul(m, m))

    def abs_div(self) -> "DIV":
        if self.lo >= ZERO_D:
            return self
        if self.hi <= ZERO_D:
            return DIV(self.hi.copy_negate(), self.lo.copy_negate())
        return DIV(ZERO_D, max(self.lo.copy_negate(), self.hi))

    def pow_pos_int(self, n: int) -> "DIV":
        if n == 1:
            return self
        if n == 2:
            return self.sq()
        if n == 3:
            lo = _dn_mul(_dn_mul(self.lo, self.lo), self.lo) if self.lo >= ZERO_D else _dn_mul(_up_mul(self.lo, self.lo), self.lo)
            hi = _up_mul(_up_mul(self.hi, self.hi), self.hi) if self.hi >= ZERO_D else _up_mul(_dn_mul(self.hi, self.hi), self.hi)
            return DIV(lo, hi)
        if n == 4:
            return self.sq().sq()
        raise ValueError(f"Unsupported integer power {n}")

    def sqrt(self) -> "DIV":
        if self.lo < ZERO_D:
            raise ValueError(f"Interval sqrt on negative range {self}")
        return DIV(_dn_sqrt(self.lo), _up_sqrt(self.hi))


def exp_point_div(x: Decimal) -> DIV:
    """Rigorous outward enclosure of exp(x) for any |x| <= 50 using range-halving +
    18-term Taylor polynomial with proved Lagrange remainder bound.

    Proof: Let y = x / 2^k with |y| <= 1/8.
    Then |exp(y) - sum_{j=0}^{17} y^j/j!| <= exp(1/8) * (1/8)^18 / 18! < 2 * (1/8)^18 / 18! < 1e-31.
    Squaring the resulting positive interval k times strictly preserves containment.
    """
    x_abs = x.copy_abs()
    if x_abs > Decimal("50"):
        raise ValueError(f"exp_point_div domain guard violated: |x|={x_abs} > 50")
    k = 0
    scale_int = 1
    while x_abs > _dn_mul(Decimal("0.125"), Decimal(scale_int)):
        k += 1
        scale_int <<= 1
    scale = Decimal(scale_int)
    y_iv = DIV(_dn_div(x, scale), _up_div(x, scale))
    # Accumulate sum_{j=0}^{17} y^j / j! in outward interval arithmetic
    s = DIV(ONE_D, ONE_D)
    y_pow = DIV(ONE_D, ONE_D)
    for j in range(1, 18):
        y_pow = y_pow * y_iv
        s = s + (y_pow / DIV(_FACT_DEC[j], _FACT_DEC[j]))
    # Proved remainder bound: e^(1/8) < 2, |y| <= 1/8 => rem <= 2 * (1/8)^18 / 18! < 1e-31
    rem = Decimal("1e-30")
    res = DIV(max(ZERO_D, _dn_sub(s.lo, rem)), _up_add(s.hi, rem))
    for _ in range(k):
        res = res.sq()
    return res


def exp_div(iv: DIV) -> DIV:
    """exp is strictly increasing: enclose endpoints."""
    lo_iv = exp_point_div(iv.lo)
    hi_iv = exp_point_div(iv.hi)
    return DIV(lo_iv.lo, hi_iv.hi)


def tanh_point_div(x: Decimal) -> DIV:
    """Rigorous outward enclosure of tanh(x) = 1 - 2 / (exp(2x) + 1) (strictly increasing)."""
    if x >= ZERO_D:
        # Use 1 - 2/(e^{2x} + 1); strictly increasing in e^{2x}
        e2 = exp_point_div(_up_mul(TWO_D, x))
        e2_lo = exp_point_div(_dn_mul(TWO_D, x)).lo
        e2_hi = e2.hi
        # For u > 0, f(u) = 1 - 2/(u+1) is strictly increasing:
        # lo = 1 - 2/(e2_lo + 1) rounded down -> need upper bound on 2/(e2_lo + 1) -> lower bound on e2_lo + 1
        denom_lo = _dn_add(e2_lo, ONE_D)
        denom_hi = _up_add(e2_hi, ONE_D)
        lo = _dn_sub(ONE_D, _up_div(TWO_D, denom_lo))
        hi = _up_sub(ONE_D, _dn_div(TWO_D, denom_hi))
        return DIV(max(Decimal("-1"), lo), min(ONE_D, hi))
    # Odd symmetry: tanh(-|x|) = -tanh(|x|) using exact zero-rounding copy_negate
    pos = tanh_point_div(x.copy_negate())
    return -pos


def tanh_div(iv: DIV) -> DIV:
    """tanh is strictly increasing: enclose endpoints."""
    lo_iv = tanh_point_div(iv.lo)
    hi_iv = tanh_point_div(iv.hi)
    return DIV(lo_iv.lo, hi_iv.hi)


def sin_point_div(x: Decimal) -> DIV:
    """Rigorous outward enclosure of sin(x) for |x| <= 12 via 36 odd Taylor terms (deg 71).

    Proof: |sin^{(73)}(xi)| <= 1 => |R_71(x)| <= |x|^73 / 73! <= 12^73 / 73! < 1e-26.
    """
    if x.copy_abs() > Decimal("12"):
        return DIV(Decimal("-1"), ONE_D)
    x_iv = DIV(x, x)
    x2_iv = x_iv.sq()
    s = DIV(ZERO_D, ZERO_D)
    term_num = x_iv
    for m in range(36):  # degrees 1, 3, ..., 71
        deg = 2 * m + 1
        term = term_num / DIV(_FACT_DEC[deg], _FACT_DEC[deg])
        if m % 2 == 0:
            s = s + term
        else:
            s = s - term
        term_num = term_num * x2_iv
    # Proved remainder: |12|^73 / 73! = 1.34e-27 < 1e-26
    rem = Decimal("1e-26")
    return DIV(max(Decimal("-1"), _dn_sub(s.lo, rem)), min(ONE_D, _up_add(s.hi, rem)))


def sin_div(iv: DIV) -> DIV:
    """Rigorous outward enclosure of sin([a, b]) with proved stationary-point checks."""
    a, b = iv.lo, iv.hi
    if a.copy_abs() > Decimal("12") or b.copy_abs() > Decimal("12") or _dn_sub(b, a) >= _up_mul(TWO_D, PI_HI):
        return DIV(Decimal("-1"), ONE_D)
    sa = sin_point_div(a)
    sb = sin_point_div(b)
    lo = min(sa.lo, sb.lo)
    hi = max(sa.hi, sb.hi)
    # Check if any stationary point (2k + 1)*pi/2 overlaps [a, b]
    half_pi_lo = _dn_div(PI_LO, TWO_D)
    half_pi_hi = _up_div(PI_HI, TWO_D)
    k_min = int(_CTX_DN.divide_int(a, Decimal(3))) - 2
    k_max = int(_CTX_UP.divide_int(b, Decimal(3))) + 2
    for k in range(k_min, k_max + 1):
        mult = Decimal(2 * k + 1)
        if mult >= ZERO_D:
            st_lo = _dn_mul(mult, half_pi_lo)
            st_hi = _up_mul(mult, half_pi_hi)
        else:
            st_lo = _dn_mul(mult, half_pi_hi)
            st_hi = _up_mul(mult, half_pi_lo)
        # Overlap test: [st_lo, st_hi] intersects [a, b]
        if st_hi >= a and st_lo <= b:
            if k % 2 == 0:
                hi = ONE_D  # +1 maximum
            else:
                lo = Decimal("-1")  # -1 minimum
    return DIV(lo, hi)


def relke_factor_div(xj: DIV) -> DIV:
    """Rigorous outward enclosure of (1 - xj^2)^(-1/2) - 1 on |xj| <= 0.92."""
    ax = xj.abs_div()
    if ax.hi >= Decimal("0.95"):
        raise ValueError(f"relke domain guard violated: {xj}")
    # Strictly increasing in |x| >= 0:
    # Lower bound at ax.lo: need lower bound on (1 - ax.lo^2)^(-1/2) -> upper bound on 1 - ax.lo^2 -> lower bound on ax.lo^2
    sq_lo_dn = _dn_mul(ax.lo, ax.lo)
    one_m_sq_up = _up_sub(ONE_D, sq_lo_dn)
    den_up = _up_sqrt(one_m_sq_up)
    val_lo = max(ZERO_D, _dn_sub(_dn_div(ONE_D, den_up), ONE_D))

    # Upper bound at ax.hi: need upper bound on (1 - ax.hi^2)^(-1/2) -> lower bound on 1 - ax.hi^2 -> upper bound on ax.hi^2
    sq_hi_up = _up_mul(ax.hi, ax.hi)
    one_m_sq_dn = _dn_sub(ONE_D, sq_hi_up)
    den_dn = _dn_sqrt(one_m_sq_dn)
    val_hi = _up_sub(_up_div(ONE_D, den_dn), ONE_D)
    return DIV(val_lo, val_hi)


# === Exact Rational Moments & Stage-1 Gram Inversion ===
def exact_box_moment(a: Fraction, b: Fraction, m: int) -> Fraction:
    """Exact rational moment E[X^m] for X ~ Uniform[a, b]."""
    if m == 0:
        return Fraction(1)
    return (b ** (m + 1) - a ** (m + 1)) / (Fraction(m + 1) * (b - a))


def exact_stage1_gram_inv_rational(
    box2_frac: Tuple[Tuple[Fraction, Fraction], Tuple[Fraction, Fraction]],
    basis_id: int,
) -> List[List[Fraction]]:
    """Exact rational G^{-1} for Stage-1 universal-guard polynomial bases {8, 9, 11, 13}."""
    (a0, b0), (a1, b1) = box2_frac
    m0 = [exact_box_moment(a0, b0, k) for k in range(9)]
    m1 = [exact_box_moment(a1, b1, k) for k in range(9)]
    if basis_id == 8:  # [x0*x1, 1]
        G = [
            [m0[2] * m1[2], m0[1] * m1[1]],
            [m0[1] * m1[1], Fraction(1)],
        ]
    elif basis_id == 9:  # [x0^2, x1^2, 1]
        G = [
            [m0[4], m0[2] * m1[2], m0[2]],
            [m0[2] * m1[2], m1[4], m1[2]],
            [m0[2], m1[2], Fraction(1)],
        ]
    elif basis_id == 11:  # [x0^4 - x1^4, x0 - x1]
        G = [
            [m0[8] - 2 * m0[4] * m1[4] + m1[8], m0[5] - m0[4] * m1[1] - m0[1] * m1[4] + m1[5]],
            [m0[5] - m0[4] * m1[1] - m0[1] * m1[4] + m1[5], m0[2] - 2 * m0[1] * m1[1] + m1[2]],
        ]
    elif basis_id == 13:  # [x0, x0^3, x1]
        G = [
            [m0[2], m0[4], m0[1] * m1[1]],
            [m0[4], m0[6], m0[3] * m1[1]],
            [m0[1] * m1[1], m0[3] * m1[1], m1[2]],
        ]
    else:
        raise ValueError(f"basis_id {basis_id} not in Stage-1 linear bases {FALSE_STAGE1_LINEAR_TYPES}")

    # Exact Gauss-Jordan inversion over Fraction
    k = len(G)
    aug = [row[:] + [Fraction(1 if i == j else 0) for j in range(k)] for i, row in enumerate(G)]
    for i in range(k):
        piv = aug[i][i]
        if piv == 0:
            raise ValueError(f"Singular Gram matrix for basis_id={basis_id}")
        aug[i] = [v / piv for v in aug[i]]
        for r in range(k):
            if r != i:
                fac = aug[r][i]
                aug[r] = [aug[r][c] - fac * aug[i][c] for c in range(2 * k)]
    return [row[k:] for row in aug]


# === Path 1A: Exact Rational Stage-1 Certificate for Polynomial Truths {8, 9, 11, 13, 21} ===
def _poly_terms_for_truth(type_id: int, params_frac: Sequence[Fraction]) -> List[Tuple[Fraction, Tuple[int, ...]]]:
    """Return exact multivariate polynomial terms [(coeff, (e0, e1[, e2]))]."""
    p = list(params_frac)
    if type_id == 8:
        return [(p[0], (1, 1)), (p[1], (0, 0))]
    if type_id == 9:
        return [(p[0], (2, 0)), (p[1], (0, 2)), (p[2], (0, 0))]
    if type_id == 11:
        return [(p[0], (4, 0)), (-p[0], (0, 4)), (p[1], (1, 0)), (-p[1], (0, 1))]
    if type_id == 13:
        return [(p[0], (1, 0)), (p[1], (3, 0)), (p[2], (0, 1))]
    if type_id == 21:
        return [(p[0], (1, 0, 0)), (p[1], (3, 0, 0)), (p[2], (0, 1, 0)), (p[3], (0, 0, 1))]
    raise ValueError(f"type_id={type_id} is not a polynomial truth")


def _stage1_basis_poly(basis_id: int, dim: int) -> List[List[Tuple[Fraction, Tuple[int, ...]]]]:
    pad = (0,) * (dim - 2)
    if basis_id == 8:
        return [[(Fraction(1), (1, 1) + pad)], [(Fraction(1), (0, 0) + pad)]]
    if basis_id == 9:
        return [[(Fraction(1), (2, 0) + pad)], [(Fraction(1), (0, 2) + pad)], [(Fraction(1), (0, 0) + pad)]]
    if basis_id == 11:
        return [
            [(Fraction(1), (4, 0) + pad), (Fraction(-1), (0, 4) + pad)],
            [(Fraction(1), (1, 0) + pad), (Fraction(-1), (0, 1) + pad)],
        ]
    if basis_id == 13:
        return [[(Fraction(1), (1, 0) + pad)], [(Fraction(1), (3, 0) + pad)], [(Fraction(1), (0, 1) + pad)]]
    raise ValueError(f"Unsupported Stage-1 basis_id={basis_id}")


@dataclass(frozen=True)
class CertResult:
    certified_pass: bool
    method: str  # 'exact_rational_stage1', 'interval_enclosure_stage1', 'uniform_stage2_proof'
    res2_lo_dec: Decimal
    rmse_lo_float: float
    exact_res2_frac: Fraction | None = None


def certify_stage1_exact_rational(
    truth_type_id: int,
    truth_params_frac: Sequence[Fraction],
    box_frac: Sequence[Tuple[Fraction, Fraction]],
    basis_id: int,
) -> CertResult:
    """Path 1A: Exact rational unconstrained L2 projection residual for polynomial truths."""
    if truth_type_id not in POLYNOMIAL_TRUTH_TYPES:
        raise ValueError(f"Path 1A requires polynomial truth, got {truth_type_id}")
    dim = len(box_frac)
    moments = [[exact_box_moment(a, b, m) for m in range(10)] for a, b in box_frac]

    def E_poly(terms: Sequence[Tuple[Fraction, Tuple[int, ...]]]) -> Fraction:
        acc = Fraction(0)
        for coeff, exps in terms:
            prod = coeff
            for axis, e in enumerate(exps):
                prod *= moments[axis][e]
            acc += prod
        return acc

    def mul_poly(P, Q):
        return [
            (c1 * c2, tuple(e1 + e2 for e1, e2 in zip(ex1, ex2)))
            for c1, ex1 in P
            for c2, ex2 in Q
        ]

    f_terms = _poly_terms_for_truth(truth_type_id, truth_params_frac)
    basis_polys = _stage1_basis_poly(basis_id, dim)
    Ginv = exact_stage1_gram_inv_rational((box_frac[0], box_frac[1]), basis_id)
    bvec = [E_poly(mul_poly(phi, f_terms)) for phi in basis_polys]
    cval = E_poly(mul_poly(f_terms, f_terms))
    k = len(basis_polys)
    quad = Fraction(0)
    for i in range(k):
        for j in range(k):
            quad += bvec[i] * Ginv[i][j] * bvec[j]
    res2_exact = cval - quad
    if res2_exact < 0:
        res2_exact = Fraction(0)
    res2_lo_dec = DIV.from_fraction(res2_exact).lo
    certified_pass = res2_exact >= CERT_SQ_THRESH_FRAC
    return CertResult(
        certified_pass=certified_pass,
        method="exact_rational_stage1",
        res2_lo_dec=res2_lo_dec,
        rmse_lo_float=downward_sqrt_to_float(res2_lo_dec),
        exact_res2_frac=res2_exact,
    )


# === Path 1B: Outward-Rounded Kink-Split Cell-Interval Stage-1 Certificate ===
def _split_axis_exact_frac(a: Fraction, b: Fraction, n_cells: int) -> List[Tuple[DIV, DIV]]:
    """Split [a, b] into n_cells subintervals, ALWAYS splitting exactly at 0 if a < 0 < b."""
    pts: List[Fraction] = []
    if a < 0 < b:
        n1 = max(1, int(round(n_cells * float(-a / (b - a)))))
        n2 = max(1, n_cells - n1)
        for i in range(n1):
            pts.append(a + (-a) * Fraction(i, n1))
        for j in range(n2 + 1):
            pts.append(b * Fraction(j, n2))
    else:
        for i in range(n_cells + 1):
            pts.append(a + (b - a) * Fraction(i, n_cells))
    width_tot = b - a
    cells: List[Tuple[DIV, DIV]] = []
    for u, v in zip(pts[:-1], pts[1:]):
        x_iv = DIV(DIV.from_fraction(u).lo, DIV.from_fraction(v).hi)
        w_iv = DIV.from_fraction((v - u) / width_tot)
        cells.append((x_iv, w_iv))
    return cells


def _eval_truth_div(type_id: int, p_divs: Sequence[DIV], xs: Sequence[DIV]) -> DIV:
    """Evaluate non-polynomial truth mechanism strictly inside outward-rounded DIV backend."""
    if type_id == 10:  # p0 * tanh(p1*x0) * tanh(p2*x1) + p3
        return p_divs[0] * (tanh_div(p_divs[1] * xs[0]) * tanh_div(p_divs[2] * xs[1])) + p_divs[3]
    if type_id == 12:  # p0*x0/(p1+|x0|) + p2*x1/(p3+|x1|)
        t0 = (p_divs[0] * xs[0]) / (p_divs[1] + xs[0].abs_div())
        t1 = (p_divs[2] * xs[1]) / (p_divs[3] + xs[1].abs_div())
        return t0 + t1
    if type_id == 14:  # p0*x0/(x1 - p1) - p2/x1^2
        return (p_divs[0] * xs[0]) / (xs[1] - p_divs[1]) - p_divs[2] / xs[1].sq()
    if type_id == 15:  # p0*x0*((1-x1^2)^(-1/2) - 1)
        return p_divs[0] * xs[0] * relke_factor_div(xs[1])
    if type_id == 16:  # p0*x0 / (p1*(1 + p2*x1) + x0)
        return (p_divs[0] * xs[0]) / (p_divs[1] * (DIV.from_int(1) + p_divs[2] * xs[1]) + xs[0])
    if type_id == 17:  # p0*exp(-p1/(1+x0))*x1*(1 - p2*x1)
        ex = exp_div(-(p_divs[1] / (DIV.from_int(1) + xs[0])))
        return p_divs[0] * ex * xs[1] * (DIV.from_int(1) - p_divs[2] * xs[1])
    if type_id == 18:  # p0*exp(-p1*|x0|)*sin(p2*x1) + p3
        ex = exp_div(-(p_divs[1] * xs[0].abs_div()))
        return p_divs[0] * ex * sin_div(p_divs[2] * xs[1]) + p_divs[3]
    if type_id == 19:  # p0*x0/(p1+|x0|) + p2*x1*x2 + p3
        return (p_divs[0] * xs[0]) / (p_divs[1] + xs[0].abs_div()) + (p_divs[2] * (xs[1] * xs[2]) + p_divs[3])
    if type_id == 20:  # exp(-p0*|x0|)*(p1*x1 + p2*x2) + p3
        ex = exp_div(-(p_divs[0] * xs[0].abs_div()))
        return ex * (p_divs[1] * xs[1] + p_divs[2] * xs[2]) + p_divs[3]
    if type_id == 22:  # p0*tanh(p1*x0) + p2*x1*x2 + p3
        return p_divs[0] * tanh_div(p_divs[1] * xs[0]) + (p_divs[2] * (xs[1] * xs[2]) + p_divs[3])
    raise ValueError(f"Unsupported non-polynomial truth type_id={type_id}")


def _eval_stage1_basis_div(basis_id: int, x0: DIV, x1: DIV) -> List[DIV]:
    if basis_id == 8:
        return [x0 * x1, DIV(ONE_D, ONE_D)]
    if basis_id == 9:
        return [x0.sq(), x1.sq(), DIV(ONE_D, ONE_D)]
    if basis_id == 11:
        return [x0.pow_pos_int(4) - x1.pow_pos_int(4), x0 - x1]
    if basis_id == 13:
        return [x0, x0.pow_pos_int(3), x1]
    raise ValueError(f"Unsupported Stage-1 basis_id={basis_id}")


def certify_stage1_interval_enclosure(
    truth_type_id: int,
    truth_params_frac: Sequence[Fraction],
    box_frac: Sequence[Tuple[Fraction, Fraction]],
    basis_id: int,
    n_cells_2d: int = 32,
    n_cells_3d: int = 12,
) -> CertResult:
    """Path 1B: Rigorous outward-rounded kink-split interval lower enclosure for Stage 1."""
    dim = len(box_frac)
    n_cells = n_cells_2d if dim == 2 else n_cells_3d
    Ginv_rat = exact_stage1_gram_inv_rational((box_frac[0], box_frac[1]), basis_id)
    k = len(Ginv_rat)
    Ginv_div = [[DIV.from_fraction(v) for v in row] for row in Ginv_rat]
    p_divs = [DIV.from_fraction(v) for v in truth_params_frac]
    axes = [_split_axis_exact_frac(a, b, n_cells) for a, b in box_frac]

    c_div = DIV(ZERO_D, ZERO_D)
    b_divs = [DIV(ZERO_D, ZERO_D) for _ in range(k)]

    for combo in itertools.product(*axes):
        xs = [c[0] for c in combo]
        w = combo[0][1]
        for c in combo[1:]:
            w = w * c[1]
        fv = _eval_truth_div(truth_type_id, p_divs, xs)
        c_div = c_div + w * fv.sq()
        phis = _eval_stage1_basis_div(basis_id, xs[0], xs[1])
        for j in range(k):
            b_divs[j] = b_divs[j] + w * (phis[j] * fv)

    # Exact upper bound on sup_{b in B} b^T G^{-1} b via convexity over 2^k <= 8 corners
    max_q_hi = ZERO_D
    for bits in itertools.product((0, 1), repeat=k):
        v = [DIV(b_divs[j].lo if bits[j] == 0 else b_divs[j].hi) for j in range(k)]
        q = DIV(ZERO_D, ZERO_D)
        for i in range(k):
            for j in range(k):
                q = q + v[i] * Ginv_div[i][j] * v[j]
        if q.hi > max_q_hi:
            max_q_hi = q.hi

    res2_lo = max(ZERO_D, _dn_sub(c_div.lo, max_q_hi))
    certified_pass = res2_lo >= CERT_SQ_THRESH_DEC
    return CertResult(
        certified_pass=certified_pass,
        method="interval_enclosure_stage1",
        res2_lo_dec=res2_lo,
        rmse_lo_float=downward_sqrt_to_float(res2_lo),
        exact_res2_frac=None,
    )


def certify_stage1(
    truth_type_id: int,
    truth_params: Sequence[float | Fraction],
    box_str: Sequence[Tuple[str, str]],
    basis_id: int,
    n_cells_2d: int = 32,
    n_cells_3d: int = 12,
) -> CertResult:
    """Unified Stage-1 certificator: exact rational Path 1A for polynomials,
    outward-rounded kink-split Path 1B for non-polynomials."""
    params_frac = [
        p if isinstance(p, Fraction) else Fraction(float(p))
        for p in truth_params
    ]
    box_frac = [(Fraction(a), Fraction(b)) for a, b in box_str]
    if truth_type_id in POLYNOMIAL_TRUTH_TYPES:
        return certify_stage1_exact_rational(truth_type_id, params_frac, box_frac, basis_id)
    return certify_stage1_interval_enclosure(
        truth_type_id, params_frac, box_frac, basis_id,
        n_cells_2d=n_cells_2d, n_cells_3d=n_cells_3d,
    )


# === Table C.2b: Directed-Rounding Verifier for ALL 15 Stage-2 Uniform Proofs ===
def _ln_point_div(x: Decimal) -> DIV:
    """Rigorous outward enclosure of ln(x) for x >= 1 via atanh reduction:
    ln(u) = 2 * sum_{m=0}^{34} z^(2m+1)/(2m+1) where z = (u-1)/(u+1), |z| <= 1/3 after sqrt halving."""
    if x < ONE_D:
        raise ValueError(f"_ln_point_div requires x >= 1, got {x}")
    k = 0
    u_iv = DIV(x, x)
    # Halve by sqrt until u_iv.hi <= 2 => z = (u-1)/(u+1) <= 1/3
    while u_iv.hi > TWO_D:
        u_iv = u_iv.sqrt()
        k += 1
    z_iv = (u_iv - DIV(ONE_D, ONE_D)) / (u_iv + DIV(ONE_D, ONE_D))
    z2_iv = z_iv.sq()
    s = DIV(ZERO_D, ZERO_D)
    z_pow = z_iv
    for m in range(35):  # deg 1..69, rem <= 2 * (1/3)^71 / 71 * (9/8) < 1e-34
        deg = Decimal(2 * m + 1)
        s = s + z_pow / DIV(deg, deg)
        z_pow = z_pow * z2_iv
    rem = Decimal("1e-31")
    ln_u = DIV(_dn_sub(_dn_mul(TWO_D, s.lo), rem), _up_add(_up_mul(TWO_D, s.hi), rem))
    scale = Decimal(2 ** k)
    return ln_u * DIV(scale, scale)


def _asin_point_div(x: Decimal) -> DIV:
    """Rigorous outward enclosure of arcsin(x) for x in [0, 0.90] via exact identity
    arcsin(x) = pi/2 - 2*arcsin(sqrt((1-x)/2)) when x > 0.5 so |arg| <= 0.5."""
    if x > Decimal("0.5"):
        # sqrt((1 - x) / 2) <= 0.5
        t_iv = ((DIV(ONE_D, ONE_D) - DIV(x, x)) / DIV(TWO_D, TWO_D)).sqrt()
        # arcsin strictly increasing: enclose endpoints
        a_lo = _asin_point_div(t_iv.lo)
        a_hi = _asin_point_div(t_iv.hi)
        half_pi = DIV(_dn_div(PI_LO, TWO_D), _up_div(PI_HI, TWO_D))
        return half_pi - DIV(TWO_D, TWO_D) * DIV(a_lo.lo, a_hi.hi)
    # Direct Taylor series for 0 <= x <= 0.5: sum_{n=0}^{54} ((2n)! / (4^n (n!)^2 (2n+1))) x^(2n+1)
    # Remainder <= (0.5)^111 / (1 - 0.25) < 1e-32!
    x_iv = DIV(x, x)
    x2_iv = x_iv.sq()
    s = DIV(ZERO_D, ZERO_D)
    coeff = DIV(ONE_D, ONE_D)
    x_pow = x_iv
    for n in range(55):
        denom = DIV(Decimal(2 * n + 1), Decimal(2 * n + 1))
        s = s + (coeff * x_pow) / denom
        x_pow = x_pow * x2_iv
        num_f = DIV(Decimal(2 * n + 1), Decimal(2 * n + 1))
        den_f = DIV(Decimal(2 * n + 2), Decimal(2 * n + 2))
        coeff = coeff * num_f / den_f
    rem = Decimal("1e-31")
    return DIV(max(ZERO_D, _dn_sub(s.lo, rem)), _up_add(s.hi, rem))


def verify_all_15_stage2_uniform_bounds() -> Dict[int, CertResult]:
    """Compute and certify ALL 15 Table C.2b uniform continuous-parameter-box Stage-2
    lower bounds strictly inside our directed-rounding Decimal/Fraction backend!"""
    out: Dict[int, CertResult] = {}

    def _pack(res2_lo: Decimal, exact_f: Fraction | None = None) -> CertResult:
        ok = (exact_f >= CERT_SQ_THRESH_FRAC) if exact_f is not None else (res2_lo >= CERT_SQ_THRESH_DEC)
        return CertResult(
            certified_pass=ok,
            method="uniform_stage2_proof",
            res2_lo_dec=res2_lo,
            rmse_lo_float=downward_sqrt_to_float(res2_lo),
            exact_res2_frac=exact_f,
        )

    # 8: bilinear -> 0.8^2 * (1.7^2 / 3)^2
    f8 = Fraction(8, 10) ** 2 * (Fraction(17, 10) ** 2 / 3) ** 2
    out[8] = _pack(DIV.from_fraction(f8).lo, f8)

    # 9: sum_quad_pair -> 2 * 0.6^2 * (4/45) * 1.6^4
    f9 = 2 * Fraction(6, 10) ** 2 * Fraction(4, 45) * Fraction(16, 10) ** 4
    out[9] = _pack(DIV.from_fraction(f9).lo, f9)

    # 10: prod_tanh -> (1.5 * (1 - tanh(1.08)/1.08))^2
    th108 = tanh_point_div(Decimal("1.08"))
    e_th2 = DIV(ONE_D, ONE_D) - th108 / DIV.from_str("1.08")
    r10 = (DIV.from_str("1.5") * e_th2).sq()
    out[10] = _pack(r10.lo)

    # 11: radiative_convective -> 2 * (4*0.2*0.8^3 + 0.6)^2 / 12
    f11 = 2 * (4 * Fraction(2, 10) * Fraction(8, 10) ** 3 + Fraction(6, 10)) ** 2 / 12
    out[11] = _pack(DIV.from_fraction(f11).lo, f11)

    # 12: sum_rational_pair -> 2 * 1.2^2 * (1/2)*(2 + 1.6 - 1.6^2/3.6 - 3.2*ln(3.6/1.6))
    # Exact 3.6/1.6 = 9/4 = 2.25
    ln_225 = _ln_point_div(Decimal("2.25"))
    # E[h^2] = (L + b - b^2/(b+L) - 2*b*ln((b+L)/b)) / L
    t12 = (
        DIV.from_str("3.6")
        - DIV.from_fraction(Fraction(16, 10) ** 2 / Fraction(36, 10))
        - DIV.from_str("3.2") * ln_225
    ) / DIV(TWO_D, TWO_D)
    r12 = DIV.from_fraction(2 * Fraction(12, 10) ** 2) * t12
    out[12] = _pack(r12.lo)

    # 13: duffing_damped -> Track A: 0.5^2 * 1.5^2 / 3 (weaker than Track B 0.5^2 * 3.6^2 / 12)
    f13 = Fraction(5, 10) ** 2 * Fraction(15, 10) ** 2 / 3
    out[13] = _pack(DIV.from_fraction(f13).lo, f13)

    # 14: vdw_pressure -> 1.4^2 * (9/12) / (4.4 * 1.1)
    f14 = Fraction(14, 10) ** 2 * Fraction(9, 12) / (Fraction(44, 10) * Fraction(11, 10))
    out[14] = _pack(DIV.from_fraction(f14).lo, f14)

    # 15: relativistic_ke -> 1.8^2 * (E[x0^2]*Var(g) + Var(x0)*E[g]^2)
    # atanh(u) = 0.5 * ln((1+u)/(1-u))
    a_d, b_d = Decimal("0.05"), Decimal("0.88")
    span_d = DIV.from_str("0.83")
    asin_b = _asin_point_div(b_d)
    asin_a = _asin_point_div(a_d)
    d_asin = asin_b - asin_a
    # (1+0.88)/(1-0.88) = 1.88/0.12 = 47/3; (1+0.05)/(1-0.05) = 21/19
    ln_hi = _ln_point_div(DIV.from_fraction(Fraction(47, 3)).lo)  # lower bound for atanh(0.88)
    ln_hi_up = _ln_point_div(DIV.from_fraction(Fraction(47, 3)).hi)
    atanh_b = DIV(ln_hi.lo, ln_hi_up.hi) / DIV(TWO_D, TWO_D)
    ln_lo_dn = _ln_point_div(DIV.from_fraction(Fraction(21, 19)).lo)
    ln_lo_up = _ln_point_div(DIV.from_fraction(Fraction(21, 19)).hi)
    atanh_a = DIV(ln_lo_dn.lo, ln_lo_up.hi) / DIV(TWO_D, TWO_D)
    eg = d_asin / span_d - DIV(ONE_D, ONE_D)
    eg2 = (atanh_b - atanh_a - DIV(TWO_D, TWO_D) * d_asin + span_d) / span_d
    var_g = eg2 - eg.sq()
    ex0_2 = DIV.from_fraction(exact_box_moment(Fraction(6, 10), Fraction(24, 10), 2))
    var_x0 = DIV.from_fraction(Fraction(18, 10) ** 2 / 12)
    r15 = DIV.from_fraction(Fraction(18, 10) ** 2) * (ex0_2 * var_g + var_x0 * eg.sq())
    out[15] = _pack(r15.lo)

    # 16: inhibited_michaelis -> pure monotonicity outward-rounded 32-K x 64-x0 pairwise variance
    K_sub, M16 = 32, 64
    w16 = DIV.from_fraction(Fraction(1, M16))
    worst16_sq = Decimal("1e9")
    for ks in range(K_sub):
        K_lo = DIV.from_fraction(Fraction(8, 10) + Fraction(69, 10) * Fraction(ks, K_sub)).lo
        K_hi = DIV.from_fraction(Fraction(8, 10) + Fraction(69, 10) * Fraction(ks + 1, K_sub)).hi
        lo_v: List[Decimal] = []
        hi_v: List[Decimal] = []
        for i in range(M16):
            s_lo = DIV.from_fraction(Fraction(5, 100) + Fraction(445, 100) * Fraction(i, M16)).lo
            s_hi = DIV.from_fraction(Fraction(5, 100) + Fraction(445, 100) * Fraction(i + 1, M16)).hi
            lo_v.append(_dn_div(s_lo, _up_add(K_hi, s_lo)))
            hi_v.append(_up_div(s_hi, _dn_add(K_lo, s_hi)))
        # Exact pairwise variance lower bound: 0.5 * sum_{i,j} w^2 * max(0, lo_i - hi_j, lo_j - hi_i)^2
        sum_d2 = ZERO_D
        for i in range(M16):
            for j in range(i + 1, M16):
                d = max(ZERO_D, _dn_sub(lo_v[i], hi_v[j]), _dn_sub(lo_v[j], hi_v[i]))
                if d > ZERO_D:
                    sum_d2 = _dn_add(sum_d2, _dn_mul(d, d))
        # Since we summed i < j, factor 0.5 * 2 = 1.0!
        var_lo = _dn_mul(_dn_mul(w16.lo, w16.lo), sum_d2)
        res2_lo = _dn_mul(Decimal("20.25"), var_lo)  # 4.5^2 = 20.25
        if res2_lo < worst16_sq:
            worst16_sq = res2_lo
    out[16] = _pack(worst16_sq)

    # 17: arrhenius_logistic_rate -> exact rational B(N) at p2=0.92 + pure monotonicity 24-p1 x 64-T
    aN, bN = Fraction(5, 100), Fraction(95, 100)
    m1 = exact_box_moment(aN, bN, 1)
    m2 = exact_box_moment(aN, bN, 2)
    m3 = exact_box_moment(aN, bN, 3)
    m4 = exact_box_moment(aN, bN, 4)
    p2_max = Fraction(92, 100)
    # Prove quadratic Var(N - p2*N^2) attains minimum on [0.40, 0.92] at right endpoint p2_max
    cov_n_n2 = m3 - m1 * m2
    var_n2 = m4 - m2 ** 2
    assert cov_n_n2 / var_n2 >= p2_max
    min_eb_f = m1 - p2_max * m2
    assert min_eb_f > 0
    min_varB_f = (m2 - m1 ** 2) - 2 * p2_max * cov_n_n2 + p2_max ** 2 * var_n2
    min_eb_sq_lo = DIV.from_fraction(min_eb_f ** 2).lo
    min_varB_lo = DIV.from_fraction(min_varB_f).lo

    P_sub, M17 = 24, 64
    w17 = DIV.from_fraction(Fraction(1, M17))
    worst17_sq = Decimal("1e9")
    for ks in range(P_sub):
        p_lo = DIV.from_fraction(Fraction(7, 10) + Fraction(6, 10) * Fraction(ks, P_sub)).lo
        p_hi = DIV.from_fraction(Fraction(7, 10) + Fraction(6, 10) * Fraction(ks + 1, P_sub)).hi
        lo_a: List[Decimal] = []
        hi_a: List[Decimal] = []
        eA2_lo = ZERO_D
        for i in range(M17):
            t_lo = DIV.from_fraction(Fraction(-3, 10) + Fraction(28, 10) * Fraction(i, M17)).lo
            t_hi = DIV.from_fraction(Fraction(-3, 10) + Fraction(28, 10) * Fraction(i + 1, M17)).hi
            # A = exp(-p1 / (1 + T)): decreasing in p1, increasing in T (exact copy_negate!)
            arg_lo = _up_div(p_hi, _dn_add(ONE_D, t_lo)).copy_negate()
            arg_hi = _dn_div(p_lo, _up_add(ONE_D, t_hi)).copy_negate()
            al = exp_point_div(arg_lo).lo
            ah = exp_point_div(arg_hi).hi
            lo_a.append(al)
            hi_a.append(ah)
            eA2_lo = _dn_add(eA2_lo, _dn_mul(w17.lo, _dn_mul(al, al)))
        sum_d2 = ZERO_D
        for i in range(M17):
            for j in range(i + 1, M17):
                d = max(ZERO_D, _dn_sub(lo_a[i], hi_a[j]), _dn_sub(lo_a[j], hi_a[i]))
                if d > ZERO_D:
                    sum_d2 = _dn_add(sum_d2, _dn_mul(d, d))
        varA_lo = _dn_mul(_dn_mul(w17.lo, w17.lo), sum_d2)
        tot_lo = _dn_add(_dn_mul(eA2_lo, min_varB_lo), _dn_mul(varA_lo, min_eb_sq_lo))
        res2_lo = _dn_mul(Decimal("56.25"), tot_lo)  # 7.5^2 = 56.25
        if res2_lo < worst17_sq:
            worst17_sq = res2_lo
    out[17] = _pack(worst17_sq)

    # 18: damped_osc -> 1.5^2 * ((1 - exp(-4.32))/4.32) * 0.5 * (1 - 1/(2*pi))
    # Since u = 2*p2*L1 >= 2*0.8*1.8 = 2.88:
    # - on [2.88, pi]: sin(u)/u <= (pi - 2.88)/2.88 = 0.09083 < 1/(2*pi) = 0.15915;
    # - on [pi, 2*pi]: sin(u)/u <= 0 < 1/(2*pi);
    # - for u >= 2*pi: sin(u)/u <= 1/u <= 1/(2*pi).
    e_m432 = exp_point_div(Decimal("-4.32"))
    fac_exp = (DIV(ONE_D, ONE_D) - e_m432) / DIV.from_str("4.32")
    inv_2pi = DIV(ONE_D, ONE_D) / (DIV(TWO_D, TWO_D) * DIV(PI_LO, PI_HI))
    fac_sin = (DIV(ONE_D, ONE_D) - inv_2pi) / DIV(TWO_D, TWO_D)
    r18 = DIV.from_str("2.25") * fac_exp * fac_sin
    out[18] = _pack(r18.lo)

    # 19: rational_plus_bilin -> 0.8^2 * (1.6^2 / 3)^2
    f19 = Fraction(8, 10) ** 2 * (Fraction(16, 10) ** 2 / 3) ** 2
    out[19] = _pack(DIV.from_fraction(f19).lo, f19)

    # 20: exp_mod_lin_pair -> ((1 - exp(-4.8))/4.8) * 2 * 0.8^2 * 1.5^2 / 3
    e_m48 = exp_point_div(Decimal("-4.8"))
    fac20 = (DIV(ONE_D, ONE_D) - e_m48) / DIV.from_str("4.8")
    f20_c = 2 * Fraction(8, 10) ** 2 * Fraction(15, 10) ** 2 / 3
    r20 = fac20 * DIV.from_fraction(f20_c)
    out[20] = _pack(r20.lo)

    # 21: duffing_plus_lin_pair -> 2 * 0.5^2 * 1.4^2 / 3
    f21 = 2 * Fraction(5, 10) ** 2 * Fraction(14, 10) ** 2 / 3
    out[21] = _pack(DIV.from_fraction(f21).lo, f21)

    # 22: tanh_plus_bilin -> 0.8^2 * (1.6^2 / 3)^2
    out[22] = _pack(DIV.from_fraction(f19).lo, f19)

    return out


_STAGE2_CACHE: Dict[int, CertResult] | None = None


def get_stage2_uniform_cert(truth_type_id: int) -> CertResult:
    """Return cached directed-rounding Stage-2 uniform certificate for truth_type_id in 8..22."""
    global _STAGE2_CACHE
    if _STAGE2_CACHE is None:
        _STAGE2_CACHE = verify_all_15_stage2_uniform_bounds()
    return _STAGE2_CACHE[truth_type_id]
