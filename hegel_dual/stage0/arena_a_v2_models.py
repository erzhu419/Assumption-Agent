"""Exact finite-record model contracts and constructive Arena A checks for K0 v2.0.

A row's coordinates are in the claim's displayed units. All linear systems
and semantic keys use the canonical units below. Only an authenticated index
of witness-view records may be passed to the denial verifier.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from hashlib import sha256
from itertools import groupby
from types import MappingProxyType
from zipfile import ZipFile

from ..core.engine import _live
from ..core.schema import (
    ContextRecord, CoreState, EvidenceStatus, VerifierReceipt, canonical_semantic_hash,
)


K0_C0_WITNESS_VIEW = "K0_C0_WITNESS_VIEW"
MODEL_FAMILIES = (
    "CONSTANT", "NONDECREASING_AFFINE", "NONINCREASING_AFFINE", "BOUNDED_SLOPE_AFFINE",
    "AFFINE", "NONDECREASING", "NONINCREASING", "LIPSCHITZ", "CONVEX", "CONCAVE",
    "PIECEWISE_HINGE",
)
_SLOPE = {"BOUNDED_SLOPE_AFFINE", "LIPSCHITZ"}
_ZERO = Fraction(0)
_ONE = Fraction(1)
# canonical coordinate = scale * displayed coordinate + offset
_UNITS = MappingProxyType({
    "V": ("V", _ONE, _ZERO), "mV": ("V", Fraction(1, 1000), _ZERO),
    "A": ("A", _ONE, _ZERO), "mA": ("A", Fraction(1, 1000), _ZERO),
    "Pa": ("Pa", _ONE, _ZERO), "MPa": ("Pa", Fraction(1_000_000), _ZERO),
    "day": ("day", _ONE, _ZERO), "hour": ("day", Fraction(1, 24), _ZERO),
    "μg/m³": ("μg/m³", _ONE, _ZERO), "mg/m³": ("μg/m³", Fraction(1000), _ZERO),
    "mm/day": ("mm/day", _ONE, _ZERO), "m/day": ("mm/day", Fraction(1000), _ZERO),
    "W": ("W", _ONE, _ZERO), "kW": ("W", Fraction(1000), _ZERO),
    "Ω": ("Ω", _ONE, _ZERO), "kΩ": ("Ω", Fraction(1000), _ZERO),
    "m/s²": ("m/s²", _ONE, _ZERO), "1": ("1", _ONE, _ZERO),
    "%": ("1", Fraction(1, 100), _ZERO), "‰": ("1", Fraction(1, 1000), _ZERO),
    "K": ("K", _ONE, _ZERO), "°C": ("K", _ONE, Fraction(5463, 20)),
})


def _exact(value):
    if type(value) not in (int, Fraction):
        raise ValueError("exact rational required")
    return Fraction(value)


def _conversion(src, dst):
    if src not in _UNITS or dst not in _UNITS or _UNITS[src][0] != _UNITS[dst][0]:
        raise ValueError("unsupported or dimensionally incompatible units")
    return _UNITS[src], _UNITS[dst]


def convert_value(val, src_unit, dst_unit) -> Fraction:
    (_, s, a), (_, d, b) = _conversion(src_unit, dst_unit)
    return (_exact(val) * s + a - b) / d


def convert_delta(val, src_unit, dst_unit) -> Fraction:
    """Map a difference. Temperature offsets cancel before conversion."""
    (_, s, _), (_, d, _) = _conversion(src_unit, dst_unit)
    return _exact(val) * s / d


def _labels(*values):
    return all(type(v) is str and v.strip() for v in values)


def _conditions(values):
    if (type(values) is not tuple
            or any(type(pair) is not tuple or len(pair) != 2 or not _labels(*pair)
                   for pair in values) or len(dict(values)) != len(values)):
        raise ValueError("expected unique field/value conditions")
    return tuple(sorted(values))


@dataclass(frozen=True)
class PopulationScope:
    split: str
    stream_kind: str
    evidence_view_id: str
    member_clients: frozenset[str]
    condition_filter: tuple[tuple[str, str], ...]
    param_sharing: str

    def __post_init__(self):
        if (type(self.member_clients) is not frozenset or not self.member_clients
                or not _labels(self.split, self.stream_kind, self.evidence_view_id, *self.member_clients)
                or self.param_sharing not in ("CLIENT_LOCAL", "SHARED_POOLED")):
            raise ValueError("invalid population")
        object.__setattr__(self, "condition_filter", _conditions(self.condition_filter))

    def wire(self):
        return {**asdict(self), "member_clients": tuple(sorted(self.member_clients))}

    def authorized(self):
        return self.split in ("D1", "D2") and self.evidence_view_id == K0_C0_WITNESS_VIEW


@dataclass(frozen=True)
class ModelClassClaim:
    project_id: str
    population: PopulationScope
    covariate: str
    covariate_unit: str
    response: str
    response_unit: str
    response_time_index: str
    guard: tuple[Fraction, Fraction]
    model_family: str
    family_param: Fraction | None
    tolerance: Fraction
    tolerance_justification: str
    claim_scope_class: str = "EXACT_FINITE_RECORD"

    def __post_init__(self):
        if (type(self.population) is not PopulationScope
                or not _labels(self.project_id, self.covariate, self.response,
                               self.response_time_index, self.tolerance_justification)
                or self.model_family not in MODEL_FAMILIES
                or self.covariate_unit not in _UNITS or self.response_unit not in _UNITS
                or type(self.guard) is not tuple or len(self.guard) != 2):
            raise ValueError("invalid model descriptor")
        self._validate_project()
        lo, hi = map(_exact, self.guard)
        tol = _exact(self.tolerance)
        if hi < lo or tol < 0:
            raise ValueError("invalid interval or tolerance")
        object.__setattr__(self, "guard", (lo, hi))
        object.__setattr__(self, "tolerance", tol)
        if self.model_family in _SLOPE or self.model_family == "PIECEWISE_HINGE":
            param = _exact(self.family_param)
            if self.model_family in _SLOPE and param < 0:
                raise ValueError("negative slope bound")
            object.__setattr__(self, "family_param", param)
        elif self.family_param is not None:
            raise ValueError("unexpected model parameter")

    def _validate_project(self):
        if self.project_id in ARENA_A_V2_SPECS:
            validate_arena_a_question_spec(
                self.project_id, self.covariate, self.response, self.response_time_index,
                population=self.population, covariate_unit=self.covariate_unit, response_unit=self.response_unit)

    def authorized(self):
        try:
            self._validate_project()
        except ValueError:
            return False
        return self.population.authorized() and self.claim_scope_class == "EXACT_FINITE_RECORD"

    def wire(self):
        return {**asdict(self), "population": self.population.wire()}

    def normalized(self):
        x, y = _UNITS[self.covariate_unit][0], _UNITS[self.response_unit][0]
        guard = tuple(convert_value(v, self.covariate_unit, x) for v in self.guard)
        param = self.family_param
        if self.model_family in _SLOPE:
            param = (convert_delta(param, self.response_unit, y)
                     / convert_delta(_ONE, self.covariate_unit, x))
        elif self.model_family == "PIECEWISE_HINGE":
            param = convert_value(param, self.covariate_unit, x)
        return guard, param, convert_delta(self.tolerance, self.response_unit, y)

    def domain(self):
        return (self.project_id, (self.covariate, _UNITS[self.covariate_unit][0]),
                (self.response, _UNITS[self.response_unit][0]), self.response_time_index,
                self.claim_scope_class)


def model_class_claim_id(claim: ModelClassClaim) -> str:
    return canonical_semantic_hash((claim.domain(), claim.population.wire(), claim.model_family,
                                    claim.normalized()))


def demand_ladder_key(source_claim, target_claim, rule_kind) -> str:
    def descriptor(claim):
        return claim.domain(), claim.population.wire(), claim.model_family
    return canonical_semantic_hash((descriptor(source_claim), descriptor(target_claim), rule_kind))


_AFFINE_SUPERSETS = {"AFFINE", "CONVEX", "CONCAVE", "PIECEWISE_HINGE"}


def _restricts(target, t, source, s):
    if target == "CONSTANT":
        return True
    if target == source:
        return t <= s if target in _SLOPE else t == s
    if target == "BOUNDED_SLOPE_AFFINE" and source == "LIPSCHITZ":
        return t <= s
    if target in ("NONDECREASING_AFFINE", "NONINCREASING_AFFINE"):
        return source in _AFFINE_SUPERSETS or source == target.removesuffix("_AFFINE")
    return target in ("AFFINE", "BOUNDED_SLOPE_AFFINE") and source in _AFFINE_SUPERSETS


def _effective_family(family, param, guard):
    # On a singleton all model families realize every possible value.
    if guard[0] == guard[1] or (family in _SLOPE and param == 0):
        return "CONSTANT", None
    if family == "PIECEWISE_HINGE" and not guard[0] < param < guard[1]:
        return "AFFINE", None
    return family, param


@dataclass(frozen=True)
class ModelClassPositiveMap:
    source: ModelClassClaim
    target: ModelClassClaim
    rule_kind: str

    def verify(self) -> bool:
        """Check the restriction of every target model, without consulting any rows."""
        a, b = self.source, self.target
        if (type(a) is not ModelClassClaim or type(b) is not ModelClassClaim
                or not _labels(self.rule_kind) or not a.authorized() or not b.authorized()
                or a.domain() != b.domain()):
            return False
        p, q = a.population, b.population
        if ((p.split, p.stream_kind, p.evidence_view_id) != (q.split, q.stream_kind, q.evidence_view_id)
                or not set(q.condition_filter) <= set(p.condition_filter)
                or not p.member_clients <= q.member_clients):
            return False
        if q.param_sharing == "CLIENT_LOCAL" and (
                p.param_sharing != "CLIENT_LOCAL" or p.member_clients != q.member_clients):
            return False
        g, s, eps = a.normalized()
        h, t, tol = b.normalized()
        if not (h[0] <= g[0] <= g[1] <= h[1] and tol <= eps
                and _restricts(b.model_family, t, a.model_family, s)):
            return False
        stricter_population = (
            p.member_clients < q.member_clients or p.condition_filter != q.condition_filter
            or (len(q.member_clients) > 1 and p.param_sharing != q.param_sharing))
        return (stricter_population or g != h or tol < eps
                or _effective_family(a.model_family, s, g) != _effective_family(b.model_family, t, h))


@dataclass(frozen=True)
class ExactRecord:
    row_id: str
    client_id: str
    x: Fraction
    y: Fraction
    conditions: tuple[tuple[str, str], ...] = ()
    project_id: str = field(kw_only=True)
    split: str = field(kw_only=True)
    evidence_view_id: str = field(kw_only=True)
    covariate_unit: str = field(kw_only=True)
    response_unit: str = field(kw_only=True)
    transform_digest: str = field(kw_only=True)

    def __post_init__(self):
        if not _labels(self.row_id, self.client_id, self.project_id, self.split,
                       self.evidence_view_id, self.covariate_unit, self.response_unit,
                       self.transform_digest):
            raise ValueError("missing row provenance")
        object.__setattr__(self, "x", _exact(self.x))
        object.__setattr__(self, "y", _exact(self.y))
        object.__setattr__(self, "conditions", _conditions(self.conditions))


@dataclass(frozen=True)
class FarkasCertificate:
    row_ids: tuple[str, ...]
    multipliers: tuple[Fraction, ...]
    certificate_kind: str


def _in_scope(claim, row):
    p = claim.population
    return (type(row) is ExactRecord and row.client_id in p.member_clients
            and row.project_id == claim.project_id and row.split == p.split
            and row.evidence_view_id == p.evidence_view_id
            and row.covariate_unit == claim.covariate_unit and row.response_unit == claim.response_unit
            and _labels(row.transform_digest)
            and set(p.condition_filter) <= set(row.conditions) and claim.guard[0] <= row.x <= claim.guard[1])


def _point(claim, row):
    xu, yu = claim.covariate_unit, claim.response_unit
    return (convert_value(row.x, xu, _UNITS[xu][0]), convert_value(row.y, yu, _UNITS[yu][0]))


def reconstruct_linear_system(claim, records):
    """Rebuild Mθ ≤ b. Observation rows alternate upper and lower bounds.

    Shape or slope constraints follow the observations. For a repeated-x
    pair only the two opposing constraints on its common value are needed.
    """
    rows = tuple(records)
    if (not claim.authorized() or len(rows) < 2 or not all(_in_scope(claim, r) for r in rows)
            or len({r.row_id for r in rows}) != len(rows)
            or (claim.population.param_sharing == "CLIENT_LOCAL"
                and len({r.client_id for r in rows}) != 1)):
        raise ValueError("records outside a common authorized model scope")
    points = sorted(_point(claim, r) for r in rows)
    xs, ys = zip(*points)
    _, param, tol = claim.normalized()
    n, family = len(rows), claim.model_family
    if n == 2 and xs[0] == xs[1]:
        return ((_ONE,), (-_ONE,)), (ys[0] + tol, tol - ys[1])
    if len(set(xs)) != n:
        raise ValueError("use a separate repeated-coordinate pair")
    shape = {"NONDECREASING", "NONINCREASING", "LIPSCHITZ", "CONVEX", "CONCAVE"}
    if family in {"CONSTANT", "NONDECREASING", "NONINCREASING", "LIPSCHITZ"}:
        expected = n == 2
    elif family in ("CONVEX", "CONCAVE"):
        expected = n == 3
    elif family == "PIECEWISE_HINGE":
        expected = n >= 4
    else:
        expected = n in (2, 3)
    if not expected:
        raise ValueError("unsupported witness size for model")

    matrix, rhs = [], []

    def add(coeffs, bound):
        matrix.append(tuple(map(_exact, coeffs)))
        rhs.append(_exact(bound))

    for i, (x, y) in enumerate(points):
        if family == "CONSTANT":
            basis = (_ONE,)
        elif family in shape:
            basis = tuple(_ONE if i == j else _ZERO for j in range(n))
        elif family == "PIECEWISE_HINGE":
            basis = (_ONE, x, max(_ZERO, x - param))
        else:
            basis = (_ONE, x)
        add(basis, y + tol)
        add((-v for v in basis), tol - y)
    if family == "NONDECREASING":
        add((1, -1), 0)
    elif family == "NONINCREASING":
        add((-1, 1), 0)
    elif family == "LIPSCHITZ":
        for sign in (1, -1):
            add((sign, -sign), param * (xs[1] - xs[0]))
    elif family in ("CONVEX", "CONCAVE"):
        t = (xs[1] - xs[0]) / (xs[2] - xs[0])
        sign = 1 if family == "CONVEX" else -1
        add((sign * (t - 1), sign, -sign * t), 0)
    elif family == "NONDECREASING_AFFINE":
        add((0, -1), 0)
    elif family == "NONINCREASING_AFFINE":
        add((0, 1), 0)
    elif family == "BOUNDED_SLOPE_AFFINE":
        add((0, -1), param)
        add((0, 1), param)
    return tuple(matrix), tuple(rhs)


def verify_farkas_certificate(claim, cert, record_index) -> dict:
    """Authenticate each row and verify the exact contradiction from scratch."""
    rejected = {"verified": False}
    if (type(claim) is not ModelClassClaim or type(cert) is not FarkasCertificate
            or type(cert.row_ids) is not tuple or len(cert.row_ids) < 2
            or not _labels(cert.certificate_kind, *cert.row_ids)
            or len(set(cert.row_ids)) != len(cert.row_ids)
            or type(cert.multipliers) is not tuple
            or not all(type(v) is Fraction and v >= 0 for v in cert.multipliers)):
        return rejected
    try:
        rows = tuple(record_index[k] for k in cert.row_ids)
        if any(type(r) is not ExactRecord or r.row_id != k for r, k in zip(rows, cert.row_ids)):
            return rejected
        matrix, rhs = reconstruct_linear_system(claim, rows)
    except (KeyError, ValueError, TypeError):
        return rejected
    lam = cert.multipliers
    if len(lam) != len(rhs):
        return rejected

    def dot(vector):
        return sum((a * b for a, b in zip(lam, vector, strict=True)), _ZERO)

    lhs = tuple(dot(column) for column in zip(*matrix, strict=True))
    bound = dot(rhs)
    return dict(verified=not any(lhs) and bound < 0, lambda_M=lhs, lambda_b=bound)


def _signed_weights(coefficients):
    """Express a signed linear combination using upper/lower observation pairs."""
    return tuple(w for c in coefficients for w in (max(_ZERO, c), max(_ZERO, -c)))


def _minor(xs, knot):
    x, y, z = xs
    a, b, c = (max(_ZERO, u - knot) for u in xs)
    return (y - x) * (c - a) - (z - x) * (b - a)


def _hinge_witnesses(points, knot, tol):
    # Precommit adjacent and endpoint-anchored quartets. At each coordinate,
    # use the extremal observation for the sign of its cofactor. This keeps
    # the strongest possible bound for both orientations across repetitions.
    grouped = defaultdict(list)
    for x, y, row in points:
        grouped[x].append((y, row))
    xs_all = tuple(grouped)
    for i in range(len(xs_all) - 3):
        anchored = (xs_all[0], xs_all[i+1], xs_all[i+2], xs_all[-1])
        for xs in (xs_all[i:i+4], anchored):
            # Signed 3x3 cofactors annihilate every column of the design.
            weights = tuple((-1)**j * _minor(xs[:j] + xs[j+1:], knot) for j in range(4))
            if not any(weights):
                # All four evaluations lie on the same affine branch.
                weights = (xs[2] - xs[1], xs[0] - xs[2], xs[1] - xs[0], _ZERO)
            for sign in (1, -1):
                signed = tuple(sign*w for w in weights)
                choices = [min(grouped[x], key=lambda point: w*point[0]) for x, w in zip(xs, signed)]
                if sum(w*y for w, (y, _) in zip(signed, choices)) < -tol * sum(map(abs, weights)):
                    yield tuple(row for _, row in choices), _signed_weights(signed)


def _extreme_witnesses(family, points, param, tol):
    if family == "CONSTANT":
        if not points:
            return
        low = min(points, key=lambda p: p[1])
        high = max(points, key=lambda p: p[1])
        if low[0] == high[0]:
            # A best distinct-coordinate pair retains at least one global extreme.
            others = [p for p in points if p[0] != low[0]]
            if not others:
                return
            low, high = max(((low, max(others, key=lambda p: p[1])),
                             (min(others, key=lambda p: p[1]), high)),
                            key=lambda pair: pair[1][1] - pair[0][1])
        if high[1] - low[1] > 2 * tol:
            rows = (low[2], high[2]) if low[0] < high[0] else (high[2], low[2])
            sign = _ONE if low[0] < high[0] else -_ONE
            yield rows, _signed_weights((sign, -sign))
        return
    for sign, shape in ((_ONE, "NONDECREASING"), (-_ONE, "NONINCREASING")):
        if family not in (shape, shape + "_AFFINE", *_SLOPE):
            continue
        limit = param if family in _SLOPE else _ZERO
        # A pair violates the bound iff its signed drop exceeds L dx + 2ε.
        best = None
        for x, group in groupby(points, key=lambda p: p[0]):
            # No observation at x can displace the prior-coordinate maximum
            # until every other observation at x has been compared with it.
            through_x = best
            for _, y, row in group:
                score = sign*y + limit*x
                if best is not None and best[0] - score > 2*tol:
                    weight = x - best[1] if family.endswith("_AFFINE") else _ONE
                    extra = (weight,)
                    if family in _SLOPE:
                        extra = (weight, _ZERO) if sign > 0 else (_ZERO, weight)
                    yield (best[2], row), _signed_weights((-sign, sign)) + extra
                if through_x is None or score > through_x[0]:
                    through_x = score, x, row
            best = through_x


def _curvature_witnesses(family, points, tol):
    # For each middle point, a maximum left and minimum right secant
    # detect any strict chord violation in quadratic time over the sample.
    for sign in (_ONE, -_ONE):
        if (family == "CONVEX" and sign < 0) or (family == "CONCAVE" and sign > 0):
            continue
        for x, y, mid in points[1:-1]:
            left = [((sign*(y-v) - 2*tol)/(x-u), u, r) for u, v, r in points if u < x]
            right = [((sign*(v-y) + 2*tol)/(u-x), u, r) for u, v, r in points if u > x]
            if not left or not right:
                continue
            high, a, first = max(left, key=lambda p: p[0])
            low, b, last = min(right, key=lambda p: p[0])
            if high > low:
                t = (x-a)/(b-a)
                weights = _signed_weights((sign*(1-t), -sign, sign*t))
                if family in ("CONVEX", "CONCAVE"):
                    weights += (_ONE,)
                elif family == "BOUNDED_SLOPE_AFFINE":
                    weights += (_ZERO, _ZERO)
                elif family != "AFFINE":
                    weights += (_ZERO,)
                yield (first, mid, last), weights


def _capped_witness_sample(rows, limit):
    """Order by structural row identity alone. Archive provenance can encode Eval outcomes."""
    return sorted(rows, key=lambda r: (sha256(r.row_id.encode()).digest(), r.row_id))[:limit]


def _repeated_x(rows, tolerance):
    extremes = {}
    for row in sorted(rows, key=lambda r: r.row_id):
        low, high = extremes.get(row.x, (row, row))
        extremes[row.x] = (row if row.y < low.y else low, row if row.y > high.y else high)
    for x in sorted(extremes):
        low, high = extremes[x]
        if high.y - low.y > 2 * tolerance:
            return FarkasCertificate((low.row_id, high.row_id), (_ONE, _ONE), "REPEATED_X")
    return None


def find_farkas_certificate(claim, records, *, max_records_cap=256, allow_repeated_x=True) -> FarkasCertificate | None:
    """Optionally scan all repetitions, then use the first capped row IDs in hash order.

    The cap limits the subsequent geometric searches, never the repeated-x
    pass. Search failure is inconclusive, including for the hinge family.
    """
    if type(max_records_cap) is not int or max_records_cap < 2:
        raise ValueError("expected at least two records per search")
    if not claim.authorized():
        return None
    index, groups = {}, defaultdict(list)
    local = claim.population.param_sharing == "CLIENT_LOCAL"
    for row in records:
        if _in_scope(claim, row):
            if row.row_id in index:
                raise ValueError("duplicate authenticated row ID")
            index[row.row_id] = row
            groups[row.client_id if local else ""].append(row)

    def checked(cert):
        if not verify_farkas_certificate(claim, cert, index)["verified"]:
            raise ValueError("internally inconsistent certificate")
        return cert

    if allow_repeated_x:
        for key in sorted(groups):
            if cert := _repeated_x(groups[key], claim.tolerance):
                return checked(cert)

    family = claim.model_family

    def geometric(rows, weights):
        if len({r.x for r in rows}) != len(rows):
            raise ValueError("geometric certificate requires distinct coordinates")
        return checked(FarkasCertificate(tuple(r.row_id for r in rows), weights, family))

    _, param, tol = claim.normalized()
    selected = defaultdict(list)
    for row in _capped_witness_sample(index.values(), max_records_cap):
        selected[row.client_id if local else ""].append((*_point(claim, row), row))
    for points in selected.values():
        points.sort(key=lambda p: (p[0], p[2].row_id))
        for rows, weights in _extreme_witnesses(family, points, param, tol):
            return geometric(rows, weights)
    for points in selected.values():
        if family == "PIECEWISE_HINGE":
            candidates = _hinge_witnesses(points, param, tol)
        elif family.endswith("AFFINE") or family in ("CONVEX", "CONCAVE"):
            candidates = _curvature_witnesses(family, points, tol)
        else:
            continue
        for rows, weights in candidates:
            return geometric(rows, weights)
    return None


def _separating_function(source, s, target, t, xs):
    """Return coordinates and coefficients of m(x-a) + b max(0,x-k).

    The last vector gives the outward signs of a target facet. Moving each
    response by the target tolerance keeps the fit even for tiny slope gaps.
    """
    a, z = xs[0], xs[-1]
    if source == "CONSTANT" or source in _SLOPE and s == 0:
        return None
    if source == target and (source not in _SLOPE or s == t):
        return None
    if target == "CONSTANT":
        m = s if source in _SLOPE else -_ONE if source.startswith("NONINCREASING") else _ONE
    elif target in _SLOPE and (source not in _SLOPE or s > t):
        m = s if source in _SLOPE else t + _ONE
    elif target == "NONDECREASING_AFFINE" and source in _AFFINE_SUPERSETS:
        m = -_ONE
    elif target == "NONINCREASING_AFFINE" and source in _AFFINE_SUPERSETS:
        m = _ONE
    else:
        # Remaining strict inclusions require curvature. A bend at the
        # observed middle point suffices except for a prescribed hinge knot.
        if len(xs) < 3 or source not in {
                "CONVEX", "CONCAVE", "PIECEWISE_HINGE", "NONDECREASING", "NONINCREASING", "LIPSCHITZ"}:
            return None
        k = s if source == "PIECEWISE_HINGE" else xs[1]
        if not a < k < z:
            return None
        sign = -_ONE if source in ("CONCAVE", "NONINCREASING") else _ONE
        bend = s if source == "LIPSCHITZ" else sign
        return (a, xs[1], z), (_ZERO, bend, k), (sign, -sign, sign)
    sign = _ONE if m > 0 else -_ONE
    return (a, z), (m, _ZERO, a), (-sign, sign)


def _admissible_slopes(family, param, m, bend, knot):
    """Check both branches of the continuous synthetic function exactly."""
    if family.startswith("NONDECREASING") and min(m, m + bend) < 0:
        return False
    if family.startswith("NONINCREASING") and max(m, m + bend) > 0:
        return False
    if family in _SLOPE and max(abs(m), abs(m + bend)) > param:
        return False
    if family == "CONVEX":
        return bend >= 0
    if family == "CONCAVE":
        return bend <= 0
    if family == "PIECEWISE_HINGE":
        return bend == 0 or knot == param
    if family.endswith("AFFINE"):
        return bend == 0
    return family != "CONSTANT" or m == bend == 0


def verify_design_separation(mapping: ModelClassPositiveMap, design_xs) -> dict:
    """Prove strict inclusion on the source support using only displayed x values.

    A contradiction on a subset excludes a fit on the full design. The
    explicit source function extends to every other point with zero residual.
    """
    rejected = {"verified": False}
    if not isinstance(mapping, ModelClassPositiveMap) or not mapping.verify():
        return rejected
    a, b = mapping.source, mapping.target
    xu, yu = _UNITS[a.covariate_unit][0], _UNITS[a.response_unit][0]
    xs = sorted({convert_value(x, a.covariate_unit, xu) for x in map(_exact, design_xs)
                 if a.guard[0] <= x <= a.guard[1]})
    if len(xs) < 2:
        return rejected
    _, s, eps = a.normalized()
    _, t, tol = b.normalized()
    solution = _separating_function(a.model_family, s, b.model_family, t, xs)
    if solution is None:
        return rejected
    points, coefficients, signs = solution
    if not _admissible_slopes(a.model_family, s, *coefficients):
        return rejected
    m, bend, k = coefficients
    fitted = tuple(m*(x-points[0]) + bend*max(_ZERO, x-k) for x in points)
    ys = tuple(f + sign*tol for f, sign in zip(fitted, signs, strict=True))
    if any(abs(y-f) > eps for y, f in zip(ys, fitted, strict=True)):
        return rejected
    # Keep synthetic IDs and values separate from every authenticated record.
    client = min(a.population.member_clients)
    rows = [ExactRecord(f"design-{i}", client, convert_value(x, xu, b.covariate_unit),
                        convert_value(y, yu, b.response_unit), b.population.condition_filter,
                        project_id=b.project_id, split=b.population.split,
                        evidence_view_id=b.population.evidence_view_id, covariate_unit=b.covariate_unit,
                        response_unit=b.response_unit, transform_digest="synthetic-design")
            for i, (x, y) in enumerate(zip(points, ys, strict=True))]
    cert = find_farkas_certificate(b, rows, allow_repeated_x=False)
    check = verify_farkas_certificate(b, cert, {r.row_id: r for r in rows})
    if not check["verified"]:
        return rejected
    return dict(verified=True, points=points, synthetic_y=ys, source_coefficients=coefficients,
                source_fit=fitted, target_certificate=cert, target_check=check)


def source_model_refutation(claim, cert, record_index, context_digest) -> VerifierReceipt | None:
    if not _labels(context_digest) or type(cert) is not FarkasCertificate:
        return None
    # Verify and sign the same immutable rows, even for a caller-supplied mapping.
    try:
        snapshot = {key: record_index[key] for key in cert.row_ids}
    except (KeyError, TypeError):
        return None
    if not verify_farkas_certificate(claim, cert, snapshot)["verified"]:
        return None
    key = model_class_claim_id(claim)
    rows = tuple(snapshot[r] for r in cert.row_ids)
    digest = canonical_semantic_hash((key, claim.wire(), cert, rows, context_digest))
    return VerifierReceipt(digest, key, context_digest, EvidenceStatus.T_MINUS_C0, verified=True)


def target_model_exclusion(mapping, state: CoreState, witness_id, cert, record_index) -> VerifierReceipt | None:
    """Apply a live hard denial only. Statistical alarms never enter either checker."""
    if type(mapping) is not ModelClassPositiveMap or not mapping.verify():
        return None
    source = next((e for e in state.evidence if e.evidence_id == witness_id), None)
    source_id = model_class_claim_id(mapping.source)
    target_id = model_class_claim_id(mapping.target)
    claims = {c.claim_id: c for c in state.claims}
    a, b = claims.get(source_id), claims.get(target_id)
    if (source is None or source.status is not EvidenceStatus.T_MINUS_C0
            or source.claim_id != source_id or a is None or b is None
            or not _labels(a.claim_version, b.claim_version)
            or any(ContextRecord(c.context_id, source.context_digest) not in state.contexts
                   for c in (a, b))):
        return None
    deps = ((source.evidence_id, source.version), (f"claim:{a.claim_id}", a.claim_version),
            (f"claim:{b.claim_id}", b.claim_version))
    if not _live(state, deps):
        return None
    replay = source_model_refutation(mapping.source, cert, record_index, source.context_digest)
    if replay is None or replay != source.receipt:
        return None
    endpoints = (a.claim_id, a.claim_version, b.claim_id, b.claim_version)
    digest = canonical_semantic_hash((mapping.source.wire(), mapping.target.wire(), mapping.rule_kind,
                                      endpoints, deps, replay.receipt_id))
    return VerifierReceipt(digest, target_id, source.context_digest, EvidenceStatus.T_MINUS_C0,
                           verified=True, dependencies=deps, witness_id=witness_id, translation_checked=True,
                           entailment_checked=True, neg_rechecked=True, direction="TARGET_IMPLIES_SOURCE")


def hydraulic_means(tokens, *, include_response=True):
    """Read exact 0–19 s and optional 50–59 s TS1 means from one cycle."""
    if len(tokens) != 60:
        raise ValueError("expected 60 TS1 samples")

    def mean(values):
        if any(type(v) not in (str, bytes) for v in values):
            raise ValueError("expected raw TS1 decimal strings")
        return sum((Fraction(v.decode("ascii") if type(v) is bytes else v)
                    for v in values), _ZERO) / len(values)

    return mean(tokens[:20]), mean(tokens[50:]) if include_response else None


def extract_hydraulic_exact_prefix(hydraulic_zip_path):
    """Yield exact early and late TS1 means in immutable cycle order."""
    with ZipFile(hydraulic_zip_path) as archive, archive.open("TS1.txt") as ts:
        for line in ts:
            yield hydraulic_means(line.split())


@dataclass(frozen=True)
class ArenaAQuestionSpec:
    covariate: str
    covariate_unit: str
    response: str
    response_unit: str
    response_time_index: str
    condition_fields: tuple[str, ...]
    tolerances: tuple[Fraction, ...]
    tolerance_justification: str
    transition_knot: Fraction
    guard: tuple[Fraction, Fraction]
    response_bounds: tuple[Fraction, Fraction]
    purpose: str


def _spec(x, xu, y, yu, when, conditions, tol, rationale, knot, domain, bounds, purpose):
    return ArenaAQuestionSpec(x, xu, y, yu, when, conditions, (Fraction(tol),), rationale,
                              Fraction(knot), tuple(map(Fraction, domain)),
                              tuple(map(Fraction, bounds)), purpose)


# Prospective engineering scales for recorded values. These are explicit
# modeling choices and diagnostic envelopes, with no sensor-accuracy claims.
ARENA_A_V2_SPECS = MappingProxyType({
    "1": _spec("V", "V", "I", "A", "same_sweep", ("Cell_Wafer_Type",),
               "1/100", "Use a 10 mA current band on the ampere scale.", 24, (0, 100), (-100, 100),
               "Check a wafer-conditioned current curve over a fixed voltage range."),
    "3": _spec("Age_days", "day", "Compressive_Strength", "MPa", "at_curing_age", (),
               1, "Use a whole MPa strength band.", 28, (0, 365), (0, 1000),
               "Check a shared age-only law over the split recipe pool."),
    "4": _spec("TS1_mean_exact", "°C", "TS1", "°C", "50..59s",
               ("cooler", "valve", "pump_leak", "accumulator"),
               "1/10", "Use one tenth of a kelvin for a temperature difference.", 40,
               (-100, 200), (-100, 200), "Check thermal persistence at fixed operating conditions."),
    "5": _spec("concentration", "1", "S1_f1", "Ω", "same_exposure", ("gas_class",),
               1, "Use a whole ohm band on channel S1.", 100, (0, 10000), (-1000000, 1000000),
               "Check a species-specific calibration shared across drift batches."),
    "6": _spec("rms_mag_prev", "m/s²", "rms_mag", "m/s²", "next_nonoverlapping_window", ("wconfid",),
               "1/100", "Use one centi-metre per square second on the acceleration scale.", 10,
               (0, 100), (0, 100), "Check a single fan's causal window persistence within configuration."),
    "7": _spec("PM2.5_lag_24h", "μg/m³", "PM2.5", "μg/m³", "t+24h", ("Station_Cluster", "Year"),
               1, "Use a whole microgram per cubic metre band.", 50, (0, 10000), (0, 10000),
               "Check 24-hour persistence within a station cluster and year."),
    "8": _spec("discharge_spec_lag_1d", "mm/day", "discharge_spec", "mm/day", "t+1d", (),
               "1/10", "Use a deci-millimetre per day discharge band.", 1, (0, 1000), (0, 1000),
               "Check a shared one-day specific-discharge persistence curve."),
    "R1": _spec("Load_kW_lag_1d", "kW", "Load_kW", "kW", "t+1d", (),
                1, "Use one kW of absolute load deviation.", 100, (0, 1000000), (0, 1000000),
                "Check a shared raw-kW persistence law after activation and DST exclusions."),
})


def validate_arena_a_question_spec(project_id, covariate, response, response_time_index=None, *,
                                   population=None, covariate_unit=None, response_unit=None):
    rank = str(project_id)
    if rank == "6" and (covariate != "rms_mag_prev" or response_time_index == "same_window"):
        raise ValueError("mechanical sum-of-squares identity forbidden")
    spec = ARENA_A_V2_SPECS.get(rank)
    if (spec is None or (covariate, response) != (spec.covariate, spec.response)
            or response_time_index is not None and response_time_index != spec.response_time_index):
        raise ValueError("question outside frozen project specification")
    if population is not None:
        conditions = dict(_conditions(population.condition_filter))
        for field in spec.condition_fields:
            if field not in conditions:
                raise ValueError(f"project {rank} claims require a single {field}")
    if population is not None or covariate_unit is not None or response_unit is not None:
        _conversion(covariate_unit, spec.covariate_unit)
        _conversion(response_unit, spec.response_unit)
    return True


@dataclass(frozen=True)
class PhysicalSpecBoundControl:
    lower: Fraction
    upper: Fraction
    counts_toward_k0_minima: bool = field(default=False, init=False)

    def _evaluate(self, option, values):
        lo, hi = _exact(self.lower), _exact(self.upper)
        if lo > hi:
            raise ValueError("empty diagnostic interval")
        total = breaches = 0
        for value in values:
            total += 1
            breaches += int(not lo <= _exact(value) <= hi)
        return dict(option=option, records=total, breaches=breaches, counts_toward_k0_minima=False)

    def evaluate(self, records):
        return self._evaluate(1, (row.y for row in records))


@dataclass(frozen=True)
class ResponseFreeIntervalControl(PhysicalSpecBoundControl):
    def evaluate(self, xs):
        return self._evaluate(2, xs)


def verify_arena_a_v2_transition(xs, knot) -> dict:
    """Certify an affine-to-hinge extension on reserved covariates alone."""
    values = sorted(set(map(_exact, xs)))
    knot = _exact(knot)
    embedding = ((_ONE, _ZERO, _ZERO), (_ZERO, _ONE, _ZERO))
    preserved = all(tuple(sum(a*b for a, b in zip(vector, (_ONE, x, max(_ZERO, x-knot))))
                          for vector in embedding) == (_ONE, x) for x in values)
    result = dict(verified=False, embedding=embedding, embedding_verified=preserved,
                  points=(), determinant=_ZERO, discrepancy=_ZERO)
    if len(values) < 3 or not values[0] < knot < values[-1]:
        return result
    a, b, c = points = (values[0], values[1], values[-1])
    determinant = _minor(points, knot)
    t = (b - a)/(c - a)
    fa, fb, fc = (max(_ZERO, x - knot) for x in points)
    discrepancy = abs(fb - (1-t)*fa - t*fc)
    result.update(verified=preserved and determinant != 0 and discrepancy > 0,
                  points=points, determinant=determinant, discrepancy=discrepancy,
                  attainable_coefficients=(_ZERO, _ZERO, _ONE))
    return result
