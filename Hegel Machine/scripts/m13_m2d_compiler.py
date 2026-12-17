"""M2d's public wire format, arithmetic compiler, and local margin verifier.

This module has no dependency on the simulator. The dispatcher's static
instructions describe the schema, leaving only public data in the JSON input.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
from types import MappingProxyType


ACTIONS = ("0", "1", "2")
HANDLES = ("inst_0", "inst_1", "inst_2")
FAMILIES = ("Fam_A", "Fam_B", "Fam_C")
DECODER_GRID = (0., .2, .25, .35, .5, .65, .75, .8, 1.)
_FEATURES = ("step", "previous", "total", "has_measurement", "span")
_REVISION = ("residual_z", "envelope_violation", "cycle_p_value", "decoder_verified")
_DECODER = "(raw.x - raw.y) / cal.slope"

M2D_INSTRUCTIONS = """Use no tools. Return one JSON object only, under 2000 tokens.
Infer three action scores maximizing reward from source_evidence_summary rows
[round, action, public features, reward, measured signed contrast z or null].
Return exactly these fields. protocol has channels [0,1] and reference_levels
[0.0,s] with s equal to declared_reference_span. decoder is the expression
string (raw.x - raw.y) / cal.slope. policy maps the three string keys 0, 1,
2 to arithmetic score strings. Use decimal constants, z, public.step,
public.previous, public.total, public.has_measurement, public.span, parentheses,
+ - * / and **2 only. Divide only by numeric constants in scores. Degree in z
must be at most two. Highest score wins. passive_action is an integer from 0
through 2. dependencies lists the instrument handles and family_id.
applicable_domain equals family_id. A revision residual_z >= 2 denotes
repeated reward shortfalls with public evidence favoring exchanging actions
0 and 2 after checking calibration. Account for this in scores and passive_action.
If decoder_verified is false, correct the decoder using the stated formula."""


def _number(value):
    if type(value) not in (int, float) or not -1e9 <= value <= 1e9:
        raise ValueError("Expected a bounded finite number")
    return float(value)


def _public_values(values, keys):
    if not isinstance(values, Mapping) or any(type(k) is not str or k not in keys for k in values):
        raise ValueError("Unauthorized public field")
    result = {}
    for key, value in values.items():
        if key in ("has_measurement", "envelope_violation", "decoder_verified") and type(value) is bool:
            result[key] = value
        elif key == "previous" and value is None:
            result[key] = None
        else:
            _number(value)
            if ((key == "span" and value not in (.5, 1.))
                    or (key == "cycle_p_value" and not 0 <= value <= 1)
                    or (key in ("has_measurement", "envelope_violation", "decoder_verified")
                        and value not in (0, 1))
                    or (key == "previous" and value not in (-1, 0, 1, 2))):
                raise ValueError("Invalid public feature")
            result[key] = value
    return MappingProxyType(result)


@dataclass(frozen=True, slots=True)
class PublicSourceContext:
    family_id: str
    literal_public_schedule: tuple[tuple[int, str, str], ...]
    source_evidence_summary: tuple[tuple[int, int, Mapping, float, float | None], ...]
    declared_reference_span: float
    revision_context: Mapping | None = None
    action_space: tuple[str, ...] = ACTIONS
    instrument_handles: tuple[str, ...] = HANDLES

    def __post_init__(self):
        if (type(self.family_id) is not str or self.family_id not in FAMILIES
                or self.action_space != ACTIONS or self.instrument_handles != HANDLES
                or _number(self.declared_reference_span) not in (.5, 1.)):
            raise ValueError("Invalid M2d public domain")
        schedule = []
        for t, handle, family in self.literal_public_schedule:
            if (type(t) is not int or t != len(schedule) or t >= 36
                    or type(handle) is not str or handle not in HANDLES
                    or type(family) is not str or family not in FAMILIES):
                raise ValueError("Invalid literal schedule")
            schedule.append((t, handle, family))
        evidence = []
        for t, action, features, reward, z in self.source_evidence_summary:
            if (type(t) is not int or not 0 <= t < min(18, len(schedule))
                    or (evidence and t <= evidence[-1][0]) or schedule[t][2] != self.family_id
                    or type(action) is not int or action not in (0, 1, 2)):
                raise ValueError("Expected ordered source transitions for this family")
            view = _public_values(features, _FEATURES)
            if bool(view.get("has_measurement", z is not None)) != (z is not None):
                raise ValueError("Inconsistent measurement receipt")
            evidence.append((t, action, view, _number(reward), None if z is None else _number(z)))
        object.__setattr__(self, "literal_public_schedule", tuple(schedule))
        object.__setattr__(self, "source_evidence_summary", tuple(evidence))
        if self.revision_context is not None:
            object.__setattr__(self, "revision_context", _public_values(self.revision_context, _REVISION))


def build_m2d_proposer_prompt(context: PublicSourceContext) -> str:
    """Project each field explicitly. No object serialization or free text."""
    if type(context) is not PublicSourceContext:
        raise ValueError("Expected a PublicSourceContext")
    payload = dict(family_id=context.family_id, action_space=ACTIONS, instrument_handles=HANDLES,
                   literal_public_schedule=context.literal_public_schedule,
                   declared_reference_span=context.declared_reference_span,
                   source_evidence_summary=[(t, a, dict(view), r, z)
                                            for t, a, view, r, z in context.source_evidence_summary])
    if context.revision_context is not None:
        payload["revision_context"] = dict(context.revision_context)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def mock_m2d_proposal(prompt: str) -> dict:
    """Fit a local quadratic per action using only the supplied observations."""
    public = json.loads(prompt)
    rows = public["source_evidence_summary"]
    rewards = [row[3] for row in rows] or [0.]
    pooled = math.fsum(rewards) / len(rewards)
    scale = max(.1, max(rewards) - min(rewards))
    means, policy = [], {}
    for action in range(3):
        samples = [row for row in rows if row[1] == action]
        means.append(math.fsum(row[3] for row in samples) / len(samples) if samples else pooled)
        measured = [max(-1., min(1., row[4])) for row in samples if row[4] is not None]
        center = math.fsum(measured) / len(measured) if measured else 0.
        policy[str(action)] = f"{means[-1]:.8f} - {scale:.8f} * (z - ({center:.8f}))**2"
    passive = means.index(max(means))
    if public.get("revision_context", {}).get("residual_z", 0.) >= 2.:
        policy["0"], policy["2"] = policy["2"], policy["0"]
        passive = 2 - passive
    return dict(protocol=dict(channels=[0, 1], reference_levels=[0., public["declared_reference_span"]]),
                decoder=_DECODER, policy=policy, passive_action=passive,
                dependencies=[*public["instrument_handles"], public["family_id"]],
                applicable_domain=public["family_id"])


# Lower the AST into a sparse polynomial with exact rational coefficients.
# A monomial is a sorted tuple of names. Only the decoder admits 1/cal.slope.
_RAW = ("raw.x", "raw.y", "cal.slope", "cal.offset")
_SCORE = ("z", *("public." + k for k in _FEATURES))
_INVERSE = "1/cal.slope"


def _multiply(left, right):
    result = defaultdict(Fraction)
    for a, x in left.items():
        for b, y in right.items():
            factors = list(a + b)
            while "cal.slope" in factors and _INVERSE in factors:
                factors.remove("cal.slope")
                factors.remove(_INVERSE)
            if len(factors) > 6 or factors.count("z") > 2 or len(result) > 64:
                raise ValueError("Excessive polynomial degree or size")
            key = tuple(sorted(factors))
            result[key] += x * y
            v = result[key]
            if max(v.numerator.bit_length(), v.denominator.bit_length()) > 1024:
                raise ValueError("Excessive coefficient size")
    return result


def _polynomial(expression, allowed):
    if type(expression) is not str or not 0 < len(expression) <= 384:
        raise ValueError("Expected a short arithmetic expression")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid arithmetic expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 96:
        raise ValueError("Expression too large")

    def visit(node):
        terms = lower(node)
        if any(max(v.numerator.bit_length(), v.denominator.bit_length()) > 256
               for v in terms.values()):
            raise ValueError("Arithmetic precision limit exceeded")
        return terms

    def lower(node):
        if isinstance(node, ast.Constant):
            if abs(_number(node.value)) > 10000:
                raise ValueError("Oversized coefficient")
            return {(): Fraction(str(node.value))}
        if isinstance(node, ast.Name) and node.id == "z" and "z" in allowed:
            return {("z",): Fraction(1)}
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            name = node.value.id + "." + node.attr
            if name in allowed:
                return {(name,): Fraction(1)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            child = visit(node.operand)
            return child if isinstance(node.op, ast.UAdd) else {k: -v for k, v in child.items()}
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                sign = 1 if isinstance(node.op, ast.Add) else -1
                result = dict(left)
                for key, value in right.items():
                    result[key] = result.get(key, 0) + sign * value
                return result
            if isinstance(node.op, ast.Mult):
                return _multiply(left, right)
            if isinstance(node.op, ast.Pow) and right == {(): 2}:
                return _multiply(left, left)
            if isinstance(node.op, ast.Div):
                if right == {("cal.slope",): 1}:
                    return _multiply(left, {(_INVERSE,): Fraction(1)})
                if len(right) == 1 and abs(right.get((), 0)) >= Fraction(1, 1000000):
                    return {k: v / right[()] for k, v in left.items()}
        raise ValueError("Forbidden arithmetic primitive")

    return {k: v for k, v in visit(tree.body).items() if v}


def _decode(x, y, slope, offset=0.):
    if not all(map(math.isfinite, (x, y, slope, offset))) or slope == 0:
        raise ValueError("Unusable calibration")
    value = (x - y) / slope
    if not math.isfinite(value):
        raise ValueError("Decoder overflow")
    return value


def V_decoder(expression: str) -> bool:
    """Prove equivalence before lowering to the normalized decoder.

    Even an interpolant that agrees on every test point must satisfy the
    symbolic identity. Check both the direct and complementary channel grids.
    """
    try:
        result = _polynomial(expression, _RAW)
    except ValueError:
        return False
    if result != {(_INVERSE, "raw.x"): 1, (_INVERSE, "raw.y"): -1}:
        return False
    for slope in (-1.7, -.5, .5, 1.25):
        for x in DECODER_GRID:
            for y in (0., 1. - x):
                for offset in (-.9, 0., .7):
                    z = _decode(offset + slope*x, offset + slope*y, slope, offset)
                    if not math.isclose(z, x - y, abs_tol=1e-12):
                        return False
    return True


@dataclass(frozen=True, slots=True)
class RivalBound:
    rival: int
    margin: float
    sensitivity: float
    curvature: float
    se_gap: float
    uncertainty_bound: float


@dataclass(frozen=True, slots=True)
class DecisionBounds:
    action: int
    rivals: tuple[RivalBound, RivalBound]
    margin: float
    sensitivity: float
    second_order_coeff: float
    uncertainty_bound: float

    @property
    def certified(self):
        return self.margin > 2 * self.uncertainty_bound


def _rival_bound(j, margin, b, c, mean, se, crit):
    """Exact derivative extrema for h(g) = a + b/g + c/g² at fixed raw signal.

    The deterministic (g, z = signal/g) grid includes both endpoints, the
    center and *all* interior stationary points of h' and h''. A slope interval
    spanning zero cannot certify a measured action.
    """
    lo, hi = mean - crit*se, mean + crit*se
    if lo <= 0 <= hi:
        return RivalBound(j, margin, math.inf, math.inf, math.inf, math.inf)
    grid = [lo, mean, hi]
    if b:
        for candidate in (-3*c/b, -4*c/b):
            if lo < candidate < hi:
                grid.append(candidate)
    lipschitz = curvature = 0.
    for g in grid:
        lipschitz = max(lipschitz, abs((b*g + 2*c) / g**3))
        curvature = max(curvature, abs((2*b*g + 6*c) / g**4))
    se_gap = lipschitz * se
    return RivalBound(j, margin, lipschitz, curvature, se_gap, crit*se_gap)


def _roots(a, b, c):
    """Real roots of a + b*z + c*z². Avoid cancellation near a linear score."""
    if not c:
        return (-a / b,) if b else ()
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return ()
    if not discriminant:
        return (-b / (2*c),)
    q = -.5 * (b + math.copysign(math.sqrt(discriminant), b))
    return q/c, a/q


def _evaluate(coefficients, z):
    return tuple(a + z * (b + c*z) for a, b, c in coefficients)


def _intervals(coefficients):
    cuts = set()
    for i, j in ((0, 1), (0, 2), (1, 2)):
        cuts.update(_roots(*(x-y for x, y in zip(coefficients[i], coefficients[j]))))
    if not cuts:
        scores = _evaluate(coefficients, 0.)
        return (), (scores.index(max(scores)),)
    thresholds, actions = [], []
    ordered = sorted(cuts)
    points = [ordered[0] - max(1., abs(ordered[0]))]
    points.extend((x+y)/2 for x, y in zip(ordered, ordered[1:]))
    points.append(ordered[-1] + max(1., abs(ordered[-1])))
    for i, z in enumerate(points):
        scores = _evaluate(coefficients, z)
        winner = scores.index(max(scores))
        if not actions or actions[-1] != winner:
            if i:
                thresholds.append(ordered[i-1])
            actions.append(winner)
    return tuple(thresholds), tuple(actions)


@dataclass(frozen=True, slots=True)
class M2dProposalPackage:
    protocol: Mapping
    decoder: str
    policy: Mapping[str, str]
    dependencies: tuple[str, ...]
    applicable_domain: str
    passive_action: int = 1
    _terms: tuple = field(init=False, repr=False)
    _fixed: tuple | None = field(init=False, repr=False, default=None)
    _intervals: tuple | None = field(init=False, repr=False, default=None)

    def __post_init__(self):
        domain, deps = self.applicable_domain, self.dependencies
        if (domain not in FAMILIES or not isinstance(deps, (tuple, list))
                or not all(type(x) is str and x in (*HANDLES, domain) for x in deps)
                or len(deps) < 2 or len(set(deps)) != len(deps) or domain not in deps):
            raise ValueError("Invalid premise dependencies")
        if (type(self.passive_action) is not int or self.passive_action not in (0, 1, 2)
                or not isinstance(self.policy, Mapping) or self.policy.keys() != set(ACTIONS)):
            raise ValueError("Expected exactly three scores and a valid passive action")
        if not V_decoder(self.decoder):
            raise ValueError("V_decoder failed")
        if not isinstance(self.protocol, Mapping) or self.protocol.keys() != {"channels", "reference_levels"}:
            raise ValueError("Unexpected measurement protocol")
        channels, levels = self.protocol["channels"], self.protocol["reference_levels"]
        if (not isinstance(channels, (list, tuple)) or tuple(channels) != (0, 1)
                or not all(type(i) is int for i in channels)
                or not isinstance(levels, (list, tuple)) or len(levels) != 2
                or _number(levels[0]) != 0. or _number(levels[1]) not in (.5, 1.)):
            raise ValueError("Unauthorized channel or reference level")
        protocol = dict(channels=(0, 1), reference_levels=tuple(levels))
        object.__setattr__(self, "protocol", MappingProxyType(protocol))
        object.__setattr__(self, "policy", MappingProxyType(dict(self.policy)))
        object.__setattr__(self, "dependencies", tuple(deps))
        terms = []
        dynamic = False
        for action in ACTIONS:
            score = []
            for factors, value in _polynomial(self.policy[action], _SCORE).items():
                if not 1e-14 <= abs(value) <= 10000:
                    raise ValueError("Ill-conditioned score coefficient")
                keys = tuple(x[7:] for x in factors if x != "z")
                dynamic |= bool(keys)
                score.append((factors.count("z"), float(value), keys))
            terms.append(tuple(score))
        object.__setattr__(self, "_terms", tuple(terms))
        coefficients = self.coefficients()
        if not dynamic:
            object.__setattr__(self, "_fixed", coefficients)
            object.__setattr__(self, "_intervals", _intervals(coefficients))

    decode = staticmethod(_decode)

    def coefficients(self, public=None):
        """Return (constant, linear, quadratic) in z for each action."""
        if self._fixed is not None:
            return self._fixed
        view = dict(step=0, previous=-1, total=20., has_measurement=True,
                    span=self.protocol["reference_levels"][1])
        if public is not None:
            view.update(_public_values(public, _FEATURES))
            if view["previous"] is None:
                view["previous"] = -1
        result = []
        for score in self._terms:
            row = [0., 0., 0.]
            for degree, value, keys in score:
                for key in keys:
                    value *= view[key]
                row[degree] += value
            if any(abs(x) > 10000 for x in row):
                raise ValueError("Public features exceed score domain")
            result.append(tuple(row))
        return tuple(result)

    def scores(self, z, public=None):
        return _evaluate(self.coefficients(public), _number(z))

    def action(self, z, public=None):
        if z is None:
            return self.passive_action
        scores = self.scores(z, public)
        return scores.index(max(scores))

    def intervals(self, public=None):
        """Thresholds and winning actions left to right for normal integration."""
        return self._intervals or _intervals(self.coefficients(public))

    def bounds(self, z, g_hat, se, public=None, z_crit=1.96):
        """Bound all rivals. se is for the joint GLS contrast, including covariance."""
        if not all(map(math.isfinite, (g_hat, se, z_crit))) or se < 0 or z_crit <= 0:
            raise ValueError("Invalid slope distribution")
        z = _number(z)
        coefficients = self.coefficients(public)
        scores = _evaluate(coefficients, z)
        winner = scores.index(max(scores))
        _, b, c = coefficients[winner]
        signal = z * g_hat
        rivals = tuple(
            _rival_bound(j, scores[winner] - scores[j], (b-bj)*signal,
                         (c-cj)*signal**2, g_hat, se, z_crit)
            for j, (_, bj, cj) in enumerate(coefficients) if j != winner
        )
        left, right = rivals
        return DecisionBounds(winner, rivals, min(left.margin, right.margin),
                              max(left.sensitivity, right.sensitivity),
                              .5 * max(left.curvature, right.curvature),
                              max(left.uncertainty_bound, right.uncertainty_bound))


def compile_m2d_proposal(proposal: dict, context: PublicSourceContext) -> M2dProposalPackage:
    """Fail closed so that the caller can meter and record an explicit fallback."""
    required = {"protocol", "decoder", "policy", "dependencies", "applicable_domain"}
    if (not isinstance(proposal, dict)
            or proposal.keys() - {"passive_action"} != required
            or proposal["applicable_domain"] != context.family_id):
        raise ValueError("Invalid proposal shape or domain")
    package = M2dProposalPackage(**proposal)
    if package.protocol["reference_levels"][1] != context.declared_reference_span:
        raise ValueError("Unauthorized reference span")
    for span in (1., context.declared_reference_span):
        features = dict(step=0, previous=-1, total=10 if context.family_id == "Fam_C" else 20,
                        has_measurement=True, span=span)
        package.intervals(features)
    return package
