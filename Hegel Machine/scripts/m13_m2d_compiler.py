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
import sys
from types import MappingProxyType
from typing import Literal

import numpy as np


ACTIONS = ("0", "1", "2")
NUMBER_LIMIT = 1e9
HANDLES = ("inst_0", "inst_1", "inst_2")
FAMILIES = ("Fam_A", "Fam_B", "Fam_C")
DECODER_GRID = (0., .2, .25, .35, .5, .65, .75, .8, 1.)
_FEATURES = ("step", "previous", "total", "has_measurement", "span")
_REVISION = ("residual_z", "envelope_violation")
_DECODER = "(raw.x - raw.y) / cal.slope"

M2D_INSTRUCTIONS = """Use no tools. Return one JSON object only, at most 2000 tokens.
Estimate each action's expected reward on the observed reward scale from source_evidence_summary.
Each row is [round, action, public features, reward, measured signed contrast z or null].
If historical_source_evidence is present, each row is [action, reward, measured signed contrast z] from clean prior source rounds for the same family; use both historical_source_evidence and source_evidence_summary to estimate each action's expected reward.
If revision_context is present, inspect the public evidence (residual_z,
envelope_violation, observed_recent_transitions in the same row format, as
available) and revise the contract if warranted. Only then, you may add
revision_action (KEEP, INVERT_MAP, or REFIT) to describe the contract you
return relative to incumbent_policy and incumbent_passive_action, if supplied.

All fields in this JSON skeleton are required. Replace the placeholders.
{"protocol":{"channels":[0,1],"reference_levels":[0.0,"<span>"]},
 "decoder":"<expression>","policy":{"0":"<expression>","1":"<expression>","2":"<expression>"},
 "passive_action":"<integer>","dependencies":["<handle>","<family_id>"],
 "applicable_domain":"<family_id>"}
Replace "<span>" with the numeric declared_reference_span. Replace "<integer>"
with the unquoted integer 0, 1, or 2 to use without a measurement.
dependencies is a flat array of unique strings containing one or more
instrument_handles and the input family_id.

The decoder expression maps raw.x, raw.y, cal.slope, cal.offset to the calibrated
signed contrast z, defined as calibrated channel 0 (raw.x) minus calibrated
channel 1 (raw.y). Each policy score uses only z,
public.step, public.previous, public.total, public.has_measurement, public.span.
Highest score wins. Each expression must be a string of <= 384 characters and
<= 96 AST nodes.
Use decimal numbers, parentheses, + - * / and **2 only (no functions or conditionals).
Divide by constants of magnitude >= 1e-6 or, in the decoder only, cal.slope.
Use total degree <= 6 and degree in z <= 2. Use finite coefficients with
magnitude <= 10000 and nonzero score coefficients of magnitude >= 1e-14."""


def _number(value):
    if type(value) not in (int, float) or not -NUMBER_LIMIT <= value <= NUMBER_LIMIT:
        raise ValueError("Expected a bounded finite number")
    return float(value)


def _public_values(values, keys):
    if not isinstance(values, Mapping) or any(type(k) is not str or k not in keys for k in values):
        raise ValueError("Unauthorized public field")
    result = {}
    for key, value in values.items():
        if key in ("has_measurement", "envelope_violation") and type(value) is bool:
            result[key] = value
        elif key == "previous" and value is None:
            result[key] = None
        else:
            _number(value)
            if ((key == "span" and value not in (.5, 1.))
                    or (key in ("has_measurement", "envelope_violation")
                        and value not in (0, 1))
                    or (key == "previous" and value not in (-1, 0, 1, 2))):
                raise ValueError("Invalid public feature")
            result[key] = value
    return MappingProxyType(result)


def _public_transitions(rows, schedule, family, start, stop):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("Expected a public transition array")
    evidence = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 5:
            raise ValueError("Invalid public transition")
        t, action, features, reward, z = row
        if (type(t) is not int or not start <= t < stop or schedule[t][2] != family
                or type(action) is not int or action not in (0, 1, 2)):
            raise ValueError("Expected ordered transitions for this family")
        view = _public_values(features, _FEATURES)
        if bool(view.get("has_measurement", z is not None)) != (z is not None):
            raise ValueError("Inconsistent measurement receipt")
        evidence.append((t, action, view, _number(reward), None if z is None else _number(z)))
        start = t + 1
    return tuple(evidence)


@dataclass(frozen=True, slots=True)
class PublicSourceContext:
    family_id: str
    literal_public_schedule: tuple[tuple[int, str, str], ...]
    source_evidence_summary: tuple[tuple[int, int, Mapping, float, float | None], ...]
    declared_reference_span: float
    revision_context: Mapping | None = None
    action_space: tuple[str, ...] = ACTIONS
    instrument_handles: tuple[str, ...] = HANDLES
    historical_source_evidence: tuple[tuple[int, float, float], ...] = ()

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
        evidence = _public_transitions(self.source_evidence_summary, schedule, self.family_id,
                                       0, min(18, len(schedule)))
        if type(self.historical_source_evidence) not in (tuple, list):
            raise ValueError("Expected a public history array")
        history = []
        for row in self.historical_source_evidence:
            if (type(row) not in (tuple, list) or len(row) != 3
                    or type(row[0]) is not int or row[0] not in (0, 1, 2)):
                raise ValueError("Invalid historical source observation")
            history.append((row[0], _number(row[1]), _number(row[2])))
        object.__setattr__(self, "historical_source_evidence", tuple(history))
        object.__setattr__(self, "literal_public_schedule", tuple(schedule))
        object.__setattr__(self, "source_evidence_summary", evidence)
        if self.revision_context is not None:
            if not isinstance(self.revision_context, Mapping):
                raise ValueError("Expected public revision evidence")
            values = dict(self.revision_context)
            rows = values.pop("observed_recent_transitions", ())
            recent = _public_transitions(rows, schedule, self.family_id,
                                         evidence[-1][0] + 1 if evidence else 0, len(schedule))
            revision = dict(observed_recent_transitions=recent)
            if "incumbent_policy" in values:
                policy = values.pop("incumbent_policy")
                if not isinstance(policy, Mapping) or policy.keys() != set(ACTIONS):
                    raise ValueError("Expected three incumbent scores")
                for expression in policy.values():
                    # Restrict this channel to the same public arithmetic as the compiler.
                    _polynomial(expression, _SCORE)
                revision["incumbent_policy"] = MappingProxyType(dict(policy))
            if "incumbent_passive_action" in values:
                passive = values.pop("incumbent_passive_action")
                if type(passive) is not int or passive not in (0, 1, 2):
                    raise ValueError("Invalid incumbent passive action")
                revision["incumbent_passive_action"] = passive
            revision.update(_public_values(values, _REVISION))
            object.__setattr__(self, "revision_context", MappingProxyType(revision))


def _wire_rows(rows):
    return [(t, a, dict(view), r, z) for t, a, view, r, z in rows]


def build_m2d_proposer_prompt(context: PublicSourceContext) -> str:
    """Project each field explicitly. No object serialization or free text."""
    if type(context) is not PublicSourceContext:
        raise ValueError("Expected a PublicSourceContext")
    payload = dict(family_id=context.family_id, action_space=ACTIONS, instrument_handles=HANDLES,
                   literal_public_schedule=context.literal_public_schedule,
                   declared_reference_span=context.declared_reference_span,
                   source_evidence_summary=_wire_rows(context.source_evidence_summary))
    if context.historical_source_evidence:
        payload["historical_source_evidence"] = context.historical_source_evidence
    if context.revision_context is not None:
        revision = dict(context.revision_context)
        revision["observed_recent_transitions"] = _wire_rows(revision["observed_recent_transitions"])
        if "incumbent_policy" in revision:
            revision["incumbent_policy"] = dict(revision["incumbent_policy"])
        payload["revision_context"] = revision
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _ridge_score(samples, mean):
    """Fit measured rows, centering the regressors to leave the intercept unpenalized."""
    measured = [(z, reward) for reward, z in samples if z is not None]
    a, b, c = mean, 0., 0.
    if len(measured) >= 2:
        z, rewards = np.asarray(measured, dtype=float).T
        degree = min(2, len(measured) - 1)
        design = np.vander(z, degree + 1, increasing=True)[:, 1:]
        center = design.mean(axis=0)
        # Penalize slopes relative to the variation in the observed rewards.
        # Bound the penalty between .01 on summed and .01 on mean squared error.
        centered = rewards - rewards.mean()
        ridge = .01 * max(1., min(len(measured), centered @ centered))
        slopes = np.linalg.lstsq(np.vstack((design - center, math.sqrt(ridge) * np.eye(degree))),
                                 np.r_[centered, np.zeros(degree)],
                                 rcond=None)[0]
        a = rewards.mean() - center @ slopes
        b = slopes[0]
        if degree == 2:
            c = slopes[1]
    a, b, c = (max(-10000., min(10000., x)) for x in (a, b, c))
    return f"{a:.8f} {b:+.8f} * z {c:+.8f} * z**2"


def mock_m2d_proposal(prompt: str) -> dict:
    """Fit a local quadratic per action using only the supplied observations."""
    public = json.loads(prompt)
    revision = public.get("revision_context", {})
    recent = revision.get("observed_recent_transitions", [])
    incumbent = revision.get("incumbent_policy")
    seen = {a for _, a, _, _, _ in recent}
    rows = public.get("historical_source_evidence", [])
    rows.extend((a, r, z) for _, a, _, r, z in public["source_evidence_summary"])
    if incumbent:
        # Fit changed actions on recent observations, retaining unobserved scores.
        rows = [row for row in rows if row[0] not in seen]
    rows.extend((a, r, z) for _, a, _, r, z in recent)
    rewards = [r for _, r, _ in rows] or [0.]
    pooled = math.fsum(rewards) / len(rewards)
    means, policy = [], {}
    for action in range(3):
        samples = [(r, z) for a, r, z in rows if a == action]
        means.append(math.fsum(r for r, _ in samples) / len(samples) if samples else pooled)
        policy[str(action)] = (incumbent[str(action)] if incumbent and action not in seen
                               else _ridge_score(samples, means[-1]))
    passive = means.index(max(means))
    proposal = dict(protocol=dict(channels=[0, 1], reference_levels=[0., public["declared_reference_span"]]),
                    decoder=_DECODER, policy=policy, passive_action=passive,
                    dependencies=[*public["instrument_handles"], public["family_id"]],
                    applicable_domain=public["family_id"])
    if not incumbent:
        return proposal
    old_passive = revision.get("incumbent_passive_action", passive)
    old = M2dProposalPackage(**dict(proposal, policy=incumbent, passive_action=old_passive))
    refit = M2dProposalPackage(**proposal)
    # Prefer the simpler explanations on tied measured prediction errors.
    losses = dict(KEEP=0., INVERT_MAP=0., REFIT=0.)
    for _, action, view, reward, z in recent:
        if z is not None:
            scores = old.scores(z, view)
            losses["KEEP"] += (scores[action] - reward)**2
            losses["INVERT_MAP"] += (scores[2 - action] - reward)**2
            losses["REFIT"] += (refit.scores(z, view)[action] - reward)**2
    choice = min(losses, key=losses.get)
    if choice == "KEEP":
        proposal.update(policy=incumbent, passive_action=old_passive)
    elif choice == "INVERT_MAP":
        proposal.update(policy={a: incumbent[b] for a, b in zip(ACTIONS, reversed(ACTIONS))},
                        passive_action=2 - old_passive)
    return dict(proposal, revision_action=choice)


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
    # Incumbent scores can enter a subsequent prompt. Never accept embedded comments.
    if type(expression) is not str or not 0 < len(expression) <= 384 or "#" in expression:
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
        return all(r.margin > 2 * r.uncertainty_bound for r in self.rivals)


def _rival_bound(j, margin, b, c, mean, se, crit, score_scale=(0., 0., 0.)):
    """Exact drop and derivative extrema for h(g) = a + b/g + c/g² at fixed signal."""
    lo, hi = mean - crit*se, mean + crit*se
    if lo <= 0 <= hi:
        return RivalBound(j, margin, math.inf, math.inf, math.inf, math.inf)
    # The value minimum and the derivative extrema for renewal use distinct grids.
    val_grid = [lo, hi]
    grid = [lo, mean, hi]
    if b:
        stationary = -2*c/b
        if lo < stationary < hi:
            val_grid.append(stationary)
        for candidate in (-3*c/b, -4*c/b):
            if lo < candidate < hi:
                grid.append(candidate)
    lipschitz = curvature = 0.
    for g in grid:
        lipschitz = max(lipschitz, abs((b*g + 2*c) / g**3))
        curvature = max(curvature, abs((2*b*g + 6*c) / g**4))
    # Shared score terms can dwarf the gap, especially near the pole. Allow
    # for rounding at the center and at each candidate, using only this pair.
    scale_a, scale_b, scale_c = score_scale
    tolerance = 1e-12 * (1. + abs(margin)) + 8 * math.ulp(scale_a + scale_b + scale_c)
    exact_drop = 0.
    for g in val_grid:
        drop = b * (1/mean - 1/g) + c * (1/(mean*mean) - 1/(g*g))
        factor = mean / g
        rounding = 8 * math.ulp(scale_a + factor * (scale_b + factor*scale_c))
        if se and 0. < margin - drop <= tolerance + rounding:
            drop = margin  # An ambiguous boundary has zero certifiable slack.
        exact_drop = max(exact_drop, drop)
    # This drop already covers the pairwise gap, so allocate half to each action.
    return RivalBound(j, margin, lipschitz, curvature, lipschitz * se, .5 * exact_drop)


def _roots(a, b, c, exact_abc=None):
    """Real roots of a + b*z + c*z². Avoid cancellation near a linear score."""
    discriminant = b*b - 4*a*c
    eps_d = 64. * sys.float_info.epsilon * (b*b + 4.*abs(a*c))
    if exact_abc is not None and abs(discriminant) <= eps_d:
        # Use the original rational gap, including subtraction of the two scores.
        ea, eb, ec = exact_abc
        if not ec:
            return (float(-ea / eb),) if eb else ()
        ed = eb*eb - 4*ea*ec
        if ed < 0:
            return ()
        if not ed:
            return (float(-eb / (2*ec)),)
        a, b, c = float(ea), float(eb), float(ec)
        discriminant = float(ed)
    if not c:
        return (-a / b,) if b else ()
    if discriminant < 0:
        return ()
    if not discriminant:
        return (-b / (2*c),)
    q = -.5 * (b + math.copysign(math.sqrt(discriminant), b))
    return q/c, a/q


def _evaluate(coefficients, z):
    return tuple(a + z * (b + c*z) for a, b, c in coefficients)


def polynomial_bounds(coefficients, z, g_hat, se, z_crit):
    """Shared certificate for validated inputs and unbounded Gaussian forecast pieces."""
    scores = _evaluate(coefficients, z)
    winner = scores.index(max(scores))
    a, b, c = coefficients[winner]
    signal = z * g_hat
    rivals = tuple(
        _rival_bound(j, scores[winner] - scores[j], (b-bj)*signal,
                     (c-cj)*signal**2, g_hat, se, z_crit,
                     (abs(a) + abs(aj), (abs(b) + abs(bj))*abs(z), (abs(c) + abs(cj))*z*z))
        for j, (aj, bj, cj) in enumerate(coefficients) if j != winner
    )
    worst = min(rivals, key=lambda r: r.margin - 2 * r.uncertainty_bound)
    return DecisionBounds(winner, rivals, worst.margin,
                          max(r.sensitivity for r in rivals),
                          .5 * max(r.curvature for r in rivals),
                          worst.uncertainty_bound)


def _score_crossings(coefficients, exact=None):
    cuts = set()
    for i, j in ((0, 1), (0, 2), (1, 2)):
        gap = tuple(x-y for x, y in zip(coefficients[i], coefficients[j]))
        exact_gap = None if exact is None else tuple(x-y for x, y in zip(exact[i], exact[j]))
        cuts.update(_roots(*gap, exact_abc=exact_gap))
    return tuple(sorted(cuts))


def _intervals(coefficients, exact=None):
    ordered = _score_crossings(coefficients, exact)
    if not ordered:
        scores = _evaluate(coefficients, 0.)
        return (), (scores.index(max(scores)),)
    thresholds, actions = [], []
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
    passive_action: int
    revision_action: Literal["KEEP", "INVERT_MAP", "REFIT"] | None = None
    _exact_terms: tuple = field(init=False, repr=False)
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
                score.append((factors.count("z"), value, keys))
            terms.append(tuple(score))
        object.__setattr__(self, "_exact_terms", tuple(terms))
        object.__setattr__(self, "_terms", tuple(
            tuple((degree, float(value), keys) for degree, value, keys in score) for score in terms))
        coefficients = self.coefficients()
        if not dynamic:
            object.__setattr__(self, "_fixed", coefficients)
            object.__setattr__(self, "_intervals", _intervals(coefficients, self.exact_coefficients()))

    decode = staticmethod(_decode)

    def coefficients(self, public=None):
        """Return (constant, linear, quadratic) in z for each action."""
        if self._fixed is not None:
            return self._fixed
        return self._coefficients(public, exact=False)

    def exact_coefficients(self, public=None) -> tuple[tuple[Fraction, Fraction, Fraction], ...]:
        """Use the rational terms retained during lowering for near-tied roots."""
        return self._coefficients(public, exact=True)

    def _coefficients(self, public, *, exact):
        view = dict(step=0, previous=-1, total=20., has_measurement=True,
                    span=self.protocol["reference_levels"][1])
        if public is not None:
            view.update(_public_values(public, _FEATURES))
            if view["previous"] is None:
                view["previous"] = -1
        if exact:
            view = {k: Fraction(str(v)) if type(v) is float else Fraction(v) for k, v in view.items()}
        result = []
        for score in (self._exact_terms if exact else self._terms):
            row = [Fraction(0) if exact else 0.] * 3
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
        return self._intervals or _intervals(self.coefficients(public), self.exact_coefficients(public))

    def score_crossings(self, public=None):
        """All isolated pairwise score ties, including tangencies and losing rivals."""
        return _score_crossings(self.coefficients(public), self.exact_coefficients(public))

    def bounds(self, z, g_hat, se, public=None, z_crit=1.96):
        """Bound all rivals. se is for the joint GLS contrast, including covariance."""
        if not all(map(math.isfinite, (g_hat, se, z_crit))) or se < 0 or z_crit <= 0:
            raise ValueError("Invalid slope distribution")
        return polynomial_bounds(self.coefficients(public), _number(z), g_hat, se, z_crit)


def compile_m2d_proposal(proposal: dict, context: PublicSourceContext) -> M2dProposalPackage:
    """Fail closed so that the caller can meter and record an explicit fallback."""
    required = {"protocol", "decoder", "policy", "passive_action", "dependencies", "applicable_domain"}
    if context.revision_context is not None and isinstance(proposal, dict):
        action = proposal.get("revision_action", "REFIT")
        if type(action) is not str or action not in ("KEEP", "INVERT_MAP", "REFIT"):
            raise ValueError("Invalid revision action")
        proposal = dict(proposal, revision_action=action)
        required.add("revision_action")
    if (not isinstance(proposal, dict)
            or proposal.keys() != required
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
