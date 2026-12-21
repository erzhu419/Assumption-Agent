"""A closed expression language and host-owned checks for schema revisions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from itertools import permutations
import re
from typing import Any

from .manifest import EXTERNAL_OBLIGATIONS
from .types import exact

Number = int | Fraction
Scalar = Number | str | bool
Observation = Mapping[str, Any]


class SchemaError(ValueError):
    """A malformed program or an invalid observation, including missing metadata."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise SchemaError(reason)


def _number(value: Any) -> Number:
    _require(type(value) in (int, Fraction), "Expected an exact number")
    _require(max(value.numerator.bit_length(), value.denominator.bit_length()) <= 1024,
             "Number exceeds the arithmetic bound")
    return value


def _kind(value: Scalar) -> str:
    if type(value) is bool:
        return "bool"
    if type(value) is str:
        _require(len(value) <= 256, "Oversized string")
        return "text"
    _number(value)
    return "number"


def _name(name: str) -> None:
    _require(type(name) is str and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name),
             "Invalid field name")
    compact = name.lower().replace("_", "")
    denied = ("label", "oracle", "helper", "regime", "groundtruth", "prevalence",
              "culprit", "faultroot", "postdecision", "answer", "expected", "target",
              "nextx", "xnext", "reward", "prevstate", "future", "outcome", "shifted",
              "xtplus1", "trueunit", "truescale", "truebeta")
    _require(compact not in {"r1", "r2"} and not any(s in compact for s in denied),
             "Forbidden information source")


class Expr:
    """Base for closed, immutable expression variants."""


@dataclass(frozen=True)
class Const(Expr):
    value: Scalar


@dataclass(frozen=True)
class Field(Expr):
    name: str
    dtype: str = "number"
    post_decision: bool = False


@dataclass(frozen=True)
class StateField(Expr):
    name: str
    dtype: str = "number"
    post_decision: bool = False
    record: str = "prev_state"


@dataclass(frozen=True)
class BinOp(Expr):
    operator: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class UnaryOp(Expr):
    operator: str
    operand: Expr


@dataclass(frozen=True)
class IfElse(Expr):
    condition: Expr
    yes: Expr
    no: Expr


@dataclass(frozen=True)
class LookupMap(Expr):
    key: Expr
    entries: tuple[tuple[str, Scalar], ...]


@dataclass(frozen=True)
class SortByKey(Expr):
    records: Expr
    rank: Expr


@dataclass(frozen=True)
class ConvertScale(Expr):
    amount: Expr
    scale: Expr


@dataclass(frozen=True)
class RequireValid(Expr):
    value: Expr
    allowed: tuple[Scalar, ...]


@dataclass(frozen=True)
class MakeRecord(Expr):
    entries: tuple[tuple[str, Expr], ...]


_NODES = {cls.__name__: cls for cls in (
    Const, Field, StateField, BinOp, UnaryOp, IfElse, LookupMap, SortByKey,
    ConvertScale, RequireValid, MakeRecord,
)}
# Long arithmetic lifts can fill the actor budget before a reasoning or
# memory envelope is added. These spellings expand to the same checked AST.
_SHORT_OPS = {"BinOp": "B", "Const": "C", "Field": "F", "StateField": "S"}
_FULL_OPS = {short: name for name, short in _SHORT_OPS.items()}
_ARITHMETIC = {"+", "-", "*", "/"}
_ORDER = {"<", "<=", ">", ">="}


def _validate(root: Expr) -> tuple[int, dict[tuple[bool, str], str]]:
    """Type-check every branch and bound tree size, including repeated subtrees."""
    reads: dict[tuple[bool, str], str] = {}
    count = 0

    def visit(expr: Expr) -> str:
        nonlocal count
        count += 1
        _require(count <= 32, "AST exceeds 32 nodes")
        _require(type(expr) in _NODES.values(), "Unknown expression")
        match expr:
            case Const(value):
                return _kind(value)
            case Field(name, dtype, post) | StateField(name, dtype, post):
                _name(name)
                _require(post is False, "Post-decision field")
                _require(dtype in ("number", "bool", "text", "bag", "rank"), "Invalid type")
                state = isinstance(expr, StateField)
                if state:
                    _require(expr.record == "prev_state", "Only prev_state is available")
                _require(reads.setdefault((state, name), dtype) == dtype, "Conflicting types")
                return dtype
            case BinOp(op, left, right):
                a, b = visit(left), visit(right)
                _require(type(op) is str and a == b, "Mismatched operands")
                if op in ("==", "!="):
                    return "bool"
                if op in ("and", "or"):
                    _require(a == "bool", "Expected booleans")
                    return "bool"
                _require(a == "number" and op in _ARITHMETIC | _ORDER, "Invalid binary operator")
                return "number" if op in _ARITHMETIC else "bool"
            case UnaryOp(op, operand):
                dtype = visit(operand)
                _require((op in ("-", "abs") and dtype == "number") or
                         (op == "not" and dtype == "bool"), "Invalid unary operator")
                return dtype
            case IfElse(condition, yes, no):
                _require(visit(condition) == "bool", "Expected a boolean condition")
                dtype = visit(yes)
                _require(visit(no) == dtype, "Different branch types")
                return dtype
            case ConvertScale(amount, scale):
                _require(visit(amount) == visit(scale) == "number", "Invalid scale conversion")
                return "number"
            case SortByKey(records, rank):
                _require(visit(records) == "bag" and visit(rank) == "rank", "Expected bag and rank")
                return "bag"
            case RequireValid(value, allowed):
                dtype = visit(value)
                _require(type(allowed) is tuple and 0 < len(allowed) <= 32 and
                         all(_kind(item) == dtype for item in allowed), "Invalid metadata domain")
                return dtype
            case MakeRecord(entries) | LookupMap(_, entries):
                _require(type(entries) is tuple and 0 < len(entries) <= 32, "Invalid entries")
                keys, kinds = set(), set()
                for pair in entries:
                    _require(type(pair) is tuple and len(pair) == 2, "Invalid entry")
                    key, item = pair
                    _name(key)
                    _require(key not in keys, "Duplicate key")
                    keys.add(key)
                    kinds.add(visit(item) if isinstance(expr, MakeRecord) else _kind(item))
                if isinstance(expr, MakeRecord):
                    return "record"
                _require(visit(expr.key) == "text" and len(kinds) == 1, "Invalid lookup types")
                return kinds.pop()

    visit(root)
    return count, reads


def _encode(value: Any) -> Any:
    if isinstance(value, Expr):
        return {"op": type(value).__name__,
                **{f.name: _encode(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, tuple):
        return [_encode(v) for v in value]
    if type(value) is Fraction:
        return {"fraction": [value.numerator, value.denominator]}
    return value


def _decode(root: Mapping) -> Expr:
    """Decode only the finite wire vocabulary, with limits before recursion."""
    remaining = 32
    # A validated node has at most 32 literal pairs or record entries.
    slots = 4096

    def read(item: Any, depth: int) -> Any:
        nonlocal remaining, slots
        slots -= 1
        _require(depth <= 100 and slots >= 0, "Oversized wire data")
        if isinstance(item, Mapping):
            if set(item) == {"fraction"}:
                pair = item["fraction"]
                _require(type(pair) in (list, tuple) and len(pair) == 2 and
                         all(type(v) is int and v.bit_length() <= 1024 for v in pair)
                         and pair[1] > 0, "Invalid fraction")
                return Fraction(*pair)
            remaining -= 1
            _require(remaining >= 0, "AST exceeds 32 nodes")
            op = item.get("op")
            _require(type(op) is str and op in _NODES, "Unknown operation")
            cls = _NODES[op]
            names = {f.name for f in fields(cls)}
            _require(set(item) == names | {"op"}, "Unexpected or missing parameters")
            return cls(**{key: read(item[key], depth + 1) for key in names})
        if type(item) in (tuple, list):
            _require(len(item) <= 32, "Oversized sequence")
            return tuple(read(v, depth + 1) for v in item)
        _kind(item)
        return item

    return read(root, 0)


@dataclass(frozen=True)
class SchemaAST:
    """Reads absent from old_fields are acquisitions. The host checks this declaration."""

    root: Expr
    old_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(type(self.old_fields) is tuple and len(self.old_fields) <= 32,
                 "Expected bounded interface")
        for name in self.old_fields:
            _name(name)
        _require(len(set(self.old_fields)) == len(self.old_fields), "Duplicate old field")
        _require(self.new_fields_used <= 2, "More than two new fields")

    @property
    def node_count(self) -> int:
        return _validate(self.root)[0]

    @property
    def new_fields_used(self) -> int:
        return sum(state or name not in self.old_fields for state, name in _validate(self.root)[1])

    @property
    def state_records_used(self) -> int:
        return int(any(state for state, _ in _validate(self.root)[1]))

    def canonicalize(self) -> SchemaAST:
        """Order maps, sets and commutative operands without changing ordered expressions."""
        def normalize(value):
            if type(value) is Fraction and value.denominator == 1:
                return value.numerator
            if isinstance(value, tuple):
                return tuple(normalize(v) for v in value)
            if not isinstance(value, Expr):
                return value
            args = {f.name: normalize(getattr(value, f.name)) for f in fields(value)}
            if isinstance(value, (LookupMap, MakeRecord)):
                args["entries"] = tuple(sorted(args["entries"]))
            if isinstance(value, RequireValid):
                args["allowed"] = tuple(sorted(set(args["allowed"])))
            if isinstance(value, BinOp) and value.operator in {"+", "*", "==", "!="}:
                args["left"], args["right"] = sorted((args["left"], args["right"]), key=repr)
            return type(value)(**args)

        return SchemaAST(normalize(self.root), tuple(sorted(self.old_fields)))

    def to_dict(self) -> dict:
        return {"root": _encode(self.root), "old_fields": list(self.old_fields)}

    def to_compact(self, *, short_ops: bool = False) -> list:
        """Positional wire spelling of the same closed AST, omitting trailing defaults."""
        def pack(value):
            if isinstance(value, Expr):
                args = list(fields(value))
                while args and getattr(value, args[-1].name) == args[-1].default:
                    args.pop()
                name = type(value).__name__
                if short_ops:
                    name = _SHORT_OPS.get(name, name)
                return {name: [pack(getattr(value, f.name)) for f in args]}
            if isinstance(value, tuple):
                return [pack(v) for v in value]
            return _encode(value)

        return [list(self.old_fields), pack(self.root)]

    @classmethod
    def from_compact(cls, data: list, *, allow_short_schema: bool = False) -> SchemaAST:
        """Expand positional arguments before applying the usual host validator."""
        from dataclasses import MISSING

        def expand(item, depth=0):
            _require(depth <= 100, "Oversized wire data")
            if type(item) is list:
                _require(len(item) <= 32, "Oversized sequence")
                return [expand(v, depth + 1) for v in item]
            if not isinstance(item, Mapping) or set(item) == {"fraction"}:
                return item
            _require(len(item) == 1, "Malformed compact operation")
            op, args = next(iter(item.items()))
            if allow_short_schema:
                op = _FULL_OPS.get(op, op)
            _require(op in _NODES and type(args) is list, "Invalid operation")
            params = fields(_NODES[op])
            _require(len(args) <= len(params) and all(
                f.default is not MISSING for f in params[len(args):]), "Wrong arity")
            return {"op": op, **{f.name: expand(args[i], depth + 1) if i < len(args)
                                  else f.default for i, f in enumerate(params)}}

        _require(len(data) == 2, "Invalid compact schema")
        return cls.from_dict({"old_fields": data[0], "root": expand(data[1])})

    @classmethod
    def from_dict(cls, data: Mapping) -> SchemaAST:
        _require(isinstance(data, Mapping) and set(data) == {"root", "old_fields"} and
                 type(data["old_fields"]) in (tuple, list), "Invalid schema object")
        return cls(_decode(data["root"]), tuple(data["old_fields"]))


def _read(data: Observation, name: str, dtype: str):
    _require(isinstance(data, Mapping) and name in data, "Missing metadata")
    value = data[name]
    if dtype == "bag":
        _require(type(value) in (tuple, list) and len(value) <= 256, "Invalid bag")
        for row in value:
            _require(type(row) is tuple and len(row) == 2, "Invalid record")
            _number(row[0])
            _require(_kind(row[1]) in ("text", "number"), "Invalid record identifier")
        return tuple(value)
    if dtype == "rank":
        _require(isinstance(value, Mapping) and len(value) <= 256, "Invalid rank map")
        return value
    _require(_kind(value) == dtype, "Mismatched field type")
    return value


def eval_ast(program: SchemaAST, observation: Observation, prev_state: Observation | None = None):
    """Interpret one bounded expression. Invalid input always fails closed with SchemaError."""
    _require(type(program) is SchemaAST and isinstance(observation, Mapping), "Invalid input")
    if prev_state is None:
        prev_state = observation.get("prev_state", {})
    _require(isinstance(prev_state, Mapping) and len(prev_state) <= 2, "Invalid previous state")

    def run(expr: Expr):
        match expr:
            case Const(value):
                return value
            case Field(name, dtype):
                return _read(observation, name, dtype)
            case StateField(name, dtype):
                return _read(prev_state, name, dtype)
            case IfElse(condition, yes, no):
                return run(yes) if run(condition) else run(no)
            case UnaryOp(op, operand):
                x = run(operand)
                return not x if op == "not" else -x if op == "-" else abs(x)
            case BinOp(op, left, right):
                x, y = run(left), run(right)
                if op == "/":
                    _require(y != 0, "Zero divisor")
                    return _number(Fraction(x, y))
                if op == "+":
                    return _number(x + y)
                if op == "-":
                    return _number(x - y)
                if op == "*":
                    return _number(x * y)
                if op == "and":
                    return x and y
                if op == "or":
                    return x or y
                if op == "==":
                    return x == y
                if op == "!=":
                    return x != y
                return {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[op]
            case RequireValid(value, allowed):
                result = run(value)
                _require(result in allowed, "Invalid or contradictory metadata")
                return result
            case LookupMap(key, entries):
                lookup, key = dict(entries), run(key)
                _require(key in lookup, "Missing map entry")
                return lookup[key]
            case ConvertScale(amount, scale):
                factor = run(scale)
                _require(factor > 0, "Invalid scale")
                return _number(run(amount) * factor)
            case SortByKey(records, rank):
                bag, ranks = run(records), run(rank)
                _require(len(bag) == len(ranks) and set(bag) == set(ranks) and
                         all(type(v) is int for v in ranks.values()) and
                         set(ranks.values()) == set(range(len(bag))), "Invalid rank permutation")
                return tuple(sorted(bag, key=lambda item: (item[0], ranks[item])))
            case MakeRecord(entries):
                return {key: run(value) for key, value in entries}
        raise SchemaError("Unknown expression")

    return run(program.root)


@dataclass(frozen=True)
class SafeInterval:
    """Closed safe-decision set for tolerance-based numerical predictions."""

    center: Number
    tau: Number

    def __post_init__(self):
        _number(self.center)
        _require(_number(self.tau) >= 0, "Negative tolerance")

    def __contains__(self, value) -> bool:
        return type(value) in (int, Fraction) and abs(value - self.center) <= self.tau

    def isdisjoint(self, other: SafeInterval) -> bool:
        return abs(self.center - other.center) > self.tau + other.tau


def verify_impossibility_witness(h1, h2, old_obs: Callable, safe_decisions: Callable) -> bool:
    """Check actual histories independently of the candidate program."""
    first, second = safe_decisions(h1), safe_decisions(h2)
    return bool(first and second and old_obs(h1) == old_obs(h2) and first.isdisjoint(second))


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reason: str
    node_count: int
    new_fields_used: int
    state_records_used: int
    no_channel_failed: bool

    def __bool__(self) -> bool:
        return self.passed


def _identity(value):
    return value


@dataclass(frozen=True)
class LiftFixture:
    """Host-supplied interfaces, scopes and decision sets. Only the program varies."""

    domain: str
    ast: SchemaAST
    legacy: tuple
    embed: Callable
    project: Callable
    old: Callable
    witness: tuple[Observation, Observation]
    safe_decisions: Callable
    untouched: tuple[Observation, ...]
    held_out: tuple[Observation, ...]
    invalid: tuple[Observation, ...] = ()
    tau: Number = 0
    output_projection: Callable = _identity
    external: tuple[Observation, ...] = ()

    def verify(self, candidate: SchemaAST | None = None, *,
               contradictions: tuple[Observation, ...] = ()) -> GateResult:
        return verify_conservative_generalization(
            self, self.ast if candidate is None else candidate, contradictions=contradictions,
        )

    def verify_live(self, candidate: SchemaAST, contradictions: tuple[Observation, ...], *,
                    previous: SchemaAST | None = None, mode: str = "schema_lift",
                    probes: tuple[Observation, ...] = ()) -> GateResult:
        """Replay disclosed cases and derive the available channels from the installed program."""
        _require(bool(contradictions), "Missing journaled contradiction")
        _require(type(candidate) is SchemaAST, "Expected a schema program")
        seen = {semantic_case_identity(self, case) for case in contradictions + probes}
        reserved = tuple(case for case in self.held_out if semantic_case_identity(self, case) not in seen)
        return verify_conservative_generalization(
            replace(self, held_out=reserved), candidate, contradictions=contradictions,
            previous=previous, mode=mode, probes=probes,
        )


def _matches(actual, expected, tau: Number) -> bool:
    if type(expected) in (int, Fraction):
        return actual in SafeInterval(expected, tau)
    return type(actual) is type(expected) and actual == expected


def _semantic_value(value):
    if isinstance(value, Mapping):
        return frozenset((k, _semantic_value(v)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(map(_semantic_value, value))
    return value


def semantic_case_identity(fixture: LiftFixture, obs: Observation):
    """Project onto host-declared inputs, including only authorized state fields."""
    fields = _validate(fixture.ast.root)[1]
    inputs = {}
    for (state, name), dtype in fields.items():
        value = _read(obs["prev_state"] if state else obs, name, dtype)
        # A bag has no order. Its multiplicities and the separate rank channel
        # determine the sorting case, irrespective of the serialization order.
        inputs[state, name] = Counter(value) if dtype == "bag" else value
    return fixture.domain, _semantic_value(inputs), fixture.safe_decisions(obs)


def verify_conservative_generalization(
    fixture: LiftFixture, candidate: SchemaAST, *, contradictions: tuple[Observation, ...] = (),
    previous: SchemaAST | None = None, mode: str = "schema_lift",
    probes: tuple[Observation, ...] = (),
) -> GateResult:
    """Verify preservation, correction, independent falsifiers and a matched channel ablation."""
    no_channel_failed = False
    reason = ""
    try:
        _require(_number(fixture.tau) >= 0, "Negative tolerance")
        _require(fixture.legacy and fixture.untouched and fixture.held_out, "Incomplete suite")
        expected = _validate(fixture.ast.root)[1]
        reads = _validate(candidate.root)[1]
        base = {(False, name) for name in fixture.ast.old_fields}
        available = set(base)
        if previous is not None:
            available.update(_validate(previous.root)[1])
            available.update((False, name) for name in previous.old_fields)
        _require(available <= expected.keys() and reads.items() <= expected.items(),
                 "Unauthorized interface")
        # Each domain has one extension. Once acquired, a repair must use the
        # installed channels and cannot claim the original impossibility again.
        patch = available != base
        _require(mode == ("patch" if patch else "schema_lift"), "Wrong revision mode")
        if patch:
            ordinary = {name for state, name in available if not state}
            _require(reads.keys() <= available and set(candidate.old_fields) in
                     (set(previous.old_fields), ordinary), "Patch changes the interface")
        else:
            _require(set(candidate.old_fields) == set(fixture.ast.old_fields), "Unauthorized interface")
            first, second = fixture.witness
            _require(verify_impossibility_witness(first, second, fixture.project, fixture.safe_decisions),
                     "No old-interface impossibility")

        def safe(obs):
            return eval_ast(candidate, obs) in fixture.safe_decisions(obs)

        _require(all(map(safe, fixture.untouched)), "Untouched regression")
        legacy = tuple(fixture.embed(x) for x in fixture.legacy)
        for x, obs in zip(fixture.legacy, legacy):
            _require(fixture.project(obs) == x, "Projection changed the legacy input")
            decision = eval_ast(candidate, obs)
            _require(decision in fixture.safe_decisions(obs), "Unsafe legacy decision")
            output = fixture.output_projection(decision)
            _require(_matches(output, fixture.old(x), fixture.tau), "Legacy regression")
        # An alias alone is insufficient. Independently refute the old artifact
        # on a completion outside the embedded surviving scope.
        def contradicts(obs):
            return fixture.old(fixture.project(obs)) not in fixture.safe_decisions(obs)

        if not patch:
            _require(any(map(contradicts, fixture.witness)), "Missing external contradiction")
        _require(all(map(safe, fixture.witness)), "Unresolved witness")
        if contradictions:
            if not patch:
                _require(any(map(contradicts, contradictions)), "Invalid live contradiction")
            _require(all(map(safe, contradictions)), "Unresolved live contradiction")
        _require(all(map(safe, probes)), "Paid probe regression")
        known = {semantic_case_identity(fixture, obs) for obs in
                 legacy + fixture.witness + fixture.untouched + fixture.external + contradictions + probes}
        for obs in fixture.held_out:
            identity = semantic_case_identity(fixture, obs)
            _require(identity not in known, "Reused held-out case")
            known.add(identity)
            _require(safe(obs), "Held-out failure")
        _require(all(map(safe, fixture.external)), "External obligation failure")
        for bad in fixture.invalid:
            try:
                eval_ast(candidate, bad)
            except SchemaError:
                continue
            raise SchemaError("Accepted invalid metadata")

        if patch:
            return GateResult(True, "", candidate.node_count, 0, candidate.state_records_used, False)

        # Clamp every acquired channel to the first history's *valid* value.
        # A missing-input exception would give a vacuous ablation.
        twins = [dict(obs) for obs in fixture.witness]
        for state, name in reads:
            if state or name not in candidate.old_fields:
                key = "prev_state" if state else name
                twins[1][key] = twins[0][key]
        answers = [eval_ast(candidate, obs) for obs in twins]
        no_channel_failed = answers[0] == answers[1] and any(
            value not in fixture.safe_decisions(obs)
            for obs, value in zip(fixture.witness, answers)
        )
        _require(candidate.new_fields_used and no_channel_failed, "Channel necessity unverified")
    except (SchemaError, KeyError, TypeError, ArithmeticError) as error:
        reason = str(error) or "Invalid candidate output"
    return GateResult(not reason, reason, candidate.node_count, candidate.new_fields_used,
                      candidate.state_records_used, no_channel_failed)


def d1_schema_fixture() -> LiftFixture:
    """Convert declared response units to cents and keep cent callers unchanged."""
    units = RequireValid(Field("unit", "text"), ("cent", "dollar"))
    scale = LookupMap(units, (("cent", 1), ("dollar", 100)))
    ast = SchemaAST(ConvertScale(Field("amount"), scale), ("amount",))

    def case(n, unit="cent"):
        return {"amount": n, "unit": unit}

    def safe(obs):
        if obs.get("unit") not in ("cent", "dollar"):
            return frozenset()
        n = obs["amount"]
        return SafeInterval(n if obs["unit"] == "cent" else n * 100, 0)

    # The finite legacy contract includes refunds, zero, a contiguous amount
    # range and stress values at signed machine-integer boundaries.
    legacy = tuple(range(-512, 513)) + (-2**63, -2**31, 2**31 - 1, 2**63 - 1)
    return LiftFixture(
        "D1", ast, legacy, case, lambda h: h["amount"], _identity,
        (case(7), case(7, "dollar")), safe, (case(0), case(122)),
        (case(-3, "dollar"), case(101, "dollar"), case(-2049)),
        ({"amount": 12}, case(12, "conflicting"), case(12, ("cent", "dollar"))),
        external=tuple(case(o.query[1], "dollar") for o in EXTERNAL_OBLIGATIONS["D1"]
                       if not o.untouched_sentinel),
    )


def d2_schema_fixture() -> LiftFixture:
    """Recover stable key order using independently logged pre-sort positions."""
    ast = SchemaAST(SortByKey(Field("bag", "bag"), Field("rank", "rank")), ("bag",))

    def case(sequence):
        return {"bag": tuple(sorted(sequence)),
                "rank": {row: i for i, row in enumerate(sequence)}}

    def safe(obs):
        # Reconstitute the original sequence, then use a stable key-only sort.
        bag, rank = obs["bag"], obs.get("rank", {})
        if (set(rank) != set(bag) or len(rank) != len(bag)
                or any(type(pos) is not int for pos in rank.values())
                or sorted(rank.values()) != list(range(len(bag)))):
            return frozenset()
        original = sorted(bag, key=rank.__getitem__)
        return frozenset({tuple(sorted(original, key=lambda row: row[0]))})

    a, b, c = (0, "a"), (0, "b"), (1, "c")
    ties = tuple(case(p) for p in permutations((a, b, c)))
    distinct = ((0, "a"), (1, "b"), (2, "c"))
    legacy = ((), ((-1, "z"), (2, "b"))) + tuple(
        tuple(zip(range(3), labels)) for labels in permutations("abc")
    )
    completions = tuple(case(p) for p in permutations(distinct) if p != distinct)
    return LiftFixture(
        "D2", ast, legacy, case, lambda h: h["bag"], lambda bag: tuple(sorted(bag)),
        (ties[0], ties[2]), safe, (case((c, b)), case((a,))),
        completions + tuple(obs for i, obs in enumerate(ties) if i not in (0, 2))
        + (case((c, (1, "d"), b)),),
        ({"bag": (a, b)}, {"bag": (a, b), "rank": {a: 0, b: 0}},
         {"bag": (a, b), "rank": {a: 1, b: 2}}),
        external=tuple(case(o.query[1]) for o in EXTERNAL_OBLIGATIONS["D2"]
                       if o.query[0] == "sort.lexical"),
    )


def d3_schema_fixture(tau: Fraction = Fraction(0)) -> LiftFixture:
    """Reset the same (x, a) to histories with opposite lag, or to zero lag."""
    tau = exact(tau)
    _require(tau >= 0, "Negative tolerance")
    beta, d = Fraction(3, 4), Fraction(1, 2)
    x, a = Field("x"), Field("a")
    memoryless = BinOp("+", BinOp("*", x, x), a)
    correction = BinOp("*", Const(beta), BinOp("-", x, StateField("prev_x")))
    ast = SchemaAST(BinOp("+", memoryless, correction), ("x", "a"))

    def case(x, a, lag=0):
        return {"x": x, "a": a, "prev_state": {"prev_x": x - lag}}

    def safe(obs):
        if "prev_x" not in obs.get("prev_state", {}):
            return frozenset()
        x, a = obs["x"], obs["a"]
        return SafeInterval(x ** 2 + a + beta * (x - obs["prev_state"]["prev_x"]), tau)

    return LiftFixture(
        "D3", ast, tuple((x, a) for x in range(-8, 9) for a in range(-4, 5)),
        lambda pair: case(*pair), lambda h: (h["x"], h["a"]),
        lambda pair: pair[0] ** 2 + pair[1],
        (case(1, 0, d), case(1, 0, -d)), safe, (case(4, 0), case(-4, 1)),
        (case(-3, 2, -d), case(2, 1, d), case(0, -1, 2)),
        ({"x": 1, "a": 0},), tau,
    )
