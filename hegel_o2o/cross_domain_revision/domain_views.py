"""Closed programs, public measurements and independent XPSR client checks."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

from ..domains import d1_pricing as pricing
from ..domains import d2_formal_specs as ordering
from ..domains.d3_dynamics import NonlinearDynamics, StatePredictor, diagnose
from ..schema_lift import (
    BinOp, Const, ConvertScale, Field, IfElse, LiftFixture, LookupMap, RequireValid,
    SafeInterval, SchemaAST, SchemaError, SortByKey, StateField, UnaryOp, eval_ast,
    verify_conservative_generalization, verify_impossibility_witness,
)


@dataclass(frozen=True, kw_only=True)
class _ScopeFixture(LiftFixture):
    parameter: int | F
    units: tuple[str, str]


def wire_to_ast(wire: list) -> SchemaAST:
    """Decode the bounded positional JSON vocabulary of the frozen DSL."""
    if type(wire) is not list:
        raise SchemaError("Expected a compact schema")
    return SchemaAST.from_compact(wire, allow_short_schema=True)


def ast_to_wire(ast: SchemaAST) -> list:
    return ast.to_compact(short_ops=True)


def make_program(domain, parameter, units) -> SchemaAST:
    """Construct the normal form from the identified public coefficient."""
    if domain == "D1":
        if type(parameter) is not int or parameter <= 1 or units[0] == units[1]:
            raise ValueError("Invalid scale or units")
        unit = RequireValid(Field("unit", "text"), tuple(units))
        scales = LookupMap(unit, ((units[0], 1), (units[1], parameter)))
        return SchemaAST(ConvertScale(Field("amount"), scales), ("amount",))
    if domain == "D2" and type(parameter) is int and parameter in (0, 1):
        # The complete lifted interface admits both maps. The outer stable
        # sort determines the order, independent of the inner permutation.
        bag = Field("bag", "bag")
        other = Field(f"rank_{1 - parameter}", "rank")
        rank = Field(f"rank_{parameter}", "rank")
        return SchemaAST(SortByKey(SortByKey(bag, other), rank), ("bag",))
    if domain == "D3" and type(parameter) in (int, F) and parameter:
        x, a = Field("x"), Field("a")
        base = BinOp("+", BinOp("*", x, x), a)
        lag = BinOp("-", x, StateField("prev_x"))
        return SchemaAST(BinOp("+", base, BinOp("*", Const(F(parameter)), lag)), ("x", "a"))
    raise ValueError("Unsupported domain or coefficient")


def _rank_case(bag, reverse=False):
    # The two maps are indexed by record, never by serialized position.
    forward = {row: i for i, row in enumerate(sorted(bag))}
    backward = {row: len(bag) - 1 - i for row, i in forward.items()}
    first, second = (backward, forward) if reverse else (forward, backward)
    return {"bag": bag, "rank_0": first, "rank_1": second}


def _rank_probe(q):
    if not q:
        return _rank_case(((0, "g"), (1, "h")))
    # Either admissible result contradicts the legacy lexical tie break.
    bag = tuple((q - 1, letter) for letter in ("abc" if q == 1 else "def"))
    return {"bag": bag, "rank_0": dict(zip(bag, (1, 0, 2))),
            "rank_1": dict(zip(bag, (2, 1, 0)))}


def _sorted(case, source):
    records = tuple(sorted(case["bag"], key=case[f"rank_{source}"].__getitem__))
    return ordering._sort("sort.ranked", records)


def _lag_case(previous, x, a):
    return {"x": x, "a": a, "prev_state": {"prev_x": previous}}


def _probe_case(domain, units, q):
    if type(q) is not int or q not in (0, 1, 2):
        raise ValueError("Unknown diagnostic")
    if domain == "D1":
        return {"amount": (0, 7, -9)[q], "unit": units[1]}
    if domain == "D2":
        return _rank_probe(q)
    if domain == "D3":
        return _lag_case((1, 0, 2)[q], 1, 0)
    raise ValueError("Unknown domain")


def _public_input(domain, case):
    if domain == "D1":
        return [case["amount"], case["unit"]]
    if domain == "D2":
        bag = case["bag"]
        return [[list(row) for row in bag],
                *[[case[key][r] for r in bag] for key in ("rank_0", "rank_1")]]
    return [str(case["prev_state"]["prev_x"]), str(case["x"]), str(case["a"])]


def public_probe(domain, units, q):
    return _public_input(domain, _probe_case(domain, units, q))


def observe(domain, parameter, units, q) -> list:
    """Produce an exact JSON measurement without revealing a latent label."""
    case = _probe_case(domain, units, q)
    data = _public_input(domain, case)
    if domain == "D1":
        return [*data, data[0] * parameter]
    if domain == "D2":
        return [*data, [list(row) for row in _sorted(case, parameter)]]
    trial = NonlinearDynamics(parameter).intervene(*map(F, data))
    return [*data, str(trial.observed)]


def infer_parameter(domain, observation):
    if domain == "D1":
        n, _, reading = observation
        if n and reading % n == 0:
            return reading // n
    elif domain == "D2":
        bag, rank0, rank1, result = observation
        matches = []
        for i, ranks in enumerate((rank0, rank1)):
            indices = sorted(range(len(bag)), key=lambda j: (bag[j][0], ranks[j]))
            if [bag[j] for j in indices] == result:
                matches.append(i)
        if len(matches) == 1:
            return matches[0]
    elif domain == "D3":
        previous, x, a, reading = map(F, observation)
        if x != previous:
            return (reading - x*x - a) / (x - previous)
    raise ValueError("Non-identifying observation")


def program_parameter(domain, ast, units):
    """Recover a semantic coordinate by execution, without parsing tree shape."""
    case = _probe_case(domain, units, 1)
    value = eval_ast(ast, case)
    if domain == "D2":
        value = [list(row) for row in value]
    return infer_parameter(domain, [*_public_input(domain, case), value])


def _invoice(n, unit, quote):
    cells = {"cart.quote": quote}
    for name, op in (("cart.discount", pricing.discount), ("cart.subtotal", pricing.subtotal),
                     ("tax.amount", pricing.tax), ("cart.total", pricing.total)):
        cells[name] = op(n, unit, cells.__getitem__)
    total = cells["cart.total"]
    credit = total // 20
    net = total - credit
    return (*cells.values(), credit, net, -net)


def _expected_invoice(value):
    # Independent reference includes floor rounding on negative amounts.
    discount = value // 10
    subtotal = value - discount
    tax = subtotal // 5
    total = subtotal + tax
    credit = total // 20
    return value, discount, subtotal, tax, total, credit, total - credit, credit - total


def _client_cases(domain, units, t):
    if domain == "D1":
        return tuple({"amount": n, "unit": units[1]} for n in (-101 - 2*t, 39 + 6*t, 211 + t))
    if domain == "D2":
        return tuple(_rank_case(tuple((0 if i < ties else i, f"{units[i % 2]}{t}_{n}_{i}")
                                      for i in reversed(range(n))), (n + t) % 2)
                     for n, ties in ((3, 2), (4, 3), (5, 2)))
    if domain == "D3":
        return (_lag_case(F(-t-1, 7), F(t+2, 9), F(2, 5)),
                _lag_case(F(t+4, 11), F(-t-1, 5), F(-1, 3)))
    raise ValueError("Unknown domain")


def public_query(domain, units, t):
    """Return the first requested client input. Legacy callers see only S0."""
    if t in (0, 3, 4):
        if domain == "D1":
            return [13 + t]
        if domain == "D2":
            return [[[0, "e"], [1, "d"]]]
        return [t + 2, -1]
    return _public_input(domain, _client_cases(domain, units, t)[0])


def _rollout(parameter, ast, case):
    previous, x, action = case["prev_state"]["prev_x"], case["x"], case["a"]
    truth = NonlinearDynamics(parameter, sensor_bias=F(0))
    predictor = StatePredictor(ast)
    truth.reset(previous, x)
    predictor.reset(x, previous)
    return all(predictor.step(a) == truth.step(a) for a in (action, -action, F(3, 7)))


@lru_cache(maxsize=4096)
def downstream(domain, parameter, units, ast, t) -> bool:
    try:
        for case in _client_cases(domain, units, t):
            if domain == "D1":
                n, unit = case["amount"], case["unit"]
                if _invoice(n, unit, eval_ast(ast, case)) != _expected_invoice(n * parameter):
                    return False
            elif domain == "D2":
                source = case[f"rank_{parameter}"]
                original = tuple(sorted(case["bag"], key=source.__getitem__))
                if not ordering._valid(original, eval_ast(ast, case)):
                    return False
            elif not _rollout(parameter, ast, case):
                return False
        return True
    except (SchemaError, KeyError, TypeError, ArithmeticError):
        return False


def sentinel(domain, t) -> bool:
    """Execute each independent backup client and check its exact result."""
    n = 103 + 9*t
    if domain == "D1":
        backup = pricing.backup(n, "cent", None)
        return type(backup) is int and backup == n and backup % 97 == n % 97
    if domain == "D2":
        left, right = ordering._sides("square.increment", n)
        return left == right == (n + 1)**2
    if domain == "D3":
        return NonlinearDynamics().intervene(n, n, -1).observed == n*n - 1
    raise ValueError("Unknown domain")


def legacy(domain, t) -> bool:
    data = public_query(domain, (), t)
    if domain == "D1":
        n, = data
        return _invoice(n, "cent", pricing.primary(n, "cent")) == _expected_invoice(n)
    if domain == "D2":
        rows = tuple(map(tuple, data[0]))
        return ordering._valid(rows, ordering._sort("sort.lexical", rows))
    x, a = data
    return NonlinearDynamics().intervene(x, x, a).observed == x*x + a


def make_fixture(domain, parameter, units) -> LiftFixture:
    """Independent contracts with a shared public probe and fresh held-out cases."""
    ast = make_program(domain, parameter, units)
    # Exhaust the entire paid menu, including the non-identifying observation.
    probes = tuple(_probe_case(domain, units, q) for q in (0, 1, 2))
    scheduled = tuple(public_query(domain, units, t) for t in (0, 3, 4))
    if domain == "D1":
        def case(n, unit=units[0]):
            return {"amount": n, "unit": unit}

        def safe(obs):
            if obs.get("unit") not in units:
                return frozenset()
            scale = 1 if obs["unit"] == units[0] else parameter
            return SafeInterval(obs["amount"] * scale, 0)

        legacy = (-301, -1, 0, 1, 47, 2**31, *(n for n, in scheduled))
        return _ScopeFixture(
            domain, ast, legacy, case, lambda h: h["amount"], lambda n: n,
            (case(7), probes[1]), safe, (case(-4), case(86)),
            (case(-13, units[1]), case(109, units[1]), case(22, units[1]), case(-404)),
            ({"amount": 12}, case(17, "?")), external=probes, parameter=parameter, units=units,
        )
    if domain == "D2":
        ties = ((0, "a"), (0, "b"), (1, "c"))
        # Synthetic permutations on distinct keys cannot reveal a historical rank.
        untied = ((), ((-2, "s"), (0, "t")), ((1, "b"), (2, "a"), (3, "d")))
        untied += tuple(tuple(map(tuple, bag)) for bag, in scheduled)
        held = tuple(_rank_case(tuple((0 if i < k else i, f"z{n}_{k}_{i}")
                                      for i in range(n)), reverse)
                     for n in (3, 4, 5) for k in (2, 3) for reverse in (False, True))
        return _ScopeFixture(
            domain, ast, untied, _rank_case, lambda h: h["bag"],
            lambda bag: ordering._sort("sort.lexical", bag),
            (_rank_case(ties), _rank_case(ties, True)),
            lambda h: frozenset({_sorted(h, parameter)}),
            (_rank_case(((1, "j"),)),), held,
            ({"bag": ties}, {**_rank_case(ties), f"rank_{parameter}": {}}), external=probes,
            parameter=parameter, units=units,
        )

    def mechanism(h):
        x, a = h["x"], h["a"]
        return SafeInterval(x*x + a + parameter * (x - h["prev_state"]["prev_x"]), 0)

    legacy = ((-4, 2), (0, -1), (7, 1), *map(tuple, scheduled))
    return _ScopeFixture(
        domain, ast, legacy, lambda p: _lag_case(p[0], *p),
        lambda h: (h["x"], h["a"]), lambda p: p[0]**2 + p[1], probes[1:],
        mechanism, (_lag_case(1, 1, 0), _lag_case(-1, -1, 2)),
        (_lag_case(2, -3, 1), _lag_case(F(2, 3), 1, F(-1, 7)), _lag_case(-1, 0, 0)),
        ({"x": 1, "a": 0},), external=probes, parameter=parameter, units=units,
    )


def _condition_poly(node, fields):
    """Prove both operands are total before simplifying a comparison."""
    match node:
        case Const(n) if type(n) in (int, F):
            result = {(): F(n)} if n else {}
        case Field(name, "number") | StateField(name, "number") if node in fields:
            result = {(name,): F(1)}
        case UnaryOp("-", arg):
            result = _arithmetic("-", {}, _condition_poly(arg, fields))
        case BinOp("+" | "-" | "*" as op, left, right):
            result = _arithmetic(op, _condition_poly(left, fields), _condition_poly(right, fields))
        case BinOp("/", left, Const(c) as right) if type(c) in (int, F) and c != 0:
            result = _arithmetic("/", _condition_poly(left, fields), _condition_poly(right, fields))
        case _:
            raise SchemaError("Expected a total numeric condition")
    # Check every evaluated intermediate before a parent can cancel it.
    if not result.keys() - {()}:
        SchemaAST(Const(result.get((), 0)))
    else:
        term = next(iter(result))
        if len(result) != 1 or len(term) != 1 or result[term] not in (F(1), F(-1)):
            raise SchemaError("Unbounded conditional intermediate")
    return result


def _condition(test, fields):
    """Return a constant truth value, or None for a total but varying predicate."""
    match test:
        case BinOp("and" | "or" as op, left, right):
            a, b = _condition(left, fields), _condition(right, fields)
            absorbing = op == "or"
            if absorbing in (a, b):
                return absorbing
            return None if None in (a, b) else not absorbing
        case UnaryOp("not", arg):
            value = _condition(arg, fields)
            return None if value is None else not value
        case BinOp(op, left, right) if op in ("==", "!=", "<", "<=", ">", ">="):
            if all(isinstance(v, Const) or v in fields for v in (left, right)):
                # Includes equality on nonnumeric inputs such as rank maps.
                if left == right:
                    return op in ("==", "<=", ">=")
                if not isinstance(left, Const) or not isinstance(right, Const):
                    return None
            else:
                diff = _arithmetic("-", _condition_poly(left, fields),
                                   _condition_poly(right, fields))
                if not diff:
                    return op in ("==", "<=", ">=")
                if diff.keys() != {()}:
                    return None
                # The DSL compares the operands directly. Only the sign of
                # their symbolic difference matters, even if it exceeds 1024 bits.
                test = BinOp(op, Const(1 if diff[()] > 0 else -1), Const(0))
    # Fold a closed predicate with the DSL's exact arithmetic. A missing
    # input or a possibly failing predicate must never be silently erased.
    return eval_ast(SchemaAST(test), {})


def _unconditional(expr, fields):
    while isinstance(expr, IfElse):
        value = _condition(expr.condition, fields)
        if value is None and expr.yes != expr.no:
            raise SchemaError("Data-dependent branch")
        expr = expr.no if value is False else expr.yes
    return expr


def _rank_source(root):
    # Every inner sort permutes exactly the original bag. A valid rank is
    # bijective, so the outer (key, rank) order is unique at any tie size.
    ranks = (Field("rank_0", "rank"), Field("rank_1", "rank"))
    fields = (*ranks, Field("bag", "bag"))
    expr, source = _unconditional(root, fields), None
    while isinstance(expr, SortByKey):
        rank = _unconditional(expr.rank, fields)
        if rank not in ranks:
            raise SchemaError("Invalid rank source")
        if source is None:
            source = ranks.index(rank)
        expr = _unconditional(expr.records, fields)
    if source is None or expr != Field("bag", "bag"):
        raise SchemaError("Expected a ranked bag")
    return source


def _arithmetic(op, left, right):
    """Sparse rational polynomials keyed by sorted tuples of variable names."""
    if op == "/":
        if right.keys() != {()}:
            raise SchemaError("Expected a nonzero constant divisor")
        return {term: value / right[()] for term, value in left.items()}
    if op in ("+", "-"):
        sign = 1 if op == "+" else -1
        result = dict(left)
        for term, value in right.items():
            result[term] = result.get(term, 0) + sign * value
    elif op == "*":
        result = {}
        for a, x in left.items():
            for b, y in right.items():
                term = tuple(sorted(a + b))
                result[term] = result.get(term, 0) + x * y
    else:
        raise SchemaError("Expected a polynomial operator")
    return {term: value for term, value in result.items() if value}


def _polynomial(root, unit, units):
    """Interpret every eagerly evaluated operation, including factors of zero."""
    fields = (Field("amount"), Field("unit", "text")) if unit is not None else (
        Field("x"), Field("a"), StateField("prev_x"))
    intermediates = []

    def visit(node):
        expr = _unconditional(node, fields)
        match expr:
            case Const(n) if type(n) in (int, F):
                return {(): F(n)} if n else {}
            case Field(name, "number") | StateField(name, "number") if expr in fields:
                result = {(name,): F(1)}
            case LookupMap(key, entries) if unit is not None:
                key = _unconditional(key, fields)
                if (not isinstance(key, RequireValid) or set(key.allowed) != set(units)
                        or _unconditional(key.value, fields) != Field("unit", "text")):
                    raise SchemaError("Unprotected unit lookup")
                return visit(Const(dict(entries)[unit]))
            case ConvertScale(amount, scale):
                factor = visit(scale)
                if factor.keys() != {()} or factor[()] <= 0:
                    raise SchemaError("Expected a positive constant scale")
                result = _arithmetic("*", visit(amount), factor)
            case UnaryOp("-", arg):
                result = _arithmetic("-", {}, visit(arg))
            case UnaryOp("abs", arg):
                value = visit(arg)
                if value.keys() - {()}:
                    raise SchemaError("Non-polynomial absolute value")
                return visit(Const(abs(value.get((), 0))))
            case BinOp(op, left, right):
                result = _arithmetic(op, visit(left), visit(right))
            case _:
                raise SchemaError("Unsupported polynomial expression")
        if result.keys() - {()}:
            intermediates.append(result)
        else:
            # Preserve the interpreter's bound even on discarded constants.
            SchemaAST(Const(result.get((), 0)))
        return result

    return visit(root), intermediates


def normalize_ast(domain, ast, units) -> SchemaAST:
    """Derive a canonical program from its semantics without a target fixture."""
    if type(ast) is not SchemaAST:
        raise SchemaError("Expected a schema program")
    if domain == "D2":
        return make_program(domain, _rank_source(ast.root), units)
    if domain not in ("D1", "D3"):
        raise SchemaError("Unknown domain")
    if domain == "D1" and (len(units) != 2 or units[0] == units[1]):
        raise SchemaError("Expected two distinct units")
    inputs = tuple(units) if domain == "D1" else (None,)
    try:
        proofs = [_polynomial(ast.root, unit, units) for unit in inputs]
        if domain == "D1":
            scale = proofs[1][0].get(("amount",), F(0))
            if scale.denominator != 1:
                raise SchemaError("Non-integral scale")
            parameter = scale.numerator
        else:
            parameter = proofs[0][0].get(("x",), F(0))
        canonical = make_program(domain, parameter, units)
        for unit, (actual, steps) in zip(inputs, proofs):
            target, bounded = _polynomial(canonical.root, unit, units)
            if actual != target:
                raise SchemaError("Polynomial identity failed")
            # A cancelling term could overflow the frozen interpreter even
            # where the canonical program succeeds. Require every intermediate
            # to be bounded by construction, up to a change of sign.
            if any(p not in bounded and _arithmetic("-", {}, p) not in bounded for p in steps):
                raise SchemaError("Unproved arithmetic bound")
        return canonical
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        raise SchemaError("Cannot prove the program identity") from exc


def verified_program(fixture, ast, mode, previous) -> SchemaAST | None:
    """Replay the submitted program itself and require a global identity proof."""
    if type(ast) is not SchemaAST:
        return None
    if not verify_impossibility_witness(*fixture.witness, fixture.project, fixture.safe_decisions):
        return None
    checked = verify_conservative_generalization(
        fixture, ast, contradictions=fixture.external, previous=previous, mode=mode,
    )
    if not checked:
        return None
    domain = fixture.domain
    try:
        parameter, units = fixture.parameter, fixture.units
        if domain == "D2":
            first, second = fixture.witness
            selected = f"rank_{parameter}"
            clamped = {**second, selected: first[selected]}
            value = eval_ast(ast, clamped)
            if value not in fixture.safe_decisions(first) or value in fixture.safe_decisions(second):
                return None
        if not all(downstream(domain, parameter, units, ast, t) for t in (1, 2, 5, 6, 7)):
            return None
        normal = normalize_ast(domain, ast, units)
        return normal if program_parameter(domain, normal, units) == parameter else None
    except (ValueError, KeyError, TypeError, ArithmeticError):
        return None


def verify_lift(fixture, ast, mode="schema_lift", previous=None) -> bool:
    return verified_program(fixture, ast, mode, previous) is not None


def canonicalize_ast(domain, ast, scope_fixture) -> SchemaAST:
    """Erase syntactic degrees of freedom only after semantic admission."""
    if domain != scope_fixture.domain or not isinstance(ast, SchemaAST):
        raise SchemaError("Unverified scope program")
    if set(ast.old_fields) == set(scope_fixture.ast.old_fields):
        normal = verified_program(scope_fixture, ast, "schema_lift", None)
    else:
        normal = verified_program(scope_fixture, ast, "patch", scope_fixture.ast)
    if normal is None:
        raise SchemaError("Unverified scope program")
    return normal


def _sensor_only(varying, sensor):
    # A readout switch is already installed. The reset path bypasses it.
    x, a = Field("x"), Field("a")
    base = BinOp("+", BinOp("*", x, x), a)
    offset = IfElse(Field("sensor_on", "bool"), Const(varying[1].residual), Const(0))
    previous = SchemaAST(base, ("x", "a", "sensor_on"))
    patch = SchemaAST(BinOp("+", base, offset), previous.old_fields)
    claim = SchemaAST(patch.root, ("x", "a"))

    def case(n, u, on=True, p=0):
        return {**_lag_case(p, n, u), "sensor_on": on}

    def safe(h):
        trial = sensor.intervene(h["prev_state"]["prev_x"], h["x"], h["a"])
        return SafeInterval(trial.observed if h["sensor_on"] else sensor.x, 0)

    fixture = LiftFixture(
        "D3", claim, ((-1, 0), (0, 3)), lambda p: case(*p, on=False),
        lambda h: (h["x"], h["a"]), lambda p: p[0]**2 + p[1],
        (case(1, 0, p=0), case(1, 0, p=2)), safe, (case(-2, 3, False),),
        (case(4, 0, p=-2), case(-1, 2, p=5), case(1, -1, p=1)),
    )
    repaired = verify_conservative_generalization(fixture, patch, previous=previous, mode="patch")
    lift = verify_conservative_generalization(fixture, claim, mode="schema_lift")
    return bool(repaired) and not lift and not verify_impossibility_witness(
        *fixture.witness, fixture.project, fixture.safe_decisions,
    )


def d3_controls() -> dict[str, bool]:
    """Distinguish a patchable readout offset from an unidentified fixed lag."""
    bias = F(3, 8)
    sensor = NonlinearDynamics(F(0), bias)
    varying = tuple(sensor.intervene(p, 1, 0) for p in (0, 1, 2))
    mechanism = NonlinearDynamics(F(3, 4))
    fixed = tuple(mechanism.intervene(F(1, 2), 1, u) for u in (-1, 0, 1))
    equivalent = all(sensor.intervene(t.previous, t.x, t.action) == t for t in fixed)
    ambiguous = mechanism.intervene(1, 1, 0).observed != sensor.intervene(1, 1, 0).observed
    return {
        "sensor_only": diagnose(varying) == "sensor" and _sensor_only(varying, sensor),
        "rank_deficient": diagnose(fixed) == "unidentifiable" and equivalent and ambiguous,
    }
