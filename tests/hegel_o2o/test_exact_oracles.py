"""The fourteen finite G0 checks, exercising the production implementations."""

from fractions import Fraction as F
from itertools import permutations, product

from hegel_o2o.domains import d1_contracts, d2_formal_specs, d3_dynamics
from hegel_o2o.kernel import compute_grounded_support, compute_impact_region
from hegel_o2o.reward_and_replay import A, B, common_plans, complement, demand, loo, optimum
from hegel_o2o.schema_lift import eval_ast


def test_ambiguity_can_be_harmless():
    possible = [{"reuse", "rebuild"}, {"patch", "rebuild"}]
    assert common_plans([0, 0], possible) == {0: {"rebuild"}}
    limited = [{"reuse"}, {"patch"}]
    assert not all(common_plans([0, 0], limited).values())
    assert all(common_plans([0, 1], limited).values())
    assert not all(common_plans([0, 1], [{"reuse"}, set()]).values())


def test_higher_order_conflict():
    plans = [{"a", "b"}, {"b", "c"}, {"a", "c"}]
    for i, j in permutations(range(3), 2):
        assert plans[i] & plans[j]
    assert common_plans([0, 0, 0], plans) == {0: set()}
    assert common_plans([0, 0, 1], plans) == {0: {"b"}, 1: {"a", "c"}}


def test_demand_formula_and_swaps():
    for m, n, j in product(range(1, 9), range(1, 9), range(21)):
        c = F(j, 4)
        value, choices = demand(m, n, c)
        assert value == F(m + n, 2) + max(0, F(max(m, n), 2) - c)
        assert ("stop" in choices) == (2 * c >= max(m, n))
        assert ("a" in choices) == (m >= max(n, 2 * c))
        assert ("b" in choices) == (n >= max(m, 2 * c))


def test_blind_swap_bound():
    for m, n, j in product(range(1, 9), range(1, 9), range(21)):
        c = F(j, 4)
        values = dict.fromkeys(("stop", "a", "b"), F())
        for left, right in ((m, n), (n, m)):
            values["stop"] += F(left + right, 4)
            values["a"] += (left + F(right, 2) - c) / 2
            values["b"] += (right + F(left, 2) - c) / 2
        bound = F(m + n, 2) + max(0, F(m + n, 4) - c)
        assert max(values.values()) == bound <= demand(m, n, c)[0]


def test_complements_defeat_one_step():
    assert complement(1) == (F(1, 2), ("stop",))
    assert complement(2) == (F(4, 5), ("a", "b"))
    assert complement(2, F(1, 4))[1] == ("a", "b", "stop")
    assert complement(2, F(26, 100))[1] == ("stop",)


def test_shrinkage_reverses_preference():
    tests = {"q": (A, F(1, 10)), "nuisance": (B, F(1, 100))}

    def solve(depth, bonus, worlds=range(4), menu=frozenset(tests)):
        # Uniform posterior on the surviving worlds, including the option to stop.
        correct = max(sum(A[i] == guess for i in worlds) for guess in (0, 1))
        scores = {"stop": F(correct, len(worlds))}
        for name in menu if depth else ():
            signal, price = tests[name]
            groups = {}
            for i in worlds:
                groups.setdefault(signal[i], []).append(i)
            future = sum(F(len(ids), len(worlds)) * solve(depth - 1, bonus, ids, menu - {name})[0]
                         for ids in groups.values())
            scores[name] = future - price + bonus * (len(groups) > 1)
        best = max(scores.values())
        return best, tuple(sorted(key for key, value in scores.items() if value == best))

    assert solve(2, 0) == optimum([(A, 1)], tests, 2) == (F(9, 10), ("q",))
    assert solve(1, F(2, 100)) == (F(92, 100), ("q",))
    assert solve(2, F(2, 100)) == (F(93, 100), ("nuisance", "q"))


def test_rare_shift():
    prior = (F(49, 100), F(49, 100), F(1, 100), F(1, 100))
    assert optimum([(A, 1)], {"q": (A, F(1, 10))}, 1, prior) == (F(98, 100), ("stop",))


def test_lack_of_information():
    assert optimum([(A, 1)], {"q": (B, F(1, 100))}, 1) == (F(1, 2), ("stop",))


def test_telescoping():
    scores = (F(), F(1), F(2, 3), F(-2))
    paths = [(5, 4, 0), (5, 100, -20, 0), (5, 0), (5, 2, 6, 1, 0)]
    shifted = [s + sum(b - a for a, b in zip(p, p[1:])) for s, p in zip(scores, paths)]
    assert loo(scores) == loo(shifted)
    assert sum(loo(scores)) == 0


def test_independent_and_circular_support():
    proofs = {"x": [("a", "b"), ("c",)], "y": [("x",)], "i": [("j",)], "j": [("i",)]}
    assert compute_grounded_support({"b", "c"}, proofs) == {"b", "c", "x", "y"}
    assert compute_grounded_support({"b"}, proofs) == {"b"}
    assert compute_grounded_support({"a", "b"}, proofs) == {"a", "b", "x", "y"}


def test_deleted_dependency():
    old = {("a", "x"), ("x", "y")}
    new = {("x", "y"), ("x", "z")}
    assert compute_impact_region({"a"}, old, new) == {"a", "x", "y", "z"}
    assert compute_impact_region({"a"}, set(), new) == {"a"}


def test_alias_d1():
    fixture = d1_contracts.schema_fixture()
    for n in range(1, 101):
        pair = [{"amount": n, "unit": unit} for unit in ("cent", "dollar")]
        assert tuple(map(fixture.project, pair)) == (n, n)
        assert tuple(eval_ast(fixture.ast, h) for h in pair) == (n, n * 100)


def test_alias_d2():
    fixture = d2_formal_specs.schema_fixture()
    bag = ((0, "a"), (0, "b"), (1, "c"))
    outputs = set()
    for sequence in permutations(bag):
        h = fixture.embed(sequence)
        assert fixture.project(h) == bag
        result = eval_ast(fixture.ast, h)
        assert result == tuple(sorted(sequence, key=lambda row: row[0]))
        outputs.add(result)
    assert len(outputs) == 2


def test_alias_d3():
    fixture = d3_dynamics.schema_fixture()
    d = F(1, 2)
    for x, a in product(range(-3, 4), range(-2, 3)):
        def lifted(previous):
            return eval_ast(fixture.ast, {"x": x, "a": a}, {"prev_x": previous})
        assert lifted(x) == x*x + a
        assert abs(lifted(x - d) - lifted(x + d)) == F(3, 4) > 2 * fixture.tau
