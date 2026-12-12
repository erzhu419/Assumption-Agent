import pytest
from ha_hegel_b2 import real_guards as g


def make_rule(n, name="src"):
    return g.rule(dict(name=name, formal_statement=(
        f"def {name} {{R : Type*}} [Ring R] (hp : ∀ a : R, a^{n} = a) : CommRing R:= sorry")))


def test_orientation_and_multistep_transfer():
    two, three, seven = [make_rule(n) for n in (2, 3, 7)]
    assert g.transfer(three, two) == "src (power_transport (d := 1) hp 2)"
    assert g.transfer(two, three) is None
    assert g.transfer(seven, three) == "src (power_transport (d := 2) hp 3)"
    assert make_rule(1) is None


def test_different_variables_rejected():
    row = dict(name="a", formal_statement="def a {R : Type*} [Ring R] (h : ∀ x : R, x^3 = y) : CommRing R:= sorry")
    assert g.rule(row) is None


def test_original_guard_and_full_negation_frozen():
    rows = g.selected()
    complete, _ = g.join(rows)
    assert "theorem exact_negation : ¬ " + g.closed(rows[8]) in complete
    assert complete.count("#print axioms ") == 15
    assert "sorry" not in complete and "admit" not in complete
    rows[7] = {**rows[7], "formal_statement": rows[7]["formal_statement"].replace("p^n", "p^(n+1)")}
    with pytest.raises(ValueError):
        g.join(rows)
