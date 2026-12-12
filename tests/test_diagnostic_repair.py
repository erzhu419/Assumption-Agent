import pytest

from ha_hegel_b2 import diagnostic_repair as d


def test_diagnostic_sites():
    counts, cases = d.archive()
    assert counts["attempts"] == 141 and counts["failures"] == 99
    assert counts["qualified"] == 15 and counts["rewrite"] == 2
    assert [(c["arm"], c["target"], c["line"]) for c, _, _ in cases] == [
        ("flat", 14, 22), ("human", 14, 8)]
    for case, _, body in cases:
        candidate = "Complex.normSq_eq_norm_sq"
        alt = d.substitute(body, case, candidate, True)
        assert alt.replace("← "+candidate, case["missing"]) == body
        assert [i for i, (a, b) in enumerate(zip(body.splitlines(), alt.splitlines()), 1)
                if a != b] == [case["line"]]
        with pytest.raises(ValueError):
            d.substitute(body, case, "arbitrary text", False)


def test_withdrawal_no_future_or_other_domain():
    case = dict(missing="A.foo_bar", target=5)
    bank = [(3, ["a"], "A.bar_foo"), (4, ["b"], "A.foo_bar_alt"),
            (5, ["a"], "A.foo"), (6, ["a"], "A.bar")]
    proposals, src = d.proposals(case, ["a"], bank, ["A.foo", "B.bar_foo"])
    assert src == 3 and proposals == dict(history="A.bar_foo", withdrawal=None, mathlib="A.foo")


def test_conversion_direction():
    table = [("ok", "X.size", "Y.size"), ("other", "X.size", "G.foo")]
    assert d.bridge("has type X.size H = a but is expected to have type size H = a", table) == ["ok"]
    assert d.bridge("has type Y.size H = a but is expected to have type X.size H = a", table) == []
