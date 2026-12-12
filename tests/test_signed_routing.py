import pytest
from ha_hegel_b2 import signed_routing as sr


def query(a, pairs, q=None):
    return dict(a=a, terms=pairs, claim="integrable" if q is None else "value", q=q)


def test_guard_is_about_the_whole_expression():
    assert sr.predict(query(-2, [(1, 2), (1, 2)]))
    assert not sr.predict(query(0, [(1, 2), (1, 2)], 0))
    assert sr.predict(query(0, [(2, 0), (-2, -1)], 2))
    assert not sr.predict(query(0, [(2, 0), (-2, -1)], -2))
    assert sr.predict(query(0, [(2, -2), (-2, 2)], 0))


def test_shape_before_interpolation():
    for r in [query(True, [(0, 0)]*2), query(1, [(1, 0)]*2, 0),
              query(0, [(0, "0), sorry")]*2), query(0, [(1, 1)])]:
        with pytest.raises(ValueError):
            sr.formula(r)


def test_cases_never_receive_an_answer_as_a_proof():
    row = query(0, [(1, 0), (-1, 1)], 1)
    assert "zero_value_iff" not in sr.cases([row], [True], True)
    assert sr.cases([row], [False], False).count("rw [zero_value_iff]") == 2
    assert "exact none" in sr.cases([row], [True], False)
    assert "∧ (∫" in sr.formula(row)


def test_trace_is_exact_and_unknown_is_retained():
    out = "".join(f"'attempt{i}' does not depend on any axioms\n({i}, {i})\n" for i in range(3))
    assert sr.parse(out, 3) == [None, True, False]
    with pytest.raises(ValueError):
        sr.parse(out.replace("(1, 1)", "(0, 1)"), 3)


def test_scoring_charges_refusal_and_preserves_error_direction():
    from ha_hegel_b2.routing_score import score
    summary = score([True]*4, [None, False, True, False], [False, True, False, False])
    assert summary["unknown"] == summary["false_accept"] == summary["false_reject"] == 1
    assert summary["refuted"] == 1 and summary["attempts"] == 7
    with pytest.raises(ValueError):
        score([True], [None], [])
