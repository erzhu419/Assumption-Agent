from ha_hegel_b2 import one_check as once


def test_direction_is_determined_by_missing_name():
    name = "X.foo_bar_eq_baz"
    assert once.direction("X.foo", name) is False
    assert once.direction("X.baz", name) is True
    assert once.direction("X.bar_baz", name) is None
    assert once.direction("X.quux", name) is None
    assert once.direction("Y.foo", "Y.foo_iff_bar") is None


def test_no_lookup_outside_namespace():
    assert once.proposal({"missing": "Y.bar"}, ["Z.foo_eq_bar"]) is None
    assert once.proposal({"missing": "Y.bar"}, ["Y.foo_eq_bar"]) == {
        "name": "Y.foo_eq_bar", "reverse": True}
    assert once.proposal({"missing": "Y.bar"}, ["Y.foo_eq_bar_eq_x"]) is None


def test_apply_at_recorded_error_only():
    _, cases = once.repair.archive()
    for case, _, body in cases:
        edit = once.proposal(case, ["Complex.normSq_eq_norm_sq", "Complex.ext"])
        assert edit["reverse"]
        after = once.repair.substitute(body, case, **edit)
        assert after.replace("← "+edit["name"], case["missing"]) == body
