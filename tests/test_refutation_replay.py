import pytest

from ha_hegel_b2.refutation_replay import check_axioms, negated, route


def test_full_target_preserves_implicit_and_instance_binders():
    row = dict(name="sample", formal_statement="theorem sample {R : Type} [Ring R] (x : R) : x = x:= sorry")
    assert negated(row) == "¬ (∀ {R : Type} [Ring R] (x : R), x = x)"
    with pytest.raises(ValueError):
        negated(dict(row, formal_statement=row["formal_statement"].replace("sorry", "by rfl")))


@pytest.mark.parametrize("axioms", ["propext, sorryAx", "Classical.choice, forged", "Lean.ofReduceBool"])
def test_disallow_untrusted_or_missing_certificate(axioms):
    with pytest.raises(ValueError):
        check_axioms(f"'cert' depends on axioms: [{axioms}]", ["cert"])
    with pytest.raises(ValueError):
        check_axioms("", ["cert"])


def test_text_cannot_close_and_label_collision_is_fatal():
    objection = dict(response="The theorem is false.", verification=dict(proved=False))
    proof = dict(response="simp", verification=dict(proved=True))
    assert route([objection, proof], False, 1) == ("proved", [])
    assert route([objection] * 4, False, 2) == ("open", [])
    assert route([objection] * 4, True, 2) == ("refuted", [objection] * 2)
    with pytest.raises(ValueError):
        route([objection, proof], True, 2)
