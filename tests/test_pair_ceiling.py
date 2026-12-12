from ha_hegel_b2 import pair_ceiling as pc
from ha_hegel_b2.refutation_replay import negated
from ha_hegel_b2.validation_transfer import closed


def test_closure_of_each_exact_target():
    rows, _ = pc.lexical()
    for i, tactic in pc.NEGATIVE.items():
        pc.validate_proof_body(tactic)
        row = rows[i-1]
        assert negated(row) == "¬ " + closed(row)
    assert "open scoped InnerProductSpace" in rows[6]["header"]


def test_only_three_conclusion_matches():
    _, items = pc.lexical()
    assert [x["index"] for x in items if x["goal"]] == [13, 17, 20]
    assert len({x["name"] for x in items if x["name"]}) == 5
    assert sum(x["tied"] > 1 for x in items) == 10
    assert sum(bool(x["binder"]) and not x["goal"] for x in items) == 9


def test_optimistic_bounds_without_changing_denominators():
    _, items = pc.lexical()
    result = pc.bounds(items, pc.NEGATIVE)
    assert result["all"]["total"] == 20 and result["all"]["max_positive"] == 14
    matched = result["matched"]
    assert matched["total"] == 12 and matched["max_positive"] == 8
    assert matched["refuted"] == [2, 8, 17, 20]
    assert matched["best_two_sided_p_given_losses"]["1"] == 18/256
