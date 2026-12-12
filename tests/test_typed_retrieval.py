import pytest

from ha_hegel_b2.typed_retrieval import choose, plan


def test_result_head_precedes_overlap_and_domain_is_required():
    shapes = {"GoalFor4": dict(head="Exists", constants=["Eq", "Exists", "orderOf"]),
              "wrong": dict(head="Eq", constants=["Eq", "Exists", "orderOf"]),
              "weaker": dict(head="Exists", constants=["Exists"]),
              "right": dict(head="Exists", constants=["orderOf", "Exists"])}
    bank = [(1, ["algebra"], "right"), (2, ["algebra"], "weaker"), (3, ["algebra"], "wrong")]
    chosen = choose(bank, 4, ["algebra"], shapes)
    assert chosen["name"] == "right" and chosen["source"] == 1
    assert choose(bank, 4, ["analysis"], shapes) is None
    with pytest.raises(ValueError):
        choose(bank+[(4, ["algebra"], "right")], 4, ["analysis"], shapes)


def test_source_is_admitted_only_after_success():
    pilot = [({"id": str(i), "domain_tags": ["x"]},
              {"attempts": [{"verification": {"proved": i == 1}}]}) for i in (1, 2)]
    trace = [dict(target=i, turn=1, inserted=None) for i in (1, 2)]
    heads = {k: dict(head="Exists", constants=["Exists"]) for k in ("GoalFor1", "GoalFor2", "Old.x")}
    entries = plan(pilot, {"1": {"theorems": ["Old.x"]}}, trace, heads)
    assert entries[0]["typed"] is None and entries[1]["typed"]["source"] == 1
    assert entries[0]["choices"][3:] == [(True, "aesop")]*3
    assert entries[1]["choices"][-1] == (True, "apply Old.x <;> exact?")
