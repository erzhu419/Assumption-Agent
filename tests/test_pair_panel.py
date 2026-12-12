from ha_hegel_b2.pair_history import evaluate_hint, history, proposal
from ha_hegel_b2.pair_panel import panel


def test_no_replacement_no_overlap():
    rows, frozen = panel()
    assert len({r["id"] for r in rows}) == 20
    assert len(set(frozen["excluded"])) == 68
    assert not {r["id"] for r in rows}.intersection(frozen["excluded"])
    assert rows[6]["id"] == "exercise_6_7"


def test_full_history_dry_run():
    rows, _ = panel()
    tree, bank = history()
    opportunities = [proposal(tree, bank, row) for row in rows]
    assert sum(bool(rank) for _, rank in opportunities) == 12
    assert all(i <= 20 for _,rank in opportunities for _,_,i in rank)
    for ceiling, expected in [(480, 7), (270, 0)]:
        results = [evaluate_hint(h, r, ceiling) for h,r in opportunities]
        assert sum(bool(o["delivered"]) for o in results) == expected
        assert all(o["old_bytes"] <= o["new_bytes"] <= ceiling for o in results)
