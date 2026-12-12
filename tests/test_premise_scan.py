from ha_hegel_b2 import premise_scan as ps


def make(conclusion):
    return dict(name="trial", id="an_id", header="import Mathlib",
                formal_statement="theorem trial (h : ∀ p n : ℕ, p.Prime → p^n ≠ 0) : "
                + conclusion + ":= sorry")


def test_detector_cannot_read_the_conclusion():
    a, b = [ps.schedule(make(c), 2) for c in ("True", "log 2 = log 3")]
    assert a["programs"] == b["programs"]
    assert a["statement"] != b["statement"]
    assert all("log" not in s for s in a["programs"])
    assert "h 2 0" in a["programs"][-1]
    row = make("False")
    source = ps.screen_source(row["header"], ps.split_target(row)[0], a["programs"])
    assert "trial" not in source and "sorry" not in source


def test_short_budget_and_fallback():
    a = make("True")
    a["formal_statement"] = "theorem trial (a : ℝ) : a = a:= sorry"
    item = ps.schedule(a, 0)
    assert item["policies"]["native"] == item["policies"]["specialize"]
    assert all(len(m) == 4 for m in item["policies"].values())
    assert not ps.templates("(x y : ℕ)")


def test_no_input_is_replaced_when_unsupported():
    row = make("True")
    row["formal_statement"] = "def trial : Nat := sorry"
    assert "skip" in ps.schedule(row, 2)
    row["formal_statement"] = "theorem trial : False := sorry"
    assert ps.schedule(row, 3)["skip"] == "no explicit binders"


def test_screen_only_markers_are_not_proofs():
    item = ps.schedule(make("True"), 0)
    results = {i: dict(hits=[5], verified={}) for i in range(48)}
    results[17]["verified"]["5"] = {"premise": {}, "original": {}}
    totals = ps.summarize(results, [item]*49)
    assert totals["exposed"]["specialize"] == 1
    assert totals["exposed"]["native"] == totals["additional"]["specialize"] == 0
