from ha_hegel_b2 import validation_transfer as v


def row(key, body):
    return dict(name=key, id=key, header="import Mathlib",
                formal_statement=f"theorem {key} {body}:= sorry")


def test_excludes_old_id_and_whitespace_renamings():
    pilot = row("prior", "(a : ℕ) : a = a")
    duplicate = row("copy", "(a : ℕ) : a=a")
    kept = row("later", "(b : ℕ) : b = 0")
    assert v.eligible([duplicate, pilot, kept], [pilot]) == [kept]


def test_closed_target_retains_binders_and_all_guards():
    item = row("hidden", "{a : ℕ} (h : a > 0) : a ≥ 1")
    assert v.closed(item) == "(∀ {a : ℕ} (h : a > 0), a ≥ 1)"
    src = v.source(item, [(False, "push_neg")])
    assert "hidden" not in src and "¬ (∀ {a : ℕ} (h : a > 0), a ≥ 1)" in src
    assert "sorry" not in src
    assert v.closed(row("simple", ": True")) == "(True)"


def test_rewrites_and_shared_controls_match():
    selected, choices = v.programs("import Mathlib", "x : ℕ", "x^2 = x",
                                   {"pow_two": [3], "Complex.ofReal_re": [1]})
    assert selected == ["pow_two"]
    assert choices[4][1].endswith(choices[2][1])
    assert choices[5][1].endswith(choices[3][1])
    assert choices[-1][0] is False
    assert all(len(set(order)) == len(order) <= 4 for order in v.ARMS_IDX.values())


def test_unknown_never_turns_into_a_negative():
    _, choices = v.programs("", "", "True", {})
    result = {"attempts": list(range(8)), "verified": {"7": {}}}
    arms = v.outcomes({"choices": choices}, result)
    assert arms["transfer"] == dict(status="unknown", cost=4)
    assert arms["boundary"] == dict(status="negative", cost=4)
    assert arms["stop2"] == dict(status="unknown", cost=2)
    result["verified"]["0"] = {}
    assert all(a == dict(status="positive", cost=1)
               for a in v.outcomes({"choices": choices}, result).values())
