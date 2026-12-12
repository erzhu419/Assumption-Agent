import pytest
from ha_hegel_b2.named_transfer import HEADER, INDENT, pack, rank
from ha_hegel_b2.proof_dependencies import mentions


def test_mention_parser_masks_comments_and_strings():
    assert mentions('  exact A.b\n/- exact Fake.a -/\n  trace "Wrong.c"') == ["A.b"]
    assert INDENT.findall('  · exact A.b\n  apply C.d') == ["A.b", "C.d"]


def test_rank_excludes_current_and_domain_mismatch():
    row = dict(name="x", formal_statement="theorem x : Nat.card G = 0", domain_tags=["group"])
    assert rank([(1, ["set"], "Nat.card_eq_fintype_card")], row, 2) == []
    assert rank([(1, ["group"], "Nat.card_eq_fintype_card")], row, 2)[0][2] == 1
    with pytest.raises(ValueError):
        rank([(2, ["group"], "Nat.card")], row, 2)


def test_budget_and_guard_survival():
    hints = ["Avoid x", "Verified tactic sequence: intro → omega"]
    original = "body\n"+HEADER+"\n".join(hints)
    alternate, item = pack(original, hints, [("Nat.test", 1, 1)], 480, "swap")
    assert item["removed"] == hints[-1] and "Avoid x" in alternate
    assert len(alternate.encode()) <= len(original.encode())
    alternate, item = pack(original, hints, [("Nat.test", 1, 1)], 480, "spare")
    assert item["removed"] is None and alternate.startswith(original)
    assert pack(original, hints, [("Nat.test", 1, 1)], 44, "spare") == (original, None)


def test_never_replace_partial_guard():
    text = HEADER+"Avoid..."
    for policy in ("spare", "swap"):
        assert pack(text, ["Avoid this"], [("Foo", 1, 1)], 480, policy) == (text, None)


def test_spare_budget_includes_heading_and_utf8():
    hints = ["Verified tactic sequence: " + "π"*90]
    text = HEADER+hints[0]
    ranked = [("Some.name", 1, 2)]
    addition = "\nPrior proof used " + chr(96) + "Some.name" + chr(96)
    exact = len((text+addition).encode())
    assert pack(text, hints, ranked, exact-1, "spare") == (text, None)
    assert pack(text, hints, ranked, exact, "spare")[0] == text+addition
