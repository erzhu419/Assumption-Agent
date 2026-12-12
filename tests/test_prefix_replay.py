import pytest

from ha_hegel_b2.prefix_replay import describe, digest, freeze, scripts


def test_frozen_assignments_match_before_and_after_isolation():
    plan, programs = freeze()
    assert len(programs) == 34
    assert digest(plan["cases"]) == "52493d91ca237a2a3af12320d12da42ff0838cf31ce3b037d49a2da17f42c90d"
    assert sum(c["edits"] for c in plan["cases"]) == 5
    assert sum(c["insertions"] for c in plan["cases"]) == 5


def test_only_selected_parts_are_changed():
    old = "have a : True := trivial\nhave b : True := a"
    mid = "have c : True := a"
    suffix = "exact c"
    body = f"have a : True := by trivial\n{mid}\nhave b : True := a\n{suffix}"
    a, b, pos, edits, insert = describe(old, body)
    assert edits == [0] and insert == [1]
    cases = scripts(old, body, a, b, pos, insert)
    assert cases["observed"] == body
    assert cases["restore"] == body.replace("by trivial", "trivial")
    assert cases["rigid"] == old + "\n" + suffix
    assert cases["append"] == old + "\n" + mid + "\n" + suffix


def test_ambiguous_header_is_rejected():
    old = "have a : True := trivial"
    with pytest.raises(ValueError):
        describe(old, old + "\n" + old)
