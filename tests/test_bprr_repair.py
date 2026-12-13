"""Offline repair regressions using the pinned public index and bwrap verifier."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from ha_hegel_b2 import lean_preflight, lean_verifier as lv
from ha_hegel_b2.bprr import repair

HEADER = """import Mathlib.Data.ZMod.Basic
import Mathlib.GroupTheory.OrderOfElement
import Mathlib.Topology.Order
open TopologicalSpace
open scoped BigOperators"""
BAD = "ZMod.natCast_eq_zero_iff"
GOOD = "ZMod.natCast_zmod_eq_zero_iff_dvd"
GROUP = "theorem near_miss {G : Type*} [Group G] [Fintype G] (u : G) :\n  "
DIV = GROUP + "orderOf u ∣ Fintype.card G := by sorry"
ZERO = GROUP + "(↑(Fintype.card G) : ZMod (orderOf u)) = 0 :=\n  by sorry -- slot"
CALL = "orderOf_dvd_card u"
BOUND = "orderOf_dvd_card (x := u)"


def verify(statement, body):
    result = lv.verify_proof(HEADER, statement, body, timeout=120)
    lean_preflight.ensure_verification(result)
    assert not result.proved and not result.timed_out
    # No dependence on clipped diagnostics, even in the ext case.
    result.raw_output = "… [clipped]"
    return result


def test_public_mathlib_metadata_and_cache():
    source = repair.INDEX_SOURCE.read_bytes()
    assert sha256(source).hexdigest() == repair._SOURCE_SHA256
    repair.prepare_index()
    hits = repair._index.cache_info().hits
    namespaces, binders = repair._index(source)
    assert repair._index.cache_info().hits == hits + 1
    assert binders["orderOf_dvd_card"] == "x"
    assert repair._rename(BAD, namespaces) == GOOD
    data = json.loads(repair.INDEX_CACHE.read_bytes())
    assert data["source_sha256"] == sha256(source).hexdigest()
    assert len(data["rows"]) > 200_000
    assert ["orderOf_dvd_card", "", "orderOf_dvd_card", "x"] in data["rows"]
    assert [GOOD, "ZMod", GOOD.split(".")[1], None] in data["rows"]
    assert not any(row[0].startswith("_private.") for row in data["rows"])


def test_public_index_rejects_changed_reader_and_replaced_rows(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="reader"):
        repair._scan(b"changed")
    source = repair.INDEX_SOURCE.read_bytes()
    cache = tmp_path / "replacement.json"
    cache.write_text('{"source_sha256":"' + repair._SOURCE_SHA256 + '","rows":[]}')
    monkeypatch.setattr(repair, "INDEX_CACHE", cache)

    def rebuild(trusted):
        assert trusted == source
        raise RuntimeError("regenerating corrupt catalogue")

    monkeypatch.setattr(repair, "_scan", rebuild)
    with pytest.raises(RuntimeError, match="regenerating"):
        repair._rows(source)


@pytest.mark.parametrize("statement,body,expected,operators", [
    ("theorem prime (n m : ℕ) (h : n ∣ m) : n * (m / n) = m := sorry",
     "exact Nat.div_cancel' h", "exact Nat.mul_div_cancel' h", ["rename"]),
    ("theorem z (a b : ℕ) (h : (a : ZMod b) = 0) : b ∣ a := sorry",
     f"rw [← {BAD}]\nexact h", f"rw [← {GOOD}]\nexact h", ["rename"]),
    (DIV, f"exact {CALL}", f"exact {BOUND}", ["bind"]),
    (ZERO, f"rw [{BAD}]\nexact {CALL}", f"rw [{GOOD}]\nexact {BOUND}", ["bind", "rename"]),
    ("theorem bprr_flip (a b : ℕ) (h : (a : ZMod b) = 0) : b ∣ a := by sorry",
     f"rw [{GOOD}]\nexact h", f"rw [← {GOOD}]\nexact h", ["flip"]),
    ("theorem bprr_flip (a b : ℕ) (h : b ∣ a) : True ∧ (a : ZMod b) = 0 := by sorry",
     f"rw [true_and, ← {GOOD}]\nexact h", f"rw [true_and, {GOOD}]\nexact h", ["flip"]),
    ("theorem ext_test {X : Type*} (A : Set (Set X)) : generateFrom A = generateFrom A := sorry",
     "ext s : 1\nchange GenerateOpen A s ↔ GenerateOpen A s\nrfl",
     "ext s\nchange GenerateOpen A s ↔ GenerateOpen A s\nrfl", ["ext"]),
])
def test_kernel_repairs(statement, body, expected, operators):
    result = verify(statement, body)
    original = deepcopy(result)
    success, fixed, checked, meta = repair.attempt_local_repair(HEADER, statement, body, result, timeout=120)
    assert success and fixed == expected and checked.proved and not checked.errors
    assert result == original
    assert meta["checks"] == len(meta["ledger"]) == 1
    assert meta["ledger"][0]["operators"] == operators
    assert meta["elapsed_sec"] == meta["ledger"][0]["elapsed_sec"] > 0


def test_failed_repair_does_not_pollute_original_or_exceed_cap():
    body = f"rw [{BAD}]\nhave h := {CALL}\nexact False.elim missing"
    result = verify(ZERO, body)
    original = deepcopy(result)
    success, fixed, checked, meta = repair.attempt_local_repair(
        HEADER, ZERO, body, result, max_checks=999, timeout=120)
    assert (success, fixed, checked) == (False, None, None)
    assert result == original
    assert meta["checks"] == len(meta["ledger"]) == 2
    assert meta["elapsed_sec"] == sum(entry["elapsed_sec"] for entry in meta["ledger"]) > 0
    assert len({entry["candidate_sha256"] for entry in meta["ledger"]}) == 2


def test_second_check_can_respond_to_a_new_rewrite_diagnostic():
    statement = "theorem two_edits (a b : ℕ) (h : (a : ZMod b) = 0) : b ∣ a := by sorry"
    body = f"rw [{BAD}]\nexact h"
    result = verify(statement, body)
    success, fixed, checked, meta = repair.attempt_local_repair(HEADER, statement, body, result, timeout=120)
    assert success and checked.proved and fixed == f"rw [← {GOOD}]\nexact h"
    assert meta["checks"] == 2
    assert [item["operators"] for item in meta["ledger"]] == [["rename"], ["flip"]]


def test_rename_only_exact_unmasked_tokens_everywhere():
    body = (f"have ha := {BAD} a b\n"
            f"rw [← {BAD}]\nsimp [{BAD}]\napply {BAD}\nexact {BAD}")
    protected = (f"\n-- {BAD}\n/- {BAD} /- {BAD} -/ -/\n"
                 f'let s := "{BAD}"\nexact «{BAD}»\n'
                 f"exact A.{BAD}\nexact {BAD}_x\nexact {BAD}'")
    error = lv._error(10, 2 + body.index(BAD), f"unknown identifier '{BAD}'")
    result = lv.LeanVerifyResult(False, False, [error, error], 0, "")
    assert list(repair._proposals(body + protected, 10, result)) == [
        (body.replace(BAD, GOOD) + protected, ["rename"])]
    assert not list(repair._proposals(body, 9, result))


def test_bind_only_the_diagnosed_call_and_preserve_comments():
    fn, arg = "orderOf_dvd_card", "(u ^ (2 /- ) -/ + 1))"
    body = f"have h := {fn} (x := u)\nexact {fn} {arg}"
    error = lv._error(11, 8, f"function expected at\n  {fn}\nterm has type\n  _")
    result = lv.LeanVerifyResult(False, False, [error], 0, "")
    assert list(repair._proposals(body, 10, result)) == [
        (body.replace(arg, f"(x := {arg})"), ["bind"])]


@pytest.mark.parametrize("choices,expected", [
    (["a_b_c_d_x_y", "a_b_c_d_z"], "N.a_b_c_d_z"),
    (["a_b_c_d_x", "a_b_c_d_y", "a_b_c"], None),
    (["a_b_c", "a_b"], "N.a_b_c"),
    (["a_b_c", "a_b_d"], None),
    (["a_b_x_d"], "N.a_b_x_d"),
    (["c_b_a", "a_c"], None),
])
def test_unique_word_policy(choices, expected):
    assert repair._rename("N.a_b_c_d", {"N": choices, "Other": ["a_b_c_d"]}) == expected


def test_no_checks_on_invalid_inputs_or_zero_budget():
    error = lv._error(7, 8, f"unknown identifier '{BAD}'")
    result = lv.LeanVerifyResult(False, False, [error], 0, "")
    for body, budget in [(f"exact {BAD}", 0), (f"exact {BAD}\nsorry", 2)]:
        assert repair.attempt_local_repair(HEADER, DIV, body, result, max_checks=budget) == (
            False, None, None, dict(checks=0, elapsed_sec=0.0, ledger=[]))
    for budget in (True, -1, 1.5, "2"):
        with pytest.raises(ValueError):
            repair.attempt_local_repair(HEADER, DIV, "exact h", result, max_checks=budget)
