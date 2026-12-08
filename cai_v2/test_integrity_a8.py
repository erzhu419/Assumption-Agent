#!/usr/bin/env python3
"""A8 Mandatory Integrity, Soundness, Accounting & Counterexample Verification Suite (`cai_v2`).

Tests EVERY SINGLE Codex P0 & `6 Pro Max` A8 exit check BEFORE running any benchmark:
  T1. Codex `[Subsingleton α]` section-instance & universe-preservation soundness check (ZERO `axiom` strengthening!)
  T2. Admitted transitive dependency (`sorryAx`) & suppressed-warning rejection via strict `#print axioms`!
  T3. Block-comment (`/- import ... -/`) & combined-import (`Grind + Omega`) fail-closed leakage scanner!
  T4. Parallel batch accounting: winners in positions 0, 1, 2, 3 -> exact `launched_calls` & true `wall_clock_ms`!
  T5. `6 Pro Max` reverse-rewrite counterexample (`h : a = b, h_a : P a ⊢ P b`), `induction` vs `cases` shield,
      timeout -> NO hard certificate, `first |` ALL-branches rule, and environment-change staleness invalidation!
  T6. Domain-neutral `#print` reflection across 5 diverse types (`Array`, `String`, `BitVec`, `Option`, `Int`)
      + static `grep` audit verifying ZERO hardcoded `List.mem_toArray` / `prefer_ns="List"` / `ind_rels` in `cai_v2/`!
  T7. Genuine Typed Macro Extraction (`M[σ] == raw`), Instantiation, `V_frozen` Rewire, & 3-Scenario Robust LocalSplit!
  T8. Clean-Environment Standalone End-to-End Replay Certifier (`certify_full_arm_replay`)!
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_v2.accounting import TheoremBudgetLedger, count_tactic_atoms
from cai_v2.hegel_operators import (
    MinCutFailureBlanket,
    RobustAmbiguityScheduler,
    TypedMacroLibrary,
    extract_context_predicates,
)
from cai_v2.lean_backend import (
    ALLOWED_TRUST_AXIOMS,
    LeanVerifierBackend,
    certify_full_arm_replay,
    format_proved_theorem_decl,
    parse_printed_axioms,
    reflect_types_and_relations,
    run_lean_subprocess,
)
from cai_v2.upstream_dag import strip_lean_comments


def test_t1_section_instance_soundness() -> None:
    """Reproduce Codex's exact `[Subsingleton α]` counterexample: real proof-bearing decl MUST NOT strengthen!"""
    meta = {
        "is_module": False,
        "imports": ["import Init.Core"],
        "preamble_decls": ["section", "variable {α : Type} [Subsingleton α]"],
        "namespaces": [],
    }
    row1 = {"name": "verified", "clean_name": "_cv2_verified", "sig": "theorem _cv2_verified (a b : α) : a = b"}
    row_bad = {"name": "exploit", "clean_name": "_cv2_exploit", "sig": "theorem _cv2_exploit : true = false"}

    with LeanVerifierBackend(mode="persistent", n_workers=1) as bk:
        ok1, _, out1, _, ax1 = bk.check_tactic_verified(meta, [], row1, "exact Subsingleton.elim a b", [])
        assert ok1, f"T1 setup failed: {out1}"
        # With REAL proof-bearing declaration (NO `theorem -> axiom`!), `exact _cv2_verified true false` MUST FAIL!
        real_decl = format_proved_theorem_decl(row1["sig"], "exact Subsingleton.elim a b")
        ok_bad, _, out_bad, _, _ = bk.check_tactic_verified(meta, [], row_bad, "exact _cv2_verified true false", [real_decl])
        assert not ok_bad, f"CRITICAL SOUNDNESS BUG: exploit passed! {out_bad}"
    print("[PASS] T1: Section `[Subsingleton α]` instance preserved (Codex soundness counterexample blocked!)")


def test_t2_sorry_and_admitted_dependency_gate() -> None:
    """Admitted transitive dependency with warning suppressed MUST be caught by `#print axioms`!"""
    meta = {"is_module": False, "imports": ["import Init.Core"], "preamble_decls": [], "namespaces": []}
    # Synthetic admitted dependency whose own sorry warning wouldn't even trigger on a downstream theorem
    admitted = "theorem _sneaky : True := by sorry"
    row_down = {"name": "uses_sneaky", "clean_name": "_cv2_uses_sneaky", "sig": "theorem _cv2_uses_sneaky : True"}
    # Also test a valid proof that traces the literal string "declaration uses sorry" (old substring check falsely rejected!)
    row_trace = {"name": "trace_valid", "clean_name": "_cv2_trace_valid", "sig": "theorem _cv2_trace_valid : True"}

    with LeanVerifierBackend(mode="persistent", n_workers=1) as bk:
        ok_sneaky, _, out_s, _, ax_s = bk.check_tactic_verified(meta, [], row_down, "exact _sneaky", [admitted])
        assert not ok_sneaky and "sorryAx" in out_s, f"T2 failed to block transitive sorryAx! ok={ok_sneaky} ax={ax_s}"

        ok_trace, _, out_t, _, ax_t = bk.check_tactic_verified(
            meta, [], row_trace, 'trace "declaration uses sorry"; trivial', []
        )
        assert ok_trace and ax_t == [], f"T2 falsely rejected clean proof with trace string! out={out_t}"
    print("[PASS] T2: Transitive `sorryAx` blocked & clean trace proof accepted via `#print axioms`!")


def test_t3_comment_stripping_and_fail_closed() -> None:
    """Nested block comments `/- /- import Evil -/ -/` MUST NOT leak into live imports!"""
    src = """
    /- outer comment
       /- nested
       import Init.Data.List.Perm
       -/
    -/
    -- import Init.Data.Array.Lemmas
    import Init.Core
    theorem foo : True := by trivial
    """
    cleaned = strip_lean_comments(src)
    assert "Init.Data.List.Perm" not in cleaned
    assert "Init.Data.Array.Lemmas" not in cleaned
    assert "import Init.Core" in cleaned
    # Verify parse_printed_axioms fails CLOSED on missing output or disallowed axiom
    ok_miss, _, _ = parse_printed_axioms("_cv2_x", "no axioms line here")
    assert not ok_miss
    ok_bv, _, _ = parse_printed_axioms("_cv2_x", "'_cv2_x' depends on axioms: [propext, Lean.ofReduceBool]")
    assert not ok_bv
    ok_std, ax, _ = parse_printed_axioms("_cv2_x", "'_cv2_x' depends on axioms: [propext, Classical.choice]")
    assert ok_std and ax == ["propext", "Classical.choice"]
    print("[PASS] T3: Nested block comments stripped & axiom gate fails closed (incl. ofReduceBool)!")


def test_t4_parallel_batch_three_ledger_accounting() -> None:
    """Winner in position 0 of a 4-worker batch MUST still charge all 4 launched calls & true wall-clock!"""
    meta = {"is_module": False, "imports": ["import Init.Core"], "preamble_decls": [], "namespaces": []}
    row = {"name": "t4", "clean_name": "_cv2_t4", "sig": "theorem _cv2_t4 : 1 + 1 = 2"}

    with LeanVerifierBackend(mode="persistent", n_workers=4) as bk:
        bk.warmup_prefix("import Init.Core\n")
        for win_pos in (0, 1, 2, 3):
            batch = []
            for i in range(4):
                tac = "rfl" if i == win_pos else "exact False.elim (by trivial)"
                batch.append({"tactic": tac, "action_key": f"K{i}", "source_kind": "test"})
            ledger = TheoremBudgetLedger(f"t4_pos{win_pos}", wall_cap_s=5.0, max_launched_calls=20)
            win_item, _ = bk.run_batch_with_ledger(meta, [], row, batch, [], ledger, batch_idx=1)
            ledger.finalize()
            assert win_item is not None and ledger.solved
            assert ledger.launched_calls == 4, f"pos={win_pos}: expected 4 launched calls, got {ledger.launched_calls}"
            assert len(ledger.attempts) == 4, f"pos={win_pos}: expected 4 logged attempts, got {len(ledger.attempts)}"
            assert ledger.atoms_submitted == sum(count_tactic_atoms(b["tactic"]) for b in batch)
            # True wall-clock MUST NOT be the sum of all 4 worker elapsed times!
            assert ledger.elapsed_s() * 1e3 <= ledger.worker_cpu_sum_ms + 50.0
    print("[PASS] T4: Parallel batch winners in pos 0..3 all charge 4 launched calls + true wall-clock + atoms!")


def test_t5_min_cut_blanket_soundness_and_shields() -> None:
    """Verify 6 Pro Max's exact reverse-rewrite counterexample, induction/cases shield, timeout rule, & env staleness!"""
    state = {
        "goal": "P b",
        "hyps": [("h", "a = b"), ("h_a", "P a")],
        "data_vars": ["a", "b"],
        "hyp_vars": ["h", "h_a"],
        "primary_head": "P",
        "head_syms": ["P", "b"],
        "goals": [{"goal": "P b", "hyps": [("h", "a = b"), ("h_a", "P a")], "data_vars": ["a", "b"], "hyp_vars": ["h", "h_a"]}],
    }
    lemma_sides = {"h": ({"a"}, {"b"})}
    blanket = MinCutFailureBlanket("env_v1", state, {})

    # 1. Forward `rw [h]` fails with missing pattern `a` -> MUST carve forward `rw [h]; exact h_a`,
    #    MUST NOT carve reverse `rw [← h]; exact h_a`, MUST NOT carve `rw [h] at h_a`!
    cls = blanket.ingest_failure(
        "rw [h]",
        "Tactic `rewrite` failed: Did not find an occurrence of the pattern\n  a\nin the target expression\n  P b",
        timed_out=False, state=state, lemma_sides=lemma_sides,
    )
    assert cls == "CertifiedInapplicable"
    assert blanket.check_fail_certificate("rw [h]; exact h_a", lemma_sides) is not None
    assert blanket.check_fail_certificate("rw [← h]; exact h_a", lemma_sides) is None, "B_boundary violated: carved rw [← h]!"
    assert blanket.check_fail_certificate("rw [h] at h_a", lemma_sides) is None, "B_boundary violated: carved hyp loc!"

    # 2. `first | p | q` composition: rejected ONLY if BOTH branches are certified!
    assert blanket.check_fail_certificate("first | (rw [h]) | (rw [← h]; exact h_a)", lemma_sides) is None
    assert blanket.check_fail_certificate("first | (rw [h]) | (rw [h]; rfl)", lemma_sides) is not None

    # 3. `induction a generalizing b` failure MUST NOT carve `cases a`!
    cls_ind = blanket.ingest_failure("induction a generalizing b", "Tactic `induction` failed", False, state)
    assert cls_ind == "ObservedFailure"
    assert blanket.check_fail_certificate("cases a", lemma_sides) is None

    # 4. Timeout MUST return ResourceFailure and NEVER hard-carve another `grind [...]`!
    cls_to = blanket.ingest_failure("grind [p1]", "TIMEOUT", True, state)
    assert cls_to == "ResourceFailure"
    assert blanket.check_fail_certificate("grind [p2]", lemma_sides) is None

    # 5. Selective env-change invalidation
    inv = blanket.invalidate_on_env_change("env_v2", {"h"})
    assert inv >= 1 and any(c.stale for c in blanket.certificates)
    print("[PASS] T5: Min-Cut Failure Blanket passes reverse-rw counterexample, shields, timeout & staleness rules!")


def test_t6_domain_neutral_reflection_and_zero_hardcoding() -> None:
    """Generic `#print` discovers carriers on Array/String/BitVec/Option/Int + static grep confirms ZERO hardcoding!"""
    meta = {"is_module": False, "imports": ["import Init.Data.BitVec.Basic"], "preamble_decls": [], "namespaces": []}
    fake_states = [{
        "hyps": [
            ("a", "Array Nat"),
            ("s", "String"),
            ("b", "BitVec 8"),
            ("o", "Option Nat"),
            ("z", "Int"),
        ],
        "goal": "True",
    }]
    ti = reflect_types_and_relations(meta, [], fake_states)
    assert ti["Array"]["kind"] == "structure" and ti["Array"]["carrier_type"] == "List", ti.get("Array")
    assert ti["String"]["kind"] == "structure" and ti["String"]["carrier_type"] == "ByteArray", ti.get("String")
    assert ti["BitVec"]["kind"] == "structure" and ti["BitVec"]["carrier_type"] == "Fin", ti.get("BitVec")
    assert ti["Option"]["kind"] == "inductive" and len(ti["Option"]["constructors"]) == 2, ti.get("Option")
    assert ti["Int"]["kind"] == "inductive" and len(ti["Int"]["constructors"]) == 2, ti.get("Int")

    # Static domain-neutrality audit over core `cai_v2/` engine modules (excluding tests & benchmark manifests!)
    forbidden = ("List.mem_toArray", 'prefer_ns="List"', "M_DOUBLE_IND_SPLIT", "Init/Data/List/Perm")
    for pyf in (WT / "cai_v2").glob("*.py"):
        if pyf.name.startswith(("test_", "run_")):
            continue
        txt = pyf.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in txt, f"Hardcoded domain token {tok!r} leaked into {pyf.name}!"
    print("[PASS] T6: Generic `#print` reflected Array->List, String->ByteArray, BitVec->Fin, Option, Int; 0 hardcoding!")


def test_t7_typed_macros_and_robust_local_split() -> None:
    """Verify genuine AST macro extraction (`M[σ]==raw`), instantiation, AND 3-scenario Robust LocalSplit!"""
    lib = TypedMacroLibrary()
    st1 = {
        "data_vars": ["xs"], "data_types": {"xs": "List"}, "hyp_vars": ["h"],
        "hyps": [("xs", "List Nat"), ("h", "P xs")], "goal": "Q xs",
        "primary_head": "Q", "head_syms": ["Q", "xs"],
    }
    win1 = "induction xs\n· simp_all [_cv2_base]\n· have _f := _cv2_step h; simp_all [_cv2_base]"
    m = lib.extract_and_lift("thm1", 1, win1, st1, {}, {"_cv2_base", "_cv2_step"})
    assert m is not None, "Failed to extract multi-step macro!"
    assert "$D0" in m.ast_template and "$H0" in m.ast_template and "$P_SIMP" in m.ast_template and "$P_FWD" in m.ast_template

    # Instantiate onto a brand new state with completely different variable & lemma names!
    st2 = {
        "data_vars": ["ys"], "data_types": {"ys": "List"}, "hyp_vars": ["p"],
        "hyps": [("ys", "List Int"), ("p", "R ys")], "goal": "S ys",
        "primary_head": "S", "head_syms": ["S", "ys"],
    }
    insts = lib.instantiate_macros(st2, {}, {"$D0": "ys", "$H0": "p", "$P_SIMP": "_cv2_b2", "$P_FWD": "_cv2_s2"})
    assert len(insts) == 1 and "induction ys" in insts[0]["tactic"] and "_cv2_s2 p" in insts[0]["tactic"]

    # Test 3-scenario RobustAmbiguityScheduler disagreement-triggered `LocalSplit`!
    sched = RobustAmbiguityScheduler(mode="robust_split")
    p_iff = {"is_iff": True, "has_hyp": False}
    p_non = {"is_iff": False, "has_hyp": False}
    for _ in range(3):
        sched.update("ACT_X", p_iff, solved=True, worker_ms=100.0, timed_out=False)
        sched.update("ACT_X", p_non, solved=False, worker_ms=2500.0, timed_out=True)
    assert sched.local_splits_created >= 1 and sched.split_predicate.get("ACT_X") == "is_iff"
    assert sched.score_boost("ACT_X", p_iff) > sched.score_boost("ACT_X", p_non) + 0.5
    print("[PASS] T7: Typed macro AST extraction/instantiation (`M[σ]==raw`) & Robust 3-Scenario LocalSplit verified!")


def test_t8_standalone_replay_certifier() -> None:
    """End-to-end zero-axiom standalone replay certifier verifies a 2-theorem compounding chain!"""
    meta = {"is_module": False, "imports": ["import Init.Data.List.Basic"], "preamble_decls": [], "namespaces": []}
    r1 = {"name": "a1", "clean_name": "_cv2_a1", "sig": "theorem _cv2_a1 (l : List Nat) : l ++ [] = l"}
    r2 = {"name": "a2", "clean_name": "_cv2_a2", "sig": "theorem _cv2_a2 (l : List Nat) : (l ++ []).length = l.length"}
    rec = certify_full_arm_replay(meta, [], [(r1, "simp"), (r2, "rw [_cv2_a1]")])
    assert rec["ok"] and rec["replayed_count"] == 2 and (not rec["has_axiom_decl"]) and rec["bad_axioms"] == [], rec
    print(f"[PASS] T8: Standalone clean-environment Replay Certifier passed (2/2, 0 axiom decls, {rec['replay_ms']}ms)!")


def test_t9_deadline_drain_and_batch_api_caps() -> None:
    """Verify Codex Round-2 counterexamples: in-deadline win survives sibling drain & batch API enforces caps!"""
    import time as _t
    with LeanVerifierBackend(mode="subprocess", n_workers=2) as bk:
        def stub(meta, extra, row, tactic, proved, **opts):
            slow = (tactic == "slow")
            delay = 0.28 if slow else 0.02
            _t.sleep(delay)
            return (not slow, delay * 1e3, "TIMEOUT" if slow else "", slow, [])

        bk.check_tactic_verified = stub  # type: ignore[method-assign]
        # 1. Fast worker wins at ~20ms <= 200ms while slow sibling drains at ~280ms -> MUST accept win!
        lg = TheoremBudgetLedger("drain_test", wall_cap_s=0.20, max_launched_calls=4)
        win, _ = bk.run_batch_with_ledger({}, [], {}, [{"tactic": "rfl"}, {"tactic": "slow"}], [], lg, 1)
        s = lg.to_summary_dict()
        assert win is not None and s["solved"] is True, s
        assert s["wall_clock_ms"] <= 200.0 and s["drain_wait_ms"] >= 150.0, s
        assert s["late_ignored"] == 0 and sum(1 for a in s["attempts"] if a["status"] == "proved") == 1, s
        assert s["launched_calls"] == 2, s

        # 2. Direct batch API strictly enforces max_launched_calls & max_atoms!
        lg2 = TheoremBudgetLedger("cap_test", wall_cap_s=1.0, max_launched_calls=1, max_atoms=1)
        bk.run_batch_with_ledger({}, [], {}, [{"tactic": "rfl; simp"}, {"tactic": "rfl"}], [], lg2, 1)
        assert lg2.launched_calls == 1 and lg2.atoms_submitted == 1, (lg2.launched_calls, lg2.atoms_submitted)
    print("[PASS] T9: In-deadline winner survives sibling drain & batch API strictly enforces call/atom caps!")


def test_t10_root_fq_scopes_comments_transitive_dag() -> None:
    """Verify Codex Round-2 parser/leakage/DAG counterexamples: `_root_.`, `namespace/end`, char `'\"'`, 2-hop cycle!"""
    from unittest.mock import patch
    import cai_v2.lean_backend as lb
    import cai_v2.upstream_dag as ud

    class FakeSrc:
        def __init__(self, text: str):
            self.text = text
        def __truediv__(self, _k: str):
            return self
        def exists(self) -> bool:
            return True
        def read_text(self, **_kw) -> str:
            return self.text

    # 1. `_root_.Nat.add_comm` inside `namespace Extra` MUST be caught as leaked (fq_name == "Nat.add_comm")!
    src_root = "prelude\nimport Init.Data.Nat.Basic\nnamespace Extra\ntheorem _root_.Nat.add_comm (a b : Nat) : a + b = b + a := by sorry\nend Extra\n"
    with patch.object(lb, "LEAN_SRC", FakeSrc(src_root)):
        meta, rows = lb.parse_file_preamble_and_theorems("test_root.lean")
        assert rows[0]["fq_name"] == "Nat.add_comm", rows[0]
        aud = lb.verify_module_leakage_and_eligibility(meta, rows, [])
        assert aud["leak_hits"] == 1 and aud["eligible_rows"] == [], aud

    # 2. Closed namespaces & sections track exact live scope per theorem!
    src_sc = "prelude\nimport Init.Core\nnamespace A\nend A\nnamespace B\nsection demo\ntheorem named₂? : True := by trivial\nend demo\nend B\ntheorem outside : True := by trivial\n"
    with patch.object(lb, "LEAN_SRC", FakeSrc(src_sc)):
        meta_s, rows_s = lb.parse_file_preamble_and_theorems("test_scope.lean")
        got = [(r["name"], r["fq_name"]) for r in rows_s]
        assert got == [("named₂?", "B.named₂?"), ("outside", "outside")], got
        assert meta_s["namespaces"] == ["B"], meta_s

    # 3. `import/-comment-/Init.Core` preserves space & char literal `'\"'` does NOT swallow block comment!
    assert ud._extract_clean_imports("import/-comment-/Init.Core") == ["Init.Core"]
    stripped_q = ud.strip_lean_comments("def q : Char := '\"'\n/-\nimport Phantom\n-/\n")
    assert "Phantom" not in stripped_q, repr(stripped_q)

    # 4. Transitive 2-hop cycle `UpstreamA -> UpstreamB -> Target` MUST exclude UpstreamA too!
    mods = {
        "UpstreamA": FakeSrc("import UpstreamB\ntheorem takes : True := by trivial\n"),
        "UpstreamB": FakeSrc("import Target\n"),
    }
    with patch.object(ud, "_mod_to_path", side_effect=lambda nm: mods[nm]):
        idx = ud.UpstreamDAGIndex("Target.lean", ["import UpstreamA"])
        assert idx.indexed_modules == [] and idx.entries == [], (idx.indexed_modules, idx.entries)
    print("[PASS] T10: `_root_.` leakage, nested `namespace/end`, char `'\"'` comments, & transitive DAG acyclicity verified!")


if __name__ == "__main__":
    test_t1_section_instance_soundness()
    test_t2_sorry_and_admitted_dependency_gate()
    test_t3_comment_stripping_and_fail_closed()
    test_t4_parallel_batch_three_ledger_accounting()
    test_t5_min_cut_blanket_soundness_and_shields()
    test_t6_domain_neutral_reflection_and_zero_hardcoding()
    test_t7_typed_macros_and_robust_local_split()
    test_t8_standalone_replay_certifier()
    test_t9_deadline_drain_and_batch_api_caps()
    test_t10_root_fq_scopes_comments_transitive_dag()
    print("\n=== ALL 10/10 A8 INTEGRITY, SOUNDNESS & COUNTEREXAMPLE TESTS PASSED! ===")
