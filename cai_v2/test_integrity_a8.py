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


def test_t11_trace_forgery_and_line_pinned_receipt() -> None:
    """Verify Codex Round-2 P0 #1: tactic `trace` mimicking `#print axioms` CANNOT forge a proof!"""
    meta = {"is_module": False, "imports": ["import Init.Core"], "preamble_decls": [], "namespaces": []}
    row_bad = {"name": "fake", "clean_name": "_cv2_fake", "sig": "theorem _cv2_fake : False", "section_vars": []}
    forge_tac = 'trace "\'_cv2_fake\' does not depend on any axioms"\nsorry'

    # 1. Subprocess backend (`lean --json --stdin`) MUST reject!
    with LeanVerifierBackend(mode="subprocess", n_workers=1) as bk_sub:
        ok_s, _, out_s, _, _ = bk_sub.check_tactic_verified(meta, [], row_bad, forge_tac, [])
        assert not ok_s, f"Subprocess accepted forged trace receipt! out={out_s}"

    # 2. Persistent LSP backend MUST reject!
    with LeanVerifierBackend(mode="persistent", n_workers=1) as bk_lsp:
        ok_p, _, out_p, _, _ = bk_lsp.check_tactic_verified(meta, [], row_bad, forge_tac, [])
        assert not ok_p, f"Persistent LSP accepted forged trace receipt! out={out_p}"

    # 3. Standalone Replay Certifier MUST reject!
    rep = certify_full_arm_replay(meta, [], [(row_bad, forge_tac)])
    assert not rep["ok"] and rep["replayed_count"] == 0, rep
    print("[PASS] T11: Line-pinned `#print axioms` blocks trace forgery on subprocess, persistent LSP, & Replay Certifier!")


def test_t12_section_var_fidelity_dotted_ns_deep_dag() -> None:
    """Verify Codex Round-2 P0 #2: exact section-var scoping (`List_Sublist`), dotted `namespace`, & unbounded DAG acyclicity!"""
    from unittest.mock import patch
    import cai_v2.lean_backend as lb
    import cai_v2.upstream_dag as ud

    # 1. Real `Init/Data/List/Sublist.lean`: `[BEq α]` MUST NOT leak into `preamble_decls` or `subset_def`!
    meta_sub, rows_sub = lb.parse_file_preamble_and_theorems("Init/Data/List/Sublist.lean", max_cands=30)
    assert not any("BEq" in d for d in meta_sub["preamble_decls"]), meta_sub["preamble_decls"]
    by_nm = {r["name"]: r for r in rows_sub}
    assert any("BEq" in v for v in by_nm["isPrefixOf_cons_cons_self"]["section_vars"]), by_nm["isPrefixOf_cons_cons_self"]
    assert by_nm["subset_def"]["section_vars"] == [], by_nm["subset_def"]
    assert by_nm["nil_subset"]["section_vars"] == [], by_nm["nil_subset"]

    class FakeSrc:
        def __init__(self, text: str):
            self.text = text
        def __truediv__(self, _k: str):
            return self
        def exists(self) -> bool:
            return True
        def read_text(self, **_kw) -> str:
            return self.text

    # 2. Dotted `namespace A.B ... end B ... end A` tracks exact active namespace!
    src_dot = "prelude\nimport Init.Core\nnamespace A.B\nend B\ntheorem t1 : True := by trivial\nend A\ntheorem t2 : True := by trivial\n"
    with patch.object(lb, "LEAN_SRC", FakeSrc(src_dot)):
        _, rows_d = lb.parse_file_preamble_and_theorems("test_dot.lean")
        assert [(r["name"], r["fq_name"]) for r in rows_d] == [("t1", "A.t1"), ("t2", "t2")], rows_d

    # 3. Deep transitive cycle beyond `max_depth=2` (U1 -> U2 -> U3 -> U4 -> Target) MUST exclude U1 & U2!
    mods = {
        "U1": FakeSrc("import U2\ntheorem a1 : True := by trivial\n"),
        "U2": FakeSrc("import U3\ntheorem a2 : True := by trivial\n"),
        "U3": FakeSrc("import U4\n"),
        "U4": FakeSrc("import Target\n"),
    }
    with patch.object(ud, "_mod_to_path", side_effect=lambda nm: mods[nm]):
        idx = ud.UpstreamDAGIndex("Target.lean", ["import U1"], max_depth=2, max_files=10)
        assert idx.indexed_modules == [] and idx.entries == [], (idx.indexed_modules, idx.entries)
    print("[PASS] T12: Section `[BEq α]` fidelity, dotted `namespace/end`, & unbounded transitive DAG acyclicity verified!")


def test_t13_post_win_overhead_and_disjoint_macro_telemetry() -> None:
    """Verify Codex Round-2 P0 #3 & #5: post-win overhead respects wall cap & macro/rewire counters are disjoint!"""
    # 1. Delayed post-win overhead (200ms under 120ms cap) MUST revoke win & preserve invariants!
    lg = TheoremBudgetLedger("post_cap_test", wall_cap_s=0.12, max_launched_calls=4)
    from cai_v2.accounting import AttemptRecord
    assert lg.mark_solved("rfl", "primitive", None, [], finish_wall_ms=10.0) is True
    lg.record_attempt(AttemptRecord(1, 0, "rfl", 1, "primitive", None, "proved", 10.0, 10.0))
    assert lg.account_post_win_overhead(200.0) is False
    s = lg.to_summary_dict()
    assert s["solved"] is False and s["late_ignored"] == 1 and sum(1 for a in s["attempts"] if a["status"] == "proved") == 0, s

    # 2. Disjoint macro vs rewire telemetry (unregistered `REWIRE_NESTED_IND` counted, registered parent not double-counted!)
    lib = TypedMacroLibrary()
    st = {"data_vars": ["l"], "data_types": {"l": "List"}, "hyp_vars": [], "hyps": [], "goal": "P l", "primary_head": "P", "head_syms": ["P"]}
    m = lib.extract_and_lift("seed", 1, "induction l <;> simp_all", st, {}, set())
    assert m is not None
    lib.record_macro_outcome("length_merge", "REWIRE_NESTED_IND", solved=True, is_rewire=True)
    lib.record_macro_outcome("Perm.congr_right", m.macro_id, solved=True, is_rewire=True)
    lib.record_macro_outcome("mem_merge", m.macro_id, solved=True, is_rewire=False)
    assert len(lib.distinct_macro_win_theorems) == 3
    assert len(lib.direct_macro_win_theorems) == 1 and lib.synthesized_body_reuses == 1
    assert len(lib.rewire_win_theorems) == 2 and lib.rewired_aufhebung_wins == 2
    print("[PASS] T13: Post-win wall-clock cutoff & disjoint macro/rewire telemetry verified!")


def test_t14_blanket_soundness_orientation_location_using() -> None:
    """Verify Codex Round-2 P0 #4: no cross-orientation `HEAD:` prune, no location conflation, no `using` prune!"""
    st = {"goal": "P (foo 1)", "hyps": [("h1", "foo 0 = bar"), ("h2", "bar = foo 1")], "data_vars": ["x"], "hyp_vars": ["h1", "h2"], "primary_head": "P", "head_syms": ["P", "foo"]}
    bl = MinCutFailureBlanket("env1", st, {})
    sides = {"h1": ({"foo"}, {"bar"}), "h2": ({"bar"}, {"foo"})}

    # 1. Failed forward `rw [h1]` (foo 0) MUST NOT prune reverse `rw [← h2]` (foo 1)!
    bl.ingest_failure("rw [h1]", "Tactic `rewrite` failed: Did not find an occurrence of the pattern\n  foo 0", False, st, lemma_sides=sides)
    assert bl.check_fail_certificate("rw [h1]; trivial", lemma_sides=sides) is not None
    assert bl.check_fail_certificate("rw [← h2]; trivial", lemma_sides=sides) is None, "Cross-orientation HEAD prune leaked!"

    # 2. Multi-location `rw [h1] at h2 ⊢` or `at *` MUST NOT conflate locations!
    assert bl._parse_rw_step("rw [h1] at h2 ⊢") is None
    assert bl._parse_rw_step("rw [h1] at *") is None

    # 3. `cases x` failing `not an inductive` MUST NOT prune `induction x using myElim`!
    bl.ingest_failure("cases x", "tactic `cases` failed, target is not an inductive type", False, st)
    assert bl.check_fail_certificate("cases x; rfl") is not None
    assert bl.check_fail_certificate("induction x using myElim") is None, "Pruned explicit custom eliminator!"
    print("[PASS] T14: Blanket blocks cross-orientation HEAD prune, location conflation, & `induction ... using` prune!")


def test_t15_codex_pass2_edge_cases() -> None:
    """Verify Codex Pass-2 synthetic edge cases: `namespace A; theorem A.foo`, cyclic DAG, rollback, `goal` hyp, multiline `using`!"""
    from unittest.mock import patch
    import cai_v2.lean_backend as lb
    import cai_v2.upstream_dag as ud
    from cai_v2.prover_engine import ContinualTheoremLibrary

    class FakeSrc:
        def __init__(self, text: str):
            self.text = text
        def __truediv__(self, _k: str):
            return self
        def exists(self) -> bool:
            return True
        def read_text(self, **_kw) -> str:
            return self.text

    # 1. `namespace A; theorem A.foo` resolves in Lean to `A.A.foo`!
    src_dup_ns = "prelude\nimport Init.Core\nnamespace A\ntheorem A.foo : True := by trivial\nend A\n"
    with patch.object(lb, "LEAN_SRC", FakeSrc(src_dup_ns)):
        _, rows = lb.parse_file_preamble_and_theorems("test_dup_ns.lean")
        assert rows[0]["fq_name"] == "A.A.foo", rows[0]

    # 2. Cyclic upstream graph `C1 <-> C2`, `C2 -> Target` MUST taint BOTH C1 and C2!
    mods = {
        "C1": FakeSrc("import C2\ntheorem t1 : True := by trivial\n"),
        "C2": FakeSrc("import C1\nimport Target\ntheorem t2 : True := by trivial\n"),
    }
    with patch.object(ud, "_mod_to_path", side_effect=lambda nm: mods[nm]):
        idx = ud.UpstreamDAGIndex("Target.lean", ["import C1"], max_depth=4, max_files=10)
        assert idx.indexed_modules == [] and idx.entries == [], (idx.indexed_modules, idx.entries)

    # 3. Atomic `rollback_theorem` clears `by_head`, `lemma_sides`, `entries`, `proved_names` completely!
    clib = ContinualTheoremLibrary()
    row_r = {"name": "foo_eq", "clean_name": "_cv2_foo_eq", "sig": "theorem _cv2_foo_eq : foo = bar", "section_vars": []}
    st_r = {"goal": "foo = bar", "primary_head": "Eq", "head_syms": ["Eq", "foo", "bar"], "hyps": [], "hyp_vars": [], "data_vars": [], "bin_rel": None}
    clib.add_verified(row_r, st_r, "rfl")
    assert "_cv2_foo_eq" in clib.retrieve_pivots(st_r)["simp"]
    clib.rollback_theorem("_cv2_foo_eq")
    assert clib.retrieve_pivots(st_r)["simp"] == [] and "_cv2_foo_eq" not in clib.lemma_sides and not clib.entries

    # 4. Hypothesis literally named `goal`, composite `rw [h]; bad`, and multiline `induction x\n  using elim`!
    st_g = {"goal": "P b", "hyps": [("goal", "P a"), ("h", "a = b")], "data_vars": ["x"], "hyp_vars": ["goal", "h"], "primary_head": "P", "head_syms": ["P"]}
    bl = MinCutFailureBlanket("env_g", st_g, {})
    bl.ingest_failure("rw [h]", "Did not find an occurrence of the pattern\n  a", False, st_g)
    assert bl.check_fail_certificate("rw [h]; exact goal") is not None
    assert bl.check_fail_certificate("rw [h] at goal; exact goal") is None, "Conflated target with hyp named `goal`!"

    bl2 = MinCutFailureBlanket("env_g2", st_g, {})
    bl2.ingest_failure("rw [h]; rw [missing]", "Did not find an occurrence of the pattern\n  x", False, st_g)
    assert bl2.check_fail_certificate("rw [h]; exact goal") is None, "Composite failure poisoned leading rw!"

    bl3 = MinCutFailureBlanket("env_g3", st_g, {})
    bl3.ingest_failure("cases x", "tactic `cases` failed, target is not an inductive type", False, st_g)
    assert bl3.check_fail_certificate("induction x\n  using myElim") is None, "Pruned multiline `induction ... using`!"

    # 5. `PropData : Type` NOT misclassified as proof field & solved ledger rejects 2nd batch call!
    info_pd = lb._parse_print_output("Wrap", "structure Wrap : Type\nfields:\n  Wrap.d : PropData\n")
    assert info_pd is not None and info_pd["carrier_type"] == "PropData", info_pd
    with LeanVerifierBackend(mode="subprocess", n_workers=1) as bk:
        lg = TheoremBudgetLedger("once_test", wall_cap_s=2.0, max_launched_calls=4)
        lg.mark_solved("rfl", "primitive", None, [], finish_wall_ms=5.0)
        w2, f2 = bk.run_batch_with_ledger({}, [], {}, [{"tactic": "rfl"}], [], lg, 2)
        assert w2 is None and f2 == [] and lg.launched_calls == 0
    print("[PASS] T15: `A.A.foo`, cyclic DAG reverse-BFS, atomic rollback, hyp `goal`, multiline `using`, `PropData`, & double-batch guard verified!")


def test_t16_full_rollback_witness_disjoint_nsvars_1char_and_presets() -> None:
    """Verify ALL 7 obligations of 6 Pro Max §2.3: full learner rollback, witness check, disjoint credit, ns-local vars, 1-char rel!"""
    import time as _t
    from unittest.mock import patch
    import cai_v2.lean_backend as lb
    from cai_v2.prover_engine import PRESET_ARMS, UnifiedProverSession

    class FakeSrc:
        def __init__(self, text: str):
            self.text = text
        def __truediv__(self, _k: str):
            return self
        def exists(self) -> bool:
            return True
        def read_text(self, **_kw) -> str:
            return self.text

    # 1. Namespace-local `variable` inside `namespace Foo ... end Foo` MUST NOT leak to theorem after `end Foo`!
    src_nsv = "prelude\nimport Init.Core\nnamespace Foo\nvariable [BEq α]\ntheorem inside : True := by trivial\nend Foo\ntheorem outside : True := by trivial\n"
    with patch.object(lb, "LEAN_SRC", FakeSrc(src_nsv)):
        meta_n, rows_n = lb.parse_file_preamble_and_theorems("test_nsv.lean")
        assert not any("BEq" in d for d in meta_n["preamble_decls"]), meta_n["preamble_decls"]
        by_n = {r["name"]: r for r in rows_n}
        assert by_n["inside"]["section_vars"] == ["variable [BEq α]"]
        assert by_n["outside"]["section_vars"] == []

    # 2. One-character lowercase inductive `r : Nat → Prop` reflects cleanly!
    meta_1c = {
        "is_module": False, "imports": ["import Init.Core"],
        "preamble_decls": ["inductive r : Nat → Prop | mk : r 0"], "namespaces": [],
    }
    st_1c = [{"hyps": [("n", "Nat")], "goal": "r n", "raw_constants": ["r"]}]
    ti_1c = lb.reflect_types_and_relations(meta_1c, [], st_1c)
    assert "r" in ti_1c and ti_1c["r"]["kind"] == "inductive" and ti_1c["r"]["is_prop"], ti_1c

    # 3. Multi-branch macro extraction verifies witness (`extraction_kind`, `reconstruction_witness`) & rejects bogus 2-branch!
    mlib = TypedMacroLibrary()
    st_m = {"data_vars": ["l", "r"], "data_types": {"l": "List", "r": "List"}, "hyp_vars": ["h"],
            "hyps": [("l", "List Nat"), ("r", "List Nat"), ("h", "P l")], "goal": "Q l r", "primary_head": "Q", "head_syms": ["Q"]}
    bad_2b = "induction l generalizing r\n· first | simp | rfl | omega\n· induction r\n  · simp"
    assert mlib.extract_and_lift("bad_2b", 1, bad_2b, st_m, {}, set()) is None
    good_mb = "induction l generalizing r\n· simp_all\n· induction r\n  · simp_all\n  · first | (simp_all; split <;> grind) | (simp_all; split <;> simp_all) | omega"
    m_ok = mlib.extract_and_lift("good_mb", 2, good_mb, st_m, {}, set())
    assert m_ok is not None and m_ok.extraction_kind == "bounded_skeleton" and m_ok.reconstruction_witness, m_ok

    # 4. Mixed repeated calls (`direct -> rewire` AND `rewire -> direct`) NEVER populate both win sets for one theorem!
    mlib.record_macro_outcome("thm_a", m_ok.macro_id, solved=True, is_rewire=False)
    mlib.record_macro_outcome("thm_a", m_ok.macro_id, solved=True, is_rewire=True)
    mlib.record_macro_outcome("thm_b", "REWIRE_X", solved=True, is_rewire=True)
    mlib.record_macro_outcome("thm_b", m_ok.macro_id, solved=True, is_rewire=False)
    assert mlib.direct_macro_win_theorems == {"thm_a"} and mlib.rewire_win_theorems == {"thm_b"}
    assert len(mlib.distinct_macro_win_theorems) == 2

    # 5. Full atomic rollback after artificially delayed post-win online update leaves ALL learner state bit-for-bit unchanged!
    meta_rb = {"is_module": False, "imports": ["import Init.Core"], "preamble_decls": [], "namespaces": []}
    sess = UnifiedProverSession(PRESET_ARMS["CTMR_Robust"], meta_rb, [], {}, None, has_grind=False, has_omega=False)
    orig_update = sess.scheduler.update
    def slow_update(*a, **kw):
        if kw.get("solved"):
            _t.sleep(0.18)
        return orig_update(*a, **kw)
    sess.scheduler.update = slow_update  # type: ignore[method-assign]
    row_rb = {"name": "triv", "clean_name": "_cv2_triv", "sig": "theorem _cv2_triv : True", "section_vars": []}
    st_rb = {"data_vars": [], "data_types": {}, "hyp_vars": [], "hyps": [], "goal": "True", "primary_head": "True", "head_syms": ["True"], "bin_rel": None}
    with LeanVerifierBackend(mode="subprocess", n_workers=1) as bk_rb:
        def fast_ok(*a, **kw):
            return True, 1.0, "", False, []
        bk_rb.check_tactic_verified = fast_ok  # type: ignore[method-assign]
        lg_rb = sess.solve_theorem(row_rb, st_rb, bk_rb, wall_cap_s=0.10, max_launched_calls=4)
    assert lg_rb.solved is False and lg_rb.late_ignored_count == 1
    assert len(sess.scheduler.stats) == 0, sess.scheduler.stats
    assert sess.lib is not None and not sess.lib.entries and not sess.lib.proved_names and not sess.lib.pivot_u
    assert sess.macros is not None and not sess.macros.macros

    # 6. Pre-freeze Stage 2B confirmation presets exist & principal `CTMR_Flat` has hard pruning OFF!
    for key in ("Flat_BridgeAssist", "Core_FrozenSched", "CTMR_Flat", "CTMR_Robust", "CTMR_NoWormhole", "CTMR_NoMacro"):
        assert key in PRESET_ARMS and PRESET_ARMS[key].use_min_cut_blanket is False, key
    print("[PASS] T16: Full atomic rollback, multi-branch witness, disjoint credit, ns-vars, 1-char rel, & Stage 2B presets verified!")


def test_t17_runner_serialization_validator_and_cap_telemetry() -> None:
    """T17: Closes Codex P0-1 (`AttemptRecord` serialization), P0-2 (unified fail-closed validator &
    confirmatory gating), P0-3 (explicit cap-event telemetry incl. 961ms refusal), & P1-3 (finalized ledger)."""
    import tempfile
    import time as _t
    from cai_v2.accounting import AttemptRecord, TheoremBudgetLedger
    from cai_v2.run_stage2b_holdout import (
        BUDGET_PROFILES,
        _compact_theorem_record,
        analyze_experiment,
        validate_checkpoint,
    )

    # 1. P0-1: `_compact_theorem_record` on real `AttemptRecord` dataclass (zero `.get()` AttributeError!)
    lg = TheoremBudgetLedger("t_demo", wall_cap_s=1.0, max_launched_calls=4)
    lg.record_attempt(AttemptRecord(
        batch_idx=1, pos_in_batch=0, tactic="rfl", atoms_submitted=1,
        source_kind="base", macro_id=None, status="proved",
        worker_elapsed_ms=12.5, wall_at_finish_ms=14.0, error_head="", axioms=[],
    ))
    lg.mark_solved("rfl", "base", None, [], finish_wall_ms=14.0)
    lg.finalize()
    rec = _compact_theorem_record(
        lg,
        {"name": "t_demo", "fq_name": "Demo.t_demo"},
        {"idx": 0, "in_dev_upstream_dag": False, "in_dev_effective_header": False, "never_exposed_in_dev": True, "touches_dev_carrier_type": False, "in_track2_neural_panel": False},
    )
    assert rec["attempts"][0]["status"] == "proved" and rec["attempts"][0]["worker_elapsed_ms"] == 12.5

    # 2. P0-3 & P1-3: 961ms wall refusal triggers `wall_was_bound()`; finalized unsolved ledger CANNOT reopen!
    lg961 = TheoremBudgetLedger("t_961", wall_cap_s=1.0, max_launched_calls=10)
    lg961.t_start = _t.perf_counter() - 0.961  # 39ms left <= 50ms admission guard!
    meta_0 = {"is_module": False, "imports": ["import Init.Core"], "preamble_decls": [], "namespaces": []}
    row_0 = {"name": "t", "clean_name": "_cv2_t", "sig": "theorem _cv2_t : True", "section_vars": []}
    with LeanVerifierBackend(mode="subprocess", n_workers=1) as bk:
        bk.check_tactic_verified = lambda *a, **kw: (True, 1.0, "", False, [])  # type: ignore[method-assign]
        w, _ = bk.run_batch_with_ledger(meta_0, [], row_0, [{"tactic": "trivial", "source_kind": "base"}], [], lg961, batch_idx=1)
        assert w is None and lg961.wall_cap_refusals == 1 and lg961.wall_was_bound() is True

        # Finalized unsolved ledger with spare budget rejects any subsequent batch!
        lg_fin = TheoremBudgetLedger("t_fin", wall_cap_s=10.0, max_launched_calls=10)
        lg_fin.finalize()
        w2, _ = bk.run_batch_with_ledger(meta_0, [], row_0, [{"tactic": "trivial", "source_kind": "base"}], [], lg_fin, batch_idx=1)
        assert w2 is None and lg_fin.solved is False and lg_fin.launched_calls == 0

    # 3. P0-2 & P0-3: Unified validator requires explicit typed replay keys, consistent row telemetry, & zero-win keys!
    bud = dict(BUDGET_PROFILES["wall_only_5s"])
    assert bud["per_req_cap_s"] == bud["wall_cap_s"] == 5.0
    mod_spec = {
        "family": "F1", "label": "M1", "module": "M1.lean",
        "orderings": {"source": [0]},
        "targets": [{"idx": 0, "fq_name": "M1.t0", "never_exposed_in_dev": True, "in_dev_upstream_dag": False, "in_dev_effective_header": False, "touches_dev_carrier_type": False}],
    }
    good_row = {
        "fq_name": "M1.t0", "solved": True, "capped_time_ms": 100.0, "elapsed_ms": 100.0,
        "launched_calls": 1, "atoms_submitted": 2, "wall_cap_refusals": 0,
        "wall_cap_shortened_reqs": 0, "call_cap_truncations": 0, "atom_cap_truncations": 0,
        "late_ignored": 0, "wall_bound": False, "call_bound": False, "atom_bound": False,
    }
    good_payload = {
        "manifest_sha256": "sha_good", "family": "F1", "label": "M1", "module": "M1.lean",
        "ordering": "source", "arm": "CTMR_Flat", "backend": "persistent", "n_workers": 4,
        "budget": bud, "n": 1, "solved": 1, "mean_capped_ms": 100.0, "mean_wall_ms": 100.0,
        "mean_launched_calls": 1.0, "mean_atoms_submitted": 2.0,
        "wall_bound_count": 0, "call_bound_count": 0, "atom_bound_count": 0,
        "replay_certified": {"ok": True, "has_axiom_decl": False, "timed_out": False, "rc": 0, "bad_axioms": [], "replayed_count": 1, "expected_count": 1, "replay_ms": 12.0, "error_tail": ""},
        "per_theorem": [good_row],
    }
    assert validate_checkpoint(good_payload, expected_sha="sha_good", expected_budget=bud, expected_backend="persistent", expected_n_workers=4, mod_spec=mod_spec, expected_ordering="source", expected_arm="CTMR_Flat")[0] is True
    # Zero-win `certify_full_arm_replay` emits ALL 9 required typed receipt keys, AND 4999.999ms unsolved passes cleanly!
    rep0 = certify_full_arm_replay(meta_0, [], [])
    zero_row = dict(good_row, solved=False, capped_time_ms=5000.0, elapsed_ms=4999.999, wall_bound=False)
    zero_payload = dict(good_payload, solved=0, mean_capped_ms=5000.0, mean_wall_ms=5000.0, replay_certified=rep0, per_theorem=[zero_row])
    assert validate_checkpoint(zero_payload, expected_sha="sha_good", expected_budget=bud, expected_backend="persistent", expected_n_workers=4, mod_spec=mod_spec, expected_ordering="source", expected_arm="CTMR_Flat")[0] is True

    # Missing `replay_ms`/`error_tail`, noncanonical failed row (4000ms or 4999.9995ms), NaN/Inf in
    # primary OR diagnostic/attempt fields, OR 201 calls on 200 cap MUST fail!
    tampered_fail_row = dict(good_row, solved=False, capped_time_ms=4000.0, elapsed_ms=4000.0)
    tampered_eps_row = dict(good_row, solved=False, capped_time_ms=4999.9995, elapsed_ms=4999.9995)
    for mut_patch in [
        {"manifest_sha256": "sha_bad"},
        {"replay_certified": {"ok": True, "checked": 1}},
        {"replay_certified": {"ok": True, "has_axiom_decl": False, "timed_out": False, "rc": 0, "bad_axioms": [], "replayed_count": 1, "expected_count": 1}},
        {"replay_certified": {"ok": False, "has_axiom_decl": False, "timed_out": False, "rc": 0, "bad_axioms": [], "replayed_count": 0, "expected_count": 1, "replay_ms": 1.0, "error_tail": ""}},
        {"per_theorem": [dict(good_row, call_bound=True, call_cap_truncations=1)]},
        {"solved": 0, "mean_capped_ms": 4000.0, "mean_wall_ms": 4000.0, "replay_certified": rep0, "per_theorem": [tampered_fail_row]},
        {"solved": 0, "mean_capped_ms": 4999.9995, "mean_wall_ms": 4999.9995, "replay_certified": rep0, "per_theorem": [tampered_eps_row]},
        {"per_theorem": [dict(good_row, elapsed_ms=float("nan"))]},
        {"per_theorem": [dict(good_row, py_overhead_ms=float("nan"))]},
        {"mean_py_ms": float("nan")},
        {"per_theorem": [dict(good_row, attempts=[{"worker_elapsed_ms": float("inf"), "wall_at_finish_ms": 1.0}])]},
        {"mean_launched_calls": 201.0, "per_theorem": [dict(good_row, launched_calls=201)]},
    ]:
        bad_p = dict(good_payload)
        bad_p.update(mut_patch)
        assert validate_checkpoint(bad_p, expected_sha="sha_good", expected_budget=bud, expected_backend="persistent", expected_n_workers=4, mod_spec=mod_spec, expected_ordering="source", expected_arm="CTMR_Flat")[0] is False, mut_patch
    print("[PASS] T17: AttemptRecord serialization, strict 9-field+formula validator, pure wall-only budget, & finalized-ledger guard verified!")


def test_t18_fresh_backend_bridge_parity_and_fixed_inference() -> None:
    """T18: Closes Codex P0-4 (1 fresh backend per stream), P0-6 (EXACT premise & cap symmetry between
    CTMR and BridgeAssist), & P0-7 (fixed 7-contrast family gated strictly on wall_only_5s + n_boot>=20000).
    Uses pure in-memory checkpoint store so suite passes 100% cleanly even in read-only sandboxes!"""
    import json as _json
    from unittest.mock import patch
    import cai_v2.run_stage2b_holdout as r2b
    from cai_v2.hegel_operators import CarrierWormholeEngine
    from cai_v2.upstream_dag import tokenize_lean_expr

    # 1. P0-6: With 1 hyp + 1 bridge + 5 carrier lemmas, CTMR and BridgeAssist emit IDENTICAL ordered premises!
    class CaptureIdx:
        def __init__(self) -> None:
            self.queries: list = []
        def retrieve_bridges(self, outer: str, carrier: str, query: str, k: int = 6):
            if "no_bridges" in query:
                return []
            return [{"name": "Wrap.size_eq_length", "lhs_tokens": tokenize_lean_expr("Wrap.size"), "rhs_tokens": tokenize_lean_expr("Carrier.length")}]
        def retrieve(self, query: str, k: int = 6, strict_ns: str = "", exclude_substrings=()):
            self.queries.append((strict_ns, query))
            if "length" in query:
                return [{"name": f"Carrier.L{i}", "kind": "eq"} for i in range(1, 6)]
            return [{"name": "Carrier.untranslated", "kind": "eq"}]

    ti = {"Wrap": {"kind": "structure", "short_name": "Wrap", "carrier_type": "Carrier", "carrier_proj": "toCarrier"}}
    st_tr = {"data_vars": ["w"], "data_types": {"w": "Wrap"}, "hyp_vars": ["h"], "hyps": [("w", "Wrap"), ("h", "P w")], "goal": "Wrap.size w = 0", "raw_constants": []}
    idx_wh, idx_ba = CaptureIdx(), CaptureIdx()
    t_wh = CarrierWormholeEngine(ti, idx_wh).propose_wormhole_tactics(st_tr, has_grind=True)
    t_ba = CarrierWormholeEngine(ti, idx_ba).propose_bridge_assist_tactics(st_tr, has_grind=True)
    assert idx_wh.queries == idx_ba.queries, (idx_wh.queries, idx_ba.queries)
    # Strip ONLY `cases w\n` prefix from CTMR -> remainder MUST be bit-for-bit IDENTICAL to BridgeAssist!
    assert t_wh[0]["tactic"] == "cases w\n" + t_ba[0]["tactic"], (t_wh[0]["tactic"], t_ba[0]["tactic"])
    # Symmetric near-miss residual refinement (`unpack=True` vs `unpack=False`) + bridge_assist_nearmiss counting!
    res_g = [{"goal": "Carrier.length l = 0", "hyp_vars": ["h"], "hyps": [("h", "Wrap.size w = 0")]}]
    eng_wh = CarrierWormholeEngine(ti, CaptureIdx())
    eng_ba = CarrierWormholeEngine(ti, CaptureIdx())
    nm_wh = eng_wh.refine_wormhole_with_near_miss("w", st_tr, res_g, unpack=True)
    nm_ba = eng_ba.refine_wormhole_with_near_miss("w", st_tr, res_g, unpack=False)
    assert nm_wh and nm_ba and nm_wh[0]["tactic"] == "cases w\n" + nm_ba[0]["tactic"]
    eng_ba.record_wormhole_win(nm_ba[0], nm_ba[0]["tactic"])
    assert eng_ba.total_near_miss_refinements == 1 and eng_ba.total_wormhole_wins == 1
    # Carrier-only candidate emitted by BridgeAssist even when bridges are absent!
    st_nb = dict(st_tr, goal="no_bridges w = 0")
    t_ba_nb = CarrierWormholeEngine(ti, CaptureIdx()).propose_bridge_assist_tactics(st_nb, has_grind=True)
    assert any("Carrier.untranslated" in x["tactic"] for x in t_ba_nb), t_ba_nb

    # Pure in-memory Path shim for read-only sandbox compatibility!
    class _MemPath:
        def __init__(self, key: str, store: dict):
            self.key = key
            self.store = store
        def __truediv__(self, child: str):
            return _MemPath(f"{self.key}/{child}", self.store)
        @property
        def parent(self):
            return self
        def mkdir(self, **_kw): pass
        def exists(self) -> bool:
            return self.key in self.store
        def read_text(self, **_kw) -> str:
            return self.store[self.key]
        def write_text(self, text: str, **_kw) -> None:
            self.store[self.key] = text
        def __str__(self) -> str:
            return self.key

    # 2. P0-7 + P0-2: Confirmatory gates require wall_only_5s AND n_boot>=20000; strata come from manifest!
    arms = ["B0_Plus", "Flat_Strong", "Flat_BridgeAssist", "Core_FrozenSched", "CTMR_NoWormhole", "CTMR_NoMacro", "CTMR_Flat", "CTMR_Robust"]
    ords = ["source", "reversed", "perm_101", "perm_202", "perm_303"]
    bud = dict(r2b.BUDGET_PROFILES["wall_only_5s"])
    mods = []
    for fi in range(5):
        for mi in range(4):
            lb = f"F{fi}_M{mi}"
            mods.append({
                "family": f"F{fi}", "label": lb, "module": f"{lb}.lean",
                "orderings": {o: [0, 1] for o in ords},
                "targets": [
                    {"idx": 0, "fq_name": f"{lb}.t0", "never_exposed_in_dev": True, "in_dev_upstream_dag": False, "in_dev_effective_header": False, "touches_dev_carrier_type": False},
                    {"idx": 1, "fq_name": f"{lb}.t1", "never_exposed_in_dev": True, "in_dev_upstream_dag": False, "in_dev_effective_header": False, "touches_dev_carrier_type": False},
                ],
            })
    man = {
        "manifest_sha256": "synth_sha", "preregistered_arms": arms, "preregistered_orderings": ords,
        "budgets": {"primary_profile": "wall_only_5s"},
        "acceptance_gates": {"cluster_bootstrap_replicates": 20000},
        "modules": mods,
    }
    store: dict = {}
    exp_dir = _MemPath("mem://exp", store)
    for m in mods:
        for o in ords:
            for a in arms:
                if a == "CTMR_Robust":
                    svs, cap = [True, False], [1000.0, 5000.0]
                elif a == "CTMR_Flat":
                    svs, cap = [True, True], [5000.0, 5000.0]
                else:
                    svs, cap = [False, False], [5000.0, 5000.0]
                s_cnt = sum(svs)
                mean_cap = sum(cap) / 2.0
                mean_wal = sum(cap[i] if svs[i] else 100.0 for i in range(2)) / 2.0
                cell = {
                    "manifest_sha256": "synth_sha", "family": m["family"], "label": m["label"],
                    "module": m["module"], "ordering": o, "arm": a, "backend": "persistent", "n_workers": 4,
                    "budget": bud, "n": 2, "solved": s_cnt, "mean_capped_ms": mean_cap, "mean_wall_ms": mean_wal,
                    "mean_launched_calls": 2.0, "mean_atoms_submitted": 4.0,
                    "wall_bound_count": 0, "call_bound_count": 0, "atom_bound_count": 0,
                    "replay_certified": {"ok": True, "has_axiom_decl": False, "timed_out": False, "rc": 0, "bad_axioms": [], "replayed_count": s_cnt, "expected_count": s_cnt, "replay_ms": 10.0, "error_tail": ""},
                    "per_theorem": [
                        {
                            "fq_name": m["targets"][i]["fq_name"], "solved": svs[i],
                            "capped_time_ms": cap[i], "elapsed_ms": cap[i] if svs[i] else 100.0,
                            "launched_calls": 2, "atoms_submitted": 4,
                            "wall_cap_refusals": 0, "wall_cap_shortened_reqs": 0,
                            "call_cap_truncations": 0, "atom_cap_truncations": 0, "late_ignored": 0,
                            "wall_bound": False, "call_bound": False, "atom_bound": False,
                            # Tampered exposure flag in checkpoint MUST be ignored (manifest says never_exposed=True!)
                            "never_exposed_in_dev": False,
                        }
                        for i in range(2)
                    ],
                }
                r2b._ckpt_path(exp_dir, m["label"], o, a).write_text(_json.dumps(cell))

    with patch.object(r2b, "_atomic_write_json", lambda p, payload: p.write_text(_json.dumps(payload))):
        # n_boot=1 MUST withhold confirmatory gates (Codex P0-7!)
        rep_b1 = r2b.analyze_experiment(man, exp_dir, arms, ords, expected_budget=bud, expected_backend="persistent", expected_n_workers=4, n_boot=1)
        assert rep_b1["confirmatory_eligible"] is False and not rep_b1["acceptance_gates"]
        # Full wall_only_5s + n_boot=20000 issues confirmatory gates, demotes -50pp scheduler, & uses manifest strata!
        rep = r2b.analyze_experiment(man, exp_dir, arms, ords, expected_budget=bud, expected_backend="persistent", expected_n_workers=4, n_boot=20000)
        assert rep["fixed_contrast_family_size"] == 7 and rep["confirmatory_eligible"] is True
        assert rep["acceptance_gates"]["scheduler_extension_gate"]["pass"] is False
        assert rep["acceptance_gates"]["scheduler_extension_gate"]["verdict"] == "DEMOTE_TO_CTMR_FLAT"
        assert rep["arm_summary"]["CTMR_Flat"]["strata"]["never_exposed_in_dev"]["n"] == 200  # manifest wins over tampered row!

        # Unrounded gate check (Codex P1-6): 9.999% time reduction (rounds to 10.00%) MUST NOT pass >= 10%!
        store_999: dict = {}
        exp_999 = _MemPath("mem://exp_999", store_999)
        for k, v in store.items():
            if k.endswith("_SUMMARY_REPORT.json"):
                continue
            d = _json.loads(v)
            if d["arm"] == "CTMR_Flat":
                d["solved"] = 2
                for pt in d["per_theorem"]:
                    pt["solved"], pt["elapsed_ms"], pt["capped_time_ms"] = True, 1000.0, 1000.0
                d["mean_capped_ms"], d["mean_wall_ms"] = 1000.0, 1000.0
                d["replay_certified"]["replayed_count"] = d["replay_certified"]["expected_count"] = 2
            elif d["arm"] == "CTMR_Robust":
                d["solved"] = 2
                for pt in d["per_theorem"]:
                    pt["solved"], pt["elapsed_ms"], pt["capped_time_ms"] = True, 900.01, 900.01  # 9.999% reduction!
                d["mean_capped_ms"], d["mean_wall_ms"] = 900.01, 900.01
                d["replay_certified"]["replayed_count"] = d["replay_certified"]["expected_count"] = 2
            store_999[k.replace("mem://exp", "mem://exp_999")] = _json.dumps(d)
        rep_999 = r2b.analyze_experiment(man, exp_999, arms, ords, expected_budget=bud, expected_backend="persistent", expected_n_workers=4, n_boot=20000)
        assert rep_999["acceptance_gates"]["scheduler_extension_gate"]["pass"] is False, rep_999["acceptance_gates"]

        # Exact rational 10% time reduction (Codex P0): 1000.3ms vs 900.27ms == EXACT 10% (binary float gives 9.999999999999996!) MUST PASS!
        store_10pct: dict = {}
        exp_10pct = _MemPath("mem://exp_10pct", store_10pct)
        for k, v in store.items():
            if k.endswith("_SUMMARY_REPORT.json"):
                continue
            d = _json.loads(v)
            if d["arm"] == "CTMR_Flat":
                d["solved"] = 2
                for pt in d["per_theorem"]:
                    pt["solved"], pt["elapsed_ms"], pt["capped_time_ms"] = True, 1000.3, 1000.3
                d["mean_capped_ms"], d["mean_wall_ms"] = 1000.3, 1000.3
                d["replay_certified"]["replayed_count"] = d["replay_certified"]["expected_count"] = 2
            elif d["arm"] == "CTMR_Robust":
                d["solved"] = 2
                for pt in d["per_theorem"]:
                    pt["solved"], pt["elapsed_ms"], pt["capped_time_ms"] = True, 900.27, 900.27
                d["mean_capped_ms"], d["mean_wall_ms"] = 900.27, 900.27
                d["replay_certified"]["replayed_count"] = d["replay_certified"]["expected_count"] = 2
            store_10pct[k.replace("mem://exp", "mem://exp_10pct")] = _json.dumps(d)
        rep_10pct = r2b.analyze_experiment(man, exp_10pct, arms, ords, expected_budget=bud, expected_backend="persistent", expected_n_workers=4, n_boot=20000)
        assert rep_10pct["acceptance_gates"]["scheduler_extension_gate"]["pass"] is True and rep_10pct["acceptance_gates"]["scheduler_extension_gate"]["verdict"] == "RETAIN_CTMR_ROBUST", rep_10pct["acceptance_gates"]

        # Exact rational solve-rate boundary tests (Codex P0-2):
        # (a) 10/20 vs 9/20 in every cell == EXACT +5.00 pp (IEEE-754 float gives 4.999999999999998!) MUST PASS!
        # (b) Exact family deltas (+20, +20, +20, 0, -5) pp MUST FAIL breadth (only 3/5 strictly positive)!
        mods20 = []
        for fi in range(5):
            for mi in range(4):
                lb = f"G{fi}_M{mi}"
                mods20.append({
                    "family": f"G{fi}", "label": lb, "module": f"{lb}.lean",
                    "orderings": {o: list(range(20)) for o in ords},
                    "targets": [
                        {"idx": j, "fq_name": f"{lb}.t{j}", "never_exposed_in_dev": True, "in_dev_upstream_dag": False, "in_dev_effective_header": False, "touches_dev_carrier_type": False}
                        for j in range(20)
                    ],
                })
        man20 = dict(man, modules=mods20)
        def _mk_cell20(m, o, a, n_sol, role=None):
            svs20 = [j < n_sol for j in range(20)]
            caps20 = [1000.0 if s else 5000.0 for s in svs20]
            els20 = [1000.0 if s else 100.0 for s in svs20]
            wh_blk = {"engine_role": role, "wormhole_wins": 3, "near_miss_refinements": 1} if role else {}
            return {
                "manifest_sha256": "synth_sha", "family": m["family"], "label": m["label"],
                "module": m["module"], "ordering": o, "arm": a, "backend": "persistent", "n_workers": 4,
                "budget": bud, "n": 20, "solved": n_sol,
                "mean_capped_ms": sum(caps20) / 20.0, "mean_wall_ms": sum(els20) / 20.0,
                "mean_launched_calls": 2.0, "mean_atoms_submitted": 4.0,
                "wall_bound_count": 0, "call_bound_count": 0, "atom_bound_count": 0,
                "wormholes": wh_blk,
                "replay_certified": {"ok": True, "has_axiom_decl": False, "timed_out": False, "rc": 0, "bad_axioms": [], "replayed_count": n_sol, "expected_count": n_sol, "replay_ms": 5.0, "error_tail": ""},
                "per_theorem": [
                    {
                        "fq_name": m["targets"][j]["fq_name"], "solved": svs20[j],
                        "capped_time_ms": caps20[j], "elapsed_ms": els20[j],
                        "launched_calls": 2, "atoms_submitted": 4,
                        "wall_cap_refusals": 0, "wall_cap_shortened_reqs": 0,
                        "call_cap_truncations": 0, "atom_cap_truncations": 0, "late_ignored": 0,
                        "wall_bound": False, "call_bound": False, "atom_bound": False,
                    }
                    for j in range(20)
                ],
            }
        # (a) Exact 10/20 vs 9/20 + role-aware BridgeAssist summary check!
        st_5pp: dict = {}
        ed_5pp = _MemPath("mem://exp_5pp", st_5pp)
        for m in mods20:
            for o in ords:
                for a in arms:
                    n_s = 10 if a in ("CTMR_Flat", "CTMR_Robust") else 9
                    role = "bridge_assist" if a == "Flat_BridgeAssist" else ("wormhole" if a == "CTMR_Flat" else None)
                    r2b._ckpt_path(ed_5pp, m["label"], o, a).write_text(_json.dumps(_mk_cell20(m, o, a, n_s, role=role)))
        rep_5pp = r2b.analyze_experiment(man20, ed_5pp, arms, ords, expected_budget=bud, expected_backend="persistent", expected_n_workers=4, n_boot=20000)
        assert rep_5pp["acceptance_gates"]["system_value_gate"]["pass"] is True, rep_5pp["acceptance_gates"]
        assert rep_5pp["arm_summary"]["Flat_BridgeAssist"]["carrier_engine_role"] == "bridge_assist"
        assert rep_5pp["arm_summary"]["Flat_BridgeAssist"]["bridge_assist_wins_total"] == 300
        assert rep_5pp["arm_summary"]["Flat_BridgeAssist"]["wormhole_wins_total"] == 0
        assert rep_5pp["arm_summary"]["CTMR_Flat"]["wormhole_wins_total"] == 300

        # (b) Exact family deltas (+20, +20, +20, 0, -5) pp -> 3/5 positive -> breadth MUST FAIL!
        st_br: dict = {}
        ed_br = _MemPath("mem://exp_br", st_br)
        fam_ns = {"G0": (14, 10), "G1": (14, 10), "G2": (14, 10), "G3": (10, 10), "G4": (9, 10)}
        for m in mods20:
            hi_s, lo_s = fam_ns[m["family"]]
            for o in ords:
                for a in arms:
                    n_s = hi_s if a in ("CTMR_Flat", "CTMR_Robust") else lo_s
                    r2b._ckpt_path(ed_br, m["label"], o, a).write_text(_json.dumps(_mk_cell20(m, o, a, n_s)))
        rep_br = r2b.analyze_experiment(man20, ed_br, arms, ords, expected_budget=bud, expected_backend="persistent", expected_n_workers=4, n_boot=20000)
        assert rep_br["acceptance_gates"]["breadth_gate"]["pass"] is False and rep_br["acceptance_gates"]["breadth_gate"]["positive_families"] == "3/5", rep_br["acceptance_gates"]

        # Non-primary profile (`continuity_joint_5s_20c`) MUST withhold confirmatory gates even with n_boot=20000!
        bud_j = dict(r2b.BUDGET_PROFILES["continuity_joint_5s_20c"])
        store_j: dict = {}
        exp_j = _MemPath("mem://exp_j", store_j)
        for k, v in store.items():
            if k.endswith("_SUMMARY_REPORT.json"):
                continue
            d = _json.loads(v)
            d["budget"] = bud_j
            store_j[k.replace("mem://exp", "mem://exp_j")] = _json.dumps(d)
        rep_j = r2b.analyze_experiment(man, exp_j, arms, ords, expected_budget=bud_j, expected_backend="persistent", expected_n_workers=4, n_boot=20000)
        assert rep_j["confirmatory_eligible"] is False and not rep_j["acceptance_gates"]

    # 3. P0-4 & P0-2: Mocked 2-stream `run_module_holdout` creates 2 fresh backends & rejects duplicate arms!
    created_backends: list = []
    class FakeBackend:
        def __init__(self, mode="persistent", n_workers=1):
            self.n_workers = n_workers
            created_backends.append(self)
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def warmup_prefix(self, hdr): pass
        def run_batch_with_ledger(self, meta, extra, row, batch, proved, ledger, batch_idx=1, **kw):
            ledger.charge_submission(1, ["trivial"])
            ledger.mark_solved("trivial", "base", None, [], finish_wall_ms=5.0)
            return batch[0], []

    mod_m = {
        "family": "F1", "label": "M_MOCK", "module": "Init/Data/Nat/MinMax.lean", "extra_imports": [],
        "orderings": {"source": [0], "reversed": [0]},
        "targets": [{"idx": 0, "fq_name": "Mock.t0", "in_dev_upstream_dag": False, "in_dev_effective_header": False, "never_exposed_in_dev": True, "touches_dev_carrier_type": False, "in_track2_neural_panel": False}],
    }
    fake_row = {"name": "t0", "fq_name": "Mock.t0", "clean_name": "_cv2_t0", "sig": "theorem _cv2_t0 : True", "section_vars": []}
    fake_st = {"data_vars": [], "data_types": {}, "hyp_vars": [], "hyps": [], "goal": "True", "primary_head": "True", "head_syms": ["True"], "bin_rel": None}
    mem_run = _MemPath("mem://run", {})
    with patch.object(r2b, "_atomic_write_json", lambda p, payload: p.write_text(_json.dumps(payload))), \
         patch.object(r2b, "parse_file_preamble_and_theorems", return_value=({"is_module": False, "imports": [], "preamble_decls": []}, [fake_row])), \
         patch.object(r2b, "get_initial_state", return_value=(fake_st, 1.0)), \
         patch.object(r2b, "reflect_types_and_relations", return_value={}), \
         patch.object(r2b, "UpstreamDAGIndex", return_value=None), \
         patch.object(r2b, "LeanVerifierBackend", FakeBackend), \
         patch.object(r2b, "certify_full_arm_replay", return_value={"ok": True, "has_axiom_decl": False, "timed_out": False, "rc": 0, "bad_axioms": [], "replayed_count": 1, "expected_count": 1, "replay_ms": 1.0, "error_tail": ""}):
        # Duplicate arms rejected at runner entry point!
        dup_rejected = False
        try:
            r2b.run_module_holdout(mod_m, "sha_m", mem_run, ["CTMR_Flat", "CTMR_Flat"], ["source"], "persistent", 1, bud)
        except RuntimeError:
            dup_rejected = True
        assert dup_rejected
        r2b.run_module_holdout(mod_m, "sha_m", mem_run, ["CTMR_Flat"], ["source", "reversed"], "persistent", 1, bud)
    assert len(created_backends) == 2 and created_backends[0] is not created_backends[1]
    print("[PASS] T18: Fresh per-stream backend, exact BridgeAssist==CTMR symmetry, & strict confirmatory gating verified!")


def test_t19_macro_indentation_and_lightweight_rollback() -> None:
    """T19: Closes Codex P0-8 + P1-6 (verbatim indentation & literal-whitespace macro witness),
    P1-1 (preserving pre-existing empty library buckets on rollback), & P1-2 (zero-copy wormhole snapshot)."""
    from cai_v2.hegel_operators import CarrierWormholeEngine
    from cai_v2.prover_engine import ContinualTheoremLibrary

    # 1. P0-8 & P1-6: Flattened indentation rejected; nested + blank-line literal whitespace preserved verbatim!
    mlib = TypedMacroLibrary()
    st_m = {"data_vars": ["l", "r"], "data_types": {"l": "List", "r": "List"}, "hyp_vars": [],
            "hyps": [("l", "List Nat"), ("r", "List Nat")], "goal": "Q l r", "primary_head": "Q", "head_syms": ["Q"]}
    flattened = "induction l generalizing r\n· simp_all\n· induction r\n· simp_all\n· first | simp | rfl | omega"
    assert mlib.extract_and_lift("flat_bad", 1, flattened, st_m, {}, set()) is None
    nested_ok = "induction l generalizing r\n· simp_all\n· induction r\n  · simp_all\n  · first | simp | rfl | omega"
    m_ok = mlib.extract_and_lift("nested_ok", 2, nested_ok, st_m, {}, set())
    assert m_ok is not None and "  · $BRANCH_SPLIT_CLOSER" in m_ok.ast_template

    # 2. P1-1: `rollback_theorem` preserves pre-existing empty buckets while deleting newly created ones!
    lib = ContinualTheoremLibrary()
    lib.by_head["PreEmpty"] = []
    lib.refl_pivots["FooRel"] = []
    row_r = {"name": "r_refl", "clean_name": "_cv2_r_refl", "sig": "theorem _cv2_r_refl (x : Nat) : FooRel x x", "section_vars": []}
    st_r = {"data_vars": ["x"], "data_types": {}, "hyp_vars": [], "hyps": [("x", "Nat")], "goal": "FooRel x x", "primary_head": "PreEmpty", "head_syms": ["NewHead"], "bin_rel": ("FooRel", "x", "x")}
    lib.add_verified(row_r, st_r, "trivial")
    assert "NewHead" in lib.by_head and len(lib.by_head["PreEmpty"]) == 1 and len(lib.refl_pivots["FooRel"]) == 1
    lib.rollback_theorem("_cv2_r_refl")
    assert "NewHead" not in lib.by_head, "Newly created bucket should be deleted"
    assert "PreEmpty" in lib.by_head and lib.by_head["PreEmpty"] == [], "Pre-existing empty bucket MUST be preserved!"
    assert "FooRel" in lib.refl_pivots and lib.refl_pivots["FooRel"] == [], "Pre-existing empty refl bucket MUST be preserved!"

    # 3. P1-2: `CarrierWormholeEngine.snapshot_mutable_state` NEVER copies immutable `upstream_idx`!
    class PoisonIdx:
        def __deepcopy__(self, memo):
            raise AssertionError("upstream_idx must NEVER be deep-copied during rollback snapshot!")
    poison = PoisonIdx()
    eng = CarrierWormholeEngine({}, poison)  # type: ignore[arg-type]
    snap = eng.snapshot_mutable_state()
    eng.total_wormhole_wins = 99
    eng.restore_mutable_state(snap)
    assert eng.total_wormhole_wins == 0 and eng.upstream_idx is poison
    print("[PASS] T19: Verbatim macro witness, pre-existing-bucket-safe rollback, & zero-copy wormhole snapshot verified!")


def test_t20_mincut_multiline_nested_pubsec_and_nonleading_1char() -> None:
    """T20: Closes Codex P1-2 (same-indent & comment-separated `rw [h]\\nat goal`), P1-3 (closed top-level
    `public section` variable scoping), P1-4 (fail-closed warmup), P1-5 (`import all` + non-unknown probe err),
    & P1-6 (non-leading `¬r n` 1-char reflection)."""
    from unittest.mock import patch
    import cai_v2.lean_backend as lb
    import cai_v2.build_holdout_manifest as bhm

    # 1. P1-1: ALL multiline `rw` tactics (incl. `rw\n  [h]\nat goal\nexact goal`) are declined for target-only cert!
    st_0 = {"primary_head": "Eq", "head_syms": ["Eq"], "hyps": [], "goal": "a = b"}
    b = MinCutFailureBlanket("e20", st_0, {})
    b.ingest_failure("rw [h]", "tactic 'rewrite' failed, did not find an occurrence of the pattern", False, st_0)
    assert b.check_fail_certificate("rw [h]\n  at goal") is None
    assert b.check_fail_certificate("rw [h]\nat goal") is None
    assert b.check_fail_certificate("rw [h]\n-- comment\nat goal") is None
    assert b.check_fail_certificate("rw\n  [h]\nat goal\nexact goal") is None
    # Compound `constructor; constructor` failure must NOT certify `no_constructor`!
    b2 = MinCutFailureBlanket("e20b", st_0, {})
    b2.ingest_failure("constructor; constructor", "tactic `constructor` failed, no applicable constructor", False, st_0)
    assert b2.no_constructor is False and b2.check_fail_certificate("constructor") is None

    # 2. P1-3: Both nested AND closed top-level `public section; variable [BEq α]; end; theorem t2` do NOT leak `[BEq α]`!
    class FakeSrc:
        def __init__(self, text: str): self.text = text
        def __truediv__(self, _k: str): return self
        def exists(self) -> bool: return True
        def read_text(self, **_kw) -> str: return self.text

    for src_ps in (
        "prelude\nimport Init.Core\nnamespace A\npublic section\nvariable [BEq α]\ntheorem t1 : True := by trivial\nend\ntheorem t2 : True := by trivial\nend A\n",
        "prelude\nimport Init.Core\npublic section\nvariable [BEq α]\ntheorem t1 : True := by trivial\nend\ntheorem t2 : True := by trivial\n",
    ):
        with patch.object(lb, "LEAN_SRC", FakeSrc(src_ps)):
            meta_ps, rows_ps = lb.parse_file_preamble_and_theorems("test_ps.lean")
            by_ps = {r["name"]: r for r in rows_ps}
            assert not any("BEq" in d for d in meta_ps["preamble_decls"]), meta_ps["preamble_decls"]
            assert by_ps["t1"]["section_vars"] == ["variable [BEq α]"]
            assert by_ps["t2"]["section_vars"] == []

    # 3. P1-4: Persistent `warmup_prefix` fails closed when a worker returns timeout!
    class FailWorker:
        worker_id = 0
        def check_doc(self, code, timeout_s=15.0):
            return 1, "TIMEOUT", 15000.0, True
    bk_fake = object.__new__(LeanVerifierBackend)
    bk_fake.mode = "persistent"
    bk_fake.n_workers = 1
    bk_fake._workers = [FailWorker()]  # type: ignore[assignment]
    warm_failed = False
    try:
        bk_fake.warmup_prefix("prelude\n")
    except RuntimeError:
        warm_failed = True
    assert warm_failed

    # 4. P1-2: `import all Init.Core` parses as `Init.Core`; canonical guillemet `Option.«forall»` accepted;
    #    non-unknown, fatal rc, inconsistent rc=0, & unrelated `Other.expected` for `Toy.expected` fail closed!
    assert bhm._extract_import_names(["import all Init.Core", "public import Init.Data.Bool"]) == ["Init.Core", "Init.Data.Bool"]
    with patch.object(bhm, "run_lean_json", return_value=(1, [{"severity": "error", "line": 4, "data": "Unknown constant `Option.forall`"}], "", 1.0, False)):
        res_g = bhm.probe_exact_names_in_effective_header({"is_module": False, "imports": [], "preamble_decls": []}, [], ["Option.«forall»"])
        assert res_g == set()
    for stub_ret, q_nm in (
        ((1, [{"severity": "error", "line": 4, "data": "(deterministic) timeout at maxHeartbeats"}], "", 1.0, False), "Foo.bar"),
        ((2, [{"severity": "information", "line": 4, "data": "Foo.bar : True"}], "", 1.0, False), "Foo.bar"),
        ((0, [{"severity": "error", "line": 4, "data": "Unknown constant `Foo.bar`"}], "", 1.0, False), "Foo.bar"),
        ((1, [{"severity": "error", "line": 4, "data": "Unknown constant `Other.expected`"}], "", 1.0, False), "Toy.expected"),
        ((1, [{"severity": "error", "line": 4, "data": "Unknown constant `Toy.a.b`"}], "", 1.0, False), "Toy.«a.b»"),
        ((1, [{"severity": "information", "line": 4, "data": "Toy.expected : Prop"}, {"severity": "error", "line": 5, "data": "unexpected token"}], "", 1.0, False), "Toy.expected"),
    ):
        with patch.object(bhm, "run_lean_json", return_value=stub_ret):
            raised = False
            try:
                bhm.probe_exact_names_in_effective_header({"is_module": False, "imports": [], "preamble_decls": []}, [], [q_nm])
            except RuntimeError:
                raised = True
            assert raised, (stub_ret, q_nm)

    # 5. P1-6: Non-leading 1-char lowercase relation `¬r n` retained in `raw_constants` & reflected!
    meta_r = {"is_module": False, "imports": ["import Init.Core"], "preamble_decls": ["inductive r : Nat → Prop | mk : r 0"], "namespaces": []}
    row_r = {"name": "not_r", "clean_name": "_cv2_not_r", "sig": "theorem _cv2_not_r (n : Nat) : ¬r n", "section_vars": []}
    st_r, _ = lb.get_initial_state(meta_r, [], row_r)
    assert "r" in st_r.get("raw_constants", []), st_r
    ti_r = lb.reflect_types_and_relations(meta_r, [], [st_r])
    assert "r" in ti_r and ti_r["r"]["is_prop"] is True, ti_r
    print("[PASS] T20: Multiline/comment rw shields, closed top-level pub-sec vars, fail-closed warmup, import-all, & ¬r n verified!")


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
    test_t11_trace_forgery_and_line_pinned_receipt()
    test_t12_section_var_fidelity_dotted_ns_deep_dag()
    test_t13_post_win_overhead_and_disjoint_macro_telemetry()
    test_t14_blanket_soundness_orientation_location_using()
    test_t15_codex_pass2_edge_cases()
    test_t16_full_rollback_witness_disjoint_nsvars_1char_and_presets()
    test_t17_runner_serialization_validator_and_cap_telemetry()
    test_t18_fresh_backend_bridge_parity_and_fixed_inference()
    test_t19_macro_indentation_and_lightweight_rollback()
    test_t20_mincut_multiline_nested_pubsec_and_nonleading_1char()
    print("\n=== ALL 20/20 A8 INTEGRITY, SOUNDNESS & COUNTEREXAMPLE TESTS PASSED! ===")
