"""
Round 7B Clock 0-5 Min Audit Script:
1. Exact 6-file Source-only inventory check (zero Dev NRKernel / Sealed ATMO files).
2. Replays all 4 Source references under `verus --no-cheating --output-json`.
3. Replays ALL 4 named T- / Static theorems under `verus --no-cheating`:
   - `tminus_lost_information_cliff.rs :: lemma_universal_lost_information_cliff`
   - `tminus_allocator_dual_cliffs.rs :: lemma_allocator_cliff1_lost_pre_carry`
   - `tminus_allocator_dual_cliffs.rs :: lemma_allocator_cliff2_lost_post_change`
   - `tminus_allocator_dual_cliffs.rs :: lemma_allocator_compact_static_rule`
4. Positive-control phase fixtures (common zero-leak frontend adapter ONLY, zero semantic invariants):
   - Verifies `IR_sup_range_consistent_impl` & `MA_sup_any_set` & `MA_sup_create_intersect` reach
     named-target Z3 semantic checking (`reached_target_semantic_check == True`) while staying UNSOLVED!
   - Verifies widening index adapter fixes `a.mask[i]` -> `a.mask[i as int]` cleanly without breaking immutability!
5. Strong cheap native screen (bare + mechanical decreases + naive port + compact static rule paste):
   - Confirms BOTH primary executables (`IR_sup_range_consistent_impl`, `MA_sup_any_set`) and >= 2/4 Source roots remain OPEN!
"""

import json
import sys
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_verus.evaluator import (
    TASKS_META,
    TMINUS_DIR,
    evaluate_candidate,
    export_all_source_tasks,
    verify_named_theorem_in_verus,
)
from dual_tree_verus.r7b_engine import (
    PRIMARY_PARENTS,
    diagnose_r7b_draft,
    extract_slots_with_common_adapter,
    reached_target_semantic_check,
)
from dual_tree_verus.run_clock0_5 import audit_source_only_inventory

OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_009_proto9_verus_r7b_paired_fork_source/evidence/r7b_clock0_5_audit.json"


def main():
    print("=" * 88)
    print("ROUND 7B CLOCK 0-5 MIN: DUAL CLIFFS, COMMON FRONTEND PHASE FIXTURES & NATIVE SCREEN")
    print("=" * 88)

    inv = audit_source_only_inventory()
    print(f"Source-only inventory OK: {len(inv['actual_files'])}/6 exact files (Dev NR unopened, Sealed ATMO unopened).")
    manifest = export_all_source_tasks()

    # 1. Replay 4/4 references under --no-cheating
    ref_results = {}
    for name, meta in TASKS_META.items():
        ref_code = meta["ref_file"].read_text(encoding="utf-8")
        res = evaluate_candidate(name, ref_code)
        if not res["accepted"]:
            raise RuntimeError(f"Reference {name} failed: {res}")
        ref_results[name] = {"verified": res["verified"], "errors": res["errors"], "sec": res["verus_elapsed_sec"]}
        print(f"  [REF PASS  ] {name:30s} verified={res['verified']:2d} errors=0 t={res['verus_elapsed_sec']:.3f}s")

    # 2. Replay all named T- cliffs + Compact Static Rule under --no-cheating
    theorems = [
        ("tminus_lost_information_cliff.rs", "lemma_universal_lost_information_cliff"),
        ("tminus_allocator_dual_cliffs.rs", "lemma_allocator_cliff1_lost_pre_carry"),
        ("tminus_allocator_dual_cliffs.rs", "lemma_allocator_cliff2_lost_post_change"),
        ("tminus_allocator_dual_cliffs.rs", "lemma_allocator_compact_static_rule"),
    ]
    thm_results = {}
    for fname, thm in theorems:
        code = (TMINUS_DIR / fname).read_text(encoding="utf-8")
        r = verify_named_theorem_in_verus(code, thm, timeout_sec=20.0)
        if not r["theorem_verified"]:
            raise RuntimeError(f"Theorem {fname}::{thm} FAILED: {r}")
        thm_results[thm] = {"file": fname, "verified": r["verified"], "errors": r["errors"], "sec": r["elapsed_sec"]}
        print(f"  [THM PASS  ] {thm:42s} verified={r['verified']:2d} errors=0 t={r['elapsed_sec']:.3f}s")

    # 3. Positive-control common frontend adapter fixtures (decreases-only + widening `a.mask[i]` test!)
    phase_fixtures = {}
    for name in ("IR_sup_almost_all_keys_agree", "IR_sup_range_consistent_impl", "MA_sup_any_set", "MA_sup_create_intersect"):
        # Empty slot draft passed through common frontend adapter (adds ONLY mechanical decreases!)
        dummy_resp = "<<<SLOT:PROOF_HELPER_ZONE>>>\n<<<END_SLOT>>>"
        if name == "MA_sup_any_set":
            # Also test widening `a.mask[i]` -> `a.mask[i as int]` inside inline proof block!
            dummy_resp = "<<<SLOT:PROOF_SLOT_INLINE_5>>>\nproof { let ghost w = a.mask[i]; }\n<<<END_SLOT>>>"
        adapted = extract_slots_with_common_adapter(name, dummy_resp)
        ev = evaluate_candidate(name, adapted, timeout_sec=15.0)
        admitted = reached_target_semantic_check(name, ev)
        diag = diagnose_r7b_draft(name, adapted, ev)
        phase_fixtures[name] = {
            "accepted": ev["accepted"],
            "reached_target_smt": admitted,
            "verified": ev["verified"],
            "errors": ev["errors"],
            "attempted_functions": ev["attempted_functions"],
            "failed_functions": ev["failed_functions"],
            "repair_regime": diag["repair_regime"],
        }
        print(
            f"  [PHASE FIX ] {name:30s} admitted_smt={str(admitted):5s} accepted={str(ev['accepted']):5s} "
            f"v={ev['verified']:2d} e={ev['errors']:2d} failed={ev['failed_functions']} regime={diag['repair_regime']}"
        )
        if not admitted:
            raise RuntimeError(f"Common frontend phase fixture FAILED to reach named-target SMT on {name}: {ev}")
        if ev["accepted"]:
            raise RuntimeError(f"STOP_SOURCE_NATIVE_SATURATION: mechanical adapter alone solved {name}!")

    # 4. Real Strong Cheap Native Screen (common adapter + mechanical decreases + basic invariants + compact static rule paste!)
    native_ports = {}
    # IronKV naive port with basic loop bounds + cmp_properties
    ir2_native = extract_slots_with_common_adapter(
        "IR_sup_range_consistent_impl",
        "<<<SLOT:LOOP_INV_1>>>\ninvariant self.valid(), n == self.lows.keys@.len(), 0 <= i <= n, 0 <= cur_owner < n, decreases n - i,\n<<<END_SLOT>>>\n"
        "<<<SLOT:LOOP_INV_2>>>\ninvariant self.valid(), n == self.lows.keys@.len(), 0 <= i <= n, 0 <= cur_owner < n, decreases n - i,\n<<<END_SLOT>>>\n"
        "<<<SLOT:PROOF_SLOT_INLINE_1>>>\nproof { K::cmp_properties(); }\n<<<END_SLOT>>>",
    )
    ev_ir2_nat = evaluate_candidate("IR_sup_range_consistent_impl", ir2_native, timeout_sec=12.0)
    native_ports["IR_sup_range_consistent_impl"] = {"accepted": ev_ir2_nat["accepted"], "verified": ev_ir2_nat["verified"], "errors": ev_ir2_nat["errors"]}

    # Allocator static-rule paste control: pastes AND invokes the full proved `lemma_allocator_compact_static_rule`!
    dual_cliff_src = (TMINUS_DIR / "tminus_allocator_dual_cliffs.rs").read_text(encoding="utf-8")
    m_rule_start = dual_cliff_src.find("pub open spec fn has_raw_change_in")
    m_rule_end = dual_cliff_src.find("/// Cliff 1:")
    ma_static_rule_body = dual_cliff_src[m_rule_start:m_rule_end].strip()
    ma_static_call_inline = (
        "proof {\n"
        "    if sup_hi <= q {\n"
        "        lemma_allocator_compact_static_rule(self.mask, sup_lo as int, sup_hi as int, q as int);\n"
        "    }\n"
        "}"
    )
    ma1_native = extract_slots_with_common_adapter(
        "MA_sup_any_set",
        "<<<SLOT:MAT_INV>>>\ninvariant sup_lo <= sup_hi <= 512, 0 <= q <= 512, cur == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, (q as int) - 1), decreases 512 - q,\n<<<END_SLOT>>>\n"
        f"<<<SLOT:PROOF_SLOT_INLINE_4>>>\n{ma_static_call_inline}\n<<<END_SLOT>>>\n"
        "<<<SLOT:ANY_INV>>>\ninvariant sup_lo <= sup_hi <= 512, 0 <= i <= 8, decreases 8 - i,\n<<<END_SLOT>>>\n"
        f"<<<SLOT:TRAILING_HELPERS>>>\n{ma_static_rule_body}\n<<<END_SLOT>>>",
    )
    ev_ma1_nat = evaluate_candidate("MA_sup_any_set", ma1_native, timeout_sec=15.0)
    native_ports["MA_sup_any_set"] = {
        "accepted": ev_ma1_nat["accepted"], "verified": ev_ma1_nat["verified"], "errors": ev_ma1_nat["errors"],
        "static_rule_verified": "lemma_allocator_compact_static_rule" in ev_ma1_nat["verified_functions"],
    }

    ma2_native = extract_slots_with_common_adapter(
        "MA_sup_create_intersect",
        "<<<SLOT:MAT_INV>>>\ninvariant sup_lo <= sup_hi <= 512, 0 <= q <= 512, cur == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, (q as int) - 1), decreases 512 - q,\n<<<END_SLOT>>>\n"
        "<<<SLOT:INT_INV>>>\ninvariant sup_lo <= sup_hi <= 512, 0 <= i <= 8, forall|q: int| 0 <= q < 512 ==> raw_bit(a.mask, q) == sup_bit_rec(self.mask, sup_lo as int, sup_hi as int, q), decreases 8 - i,\n<<<END_SLOT>>>",
    )
    ev_ma2_nat = evaluate_candidate("MA_sup_create_intersect", ma2_native, timeout_sec=15.0)
    native_ports["MA_sup_create_intersect"] = {"accepted": ev_ma2_nat["accepted"], "verified": ev_ma2_nat["verified"], "errors": ev_ma2_nat["errors"]}

    ir1_native = extract_slots_with_common_adapter(
        "IR_sup_almost_all_keys_agree",
        "<<<SLOT:TARGET_PROOF_BODY>>>\nK::cmp_properties();\n<<<END_SLOT>>>",
    )
    ev_ir1_nat = evaluate_candidate("IR_sup_almost_all_keys_agree", ir1_native, timeout_sec=12.0)
    native_ports["IR_sup_almost_all_keys_agree"] = {"accepted": ev_ir1_nat["accepted"], "verified": ev_ir1_nat["verified"], "errors": ev_ir1_nat["errors"]}

    for k, nv in native_ports.items():
        print(f"  [NAT SCREEN] {k:30s} accepted={str(nv['accepted']):5s} v={nv['verified']:2d} e={nv['errors']:2d}")

    open_count = sum(1 for k in TASKS_META if (not phase_fixtures[k]["accepted"]) and (not native_ports[k]["accepted"]))
    prim_open = all((not phase_fixtures[p]["accepted"]) and (not native_ports[p]["accepted"]) for p in PRIMARY_PARENTS)
    if open_count < 2 or not prim_open:
        raise RuntimeError(f"Clock 0-5 STOP_SOURCE_NATIVE_SATURATION: open={open_count}, prim_open={prim_open}, native={native_ports}")

    print(f"\n>>> ROUND 7B CLOCK 0-5: PASSED 100% (4/4 refs, 4/4 named cliffs/static rule, 4/4 phase fixtures SMT-admitted, {open_count}/4 OPEN after native screen!)")
    out = {
        "source_inventory": inv,
        "manifest": manifest,
        "references": ref_results,
        "named_theorems": thm_results,
        "phase_fixtures": phase_fixtures,
        "native_screen": native_ports,
        "open_roots": open_count,
        "clock0_5_verdict": "PASS",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved ledger to {OUT_PATH}")


if __name__ == "__main__":
    main()
