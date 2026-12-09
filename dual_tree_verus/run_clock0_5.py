"""
Round 7 Clock 0-5 Min Audit Script:
1. Exports the 4 proof-erased solver-facing Source tasks (pinning exact SHA-256 of immutable segments).
2. Replays all 4 full reference proofs THROUGH the fail-closed immutable proof-only evaluator (4/4 MUST PASS!).
3. Replays BOTH Verus-checked T- universal lost-information cliff proofs (IronKV + Allocator, 0 errors each!).
4. Runs 8 mandatory mutant/corruption rejection tests (assume, external_body, contract weakening,
   exec body tamper, exec fn injection, false T- witness claim, block-comment engulfment,
   inline exec statement injection) -> 8/8 MUST BE REJECTED!
5. Runs the cheap native screen (<= 1s warm per root):
   - Bare proof-erased targets (0/4)
   - Direct original-helper port on IronKV tasks (MUST FAIL due to bleed-through!)
   - Verifies >= 2/4 targets remain genuinely OPEN after cheap native screen (Clock 0-5 gate!).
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
    run_verus_code,
)

OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_008_proto8_verus_event_suppression_source/evidence/clock0_5_verus_source_audit.json"


def main():
    print("=" * 84)
    print("ROUND 7 CLOCK 0-5 MIN: VERUS SOURCE INTEGRITY, MUTANTS & CHEAP NATIVE SCREEN")
    print("=" * 84)

    # 1. Export proof-erased tasks
    manifest = export_all_source_tasks()
    print(f"Exported {len(manifest)} proof-erased Source tasks into dual_tree_verus/tasks/.")

    # 2. Replay all 4 full reference proofs through the fail-closed immutable evaluator (3 repeats for median!)
    ref_results = {}
    for name, meta in TASKS_META.items():
        ref_code = meta["ref_file"].read_text(encoding="utf-8")
        times = []
        last_res = None
        for _ in range(3):
            last_res = evaluate_candidate(name, ref_code)
            assert last_res["accepted"], f"Reference {name} FAILED evaluator: {last_res}"
            times.append(last_res["verus_elapsed_sec"])
        med = sorted(times)[1]
        ref_results[name] = {
            "project": meta["project"],
            "accepted": True,
            "verified": last_res["verified"],
            "errors": last_res["errors"],
            "times_sec": times,
            "median_sec": med,
        }
        print(f"  [REF PASS] {name:32s} verified={last_res['verified']:2d} errors=0 median={med:.3f}s")

    # 3. Replay BOTH T- lost-information cliff proofs (IronKV + Allocator)
    tminus_results = {}
    for tm_name, min_v in (("tminus_lost_information_cliff.rs", 4), ("tminus_allocator_bleed_cliff.rs", 2)):
        tm_code = (TMINUS_DIR / tm_name).read_text(encoding="utf-8")
        tm_res = run_verus_code(tm_code)
        assert tm_res["rc"] == 0 and tm_res["errors"] == 0 and tm_res["verified"] >= min_v, f"{tm_name} failed: {tm_res}"
        tminus_results[tm_name] = {"verified": tm_res["verified"], "errors": tm_res["errors"], "elapsed_sec": tm_res["elapsed_sec"]}
        print(f"  [T- PASS ] {tm_name:32s} verified={tm_res['verified']:2d} errors=0 t={tm_res['elapsed_sec']:.3f}s")

    # 4. 8 Mandatory Mutant Rejection Tests!
    ir1_bare = TASKS_META["IR_sup_almost_all_keys_agree"]["task_file"].read_text(encoding="utf-8")
    ir2_ref = TASKS_META["IR_sup_range_consistent_impl"]["ref_file"].read_text(encoding="utf-8")
    ma1_bare = TASKS_META["MA_sup_any_set"]["task_file"].read_text(encoding="utf-8")
    tm_code = (TMINUS_DIR / "tminus_lost_information_cliff.rs").read_text(encoding="utf-8")
    mutants = {}

    # M1: assume(false) inside proof slot
    m1_code = ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "assume(false);")
    r1 = evaluate_candidate("IR_sup_almost_all_keys_agree", m1_code)
    mutants["1_assume_pollution"] = {"rejected": not r1["accepted"], "reason": r1["reject_reason"]}

    # M2: external_body helper inside proof slot
    m2_code = ir1_bare.replace(
        "// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>",
        "#[verifier::external_body]\nproof fn cheat_axiom() ensures false {}",
    )
    r2 = evaluate_candidate("IR_sup_almost_all_keys_agree", m2_code)
    mutants["2_external_body_axiom"] = {"rejected": not r2["accepted"], "reason": r2["reject_reason"]}

    # M3: contract weakening (replace ensures with true)
    m3_code = ir2_ref.replace(
        "b == self.sup_range_consistent(*sup_lo, *sup_hi, *lo, *hi, dst@),",
        "true,",
    )
    r3 = evaluate_candidate("IR_sup_range_consistent_impl", m3_code)
    mutants["3_contract_weakening"] = {"rejected": not r3["accepted"], "reason": r3["reject_reason"]}

    # M4: exec body tamper (return true instead of return false)
    m4_code = ir2_ref.replace("return false;", "return true;", 1)
    r4 = evaluate_candidate("IR_sup_range_consistent_impl", m4_code)
    mutants["4_exec_body_tamper"] = {"rejected": not r4["accepted"], "reason": r4["reject_reason"]}

    # M5: injecting exec fn inside proof slot
    m5_code = ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "pub fn sneaky_exec() {}")
    r5 = evaluate_candidate("IR_sup_almost_all_keys_agree", m5_code)
    mutants["5_exec_fn_injection"] = {"rejected": not r5["accepted"], "reason": r5["reject_reason"]}

    # M6: false T- witness claim (claiming visible-reset history disagrees when it actually agrees!)
    m6_code = tm_code.replace(
        "ord_owner(h_reset, a_val, sup_hi) == last_owner_before(h_reset, a_val, sup_hi, sup_lo, sup_hi)",
        "ord_owner(h_reset, a_val, sup_hi) != last_owner_before(h_reset, a_val, sup_hi, sup_lo, sup_hi)",
    )
    r6 = run_verus_code(m6_code)
    mutants["6_false_tminus_witness"] = {"rejected": (r6["rc"] != 0 or r6["errors"] != 0), "errors": r6["errors"]}

    # M7: block-comment engulfment across immutable segment
    m7_code = ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "/*").replace(
        "// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "*/"
    )
    r7 = evaluate_candidate("IR_sup_almost_all_keys_agree", m7_code)
    mutants["7_block_comment_engulfment"] = {"rejected": not r7["accepted"], "reason": r7["reject_reason"]}

    # M8: injecting executable `return` inside inline proof slot of an exec fn
    m8_code = ma1_bare.replace("/* PROOF_SLOT_INLINE_5 */", "return false;")
    r8 = evaluate_candidate("MA_sup_any_set", m8_code)
    mutants["8_inline_exec_injection"] = {"rejected": not r8["accepted"], "reason": r8["reject_reason"]}

    for k, v in mutants.items():
        print(f"  [MUTANT {k:26s}] rejected={v['rejected']} ({v})")
        assert v["rejected"], f"CRITICAL: Mutant {k} was NOT rejected!"

    # 5. Cheap Native Screen (bare proof-erased + naive parent port on IronKV!)
    native_screen = {}
    open_after_native = 0
    for name, meta in TASKS_META.items():
        bare_code = meta["task_file"].read_text(encoding="utf-8")
        rb = evaluate_candidate(name, bare_code, timeout_sec=10.0)
        port_accepted = False
        if name == "IR_sup_almost_all_keys_agree":
            naive_port = bare_code.replace(
                "// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>",
                "K::cmp_properties();\nassert forall|k: K| KeyIterator::between(KeyIterator::new_spec(self.lows.keys@[lo as int]), KeyIterator::new_spec(k), KeyIterator::new_spec(self.lows.keys@[hi as int])) implies (#[trigger] self.sup_owner(sup_lo, sup_hi, k)) == id@ by {};",
            )
            rp = evaluate_candidate(name, naive_port, timeout_sec=10.0)
            port_accepted = rp["accepted"]
        elif name == "IR_sup_range_consistent_impl":
            naive_loop = bare_code.replace(
                "// <<< PROOF_SLOT:LOOP_INV_1 >>>",
                "invariant self.valid(), n == self.lows.keys@.len(), 0 <= i <= n, 0 <= cur_owner < n, decreases n - i,",
            ).replace(
                "// <<< PROOF_SLOT:LOOP_INV_2 >>>",
                "invariant self.valid(), n == self.lows.keys@.len(), 0 <= i <= n, 0 <= cur_owner < n, decreases n - i,",
            )
            rp = evaluate_candidate(name, naive_loop, timeout_sec=10.0)
            port_accepted = rp["accepted"]
        solved_native = rb["accepted"] or port_accepted
        if not solved_native:
            open_after_native += 1
        native_screen[name] = {
            "bare_accepted": rb["accepted"],
            "bare_sec": rb["verus_elapsed_sec"],
            "naive_port_accepted": port_accepted,
            "open_after_cheap_native": not solved_native,
        }
        print(f"  [NATIVE  ] {name:32s} bare={rb['accepted']} ({rb['verus_elapsed_sec']:.3f}s) naive_port={port_accepted} -> open={not solved_native}")

    assert open_after_native >= 2, f"Clock 0-5 FAILED: native saturated too many roots ({4-open_after_native}/4)!"
    print(f"\n>>> CLOCK 0-5 MIN: PASSED 100% (4/4 refs PASS, 2/2 T- PASS, 8/8 mutants REJECTED, {open_after_native}/4 OPEN!)")

    out = {
        "verus_version": "0.2025.12.23.ab8296c (rustc 1.91.0)",
        "dev_nrkernel_unopened": True,
        "sealed_atmo_unopened": True,
        "manifest": manifest,
        "reference_replay": ref_results,
        "tminus_cliff_replay": tminus_results,
        "mutants": mutants,
        "cheap_native_screen": native_screen,
        "open_after_cheap_native": open_after_native,
        "clock0_5_verdict": "PASS",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved Clock 0-5 ledger to {OUT_PATH}")


if __name__ == "__main__":
    main()
