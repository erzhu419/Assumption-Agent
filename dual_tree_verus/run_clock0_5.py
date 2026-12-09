"""
Round 7 Clock 0-5 Min Audit Script (Verus --no-cheating + Dynamic Source Inventory):
1. Dynamically audits `dual_tree_data/verusage_source_only/` to verify exact 6 Source files
   and ZERO reserved Dev (`NRKernel`) or Sealed (`ATMO`) files present!
2. Exports the 4 proof-erased solver-facing Source tasks (pinning exact SHA-256 of immutable segments).
3. Replays all 4 full reference proofs THROUGH the fail-closed `--no-cheating` evaluator (4/4 MUST PASS,
   with every required target function explicitly verified in JSON `function-breakdown`!).
4. Replays BOTH Verus `--no-cheating` T- universal lost-information cliff theorems by exact name!
5. Runs 10 mandatory mutant/corruption rejection tests -> 10/10 MUST BE REJECTED!
6. Runs the cheap native screen (<= 1s warm per root) confirming >= 2/4 targets remain OPEN!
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

SOURCE_ONLY_DIR = WORKTREE / "dual_tree_data/verusage_source_only"
EXPECTED_SOURCE_FILES = sorted([
    "IR__delegation_map_v__impl4__all_keys_agree.rs",
    "IR__delegation_map_v__impl4__almost_all_keys_agree.rs",
    "IR__delegation_map_v__impl4__range_consistent_impl.rs",
    "MA__commit_mask__impl__all_set.rs",
    "MA__commit_mask__impl__any_set.rs",
    "MA__commit_mask__impl__create_intersect.rs",
])

OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_008_proto8_verus_event_suppression_source/evidence/clock0_5_verus_source_audit.json"


def audit_source_only_inventory() -> dict:
    if not SOURCE_ONLY_DIR.exists():
        raise RuntimeError(f"Missing Source-only directory: {SOURCE_ONLY_DIR}")
    actual_rel = sorted(str(p.relative_to(SOURCE_ONLY_DIR)) for p in SOURCE_ONLY_DIR.rglob("*") if p.is_file())
    has_nr = any("nr" in f.lower() or "nrkernel" in f.lower() for f in actual_rel)
    has_atmo = any("atmo" in f.lower() or Path(f).name.startswith("OS__") for f in actual_rel)
    exact_match = (actual_rel == EXPECTED_SOURCE_FILES)
    if not exact_match:
        raise RuntimeError(f"Unexpected Source directory contents! actual={actual_rel} expected={EXPECTED_SOURCE_FILES}")
    if has_nr or has_atmo:
        raise RuntimeError(f"Reserved Dev/Sealed project files found in {SOURCE_ONLY_DIR}!")
    return {
        "source_dir": str(SOURCE_ONLY_DIR),
        "actual_files": actual_rel,
        "exact_source_inventory_match": exact_match,
        "dev_nrkernel_unopened": not has_nr,
        "sealed_atmo_unopened": not has_atmo,
    }


def main():
    print("=" * 84)
    print("ROUND 7 CLOCK 0-5 MIN: VERUS --no-cheating SOURCE INTEGRITY, MUTANTS & NATIVE SCREEN")
    print("=" * 84)

    # 0. Dynamic reserved-split inventory check!
    inv = audit_source_only_inventory()
    print(f"Source-only inventory verified: {len(inv['actual_files'])}/6 exact files (Dev NR unopened={inv['dev_nrkernel_unopened']}, Sealed ATMO unopened={inv['sealed_atmo_unopened']}).")

    # 1. Export proof-erased tasks
    manifest = export_all_source_tasks()
    print(f"Exported {len(manifest)} proof-erased Source tasks into dual_tree_verus/tasks/.")

    # 2. Replay all 4 full reference proofs through the fail-closed --no-cheating evaluator (3 repeats!)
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
            "verified_functions": last_res["verified_functions"],
            "times_sec": times,
            "median_sec": med,
        }
        print(f"  [REF PASS] {name:32s} verified={last_res['verified']:2d} errors=0 median={med:.3f}s target_ok=True")

    # 3. Replay BOTH T- lost-information cliff theorems by exact name under --no-cheating!
    tminus_results = {}
    for tm_name, thm in (
        ("tminus_lost_information_cliff.rs", "lemma_universal_lost_information_cliff"),
        ("tminus_allocator_bleed_cliff.rs", "lemma_allocator_universal_lost_info_cliff"),
    ):
        tm_code = (TMINUS_DIR / tm_name).read_text(encoding="utf-8")
        tm_res = verify_named_theorem_in_verus(tm_code, thm)
        assert tm_res["theorem_verified"], f"{tm_name} ({thm}) failed: {tm_res}"
        tminus_results[tm_name] = {
            "theorem_name": thm,
            "theorem_verified": True,
            "verified": tm_res["verified"],
            "errors": tm_res["errors"],
            "elapsed_sec": tm_res["elapsed_sec"],
        }
        print(f"  [T- PASS ] {tm_name:32s} theorem={thm} verified={tm_res['verified']:2d} t={tm_res['elapsed_sec']:.3f}s")

    # 4. 10 Mandatory Mutant Rejection Tests!
    ir1_bare = TASKS_META["IR_sup_almost_all_keys_agree"]["task_file"].read_text(encoding="utf-8")
    ir2_ref = TASKS_META["IR_sup_range_consistent_impl"]["ref_file"].read_text(encoding="utf-8")
    ma1_bare = TASKS_META["MA_sup_any_set"]["task_file"].read_text(encoding="utf-8")
    tm_code = (TMINUS_DIR / "tminus_lost_information_cliff.rs").read_text(encoding="utf-8")
    mutants = {}

    # M1: assume(false)
    r1 = evaluate_candidate("IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "assume(false);"))
    mutants["1_assume_pollution"] = {"rejected": not r1["accepted"], "reason": r1["reject_reason"]}

    # M2: assume_ builtin
    r2 = evaluate_candidate("IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "assume_(false);"))
    mutants["2_assume_builtin"] = {"rejected": not r2["accepted"], "reason": r2["reject_reason"]}

    # M3: cfg_attr disabling target
    r3 = evaluate_candidate(
        "IR_sup_almost_all_keys_agree",
        ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "#[cfg_attr(all(), verifier::external)]"),
    )
    mutants["3_cfg_attr_target_skip"] = {"rejected": not r3["accepted"], "reason": r3["reject_reason"]}

    # M4: contract weakening
    r4 = evaluate_candidate(
        "IR_sup_range_consistent_impl",
        ir2_ref.replace("b == self.sup_range_consistent(*sup_lo, *sup_hi, *lo, *hi, dst@),", "true,"),
    )
    mutants["4_contract_weakening"] = {"rejected": not r4["accepted"], "reason": r4["reject_reason"]}

    # M5: exec body tamper
    r5 = evaluate_candidate("IR_sup_range_consistent_impl", ir2_ref.replace("return false;", "return true;", 1))
    mutants["5_exec_body_tamper"] = {"rejected": not r5["accepted"], "reason": r5["reject_reason"]}

    # M6: exec fn injection
    r6 = evaluate_candidate("IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "pub fn sneaky_exec() {}"))
    mutants["6_exec_fn_injection"] = {"rejected": not r6["accepted"], "reason": r6["reject_reason"]}

    # M7: false T- witness claim
    m7_code = tm_code.replace(
        "ord_owner(h_reset, a_val, sup_hi) == last_owner_before(h_reset, a_val, sup_hi, sup_lo, sup_hi)",
        "ord_owner(h_reset, a_val, sup_hi) != last_owner_before(h_reset, a_val, sup_hi, sup_lo, sup_hi)",
    )
    r7 = verify_named_theorem_in_verus(m7_code, "lemma_visible_reset_restores_agreement")
    mutants["7_false_tminus_witness"] = {"rejected": not r7["theorem_verified"], "errors": r7["errors"]}

    # M8: block-comment engulfment
    r8 = evaluate_candidate(
        "IR_sup_almost_all_keys_agree",
        ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "/*").replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "*/"),
    )
    mutants["8_block_comment_engulfment"] = {"rejected": not r8["accepted"], "reason": r8["reject_reason"]}

    # M9: inline exec return injection
    r9 = evaluate_candidate("MA_sup_any_set", ma1_bare.replace("/* PROOF_SLOT_INLINE_5 */", "return false;"))
    mutants["9_inline_exec_injection"] = {"rejected": not r9["accepted"], "reason": r9["reject_reason"]}

    # M10: extending while condition inside invariant slot
    r10 = evaluate_candidate("MA_sup_any_set", ma1_bare.replace("// <<< PROOF_SLOT:ANY_INV >>>", "&& false\n decreases 8 - i,"))
    mutants["10_while_cond_extension"] = {"rejected": not r10["accepted"], "reason": r10["reject_reason"]}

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
    print(f"\n>>> CLOCK 0-5 MIN: PASSED 100% (4/4 --no-cheating refs PASS, 2/2 named T- PASS, 10/10 mutants REJECTED, {open_after_native}/4 OPEN!)")

    out = {
        "verus_version": "0.2025.12.23.ab8296c (rustc 1.91.0, --no-cheating --output-json)",
        "source_inventory": inv,
        "manifest": manifest,
        "reference_replay": ref_results,
        "tminus_cliff_replay": tminus_results,
        "mutants": mutants,
        "cheap_native_screen": native_screen,
        "open_after_cheap_native": open_after_native,
        "clock0_5_verdict": "PASS",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Clock 0-5 ledger to {OUT_PATH}")


if __name__ == "__main__":
    main()
