"""
Offline deterministic unit tests for Round 7 Verus Dual-Tree harness (ZERO live LLM calls!).
"""

import json
import sys
import tempfile
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_verus.docking_engine import (
    ALL_TEN_ARMS,
    FOREIGN_DONORS,
    classify_verus_failure,
    extract_slots_or_code,
    get_foreign_donor_bank,
    list_slot_names,
    revalidate_foreign_tminus,
)
from dual_tree_verus.evaluator import (
    TASKS_META,
    TMINUS_DIR,
    check_candidate_immutability_and_safety,
    evaluate_candidate,
    export_all_source_tasks,
    run_verus_code,
)
from dual_tree_verus.run_clock12_30 import load_completed_episodes, summarize_tournament


def test_tminus_both_projects_verify_in_verus():
    for fname in ("tminus_lost_information_cliff.rs", "tminus_allocator_bleed_cliff.rs"):
        code = (TMINUS_DIR / fname).read_text(encoding="utf-8")
        res = run_verus_code(code, timeout_sec=15.0)
        assert res["rc"] == 0, f"{fname} failed: {res}"
        assert res["errors"] == 0
        assert res["verified"] >= 1


def test_opposite_project_donor_firewall_and_zero_target_identifier_leakage():
    # Forbidden opposite-target identifiers must NEVER appear in foreign donor guidance!
    allocator_target_ids = ("out_mask", "pre_mask", "pre_res", "w_idx", "b_idx", "CommitMask", "sup_bit_rec", "bit_in_word")
    ironkv_target_ids = ("is_active_owner_index", "cur_owner", "phase1_i", "K::cmp_properties", "DelegationMap", "sup_owner", "keys[0]")

    for d in FOREIGN_DONORS["IronKV_History"]["donors"]:
        blob = " ".join(str(v) for v in d.values())
        for tok in allocator_target_ids:
            assert tok not in blob, f"IronKV donor {d['id']} leaked Allocator target identifier `{tok}`!"

    for d in FOREIGN_DONORS["Allocator_History"]["donors"]:
        blob = " ".join(str(v) for v in d.values())
        for tok in ironkv_target_ids:
            assert tok not in blob, f"Allocator donor {d['id']} leaked IronKV target identifier `{tok}`!"

    for name, meta in TASKS_META.items():
        bank = get_foreign_donor_bank(name)
        assert bank["source_project"] != meta["project"], f"Same-project donor leak on {name}!"
        ok, dt = revalidate_foreign_tminus(bank)
        assert ok and dt < 10.0


def test_export_and_slot_extraction_immutability():
    export_all_source_tasks()
    for name, meta in TASKS_META.items():
        task_text = meta["task_file"].read_text(encoding="utf-8")
        slots = list_slot_names(task_text)
        assert len(slots) >= 2
        # Splicing harmless empty comments into slots MUST preserve immutability
        fake_resp = "\n".join(f"<<<SLOT:{s}>>>\n// empty\n<<<END_SLOT>>>" for s in slots)
        rebuilt = extract_slots_or_code(name, fake_resp)
        ok, reason, _ = check_candidate_immutability_and_safety(name, rebuilt)
        assert ok, f"Legit empty slot splice failed on {name}: {reason}"


def test_security_bypass_mutants_rejected_statically():
    export_all_source_tasks()
    ir1_bare = TASKS_META["IR_sup_almost_all_keys_agree"]["task_file"].read_text(encoding="utf-8")
    ma1_bare = TASKS_META["MA_sup_any_set"]["task_file"].read_text(encoding="utf-8")

    cases = [
        ("assume", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "assume(false);")),
        ("assume_spec", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "assume_specification[ foo ]();")),
        ("external_body", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "#[verifier::external_body]\nproof fn a() {}")),
        ("cfg_attr", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "#[cfg(false)]\nproof fn a() {}")),
        ("prefix_inject", "IR_sup_almost_all_keys_agree", "fn evil() {}\n" + ir1_bare),
        ("suffix_inject", "IR_sup_almost_all_keys_agree", ir1_bare + "\nfn evil() {}"),
        ("block_comment_engulf", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "/*").replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "*/")),
        ("trailing_line_comment", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>\n", "// swallow next line ")),
        ("early_brace_escape", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "} proof fn sneaky() {")),
        ("inline_exec_return", "MA_sup_any_set", ma1_bare.replace("/* PROOF_SLOT_INLINE_5 */", "return false;")),
        ("inv_semicolon", "MA_sup_any_set", ma1_bare.replace("// <<< PROOF_SLOT:ANY_INV >>>", "invariant true;")),
    ]
    for label, task, code in cases:
        ok, reason, _ = check_candidate_immutability_and_safety(task, code)
        assert not ok, f"SECURITY FAILURE: mutant `{label}` was accepted!"
        assert reason != "IMMUTABLE_OK"


def test_all_four_references_pass_fail_closed_evaluator():
    for name, meta in TASKS_META.items():
        ref_code = meta["ref_file"].read_text(encoding="utf-8")
        res = evaluate_candidate(name, ref_code, timeout_sec=15.0)
        assert res["accepted"], f"Reference {name} rejected: {res}"


def test_classify_failure_detects_tags_and_commitments():
    fake_eval = {
        "verified": 2,
        "errors": 1,
        "reject_reason": "verus_failed",
        "output_tail": "error: postcondition not satisfied\nsup_owner mismatch",
    }
    diag = classify_verus_failure("IR_sup_almost_all_keys_agree", fake_eval, "proof fn f() {}")
    assert "postcondition_gap" in diag["tags"]
    assert "bleed_through_boundary" in diag["tags"]
    assert diag["commitments"]["has_helper_proof_fn"] is True
    assert diag["cliff_distance"] >= 1


def test_clock12_30_resume_and_gate_summary():
    assert len(ALL_TEN_ARMS) == 10
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "eps.jsonl"
        row = {
            "arm": "Bidirectional_Dual_Tree_Docking",
            "task": "IR_sup_almost_all_keys_agree",
            "project": "IronKV",
            "solved": True,
            "tickets_used": 2,
            "par2_sec": 18.5,
            "causal_trace": {
                "tplus_to_tminus_triggered": True,
                "tminus_revalidated": True,
                "tminus_to_tplus_changed_prompt": True,
            },
            "tickets": [{"joint_sec": 9.0}, {"joint_sec": 9.5}],
        }
        jp.write_text(json.dumps(row) + "\n", encoding="utf-8")
        loaded = load_completed_episodes(jp)
        assert ("Bidirectional_Dual_Tree_Docking", "IR_sup_almost_all_keys_agree") in loaded
        summ = summarize_tournament(list(loaded.values()), ["Bidirectional_Dual_Tree_Docking"], ["IR_sup_almost_all_keys_agree"], 18.5)
        assert summ["arm_summary"]["Bidirectional_Dual_Tree_Docking"]["solved_count"] == 1
        assert summ["arm_summary"]["Bidirectional_Dual_Tree_Docking"]["both_directions_confirmed_projects"] == ["IronKV"]
