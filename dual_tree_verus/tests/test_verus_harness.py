"""
Offline deterministic unit & security regression tests for Round 7 Verus Dual-Tree harness
(ZERO live LLM calls!). Covers all 12 Codex P0 + 4 P1 regressions.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

import dual_tree_verus.docking_engine as de
from dual_tree_verus.docking_engine import (
    ALL_TEN_ARMS,
    FOREIGN_DONORS,
    check_target_suppression_premises,
    classify_verus_failure,
    extract_slots_or_code,
    get_foreign_donor_bank,
    list_slot_names,
    revalidate_foreign_tminus,
    run_two_ticket_episode,
)
from dual_tree_verus.evaluator import (
    TASKS_META,
    TMINUS_DIR,
    check_candidate_immutability_and_safety,
    evaluate_candidate,
    export_all_source_tasks,
    verify_named_theorem_in_verus,
)
from dual_tree_verus.run_clock12_30 import (
    append_jsonl_locked,
    canonicalize_unique_accounts,
    compute_run_manifest_sha256,
    load_completed_episodes,
    repair_torn_jsonl_tail,
    summarize_tournament,
)


def test_tminus_both_projects_verify_named_theorems_no_cheating():
    cases = [
        ("tminus_lost_information_cliff.rs", "lemma_universal_lost_information_cliff"),
        ("tminus_allocator_bleed_cliff.rs", "lemma_allocator_universal_lost_info_cliff"),
    ]
    for fname, thm in cases:
        code = (TMINUS_DIR / fname).read_text(encoding="utf-8")
        res = verify_named_theorem_in_verus(code, thm, timeout_sec=15.0)
        assert res["theorem_verified"], f"{fname} named theorem {thm} failed: {res}"
        assert res["entire_crate"] is True
        assert res["errors"] == 0
        # Non-existent theorem name MUST fail closed!
        bad = verify_named_theorem_in_verus(code, "lemma_nonexistent_fake", timeout_sec=15.0)
        assert not bad["theorem_verified"]


def test_opposite_project_donor_firewall_and_zero_target_identifier_leakage():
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
        prem_ok, prem_detail = check_target_suppression_premises(name)
        assert prem_ok is True and prem_detail["target_law_ok"] and prem_detail["distinguishing_witness_ok"]
        ok, dt, thm = revalidate_foreign_tminus(bank)
        assert ok and dt < 10.0 and thm == bank["tminus_theorem_name"]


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
        # Malformed prose without slot blocks or `verus!` MUST return empty string (never bare task!)
        assert extract_slots_or_code(name, "Sorry, I cannot complete this proof.") == ""


def test_security_bypass_mutants_rejected_statically():
    export_all_source_tasks()
    ir1_bare = TASKS_META["IR_sup_almost_all_keys_agree"]["task_file"].read_text(encoding="utf-8")
    ma1_bare = TASKS_META["MA_sup_any_set"]["task_file"].read_text(encoding="utf-8")

    cases = [
        ("assume", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "assume(false);")),
        ("assume_builtin", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "assume_(false);")),
        ("assume_spec", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "assume_specification[ foo ]();")),
        ("use_alias", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "use vstd::pervasive::assume as ok;")),
        ("external_body", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "#[verifier::external_body]\nproof fn a() {}")),
        ("cfg_attr", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "#[cfg_attr(all(), verifier::external)]")),
        ("spaced_include_macro", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "include ! (foo);")),
        ("raw_string", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", 'r#"hack"#')),
        ("prefix_inject", "IR_sup_almost_all_keys_agree", "fn evil() {}\n" + ir1_bare),
        ("suffix_inject", "IR_sup_almost_all_keys_agree", ir1_bare + "\nfn evil() {}"),
        ("block_comment_engulf", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "/*").replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "*/")),
        ("trailing_line_comment", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>\n", "// swallow next line ")),
        ("early_brace_escape", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:TARGET_PROOF_BODY >>>", "} proof fn sneaky() {")),
        ("while_cond_extend", "MA_sup_any_set", ma1_bare.replace("// <<< PROOF_SLOT:ANY_INV >>>", "&& false\ndecreases 8 - i,")),
        ("inline_exec_return", "MA_sup_any_set", ma1_bare.replace("/* PROOF_SLOT_INLINE_5 */", "return false;")),
        ("inv_semicolon", "MA_sup_any_set", ma1_bare.replace("// <<< PROOF_SLOT:ANY_INV >>>", "invariant true;")),
        ("helper_non_proof_item", "IR_sup_almost_all_keys_agree", ir1_bare.replace("// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>", "const X: usize = 1;")),
    ]
    for label, task, code in cases:
        ok, reason, _ = check_candidate_immutability_and_safety(task, code)
        assert not ok, f"SECURITY FAILURE: mutant `{label}` was accepted!"
        assert reason != "IMMUTABLE_OK"


def test_all_four_references_pass_fail_closed_no_cheating_evaluator():
    for name, meta in TASKS_META.items():
        ref_code = meta["ref_file"].read_text(encoding="utf-8")
        res = evaluate_candidate(name, ref_code, timeout_sec=15.0)
        assert res["accepted"], f"Reference {name} rejected: {res}"
        for req_fn in meta["required_verified_fns"]:
            assert req_fn in res["verified_functions"], f"Missing required fn {req_fn} in {name}"


def test_fail_closed_tminus_fallback_and_monotonic_cap_in_memory(monkeypatch):
    # Force T- revalidation failure and verify BOTH Mask_Tplus_to_Tminus and Bidirectional_Dual_Tree_Docking fall back!
    monkeypatch.setattr(de, "revalidate_foreign_tminus", lambda bank, timeout_sec=10.0: (False, 0.05, "fake_thm"))
    seen_prompts = []

    def stub_prop(prompt, acct, model="m", effort="low", timeout_sec=10.0):
        seen_prompts.append(prompt)
        return {
            "ok": True, "rc": 0, "timed_out": False, "proposal_sec": 0.05,
            "prompt_bytes": len(prompt), "response_bytes": 10,
            "response_text": "<<<SLOT:TARGET_PROOF_BODY>>>\n// empty\n<<<END_SLOT>>>",
            "stderr_tail": "",
        }

    for arm in ("Mask_Tplus_to_Tminus", "Bidirectional_Dual_Tree_Docking"):
        seen_prompts.clear()
        ep = run_two_ticket_episode(arm, "IR_sup_almost_all_keys_agree", "/tmp", per_ticket_cap_sec=15.0, proposal_fn=stub_prop)
        assert ep["causal_trace"]["tminus_revalidated"] is False
        assert ep["causal_trace"]["tminus_to_tplus_changed_prompt"] is False
        assert "MACHINE-VERIFIED WITNESS" not in seen_prompts[1]

    # Verify timeout stage recording when proposal times out
    def timeout_prop(prompt, acct, model="m", effort="low", timeout_sec=10.0):
        return {
            "ok": False, "rc": -1, "timed_out": True, "proposal_sec": timeout_sec,
            "prompt_bytes": len(prompt), "response_bytes": 0, "response_text": "", "stderr_tail": "CODEX_TIMEOUT_KILLPG",
        }

    ep_to = run_two_ticket_episode("Best_of_2", "IR_sup_almost_all_keys_agree", "/tmp", per_ticket_cap_sec=0.2, proposal_fn=timeout_prop)
    assert ep_to["tickets"][0]["timed_out_stage"] == "proposal"
    assert ep_to["tickets"][0]["within_cap"] is False
    # Proposal timeout allowance MUST NEVER exceed the 0.2s ticket cap!
    assert ep_to["tickets"][0]["proposal_sec"] <= 0.2

    # Forward_Only MUST programmatically reject identical duplicate Ticket 2 candidate!
    def dup_prop(prompt, acct, model="m", effort="low", timeout_sec=10.0):
        return {
            "ok": True, "rc": 0, "timed_out": False, "proposal_sec": 0.05,
            "prompt_bytes": len(prompt), "response_bytes": 25,
            "response_text": "<<<SLOT:TARGET_PROOF_BODY>>>\nassert(true);\n<<<END_SLOT>>>",
            "stderr_tail": "",
        }
    ep_fwd = run_two_ticket_episode("Forward_Only", "IR_sup_almost_all_keys_agree", "/tmp", per_ticket_cap_sec=15.0, proposal_fn=dup_prop)
    assert ep_fwd["tickets"][1]["reject_reason"] == "duplicate_candidate_rejected_by_forward_dedup"


def test_account_alias_dedup_torn_tail_resume_and_partial_matrix_gate():
    assert len(ALL_TEN_ARMS) == 10
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        real_acct = td_path / "acct_a"
        real_acct.mkdir()
        alias_acct = td_path / "acct_a_link"
        os.symlink(real_acct, alias_acct)
        deduped = canonicalize_unique_accounts([str(real_acct), str(alias_acct), str(real_acct)])
        assert len(deduped) == 1

        manifest = compute_run_manifest_sha256("gpt-6.2-sol", "low", 30.0)
        jp = td_path / "eps.jsonl"
        good_row = {
            "complete": True,
            "run_manifest_sha256": manifest,
            "arm": "Bidirectional_Dual_Tree_Docking",
            "task": "IR_sup_almost_all_keys_agree",
            "project": "IronKV",
            "solved": True,
            "tickets_used": 2,
            "par2_sec": 18.5,
            "causal_trace": {
                "tplus_to_tminus_triggered": True,
                "tminus_revalidated": True,
                "target_premises_checked": True,
                "tminus_to_tplus_changed_prompt": True,
            },
            "tickets": [{"joint_sec": 9.0, "accepted": False}, {"joint_sec": 9.5, "accepted": True}],
        }
        # Write good row + JSON null + list-valued task row + 0-ticket fake row + valid row AFTER null + corrupt tail!
        stale_row = dict(good_row, task="MA_sup_any_set", project="Allocator", run_manifest_sha256="deadbeef")
        bad_list_task = dict(good_row, task=["not_a_string"])
        zero_ticket_fake = dict(good_row, task="MA_sup_create_intersect", project="Allocator", tickets_used=0, tickets=[])
        after_null_good = dict(good_row, arm="Forward_Only")
        jp.write_text(
            json.dumps(good_row) + "\n"
            + "null\n"
            + json.dumps(bad_list_task) + "\n"
            + json.dumps(zero_ticket_fake) + "\n"
            + json.dumps(stale_row) + "\n"
            + json.dumps(after_null_good) + "\n"
            + '{"partial_torn_line": true',
            encoding="utf-8",
        )
        # Loading must NOT crash on `null` or list-valued task, MUST reject 0-ticket & stale rows, AND keep row after null!
        loaded = load_completed_episodes(jp, expected_manifest_sha256=manifest)
        assert ("Bidirectional_Dual_Tree_Docking", "IR_sup_almost_all_keys_agree") in loaded
        assert ("Forward_Only", "IR_sup_almost_all_keys_agree") in loaded
        assert len(loaded) == 2

        # Appending via append_jsonl_locked MUST repair ONLY the torn tail while keeping the valid row after interior null!
        row2 = dict(good_row, task="MA_sup_any_set", project="Allocator")
        append_jsonl_locked(jp, row2)
        loaded2 = load_completed_episodes(jp, expected_manifest_sha256=manifest)
        assert ("Bidirectional_Dual_Tree_Docking", "IR_sup_almost_all_keys_agree") in loaded2
        assert ("Forward_Only", "IR_sup_almost_all_keys_agree") in loaded2
        assert ("Bidirectional_Dual_Tree_Docking", "MA_sup_any_set") in loaded2

        # Partial subset run (e.g. 2 arms x 2 tasks) MUST NEVER report PASS!
        summ = summarize_tournament(
            list(loaded2.values()),
            ["Bidirectional_Dual_Tree_Docking", "Forward_Only"],
            ["IR_sup_almost_all_keys_agree", "MA_sup_any_set"],
            37.0,
        )
        assert summ["clock12_30_gate"]["matrix_complete"] is False
        assert summ["clock12_30_gate"]["verdict"] == "PARTIAL_SUBSET_ONLY"
