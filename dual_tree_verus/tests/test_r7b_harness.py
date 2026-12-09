"""
Offline deterministic unit tests for Round 7B Paired-Fork Verus harness (ZERO live LLM calls!).
"""

import sys
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_verus.evaluator import TASKS_META, TMINUS_DIR, evaluate_candidate, verify_named_theorem_in_verus
from dual_tree_verus.r7b_engine import (
    ALL_R7B_ARMS,
    R7B_FOREIGN_BANKS,
    R7B_PRIMARY_ARMS,
    diagnose_r7b_draft,
    extract_slots_with_common_adapter,
    get_r7b_foreign_bank,
    normalize_widening_proof_indices,
    reached_target_semantic_check,
    revalidate_r7b_foreign_bank,
    run_r7b_paired_continuation,
)
from dual_tree_verus.run_r7b_clock5_12 import select_qualifying_fork_drafts
from dual_tree_verus.run_r7b_clock12_30 import summarize_r7b_tournament


def test_r7b_all_named_cliffs_and_static_rule_verify_no_cheating():
    checks = [
        ("tminus_lost_information_cliff.rs", "lemma_universal_lost_information_cliff"),
        ("tminus_allocator_dual_cliffs.rs", "lemma_allocator_cliff1_lost_pre_carry"),
        ("tminus_allocator_dual_cliffs.rs", "lemma_allocator_cliff2_lost_post_change"),
        ("tminus_allocator_dual_cliffs.rs", "lemma_allocator_compact_static_rule"),
    ]
    for fname, thm in checks:
        code = (TMINUS_DIR / fname).read_text(encoding="utf-8")
        res = verify_named_theorem_in_verus(code, thm, timeout_sec=20.0)
        assert res["theorem_verified"], f"{fname}::{thm} failed: {res}"


def test_r7b_donor_banks_opposite_project_and_zero_target_id_leakage():
    alloc_ids = ("out_mask", "pre_mask", "pre_res", "w_idx", "b_idx", "CommitMask", "sup_bit_rec", "bit_in_word", "`cur ", "`cur==")
    iron_ids = ("is_active_owner_index", "cur_owner", "phase1_i", "K::cmp_properties", "DelegationMap", "sup_owner", "keys[0]")

    for key in ("regime_A_donor", "regime_B_donor"):
        blob_ir = " ".join(str(v) for v in R7B_FOREIGN_BANKS["IronKV_History"][key].values())
        for tok in alloc_ids:
            assert tok not in blob_ir, f"IronKV R7B donor leaked Allocator token `{tok}`!"
        blob_ma = " ".join(str(v) for v in R7B_FOREIGN_BANKS["Allocator_History"][key].values())
        for tok in iron_ids:
            assert tok not in blob_ma, f"Allocator R7B donor leaked IronKV token `{tok}`!"

    for name, meta in TASKS_META.items():
        bank = get_r7b_foreign_bank(name)
        assert bank["source_project"] != meta["project"]
        ok, dt, thms = revalidate_r7b_foreign_bank(bank)
        assert ok and dt < 15.0 and len(thms) >= 1


def test_r7b_common_frontend_adapter_widening_and_phase_fixtures():
    # Widening-only rewrite check
    assert normalize_widening_proof_indices("a.mask[i] == b.mask[w_idx]") == "a.mask[i as int] == b.mask[w_idx as int]"
    assert normalize_widening_proof_indices("self.lows.keys@[i]") == "self.lows.keys@[i as int]"

    # Positive control: mechanical decreases + widening a.mask[i] reaches named-target SMT on MA_sup_any_set & IR_range!
    ma_code = extract_slots_with_common_adapter(
        "MA_sup_any_set",
        "<<<SLOT:PROOF_SLOT_INLINE_5>>>\nproof { let ghost w = a.mask[i]; }\n<<<END_SLOT>>>",
    )
    ev_ma = evaluate_candidate("MA_sup_any_set", ma_code, timeout_sec=15.0)
    assert not ev_ma["accepted"]
    assert reached_target_semantic_check("MA_sup_any_set", ev_ma) is True
    assert "materialize_sup" in ev_ma["attempted_functions"]

    ir_code = extract_slots_with_common_adapter(
        "IR_sup_range_consistent_impl",
        "<<<SLOT:PROOF_HELPER_ZONE>>>\n<<<END_SLOT>>>",
    )
    ev_ir = evaluate_candidate("IR_sup_range_consistent_impl", ir_code, timeout_sec=15.0)
    assert not ev_ir["accepted"]
    assert reached_target_semantic_check("IR_sup_range_consistent_impl", ev_ir) is True
    assert "sup_range_consistent_impl" in ev_ir["attempted_functions"]


def test_r7b_router_abstains_on_frontend_error_and_switches_regimes():
    # Frontend error -> abstain
    ev_fe = {
        "encountered_vir_error": True,
        "verified_functions": [],
        "attempted_functions": [],
        "failed_functions": [],
        "output_tail": "error[E0308]: mismatched types",
    }
    d_fe = diagnose_r7b_draft("MA_sup_any_set", "", ev_fe)
    assert d_fe["repair_regime"] == "abstain_frontend_error"
    assert d_fe["reached_target_smt"] is False

    # Allocator materialize_sup verified, sup_any_set failed -> regime_B_frame_or_witness
    ev_b = {
        "encountered_vir_error": False,
        "verified_functions": ["materialize_sup", "sup_bit_rec"],
        "attempted_functions": ["materialize_sup", "sup_any_set"],
        "failed_functions": ["sup_any_set"],
        "output_tail": "error: postcondition not satisfied\n!self.sup_view.disjoint",
    }
    d_b = diagnose_r7b_draft("MA_sup_any_set", "", ev_b)
    assert d_b["repair_regime"] == "regime_B_frame_or_witness"

    # Allocator materialize_sup failed on cur == sup_bit_rec -> regime_A_carry_cliff
    ev_a = {
        "encountered_vir_error": False,
        "verified_functions": ["sup_bit_rec"],
        "attempted_functions": ["materialize_sup"],
        "failed_functions": ["materialize_sup"],
        "output_tail": "error: invariant not satisfied\ncur == sup_bit_rec(self.mask, ...)",
    }
    d_a = diagnose_r7b_draft("MA_sup_any_set", "", ev_a)
    assert d_a["repair_regime"] == "regime_A_carry_cliff"


def test_r7b_clock5_12_and_clock12_30_gates_offline():
    # Synthetic 20 drafts with 9/10 SMT per project and switch on BOTH primary parents -> PASS
    drafts = []
    for task, proj in [
        ("IR_sup_almost_all_keys_agree", "IronKV"),
        ("IR_sup_range_consistent_impl", "IronKV"),
        ("MA_sup_any_set", "Allocator"),
        ("MA_sup_create_intersect", "Allocator"),
    ]:
        for idx in range(1, 6):
            reg = "regime_A_carry_cliff" if idx <= 2 else "regime_B_frame_or_witness"
            drafts.append({
                "draft_id": f"{task}__draft{idx}",
                "task": task,
                "project": proj,
                "accepted": False,
                "diagnosis": {"reached_target_smt": True, "repair_regime": reg},
            })
    g = select_qualifying_fork_drafts(drafts)
    assert g["clock5_12_pass"] is True
    assert len(g["selected_fork_ids"]) == 4

    # Incomplete tournament MUST NOT report PASS
    summ = summarize_r7b_tournament([], g["selected_fork_ids"], 1.0)
    assert summ["r7b_source_investment_gate"]["matrix_complete"] is False
    assert summ["r7b_source_investment_gate"]["verdict"] == "INCOMPLETE"
    assert len(ALL_R7B_ARMS) == 11 and len(R7B_PRIMARY_ARMS) == 5
