"""
Round 7B Paired-Fork Verus Dual-Tree Engine (`dual_tree_verus/r7b_engine.py`).

Implements `6.2 Astra Pro`'s exact Round 7B Source protocol:
1. Common Zero-Leak Frontend Adapter (`extract_slots_with_common_adapter`):
   - Applied identically to EVERY arm (including neutral first drafts & native baselines).
   - Preserves original ABI, contracts, executable bodies, and proof slots 100% unchanged.
   - Performs strictly widening-only (`usize -> int`) proof-index casts inside candidate proof slots
     (`mask[i]` -> `mask[i as int]`, `keys@[i]` -> `keys@[i as int]`, etc.; ZERO narrowing casts!).
   - Injects ONLY mechanical termination `decreases` clauses (`n - i`, `512 - q`, `8 - i`) when
     a loop invariant slot omits `decreases` (ZERO semantic invariants leaked!).
2. Named-Target SMT Admission & Exact Proof-Slot / Obligation Router (`diagnose_r7b_draft`):
   - Uses Verus `--output-json` `attempted_functions` / `verified_functions` / `failed_functions`
     and `encountered_vir_error == False` to check whether a draft truly reached named-target SMT!
   - Maps failing line numbers in Verus stderr to the exact proof slot & failing function.
   - Audits ONLY candidate-inserted slot chunks (never immutable scaffolding!).
   - Routes unresolved SMT-admitted drafts between two genuine semantic repair regimes:
       * `regime_A_carry_cliff` (opposite-project Verus `--no-cheating` certified lost-information cliff)
       * `regime_B_frame_or_witness` (word-update frame preservation / quantifier witness instantiation)
     and abstains (`abstain_frontend_error`) when a draft fails before target SMT!
3. Two Verified Allocator Cliffs + Compact Static Dual-Cliff Rule (`tminus_allocator_dual_cliffs.rs`):
   - `Strong_Static` receives BOTH cliffs + the Verus-verified Compact Static Dual-Cliff Rule!
4. All 11 Round 7B Paired-Fork Continuation Arms (5 Primary x 2 draws + 6 Secondary x 1 draw = 64 calls).
"""

import re
import time
from pathlib import Path
from typing import Callable, Optional

from dual_tree_verus.docking_engine import (
    MAX_PROMPT_BYTES,
    MAX_RESPONSE_BYTES,
    VERUS_TIME_RESERVE_SEC,
    _format_prev_draft_excerpt,
    _stage_budget,
    dispatch_isolated_codex_proposal,
    list_slot_names,
    run_target_local_executable_witness,
)
from dual_tree_verus.evaluator import (
    TASKS_META,
    TMINUS_DIR,
    _strip_line_comments,
    check_candidate_immutability_and_safety,
    evaluate_candidate,
    strip_proof_zones_with_slots,
    verify_named_theorem_in_verus,
)

R7B_PRIMARY_ARMS = [
    "Bidirectional_Full",
    "Fixed_D1_Unconditional",
    "Fixed_Alt_Repair",
    "Strong_Static",
    "Flat_Local_CEX",
]

R7B_SECONDARY_ARMS = [
    "Forward_Only",
    "Best_of_2",
    "Target_Only",
    "Shuffled_Donor",
    "Mask_Return",
    "Matched_Systems_Agent",
]

ALL_R7B_ARMS = R7B_PRIMARY_ARMS + R7B_SECONDARY_ARMS
PRIMARY_PARENTS = ["IR_sup_range_consistent_impl", "MA_sup_any_set"]

# Mechanical termination variants ONLY (zero semantic invariants!)
MECHANICAL_DECREASES_BY_SLOT = {
    "LOOP_INV_1": "decreases n - i,",
    "LOOP_INV_2": "decreases n - i,",
    "MAT_INV": "decreases 512 - q,",
    "ANY_INV": "decreases 8 - i,",
    "INT_INV": "decreases 8 - i,",
}

# Strict Opposite-Project Foreign Donor Banks (ZERO target-specific identifier leakage!)
R7B_FOREIGN_BANKS = {
    "IronKV_History": {
        "source_project": "IronKV",
        "source_task": "IR__delegation_map_v__impl4__all_keys_agree",
        "tminus_verus_file": str(TMINUS_DIR / "tminus_lost_information_cliff.rs"),
        "tminus_theorems": ["lemma_universal_lost_information_cliff"],
        "regime_A_donor": {
            "id": "IR_R7B_D1_carry_cliff",
            "claim_tier": "hard_veto_certified",
            "refuted_assumption": (
                "Relating post-window suppressed state directly to raw unfiltered state without tracking "
                "BOTH the carried pre-window state AND whether an unsuppressed change event occurred at or after sup_hi."
            ),
            "witness_summary": (
                "IronKV Verus --no-cheating theorem `lemma_universal_lost_information_cliff`: "
                "events 0:A, 4:B, 9:A with [4,6) suppressed -> ordinary(6)=B != suppressed(6)=A for ALL decoders."
            ),
            "repair_guidance": (
                "Carry the effective state inductively across [sup_lo, sup_hi) AND across unchanged post-window "
                "runs until an unsuppressed raw change event occurs; prove `carried_state == spec(cursor - 1)` in the scan "
                "loop invariant and separate the pre-window, inside-window, and post-window cases explicitly."
            ),
        },
        "regime_B_donor": {
            "id": "IR_R7B_D2_frame_witness_repair",
            "claim_tier": "advisory_structural_repair",
            "witness_summary": (
                "IronKV structural repair pattern: when the carry invariant compiles/passes, residual failures "
                "come from unstated frame equality on untouched indices after mutation or missing witness extraction."
            ),
            "repair_guidance": (
                "Isolate each post-mutation preservation proof into two explicit `assert forall|j| ... implies ... by { ... };` "
                "blocks (processed prefix `< cursor` AND untouched suffix `>= cursor`), splitting same-bucket vs other-bucket "
                "indices using the saved pre-mutation ghost snapshot, and factor any existential witness extraction into a "
                "standalone inductive `proof fn` with explicit `decreases` and local bitwise/algebraic sub-assertions."
            ),
        },
    },
    "Allocator_History": {
        "source_project": "Allocator",
        "source_task": "MA__commit_mask__impl__all_set",
        "tminus_verus_file": str(TMINUS_DIR / "tminus_allocator_dual_cliffs.rs"),
        "tminus_theorems": [
            "lemma_allocator_cliff1_lost_pre_carry",
            "lemma_allocator_cliff2_lost_post_change",
        ],
        "static_rule_theorem": "lemma_allocator_compact_static_rule",
        "regime_A_donor": {
            "id": "MA_R7B_D1_dual_cliffs",
            "claim_tier": "hard_veto_certified",
            "refuted_assumption": (
                "Omitting EITHER the carried pre-window state (Cliff 1: 0x01F0 vs 0x01FF) OR whether an "
                "unsuppressed change event occurred at/after sup_hi (Cliff 2: 0x01F0 vs 0x0040)."
            ),
            "witness_summary": (
                "Allocator Verus --no-cheating dual theorems (`lemma_allocator_cliff1_lost_pre_carry` & "
                "`lemma_allocator_cliff2_lost_post_change`): losing pre-window carry OR post-window change "
                "yields opposite revised outputs under identical observations."
            ),
            "repair_guidance": (
                "Track BOTH the last unsuppressed controlling index/state carried into the queried lower bound "
                "AND every unsuppressed update inside the queried interval; prove inductively that every index "
                "strictly between the active controlling index and the current scan cursor is suppressed."
            ),
        },
        "regime_B_donor": {
            "id": "MA_R7B_D2_witness_quantifier_repair",
            "claim_tier": "advisory_structural_repair",
            "witness_summary": (
                "Allocator structural repair pattern: existential witnesses (`exists`/`choose`) and universally "
                "quantified range exclusions fail in Z3 unless factored into inductive `proof fn` helpers with "
                "explicit order/algebraic axiom instantiation inside each `by { ... }` block."
            ),
            "repair_guidance": (
                "Factor (1) uniqueness of the controlling unsuppressed index and (2) bounded inductive existence "
                "(via `decreases bound`) into small standalone `proof fn` helpers; use the uniqueness helper to "
                "instantiate `choose`, invoke total-order axiom lemmas inside every proof block, and write range "
                "exclusions with `assert forall|...| P implies Q by { ... };` (never `==>`)."
            ),
        },
    },
}

COMPACT_STATIC_DUAL_CLIFF_RULE_TEXT = (
    "[Verus --no-cheating Verified Compact Static Dual-Cliff Rule (`lemma_allocator_compact_static_rule`, 34 verified / 0 errors)]\n"
    "For ANY ordered/dense stream with half-open update suppression [sup_lo, sup_hi) and query q >= sup_hi:\n"
    "  revised_state(q) == (if exists an unsuppressed change event in [sup_hi, q] { raw_state(q) } else { pre_window_state(sup_lo - 1) }).\n"
    "This exact conditional characterization simultaneously covers BOTH observation-loss cliffs (lost pre-window carry AND lost post-window change)."
)


def get_r7b_foreign_bank(task_name: str) -> dict:
    proj = TASKS_META[task_name]["project"]
    if proj == "IronKV":
        return R7B_FOREIGN_BANKS["Allocator_History"]
    return R7B_FOREIGN_BANKS["IronKV_History"]


def normalize_widening_proof_indices(slot_body: str) -> str:
    """
    Deterministic widening-only (`usize -> int`) typed proof-index adapter (common to ALL arms).
    Rewrites bare `usize` loop-variable indices on arrays/seqs inside candidate proof slots ONLY
    (`mask[i]` -> `mask[i as int]`, `keys@[i]` -> `keys@[i as int]`, etc.).
    ZERO narrowing casts are ever introduced!
    """
    out = slot_body
    # Array indexing in spec/proof mode: `[i]`, `[w_idx]`, `[pw]`, `[q]` -> `[... as int]`
    out = re.sub(
        r"\b(mask|out_mask|pre_mask|pre_res)\s*\[\s*(i|w_idx|pw|q)\s*\]",
        r"\1[\2 as int]",
        out,
    )
    # Seq view indexing in spec/proof mode: `keys@[i]`, `vals@[cur_owner]`, etc. -> `[... as int]`
    out = re.sub(
        r"\b(keys@|vals@)\s*\[\s*(i|lo|hi|cur_owner|pre_idx)\s*\]",
        r"\1[\2 as int]",
        out,
    )
    return out


def _adapt_single_slot_body(sname: str, body: str) -> str:
    body = re.sub(r"^```[a-zA-Z]*\s*", "", body.strip())
    body = re.sub(r"\s*```$", "", body.strip())
    body = normalize_widening_proof_indices(body)
    if sname in MECHANICAL_DECREASES_BY_SLOT:
        mech_dec = MECHANICAL_DECREASES_BY_SLOT[sname]
        body_no_comments = _strip_line_comments(body)
        if not re.search(r"\bdecreases\b", body_no_comments):
            if body.strip():
                if not body_no_comments.rstrip().endswith(","):
                    body = body.rstrip() + ","
                body = f"{body}\n            {mech_dec}"
            else:
                body = f"            {mech_dec}"
    return body


def extract_slots_with_common_adapter(task_name: str, raw_response: str) -> str:
    """
    Common Zero-Leak Frontend Adapter applied identically to EVERY arm in Round 7B
    (covering BOTH `<<<SLOT:...>>>` responses AND full-source `verus!` responses!):
    1. Parses `<<<SLOT:NAME>>> ... <<<END_SLOT>>>` blocks OR extracts candidate slot chunks from a full `verus!` file.
    2. Applies strictly widening-only `usize -> int` proof-index normalization to inserted slot text.
    3. Appends ONLY mechanical termination `decreases` clauses if a loop-invariant slot omits `decreases`
       (ignoring comments via `_strip_line_comments`; ZERO semantic invariants leaked!).
    """
    raw_bounded = (raw_response or "")[:MAX_RESPONSE_BYTES]
    task_text = TASKS_META[task_name]["task_file"].read_text(encoding="utf-8")
    all_slots = list_slot_names(task_text)

    slot_matches = dict(re.findall(r"<<<SLOT:([A-Z0-9_]+)>>>\s*(.*?)\s*<<<END_SLOT>>>", raw_bounded, flags=re.DOTALL))
    if slot_matches:
        rebuilt = task_text
        for sname in all_slots:
            body = _adapt_single_slot_body(sname, slot_matches.get(sname, ""))
            marker1 = f"// <<< PROOF_SLOT:{sname} >>>"
            marker2 = f"/* {sname} */"
            safe_body = f"\n{body}\n" if body else "\n"
            if marker1 in rebuilt:
                rebuilt = rebuilt.replace(marker1, safe_body, 1)
            elif marker2 in rebuilt:
                rebuilt = rebuilt.replace(marker2, safe_body, 1)
        return rebuilt

    # Full-source `verus!` fallback: extract candidate slot chunks and run the EXACT same common adapter!
    full_code = ""
    m_rust = re.findall(r"```(?:rust|verus)?\s*(.*?)```", raw_bounded, flags=re.DOTALL)
    for blk in reversed(m_rust):
        if "verus!" in blk:
            full_code = blk.strip()
            break
    if not full_code and "verus!" in raw_bounded:
        full_code = raw_bounded.strip()
    if not full_code:
        return ""

    ok_imm, _, chunks = check_candidate_immutability_and_safety(task_name, full_code)
    if ok_imm and len(chunks) == len(all_slots):
        rebuilt = task_text
        for sname, raw_chunk in zip(all_slots, chunks):
            cleaned_chunk = re.sub(r"/\*\s*PROOF_SLOT_INLINE_\d+\s*\*/", "", raw_chunk)
            body = _adapt_single_slot_body(sname, cleaned_chunk)
            marker1 = f"// <<< PROOF_SLOT:{sname} >>>"
            marker2 = f"/* {sname} */"
            safe_body = f"\n{body}\n" if body else "\n"
            if marker1 in rebuilt:
                rebuilt = rebuilt.replace(marker1, safe_body, 1)
            elif marker2 in rebuilt:
                rebuilt = rebuilt.replace(marker2, safe_body, 1)
        return rebuilt
    return full_code


def build_r7b_base_prompt(task_name: str, extra_context: str = "") -> str:
    task_text = TASKS_META[task_name]["task_file"].read_text(encoding="utf-8")
    slots = list_slot_names(task_text)
    slot_spec = "\n".join(f"<<<SLOT:{s}>>>\n...your Verus proof code...\n<<<END_SLOT>>>" for s in slots)
    prompt = f"""You are a Verus 0.2025.12 (rustc 1.91.0) formal verification proof engineer.
Complete ONLY the proof slots in the immutable Verus file below so that an external Verus verifier (`verus --no-cheating`) will verify ALL functions with 0 errors.

HARNESS NOTE (IMPORTANT):
- This is an offline single-turn proof-proposal step: you do NOT have shell/compiler access, and an external automated Verus harness will splice and verify your output immediately after your reply.
- ALWAYS output your best complete `<<<SLOT:...>>>` proof blocks directly; NEVER abstain or refuse due to lacking a local compiler.

COMMON VERUS 0.2025.12 TYPING & SYNTAX REMINDERS (IDENTICAL FOR ALL ARMS):
- Array and Seq indexing inside `invariant` / `proof` blocks takes `int`: write `a.mask[i as int]`, `out_mask[w_idx as int]`, `self.lows.keys@[i as int]`, `self.lows.vals@[cur_owner as int]`.
- Arithmetic on `u64`/`usize` inside `proof`/`spec` blocks yields mathematical `int`: when passing to a `u64` parameter (e.g. `bit_in_word(w, b)`), cast explicitly after bounds are known (e.g. `(k + 1) as u64`, `(q % 64) as u64`).
- Mechanical loop `decreases` clauses are attached by the common frontend if omitted, so make sure every `invariant` clause is comma-separated and begins with `invariant`.
- Use `assert forall|...| P implies Q by {{ ... }};` (with `implies`, NOT `==>`), and `by (bit_vector) requires ...;` for bitwise facts.

HARD IMMUTABILITY & SOUNDNESS RULES:
- Provide ONLY code for the designated proof slots: {slots}.
- NEVER modify executable code, `spec fn` definitions, `requires`/`ensures` contracts, or structs.
- NEVER use `assume`, `assume_`, `assume_specification`, `admit`, `external_body`, `axiom`, `unsafe`, `rlimit`, `use`, string literals, `/* ... */` block comments, or attributes other than `#![auto]` / `#[trigger]`.
- Inside `/* PROOF_SLOT_INLINE_k */`, write ONLY `proof {{ ... }}` blocks or `let ghost ...;` bindings (zero executable statements).
- Inside `// <<< PROOF_SLOT:*_INV* >>>`, begin with `invariant` or `decreases` and write ONLY valid loop invariant/decreases clauses.
- Inside `// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>` or `TRAILING_HELPERS`, write only `proof fn ...` or `spec fn ...` helpers.

OUTPUT FORMAT (return ONLY the slot blocks below, no extra commentary):
{slot_spec}
"""
    if extra_context.strip():
        prompt += f"\n--- DIAGNOSTIC / GUIDANCE ---\n{extra_context.strip()}\n"
    prompt += f"\n--- IMMUTABLE PROOF-ERASED VERUS FILE ({task_name}.rs) ---\n```rust\n{task_text}\n```\n"
    if len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
        prompt = prompt[: MAX_PROMPT_BYTES - 128]
    return prompt


def reached_target_semantic_check(task_name: str, eval_res: dict) -> bool:
    """
    `6.2 Astra Pro` strict admission check:
    A draft reaches target semantic checking ONLY if Verus had `encountered_vir_error == False`
    AND at least one required target/dependency function (`target_fn` or `materialize_sup`)
    actually entered Z3 SMT verification (`attempted_functions`)!
    """
    if eval_res.get("encountered_vir_error", True):
        return False
    req_primary = {TASKS_META[task_name]["target_fn"]}
    if TASKS_META[task_name]["project"] == "Allocator":
        req_primary.add("materialize_sup")
    attempted = set(eval_res.get("attempted_functions", []))
    return bool(attempted & req_primary)


def _locate_slot_line_ranges(task_name: str, candidate_code: str) -> dict[str, tuple[int, int]]:
    """Maps each proof slot name to its (start_line, end_line) 1-based range in candidate_code."""
    meta = TASKS_META[task_name]
    ref_text = meta["ref_file"].read_text(encoding="utf-8")
    _, imm_segs, slot_names = strip_proof_zones_with_slots(
        ref_text, inline_strip_anchor=meta.get("inline_strip_anchor", "")
    )
    ok, _, chunks = check_candidate_immutability_and_safety(task_name, candidate_code)
    if not ok or len(chunks) != len(slot_names):
        return {}
    ranges: dict[str, tuple[int, int]] = {}
    pos = candidate_code.find(imm_segs[0].strip()) + len(imm_segs[0].strip())
    for idx, (sname, chunk) in enumerate(zip(slot_names, chunks)):
        # Narrow span strictly to non-whitespace lines INSIDE chunk so adjacent immutable `while` lines never overlap!
        lead_ws = len(chunk) - len(chunk.lstrip())
        trail_ws = len(chunk) - len(chunk.rstrip())
        if lead_ws < len(chunk):
            inner_start = pos + lead_ws
            inner_end = pos + len(chunk) - trail_ws
            start_line = candidate_code.count("\n", 0, inner_start) + 1
            end_line = candidate_code.count("\n", 0, max(inner_start, inner_end - 1)) + 1
            ranges[sname] = (start_line, end_line)
        end_pos = pos + len(chunk)
        if idx + 1 < len(imm_segs):
            seg_next = imm_segs[idx + 1].strip()
            nxt = candidate_code.find(seg_next, end_pos)
            pos = (nxt + len(seg_next)) if nxt != -1 else end_pos
    return ranges


def diagnose_r7b_draft(task_name: str, candidate_code: str, eval_res: dict) -> dict:
    """
    Exact Obligation + Proof-Slot Router (Round 7B):
    - Uses Verus JSON `attempted_functions` / `verified_functions` / `failed_functions`.
    - Maps Verus failing line numbers directly to exact failing proof slots.
    - Audits ONLY candidate-inserted slot chunks (NEVER immutable scaffolding!).
    - Assigns deterministic repair regime:
        * `abstain_frontend_error` if target semantic checking was NOT reached
        * `regime_A_carry_cliff` if failure is on carry/suppression invariant/postcondition
        * `regime_B_frame_or_witness` if failure is on frame/bitwise preservation or witness/quantifier helper
    """
    admitted = reached_target_semantic_check(task_name, eval_res)
    out = eval_res.get("output_tail", "")
    verified_fns = eval_res.get("verified_functions", [])
    attempted_fns = eval_res.get("attempted_functions", [])
    failed_fns = eval_res.get("failed_functions", [])
    proj = TASKS_META[task_name]["project"]

    ok_imm, _, cand_chunks = check_candidate_immutability_and_safety(task_name, candidate_code)
    # Strip line comments BEFORE commitment scanning so comments can NEVER trigger a hard veto!
    cand_only_text = _strip_line_comments("\n".join(cand_chunks)) if ok_imm else ""

    slot_ranges = _locate_slot_line_ranges(task_name, candidate_code) if ok_imm else {}
    non_empty_slots = {
        sname for sname, ch in zip(list_slot_names(TASKS_META[task_name]["task_file"].read_text(encoding="utf-8")), cand_chunks)
        if _strip_line_comments(ch).strip()
    } if ok_imm else set()
    # Map ONLY error-primary `--> candidate.rs:LINE:COL` spans strictly inside non-empty proof slots (NO +/-2 bleed!)
    err_lines = []
    out_lines = out.splitlines()
    for idx_l, ln_txt in enumerate(out_lines):
        if ln_txt.lstrip().startswith("error"):
            for look in range(idx_l + 1, min(len(out_lines), idx_l + 4)):
                m_loc = re.search(r"-->\s*[^:\n]*candidate\.rs:(\d+):", out_lines[look])
                if m_loc:
                    err_lines.append(int(m_loc.group(1)))
                    break
    failed_slots = []
    for ln in err_lines:
        for sname, (s0, s1) in slot_ranges.items():
            if sname in non_empty_slots and s0 <= ln <= s1 and sname not in failed_slots:
                failed_slots.append(sname)

    # Candidate-only structural commitments (ZERO immutable scaffolding scanned!)
    commitments = {
        "cand_has_helper_proof_fn": bool(re.search(r"\bproof\s+fn\s+[A-Za-z_]", cand_only_text)),
        "cand_has_bitvec": ("by (bit_vector)" in cand_only_text),
        "cand_has_forall_implies": ("assert forall" in cand_only_text and "implies" in cand_only_text),
        "cand_has_frame_pre": ("pre_mask" in cand_only_text or "pre_res" in cand_only_text),
        "cand_has_cmp_properties": ("cmp_properties()" in cand_only_text),
        "cand_naive_raw_eq": bool(
            re.search(r"sup_owner\([^)]*\)\s*==\s*self@\[", cand_only_text)
            or re.search(r"sup_bit_rec\([^)]*\)\s*==\s*raw_bit\(", cand_only_text)
        ),
    }

    if not admitted:
        regime = "abstain_frontend_error"
        rationale = "Draft did not reach named-target Z3 semantic checking (frontend/typecheck error)."
    elif proj == "Allocator":
        # Regime B signals: materialize_sup already verified (only sup_any_set/sup_create_intersect failed),
        # OR failing in bit_vector/word-update frame/inline slots 2/3/5/6/ANY_INV/INT_INV/TRAILING_HELPERS!
        mat_passed = "materialize_sup" in verified_fns
        frame_slots = {"PROOF_SLOT_INLINE_1", "PROOF_SLOT_INLINE_2", "PROOF_SLOT_INLINE_3", "PROOF_SLOT_INLINE_5", "PROOF_SLOT_INLINE_6", "ANY_INV", "INT_INV", "TRAILING_HELPERS"}
        has_frame_or_bit_err = (
            mat_passed
            or bool(set(failed_slots) & frame_slots)
            or ("bit_in_word" in out)
            or ("bit_vector" in out)
            or ("!raw_bit(out_mask" in out)
            or ("disjoint" in out)
            or ("intersect" in out)
            or ("lemma_nonzero" in out)
            or (not commitments["cand_has_bitvec"] and "materialize_sup" in failed_fns)
        )
        # Regime A signals: cur == sup_bit_rec carry invariant or sup_bit_rec postcondition/induction!
        has_carry_err = (
            commitments["cand_naive_raw_eq"]
            or ("cur == sup_bit_rec" in out)
            or ("raw_change_at" in out)
            or ("sup_bit_rec" in out and not mat_passed and "bit_in_word" not in out and "bit_vector" not in out)
        )
        if has_carry_err and not mat_passed:
            regime = "regime_A_carry_cliff"
            rationale = f"Allocator carry/suppression failure in {failed_fns} (slots={failed_slots})."
        elif has_frame_or_bit_err:
            regime = "regime_B_frame_or_witness"
            rationale = f"Allocator frame/bitwise/witness failure (mat_passed={mat_passed}, failed_fns={failed_fns}, slots={failed_slots})."
        else:
            regime = "regime_A_carry_cliff"
            rationale = f"Allocator general suppression obligation failure in {failed_fns} (slots={failed_slots})."
    else:
        # IronKV (`IR_sup_range_consistent_impl`, `IR_sup_almost_all_keys_agree`)
        witness_slots = {"PROOF_HELPER_ZONE", "PROOF_SLOT_INLINE_1", "PROOF_SLOT_INLINE_4", "PROOF_SLOT_INLINE_6", "PROOF_SLOT_INLINE_7"}
        has_witness_or_order_err = (
            any(fn.startswith("lemma_") for fn in failed_fns)
            or (bool(set(failed_slots) & witness_slots) and not bool(set(failed_slots) & {"LOOP_INV_1", "LOOP_INV_2"}))
            or ("choose" in out)
            or ("exists" in out)
            or ("cmp_spec" in out)
            or ("is_active_owner_index" in out and not commitments["cand_has_cmp_properties"])
            or ("decreases" in out)
        )
        has_carry_err = (
            commitments["cand_naive_raw_eq"]
            or bool(set(failed_slots) & {"LOOP_INV_1", "LOOP_INV_2", "PROOF_SLOT_INLINE_3", "PROOF_SLOT_INLINE_5"})
            or ("invariant not satisfied" in out)
            or ("sup_range_consistent" in out)
        )
        if has_witness_or_order_err and not commitments["cand_naive_raw_eq"] and not bool(set(failed_slots) & {"LOOP_INV_1", "LOOP_INV_2"}):
            regime = "regime_B_frame_or_witness"
            rationale = f"IronKV helper/witness/order failure in {failed_fns} (slots={failed_slots})."
        elif has_carry_err:
            regime = "regime_A_carry_cliff"
            rationale = f"IronKV scan/carry invariant failure in {failed_fns} (slots={failed_slots})."
        else:
            regime = "regime_B_frame_or_witness"
            rationale = f"IronKV quantifier/postcondition witness gap in {failed_fns} (slots={failed_slots})."

    return {
        "reached_target_smt": admitted,
        "verified_functions": verified_fns,
        "attempted_functions": attempted_fns,
        "failed_functions": failed_fns,
        "failed_slots": failed_slots,
        "candidate_commitments": commitments,
        "repair_regime": regime,
        "rationale": rationale,
        "error_excerpt": out[-1100:],
    }


def revalidate_r7b_foreign_bank(bank: dict, timeout_sec: float = 10.0) -> tuple[bool, float, list[str]]:
    """Verifies ALL named T- theorems of the opposite-project donor bank under Verus --no-cheating."""
    thms = bank["tminus_theorems"]
    try:
        code = Path(bank["tminus_verus_file"]).read_text(encoding="utf-8")
    except OSError:
        return False, 0.0, thms
    t0 = time.perf_counter()
    # One Verus run verifies the entire crate and checks ALL named theorems!
    res = verify_named_theorem_in_verus(code, thms[0], timeout_sec=max(0.05, timeout_sec))
    ok_all = res["theorem_verified"] and all(t in res["verified_functions"] for t in thms)
    return ok_all, round(time.perf_counter() - t0, 4), thms


def generate_neutral_first_draft(
    task_name: str,
    draft_idx: int,
    account_codex_home: str,
    model: str = "gpt-6.1-terra",
    effort: str = "low",
    service_tier: str = "fast",
    cap_sec: float = 30.0,
    proposal_fn: Optional[Callable] = None,
) -> dict:
    """Generates ONE neutral first draft under the common zero-leak frontend adapter and diagnoses it!"""
    prop_runner = proposal_fn or dispatch_isolated_codex_proposal
    t0 = time.perf_counter()
    deadline = t0 + cap_sec
    prompt = build_r7b_base_prompt(task_name, "")
    rem_p = _stage_budget(deadline, reserve_sec=VERUS_TIME_RESERVE_SEC)
    if prop_runner is dispatch_isolated_codex_proposal:
        prop = dispatch_isolated_codex_proposal(prompt, account_codex_home, model=model, effort=effort, timeout_sec=rem_p, service_tier=service_tier)
    else:
        prop = prop_runner(prompt, account_codex_home, model=model, effort=effort, timeout_sec=rem_p)

    timed_out_stage = "proposal" if prop["timed_out"] else "none"
    cand = extract_slots_with_common_adapter(task_name, prop["response_text"]) if prop["ok"] else ""
    rem_v = _stage_budget(deadline, reserve_sec=0.0)
    if prop["timed_out"]:
        ev = {"task": task_name, "accepted": False, "reject_reason": "proposal_timeout", "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "encountered_vir_error": True, "verified_functions": [], "attempted_functions": [], "failed_functions": [], "timed_out": False, "output_tail": prop["stderr_tail"]}
    elif not cand:
        ev = {"task": task_name, "accepted": False, "reject_reason": "malformed_or_empty_proposal", "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "encountered_vir_error": True, "verified_functions": [], "attempted_functions": [], "failed_functions": [], "timed_out": False, "output_tail": prop["stderr_tail"]}
    elif rem_v <= 0.05:
        timed_out_stage = "cap_exceeded"
        ev = {"task": task_name, "accepted": False, "reject_reason": "cap_exceeded_before_verus", "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "encountered_vir_error": True, "verified_functions": [], "attempted_functions": [], "failed_functions": [], "timed_out": True, "output_tail": "CAP_EXCEEDED"}
    else:
        ev = evaluate_candidate(task_name, cand, timeout_sec=rem_v)
        if ev.get("timed_out"):
            timed_out_stage = "verus_eval"

    wall = round(time.perf_counter() - t0, 4)
    if wall > cap_sec and timed_out_stage == "none":
        timed_out_stage = "cap_exceeded"
    accepted = bool(ev["accepted"]) and (timed_out_stage == "none")
    diag = diagnose_r7b_draft(task_name, cand, ev) if cand else {
        "reached_target_smt": False, "verified_functions": [], "attempted_functions": [],
        "failed_functions": [], "failed_slots": [], "candidate_commitments": {},
        "repair_regime": "abstain_frontend_error", "rationale": "Empty/malformed draft", "error_excerpt": ev["output_tail"][-900:],
    }
    return {
        "draft_id": f"{task_name}__draft{draft_idx}",
        "task": task_name,
        "project": TASKS_META[task_name]["project"],
        "draft_idx": draft_idx,
        "accepted": accepted,
        "timed_out_stage": timed_out_stage,
        "within_cap": wall <= cap_sec and timed_out_stage == "none",
        "proposal_sec": prop["proposal_sec"],
        "verus_sec": ev["verus_elapsed_sec"],
        "joint_sec": wall,
        "verified": ev["verified"],
        "errors": ev["errors"],
        "reject_reason": ev["reject_reason"] if not accepted else None,
        "response_bytes": prop["response_bytes"],
        "raw_response_text": prop["response_text"][:MAX_RESPONSE_BYTES],
        "diagnosis": diag,
    }


def run_r7b_paired_continuation(
    arm: str,
    draft_rec: dict,
    draw_idx: int,
    account_codex_home: str,
    model: str = "gpt-6.1-terra",
    effort: str = "low",
    service_tier: str = "fast",
    cap_sec: float = 30.0,
    proposal_fn: Optional[Callable] = None,
) -> dict:
    """
    Forks a frozen qualifying neutral first draft byte-for-byte and runs ONE matched continuation
    ticket under the requested Round 7B arm (strict monotonic deadline <= cap_sec)!
    """
    if arm not in ALL_R7B_ARMS:
        raise ValueError(f"Unknown R7B arm: {arm}")
    prop_runner = proposal_fn or dispatch_isolated_codex_proposal
    task_name = draft_rec["task"]
    proj = TASKS_META[task_name]["project"]
    bank = get_r7b_foreign_bank(task_name)
    diag = draft_rec["diagnosis"]
    regime = diag["repair_regime"]
    prev_draft = _format_prev_draft_excerpt(draft_rec["raw_response_text"], max_chars=48000)
    cand1 = extract_slots_with_common_adapter(task_name, draft_rec["raw_response_text"])

    t0 = time.perf_counter()
    deadline = t0 + cap_sec
    timed_out_stage = "none"

    causal_trace = {
        "arm": arm,
        "task": task_name,
        "draft_id": draft_rec["draft_id"],
        "draw_idx": draw_idx,
        "draft_regime": regime,
        "foreign_donor_project": bank["source_project"],
        "tplus_to_tminus_triggered": False,
        "tminus_revalidated": False,
        "tminus_theorems": [],
        "tminus_replay_sec": 0.0,
        "selected_donor_id": None,
        "selected_regime": None,
        "tminus_to_tplus_changed_prompt": False,
        "invalid_hard_veto": False,
        "published_sota_comparator_available": False,
    }

    extra = ""
    d_a = bank["regime_A_donor"]
    d_b = bank["regime_B_donor"]

    if arm == "Best_of_2":
        extra = ""
    elif arm == "Forward_Only":
        extra = (
            f"[Forward Best-First Continuation (Dedup Enforced)]\n"
            f"Attempt 1 verified functions: {diag['verified_functions']} (total verified={draft_rec['verified']}).\n"
            f"DEDUPLICATION RULE: Do NOT repeat your identical Attempt 1 slot text; propose a distinct complete proof.\n\n"
            f"[Your Previous Attempt 1 Draft (Do Not Repeat Verbatim)]\n{prev_draft}"
        )
    elif arm == "Flat_Local_CEX":
        local_witness = run_target_local_executable_witness(task_name)
        extra = (
            f"[Attempt 1 Verus Feedback (verified_fns={diag['verified_functions']}, failed_fns={diag['failed_functions']}, failed_slots={diag['failed_slots']})]\n"
            f"{diag['error_excerpt']}\n\n"
            f"[{local_witness}]\n\n"
            f"[Your Attempt 1 Slot Draft]\n{prev_draft}\n\n"
            f"Fix all remaining Verus errors while preserving immutable code/contracts."
        )
    elif arm == "Target_Only":
        extra = (
            f"[Target-Only Obligation & Slot Diagnosis (Empty Foreign Bank)]\n"
            f"- Verified functions: {diag['verified_functions']} | Failed functions: {diag['failed_functions']} | Failed slots: {diag['failed_slots']}\n"
            f"- Diagnosis: {diag['rationale']}\n\n"
            f"[Attempt 1 Exact Verus Error]\n{diag['error_excerpt']}\n\n"
            f"[Your Attempt 1 Slot Draft]\n{prev_draft}\n\n"
            f"Repair the exact failing proof slot and obligation."
        )
    elif arm == "Strong_Static":
        # Strongest static comparator: BOTH opposite-project donors + Verus-verified Compact Static Dual-Cliff Rule!
        extra = (
            f"{COMPACT_STATIC_DUAL_CLIFF_RULE_TEXT}\n\n"
            f"[Static Foreign Bank {d_a['id']} from {bank['source_project']}]\n"
            f"Summary: {d_a['witness_summary']}\nGuidance: {d_a['repair_guidance']}\n\n"
            f"[Static Foreign Bank {d_b['id']} from {bank['source_project']}]\n"
            f"Summary: {d_b['witness_summary']}\nGuidance: {d_b['repair_guidance']}\n\n"
            f"[Attempt 1 Verus Error]\n{diag['error_excerpt']}\n\n"
            f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
        )
    elif arm == "Matched_Systems_Agent":
        extra = (
            f"[Structured Verus Systems-Verification Checklist Control (Upstream VeruSAGE Unavailable Locally)]\n"
            f"1. Factor helper `proof fn` lemmas with explicit `decreases` before proving the main target.\n"
            f"2. Separate loop invariants into bounds, processed-prefix spec agreement, and untouched-suffix framing.\n"
            f"3. Isolate `by (bit_vector)` and `assert forall|...| P implies Q by {{ ... }};` sub-proofs.\n\n"
            f"[Attempt 1 Verus Error]\n{diag['error_excerpt']}\n\n"
            f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
        )
    elif arm == "Fixed_D1_Unconditional":
        rem_tm = min(8.0, _stage_budget(deadline, reserve_sec=6.0))
        ok_tm, tm_sec, thms = revalidate_r7b_foreign_bank(bank, timeout_sec=rem_tm) if rem_tm > 0.05 else (False, 0.0, bank["tminus_theorems"])
        causal_trace["tminus_revalidated"] = ok_tm
        causal_trace["tminus_theorems"] = thms
        causal_trace["tminus_replay_sec"] = tm_sec
        causal_trace["selected_donor_id"] = d_a["id"]
        causal_trace["selected_regime"] = "regime_A_carry_cliff"
        if ok_tm:
            causal_trace["tminus_to_tplus_changed_prompt"] = True
            extra = (
                f"[Unconditional Opposite-Project Carry/Cliff Repair ({d_a['id']} from {bank['source_project']}, Verus --no-cheating={thms})]\n"
                f"* REFUTED ASSUMPTION: {d_a['refuted_assumption']}\n"
                f"* VERIFIED WITNESS: {d_a['witness_summary']}\n"
                f"* REPAIR GUIDANCE: {d_a['repair_guidance']}\n\n"
                f"[Attempt 1 Verus Error]\n{diag['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
            )
        else:
            extra = f"[Attempt 1 Verus Error (Replay Fallback)]\n{diag['error_excerpt']}\n\n[Your Attempt 1 Slot Draft]\n{prev_draft}"
    elif arm == "Fixed_Alt_Repair":
        causal_trace["selected_donor_id"] = d_b["id"]
        causal_trace["selected_regime"] = "regime_B_frame_or_witness"
        causal_trace["tminus_to_tplus_changed_prompt"] = True
        extra = (
            f"[Fixed Alternative Structural Repair ({d_b['id']} from {bank['source_project']})]\n"
            f"* PATTERN: {d_b['witness_summary']}\n"
            f"* REPAIR GUIDANCE: {d_b['repair_guidance']}\n\n"
            f"[Attempt 1 Verus Error]\n{diag['error_excerpt']}\n\n"
            f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
        )
    elif arm == "Shuffled_Donor":
        # Strictly opposite-project DELIBERATELY MISMATCHED regime (zero live replay!)
        wrong_d = d_b if regime == "regime_A_carry_cliff" else d_a
        causal_trace["selected_donor_id"] = f"SHUF_MISMATCH_{wrong_d['id']}"
        causal_trace["selected_regime"] = "shuffled_mismatch"
        extra = (
            f"[Shuffled Opposite-Project Donor ({wrong_d['id']} from {bank['source_project']})]\n"
            f"Summary: {wrong_d['witness_summary']}\nGuidance: {wrong_d['repair_guidance']}\n\n"
            f"[Attempt 1 Verus Error]\n{diag['error_excerpt']}\n\n"
            f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
        )
    elif arm == "Mask_Return":
        # Runs full T+ -> T- routing & Verus replay, but WITHHOLDS T- repair from Ticket 2!
        causal_trace["tplus_to_tminus_triggered"] = True
        chosen = d_a if regime == "regime_A_carry_cliff" else d_b
        causal_trace["selected_donor_id"] = chosen["id"]
        causal_trace["selected_regime"] = regime
        if regime == "regime_A_carry_cliff":
            rem_tm = min(8.0, _stage_budget(deadline, reserve_sec=6.0))
            ok_tm, tm_sec, thms = revalidate_r7b_foreign_bank(bank, timeout_sec=rem_tm) if rem_tm > 0.05 else (False, 0.0, bank["tminus_theorems"])
            causal_trace["tminus_revalidated"] = ok_tm
            causal_trace["tminus_theorems"] = thms
            causal_trace["tminus_replay_sec"] = tm_sec
        causal_trace["tminus_to_tplus_changed_prompt"] = False
        extra = (
            f"[Masked Return (Raw Attempt 1 Verus Error Only)]\n{diag['error_excerpt']}\n\n"
            f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
        )
    elif arm == "Bidirectional_Full":
        causal_trace["tplus_to_tminus_triggered"] = True
        causal_trace["selected_regime"] = regime
        if regime == "regime_A_carry_cliff":
            rem_tm = min(8.0, _stage_budget(deadline, reserve_sec=6.0))
            ok_tm, tm_sec, thms = revalidate_r7b_foreign_bank(bank, timeout_sec=rem_tm) if rem_tm > 0.05 else (False, 0.0, bank["tminus_theorems"])
            causal_trace["tminus_revalidated"] = ok_tm
            causal_trace["tminus_theorems"] = thms
            causal_trace["tminus_replay_sec"] = tm_sec
            causal_trace["selected_donor_id"] = d_a["id"]
            if ok_tm:
                causal_trace["tminus_to_tplus_changed_prompt"] = True
                # Never claim a hard veto from regex alone; hard vetoes require a checked sketch-dependence bridge!
                causal_trace["emitted_hard_veto"] = False
                causal_trace["invalid_hard_veto"] = False
                lbl = "CERTIFIED CLIFF INTERVENTION (ADVISORY)"
                extra = (
                    f"[BIDIRECTIONAL DUAL-TREE DOCKING -> REGIME A ({lbl})]\n"
                    f"- Verified T+ Frontier: {diag['verified_functions']} | Failing Functions: {diag['failed_functions']} | Failing Slots: {diag['failed_slots']}\n"
                    f"- Diagnosis: {diag['rationale']}\n"
                    f"- Opposite-Project Verified T- Certificate ({d_a['id']} from {bank['source_project']}, Verus --no-cheating={thms} in {tm_sec:.2f}s):\n"
                    f"  * REFUTED BOUNDARY ASSUMPTION: {d_a['refuted_assumption']}\n"
                    f"  * MACHINE-VERIFIED WITNESS: {d_a['witness_summary']}\n"
                    f"  * TARGETED REPAIR ACTION: {d_a['repair_guidance']}\n\n"
                    f"[Attempt 1 Exact Verus Error]\n{diag['error_excerpt']}\n\n"
                    f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
                )
            else:
                extra = f"[Attempt 1 Exact Verus Error (T- Replay Failed; Fail-Closed Fallback)]\n{diag['error_excerpt']}\n\n[Your Attempt 1 Slot Draft]\n{prev_draft}"
        elif regime == "regime_B_frame_or_witness":
            # Exact Obligation+Slot router switches AWAY from redundant carry advice to targeted frame/witness repair!
            causal_trace["selected_donor_id"] = d_b["id"]
            causal_trace["tminus_to_tplus_changed_prompt"] = True
            extra = (
                f"[BIDIRECTIONAL DUAL-TREE DOCKING -> REGIME B (TARGETED FRAME / WITNESS REPAIR)]\n"
                f"- Verified T+ Frontier: {diag['verified_functions']} | Failing Functions: {diag['failed_functions']} | Failing Slots: {diag['failed_slots']}\n"
                f"- Diagnosis: {diag['rationale']} (Do NOT waste edits rewriting already-consistent carry logic; fix the exact failing slot/obligation!)\n"
                f"- Opposite-Project Structural Repair ({d_b['id']} from {bank['source_project']}):\n"
                f"  * PATTERN: {d_b['witness_summary']}\n"
                f"  * TARGETED REPAIR ACTION: {d_b['repair_guidance']}\n\n"
                f"[Attempt 1 Exact Verus Error]\n{diag['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
            )
        else:
            # Frontend abstain — zero fake hard veto!
            causal_trace["tminus_to_tplus_changed_prompt"] = False
            extra = (
                f"[Attempt 1 Exact Verus Error (Frontend Abstain; Fix Type/Syntax First)]\n{diag['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
            )

    prompt = build_r7b_base_prompt(task_name, extra)
    rem_p = _stage_budget(deadline, reserve_sec=VERUS_TIME_RESERVE_SEC)
    if rem_p <= 0.0:
        timed_out_stage = "tminus_replay" if causal_trace["tminus_replay_sec"] > 0 else "cap_exceeded"
        prop = {"ok": False, "rc": -1, "timed_out": True, "proposal_sec": 0.0, "prompt_bytes": len(prompt.encode("utf-8")), "response_bytes": 0, "response_text": "", "stderr_tail": "DEADLINE_BEFORE_PROPOSAL"}
        cand2 = ""
        ev2 = {"task": task_name, "accepted": False, "reject_reason": "deadline_exceeded_before_proposal", "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "encountered_vir_error": True, "verified_functions": [], "attempted_functions": [], "failed_functions": [], "timed_out": True, "output_tail": "DEADLINE_BEFORE_PROPOSAL"}
    else:
        if prop_runner is dispatch_isolated_codex_proposal:
            prop = dispatch_isolated_codex_proposal(prompt, account_codex_home, model=model, effort=effort, timeout_sec=rem_p, service_tier=service_tier)
        else:
            prop = prop_runner(prompt, account_codex_home, model=model, effort=effort, timeout_sec=rem_p)
        if prop["timed_out"]:
            timed_out_stage = "proposal"
        cand2 = extract_slots_with_common_adapter(task_name, prop["response_text"]) if prop["ok"] else ""
        rem_v = _stage_budget(deadline, reserve_sec=0.0)
        if prop["timed_out"]:
            ev2 = {"task": task_name, "accepted": False, "reject_reason": "proposal_timeout", "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "encountered_vir_error": True, "verified_functions": [], "attempted_functions": [], "failed_functions": [], "timed_out": False, "output_tail": prop["stderr_tail"]}
        elif not cand2:
            ev2 = {"task": task_name, "accepted": False, "reject_reason": "malformed_or_empty_proposal", "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "encountered_vir_error": True, "verified_functions": [], "attempted_functions": [], "failed_functions": [], "timed_out": False, "output_tail": prop["stderr_tail"]}
        elif arm == "Forward_Only" and cand1 and cand2.strip() == cand1.strip():
            ev2 = {"task": task_name, "accepted": False, "reject_reason": "duplicate_candidate_rejected_by_forward_dedup", "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "encountered_vir_error": True, "verified_functions": [], "attempted_functions": [], "failed_functions": [], "timed_out": False, "output_tail": "DUPLICATE_CANDIDATE"}
        elif rem_v <= 0.05:
            timed_out_stage = "cap_exceeded"
            ev2 = {"task": task_name, "accepted": False, "reject_reason": "cap_exceeded_before_verus", "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "encountered_vir_error": True, "verified_functions": [], "attempted_functions": [], "failed_functions": [], "timed_out": True, "output_tail": "CAP_EXCEEDED"}
        else:
            ev2 = evaluate_candidate(task_name, cand2, timeout_sec=rem_v)
            if ev2.get("timed_out"):
                timed_out_stage = "verus_eval"

    wall = round(time.perf_counter() - t0, 4)
    if wall > cap_sec and timed_out_stage == "none":
        timed_out_stage = "cap_exceeded"
    launch_failed = isinstance(prop.get("stderr_tail"), str) and (
        "CODEX_OS_ERROR:" in prop["stderr_tail"] or "MISSING_AUTH_JSON:" in prop["stderr_tail"]
    )
    accepted = bool(ev2["accepted"]) and (timed_out_stage == "none") and (not launch_failed)
    paired_par2 = round(draft_rec["joint_sec"] + wall, 4) if accepted else 120.0

    return {
        "complete": not launch_failed,
        "launch_error": prop["stderr_tail"] if launch_failed else None,
        "arm": arm,
        "task": task_name,
        "project": proj,
        "draft_id": draft_rec["draft_id"],
        "draw_idx": draw_idx,
        "model": model,
        "effort": effort,
        "service_tier": service_tier,
        "accepted": accepted,
        "reached_target_smt": reached_target_semantic_check(task_name, ev2),
        "timed_out_stage": timed_out_stage,
        "within_cap": wall <= cap_sec and timed_out_stage == "none",
        "proposal_sec": prop["proposal_sec"],
        "verus_sec": ev2["verus_elapsed_sec"],
        "tminus_replay_sec": causal_trace["tminus_replay_sec"],
        "continuation_wall_sec": wall,
        "paired_par2_sec": paired_par2,
        "verified": ev2["verified"],
        "errors": ev2["errors"],
        "verified_functions": ev2.get("verified_functions", []),
        "failed_functions": ev2.get("failed_functions", []),
        "reject_reason": ev2["reject_reason"] if not accepted else None,
        "causal_trace": causal_trace,
    }
