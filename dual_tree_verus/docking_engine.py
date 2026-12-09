"""
Round 7 Bidirectional Dual-Tree Proof Discovery Engine (`dual_tree_verus/docking_engine.py`).

Implements:
1. Strict Isolated Ephemeral Codex CLI Proposal Sandbox:
   - Runs `codex exec --ephemeral --skip-git-repo-check --sandbox read-only` inside a fresh empty
     `/tmp/verus_prop_sandbox_*` directory containing ZERO workspace files, ZERO references,
     ZERO shell/network tools, and strict per-call timeout.
   - Records exact wall-clock split: `proposal_sec`, `verus_sec`, `tminus_replay_sec`, `joint_sec`,
     plus prompt bytes, response bytes, and raw Verus verdict.
2. Strict Cross-Project Foreign Donor Bank (Opposite Project ONLY, ZERO Target-Identifier Leakage!):
   - IronKV targets receive ONLY Allocator-History-derived donors (`MA__commit_mask__impl__all_set`
     + `tminus_allocator_bleed_cliff.rs`).
   - Allocator targets receive ONLY IronKV-History-derived donors (`IR__delegation_map_v__impl4__all_keys_agree`
     + `tminus_lost_information_cliff.rs`).
   - Every donor uses ONLY its own source project's terminology and universal abstract proof principles —
     ZERO identifier leakage from the opposite project's evaluation targets!
   - Every foreign donor cliff claim is machine-revalidated in Verus BEFORE active docking intervention!
3. Project-Agnostic T+ Frontier Obligation Diagnosis & T- Causal Min-Cut / Cliff-Distance Steering:
   - Classifies Verus output into machine-observable obligation tags (`syntax_or_type`,
     `loop_invariant_init`, `loop_invariant_step`, `postcondition_gap`, `bit_vector_mask`,
     `bleed_through_boundary`, `quantifier_or_choose`).
   - Evaluates 4 project-agnostic structural commitments + subset min-cut diagnosis + typed edit cliff-distance.
4. All 10 Matched Model-Backed Arms from Round7_Preflight.md:
   - `Forward_Only`, `Best_of_2`, `Flat_Reflexion`, `Target_Only`, `Static_Indexed_Union`,
     `Shuffled_Donor`, `Mask_Tplus_to_Tminus`, `Mask_Tminus_to_Tplus`, `Matched_Systems_Agent`,
     and `Bidirectional_Dual_Tree_Docking`.
"""

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from dual_tree_verus.evaluator import (
    TASKS_META,
    TMINUS_DIR,
    evaluate_candidate,
    run_verus_code,
)

CODEX_BIN = str(Path.home() / ".local/bin/codex")

ALL_TEN_ARMS = [
    "Forward_Only",
    "Best_of_2",
    "Flat_Reflexion",
    "Target_Only",
    "Static_Indexed_Union",
    "Shuffled_Donor",
    "Mask_Tplus_to_Tminus",
    "Mask_Tminus_to_Tplus",
    "Matched_Systems_Agent",
    "Bidirectional_Dual_Tree_Docking",
]

# ============================================================================
# Foreign Donor Bank (Strictly Opposite-Project Transfer Only!)
# Mined ONLY from Source History (`all_keys_agree` in IronKV, `all_set` in Allocator).
# ZERO target-specific identifier names from the opposite evaluation tasks!
# ============================================================================
FOREIGN_DONORS = {
    "IronKV_History": {
        "source_project": "IronKV",
        "source_task": "IR__delegation_map_v__impl4__all_keys_agree",
        "tminus_verus_file": str(TMINUS_DIR / "tminus_lost_information_cliff.rs"),
        "donors": [
            {
                "id": "IR_D1_lost_info_cliff",
                "trigger_tags": ["bleed_through_boundary", "postcondition_gap", "loop_invariant_step"],
                "refuted_assumption": (
                    "Equating post-window suppressed state directly to the unfiltered ordinary state "
                    "at or after the upper boundary of the suppressed interval [sup_lo, sup_hi)."
                ),
                "witness_summary": (
                    "IronKV ordered-event counterexample 0:A, 4:B, 9:A with [4,6) suppressed -> "
                    "ordinary state at 6 is B while revised state at 6 is A (Verus-proved universal "
                    "impossibility for ALL decoders reading only the unfiltered post-window state)."
                ),
                "repair_guidance": (
                    "NEVER prove post-window agreement by equating the revised state to the raw unfiltered state; "
                    "inductively track the carried pre-window state across [sup_lo, sup_hi) AND across every "
                    "subsequent unchanged run until the next unsuppressed change event."
                ),
            },
            {
                "id": "IR_D2_prefix_frame_and_induction",
                "trigger_tags": ["loop_invariant_init", "bit_vector_mask", "quantifier_or_choose", "syntax_or_type"],
                "refuted_assumption": (
                    "Leaving untouched prefix/suffix framing implicit across loop mutations or relying "
                    "on Z3 to unfold recursive/quantified specs without explicit helper assertions."
                ),
                "witness_summary": (
                    "IronKV history scans lose prefix/suffix preservation whenever a loop step updates state "
                    "without explicitly stating frame equality for untouched indices before and after the cursor."
                ),
                "repair_guidance": (
                    "Maintain separate explicit loop invariants for (1) the processed prefix (< cursor) matching "
                    "the recursive specification and (2) the untouched suffix (>= cursor) remaining unchanged; "
                    "after any single-element update, prove preservation for both same-bucket and other-bucket indices "
                    "using explicit local `assert forall|...| P implies Q by { ... };` proof blocks."
                ),
            },
        ],
    },
    "Allocator_History": {
        "source_project": "Allocator",
        "source_task": "MA__commit_mask__impl__all_set",
        "tminus_verus_file": str(TMINUS_DIR / "tminus_allocator_bleed_cliff.rs"),
        "donors": [
            {
                "id": "MA_D1_bleed_cliff",
                "trigger_tags": ["bleed_through_boundary", "postcondition_gap", "loop_invariant_step"],
                "refuted_assumption": (
                    "Assuming elements at or beyond sup_hi automatically reflect their unfiltered stored value "
                    "or omitting the last unsuppressed controlling event strictly before the queried interval."
                ),
                "witness_summary": (
                    "Allocator dense-bit counterexample (0..3=0, 4..8=1, 9..=0) with [4,6) suppressed -> "
                    "raw bit at 6 is true while suppressed bit at 6 is false (Verus-proved universal cliff "
                    "for ALL functions of the raw post-window value)."
                ),
                "repair_guidance": (
                    "Carry the last unsuppressed controlling state from before the queried range across the "
                    "suppressed interval and unchanged post-window suffix; separate the proof into (1) proving "
                    "uniqueness of the controlling unsuppressed event index at or before any query, and "
                    "(2) proving existence of that greatest unsuppressed event via an explicit recursive helper."
                ),
            },
            {
                "id": "MA_D2_inductive_witness_and_quantifier",
                "trigger_tags": ["loop_invariant_init", "quantifier_or_choose", "syntax_or_type"],
                "refuted_assumption": (
                    "Relying on Z3 to synthesize existential witnesses (`exists`/`choose`) or derive "
                    "order/transitivity facts automatically inside a monolithic postcondition proof."
                ),
                "witness_summary": (
                    "Allocator finite-domain scans stall on existential witnesses and quantified range exclusions "
                    "unless witness existence is proved by structural induction (`decreases`) and order/algebraic "
                    "properties are invoked inside every quantified `by { ... }` block."
                ),
                "repair_guidance": (
                    "Write small standalone `proof fn` helper lemmas with explicit `decreases` for boundary "
                    "existence and uniqueness, instantiate `choose` via the uniqueness helper, invoke total-order "
                    "or algebraic axiom lemmas inside each proof block, and use `assert forall|...| P implies Q by { ... };`."
                ),
            },
        ],
    },
}

# Placebo Shuffled Donors (seed 2405 — matched length/format, mismatched/irrelevant proof advice!)
SHUFFLED_PLACEBO_DONORS = [
    {
        "id": "SHUF_P1_hash_collision",
        "witness_summary": (
            "Placebo donor (seed 2405): Check integer overflow on 128-bit multiplicative hashing "
            "when open-addressed table load factor exceeds 0.75."
        ),
        "repair_guidance": (
            "Ensure hash table capacity is a power of two and add a nonlinear arithmetic lemma "
            "proving `(h & (cap - 1)) < cap` before probing the next bucket."
        ),
    },
    {
        "id": "SHUF_P2_tree_balance",
        "witness_summary": (
            "Placebo donor (seed 2405): Red-black tree height invariant can fail after a double "
            "rotation if black-height parity is swapped across sibling subtrees."
        ),
        "repair_guidance": (
            "Add a recursive `black_height(node)` spec function and prove left/right subtree "
            "black-heights remain identical after each rebalancing rotation."
        ),
    },
]


def get_foreign_donor_bank(task_name: str) -> dict:
    proj = TASKS_META[task_name]["project"]
    if proj == "IronKV":
        return FOREIGN_DONORS["Allocator_History"]
    return FOREIGN_DONORS["IronKV_History"]


def classify_verus_failure(task_name: str, eval_res: dict, candidate_code: str) -> dict:
    """
    Deterministic project-agnostic T+ frontier & failure analyzer:
    Inspects Verus output + candidate text to identify exact open obligations,
    verified helper count, 4 general structural commitments, and cliff-distance.
    """
    out = eval_res.get("output_tail", "")
    rej = eval_res.get("reject_reason") or ""
    tags = []

    if rej and rej not in ("verus_failed", "verus_timeout"):
        tags.append("integrity_reject:" + rej)
    if "error[E" in out or "expected `" in out or "cannot find" in out or "mismatched types" in out or "syntax" in out.lower():
        tags.append("syntax_or_type")
    if "invariant not satisfied before loop" in out:
        tags.append("loop_invariant_init")
    if "invariant not satisfied at end of loop body" in out:
        tags.append("loop_invariant_step")
    if "postcondition not satisfied" in out or "assertion failed" in out:
        tags.append("postcondition_gap")
    if "bit_vector" in out or "bit_in_word" in out or "raw_bit" in out or "mask" in out:
        tags.append("bit_vector_mask")
    if "sup_owner" in out or "is_active_owner_index" in out or "sup_range_consistent" in out or "sup_bit_rec" in out:
        tags.append("bleed_through_boundary")
    if "choose" in out or "exists" in out or "forall" in out:
        tags.append("quantifier_or_choose")
    if not tags:
        tags.append("postcondition_gap")

    # 4 Project-Agnostic Structural Proof Commitments (for finite-subset min-cut diagnosis!)
    commitments = {
        "has_helper_proof_fn": bool(re.search(r"\bproof\s+fn\s+[A-Za-z_]", candidate_code)),
        "has_inductive_decreases": ("decreases" in candidate_code),
        "has_forall_implies": ("assert forall" in candidate_code and "implies" in candidate_code),
        "has_bitvec_or_frame": ("by (bit_vector)" in candidate_code or "==" in candidate_code and "pre_" in candidate_code),
        "naive_raw_eq_assumption": bool(
            re.search(r"sup_owner\([^)]*\)\s*==\s*self@\[", candidate_code)
            or re.search(r"sup_bit_rec\([^)]*\)\s*==\s*raw_bit\(", candidate_code)
        ),
    }

    missing_structural = [
        k for k in ("has_helper_proof_fn", "has_inductive_decreases", "has_forall_implies", "has_bitvec_or_frame")
        if not commitments[k]
    ]
    cliff_dist = min(3, len(missing_structural) + (1 if commitments["naive_raw_eq_assumption"] else 0))

    return {
        "tags": tags,
        "verified_count": eval_res.get("verified", 0),
        "error_count": eval_res.get("errors", -1),
        "commitments": commitments,
        "missing_commitments": missing_structural,
        "cliff_distance": cliff_dist,
        "error_excerpt": out[-900:],
    }


def extract_slots_or_code(task_name: str, raw_response: str) -> str:
    """
    Robust extractor:
    1) If model outputs `<<<SLOT:NAME>>> ... <<<END_SLOT>>>` blocks, splice them cleanly (wrapped
       with newlines so trailing line comments never collide with next immutable line) into the
       exact immutable proof-erased task skeleton!
    2) Else if model outputs a full ```rust ... ``` block containing `verus!`, return that block directly
       (evaluator.py enforces 100% byte-for-byte immutability of all non-proof segments!).
    """
    task_text = TASKS_META[task_name]["task_file"].read_text(encoding="utf-8")

    # Mode 1: Explicit slot blocks
    slot_matches = dict(re.findall(r"<<<SLOT:([A-Z0-9_]+)>>>\s*(.*?)\s*<<<END_SLOT>>>", raw_response, flags=re.DOTALL))
    if slot_matches:
        rebuilt = task_text
        for sname, body in slot_matches.items():
            body = re.sub(r"^```[a-zA-Z]*\s*", "", body.strip())
            body = re.sub(r"\s*```$", "", body.strip())
            marker1 = f"// <<< PROOF_SLOT:{sname} >>>"
            marker2 = f"/* {sname} */"
            safe_body = f"\n{body}\n" if body else "\n"
            if marker1 in rebuilt:
                rebuilt = rebuilt.replace(marker1, safe_body, 1)
            elif marker2 in rebuilt:
                rebuilt = rebuilt.replace(marker2, safe_body, 1)
        return rebuilt

    # Mode 2: Full fenced rust block
    m_rust = re.findall(r"```(?:rust|verus)?\s*(.*?)```", raw_response, flags=re.DOTALL)
    for blk in reversed(m_rust):
        if "verus!" in blk:
            return blk.strip()

    # Mode 3: Raw text if contains verus!
    if "verus!" in raw_response:
        return raw_response.strip()
    return task_text


def list_slot_names(task_text: str) -> list[str]:
    slots = []
    for m in re.finditer(r"(?:// <<< PROOF_SLOT:([A-Z0-9_]+) >>>|/\* (PROOF_SLOT_INLINE_\d+) \*/)", task_text):
        slots.append(m.group(1) or m.group(2))
    return slots


def build_base_prompt(task_name: str, extra_context: str = "") -> str:
    task_text = TASKS_META[task_name]["task_file"].read_text(encoding="utf-8")
    slots = list_slot_names(task_text)
    slot_spec = "\n".join(f"<<<SLOT:{s}>>>\n...your Verus proof code...\n<<<END_SLOT>>>" for s in slots)
    prompt = f"""You are a Verus 0.2025.12 (rustc 1.91.0) formal verification proof engineer.
Complete ONLY the proof slots in the immutable Verus file below so that `verus` verifies ALL functions with 0 errors.

HARD IMMUTABILITY & SOUNDNESS RULES:
- You may ONLY provide code for the designated proof slots: {slots}.
- NEVER modify executable code, `spec fn` definitions, `requires`/`ensures` contracts, or structs.
- NEVER use `assume`, `assume_specification`, `admit`, `external_body`, `axiom`, `unsafe`, `rlimit`, `#[cfg`, `/* ... */` block comments, or `exec_allows_no_decreases_clause`.
- Inside `/* PROOF_SLOT_INLINE_k */`, write ONLY `proof {{ ... }}` blocks or `let ghost ...;` bindings (zero executable statements).
- Inside `// <<< PROOF_SLOT:*_INV* >>>`, write valid `invariant ... decreases ...` clauses for the `while` loop.
- Inside `// <<< PROOF_SLOT:PROOF_HELPER_ZONE >>>` or `TRAILING_HELPERS`, write only `proof fn ...` helper lemmas.
- Remember Verus 0.2025.12 syntax: use `assert forall|...| P implies Q by {{ ... }};` (with `implies`, NOT `==>`), and use `by (bit_vector) requires ...;` for bitwise facts.

OUTPUT FORMAT (return ONLY the slot blocks below, no extra commentary):
{slot_spec}
"""
    if extra_context.strip():
        prompt += f"\n--- VERIFIED DIAGNOSTIC / GUIDANCE ---\n{extra_context.strip()}\n"
    prompt += f"\n--- IMMUTABLE PROOF-ERASED VERUS FILE ({task_name}.rs) ---\n```rust\n{task_text}\n```\n"
    return prompt


def dispatch_isolated_codex_proposal(
    prompt: str,
    account_codex_home: str,
    model: str = "gpt-6.2-sol",
    effort: str = "low",
    timeout_sec: float = 28.0,
) -> dict:
    """
    Executes ONE isolated ephemeral Codex CLI call in a brand-new empty /tmp directory.
    NO workspace access, NO references access, NO shell tool, NO retries on timeout!
    """
    env = os.environ.copy()
    env["CODEX_HOME"] = account_codex_home
    env["PATH"] = f"{Path.home() / '.local/bin'}:{env.get('PATH', '')}"

    with tempfile.TemporaryDirectory(prefix="verus_prop_sandbox_") as sb:
        out_file = Path(sb) / "last_msg.txt"
        cmd = [
            CODEX_BIN, "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox", "read-only",
            "-m", model,
            "-c", f"model_reasoning_effort={effort}",
            "-c", "features.shell_tool=false",
            "-C", sb,
            "-o", str(out_file),
            "-",
        ]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            dt = time.perf_counter() - t0
            text = out_file.read_text(encoding="utf-8") if out_file.exists() else proc.stdout
            return {
                "ok": proc.returncode == 0 and bool(text.strip()),
                "rc": proc.returncode,
                "timed_out": False,
                "proposal_sec": round(dt, 4),
                "prompt_bytes": len(prompt.encode("utf-8")),
                "response_bytes": len(text.encode("utf-8")),
                "response_text": text,
                "stderr_tail": (proc.stderr or "")[-400:],
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "rc": -1,
                "timed_out": True,
                "proposal_sec": round(time.perf_counter() - t0, 4),
                "prompt_bytes": len(prompt.encode("utf-8")),
                "response_bytes": 0,
                "response_text": "",
                "stderr_tail": "CODEX_TIMEOUT",
            }


def revalidate_foreign_tminus(donor_bank: dict) -> tuple[bool, float]:
    """Machine-check the opposite-project T- universal cliff certificate in Verus!"""
    code = Path(donor_bank["tminus_verus_file"]).read_text(encoding="utf-8")
    res = run_verus_code(code, timeout_sec=12.0)
    ok = (res["rc"] == 0 and res["errors"] == 0 and res["verified"] >= 1)
    return ok, res["elapsed_sec"]


def _format_prev_draft_excerpt(raw_resp: str, max_chars: int = 3500) -> str:
    txt = (raw_resp or "").strip()
    if not txt:
        return "(empty or timed out)"
    if len(txt) <= max_chars:
        return txt
    return txt[:max_chars] + "\n... [truncated]"


def run_two_ticket_episode(
    arm: str,
    task_name: str,
    account_codex_home: str,
    model: str = "gpt-6.2-sol",
    effort: str = "low",
    per_ticket_cap_sec: float = 30.0,
    force_both_tickets: bool = False,
) -> dict:
    """
    Runs ONE matched 2-ticket episode for `(arm, task_name)` with complete timing & causal trace!
    """
    if arm not in ALL_TEN_ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    t_ep0 = time.perf_counter()
    foreign_bank = get_foreign_donor_bank(task_name)
    prop_timeout = min(28.0, max(5.0, per_ticket_cap_sec - 1.5))

    # Ticket 1 context depends strictly on the arm's pre-ticket static allowance!
    t1_extra = ""
    if arm == "Static_Indexed_Union":
        # Strong Static_Indexed_Union: receives ALL frozen opposite-project static donors upfront!
        donor_blocks = []
        for d in foreign_bank["donors"]:
            donor_blocks.append(
                f"[Static Foreign Donor {d['id']} from {foreign_bank['source_project']}]\n"
                f"Known cliff: {d['witness_summary']}\nStatic guidance: {d['repair_guidance']}"
            )
        t1_extra = "\n\n".join(donor_blocks)
    elif arm == "Shuffled_Donor":
        p0 = SHUFFLED_PLACEBO_DONORS[0]
        t1_extra = f"[Donor {p0['id']}]\n{p0['witness_summary']}\nGuidance: {p0['repair_guidance']}"
    elif arm == "Matched_Systems_Agent":
        # VeruSAGE-style general systems-verification synthesis checklist (no foreign donor bank)
        t1_extra = (
            "[VeruSAGE-Style Proof Synthesis Strategy]\n"
            "1. Decompose the postcondition into small helper `proof fn` lemmas with explicit `decreases` before filling the target.\n"
            "2. For loops, write complete invariants covering bounds, processed-prefix agreement with the recursive spec, and untouched-suffix framing.\n"
            "3. For bit-level or algebraic steps, isolate `by (bit_vector)` or axiom-instantiating `assert forall ... implies ... by { ... };` blocks."
        )

    tickets = []
    solved = False
    solve_wall_sec = None
    causal_trace = {
        "arm": arm,
        "task": task_name,
        "foreign_donor_project": foreign_bank["source_project"],
        "tplus_to_tminus_triggered": False,
        "tminus_revalidated": False,
        "tminus_replay_sec": 0.0,
        "selected_donor_id": None,
        "tminus_to_tplus_changed_prompt": False,
    }

    # --- TICKET 1 ---
    p1 = build_base_prompt(task_name, t1_extra)
    prop1 = dispatch_isolated_codex_proposal(p1, account_codex_home, model=model, effort=effort, timeout_sec=prop_timeout)
    cand1 = extract_slots_or_code(task_name, prop1["response_text"]) if prop1["ok"] else ""
    eval1 = evaluate_candidate(task_name, cand1, timeout_sec=12.0) if cand1 else {
        "task": task_name, "accepted": False, "reject_reason": "empty_or_timeout_proposal",
        "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "output_tail": prop1["stderr_tail"],
    }
    t1_total = round(prop1["proposal_sec"] + eval1["verus_elapsed_sec"], 4)
    tickets.append({
        "ticket": 1,
        "proposal_sec": prop1["proposal_sec"],
        "verus_sec": eval1["verus_elapsed_sec"],
        "tminus_replay_sec": 0.0,
        "joint_sec": t1_total,
        "timed_out": prop1["timed_out"],
        "accepted": eval1["accepted"],
        "reject_reason": eval1["reject_reason"],
        "verified": eval1["verified"],
        "errors": eval1["errors"],
        "prompt_bytes": prop1["prompt_bytes"],
        "response_bytes": prop1["response_bytes"],
    })
    if eval1["accepted"]:
        solved = True
        solve_wall_sec = round(time.perf_counter() - t_ep0, 4)

    # --- TICKET 2 (run if unsolved OR force_both_tickets for Clock 5-12 price calibration!) ---
    if (not solved) or force_both_tickets:
        diag1 = classify_verus_failure(task_name, eval1, cand1)
        prev_draft = _format_prev_draft_excerpt(prop1["response_text"])
        t2_extra = ""

        if arm == "Best_of_2":
            # Independent second attempt (zero feedback from Ticket 1)
            t2_extra = ""
        elif arm == "Forward_Only":
            # Forward-only: knows positive verified count only (no negative error log or CEX)
            t2_extra = (
                f"[Forward Search Status] Attempt 1 verified {diag1['verified_count']} obligations "
                f"but did not complete the full proof. Propose an alternative complete proof."
            )
        elif arm in ("Flat_Reflexion", "Matched_Systems_Agent"):
            # Strong Flat/Reflexion: receives Attempt 1's own draft + exact Verus error tail
            t2_extra = (
                f"[Attempt 1 Verus Feedback (verified={diag1['verified_count']}, errors={diag1['error_count']}, reject={eval1['reject_reason']})]\n"
                f"{diag1['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}\n\n"
                f"Revise your proof slots to fix ALL remaining Verus errors while preserving immutable code/contracts."
            )
        elif arm == "Target_Only":
            # Live T+ failure classification + target-local min-cut diagnosis (EMPTY foreign donor bank!)
            t2_extra = (
                f"[Target-Only Dual-Tree Diagnosis (Empty Foreign Bank)]\n"
                f"Open obligation tags: {diag1['tags']} | cliff_distance={diag1['cliff_distance']} | "
                f"missing_structural_commitments={diag1['missing_commitments']}\n\n"
                f"[Attempt 1 Verus Error]\n{diag1['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}\n\n"
                f"Isolate the earliest failing obligation/invariant before proving the final postcondition."
            )
        elif arm == "Static_Indexed_Union":
            # Full frozen static foreign donor bank + Attempt 1 draft + target-local Verus error
            # (NO live T+->T- routing, NO live T- Verus revalidation, NO min-cut intervention!)
            t2_extra = (
                f"{t1_extra}\n\n"
                f"[Attempt 1 Verus Error]\n{diag1['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
            )
        elif arm == "Shuffled_Donor":
            p1_d = SHUFFLED_PLACEBO_DONORS[1]
            t2_extra = (
                f"[Placebo Donor {p1_d['id']}]\n{p1_d['witness_summary']}\n{p1_d['repair_guidance']}\n\n"
                f"[Attempt 1 Verus Error]\n{diag1['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
            )
        elif arm == "Mask_Tplus_to_Tminus":
            # Masks T+ -> T- (uses fixed donor 0 regardless of T+ open obligation tags; still replays T- & steers!)
            ok_tm, tm_sec = revalidate_foreign_tminus(foreign_bank)
            causal_trace["tminus_revalidated"] = ok_tm
            causal_trace["tminus_replay_sec"] = round(tm_sec, 4)
            d0 = foreign_bank["donors"][0]
            causal_trace["selected_donor_id"] = d0["id"]
            causal_trace["tminus_to_tplus_changed_prompt"] = True
            t2_extra = (
                f"[Masked T+->T-: Unconditioned Foreign T- Cliff {d0['id']} (Verus revalidated={ok_tm})]\n"
                f"* REFUTED ASSUMPTION: {d0['refuted_assumption']}\n"
                f"* MACHINE-VERIFIED WITNESS: {d0['witness_summary']}\n"
                f"* GUIDANCE: {d0['repair_guidance']}\n\n"
                f"[Attempt 1 Verus Error]\n{diag1['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
            )
        elif arm == "Mask_Tminus_to_Tplus":
            # Masks T- -> T+ (runs T+ diagnosis, selects donor & revalidates T-, but DOES NOT transmit T- to Ticket 2!)
            causal_trace["tplus_to_tminus_triggered"] = True
            best_d = max(
                foreign_bank["donors"],
                key=lambda d: len(set(d["trigger_tags"]) & set(diag1["tags"])),
            )
            ok_tm, tm_sec = revalidate_foreign_tminus(foreign_bank)
            causal_trace["tminus_revalidated"] = ok_tm
            causal_trace["tminus_replay_sec"] = round(tm_sec, 4)
            causal_trace["selected_donor_id"] = best_d["id"]
            causal_trace["tminus_to_tplus_changed_prompt"] = False
            t2_extra = (
                f"[Masked T-->T+: Raw Attempt 1 Verus Error Only]\n{diag1['error_excerpt']}\n\n"
                f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
            )
        elif arm == "Bidirectional_Dual_Tree_Docking":
            # FULL ACTIVE BIDIRECTIONAL DOCKING:
            # 1) T+ frontier diagnosis identifies exact open obligation tags & missing structural commitments.
            causal_trace["tplus_to_tminus_triggered"] = True
            # 2) Route live T+ failure tags to best-matching opposite-project T- donor!
            best_d = max(
                foreign_bank["donors"],
                key=lambda d: len(set(d["trigger_tags"]) & set(diag1["tags"])),
            )
            # 3) Machine-revalidate opposite-project T- universal cliff certificate in Verus BEFORE Ticket 2!
            ok_tm, tm_sec = revalidate_foreign_tminus(foreign_bank)
            causal_trace["tminus_revalidated"] = ok_tm
            causal_trace["tminus_replay_sec"] = round(tm_sec, 4)
            causal_trace["selected_donor_id"] = best_d["id"]
            causal_trace["tminus_to_tplus_changed_prompt"] = ok_tm
            # 4) Deliver verified T- min-cut intervention + live T+ frontier + Attempt 1 draft + exact Verus error!
            if ok_tm:
                t2_extra = (
                    f"[BIDIRECTIONAL DUAL-TREE DOCKING INTERVENTION]\n"
                    f"- Live T+ Frontier: verified={diag1['verified_count']}, open_tags={diag1['tags']}, cliff_distance={diag1['cliff_distance']}\n"
                    f"- Missing structural commitments (min-cut diagnosis): {diag1['missing_commitments']}\n"
                    f"- Target-Revalidated Foreign T- Cliff ({best_d['id']} from {foreign_bank['source_project']}, Verus verified=True in {tm_sec:.2f}s):\n"
                    f"  * REFUTED ASSUMPTION (HARD VETO): {best_d['refuted_assumption']}\n"
                    f"  * MACHINE-VERIFIED WITNESS: {best_d['witness_summary']}\n"
                    f"  * REQUIRED ABSTRACT REPAIR ACTION: {best_d['repair_guidance']}\n\n"
                    f"[Attempt 1 Exact Verus Error]\n{diag1['error_excerpt']}\n\n"
                    f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
                )
            else:
                t2_extra = (
                    f"[Attempt 1 Exact Verus Error (Foreign T- Revalidation Failed; Fallback)]\n{diag1['error_excerpt']}\n\n"
                    f"[Your Attempt 1 Slot Draft]\n{prev_draft}"
                )

        p2 = build_base_prompt(task_name, t2_extra)
        prop2 = dispatch_isolated_codex_proposal(p2, account_codex_home, model=model, effort=effort, timeout_sec=prop_timeout)
        cand2 = extract_slots_or_code(task_name, prop2["response_text"]) if prop2["ok"] else ""
        eval2 = evaluate_candidate(task_name, cand2, timeout_sec=12.0) if cand2 else {
            "task": task_name, "accepted": False, "reject_reason": "empty_or_timeout_proposal",
            "verus_elapsed_sec": 0.0, "verified": 0, "errors": -1, "output_tail": prop2["stderr_tail"],
        }
        t2_total = round(prop2["proposal_sec"] + eval2["verus_elapsed_sec"] + causal_trace["tminus_replay_sec"], 4)
        tickets.append({
            "ticket": 2,
            "proposal_sec": prop2["proposal_sec"],
            "verus_sec": eval2["verus_elapsed_sec"],
            "tminus_replay_sec": causal_trace["tminus_replay_sec"],
            "joint_sec": t2_total,
            "timed_out": prop2["timed_out"],
            "accepted": eval2["accepted"],
            "reject_reason": eval2["reject_reason"],
            "verified": eval2["verified"],
            "errors": eval2["errors"],
            "prompt_bytes": prop2["prompt_bytes"],
            "response_bytes": prop2["response_bytes"],
        })
        if eval2["accepted"] and not solved:
            solved = True
            solve_wall_sec = round(time.perf_counter() - t_ep0, 4)

    total_wall = round(time.perf_counter() - t_ep0, 4)
    eff_par2 = solve_wall_sec if (solved and solve_wall_sec is not None) else 120.0
    return {
        "arm": arm,
        "task": task_name,
        "project": TASKS_META[task_name]["project"],
        "model": model,
        "effort": effort,
        "solved": solved,
        "tickets_used": len(tickets),
        "solve_wall_sec": solve_wall_sec,
        "total_wall_sec": total_wall,
        "par2_sec": eff_par2,
        "causal_trace": causal_trace,
        "tickets": tickets,
    }
