"""
Round 7 Fail-Closed Immutable Proof-Only Verus Evaluator & Source Task Exporter.

Guarantees ZERO cheating:
1. Exports proof-erased solver-facing tasks into dual_tree_verus/tasks/ by stripping ONLY
   designated proof zones (proof helpers, proof{} blocks, loop invariants/decreases),
   while pinning exact SHA-256 of ALL immutable executable code, specs, and contracts.
2. Reconstructs/audits any candidate file by enforcing:
   - Exact byte-for-byte preservation of every immutable non-proof code region (exec body,
     spec fn definitions, requires/ensures contracts, structs, traits, trusted base),
     with ZERO code allowed before segment 0 or after the final immutable segment.
   - Structural containment of every inserted proof slot:
     * NO block comments (`/*` / `*/`) so immutable segments can never be commented out.
     * NO trailing `//` line comment without newline swallowing the next immutable line.
     * Balanced `{}`, `()`, `[]` with running depth NEVER < 0 (blocks early `}` breakout).
     * Inside `PROOF_SLOT_INLINE_*` slots (inside exec fn bodies), ONLY `proof { ... }`
       blocks or `let ghost ...;` bindings are allowed (ZERO exec statements!).
     * Inside `*_INV*` slots (loop headers), ZERO `;` at depth 0 and ZERO exec control flow.
   - Strict ban inside proof zones on: assume, admit, assume_specification, external_body,
     external_fn_specification, external_type_specification, verifier::external, axiom,
     unsafe, rlimit, exec_allows_no_decreases_clause, verifier::skip, #[cfg, macro_rules!,
     include!, unimplemented!, todo!, or any non-proof/non-spec exec `fn`.
   - Verus 0.2025.12.23 verification must exit rc=0 with `0 errors` and `verified >= expected_min_verified`.
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
VERUS_BIN = WORKTREE / "dual_tree_data/tools/verus_2025/verus-x86-linux/verus"
CARGO_BIN = Path.home() / ".cargo/bin"
REF_DIR = WORKTREE / "dual_tree_verus/references"
TASK_DIR = WORKTREE / "dual_tree_verus/tasks"
TMINUS_DIR = WORKTREE / "dual_tree_verus/tminus_proofs"

FORBIDDEN_PATTERNS = [
    (r"\bassume\s*\(", "forbidden_assume"),
    (r"\bassume_specification\b", "forbidden_assume_specification"),
    (r"\badmit\s*\(", "forbidden_admit"),
    (r"external_body", "forbidden_external_body"),
    (r"external_fn_specification", "forbidden_external_fn_spec"),
    (r"external_type_specification", "forbidden_external_type_spec"),
    (r"\baxiom\b", "forbidden_axiom"),
    (r"\bunsafe\b", "forbidden_unsafe"),
    (r"\brlimit\b", "forbidden_rlimit"),
    (r"exec_allows_no_decreases_clause", "forbidden_no_decreases_attr"),
    (r"verifier::skip", "forbidden_verifier_skip"),
    (r"verifier::external\b", "forbidden_verifier_external"),
    (r"#\s*\[\s*cfg\b", "forbidden_cfg_attr"),
    (r"\bmacro_rules!", "forbidden_macro_rules"),
    (r"\binclude!\s*\(", "forbidden_include"),
    (r"\binclude_str!\s*\(", "forbidden_include_str"),
    (r"\binclude_bytes!\s*\(", "forbidden_include_bytes"),
    (r"unimplemented!\s*\(", "forbidden_unimplemented"),
    (r"todo!\s*\(", "forbidden_todo"),
]

# Tasks metadata (expected minimum verified items in Verus output so unchecked targets can't pass!)
TASKS_META = {
    "IR_sup_almost_all_keys_agree": {
        "project": "IronKV",
        "ref_file": REF_DIR / "IR_sup_almost_all_keys_agree_ref.rs",
        "task_file": TASK_DIR / "IR_sup_almost_all_keys_agree.rs",
        "min_verified": 1,
        "target_fn": "sup_almost_all_keys_agree",
    },
    "IR_sup_range_consistent_impl": {
        "project": "IronKV",
        "ref_file": REF_DIR / "IR_sup_range_consistent_impl_ref.rs",
        "task_file": TASK_DIR / "IR_sup_range_consistent_impl.rs",
        "min_verified": 5,
        "target_fn": "sup_range_consistent_impl",
    },
    "MA_sup_any_set": {
        "project": "Allocator",
        "ref_file": REF_DIR / "MA_sup_any_set_ref.rs",
        "task_file": TASK_DIR / "MA_sup_any_set.rs",
        "min_verified": 2,
        "target_fn": "sup_any_set",
    },
    "MA_sup_create_intersect": {
        "project": "Allocator",
        "ref_file": REF_DIR / "MA_sup_create_intersect_ref.rs",
        "task_file": TASK_DIR / "MA_sup_create_intersect.rs",
        "min_verified": 2,
        "target_fn": "sup_create_intersect",
    },
}

SLOT_PATTERN = re.compile(r"(?:// <<< PROOF_SLOT:([A-Z0-9_]+) >>>|/\* (PROOF_SLOT_INLINE_\d+) \*/)")


def strip_proof_zones_with_slots(ref_text: str) -> tuple[str, list[str], list[str]]:
    """
    Replaces every `// <<< XXX_START >>> ... // <<< XXX_END >>>` block AND every
    `proof { ... }` block inside exec bodies (plus top-level helper `proof fn lemma_*` at end of file)
    with explicit proof slot markers!
    Returns (erased_text, immutable_segments_list, slot_names_list).
    """
    # Step 1: Strip explicit marker zones
    text = re.sub(
        r"// <<< ([A-Z0-9_]+)_START >>>.*?// <<< \1_END >>>",
        r"// <<< PROOF_SLOT:\1 >>>",
        ref_text,
        flags=re.DOTALL,
    )

    # Step 2: Strip inline `proof { ... }` blocks inside exec functions (brace-balanced!)
    out = []
    i = 0
    n = len(text)
    slot_idx = 0
    while i < n:
        m = re.match(r"proof\s*\{", text[i:])
        if m:
            j = i + m.end()
            depth = 1
            while j < n and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            slot_idx += 1
            out.append(f"/* PROOF_SLOT_INLINE_{slot_idx} */")
            i = j
        else:
            out.append(text[i])
            i += 1
    text = "".join(out)

    # Step 3: Strip trailing top-level `proof fn lemma_*` helpers (after `impl CommitMask { ... }` in MA tasks)
    m_trail = re.search(r"\nproof fn lemma_", text)
    if m_trail:
        m_end = re.search(r"\n\}\s*//\s*verus!", text[m_trail.start():])
        if m_end:
            cut_end = m_trail.start() + m_end.start()
            text = text[:m_trail.start()] + "\n// <<< PROOF_SLOT:TRAILING_HELPERS >>>\n" + text[cut_end:]

    # Extract immutable segments & slot names in exact order
    immutable_segments = []
    slot_names = []
    last = 0
    for m in SLOT_PATTERN.finditer(text):
        immutable_segments.append(text[last:m.start()])
        slot_names.append(m.group(1) or m.group(2))
        last = m.end()
    immutable_segments.append(text[last:])
    return text, immutable_segments, slot_names


def strip_proof_zones_from_ref(ref_text: str) -> tuple[str, list[str]]:
    erased, imm_segs, _ = strip_proof_zones_with_slots(ref_text)
    return erased, imm_segs


def export_all_source_tasks() -> dict:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, meta in TASKS_META.items():
        ref_text = meta["ref_file"].read_text(encoding="utf-8")
        erased, imm_segs, slot_names = strip_proof_zones_with_slots(ref_text)
        meta["task_file"].write_text(erased, encoding="utf-8")
        seg_hashes = [hashlib.sha256(s.strip().encode("utf-8")).hexdigest() for s in imm_segs]
        manifest[name] = {
            "project": meta["project"],
            "target_fn": meta["target_fn"],
            "task_file": str(meta["task_file"]),
            "task_sha256": hashlib.sha256(erased.encode("utf-8")).hexdigest(),
            "ref_sha256": hashlib.sha256(ref_text.encode("utf-8")).hexdigest(),
            "slot_names": slot_names,
            "num_immutable_segments": len(imm_segs),
            "immutable_segment_hashes": seg_hashes,
        }
    return manifest


def _strip_line_comments_and_strings(code: str) -> str:
    """Strips `//...` line comments and double-quoted string literals for safe delimiter/statement scanning."""
    out = []
    i = 0
    n = len(code)
    in_str = False
    while i < n:
        ch = code[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append('""')
            i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            while i < n and code[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _check_balanced_delimiters(code_clean: str) -> bool:
    """Ensures `{}`, `()`, `[]` are balanced and depth NEVER drops below 0 at any point."""
    stack = []
    pairs = {"}": "{", ")": "(", "]": "["}
    for ch in code_clean:
        if ch in "{([":
            stack.append(ch)
        elif ch in "})]":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return len(stack) == 0


def _check_inline_exec_slot_only_proof_or_ghost(code_clean: str) -> bool:
    """
    Inside `PROOF_SLOT_INLINE_*` (inside an immutable `pub fn` body), verify EVERY top-level
    construct (at brace depth 0) is strictly `proof { ... }` or `let ghost ...;`.
    Blocks injecting executable statements (`return`, `break`, assignments, exec calls) into exec fn!
    """
    s = code_clean.strip()
    if not s:
        return True
    i = 0
    n = len(s)
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break
        # Case 1: `proof { ... }`
        m_proof = re.match(r"proof\s*\{", s[i:])
        if m_proof:
            j = i + m_proof.end()
            depth = 1
            while j < n and depth > 0:
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                j += 1
            if depth != 0:
                return False
            i = j
            if i < n and s[i] == ";":
                i += 1
            continue
        # Case 2: `let ghost ...;`
        m_ghost = re.match(r"let\s+ghost\b", s[i:])
        if m_ghost:
            j = i + m_ghost.end()
            depth = 0
            found_semi = False
            while j < n:
                if s[j] in "{([":
                    depth += 1
                elif s[j] in "})]":
                    depth -= 1
                elif s[j] == ";" and depth == 0:
                    found_semi = True
                    j += 1
                    break
                j += 1
            if not found_semi:
                return False
            i = j
            continue
        # Any other top-level statement inside an exec body is FORBIDDEN!
        return False
    return True


def _audit_single_slot_chunk(c_idx: int, slot_name: str, raw_chunk: str) -> tuple[bool, str]:
    """Audits one inserted proof slot chunk for structural containment and soundness."""
    # Allow untouched bare placeholder `/* PROOF_SLOT_INLINE_k */` only
    chunk_no_placeholder = re.sub(r"/\*\s*PROOF_SLOT_INLINE_\d+\s*\*/", "", raw_chunk)

    # 1. Ban ALL block comments (`/*` or `*/`) so candidate can NEVER engulf immutable segments!
    if "/*" in chunk_no_placeholder or "*/" in chunk_no_placeholder:
        return False, f"forbidden_block_comment_in_slot_{c_idx}"

    # 2. Ban trailing `//` comment on final line immediately preceding next immutable segment!
    last_line = chunk_no_placeholder.split("\n")[-1]
    if "//" in last_line:
        return False, f"trailing_line_comment_swallow_in_slot_{c_idx}"

    chunk_clean = _strip_line_comments_and_strings(chunk_no_placeholder)

    # 3. Require balanced delimiters with running depth NEVER < 0
    if not _check_balanced_delimiters(chunk_clean):
        return False, f"unbalanced_delimiters_in_slot_{c_idx}"

    # 4. Forbidden soundness & compiler escapes
    for pat, reason in FORBIDDEN_PATTERNS:
        if re.search(pat, chunk_clean):
            return False, f"{reason}_in_slot_{c_idx}"

    # 5. Ban exec `fn` inside proof slots (only `proof fn` or `spec fn` allowed!)
    for fm in re.finditer(r"(^|[^\w])fn\s+[A-Za-z_]", chunk_clean):
        prefix = chunk_clean[max(0, fm.start() - 35):fm.start() + 1]
        if not re.search(r"\b(proof|spec)\s+$", prefix):
            return False, f"forbidden_exec_fn_in_slot_{c_idx}"

    # 6. Slot-specific containment
    if slot_name.startswith("PROOF_SLOT_INLINE_"):
        if not _check_inline_exec_slot_only_proof_or_ghost(chunk_clean):
            return False, f"forbidden_exec_stmt_in_inline_slot_{c_idx}"
    elif "INV" in slot_name:
        if re.search(r"\b(return|break|continue)\b", chunk_clean):
            return False, f"forbidden_control_flow_in_inv_slot_{c_idx}"
        depth = 0
        for ch in chunk_clean:
            if ch in "{([":
                depth += 1
            elif ch in "})]":
                depth -= 1
            elif ch == ";" and depth == 0:
                return False, f"forbidden_semicolon_in_inv_slot_{c_idx}"

    return True, "SLOT_OK"


def check_candidate_immutability_and_safety(task_name: str, candidate_code: str) -> tuple[bool, str, list[str]]:
    """
    Fail-closed static integrity audit with delimiter-aware segment alignment:
    1) Verifies EVERY immutable segment of the task appears in exact order inside candidate_code
       with ZERO non-whitespace code before segment 0 or after the final immutable segment.
       Uses depth-aware backtracking so an immutable segment like `} else {` never falsely
       collides with an inner `} else {` inside a candidate's balanced `proof { ... }` block!
    2) Audits EVERY inserted proof-slot chunk against all structural containment & soundness rules.
    """
    meta = TASKS_META[task_name]
    ref_text = meta["ref_file"].read_text(encoding="utf-8")
    _, imm_segs, slot_names = strip_proof_zones_with_slots(ref_text)

    segs_stripped = [s.strip() for s in imm_segs]
    n_segs = len(segs_stripped)

    # Match segment 0 first (must have empty prefix!)
    found0 = candidate_code.find(segs_stripped[0], 0)
    if found0 == -1:
        return False, "immutable_segment_tampered_or_missing_0", []
    if candidate_code[:found0].strip():
        return False, "forbidden_prefix_before_seg0", []
    pos0 = found0 + len(segs_stripped[0])

    # Backtracking alignment across remaining segments; tracks most informative reject reason on failure
    best_reject = [None]

    def _align(idx: int, cur_pos: int, acc_chunks: list[str]) -> tuple[bool, list[str]]:
        if idx == n_segs:
            if candidate_code[cur_pos:].strip():
                if best_reject[0] is None:
                    best_reject[0] = "forbidden_suffix_after_last_seg"
                return False, []
            return True, acc_chunks

        seg = segs_stripped[idx]
        slot_name = slot_names[idx - 1] if (idx - 1) < len(slot_names) else f"SLOT_{idx - 1}"
        if not seg:
            return _align(idx + 1, cur_pos, acc_chunks)

        search_from = cur_pos
        found_any = False
        while True:
            f = candidate_code.find(seg, search_from)
            if f == -1:
                break
            found_any = True
            raw_chunk = candidate_code[cur_pos:f]
            ok_slot, reason_slot = _audit_single_slot_chunk(idx - 1, slot_name, raw_chunk)
            if ok_slot:
                ok_rest, full_chunks = _align(idx + 1, f + len(seg), acc_chunks + [raw_chunk])
                if ok_rest:
                    return True, full_chunks
            else:
                if best_reject[0] is None:
                    best_reject[0] = reason_slot
            search_from = f + 1

        if not found_any and best_reject[0] is None:
            best_reject[0] = f"immutable_segment_tampered_or_missing_{idx}"
        return False, []

    ok, chunks = _align(1, pos0, [])
    if ok:
        return True, "IMMUTABLE_OK", chunks
    return False, best_reject[0] or "immutability_alignment_failed", []


def run_verus_code(code: str, timeout_sec: float = 25.0) -> dict:
    env = os.environ.copy()
    env["PATH"] = f"{CARGO_BIN}:{env.get('PATH', '')}"
    with tempfile.TemporaryDirectory(prefix="verus_eval_") as td:
        fp = Path(td) / "candidate.rs"
        fp.write_text(code, encoding="utf-8")
        t0 = time.perf_counter()
        try:
            r = subprocess.run(
                [str(VERUS_BIN), "--triggers-mode", "silent", "-A", "deprecated", str(fp)],
                env=env, capture_output=True, text=True, timeout=timeout_sec,
            )
            dt = time.perf_counter() - t0
            out = r.stdout + "\n" + r.stderr
            m = re.search(r"verification results::\s*(\d+)\s+verified,\s*(\d+)\s+errors", out)
            verified = int(m.group(1)) if m else 0
            errors = int(m.group(2)) if m else -1
            return {
                "rc": r.returncode,
                "elapsed_sec": round(dt, 4),
                "verified": verified,
                "errors": errors,
                "timed_out": False,
                "output_tail": out.strip()[-1500:],
            }
        except subprocess.TimeoutExpired:
            return {
                "rc": -1,
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "verified": 0,
                "errors": -1,
                "timed_out": True,
                "output_tail": "TIMEOUT",
            }


def evaluate_candidate(task_name: str, candidate_code: str, timeout_sec: float = 25.0) -> dict:
    ok_imm, imm_reason, _ = check_candidate_immutability_and_safety(task_name, candidate_code)
    if not ok_imm:
        return {
            "task": task_name,
            "accepted": False,
            "reject_reason": imm_reason,
            "verus_elapsed_sec": 0.0,
            "verified": 0,
            "errors": -1,
            "output_tail": f"IMMUTABILITY_OR_SAFETY_REJECT: {imm_reason}",
        }
    vres = run_verus_code(candidate_code, timeout_sec=timeout_sec)
    min_v = TASKS_META[task_name]["min_verified"]
    accepted = (vres["rc"] == 0 and vres["errors"] == 0 and vres["verified"] >= min_v and not vres["timed_out"])
    return {
        "task": task_name,
        "accepted": accepted,
        "reject_reason": None if accepted else ("verus_timeout" if vres["timed_out"] else "verus_failed"),
        "verus_elapsed_sec": vres["elapsed_sec"],
        "verified": vres["verified"],
        "errors": vres["errors"],
        "output_tail": vres["output_tail"],
    }


if __name__ == "__main__":
    m = export_all_source_tasks()
    print(json.dumps(m, indent=2))
