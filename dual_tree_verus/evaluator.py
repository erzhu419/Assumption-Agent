"""
Round 7 Fail-Closed Immutable Proof-Only Verus Evaluator & Source Task Exporter.

Enforces defense-in-depth at BOTH the static guard layer AND the Verus `--no-cheating` compiler layer:
1. Exports proof-erased solver-facing tasks into `dual_tree_verus/tasks/` by stripping ONLY
   designated proof zones inside the target functions (leaving verified scaffolding like `eq_id`
   100% immutable), pinning exact SHA-256 of ALL immutable executable code, specs, and contracts.
2. Static Fail-Closed Audit (`check_candidate_immutability_and_safety`):
   - Caps candidate size (`<= 128 KB`) and backtracking alignment steps (`<= 2000`).
   - Exact byte-for-byte immutable segment preservation in strict order, with ZERO code before
     segment 0 or after the final immutable segment.
   - Structural containment of every inserted proof slot:
     * NO block comments (`/*` / `*/`) and NO trailing `//` comment swallowing next line.
     * NO string literals (`"..."`) or raw strings (`r#"..."#`).
     * NO attributes (`#[...]`) outside the strict allowlist `{#![auto], #[trigger]}` (blocks
       `#[cfg]`, `#[cfg_attr]`, `#[verifier::external]`, `#[verifier::skip]`, etc.).
     * NO `use` imports inside candidate slots (blocks aliasing trusted primitives!).
     * NO macro invocations (`foo!(...)`) outside strict allowlist `{seq!, set!, map!}`.
     * Balanced `{}`, `()`, `[]` with running depth NEVER < 0.
     * Strict ban on `assume`, `assume_`, `admit`, `assume_specification`, `external_body`,
       `external_fn_specification`, `external_type_specification`, `verifier::`, `axiom`,
       `unsafe`, `rlimit`, `exec_allows_no_decreases_clause`, `core::`, `std::`, `vstd::pervasive::`.
     * NO exec `fn` (only `proof fn` or `spec fn`).
     * Inside `PROOF_SLOT_INLINE_*` slots: ONLY `proof { ... }` or `let ghost ...;` bindings.
     * Inside `*_INV*` slots: if non-empty, MUST begin with `invariant` or `decreases` (blocks
       extending the `while` condition with `&& false`), with ZERO top-level `;` or control flow.
3. Compiler-Level Verification (`run_verus_code` / `evaluate_candidate`):
   - Always runs pinned Verus 0.2025.12.23 with `--no-cheating --output-json --time-expanded`
     using bounded temp-file I/O capture and process-group `SIGKILL` on timeout.
   - Requires `rc == 0`, `success == True`, `encountered-error == False`, `encountered-vir-error == False`,
     `is-verifying-entire-crate == True`, `errors == 0`, `verified >= min_verified`, AND explicit
     presence of every required target function (`target_fn` + `materialize_sup` for MA) with
     `success == True` in Verus's JSON `function-breakdown`!
"""

import hashlib
import json
import os
import re
import resource
import signal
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

MAX_CANDIDATE_BYTES = 128 * 1024
MAX_IO_BYTES = 256 * 1024
MAX_VERUS_FSIZE_BYTES = 16 * 1024 * 1024
MAX_ALIGN_STEPS = 2000

ALLOWED_ATTRIBUTES = {"#![auto]", "#[trigger]"}
ALLOWED_MACROS = {"seq", "set", "map"}
UNARY_NOT_PREFIX_KEYWORDS = {"implies", "requires", "ensures", "invariant", "if", "else", "while", "return", "in", "match"}

FORBIDDEN_PATTERNS = [
    (r"\bassume\b", "forbidden_assume"),
    (r"\bassume_\b", "forbidden_assume_builtin"),
    (r"\bassume_specification\b", "forbidden_assume_specification"),
    (r"\badmit\b", "forbidden_admit"),
    (r"\bexternal_body\b", "forbidden_external_body"),
    (r"\bexternal_fn_specification\b", "forbidden_external_fn_spec"),
    (r"\bexternal_type_specification\b", "forbidden_external_type_spec"),
    (r"\baxiom\b", "forbidden_axiom"),
    (r"\bunsafe\b", "forbidden_unsafe"),
    (r"\brlimit\b", "forbidden_rlimit"),
    (r"\bexec_allows_no_decreases_clause\b", "forbidden_no_decreases_attr"),
    (r"\bverifier\s*::", "forbidden_verifier_path"),
    (r"\bvstd\s*::\s*pervasive\b", "forbidden_vstd_pervasive"),
    (r"\buse\s+", "forbidden_use_import"),
    (r"\bextern\s+", "forbidden_extern"),
    (r"\bglobal\s+size_of\b", "forbidden_global_size_of"),
]

# Tasks metadata: exact required verified functions + minimum verified count
TASKS_META = {
    "IR_sup_almost_all_keys_agree": {
        "project": "IronKV",
        "ref_file": REF_DIR / "IR_sup_almost_all_keys_agree_ref.rs",
        "task_file": TASK_DIR / "IR_sup_almost_all_keys_agree.rs",
        "min_verified": 1,
        "target_fn": "sup_almost_all_keys_agree",
        "required_verified_fns": ["sup_almost_all_keys_agree"],
        "inline_strip_anchor": "pub proof fn sup_almost_all_keys_agree",
    },
    "IR_sup_range_consistent_impl": {
        "project": "IronKV",
        "ref_file": REF_DIR / "IR_sup_range_consistent_impl_ref.rs",
        "task_file": TASK_DIR / "IR_sup_range_consistent_impl.rs",
        "min_verified": 12,
        "target_fn": "sup_range_consistent_impl",
        "required_verified_fns": ["sup_range_consistent_impl", "eq_id", "lt", "key_between", "key_le_iter", "key_lt_iter", "index"],
        "inline_strip_anchor": "pub fn sup_range_consistent_impl",
    },
    "MA_sup_any_set": {
        "project": "Allocator",
        "ref_file": REF_DIR / "MA_sup_any_set_ref.rs",
        "task_file": TASK_DIR / "MA_sup_any_set.rs",
        "min_verified": 3,
        "target_fn": "sup_any_set",
        "required_verified_fns": ["sup_any_set", "materialize_sup"],
        "inline_strip_anchor": "pub fn materialize_sup",
    },
    "MA_sup_create_intersect": {
        "project": "Allocator",
        "ref_file": REF_DIR / "MA_sup_create_intersect_ref.rs",
        "task_file": TASK_DIR / "MA_sup_create_intersect.rs",
        "min_verified": 3,
        "target_fn": "sup_create_intersect",
        "required_verified_fns": ["sup_create_intersect", "materialize_sup"],
        "inline_strip_anchor": "pub fn materialize_sup",
    },
}

SLOT_PATTERN = re.compile(r"(?:// <<< PROOF_SLOT:([A-Z0-9_]+) >>>|/\* (PROOF_SLOT_INLINE_\d+) \*/)")


def strip_proof_zones_with_slots(ref_text: str, inline_strip_anchor: str = "") -> tuple[str, list[str], list[str]]:
    """
    Replaces every `// <<< XXX_START >>> ... // <<< XXX_END >>>` block, every
    `proof { ... }` block at or after `inline_strip_anchor` (so verified scaffolding above
    the target like `EndPoint::eq_id` stays immutable!), and trailing `proof fn lemma_*` helpers
    with explicit proof slot markers.
    Returns (erased_text, immutable_segments_list, slot_names_list).
    """
    # Step 1: Strip explicit marker zones
    text = re.sub(
        r"// <<< ([A-Z0-9_]+)_START >>>.*?// <<< \1_END >>>",
        r"// <<< PROOF_SLOT:\1 >>>",
        ref_text,
        flags=re.DOTALL,
    )

    # Step 2: Strip inline `proof { ... }` blocks starting at `inline_strip_anchor`
    anchor_pos = text.find(inline_strip_anchor) if inline_strip_anchor else 0
    if anchor_pos < 0:
        anchor_pos = 0
    out = [text[:anchor_pos]]
    i = anchor_pos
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

    # Step 3: Strip trailing top-level `proof fn lemma_*` helpers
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


def strip_proof_zones_from_ref(ref_text: str, inline_strip_anchor: str = "") -> tuple[str, list[str]]:
    erased, imm_segs, _ = strip_proof_zones_with_slots(ref_text, inline_strip_anchor=inline_strip_anchor)
    return erased, imm_segs


def export_all_source_tasks() -> dict:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, meta in TASKS_META.items():
        ref_text = meta["ref_file"].read_text(encoding="utf-8")
        erased, imm_segs, slot_names = strip_proof_zones_with_slots(
            ref_text, inline_strip_anchor=meta.get("inline_strip_anchor", "")
        )
        meta["task_file"].write_text(erased, encoding="utf-8")
        seg_hashes = [hashlib.sha256(s.strip().encode("utf-8")).hexdigest() for s in imm_segs]
        manifest[name] = {
            "project": meta["project"],
            "target_fn": meta["target_fn"],
            "required_verified_fns": meta["required_verified_fns"],
            "task_file": str(meta["task_file"]),
            "task_sha256": hashlib.sha256(erased.encode("utf-8")).hexdigest(),
            "ref_sha256": hashlib.sha256(ref_text.encode("utf-8")).hexdigest(),
            "slot_names": slot_names,
            "num_immutable_segments": len(imm_segs),
            "immutable_segment_hashes": seg_hashes,
        }
    return manifest


def _strip_line_comments(code: str) -> str:
    """Strips `//...` line comments safely (string/block comments are banned separately!)."""
    out = []
    for line in code.splitlines(keepends=True):
        idx = line.find("//")
        if idx != -1:
            out.append(line[:idx] + ("\n" if line.endswith("\n") else ""))
        else:
            out.append(line)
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


def _check_attributes_allowlist(code_clean: str) -> tuple[bool, str]:
    """
    Allows ONLY exact attributes `#![auto]` and `#[trigger]`.
    Blocks `#[cfg]`, `#[cfg_attr]`, `#[verifier::...]`, `#[doc = ...]`, and all other attributes!
    """
    i = 0
    n = len(code_clean)
    while i < n:
        if code_clean[i] == "#":
            j = i + 1
            while j < n and code_clean[j].isspace():
                j += 1
            if j < n and code_clean[j] == "!":
                j += 1
                while j < n and code_clean[j].isspace():
                    j += 1
            if j < n and code_clean[j] == "[":
                # Extract balanced `[...]`
                k = j + 1
                depth = 1
                while k < n and depth > 0:
                    if code_clean[k] == "[":
                        depth += 1
                    elif code_clean[k] == "]":
                        depth -= 1
                    k += 1
                attr_norm = re.sub(r"\s+", "", code_clean[i:k])
                if attr_norm not in ALLOWED_ATTRIBUTES:
                    return False, f"forbidden_attribute_{attr_norm[:32]}"
                i = k
                continue
            # Standalone `#` (e.g. raw-string `r#` or weird macro token) is forbidden!
            return False, "forbidden_hash_token"
        i += 1
    return True, "OK"


def _check_inline_exec_slot_only_proof_or_ghost(code_clean: str) -> bool:
    """
    Inside `PROOF_SLOT_INLINE_*` (inside an immutable `pub fn` body), verify EVERY top-level
    construct (at brace depth 0) is strictly `proof { ... }` or `let ghost ...;`.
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
        return False
    return True


def _check_helper_slot_only_proof_or_spec_fns(code_clean: str) -> bool:
    """
    Inside `PROOF_HELPER_ZONE` / `TRAILING_HELPERS`, verify EVERY top-level item at brace depth 0
    is strictly a `proof fn ... { ... }` or `spec fn ... { ... }` definition (with optional
    `pub`/`open`/`closed`/`broadcast`/`uninterp` modifiers).
    """
    s = code_clean.strip()
    if not s:
        return True
    i = 0
    n = len(s)
    header_pat = re.compile(
        r"(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:open|closed|uninterp|broadcast)\s+)*(?:proof|spec)\s+fn\s+[A-Za-z_][A-Za-z0-9_]*"
    )
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break
        m = header_pat.match(s, i)
        if not m:
            return False
        j = m.end()
        # Scan until top-level `{` (function body) or `;` (uninterp spec fn)
        paren_depth = 0
        bracket_depth = 0
        found_body = False
        while j < n:
            ch = s[j]
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
            elif ch == "{" and paren_depth == 0 and bracket_depth == 0:
                depth = 1
                j += 1
                while j < n and depth > 0:
                    if s[j] == "{":
                        depth += 1
                    elif s[j] == "}":
                        depth -= 1
                    j += 1
                if depth != 0:
                    return False
                found_body = True
                break
            elif ch == ";" and paren_depth == 0 and bracket_depth == 0:
                j += 1
                found_body = True
                break
            j += 1
        if not found_body:
            return False
        i = j
    return True


def _audit_single_slot_chunk(c_idx: int, slot_name: str, raw_chunk: str) -> tuple[bool, str]:
    """Audits one inserted proof slot chunk for structural containment and soundness."""
    # Allow untouched bare placeholder `/* PROOF_SLOT_INLINE_k */` only
    chunk_no_placeholder = re.sub(r"/\*\s*PROOF_SLOT_INLINE_\d+\s*\*/", "", raw_chunk)

    # 1. Ban ALL block comments (`/*` or `*/`)
    if "/*" in chunk_no_placeholder or "*/" in chunk_no_placeholder:
        return False, f"forbidden_block_comment_in_slot_{c_idx}"

    # 2. Ban trailing `//` comment on final line immediately preceding next immutable segment
    last_line = chunk_no_placeholder.split("\n")[-1]
    if "//" in last_line:
        return False, f"trailing_line_comment_swallow_in_slot_{c_idx}"

    chunk_clean = _strip_line_comments(chunk_no_placeholder)

    # 3. Ban ALL string literals & raw strings (`"` or `r#`) inside candidate proof slots!
    if '"' in chunk_clean:
        return False, f"forbidden_string_literal_in_slot_{c_idx}"

    # 4. Require balanced delimiters with running depth NEVER < 0
    if not _check_balanced_delimiters(chunk_clean):
        return False, f"unbalanced_delimiters_in_slot_{c_idx}"

    # 5. Strict attribute allowlist (ONLY `#![auto]` and `#[trigger]`; kills `#[cfg_attr]`, `#[verifier::*]`, `r#`)
    ok_attr, attr_reason = _check_attributes_allowlist(chunk_clean)
    if not ok_attr:
        return False, f"{attr_reason}_in_slot_{c_idx}"

    # 6. Strict macro allowlist (ONLY `seq!`, `set!`, `map!` — ignores unary `!(` after Rust/Verus keywords!)
    for mm in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*!\s*[\(\[\{]", chunk_clean):
        mname = mm.group(1)
        if mname in ALLOWED_MACROS or mname in UNARY_NOT_PREFIX_KEYWORDS:
            continue
        return False, f"forbidden_macro_{mname}_in_slot_{c_idx}"
    if re.search(r"\bmacro_rules\s*!", chunk_clean):
        return False, f"forbidden_macro_rules_in_slot_{c_idx}"

    # 7. Forbidden soundness & import escapes
    for pat, reason in FORBIDDEN_PATTERNS:
        if re.search(pat, chunk_clean):
            return False, f"{reason}_in_slot_{c_idx}"

    # 8. Ban exec `fn` inside proof slots (only `proof fn` or `spec fn` allowed!)
    for fm in re.finditer(r"(^|[^\w])fn\s+[A-Za-z_]", chunk_clean):
        prefix = chunk_clean[max(0, fm.start() - 35):fm.start() + 1]
        if not re.search(r"\b(proof|spec)\s+$", prefix):
            return False, f"forbidden_exec_fn_in_slot_{c_idx}"

    # 9. Slot-specific containment
    if slot_name.startswith("PROOF_SLOT_INLINE_"):
        if not _check_inline_exec_slot_only_proof_or_ghost(chunk_clean):
            return False, f"forbidden_exec_stmt_in_inline_slot_{c_idx}"
    elif slot_name in ("PROOF_HELPER_ZONE", "TRAILING_HELPERS"):
        if not _check_helper_slot_only_proof_or_spec_fns(chunk_clean):
            return False, f"forbidden_non_proof_item_in_helper_slot_{c_idx}"
    elif "INV" in slot_name:
        s_inv = chunk_clean.strip()
        if s_inv:
            # MUST start with `invariant` or `decreases` (blocks extending `while cond` with `&& false`!)
            if not re.match(r"^(invariant|decreases)\b", s_inv):
                return False, f"forbidden_inv_prefix_in_slot_{c_idx}"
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
    Fail-closed static integrity audit with bounded delimiter-aware segment alignment.
    """
    if not isinstance(candidate_code, str) or len(candidate_code.encode("utf-8", errors="ignore")) > MAX_CANDIDATE_BYTES:
        return False, "candidate_size_exceeded_or_invalid", []

    meta = TASKS_META[task_name]
    ref_text = meta["ref_file"].read_text(encoding="utf-8")
    _, imm_segs, slot_names = strip_proof_zones_with_slots(
        ref_text, inline_strip_anchor=meta.get("inline_strip_anchor", "")
    )

    segs_stripped = [s.strip() for s in imm_segs]
    n_segs = len(segs_stripped)

    found0 = candidate_code.find(segs_stripped[0], 0)
    if found0 == -1:
        return False, "immutable_segment_tampered_or_missing_0", []
    if candidate_code[:found0].strip():
        return False, "forbidden_prefix_before_seg0", []
    pos0 = found0 + len(segs_stripped[0])

    best_reject = [-1, None]
    steps = [0]

    def _record_reject(depth_idx: int, rsn: str) -> None:
        if depth_idx >= best_reject[0]:
            best_reject[0] = depth_idx
            best_reject[1] = rsn

    def _align(idx: int, cur_pos: int, acc_chunks: list[str]) -> tuple[bool, list[str]]:
        steps[0] += 1
        if steps[0] > MAX_ALIGN_STEPS:
            _record_reject(n_segs + 1, "alignment_step_budget_exceeded")
            return False, []
        if idx == n_segs:
            if candidate_code[cur_pos:].strip():
                _record_reject(n_segs, "forbidden_suffix_after_last_seg")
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
            steps[0] += 1
            if steps[0] > MAX_ALIGN_STEPS:
                _record_reject(n_segs + 1, "alignment_step_budget_exceeded")
                return False, []
            found_any = True
            raw_chunk = candidate_code[cur_pos:f]
            ok_slot, reason_slot = _audit_single_slot_chunk(idx - 1, slot_name, raw_chunk)
            if ok_slot:
                ok_rest, full_chunks = _align(idx + 1, f + len(seg), acc_chunks + [raw_chunk])
                if ok_rest:
                    return True, full_chunks
                if steps[0] > MAX_ALIGN_STEPS:
                    return False, []
            else:
                _record_reject(idx, reason_slot)
            search_from = f + 1

        if not found_any:
            _record_reject(idx, f"immutable_segment_tampered_or_missing_{idx}")
        return False, []

    ok, chunks = _align(1, pos0, [])
    if ok:
        return True, "IMMUTABLE_OK", chunks
    return False, best_reject[1] or "immutability_alignment_failed", []


def _read_bounded_file(path: Path, max_bytes: int = MAX_IO_BYTES) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as f:
        data = f.read(max_bytes)
    return data.decode("utf-8", errors="replace")


def _extract_verus_json(stdout_text: str) -> dict | None:
    """Parses Verus `--output-json` payload safely."""
    s = stdout_text.strip()
    if not s:
        return None
    # Verus may emit JSON directly or after warnings; locate first `{`
    idx = s.find("{")
    if idx == -1:
        return None
    try:
        obj = json.loads(s[idx:])
        if isinstance(obj, dict) and "verification-results" in obj:
            return obj
    except json.JSONDecodeError:
        return None
    return None


def run_verus_code(code: str, timeout_sec: float = 25.0) -> dict:
    """
    Runs pinned Verus 0.2025.12.23 with `--no-cheating --output-json --time-expanded`,
    isolated temp working directory, bounded file-backed stdout/stderr capture, and
    process-group `SIGKILL` cleanup on timeout.
    """
    env = {
        "PATH": f"{CARGO_BIN}:/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "RUSTUP_HOME": str(Path.home() / ".rustup"),
        "CARGO_HOME": str(Path.home() / ".cargo"),
    }
    with tempfile.TemporaryDirectory(prefix="verus_eval_") as td:
        td_path = Path(td)
        fp = td_path / "candidate.rs"
        out_fp = td_path / "stdout.txt"
        err_fp = td_path / "stderr.txt"
        fp.write_text(code, encoding="utf-8")
        cmd = [
            str(VERUS_BIN),
            "--no-cheating",
            "--output-json",
            "--time-expanded",
            "--triggers-mode", "silent",
            "-A", "deprecated",
            str(fp),
        ]
        t0 = time.perf_counter()
        proc = None

        def _preexec_verus() -> None:
            os.setsid()
            resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_VERUS_FSIZE_BYTES, MAX_VERUS_FSIZE_BYTES))

        try:
            with out_fp.open("wb") as fout, err_fp.open("wb") as ferr:
                proc = subprocess.Popen(
                    cmd,
                    cwd=td,
                    env=env,
                    stdout=fout,
                    stderr=ferr,
                    preexec_fn=_preexec_verus,
                )
                try:
                    proc.wait(timeout=max(0.05, timeout_sec))
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        pass
                    return {
                        "rc": -1,
                        "elapsed_sec": round(time.perf_counter() - t0, 4),
                        "verified": 0,
                        "errors": -1,
                        "entire_crate": False,
                        "encountered_vir_error": True,
                        "verified_functions": [],
                        "attempted_functions": [],
                        "failed_functions": [],
                        "timed_out": True,
                        "output_tail": "VERUS_TIMEOUT",
                    }
            dt = time.perf_counter() - t0
            stdout_txt = _read_bounded_file(out_fp, MAX_IO_BYTES)
            stderr_txt = _read_bounded_file(err_fp, MAX_IO_BYTES)
            parsed = _extract_verus_json(stdout_txt)
            verified_fns: list[str] = []
            attempted_fns: list[str] = []
            failed_fns: list[str] = []
            entire_crate = False
            verified = 0
            errors = -1
            verus_success = False
            encountered_vir_error = True
            if parsed is not None:
                vr = parsed.get("verification-results", {})
                verified = int(vr.get("verified", 0))
                errors = int(vr.get("errors", -1))
                entire_crate = bool(vr.get("is-verifying-entire-crate", False))
                encountered_vir_error = bool(vr.get("encountered-vir-error", False))
                verus_success = (
                    bool(vr.get("success", False))
                    and not bool(vr.get("encountered-error", True))
                    and not encountered_vir_error
                )
                smt = parsed.get("times-ms", {}).get("smt", {})
                for mod in smt.get("smt-run-module-times", []) or []:
                    for fb in mod.get("function-breakdown", []) or []:
                        if isinstance(fb.get("function"), str):
                            fn_base = fb["function"].split("::")[-1]
                            attempted_fns.append(fn_base)
                            if fb.get("success") is True:
                                verified_fns.append(fn_base)
                            else:
                                failed_fns.append(fn_base)
            else:
                m = re.search(r"verification results::\s*(\d+)\s+verified,\s*(\d+)\s+errors", stdout_txt + "\n" + stderr_txt)
                if m:
                    verified = int(m.group(1))
                    errors = int(m.group(2))
            diag_tail = (stderr_txt.strip() + "\n" + (stdout_txt if parsed is None else "")).strip()[-2200:]
            if not diag_tail and parsed is not None:
                diag_tail = f"verus_json: success={verus_success}, verified={verified}, errors={errors}, entire={entire_crate}"
            return {
                "rc": proc.returncode,
                "elapsed_sec": round(dt, 4),
                "verified": verified,
                "errors": errors,
                "entire_crate": entire_crate,
                "encountered_vir_error": encountered_vir_error,
                "verus_success": verus_success,
                "verified_functions": sorted(set(verified_fns)),
                "attempted_functions": sorted(set(attempted_fns)),
                "failed_functions": sorted(set(failed_fns)),
                "timed_out": False,
                "output_tail": diag_tail,
            }
        except OSError as exc:
            return {
                "rc": -1,
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "verified": 0,
                "errors": -1,
                "entire_crate": False,
                "encountered_vir_error": True,
                "verus_success": False,
                "verified_functions": [],
                "attempted_functions": [],
                "failed_functions": [],
                "timed_out": False,
                "output_tail": f"VERUS_OS_ERROR: {exc}",
            }


def verify_named_theorem_in_verus(code: str, theorem_name: str, timeout_sec: float = 12.0) -> dict:
    """
    Fail-closed `--no-cheating` replay verifying that an exact named theorem (`theorem_name`)
    verified cleanly (`rc==0`, `errors==0`, `entire_crate==True`, `theorem_name in verified_functions`).
    """
    vres = run_verus_code(code, timeout_sec=timeout_sec)
    ok = (
        vres["rc"] == 0
        and vres.get("verus_success", False)
        and vres["errors"] == 0
        and vres["entire_crate"]
        and not vres["timed_out"]
        and (theorem_name in vres["verified_functions"])
    )
    vres["theorem_verified"] = ok
    vres["theorem_name"] = theorem_name
    return vres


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
            "encountered_vir_error": True,
            "verified_functions": [],
            "attempted_functions": [],
            "failed_functions": [],
            "timed_out": False,
            "output_tail": f"IMMUTABILITY_OR_SAFETY_REJECT: {imm_reason}",
        }
    vres = run_verus_code(candidate_code, timeout_sec=timeout_sec)
    meta = TASKS_META[task_name]
    min_v = meta["min_verified"]
    req_fns = meta["required_verified_fns"]
    missing_fns = [fn for fn in req_fns if fn not in vres["verified_functions"]]
    accepted = (
        vres["rc"] == 0
        and vres.get("verus_success", False)
        and vres["errors"] == 0
        and vres["entire_crate"]
        and vres["verified"] >= min_v
        and not missing_fns
        and not vres["timed_out"]
    )
    if accepted:
        rej = None
    elif vres["timed_out"]:
        rej = "verus_timeout"
    elif vres["rc"] == 0 and vres["errors"] == 0 and missing_fns:
        rej = f"missing_required_verified_fns:{','.join(missing_fns)}"
    else:
        rej = "verus_failed"
    return {
        "task": task_name,
        "accepted": accepted,
        "reject_reason": rej,
        "verus_elapsed_sec": vres["elapsed_sec"],
        "verified": vres["verified"],
        "errors": vres["errors"],
        "encountered_vir_error": vres.get("encountered_vir_error", False),
        "verified_functions": vres["verified_functions"],
        "attempted_functions": vres.get("attempted_functions", []),
        "failed_functions": vres.get("failed_functions", []),
        "timed_out": vres["timed_out"],
        "output_tail": vres["output_tail"],
    }


if __name__ == "__main__":
    m = export_all_source_tasks()
    print(json.dumps(m, indent=2))
