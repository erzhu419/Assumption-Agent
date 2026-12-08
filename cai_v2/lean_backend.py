#!/usr/bin/env python3
"""Sound, Domain-Neutral, Dual-Backend Lean 4.35.0 Verifier + Replay Certifier (Closes Codex P0 #1-#5).

Key guarantees:
  1. ZERO `theorem -> axiom` signature caching! Prior verified theorems stay as real kernel-checked
     `theorem <clean_name> ... := by <proof>` declarations.
  2. Strict `#print axioms` trust-base verification on EVERY candidate proof AND in standalone
     clean-environment full-file replay (`ALLOWED_TRUST_AXIOMS = {propext, Classical.choice, Quot.sound}`).
     Blocks `sorryAx`, generated axioms, and extended-trust compiler axioms (`ofReduceBool`/`trustCompiler`).
  3. Dual backends sharing ONE interface:
     - `PersistentLeanPool`: pool of warm `lean --server` LSP processes with incremental snapshot reuse!
     - `SubprocessLeanBackend`: clean per-call `lean <file>` subprocess execution (for direct comparison).
  4. Fail-closed combined-import leakage & eligibility audit over ALL targets with exact denominators.
  5. 100% domain-neutral `#print` declaration reflection (auto-discovers structures, carrier fields,
     and inductive constructors directly from Lean 4.35.0 — ZERO hardcoded `List`/`Array`/`Perm` lists!).
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import select
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from cai_v2.accounting import AttemptRecord, TheoremBudgetLedger
from cai_v2.upstream_dag import LEAN_SRC, strip_lean_comments

LEAN_BIN = "/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean"

# Strict Lean 4.35.0 standard trust base (rejects sorryAx, custom axioms, Lean.ofReduceBool, Lean.trustCompiler!)
ALLOWED_TRUST_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

# Disallowed options that could weaken kernel checking if copied from a source file preamble
FORBIDDEN_OPTIONS = (
    "debug.skipKernelTC",
    "linter.",
    "sorryAsSorry",
)

# Purely syntactic Lean language/logic tokens (NO domain types like List/Array/Perm/Sublist!)
LANG_STOP_SYMS = frozenset({
    "Prop", "Type", "Sort", "fun", "forall", "true", "false", "and", "or", "not",
    "if", "then", "else", "by", "let", "in", "match", "with", "Decidable",
    "True", "False", "And", "Or", "Not", "Iff", "Eq", "Exists",
})

# Purely logical/symbolic infix tokens that appear in Lean pretty-printed goals (domain-neutral!)
INFIX_REL_PATTERNS: List[Tuple[str, str]] = [
    (" = ", "Eq"),
    (" ≠ ", "Ne"),
    (" ≤ ", "LE"),
    (" < ", "LT"),
    (" ≥ ", "GE"),
    (" > ", "GT"),
    (" ∈ ", "Mem"),
    (" ~ ", "TildeRel"),
    (" <+ ", "SubRel"),
    (" ⊆ ", "SubsetRel"),
]


# ---------------------------------------------------------------------------
# 1. Comment-Stripped Preamble & Theorem Parser
# ---------------------------------------------------------------------------

def _sanitize_clean_name(name: str) -> str:
    """Map ANY Lean 4 identifier (incl. Unicode subscripts like `₂`, `?`, `!`, `'`, `.`) to a unique valid ASCII name."""
    parts: List[str] = ["_cv2_"]
    for ch in name:
        if ch.isascii() and (ch.isalnum() or ch == "_"):
            parts.append(ch)
        elif ch == ".":
            parts.append("_")
        elif ch == "'":
            parts.append("_p")
        elif ch == "?":
            parts.append("_q")
        elif ch == "!":
            parts.append("_b")
        else:
            parts.append(f"_u{ord(ch):x}")
    return "".join(parts)


def _extract_error_head(out: str) -> str:
    """Return the first actual Lean `error` line (ignoring leading `warning:` noise), falling back to line 0."""
    if not out:
        return ""
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("error") or ": error" in ln:
            return ln
    return lines[0] if lines else ""


def parse_file_preamble_and_theorems(rel_path: str, max_cands: int = 80) -> Tuple[dict, List[dict]]:
    """Parse Lean module preamble and theorem declarations AFTER stripping all block & line comments."""
    p = LEAN_SRC / rel_path
    if not p.exists():
        return {}, []
    raw_txt = p.read_text(encoding="utf-8", errors="ignore")
    clean_txt = strip_lean_comments(raw_txt)
    lines = clean_txt.splitlines()

    is_module = False
    imports: List[str] = []
    preamble_decls: List[str] = []
    # Live scope stack: each frame = {"kind": "namespace"|"section", "name": str|None, "is_root_pub": bool, "vars": List[str]}
    scope_stack: List[dict] = []
    first_thm_idx = len(lines)

    def _push_ns(ns_expr: str) -> None:
        for seg in ns_expr.split("."):
            if seg:
                scope_stack.append({"kind": "namespace", "name": seg, "is_root_pub": False, "vars": []})

    def _pop_end(end_nm: Optional[str]) -> List[dict]:
        popped: List[dict] = []
        if not scope_stack:
            return popped
        if end_nm is None:
            popped.append(scope_stack.pop())
            return popped
        segs = [s for s in end_nm.split(".") if s]
        for seg in reversed(segs):
            if scope_stack and scope_stack[-1]["name"] == seg:
                popped.append(scope_stack.pop())
            else:
                break
        return popped

    def _in_local_scope() -> bool:
        return any((fr["kind"] == "section" and not fr["is_root_pub"]) or fr["kind"] == "namespace" for fr in scope_stack)

    for idx, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if re.match(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+", s):
            first_thm_idx = idx
            break
        if s == "module":
            is_module = True
        elif re.match(r"^(?:public\s+|meta\s+)*import\s+", s):
            imports.append(s)
        elif re.match(r"^variable\s+", s):
            if scope_stack:
                # Attach to innermost open scope (including top-level `public section`!) so if
                # a top-level `public section` closes via `end` before later theorems, its variables
                # expire cleanly instead of leaking into `preamble_decls` (`Codex P1-3`!).
                scope_stack[-1]["vars"].append(s)
            else:
                preamble_decls.append(s)
        elif re.match(r"^(?:universe|open|set_option)\s+", s):
            if not any(bad in s for bad in FORBIDDEN_OPTIONS):
                preamble_decls.append(s)
        elif re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s):
            ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s).group(1)
            _push_ns(ns)
            preamble_decls.append(s)
        elif re.match(r"^(?:(?:@\[[^\]]*\]\s*)?(?:public|private|noncomputable)\s+)*section(?:\s+([A-Za-z0-9_.]+))?\s*$", s):
            m_sec = re.match(r"^(?:(?:@\[[^\]]*\]\s*)?(?:public|private|noncomputable)\s+)*section(?:\s+([A-Za-z0-9_.]+))?\s*$", s)
            is_pub = (s in ("public section", "@[expose] public section")) and (len(scope_stack) == 0)
            scope_stack.append({"kind": "section", "name": m_sec.group(1), "is_root_pub": is_pub, "vars": []})
            if is_pub:
                preamble_decls.append(s)
        elif re.match(r"^end(?:\s+([A-Za-z0-9_.]+))?\s*$", s):
            m_end = re.match(r"^end(?:\s+([A-Za-z0-9_.]+))?\s*$", s)
            popped = _pop_end(m_end.group(1))
            if any(fr["kind"] == "namespace" or fr.get("is_root_pub") for fr in popped):
                preamble_decls.append(s)

    active_init_namespaces = [fr["name"] for fr in scope_stack if fr["kind"] == "namespace" and fr["name"]]
    rows: List[dict] = []
    i = first_thm_idx
    n = len(lines)
    while i < n and len(rows) < max_cands:
        line = lines[i]
        s_line = line.strip()
        # Keep namespace/section/variable scope exact for EVERY theorem in the file!
        m_ns_in = re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s_line)
        if m_ns_in:
            _push_ns(m_ns_in.group(1))
            i += 1
            continue
        m_sec_in = re.match(r"^(?:(?:@\[[^\]]*\]\s*)?(?:public|private|noncomputable)\s+)*section(?:\s+([A-Za-z0-9_.]+))?\s*$", s_line)
        if m_sec_in:
            # Any `section` appearing inside the theorem body is a local scope (never a file-wide root section).
            scope_stack.append({"kind": "section", "name": m_sec_in.group(1), "is_root_pub": False, "vars": []})
            i += 1
            continue
        m_end_in = re.match(r"^end(?:\s+([A-Za-z0-9_.]+))?\s*$", s_line)
        if m_end_in:
            _pop_end(m_end_in.group(1))
            i += 1
            continue
        if re.match(r"^variable\s+", s_line):
            if scope_stack:
                scope_stack[-1]["vars"].append(s_line)
            i += 1
            continue

        m = re.match(
            r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+([^\s:\(\{\[\)\}\],;]+)\s*(.*)$",
            line,
        )
        if not m:
            i += 1
            continue
        name = m.group(1)
        decl = [line]
        j = i
        while ":=" not in decl[-1] and not decl[-1].lstrip().startswith("| ") and j + 1 < n and len(decl) < 8:
            j += 1
            if lines[j].lstrip().startswith("| "):
                break
            decl.append(lines[j])
        full = "\n".join(decl)
        if ":=" not in full:
            i = j + 1
            continue
        lhs, rhs0 = full.split(":=", 1)
        k = j + 1
        plines = [rhs0.strip()] if rhs0.strip() else []
        while k < n and (lines[k].startswith("  ") or lines[k].strip() == ""):
            if lines[k].strip():
                plines.append(lines[k].strip())
            k += 1
        gold = "\n  ".join(plines).strip()
        clean_name = _sanitize_clean_name(name)
        sig = re.sub(
            r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+[^\s:\(\{\[\)\}\],;]+",
            f"theorem {clean_name}",
            lhs.strip(),
        )
        cur_ns_list = [fr["name"] for fr in scope_stack if fr["kind"] == "namespace" and fr["name"]]
        fq_prefix = ".".join(cur_ns_list)
        if name.startswith("_root_."):
            fq_name = name[len("_root_."):]
        else:
            # Lean 4 ALWAYS prefixes the open namespace (`namespace A; theorem A.foo` -> `A.A.foo`)!
            fq_name = f"{fq_prefix}.{name}" if fq_prefix else name
        sec_vars = [v for fr in scope_stack for v in fr["vars"]]
        rows.append({
            "name": name,
            "fq_name": fq_name,
            "clean_name": clean_name,
            "short_name": name.split(".")[-1],
            "sig": sig,
            "gold": gold,
            "section_vars": sec_vars,
        })
        i = k

    meta = {
        "rel_path": rel_path,
        "module_name": rel_path.removesuffix(".lean").replace("/", "."),
        "is_module": is_module,
        "imports": imports,
        "preamble_decls": preamble_decls,
        "namespaces": active_init_namespaces,
    }
    return meta, rows


def build_header(meta: dict, extra_imports: Sequence[str] = (), max_heartbeats: int = 200000) -> List[str]:
    hdr: List[str] = []
    if meta.get("is_module"):
        hdr.append("module")
    hdr.append("prelude")
    seen: Set[str] = set()
    for imp in list(meta.get("imports", [])) + list(extra_imports):
        if imp not in seen:
            hdr.append(imp)
            seen.add(imp)
    hdr.append(f"set_option maxHeartbeats {int(max_heartbeats)}")
    hdr.extend(meta.get("preamble_decls", []))
    return hdr


def compute_env_hash(meta: dict, extra_imports: Sequence[str], proved_decls: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update("\n".join(build_header(meta, extra_imports)).encode("utf-8"))
    h.update(b"\n--PROVED--\n")
    for d in proved_decls:
        h.update(d.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# 2. Strict `#print axioms` Trust-Base Parser
# ---------------------------------------------------------------------------

def parse_printed_axioms(
    clean_name: str,
    text: str,
    allowed_axioms: frozenset = ALLOWED_TRUST_AXIOMS,
) -> Tuple[bool, List[str], str]:
    """Verify explicit `#print axioms <clean_name>` output (anti-forgery hardened!).

    Fails CLOSED if `#print axioms` output is missing, duplicated/forged (`len(matches) != 1`),
    or mentions ANY axiom outside `allowed_axioms`!
    """
    pat_none = re.compile(rf"'(?:[^']*\.)?{re.escape(clean_name)}'\s+does not depend on any axioms")
    pat_dep = re.compile(rf"'(?:[^']*\.)?{re.escape(clean_name)}'\s+depends on axioms:\s*\[([^\]]*)\]")

    none_ms = list(pat_none.finditer(text))
    dep_ms = list(pat_dep.finditer(text))
    total = len(none_ms) + len(dep_ms)
    if total == 0:
        return False, [], "missing_print_axioms_receipt"
    if total > 1:
        return False, [], f"ambiguous_or_forged_receipt:{total}"

    if none_ms:
        return True, [], "ok_zero_axioms"

    raw_list = re.sub(r"\s+", " ", dep_ms[0].group(1)).strip()
    axioms = [a.strip() for a in raw_list.split(",") if a.strip()]
    disallowed = [a for a in axioms if a not in allowed_axioms]
    if disallowed:
        return False, axioms, f"disallowed_axioms:{','.join(disallowed)}"
    return True, axioms, "ok_allowed_axioms"


def parse_printed_axioms_at_line(
    clean_name: str,
    diags: Sequence[dict],
    expected_line: int,
    allowed_axioms: frozenset = ALLOWED_TRUST_AXIOMS,
) -> Tuple[bool, List[str], str]:
    """Line-pinned, severity-pinned `#print axioms` verification (100% immune to tactic `trace` forgery!).

    Accepts ONLY `information`-severity diagnostics emitted at `pos.line == expected_line`
    (the exact 1-indexed line of `#print axioms <clean_name>`), completely ignoring any
    user `trace` output on theorem tactic lines!
    """
    line_msgs = [
        d.get("data", "")
        for d in diags
        if d.get("severity") == "information" and d.get("line") == expected_line
    ]
    if not line_msgs:
        return False, [], f"missing_receipt_at_line_{expected_line}"
    return parse_printed_axioms(clean_name, "\n".join(line_msgs), allowed_axioms=allowed_axioms)


def format_proved_theorem_decl(
    sig: str,
    tactic: str,
    section_vars: Sequence[str] = (),
) -> str:
    """Emit a REAL kernel-checked theorem declaration (ZERO `axiom` shortcuts!), preserving exact section variables!"""
    tac_lines = "\n".join("  " + ln for ln in tactic.splitlines())
    core = f"{sig} := by\n{tac_lines}"
    if section_vars:
        sv = "\n".join(section_vars)
        return f"section\n{sv}\n{core}\nend"
    return core


# ---------------------------------------------------------------------------
# 3. Domain-Neutral Goal & Type Reflection Parser
# ---------------------------------------------------------------------------

def extract_head_symbols(expr: str) -> List[str]:
    syms: List[str] = []
    for pat, tag in INFIX_REL_PATTERNS:
        if pat in expr and tag not in syms:
            syms.append(tag)
    if "↔" in expr and "Iff" not in syms:
        syms.append("Iff")
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_.']*", expr):
        short = tok.split(".")[-1]
        if len(short) >= 2 and short not in LANG_STOP_SYMS and short not in syms:
            syms.append(short)
    return syms[:10]


def extract_primary_goal_head(goal_str: str) -> str:
    g = goal_str.strip()
    if g.startswith("∀"):
        return "Forall"
    if g.startswith("∃"):
        return "Exists"
    if g.startswith("¬"):
        return "Not"
    depth = 0
    for i, ch in enumerate(g):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch == "↔":
                return "Iff"
            if g[i:i + 3] == " → ":
                return "Impl"
            if g[i:i + 3] == " ∧ ":
                return "And"
            if g[i:i + 3] == " ∨ ":
                return "Or"
    for pat, tag in INFIX_REL_PATTERNS:
        depth = 0
        for i in range(len(g) - len(pat) + 1):
            ch = g[i]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0 and g[i:i + len(pat)] == pat:
                return tag
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_.']*)", g)
    if m and m.group(1) not in LANG_STOP_SYMS:
        return m.group(1).split(".")[-1]
    hs = extract_head_symbols(g)
    return hs[0] if hs else "Other"


def parse_binary_rel(expr: str) -> Optional[Tuple[str, str, str]]:
    """Parse top-level binary relation `lhs <op> rhs` (domain-neutral)."""
    s = expr.strip()
    if s.startswith(("∀", "∃", "¬")):
        return None
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and (ch == "↔" or s[i:i + 3] in (" → ", " ∧ ", " ∨ ")):
            return None
    for pat, tag in INFIX_REL_PATTERNS:
        depth = 0
        for i in range(len(s) - len(pat) + 1):
            ch = s[i]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0 and s[i:i + len(pat)] == pat:
                lhs, rhs = s[:i].strip(), s[i + len(pat):].strip()
                if lhs and rhs:
                    return tag, lhs, rhs
    return None


def _extract_outer_type_head(ty: str) -> str:
    """Return outermost identifier of a binder type (e.g. `Array α` -> `Array`, `BitVec w` -> `BitVec`)."""
    s = ty.strip().lstrip("(")
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_.']*)", s)
    return m.group(1) if m else ""


def _classify_hyps_domain_neutral(
    hyps: Sequence[Tuple[str, str]],
    type_info: Optional[Dict[str, dict]] = None,
) -> Tuple[List[str], List[str]]:
    """Domain-neutral separation of data binders vs proposition/hypothesis binders.

    Uses reflected type metadata (`is_prop` from `#print`) + purely logical connectives —
    ZERO hardcoded `Perm`/`Pairwise`/`Sublist`/`List`/`Array` strings!
    """
    data_vars: List[str] = []
    hyp_vars: List[str] = []
    # Track type parameter names (e.g. `α : Type u`) so opaque elements `a : α` are never treated as inductives
    type_param_names: Set[str] = set()
    for v, ty in hyps:
        if ty.startswith(("Type", "Sort")):
            type_param_names.add(v)

    logical_markers = (" = ", " ≠ ", " ≤ ", " < ", " ≥ ", " > ", " ∈ ", " ~ ", " <+ ", " ⊆ ", "↔", "∧", "∨", "∀", "∃", "¬", "Prop")

    for v, ty in hyps:
        t = ty.strip()
        if t.startswith(("Type", "Sort")) or t.startswith("Decidable") or t.startswith("BEq") or t.startswith("Ord") or t.startswith("Lawful"):
            continue
        # Skip function-typed parameters like `f : α → β` or `R : α → α → Prop`
        if " → " in t and not any(m in t for m in (" = ", " ≠ ", " ≤ ", " < ", " ∈ ", "↔", "∧", "∨", "∀", "∃")):
            if t.endswith("Prop") or t.endswith("Bool") or t.split(" → ")[-1].strip() in type_param_names:
                continue

        head = _extract_outer_type_head(t)
        head_short = head.split(".")[-1] if head else ""
        reflected = (type_info or {}).get(head) or (type_info or {}).get(head_short)

        is_prop_hyp = False
        if reflected is not None and reflected.get("is_prop"):
            is_prop_hyp = True
        elif any(m in t for m in logical_markers):
            is_prop_hyp = True
        elif " → " in t and ("∀" in t or t.endswith("Prop")):
            is_prop_hyp = True
        elif head_short and head_short[0].isupper() and reflected is None:
            # Unknown uppercase head applied to >= 2 args might be a relation Prop if its name isn't a known data container;
            # keep in hyp_vars ONLY if reflected says Prop, otherwise treat as data if it's an inductive/structure.
            pass

        if is_prop_hyp:
            if v not in hyp_vars:
                hyp_vars.append(v)
        else:
            if t in type_param_names:
                continue
            if v not in data_vars:
                data_vars.append(v)
    return data_vars, hyp_vars


def parse_lean_goals(stdout: str, type_info: Optional[Dict[str, dict]] = None) -> dict:
    """Parse Lean `trace_state` or `unsolved goals` into structured typed goal contexts."""
    goals: List[dict] = []
    cur_case: Optional[str] = None
    cur_hyps: List[Tuple[str, str]] = []
    in_unsolved = ("unsolved goals" not in stdout)
    for raw in stdout.splitlines():
        line = raw.strip()
        if "unsolved goals" in line:
            in_unsolved = True
            cur_hyps = []
            cur_case = None
            continue
        if not in_unsolved:
            continue
        if not line or line.startswith(("/", "warning:", "error", "info:")):
            continue
        if line.startswith("case "):
            cur_case = line[5:].strip()
            cur_hyps = []
            continue
        if line.startswith("⊢"):
            goal_str = line[1:].strip()
            dvs, hvs = _classify_hyps_domain_neutral(cur_hyps, type_info)
            data_types = {vn: _extract_outer_type_head(vt) for vn, vt in cur_hyps if vn in dvs}
            goals.append({
                "case": cur_case,
                "hyps": list(cur_hyps),
                "data_vars": dvs,
                "data_types": data_types,
                "hyp_vars": hvs,
                "goal": goal_str,
                "primary_head": extract_primary_goal_head(goal_str),
                "head_syms": extract_head_symbols(goal_str),
                "bin_rel": parse_binary_rel(goal_str),
            })
            cur_hyps = []
            cur_case = None
        elif " : " in line:
            lhs, rhs = line.split(" : ", 1)
            for v in lhs.split():
                if v.isidentifier() and not v.startswith("_"):
                    cur_hyps.append((v, rhs.strip()))
    if not goals:
        return {
            "data_vars": [], "data_types": {}, "hyp_vars": [], "hyps": [], "goal": "",
            "primary_head": "Other", "head_syms": [], "bin_rel": None, "goals": [],
        }
    g0 = goals[0]
    return {
        "data_vars": g0["data_vars"],
        "data_types": g0["data_types"],
        "hyp_vars": g0["hyp_vars"],
        "hyps": g0["hyps"],
        "goal": g0["goal"],
        "primary_head": g0["primary_head"],
        "head_syms": g0["head_syms"],
        "bin_rel": g0["bin_rel"],
        "goals": goals,
    }


# ---------------------------------------------------------------------------
# 4. Raw Subprocess Runner & Persistent Lean 4.35.0 LSP Server Worker Pool
# ---------------------------------------------------------------------------

def run_lean_json(code: str, timeout_s: float = 2.5) -> Tuple[int, List[dict], str, float, bool]:
    """Run Lean 4.35.0 via `--json --stdin` returning structured diagnostics with exact 1-indexed line numbers."""
    t0 = time.perf_counter()
    try:
        r = subprocess.run(
            [LEAN_BIN, "--json", "--stdin"],
            input=code,
            capture_output=True,
            text=True,
            timeout=max(0.1, timeout_s),
        )
        dt = (time.perf_counter() - t0) * 1e3
        diags: List[dict] = []
        text_lines: List[str] = []
        for raw_ln in r.stdout.splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and "data" in obj:
                    sev = obj.get("severity", "information")
                    pos = obj.get("pos") or {}
                    ln_no = int(pos.get("line", -1))
                    data = str(obj.get("data", ""))
                    diags.append({"line": ln_no, "severity": sev, "data": data})
                    sev_tag = "info" if sev == "information" else sev
                    text_lines.append(f"{sev_tag}: {data}")
                    continue
            except json.JSONDecodeError:
                pass
            text_lines.append(s)
        if r.stderr.strip():
            text_lines.append(r.stderr.strip())
        return r.returncode, diags, "\n".join(text_lines), dt, False
    except subprocess.TimeoutExpired:
        return -1, [], "TIMEOUT", (time.perf_counter() - t0) * 1e3, True


def run_lean_subprocess(code: str, timeout_s: float = 2.5) -> Tuple[int, str, float, bool]:
    """Run Lean 4.35.0 cleanly via `--stdin` (zero temp-file I/O, safe in read-only sandboxes!)."""
    t0 = time.perf_counter()
    try:
        r = subprocess.run(
            [LEAN_BIN, "--stdin"],
            input=code,
            capture_output=True,
            text=True,
            timeout=max(0.1, timeout_s),
        )
        dt = (time.perf_counter() - t0) * 1e3
        return r.returncode, (r.stdout + "\n" + r.stderr), dt, False
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT", (time.perf_counter() - t0) * 1e3, True


class _LSPWorker:
    """One persistent `lean --server` process with incremental snapshot reuse & timeout auto-respawn."""

    def __init__(self, worker_id: int) -> None:
        self.worker_id = worker_id
        self.uri = f"file:///tmp/cai_v2_worker_{os.getpid()}_{worker_id}.lean"
        self.proc: Optional[subprocess.Popen] = None
        self.ver: int = 0
        self.req_id: int = 10
        self.opened: bool = False
        self._start()

    def _start(self) -> None:
        self.close()
        self.proc = subprocess.Popen(
            [LEAN_BIN, "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.ver = 0
        self.req_id = 10
        self.opened = False
        self._send({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"processId": None, "rootUri": None, "capabilities": {}},
        })
        self._read(timeout_s=12.0)
        self._send({"jsonrpc": "2.0", "method": "initialized", "params": {}})

    def _send(self, obj: dict) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        body = json.dumps(obj).encode("utf-8")
        self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        self.proc.stdin.flush()

    def _read(self, timeout_s: float) -> Optional[dict]:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        t0 = time.perf_counter()
        buf = b""
        while True:
            rem_t = timeout_s - (time.perf_counter() - t0)
            if rem_t <= 0:
                return None
            r, _, _ = select.select([fd], [], [], min(0.05, rem_t))
            if not r:
                continue
            ch = os.read(fd, 1)
            if not ch:
                return None
            buf += ch
            if buf.endswith(b"\r\n\r\n"):
                cl = None
                for ln in buf.decode("ascii", errors="ignore").splitlines():
                    if ln.lower().startswith("content-length:"):
                        cl = int(ln.split(":", 1)[1].strip())
                if cl is not None:
                    chunks: List[bytes] = []
                    rem = cl
                    while rem > 0:
                        rem_t2 = timeout_s - (time.perf_counter() - t0)
                        if rem_t2 <= 0:
                            return None
                        r2, _, _ = select.select([fd], [], [], min(0.05, rem_t2))
                        if not r2:
                            continue
                        c = os.read(fd, rem)
                        if not c:
                            return None
                        chunks.append(c)
                        rem -= len(c)
                    try:
                        return json.loads(b"".join(chunks).decode("utf-8", errors="ignore"))
                    except json.JSONDecodeError:
                        return None
                buf = b""

    def check_doc_structured(self, text: str, timeout_s: float = 2.5) -> Tuple[int, List[dict], str, float, bool]:
        """Evaluate full document via LSP returning structured line-indexed diagnostics + plain text."""
        t0 = time.perf_counter()
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        self.ver += 1
        self.req_id += 1
        ver = self.ver
        rid = self.req_id
        try:
            if not self.opened:
                self._send({
                    "jsonrpc": "2.0", "method": "textDocument/didOpen",
                    "params": {"textDocument": {"uri": self.uri, "languageId": "lean4", "version": ver, "text": text}},
                })
                self.opened = True
            else:
                self._send({
                    "jsonrpc": "2.0", "method": "textDocument/didChange",
                    "params": {"textDocument": {"uri": self.uri, "version": ver}, "contentChanges": [{"text": text}]},
                })
            self._send({
                "jsonrpc": "2.0", "id": rid, "method": "textDocument/waitForDiagnostics",
                "params": {"uri": self.uri, "version": ver},
            })
        except (BrokenPipeError, OSError):
            self._start()
            return -1, [], "LSP_BROKEN_PIPE", (time.perf_counter() - t0) * 1e3, True

        diags: List[dict] = []
        got_resp = False
        while True:
            rem_t = timeout_s - (time.perf_counter() - t0)
            if rem_t <= 0:
                self._start()
                return -1, [], "TIMEOUT", (time.perf_counter() - t0) * 1e3, True
            msg = self._read(timeout_s=rem_t)
            if msg is None:
                self._start()
                return -1, [], "TIMEOUT", (time.perf_counter() - t0) * 1e3, True
            if msg.get("method") == "textDocument/publishDiagnostics":
                p = msg.get("params", {})
                if p.get("uri") == self.uri and p.get("version") == ver:
                    diags = p.get("diagnostics", [])
            elif msg.get("id") == rid:
                got_resp = True
                assert self.proc is not None and self.proc.stdout is not None
                fd = self.proc.stdout.fileno()
                while select.select([fd], [], [], 0.01)[0]:
                    m2 = self._read(timeout_s=0.05)
                    if m2 and m2.get("method") == "textDocument/publishDiagnostics":
                        p2 = m2.get("params", {})
                        if p2.get("uri") == self.uri and p2.get("version") == ver:
                            diags = p2.get("diagnostics", [])
                break

        dt = (time.perf_counter() - t0) * 1e3
        has_error = any(d.get("severity") == 1 for d in diags)
        struct_diags: List[dict] = []
        lines: List[str] = []
        for d in diags:
            sev_num = d.get("severity", 3)
            sev_str = {1: "error", 2: "warning", 3: "information"}.get(sev_num, "information")
            sev_tag = "info" if sev_str == "information" else sev_str
            ln_no = int((d.get("range") or {}).get("start", {}).get("line", -2)) + 1
            msg_txt = str(d.get("message", ""))
            struct_diags.append({"line": ln_no, "severity": sev_str, "data": msg_txt})
            lines.append(f"{sev_tag}: {msg_txt}")
        out = "\n".join(lines)
        rc = 1 if (has_error or not got_resp) else 0
        return rc, struct_diags, out, dt, False

    def check_doc(self, text: str, timeout_s: float = 2.5) -> Tuple[int, str, float, bool]:
        rc, _, out, dt, to = self.check_doc_structured(text, timeout_s=timeout_s)
        return rc, out, dt, to

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1.5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
            self.opened = False


class LeanVerifierBackend:
    """Unified verifier interface supporting BOTH `persistent` (`lean --server` pool) and `subprocess` modes."""

    def __init__(self, mode: str = "persistent", n_workers: int = 4) -> None:
        if mode not in ("persistent", "subprocess"):
            raise ValueError(f"Unknown backend mode: {mode}")
        self.mode = mode
        self.n_workers = max(1, int(n_workers))
        self._pool: Optional[queue.Queue[_LSPWorker]] = None
        self._workers: List[_LSPWorker] = []
        if self.mode == "persistent":
            self._pool = queue.Queue()
            for i in range(self.n_workers):
                w = _LSPWorker(i)
                self._workers.append(w)
                self._pool.put(w)

    def warmup_prefix(self, prefix_code: str, timeout_s: float = 15.0) -> None:
        """Warm all persistent workers on the shared module import header (FAIL-CLOSED on warmup failure!)."""
        if self.mode != "persistent":
            return

        def _warm_one(w: _LSPWorker) -> Tuple[int, int, bool, str]:
            rc, out, _, to = w.check_doc(prefix_code, timeout_s=timeout_s)
            if rc != 0 or to:
                # Retry once after respawn so a transient startup hiccup never leaves a cold worker
                rc, out, _, to = w.check_doc(prefix_code, timeout_s=timeout_s)
            return w.worker_id, rc, to, out[:200]

        with ThreadPoolExecutor(max_workers=self.n_workers) as ex:
            results = list(ex.map(_warm_one, self._workers))
        failed = [(wid, rc, to, err) for wid, rc, to, err in results if rc != 0 or to]
        if failed:
            raise RuntimeError(f"FAIL-CLOSED persistent worker warmup_prefix failed: {failed}")

    def eval_code(self, code: str, timeout_s: float = 2.5) -> Tuple[int, str, float, bool]:
        if self.mode == "subprocess":
            return run_lean_subprocess(code, timeout_s=timeout_s)
        assert self._pool is not None
        w = self._pool.get()
        try:
            return w.check_doc(code, timeout_s=timeout_s)
        finally:
            self._pool.put(w)

    def eval_code_structured(self, code: str, timeout_s: float = 2.5) -> Tuple[int, List[dict], str, float, bool]:
        if self.mode == "subprocess":
            return run_lean_json(code, timeout_s=timeout_s)
        assert self._pool is not None
        w = self._pool.get()
        try:
            return w.check_doc_structured(code, timeout_s=timeout_s)
        finally:
            self._pool.put(w)

    def check_tactic_verified(
        self,
        meta: dict,
        extra_imports: Sequence[str],
        row: dict,
        tactic: str,
        proved_decls: Sequence[str],
        timeout_s: float = 2.5,
        allowed_axioms: frozenset = ALLOWED_TRUST_AXIOMS,
    ) -> Tuple[bool, float, str, bool, List[str]]:
        """Check ONE tactic using REAL proof-bearing prior declarations + line-pinned `#print axioms`!

        Returns (proved_ok, worker_elapsed_ms, output_text, timed_out, axioms_list).
        Line-pinned diagnostic checking makes tactic `trace` receipt forgery mathematically impossible!
        """
        hdr = build_header(meta, extra_imports)
        decl = format_proved_theorem_decl(row["sig"], tactic, section_vars=row.get("section_vars", ()))
        prefix_text = "\n".join(hdr + [""] + list(proved_decls) + ["", decl])
        expected_line = prefix_text.count("\n") + 2  # 1-indexed line of `#print axioms <clean_name>`
        code = f"{prefix_text}\n#print axioms {row['clean_name']}\n"
        rc, diags, out, dt, timed_out = self.eval_code_structured(code, timeout_s=timeout_s)
        if timed_out or rc != 0:
            return False, dt, out, timed_out, []
        ax_ok, axioms, ax_reason = parse_printed_axioms_at_line(
            row["clean_name"], diags, expected_line=expected_line, allowed_axioms=allowed_axioms,
        )
        if not ax_ok:
            return False, dt, out + f"\nAXIOM_GATE_REJECT:{ax_reason}", False, axioms
        return True, dt, out, False, axioms

    def run_batch_with_ledger(
        self,
        meta: dict,
        extra_imports: Sequence[str],
        row: dict,
        batch_items: Sequence[dict],
        proved_decls: Sequence[str],
        ledger: TheoremBudgetLedger,
        batch_idx: int,
        per_req_cap_s: float = 2.5,
        allowed_axioms: frozenset = ALLOWED_TRUST_AXIOMS,
    ) -> Tuple[Optional[dict], List[Tuple[dict, str, bool, float]]]:
        """Execute a parallel micro-batch with STRICT 3-ledger accounting (closes Codex P0 #4!).

        - Charges ALL `len(batch_items)` launched calls & submitted atoms AT SUBMISSION TIME.
        - Truncates every worker's timeout to `min(per_req_cap_s, ledger.remaining_wall_s())`.
        - Rejects late results arriving after `wall_cap_s` (`late_ignored`).
        - Records EVERY worker outcome (including speculative tails alongside a winner!).
        Returns (winning_item_or_None, list_of_failures[(item, err_out, timed_out, worker_ms)]).
        """
        if not batch_items or ledger.solved or ledger.finalized:
            return None, []
        if ledger.elapsed_s() >= ledger.wall_cap_s:
            ledger.wall_cap_refusals += 1
            return None, []
        if ledger.launched_calls >= ledger.max_launched_calls:
            ledger.call_cap_truncations += 1
            return None, []
        if ledger.max_atoms is not None and ledger.atoms_submitted >= ledger.max_atoms:
            ledger.atom_cap_truncations += 1
            return None, []
        rem_wall = ledger.remaining_wall_s()
        if rem_wall <= 0.05:
            ledger.wall_cap_refusals += 1
            return None, []

        # Strictly enforce `max_launched_calls` & `max_atoms` inside the batch API itself
        # (so even direct callers can NEVER overrun call or atom caps!).
        from cai_v2.accounting import count_tactic_atoms
        rem_calls = ledger.remaining_calls()
        admitted: List[dict] = []
        pending_atoms = 0
        for it in batch_items:
            if len(admitted) >= rem_calls:
                ledger.call_cap_truncations += 1
                break
            a_cnt = count_tactic_atoms(it["tactic"])
            if ledger.max_atoms is not None and (ledger.atoms_submitted + pending_atoms + a_cnt > ledger.max_atoms):
                ledger.atom_cap_truncations += 1
                continue
            admitted.append(it)
            pending_atoms += a_cnt
        if not admitted:
            return None, []

        if rem_wall < per_req_cap_s:
            ledger.wall_cap_shortened_reqs += len(admitted)
        req_timeout = min(per_req_cap_s, rem_wall)
        tactics = [it["tactic"] for it in admitted]
        atom_counts = ledger.charge_submission(len(admitted), tactics)

        def _exec_one(pos: int, item: dict) -> Tuple[int, bool, float, str, bool, List[str], float]:
            ok, dt, out, to, axioms = self.check_tactic_verified(
                meta, extra_imports, row, item["tactic"], proved_decls,
                timeout_s=req_timeout, allowed_axioms=allowed_axioms,
            )
            wall_ms = (time.perf_counter() - ledger.t_start) * 1e3
            return pos, ok, dt, out, to, axioms, wall_ms

        with ThreadPoolExecutor(max_workers=min(self.n_workers, len(admitted))) as ex:
            futs = [ex.submit(_exec_one, pos, it) for pos, it in enumerate(admitted)]
            results = [f.result() for f in futs]
        t_wait1 = time.perf_counter()

        winning_item: Optional[dict] = None
        winning_wall_ms: Optional[float] = None
        failures: List[Tuple[dict, str, bool, float]] = []

        # Pick first in-deadline winner in batch order; use ACTUAL worker finish timestamp `wall_ms`
        # so slow sibling drain NEVER invalidates an already-completed in-deadline proof!
        for pos, ok, dt, out, to, axioms, wall_ms in results:
            it = admitted[pos]
            in_deadline = (wall_ms <= ledger.wall_cap_s * 1e3)
            if ok and in_deadline and winning_item is None:
                accepted = ledger.mark_solved(
                    tactic=it["tactic"],
                    source_kind=it.get("source_kind", "unknown"),
                    macro_id=it.get("macro_id"),
                    axioms=axioms,
                    finish_wall_ms=wall_ms,
                )
                if accepted:
                    winning_item = it
                    winning_wall_ms = wall_ms
                    ledger.record_attempt(AttemptRecord(
                        batch_idx=batch_idx, pos_in_batch=pos, tactic=it["tactic"],
                        atoms_submitted=atom_counts[pos], source_kind=it.get("source_kind", "unknown"),
                        macro_id=it.get("macro_id"), status="proved",
                        worker_elapsed_ms=dt, wall_at_finish_ms=wall_ms, axioms=axioms,
                    ))
                else:
                    ledger.record_attempt(AttemptRecord(
                        batch_idx=batch_idx, pos_in_batch=pos, tactic=it["tactic"],
                        atoms_submitted=atom_counts[pos], source_kind=it.get("source_kind", "unknown"),
                        macro_id=it.get("macro_id"), status="late_ignored",
                        worker_elapsed_ms=dt, wall_at_finish_ms=wall_ms, axioms=axioms,
                    ))
            elif ok and not in_deadline:
                ledger.record_attempt(AttemptRecord(
                    batch_idx=batch_idx, pos_in_batch=pos, tactic=it["tactic"],
                    atoms_submitted=atom_counts[pos], source_kind=it.get("source_kind", "unknown"),
                    macro_id=it.get("macro_id"), status="late_ignored",
                    worker_elapsed_ms=dt, wall_at_finish_ms=wall_ms, axioms=axioms,
                ))
            elif winning_item is not None:
                # Speculative parallel sibling that ran alongside a winner — ALWAYS logged & charged!
                ledger.record_attempt(AttemptRecord(
                    batch_idx=batch_idx, pos_in_batch=pos, tactic=it["tactic"],
                    atoms_submitted=atom_counts[pos], source_kind=it.get("source_kind", "unknown"),
                    macro_id=it.get("macro_id"), status="completed_tail",
                    worker_elapsed_ms=dt, wall_at_finish_ms=wall_ms,
                    error_head=_extract_error_head(out),
                ))
            else:
                st = "timeout" if to else ("late_ignored" if not in_deadline else "failed")
                ledger.record_attempt(AttemptRecord(
                    batch_idx=batch_idx, pos_in_batch=pos, tactic=it["tactic"],
                    atoms_submitted=atom_counts[pos], source_kind=it.get("source_kind", "unknown"),
                    macro_id=it.get("macro_id"), status=st,
                    worker_elapsed_ms=dt, wall_at_finish_ms=wall_ms,
                    error_head=_extract_error_head(out),
                ))
                failures.append((it, out, to, dt))

        if winning_wall_ms is not None:
            # Record any extra wait time spent draining speculative sibling workers after winner finished
            drain = max(0.0, (t_wait1 - ledger.t_start) * 1e3 - winning_wall_ms)
            ledger.drain_wait_ms += drain

        return winning_item, failures

    def close(self) -> None:
        for w in self._workers:
            w.close()
        self._workers.clear()

    def __enter__(self) -> "LeanVerifierBackend":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 5. Fail-Closed Leakage, Eligibility, Generic Reflection, & Standalone Replay Certifier
# ---------------------------------------------------------------------------

def verify_module_leakage_and_eligibility(
    meta: dict,
    cands: Sequence[dict],
    extra_imports: Sequence[str],
    max_target_n: int = 25,
) -> dict:
    """Fail-closed leakage & statement eligibility audit over COMBINED imports with exact denominators.

    Closes Codex P0 #2:
      - Tests ALL candidate statements (not just first 10) under the EXACT combined header.
      - Checks BOTH scope-relative name (`row["name"]`) AND fully qualified name (`row["fq_name"]`).
      - Any timeout or invalid header fails CLOSED (never counted as leak-free!).
    """
    hdr = build_header(meta, extra_imports)

    # First check header compiles cleanly on its own (fail closed if broken!)
    rc_hdr, out_hdr, _, to_hdr = run_lean_subprocess("\n".join(hdr) + "\n", timeout_s=10.0)
    if to_hdr or rc_hdr != 0:
        return {
            "header_ok": False, "header_error": out_hdr[:300],
            "leak_hits": len(cands), "leak_checked": len(cands),
            "eligible_rows": [], "ineligible_count": len(cands),
        }

    def _audit_one(r: dict) -> Tuple[bool, bool, str]:
        # 1) Fail-closed leakage check using exact fully-qualified `_root_.<fq_name>` via line-pinned JSON:
        #    ONLY passes as non-leaked when the `#check` line itself emits `unknown constant`/`unknown identifier`!
        fq_root = f"_root_.{r['fq_name']}"
        prefix_chk = "\n".join(hdr + [""])
        chk_line = prefix_chk.count("\n") + 2
        code_chk = f"{prefix_chk}\n#check @{fq_root}\n"
        rc, diags, out, _, to = run_lean_json(code_chk, timeout_s=5.0)
        if to:
            return True, False, "leak_check_timeout_fail_closed"
        chk_errs = [d.get("data", "").lower() for d in diags if d.get("severity") == "error" and d.get("line") == chk_line]
        explicit_unknown = any(("unknown constant" in m) or ("unknown identifier" in m) for m in chk_errs)
        if rc == 0 or not explicit_unknown:
            return True, False, f"leaked_or_ambiguous:{fq_root}:{out[:100]}"
        # 2) Check statement elaborates cleanly under its EXACT section variables!
        el_decl = format_proved_theorem_decl(r["sig"], "sorry", section_vars=r.get("section_vars", ()))
        code_el = "\n".join(hdr + ["", el_decl]) + "\n"
        rc_e, out_e, _, to_e = run_lean_subprocess(code_el, timeout_s=5.0)
        if to_e or rc_e != 0:
            return False, False, f"stmt_elab_fail:{out_e[:120]}"
        return False, True, "ok"

    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(_audit_one, cands))

    leak_hits = sum(1 for leaked, _, _ in res if leaked)
    eligible = [r for r, (leaked, ok, _) in zip(cands, res) if (not leaked) and ok]
    return {
        "header_ok": True,
        "leak_hits": leak_hits,
        "leak_checked": len(cands),
        "eligible_total": len(eligible),
        "eligible_rows": eligible[:max_target_n],
        "ineligible_count": len(cands) - len(eligible),
    }


def select_safe_extra_imports(meta: dict, cands: Sequence[dict]) -> Tuple[List[str], dict]:
    """Select the maximal leak-free subset of {Init.Grind, Init.Omega} tested COMBINED (fail-closed!)."""
    sample = cands[: min(len(cands), 35)]
    for combo in (["import Init.Grind", "import Init.Omega"], ["import Init.Grind"], ["import Init.Omega"], []):
        aud = verify_module_leakage_and_eligibility(meta, sample, combo, max_target_n=len(sample))
        if aud["header_ok"] and aud["leak_hits"] == 0:
            return combo, aud
    return [], {"header_ok": False, "leak_hits": len(sample), "leak_checked": len(sample), "eligible_rows": []}


def get_initial_state(
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    type_info: Optional[Dict[str, dict]] = None,
    backend: Optional[LeanVerifierBackend] = None,
) -> Tuple[dict, float]:
    hdr = build_header(meta, extra_imports)
    # Emit BOTH standard state AND notation/field-stripped state in ONE Lean call under EXACT section variables!
    probe_tac = "\n".join([
        "trace_state",
        'trace "===RAW_NO_NOTATION==="',
        "set_option pp.notation false in",
        "set_option pp.fieldNotation false in",
        "trace_state",
        "sorry",
    ])
    decl = format_proved_theorem_decl(row["sig"], probe_tac, section_vars=row.get("section_vars", ()))
    code = "\n".join(hdr + ["", decl]) + "\n"
    if backend is not None:
        _, out, dt, _ = backend.eval_code(code, timeout_s=6.0)
    else:
        _, out, dt, _ = run_lean_subprocess(code, timeout_s=6.0)
    parts = out.split("===RAW_NO_NOTATION===", 1)
    std_out = parts[0]
    raw_out = parts[1] if len(parts) > 1 else ""
    st = parse_lean_goals(std_out, type_info=type_info)
    # Harvest exact underlying Lean constants revealed by `pp.notation false` (100% domain-neutral!)
    raw_consts: List[str] = []
    if raw_out:
        raw_st = parse_lean_goals(raw_out, type_info=type_info)
        raw_goal = raw_st.get("goal", "")
        raw_hyps = " ".join(vt for _, vt in raw_st.get("hyps", []))
        local_raw_vars = {vn for vn, _ in raw_st.get("hyps", [])}
        for tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_'.?!]*)", raw_goal + " " + raw_hyps):
            short = tok.split(".")[-1]
            # Retain 1-char non-local constants (e.g. `¬r n`) so reflection never drops 1-char relations!
            if (
                len(short) >= 1
                and short not in LANG_STOP_SYMS
                and tok not in local_raw_vars
                and short not in local_raw_vars
                and tok not in raw_consts
            ):
                raw_consts.append(tok)
        # Enrich `head_syms` with exact raw goal head constants (e.g., `Perm`, `Sublist`, `Subset`, `Array.size`!)
        for tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_'.?!]*)", raw_goal):
            short = tok.split(".")[-1]
            if len(short) >= 2 and short not in LANG_STOP_SYMS and short not in st["head_syms"]:
                st["head_syms"].append(short)
        # Also record raw_primary_head if standard head was a generic infix tag (`TildeRel`, `SubRel`, `SubsetRel`)
        if st.get("primary_head") in ("TildeRel", "SubRel", "SubsetRel"):
            m_rh = re.match(r"^([A-Za-z_][A-Za-z0-9_.']*)", raw_goal.strip())
            if m_rh and m_rh.group(1) not in LANG_STOP_SYMS:
                rh = m_rh.group(1).split(".")[-1]
                st["primary_head"] = rh
                if st["goals"]:
                    st["goals"][0]["primary_head"] = rh
    st["raw_constants"] = raw_consts[:20]
    return st, dt


def reflect_types_and_relations(
    meta: dict,
    extra_imports: Sequence[str],
    raw_states: Sequence[dict],
) -> Dict[str, dict]:
    """100% domain-neutral Lean `#print` reflection over ALL types/relations seen in module states!

    Zero manual `ind_rels` list! Uses `pp.notation false` constants + `set_option pp.notation false in #print`
    so EVERY structure carrier AND inductive relation constructor is discovered directly from Lean 4.35.0!
    """
    cand_names: Set[str] = set()
    for st in raw_states:
        local_v = {vn for vn, _ in st.get("hyps", [])}
        for _, vt in st.get("hyps", []):
            h = _extract_outer_type_head(vt)
            if h and h not in LANG_STOP_SYMS and h not in local_v:
                cand_names.add(h)
        g = st.get("goal", "")
        # Include leading goal head even if 1-char lowercase (e.g. `r x` where `inductive r : Nat → Prop`)!
        g_lead = _extract_outer_type_head(g)
        if g_lead and g_lead not in LANG_STOP_SYMS and g_lead not in local_v:
            cand_names.add(g_lead)
        for tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_.']*)", g):
            short = tok.split(".")[-1]
            if len(short) >= 2 and short not in LANG_STOP_SYMS and tok not in local_v and short not in local_v:
                if short[0].isupper() or "." in tok:
                    cand_names.add(tok)
        for rc in st.get("raw_constants", []):
            short = rc.split(".")[-1]
            if len(short) >= 1 and short not in LANG_STOP_SYMS and rc not in local_v and short not in local_v:
                if not short.startswith("u_"):
                    cand_names.add(rc)

    if not cand_names:
        return {}

    sorted_names = sorted(cand_names)[:80]
    hdr = build_header(meta, extra_imports)

    def _reflect_one(nm: str) -> Optional[Tuple[str, dict]]:
        code = "\n".join(hdr + ["", "set_option pp.notation false in", f"#print {nm}"]) + "\n"
        rc, out, _, to = run_lean_subprocess(code, timeout_s=4.0)
        if to or rc != 0 or "unknown identifier" in out.lower() or "unknown constant" in out.lower():
            return None
        info = _parse_print_output(nm, out)
        return (nm, info) if info is not None else None

    type_info: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_reflect_one, sorted_names):
            if res is not None:
                nm, info = res
                type_info[nm] = info
                short = nm.split(".")[-1]
                if short not in type_info:
                    type_info[short] = info
    return type_info


def _parse_print_output(queried_name: str, out: str) -> Optional[dict]:
    lines = [ln.rstrip() for ln in out.splitlines() if ln.strip()]
    kind = None
    full_name = queried_name
    is_prop = False
    fields: List[dict] = []
    constructors: List[dict] = []
    mode = None

    for raw in lines:
        s = raw.strip()
        m_hdr = re.match(r"^(?:protected\s+|private\s+)?(structure|inductive|def|abbrev)\s+([A-Za-z0-9_.']+)(.*)$", s)
        if m_hdr and kind is None:
            kind = m_hdr.group(1)
            full_name = m_hdr.group(2).rstrip(".")
            rest = m_hdr.group(3)
            # Detect Prop return sort (e.g. `: List α → List α → Prop`)
            is_prop = bool(re.search(r"(?::|→)\s*Prop\s*$", rest))
            continue
        if s == "fields:":
            mode = "fields"
            continue
        if s in ("constructor:", "constructors:"):
            mode = "constructors"
            continue
        if mode == "fields":
            m_f = re.match(r"^([A-Za-z0-9_.']+)\s*:\s*(.*)$", s)
            if m_f:
                fnm, fty = m_f.group(1), m_f.group(2).strip()
                carrier = _extract_outer_type_head(fty)
                fields.append({
                    "name": fnm,
                    "type": fty,
                    "carrier_head": carrier,
                    "is_prop_field": bool(
                        re.search(r"\bProp\b", fty)
                        or any(k in fty for k in ("Eq ", " = ", " ≤ ", " < ", " ≠ ", "↔", "∧", "∨", "∀", "∃"))
                    ),
                })
            else:
                mode = None
        elif mode == "constructors":
            m_c = re.match(r"^([A-Za-z0-9_.']+)\s*:\s*(.*)$", s)
            if m_c:
                cname = m_c.group(1).rstrip(".")
                ctype = m_c.group(2).strip()
                short_type = full_name.split(".")[-1]
                body_after_binders = ctype.rsplit(",", 1)[-1]
                arrow_cnt = body_after_binders.count("→")
                named_occ = len(re.findall(rf"(?:\.|^|\s){re.escape(short_type)}(?:\s|$)", ctype))
                has_explicit_args = "(" in ctype.split(",", 1)[0]
                is_trans = (arrow_cnt >= 2) and ("trans" in cname.lower() or named_occ >= 3)
                is_nullary = (arrow_cnt == 0) and (not has_explicit_args)
                constructors.append({
                    "name": cname,
                    "type": ctype,
                    "is_nullary": is_nullary,
                    "is_trans": is_trans,
                    "arrow_count": arrow_cnt,
                })
            elif not s.startswith(("(", "∀", "{", "[")):
                mode = None

    if kind is None:
        return None
    # Primary data carrier for structures: first non-Prop field whose outer type differs from self!
    data_fields = [f for f in fields if (not f["is_prop_field"]) and f["carrier_head"] and f["carrier_head"] != full_name.split(".")[-1]]
    carrier_type = data_fields[0]["carrier_head"] if data_fields else None
    carrier_proj = data_fields[0]["name"] if data_fields else None

    return {
        "name": full_name,
        "short_name": full_name.split(".")[-1],
        "kind": kind,
        "is_prop": is_prop,
        "fields": fields,
        "carrier_type": carrier_type,
        "carrier_proj": carrier_proj,
        "constructors": constructors,
    }


def certify_full_arm_replay(
    meta: dict,
    extra_imports: Sequence[str],
    accepted_pairs: Sequence[Tuple[dict, str]],
    allowed_axioms: frozenset = ALLOWED_TRUST_AXIOMS,
    timeout_s: float = 60.0,
) -> dict:
    """Standalone Clean-Environment End-to-End Replay Certifier (Closes Codex P0 #1 & #3 / G0!).

    Writes ONE clean `.lean` file containing ONLY the verified header + every accepted theorem's
    ACTUAL `:= by <proof>` body in original chronological order + `#print axioms` for EVERY theorem.
    Asserts:
      - Zero `axiom ` declarations emitted,
      - Standalone `lean` process exits with `rc == 0`,
      - Every single accepted theorem has an explicit `#print axioms` receipt inside `allowed_axioms`!
    """
    if not accepted_pairs:
        return {
            "ok": True,
            "has_axiom_decl": False,
            "rc": 0,
            "timed_out": False,
            "replayed_count": 0,
            "expected_count": 0,
            "bad_axioms": [],
            "replay_ms": 0.0,
            "error_tail": "",
        }

    hdr = build_header(meta, extra_imports, max_heartbeats=400000)
    chunks: List[str] = list(hdr) + [""]
    cur_line = len(chunks)  # lines accumulated so far; next appended line is `cur_line + 1`
    expected_lines: List[Tuple[dict, int]] = []
    for row, tac in accepted_pairs:
        decl = format_proved_theorem_decl(row["sig"], tac, section_vars=row.get("section_vars", ()))
        chunks.append(decl)
        cur_line += decl.count("\n") + 1
        chunks.append(f"#print axioms {row['clean_name']}")
        cur_line += 1
        expected_lines.append((row, cur_line))
        chunks.append("")
        cur_line += 1

    full_code = "\n".join(chunks) + "\n"
    # Defensive static check: zero generated `axiom ` declarations!
    has_axiom_decl = bool(re.search(r"^\s*axiom\s+", full_code, re.M))
    rc, diags, out, dt, timed_out = run_lean_json(full_code, timeout_s=timeout_s)

    bad: List[dict] = []
    verified_cnt = 0
    for row, exp_ln in expected_lines:
        ax_ok, axioms, reason = parse_printed_axioms_at_line(
            row["clean_name"], diags, expected_line=exp_ln, allowed_axioms=allowed_axioms,
        )
        if ax_ok:
            verified_cnt += 1
        else:
            bad.append({"theorem": row["name"], "clean_name": row["clean_name"], "axioms": axioms, "reason": reason})

    ok = (not has_axiom_decl) and (not timed_out) and (rc == 0) and (verified_cnt == len(accepted_pairs)) and (not bad)
    return {
        "ok": ok,
        "has_axiom_decl": has_axiom_decl,
        "rc": rc,
        "timed_out": timed_out,
        "replayed_count": verified_cnt,
        "expected_count": len(accepted_pairs),
        "bad_axioms": bad,
        "replay_ms": round(dt, 2),
        "error_tail": "" if ok else out[-600:],
    }
