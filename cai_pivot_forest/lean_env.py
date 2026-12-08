#!/usr/bin/env python3
"""Lean 4.35.0 leak-free environment, multi-branch residual state parser, and generic `#print` reflection."""
from __future__ import annotations

import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

LEAN_BIN = "/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean"
LEAN_SRC = Path.home() / ".elan/toolchains/leanprover--lean4---v4.35.0/src/lean"

STOP_SYMS = {
    "List", "Array", "Nat", "Int", "Bool", "Option", "Prop", "Type", "Sort",
    "fun", "forall", "true", "false", "and", "or", "not", "if", "then", "else",
    "by", "let", "in", "match", "with", "fun", "Equivalence", "Decidable",
}

BINARY_REL_PATTERNS: List[Tuple[str, str]] = [
    (" ~ ", "Perm"),
    (" <+ ", "Sublist"),
    (" ⊆ ", "Subset"),
    (" = ", "Eq"),
    (" ≤ ", "LE"),
    (" < ", "LT"),
]


def parse_file_preamble_and_theorems(rel_path: str, max_cands: int = 80) -> Tuple[dict, List[dict]]:
    p = LEAN_SRC / rel_path
    if not p.exists():
        return {}, []
    txt = p.read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()

    is_module = False
    imports: List[str] = []
    preamble_decls: List[str] = []
    namespaces: List[str] = []
    first_thm_idx = len(lines)

    for idx, line in enumerate(lines):
        s = line.strip()
        if re.match(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+", s):
            first_thm_idx = idx
            break
        if s == "module":
            is_module = True
        elif re.match(r"^(?:public\s+)?import\s+", s):
            imports.append(s)
        elif re.match(r"^(?:universe|open|variable|set_option)\s+", s):
            if "linter." not in s:
                preamble_decls.append(s)
        elif re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s):
            ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s).group(1)
            namespaces.append(ns)
            preamble_decls.append(s)
        elif s in ("public section", "@[expose] public section"):
            preamble_decls.append(s)

    rows: List[dict] = []
    i = first_thm_idx
    while i < len(lines) and len(rows) < max_cands:
        line = lines[i]
        m = re.match(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_.']+)\s*(.*)$", line)
        if not m:
            i += 1
            continue
        name = m.group(1)
        decl = [line]
        j = i
        while ":=" not in decl[-1] and not decl[-1].lstrip().startswith("| ") and j + 1 < len(lines) and len(decl) < 8:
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
        while k < len(lines) and (lines[k].startswith("  ") or lines[k].strip() == ""):
            if lines[k].strip():
                plines.append(lines[k].strip())
            k += 1
        gold = "\n  ".join(plines).strip()
        clean_name = "_b1_" + name.replace(".", "_")
        sig = re.sub(
            r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+[A-Za-z0-9_.']+",
            f"theorem {clean_name}",
            lhs.strip(),
        )
        rows.append({
            "name": name,
            "clean_name": clean_name,
            "short_name": name.split(".")[-1],
            "sig": sig,
            "gold": gold,
            "tokens": set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", sig)),
        })
        i = k

    meta = {
        "rel_path": rel_path,
        "is_module": is_module,
        "imports": imports,
        "preamble_decls": preamble_decls,
        "namespaces": namespaces,
    }
    return meta, rows


def build_header(meta: dict, extra_imports: Sequence[str] = ()) -> List[str]:
    hdr: List[str] = []
    if meta["is_module"]:
        hdr.append("module")
    hdr.append("prelude")
    seen: Set[str] = set()
    for imp in list(meta["imports"]) + list(extra_imports):
        if imp not in seen:
            hdr.append(imp)
            seen.add(imp)
    hdr.extend(meta["preamble_decls"])
    return hdr


def run_lean_code(code: str, timeout_s: float = 2.5) -> Tuple[int, str, float, bool]:
    """Returns (returncode, combined_output, latency_ms, timed_out)."""
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp = tf.name
    try:
        r = subprocess.run([LEAN_BIN, tmp], capture_output=True, text=True, timeout=timeout_s)
        dt = (time.perf_counter() - t0) * 1e3
        return r.returncode, (r.stdout + "\n" + r.stderr), dt, False
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT", (time.perf_counter() - t0) * 1e3, True
    finally:
        Path(tmp).unlink(missing_ok=True)


def check_leakage(meta: dict, rows: Sequence[dict], extra_imports: Sequence[str]) -> Tuple[int, int]:
    sample = rows[:10]
    if not sample:
        return 0, 0
    hdr = build_header(meta, extra_imports)

    def _one(r):
        code = "\n".join(hdr + ["", f"#check @{r['name']}"]) + "\n"
        rc, out, _, _ = run_lean_code(code, timeout_s=5.0)
        return 1 if (rc == 0 and "Unknown constant" not in out and "Unknown identifier" not in out) else 0

    with ThreadPoolExecutor(max_workers=min(8, len(sample))) as ex:
        leaked = sum(ex.map(_one, sample))
    return leaked, len(sample)


def extract_head_symbols(goal_str: str) -> List[str]:
    syms: List[str] = []
    # Top-level relation/connective heads first
    for sym, tag in [("~", "Perm"), ("<+", "Sublist"), ("⊆", "Subset"), ("↔", "Iff"), ("=", "Eq")]:
        if sym in goal_str and tag not in syms:
            syms.append(tag)
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_']*", goal_str):
        if len(tok) >= 3 and tok not in STOP_SYMS and tok not in syms:
            syms.append(tok)
    return syms[:8]


def extract_primary_goal_head(goal_str: str) -> str:
    """Identify the outermost structural head of a Lean goal (without over-matching nested terms)."""
    g = goal_str.strip()
    if "↔" in g:
        # Check whether ↔ is outside parens
        depth = 0
        for ch in g:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == "↔" and depth == 0:
                return "Iff"
    if g.startswith("∀") or g.startswith("∃"):
        return "Forall" if g.startswith("∀") else "Exists"
    if " → " in g:
        depth = 0
        for i in range(len(g) - 2):
            ch = g[i]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0 and g[i:i + 3] == " → ":
                return "Impl"
    for pat, tag in BINARY_REL_PATTERNS:
        if pat in g:
            return tag
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_.']*)", g)
    if m and m.group(1) not in STOP_SYMS:
        return m.group(1).split(".")[-1]
    hs = extract_head_symbols(g)
    return hs[0] if hs else "Other"


def parse_binary_rel(expr: str) -> Optional[Tuple[str, str, str]]:
    """Parse top-level `lhs <op> rhs` for binary relations `~`, `<+`, `⊆`, `=`, `≤`, `<`.
    Returns None if top-level `↔` or `→` is present so connectives are never misparsed as relations.
    """
    s = expr.strip()
    if s.startswith("∀") or s.startswith("∃"):
        return None
    # Guard against top-level `↔` or `→`
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch == "↔" or s[i:i + 3] == " → ":
                return None
    for pat, tag in BINARY_REL_PATTERNS:
        depth = 0
        idx = -1
        for i in range(len(s) - len(pat) + 1):
            ch = s[i]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0 and s[i:i + len(pat)] == pat:
                idx = i
                break
        if idx >= 0:
            lhs = s[:idx].strip()
            rhs = s[idx + len(pat):].strip()
            if lhs and rhs:
                return tag, lhs, rhs
    return None


def parse_lean_goals(stdout: str) -> dict:
    """Parse Lean `trace_state` or `unsolved goals` into structured per-branch goals & typed context."""
    goals: List[dict] = []
    cur_case: Optional[str] = None
    cur_hyps: List[Tuple[str, str]] = []
    in_unsolved = ("unsolved goals" not in stdout)  # trace_state has no "unsolved goals" header
    for raw in stdout.splitlines():
        line = raw.strip()
        if "unsolved goals" in line:
            in_unsolved = True
            cur_hyps = []
            cur_case = None
            continue
        if not in_unsolved:
            continue
        if not line or line.startswith("/") or line.startswith("warning:") or line.startswith("error"):
            continue
        if line.startswith("case "):
            cur_case = line[5:].strip()
            cur_hyps = []
            continue
        if line.startswith("⊢"):
            goal_str = line[1:].strip()
            dvs, hvs = _classify_hyps(cur_hyps)
            goals.append({
                "case": cur_case,
                "hyps": list(cur_hyps),
                "data_vars": dvs,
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
            "data_vars": [], "hyp_vars": [], "hyps": [], "goal": "",
            "primary_head": "Other", "head_syms": [], "bin_rel": None, "goals": [],
        }
    g0 = goals[0]
    return {
        "data_vars": g0["data_vars"],
        "hyp_vars": g0["hyp_vars"],
        "hyps": g0["hyps"],
        "goal": g0["goal"],
        "primary_head": g0["primary_head"],
        "head_syms": g0["head_syms"],
        "bin_rel": g0["bin_rel"],
        "goals": goals,
    }


def _classify_hyps(hyps: Sequence[Tuple[str, str]]) -> Tuple[List[str], List[str]]:
    data_vars: List[str] = []
    hyp_vars: List[str] = []
    prop_markers = ("~", "<+", "=", "≤", "<", "∈", "Pairwise", "Perm", "Sublist", "Subset", "⊆", "→", "↔", "∧", "∨", "Prop", "≠")
    for v, ty in hyps:
        if ty.startswith("Type") or ty.startswith("Sort") or v in ("α", "β", "γ", "δ", "R", "S", "le"):
            continue
        if any(m in ty for m in prop_markers):
            if "→" in ty and ("Bool" in ty or "Option" in ty or "α" in ty or "β" in ty) and "Prop" not in ty:
                continue
            if v not in hyp_vars:
                hyp_vars.append(v)
        else:
            # Skip opaque polymorphic element binders (e.g. `a : α`, `x : β`) which cannot be inducted/cased!
            if ty.strip() in ("α", "β", "γ", "δ"):
                continue
            if v not in data_vars:
                data_vars.append(v)
    return data_vars, hyp_vars


def get_initial_state(meta: dict, extra_imports: Sequence[str], row: dict) -> Tuple[dict, float]:
    hdr = build_header(meta, extra_imports)
    code = "\n".join(hdr + ["", f"{row['sig']} := by\n  trace_state\n  sorry"]) + "\n"
    _, out, dt, _ = run_lean_code(code, timeout_s=6.0)
    return parse_lean_goals(out), dt


def discover_inductive_constructors(meta: dict, extra_imports: Sequence[str], rel_names: Sequence[str]) -> Dict[str, List[dict]]:
    """Generically query Lean `#print` for inductive relation constructors (zero hardcoding!)."""
    if not rel_names:
        return {}
    hdr = build_header(meta, extra_imports)
    cmds = [f"#print {rn}" for rn in rel_names]
    code = "\n".join(hdr + [""] + cmds) + "\n"
    _, out, _, _ = run_lean_code(code, timeout_s=6.0)

    ctors_by_head: Dict[str, List[dict]] = {}
    cur_head: Optional[str] = None
    in_ctors = False
    for raw in out.splitlines():
        line = raw.strip()
        m_ind = re.match(r"^inductive\s+([A-Za-z0-9_.']+)", line)
        if m_ind:
            full_name = m_ind.group(1).rstrip(".")
            cur_head = full_name.split(".")[-1]
            ctors_by_head[cur_head] = []
            in_ctors = False
            continue
        if line == "constructors:":
            in_ctors = True
            continue
        if in_ctors and cur_head is not None:
            m_c = re.match(r"^([A-Za-z0-9_.']+)\s*:\s*(.*)$", line)
            if m_c:
                cname = m_c.group(1)
                ctype = m_c.group(2)
                # Count relation occurrences cleanly (supporting BOTH named `.Perm` and infix `~` / `<+` / `⊆`)
                infix_map = {"Perm": " ~ ", "Sublist": " <+ ", "Subset": " ⊆ "}
                infix = infix_map.get(cur_head)
                named_occ = len(re.findall(rf"(?:\.|^|\s){re.escape(cur_head)}(?:\s|$)", ctype))
                infix_occ = ctype.count(infix) if infix else 0
                rel_occ = max(named_occ, infix_occ)
                body_after_binders = ctype.rsplit(",", 1)[-1]
                has_explicit_args = "(" in ctype.split(",", 1)[0]
                is_trans = (rel_occ >= 3) and ("trans" in cname.lower() or body_after_binders.count("→") >= 2)
                is_nullary = (rel_occ == 1) and ("→" not in body_after_binders) and (not has_explicit_args)
                ctors_by_head[cur_head].append({
                    "name": cname,
                    "type": ctype,
                    "is_trans": is_trans,
                    "is_nullary": is_nullary,
                })
            elif line and not line.startswith("(") and not line.startswith("∀"):
                in_ctors = False
    return ctors_by_head


def verified_sig_as_cached_decl(sig: str) -> str:
    """Sound `.olean`-equivalent signature cache (ONLY called AFTER kernel verified rc==0, 0 sorry!)."""
    return re.sub(r"^theorem\s+", "axiom ", sig)


def check_tactic(
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    tactic: str,
    prior_decls: Sequence[str] = (),
    timeout_s: float = 2.5,
) -> Tuple[bool, float, str, bool]:
    hdr = build_header(meta, extra_imports)
    # Support multi-line tactic blocks cleanly with 2-space indentation
    tac_lines = "\n".join("  " + ln for ln in tactic.splitlines())
    code = "\n".join(hdr + [""] + list(prior_decls) + [f"{row['sig']} := by\n{tac_lines}"]) + "\n"
    rc, out, dt, timed_out = run_lean_code(code, timeout_s=timeout_s)
    ok = (rc == 0) and ("sorry" not in out.lower() or "declaration uses" not in out.lower())
    return ok, dt, out, timed_out


def check_tactic_batch(
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    tactics: Sequence[str],
    prior_decls: Sequence[str] = (),
    max_workers: int = 4,
    timeout_s: float = 2.5,
) -> Tuple[bool, Optional[str], int, List[float], List[Tuple[str, str, bool]]]:
    """Run tactics in parallel micro-batches; stop immediately on first batch containing a win!
    Returns (solved, win_tactic, calls_used, dts, failures[(tac, out, timed_out)]).
    """
    if not tactics:
        return False, None, 0, [], []
    dts: List[float] = []
    failures: List[Tuple[str, str, bool]] = []
    calls = 0
    step = max(1, min(max_workers, 4))
    for start in range(0, len(tactics), step):
        chunk = tactics[start:start + step]
        with ThreadPoolExecutor(max_workers=len(chunk)) as ex:
            futs = [ex.submit(check_tactic, meta, extra_imports, row, tac, prior_decls, timeout_s) for tac in chunk]
            res = [f.result() for f in futs]
        for tac, (ok, dt, out, to) in zip(chunk, res):
            calls += 1
            dts.append(dt)
            if ok:
                return True, tac, calls, dts, failures
            failures.append((tac, out, to))
    return False, None, calls, dts, failures


def full_unicode_tokens(sig: str, goal: str) -> Set[str]:
    toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", sig + " " + goal))
    for sym in ("~", "<+", "⊆", "↔", "=", "∈", "≤", "<", "≠", "∧", "∨", "∀", "∃", "++", "::", "#[]"):
        if sym in sig or sym in goal:
            toks.add(f"SYM_{sym}")
    return toks
