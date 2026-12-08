#!/usr/bin/env python3
"""Strictly Upstream Acyclic Premise Type-Head Index (0% Leakage Guaranteed).

Walks up to `max_depth` hops UP the exact `import` DAG of a Lean 4.35.0 module file,
explicitly excluding the target file itself (Lean's module DAG is strictly acyclic,
so no theorem from the target file or any downstream file can ever enter this index!).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from cai_pivot_forest.lean_env import (
    LEAN_SRC,
    STOP_SYMS,
    extract_head_symbols,
    extract_primary_goal_head,
    full_unicode_tokens,
)


def _mod_to_path(mod_name: str) -> Path:
    return LEAN_SRC / (mod_name.replace(".", "/") + ".lean")


def _extract_imports_from_file(p: Path) -> List[str]:
    if not p.exists():
        return []
    out: List[str] = []
    try:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()[:80]:
            m = re.match(r"^(?:public\s+)?import\s+(?:all\s+)?([A-Za-z0-9_.]+)", line.strip())
            if m:
                out.append(m.group(1))
    except Exception:
        pass
    return out


class UpstreamPremiseIndex:
    """Fast pure-Python type-head & symbol index over strictly upstream imported Lean 4 theorems."""

    def __init__(self, rel_path: str, direct_import_lines: Sequence[str], max_depth: int = 4, max_files: int = 60) -> None:
        self.target_rel = rel_path.replace("\\", "/")
        self.entries: List[dict] = []
        self.by_head: Dict[str, List[dict]] = defaultdict(list)
        self.by_ns_sym: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        self.indexed_modules: List[str] = []

        # Collect direct module names from `meta["imports"]`
        seeds: List[str] = []
        for ln in direct_import_lines:
            m = re.match(r"^(?:public\s+)?import\s+(?:all\s+)?([A-Za-z0-9_.]+)", ln.strip())
            if m:
                seeds.append(m.group(1))

        # BFS strictly UPWARD in Lean's acyclic import DAG (prioritize Init.Data.* / Std.Data.*)
        visited: Set[str] = set()
        target_mod = self.target_rel.removesuffix(".lean").replace("/", ".")
        visited.add(target_mod)
        q: deque = deque((m, 0) for m in seeds)

        while q and len(self.indexed_modules) < max_files:
            mod, depth = q.popleft()
            if mod in visited:
                continue
            visited.add(mod)
            p = _mod_to_path(mod)
            if not p.exists():
                continue
            # Prioritize algebraic/data library files (skip gigantic meta/grind internals)
            if any(mod.startswith(pref) for pref in ("Init.Data.", "Std.Data.", "Init.Core", "Init.PropLemmas")):
                self._index_lean_file(p, mod)
                self.indexed_modules.append(mod)
            if depth < max_depth:
                for parent_mod in _extract_imports_from_file(p):
                    if parent_mod not in visited:
                        q.append((parent_mod, depth + 1))

    def _index_lean_file(self, p: Path, mod_name: str) -> None:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        cur_ns = ""
        ns_stack: List[str] = []
        i = 0
        while i < len(lines):
            s = lines[i].strip()
            m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s)
            if m_ns:
                ns_stack.append(m_ns.group(1))
                cur_ns = ".".join(ns_stack)
                i += 1
                continue
            m_end = re.match(r"^end\s+([A-Za-z0-9_.]+)", s)
            if m_end and ns_stack:
                if ns_stack[-1] == m_end.group(1) or cur_ns.endswith(m_end.group(1)):
                    ns_stack.pop()
                    cur_ns = ".".join(ns_stack)
                i += 1
                continue

            # Skip private theorems (unreachable from outside!)
            if re.match(r"^(?:@\[[^\]]*\]\s*)*private\s+", s):
                i += 1
                continue

            m_t = re.match(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_.']+)(.*)$", s)
            if not m_t:
                i += 1
                continue
            raw_name = m_t.group(1)
            decl = [s]
            j = i
            while ":=" not in decl[-1] and not decl[-1].lstrip().startswith("| ") and j + 1 < len(lines) and len(decl) < 5:
                j += 1
                decl.append(lines[j].strip())
            full = " ".join(decl)
            sig = full.split(":=", 1)[0].strip()
            if ":" not in sig:
                i = j + 1
                continue
            # Split into binder header vs conclusion after last top-level `:`
            # Find conclusion cleanly (after last `) :` or `} :` or `] :` or ` : `)
            conc = sig.rsplit(" : ", 1)[-1].strip()
            binders = sig.rsplit(" : ", 1)[0].strip()
            qual_name = f"{cur_ns}.{raw_name}" if (cur_ns and not raw_name.startswith(cur_ns + ".")) else raw_name

            conc_head = extract_primary_goal_head(conc)
            conc_syms = set(extract_head_symbols(conc))
            prem_syms = set(extract_head_symbols(binders))
            # Capture special symbols (`≠`, `0 <`, `= []`, `∃`, `∈`, `length`, `size`, `nil`)
            extra_tags: Set[str] = set()
            if "≠" in conc or "¬" in conc:
                extra_tags.add("NEQ")
            if "[]" in conc or "nil" in raw_name.lower():
                extra_tags.add("NIL")
            if "0 <" in conc or "pos" in raw_name.lower() or "0 <" in binders:
                extra_tags.add("POS")
            if "∃" in conc or "exists" in raw_name.lower():
                extra_tags.add("EXISTS")
            if "∈" in conc or "∈" in binders or "mem" in raw_name.lower():
                extra_tags.add("MEM")
            if "length" in conc or "length" in binders or "length" in raw_name.lower():
                extra_tags.add("LENGTH")
            if "+ 1" in conc or "+ 1" in binders or "add_one" in raw_name.lower() or "succ" in raw_name.lower():
                extra_tags.add("ADD1")
            if "= 1" in conc or "= 1" in binders or "one" in raw_name.lower():
                extra_tags.add("ONE")

            toks = full_unicode_tokens(raw_name.replace("_", " "), conc + " " + binders) | extra_tags
            # Also capture all non-generic content symbols in theorem name/sig for β_hard extra-symbol carving!
            name_words = {w for w in re.split(r"[_.]", raw_name) if len(w) >= 3 and w not in ("of", "eq", "ne", "iff", "and", "or", "not", "the", "for", "from", "with", "left", "right", "self", "add", "one", "zero", "pos", "nil", "empty", "mem", "length", "size", "cons", "exists", "forall", "lt", "le", "gt", "ge", "succ", "true", "false", "some", "none")}
            entry = {
                "name": qual_name,
                "short": raw_name,
                "ns": cur_ns,
                "conc_head": conc_head,
                "conc_syms": conc_syms,
                "prem_syms": prem_syms,
                "extra_ops": name_words,
                "tags": extra_tags,
                "tokens": toks,
                "has_hyp": ("(" in binders and any(m in binders for m in ("=", "<", "≤", "∈", "≠", "Pairwise", "Perm", "Sublist", "→"))),
            }
            self.entries.append(entry)
            for h in set([conc_head] + list(conc_syms) + list(extra_tags)):
                self.by_head[h].append(entry)
            i = j + 1

    def retrieve(self, state_or_branch: dict, k: int = 5, prefer_ns: Optional[str] = None) -> List[dict]:
        """Retrieve top-k upstream theorems matching a residual Lean proof state / branch."""
        goal = state_or_branch.get("goal", "")
        hyps = state_or_branch.get("hyps", [])
        hyp_str = " ".join(ty for _, ty in hyps)
        g_head = extract_primary_goal_head(goal)
        g_syms = set(extract_head_symbols(goal))
        h_syms = set(extract_head_symbols(hyp_str))

        q_tags: Set[str] = set()
        if "≠" in goal or "¬" in goal:
            q_tags.add("NEQ")
        if "[]" in goal or "#[]" in goal:
            q_tags.add("NIL")
        if "0 <" in goal or "0 <" in hyp_str:
            q_tags.add("POS")
        if "∃" in goal:
            q_tags.add("EXISTS")
        if "∈" in goal or "∈" in hyp_str:
            q_tags.add("MEM")
        if "length" in goal or "length" in hyp_str or "size" in goal or "size" in hyp_str:
            q_tags.add("LENGTH")
        if "+ 1" in goal or "+ 1" in hyp_str:
            q_tags.add("ADD1")
        if "= 1" in goal or "= 1" in hyp_str:
            q_tags.add("ONE")

        # Normalize Array vocabulary -> List vocabulary when querying residual List states
        q_toks = full_unicode_tokens("", goal + " " + hyp_str) | q_tags
        if "size" in q_toks:
            q_toks.add("length")

        # Pool candidates sharing goal head or strong semantic tags
        pool: Dict[str, dict] = {}
        for key in set([g_head] + list(q_tags) + [s for s in g_syms if s not in ("Eq", "Iff", "Other")]):
            for e in self.by_head.get(key, []):
                pool[e["name"]] = e

        scored: List[Tuple[float, dict]] = []
        q_lower_text = (goal + " " + hyp_str).lower()
        for nm, e in pool.items():
            # β_hard extra-operator carving: penalize/carve upstream lemmas referencing ops absent from goal/hyps!
            unmatched_ops = [op for op in e.get("extra_ops", set()) if op.lower() not in q_lower_text]
            if len(unmatched_ops) >= 2:
                continue
            tag_ov = len(q_tags & e["tags"])
            tag_union = max(1, len(q_tags | e["tags"]))
            head_match = 2.0 if e["conc_head"] == g_head else 0.0
            sym_ov = len((g_syms - {"Eq", "Iff"}) & e["conc_syms"])
            prem_ov = len((h_syms - {"Eq", "Iff"}) & e["prem_syms"])
            tok_ov = len(q_toks & e["tokens"]) / max(1.0, math.sqrt(len(e["tokens"]) + 1.0))
            ns_bonus = 1.5 if (prefer_ns and e["ns"].startswith(prefer_ns)) else (0.6 if e["ns"] == "List" else 0.0)
            jaccard_tags = tag_ov / tag_union
            op_penalty = 2.5 * len(unmatched_ops)
            sc = head_match + 4.0 * jaccard_tags + 1.2 * tag_ov + 1.0 * sym_ov + 0.8 * prem_ov + 0.6 * tok_ov + ns_bonus - op_penalty
            if sc > 2.0:
                scored.append((sc, e))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:k]]
