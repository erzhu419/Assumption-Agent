#!/usr/bin/env python3
"""Symmetric, Domain-Neutral Shared-Substrate Continual Proof Engine (`cai_v2`).

ALL comparator arms execute through ONE unified engine controlled strictly by `ArmConfig`:
  - `Portfolio_Strong` : Strong built-in Lean 4.35.0 symbolic portfolio + symmetric upstream (NO continual library)
  - `B0_Plus`          : Corrected B0+ (reflected constructors + symmetric initial/residual upstream, NO continual library)
  - `M2_Plus`          : Corrected M2+ (continual library + flat BM25 + symmetric upstream, NO carving/wormhole/macro/robust)
  - `Flat_Strong`      : DECISIVE CONTROL (same unified frontier + continual library + forward sat + reflected ctors
                         + symmetric initial/residual upstream + flat expected utility, NO MinCutBlanket, NO CarrierWormhole,
                         NO TypedMacroLibrary, NO RobustAmbiguity LocalSplit!)
  - `Flat_Macro`       : Same synthesized macros as Full, ranked by flat expected utility (isolates Robust LocalSplit!)
  - `Full_NoBlanket`   : Full WITHOUT MinCutFailureBlanket (isolates failure certificates!)
  - `Full_NoWormhole`  : Full WITHOUT CarrierWormholeEngine (isolates cross-type near-miss wormholes!)
  - `Full_NoMacro`     : Full WITHOUT TypedMacroLibrary / V_frozen Rewire (isolates synthesized macro bodies!)
  - `Full_FrozenOnline`: Full with frozen scheduler weights (isolates online utility adaptation!)
  - `Full_HegelV2`     : ALL 4 adapted Hegel bidirectional operators enabled!
"""
from __future__ import annotations

import copy
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from cai_v2.accounting import TheoremBudgetLedger
from cai_v2.hegel_operators import (
    CarrierWormholeEngine,
    MinCutFailureBlanket,
    RobustAmbiguityScheduler,
    TypedMacroLibrary,
    extract_context_predicates,
)
from cai_v2.lean_backend import (
    ALLOWED_TRUST_AXIOMS,
    LeanVerifierBackend,
    compute_env_hash,
    extract_head_symbols,
    extract_primary_goal_head,
    format_proved_theorem_decl,
    parse_binary_rel,
    parse_lean_goals,
)
from cai_v2.upstream_dag import UpstreamDAGIndex, tokenize_lean_expr


@dataclass
class ArmConfig:
    name: str
    use_continual_library: bool = True
    use_forward_sat: bool = True
    use_upstream: bool = True
    use_initial_upstream: bool = True
    use_tactic_cond_pivots: bool = True
    use_min_cut_blanket: bool = False
    use_carrier_wormhole: bool = False
    use_bridge_assist: bool = False  # Control: inject retrieved carrier bridges into ordinary simp_all/grind ONLY
    use_typed_macros: bool = False
    use_v_frozen_rewire: bool = False
    scheduler_mode: str = "flat_expected"  # "frozen" | "flat_expected" | "robust_split"
    shadow_audit_blanket: bool = False


PRESET_ARMS: Dict[str, ArmConfig] = {
    "Portfolio_Strong": ArmConfig(
        name="Portfolio_Strong",
        use_continual_library=False, use_forward_sat=False, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=False, scheduler_mode="frozen",
    ),
    "B0_Plus": ArmConfig(
        name="B0_Plus",
        use_continual_library=False, use_forward_sat=False, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=False, scheduler_mode="frozen",
    ),
    "M2_Plus": ArmConfig(
        name="M2_Plus",
        use_continual_library=True, use_forward_sat=False, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=False, scheduler_mode="frozen",
    ),
    "Flat_Strong": ArmConfig(
        name="Flat_Strong",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=False, use_carrier_wormhole=False,
        use_bridge_assist=False, use_typed_macros=False, use_v_frozen_rewire=False, scheduler_mode="flat_expected",
    ),
    "Flat_BridgeAssist": ArmConfig(
        name="Flat_BridgeAssist",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=False, use_carrier_wormhole=False,
        use_bridge_assist=True, use_typed_macros=False, use_v_frozen_rewire=False, scheduler_mode="flat_expected",
    ),
    "Core_FrozenSched": ArmConfig(
        name="Core_FrozenSched",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=False, use_carrier_wormhole=True,
        use_bridge_assist=False, use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="frozen",
    ),
    "CTMR_Flat": ArmConfig(
        name="CTMR_Flat",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=False, use_carrier_wormhole=True,
        use_bridge_assist=False, use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="flat_expected",
    ),
    "CTMR_Robust": ArmConfig(
        name="CTMR_Robust",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=False, use_carrier_wormhole=True,
        use_bridge_assist=False, use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="robust_split",
    ),
    "CTMR_NoWormhole": ArmConfig(
        name="CTMR_NoWormhole",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=False, use_carrier_wormhole=False,
        use_bridge_assist=False, use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="flat_expected",
    ),
    "CTMR_NoMacro": ArmConfig(
        name="CTMR_NoMacro",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=False, use_carrier_wormhole=True,
        use_bridge_assist=False, use_typed_macros=False, use_v_frozen_rewire=False, scheduler_mode="flat_expected",
    ),
    "Flat_Macro": ArmConfig(
        name="Flat_Macro",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=True, use_carrier_wormhole=True,
        use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="flat_expected",
    ),
    "Full_NoBlanket": ArmConfig(
        name="Full_NoBlanket",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=False, use_carrier_wormhole=True,
        use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="robust_split",
    ),
    "Full_NoWormhole": ArmConfig(
        name="Full_NoWormhole",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=True, use_carrier_wormhole=False,
        use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="robust_split",
    ),
    "Full_NoMacro": ArmConfig(
        name="Full_NoMacro",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=True, use_carrier_wormhole=True,
        use_typed_macros=False, use_v_frozen_rewire=False, scheduler_mode="robust_split",
    ),
    "Full_FrozenOnline": ArmConfig(
        name="Full_FrozenOnline",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=True, use_carrier_wormhole=True,
        use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="frozen",
    ),
    "Full_HegelV2": ArmConfig(
        name="Full_HegelV2",
        use_continual_library=True, use_forward_sat=True, use_upstream=True, use_initial_upstream=True,
        use_tactic_cond_pivots=True, use_min_cut_blanket=True, use_carrier_wormhole=True,
        use_typed_macros=True, use_v_frozen_rewire=True, scheduler_mode="robust_split",
    ),
}


# ---------------------------------------------------------------------------
# Generic Implication Peeling & Relational Graph Docking (Domain-Neutral)
# ---------------------------------------------------------------------------

def _split_top_implication(goal_str: str) -> Optional[Tuple[str, str]]:
    s = goal_str.strip()
    depth = 0
    for i in range(len(s) - 2):
        ch = s[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and s[i:i + 3] == " → ":
            return s[:i].strip(), s[i + 3:].strip()
    return None


def peel_forall_and_implications(goal_str: str) -> Tuple[List[str], List[Tuple[str, str]], str]:
    s = goal_str.strip()
    intro_names: List[str] = []
    added_hyps: List[Tuple[str, str]] = []
    if s.startswith("∀"):
        depth = 0
        comma_idx = -1
        for i, ch in enumerate(s):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                comma_idx = i
                break
        if comma_idx > 0:
            bstr = s[1:comma_idx].strip()
            body = s[comma_idx + 1:].strip()
            grps = re.findall(r"[\(\{\[]([^\)\}\]]+)[\)\}\]]", bstr)
            if grps:
                for grp in grps:
                    lhs = grp.split(":", 1)[0].strip()
                    for tok in lhs.split():
                        if tok.isidentifier():
                            intro_names.append(tok)
            else:
                for tok in bstr.split():
                    if tok.isidentifier() and tok != ":":
                        intro_names.append(tok)
                    elif tok == ":":
                        break
            s = body
    h_idx = 0
    while h_idx < 3:
        impl = _split_top_implication(s)
        if impl is None:
            break
        ant, cons = impl
        h_nm = f"_h_in{h_idx}"
        intro_names.append(h_nm)
        added_hyps.append((h_nm, ant))
        s = cons
        h_idx += 1
    return intro_names, added_hyps, s


def _count_explicit_non_hyp_binders(sig: str, hyp_vars: Sequence[str]) -> int:
    before_colon = sig.rsplit(":", 1)[0] if ":" in sig else sig
    hset = set(hyp_vars)
    extra = 0
    for grp in re.findall(r"\(([^\)]+)\)", before_colon):
        lhs = grp.split(":", 1)[0].strip()
        toks = [t for t in lhs.split() if t.isidentifier()]
        if toks and not any(t in hset for t in toks):
            extra += len(toks)
    return extra


# ---------------------------------------------------------------------------
# Domain-Neutral Continual Proof-Bearing Library
# ---------------------------------------------------------------------------

class ContinualTheoremLibrary:
    """Stores ONLY kernel-verified real proof-bearing `theorem ... := by <proof>` declarations!"""

    def __init__(self) -> None:
        self.proved_decls: List[str] = []
        self.proved_names: Set[str] = set()
        self.accepted_pairs: List[Tuple[dict, str]] = []
        self.entries: List[dict] = []
        self.by_head: Dict[str, List[dict]] = defaultdict(list)
        # Orientation-exact LHS & RHS heads per lemma for sound `MinCutFailureBlanket`!
        self.lemma_sides: Dict[str, Tuple[Set[str], Set[str]]] = {}
        self.symm_pivots: Dict[str, List[str]] = defaultdict(list)
        self.refl_pivots: Dict[str, List[str]] = defaultdict(list)
        self.trans_pivots: Dict[str, List[str]] = defaultdict(list)
        self.forward_rules: Dict[str, List[dict]] = defaultdict(list)
        # Tactic-conditioned pivot utility (for simp vs grind vs rw_apply vs forward)
        self.pivot_u: Dict[Tuple[str, str], Tuple[int, float, int]] = defaultdict(lambda: (0, 0.0, 0))
        self._created_index_keys: Dict[str, Dict[str, Set[str]]] = {}

    def add_verified(self, row: dict, state: dict, win_tactic: str) -> Set[str]:
        """Record a kernel-verified proof; returns its interface symbols for blanket invalidation."""
        decl = format_proved_theorem_decl(row["sig"], win_tactic, section_vars=row.get("section_vars", ()))
        self.proved_decls.append(decl)
        self.accepted_pairs.append((row, win_tactic))
        nm = row["clean_name"]
        self.proved_names.add(nm)

        goal = state.get("goal", "")
        phead = state.get("primary_head", "Other")
        heads = list(state.get("head_syms", []))
        toks = tokenize_lean_expr(row["sig"] + " " + goal)

        kind = "iff" if "↔" in goal else ("eq" if "=" in goal else "rel")
        lhs_syms: Set[str] = set()
        rhs_syms: Set[str] = set()
        is_def = False
        if "↔" in goal:
            lp, rp = goal.split("↔", 1)
            lhs_syms = set(extract_head_symbols(lp))
            rhs_syms = set(extract_head_symbols(rp))
            is_def = (
                (len(lp.strip()) < len(rp.strip()) and any(k in rp for k in ("∀", "∃", "∧", "∨", "∈", "→", "=")))
                or ("=" in rp and "=" not in lp and len(rp.strip()) <= len(lp.strip()) + 8)
            )
        elif "=" in goal:
            lp, rp = goal.split("=", 1)
            lhs_syms = set(extract_head_symbols(lp))
            rhs_syms = set(extract_head_symbols(rp))
            is_def = bool(lhs_syms) and (len(lp.strip()) <= len(rp.strip()) + 15)
        else:
            lhs_syms = set(heads[:3])
            rhs_syms = set(heads[:3])

        self.lemma_sides[nm] = (lhs_syms, rhs_syms)
        entry = {
            "name": nm,
            "orig_name": row["name"],
            "kind": kind,
            "primary_head": phead,
            "heads": heads,
            "lhs_syms": lhs_syms,
            "rhs_syms": rhs_syms,
            "is_definitional": is_def,
            "goal": goal,
            "tokens": toks,
        }
        created_keys: Dict[str, Set[str]] = {
            "by_head": set(), "refl": set(), "symm": set(), "trans": set(), "fwd": set(),
        }
        self.entries.append(entry)
        for h in set([phead] + heads + list(lhs_syms)):
            if h not in self.by_head:
                created_keys["by_head"].add(h)
            self.by_head[h].append(entry)

        # Algebraic relation lifting (refl / symm / trans)
        brel = state.get("bin_rel")
        if brel is not None:
            rtag, gl, gr = brel
            rel_hyps = [parse_binary_rel(ty) for _, ty in state.get("hyps", [])]
            rel_hyps = [rh for rh in rel_hyps if rh is not None and rh[0] == rtag]
            if gl == gr and len(rel_hyps) == 0 and nm not in self.refl_pivots.get(rtag, ()):
                if rtag not in self.refl_pivots:
                    created_keys["refl"].add(rtag)
                self.refl_pivots[rtag].append(nm)
            elif len(rel_hyps) == 1 and rel_hyps[0][1] == gr and rel_hyps[0][2] == gl and nm not in self.symm_pivots.get(rtag, ()):
                if rtag not in self.symm_pivots:
                    created_keys["symm"].add(rtag)
                self.symm_pivots[rtag].append(nm)
            elif len(rel_hyps) == 2:
                (_, a1, b1), (_, a2, b2) = rel_hyps[0], rel_hyps[1]
                if ((a1 == gl and b1 == a2 and b2 == gr) or (a2 == gl and b2 == a1 and b1 == gr)) and nm not in self.trans_pivots.get(rtag, ()):
                    if rtag not in self.trans_pivots:
                        created_keys["trans"].add(rtag)
                    self.trans_pivots[rtag].append(nm)

        # Unary forward-chaining elimination rules (`h : Prem → Conc`)
        if _count_explicit_non_hyp_binders(row["sig"], state.get("hyp_vars", [])) == 0:
            prem_ty: Optional[str] = None
            conc_str: str = goal
            if len(state.get("hyp_vars", [])) == 1:
                hv0 = state["hyp_vars"][0]
                for vn, vt in state.get("hyps", []):
                    if vn == hv0:
                        prem_ty = vt
                        break
            elif len(state.get("hyp_vars", [])) == 0 and _split_top_implication(goal) is not None:
                prem_ty, conc_str = _split_top_implication(goal)
            if prem_ty is not None:
                ph = extract_primary_goal_head(prem_ty)
                psyms = set(extract_head_symbols(prem_ty))
                f_rec = {
                    "name": nm, "prem_head": ph, "prem_syms": psyms,
                    "conc_head": extract_primary_goal_head(conc_str),
                    "conc_syms": set(extract_head_symbols(conc_str)),
                    "tokens": toks,
                }
                for key_h in set([ph] + [s for s in psyms if s not in ("Eq", "Iff", "Other")]):
                    if all(x["name"] != nm for x in self.forward_rules.get(key_h, ())):
                        if key_h not in self.forward_rules:
                            created_keys["fwd"].add(key_h)
                        self.forward_rules[key_h].append(f_rec)

        self._created_index_keys[nm] = created_keys
        return set(heads) | lhs_syms | {phead}

    def rollback_theorem(self, clean_name: str) -> None:
        """Complete atomic rollback preserving pre-existing empty buckets while removing newly created keys (`Codex P1-1`)."""
        if clean_name not in self.proved_names:
            return
        created = self._created_index_keys.pop(clean_name, {})
        self.proved_names.discard(clean_name)
        if self.proved_decls and clean_name in self.proved_decls[-1]:
            self.proved_decls.pop()
        if self.accepted_pairs and self.accepted_pairs[-1][0].get("clean_name") == clean_name:
            self.accepted_pairs.pop()
        self.entries = [e for e in self.entries if e["name"] != clean_name]
        self.lemma_sides.pop(clean_name, None)
        for h in list(self.by_head.keys()):
            kept = [e for e in self.by_head[h] if e["name"] != clean_name]
            if kept:
                self.by_head[h] = kept
            elif h in created.get("by_head", ()):
                del self.by_head[h]
            else:
                self.by_head[h] = []
        for mp, tag in ((self.symm_pivots, "symm"), (self.refl_pivots, "refl"), (self.trans_pivots, "trans")):
            for k in list(mp.keys()):
                kept = [x for x in mp[k] if x != clean_name]
                if kept:
                    mp[k] = kept
                elif k in created.get(tag, ()):
                    del mp[k]
                else:
                    mp[k] = []
        for k in list(self.forward_rules.keys()):
            kept = [fr for fr in self.forward_rules[k] if fr["name"] != clean_name]
            if kept:
                self.forward_rules[k] = kept
            elif k in created.get("fwd", ()):
                del self.forward_rules[k]
            else:
                self.forward_rules[k] = []

    def update_pivot_stats(self, tactic: str, solved: bool, timed_out: bool) -> None:
        s = tactic.strip()
        used = list(dict.fromkeys(re.findall(r"\b_cv2_[A-Za-z0-9_']+\b", s)))
        if not used:
            return
        # Attribute failures/timeouts ONLY to the exact direct tactic family!
        # Never mis-attribute `_cv2_*` pivots inside a composite `first | ... | grind` macro onto `"grind"` or `"simp"`!
        if s.startswith("grind ["):
            fam = "grind"
        elif s.startswith(("simp_all [", "simp +contextual [")):
            fam = "simp"
        elif s.startswith("rw ["):
            fam = "rw"
        elif s.startswith("have _f"):
            fam = "forward"
        elif solved:
            fam = "grind" if "grind [" in s else ("forward" if "have _f" in s else ("rw" if "rw [" in s else "simp"))
        else:
            return
        val = 1.0 if solved else (-0.40 if timed_out else -0.05)
        for p in used[:8]:
            n, tot, to = self.pivot_u[(fam, p)]
            self.pivot_u[(fam, p)] = (n + 1, tot + val, to + (1 if timed_out else 0))

    def pivot_score(self, fam: str, name: str) -> float:
        n, s, to = self.pivot_u.get((fam, name), (0, 0.0, 0))
        if n == 0:
            return 0.0
        return (s / n) - 0.15 * (to / n)

    def admit_for_family(self, fam: str, name: str) -> bool:
        """Tactic-conditioned anti-loop gate: suppress pivots causing >= 2 timeouts ONLY in `fam`!"""
        n, s, to = self.pivot_u.get((fam, name), (0, 0.0, 0))
        return not (to >= 2 and (s / max(1, n)) < -0.15)

    def retrieve_pivots(
        self,
        state: dict,
        use_tactic_cond: bool = True,
        max_simp: int = 6,
        max_grind: int = 4,
    ) -> dict:
        if not self.entries:
            return {"simp": [], "grind": [], "eq": [], "iff": [], "rel": []}
        goal = state.get("goal", "")
        hyp_str = " ".join(vt for _, vt in state.get("hyps", []))
        full_syms = set(state.get("head_syms", [])) | set(extract_head_symbols(hyp_str))
        non_gen = {s for s in full_syms if s not in ("Eq", "Iff", "Other", "Impl", "Forall", "Exists", "Not")}
        q_toks = tokenize_lean_expr(goal + " " + hyp_str)

        pool: Dict[str, dict] = {}
        if use_tactic_cond:
            for sym in full_syms:
                for e in self.by_head.get(sym, []):
                    pool[e["name"]] = e
        else:
            for e in self.entries:
                pool[e["name"]] = e

        scored: List[Tuple[float, dict]] = []
        for nm, e in pool.items():
            if use_tactic_cond:
                e_ng = {s for s in (e["lhs_syms"] | set(e["heads"])) if s not in ("Eq", "Iff", "Other")}
                if non_gen and not (e_ng & non_gen):
                    continue
                lhs_ng = {s for s in e["lhs_syms"] if s not in ("Eq", "Iff", "Other")}
                if e["kind"] in ("eq", "iff") and lhs_ng and non_gen and not (lhs_ng & non_gen):
                    continue
            shared_lhs = len((e["lhs_syms"] - {"Eq", "Iff"}) & non_gen)
            tok_ov = len(q_toks & e["tokens"]) / max(1.0, math.sqrt(len(e["tokens"]) + 1.0))
            base = (
                (2.0 if e["is_definitional"] else 0.4)
                + 1.5 * shared_lhs
                + (1.0 if e["primary_head"] == state.get("primary_head") else 0.0)
                + 0.8 * tok_ov
            )
            scored.append((base, e))

        if use_tactic_cond:
            simp_r = sorted(
                [(b + 1.4 * self.pivot_score("simp", e["name"]), e) for b, e in scored if self.admit_for_family("simp", e["name"])],
                key=lambda x: -x[0],
            )
            grind_r = sorted(
                [(b + 1.4 * self.pivot_score("grind", e["name"]), e) for b, e in scored if self.admit_for_family("grind", e["name"])],
                key=lambda x: -x[0],
            )
            rw_r = sorted([(b + 1.4 * self.pivot_score("rw", e["name"]), e) for b, e in scored], key=lambda x: -x[0])
        else:
            simp_r = sorted(scored, key=lambda x: -x[0])
            grind_r = simp_r
            rw_r = simp_r

        return {
            "simp": [e["name"] for _, e in simp_r[:max_simp]],
            "grind": [e["name"] for sc, e in grind_r[:max_grind] if sc > 0.4],
            "eq": [e["name"] for _, e in rw_r if e["kind"] == "eq"][:4],
            "iff": [e["name"] for _, e in rw_r if e["kind"] == "iff"][:4],
            "rel": [e["name"] for _, e in rw_r if e["kind"] == "rel"][:4],
        }

    def build_forward_sat_clauses(
        self,
        state: dict,
        extra_hyps: Sequence[Tuple[str, str]] = (),
        max_facts: int = 5,
    ) -> List[str]:
        hyps = list(state.get("hyps", [])) + list(extra_hyps)
        hset = set(state.get("hyp_vars", [])) | {vn for vn, _ in extra_hyps}
        g_head = state.get("primary_head", "Other")
        g_syms = set(state.get("head_syms", []))
        g_toks = tokenize_lean_expr(state.get("goal", ""))

        cands: List[Tuple[float, str, str]] = []
        for vn, vt in hyps:
            if vn not in hset:
                continue
            hh = extract_primary_goal_head(vt)
            hsyms = set(extract_head_symbols(vt))
            seen_r: Set[str] = set()
            for key in set([hh] + [s for s in hsyms if s not in ("Eq", "Iff", "Other")]):
                for fr in self.forward_rules.get(key, []):
                    rnm = fr["name"]
                    if rnm in seen_r:
                        continue
                    seen_r.add(rnm)
                    cm = 2.0 if (fr["conc_head"] == g_head or (fr["conc_syms"] & g_syms)) else 0.0
                    ov = 0.5 * len(g_toks & fr["tokens"])
                    ps = 1.2 * self.pivot_score("forward", rnm)
                    cands.append((cm + ov + ps, rnm, vn))
        cands.sort(key=lambda x: -x[0])

        clauses: List[str] = []
        seen_p: Set[Tuple[str, str]] = set()
        for _, rnm, vn in cands:
            if (rnm, vn) in seen_p:
                continue
            seen_p.add((rnm, vn))
            clauses.append(f"have _f := {rnm} {vn}")
            # 2-hop symmetry chain if a proved symm pivot exists for this hyp relation
            for vn2, vt2 in hyps:
                if vn2 == vn:
                    hh2 = extract_primary_goal_head(vt2)
                    if hh2 in self.symm_pivots and rnm not in self.symm_pivots[hh2]:
                        clauses.append(f"have _f := {rnm} ({self.symm_pivots[hh2][0]} {vn})")
                    break
            if len(clauses) >= max_facts:
                break
        return clauses[:max_facts]


# ---------------------------------------------------------------------------
# Generic Relational Graph Path & Branch Closer Builders (Domain-Neutral)
# ---------------------------------------------------------------------------

def find_rel_path_tactics(
    branch: dict,
    type_info: Dict[str, dict],
    lib: Optional[ContinualTheoremLibrary],
) -> List[str]:
    hyps = list(branch.get("hyps", []))
    intro_names, added_hyps, core_goal = peel_forall_and_implications(branch.get("goal", ""))
    hyps.extend(added_hyps)
    intro_p = f"intro {' '.join(intro_names)}; " if intro_names else ""
    brel = parse_binary_rel(core_goal)
    if brel is None:
        return []
    rtag, tl, tr = brel
    out: List[str] = []
    symm_ops = list(lib.symm_pivots.get(rtag, [])) if lib else []
    refl_ops = list(lib.refl_pivots.get(rtag, [])) if lib else []
    trans_ops = list(lib.trans_pivots.get(rtag, [])) if lib else []

    # Also pull transitive constructors discovered dynamically via `#print`!
    for ti in type_info.values():
        if ti.get("is_prop") and ti.get("constructors"):
            for c in ti["constructors"]:
                if c.get("is_trans") and c["name"] not in trans_ops:
                    # Only add if this relation's name or infix could match
                    if ti["short_name"] in branch.get("head_syms", []) or rtag in ("TildeRel", "SubRel", "SubsetRel"):
                        trans_ops.append(c["name"])

    if tl == tr:
        out.append(f"{intro_p}rfl")
        for rp in refl_ops[:2]:
            out.append(f"{intro_p}exact {rp}")
        return out

    adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for hnm, hty in hyps:
        hr = parse_binary_rel(hty)
        if hr is not None and hr[0] == rtag:
            _, u, v = hr
            adj[u].append((v, hnm))
            for sp in symm_ops[:1]:
                adj[v].append((u, f"({sp} {hnm})"))

    for nxt, expr in adj.get(tl, []):
        if nxt == tr:
            out.append(f"{intro_p}exact {expr}")
    if trans_ops:
        t0 = trans_ops[0]
        for mid, e1 in adj.get(tl, []):
            for nxt, e2 in adj.get(mid, []):
                if nxt == tr:
                    cand = f"{intro_p}exact {t0} {e1} {e2}"
                    if cand not in out:
                        out.append(cand)
                        if len(out) >= 3:
                            return out
    return out[:3]


def synthesize_generic_branch_closer(
    branch: dict,
    type_info: Dict[str, dict],
    lib: Optional[ContinualTheoremLibrary],
    upstream_idx: Optional[UpstreamDAGIndex],
    has_grind: bool,
    has_omega: bool,
    use_forward_sat: bool,
    use_tactic_cond: bool,
) -> str:
    """Domain-neutral per-branch closer shared IDENTICALLY by all arms (except lib/sat toggles)."""
    parts: List[str] = []
    for gt in find_rel_path_tactics(branch, type_info, lib)[:2]:
        parts.append(f"({gt})")

    pivs = lib.retrieve_pivots(branch, use_tactic_cond=use_tactic_cond, max_simp=5, max_grind=4) if lib else {"simp": [], "grind": [], "rel": [], "iff": []}
    intro_names, added_hyps, core_goal = peel_forall_and_implications(branch.get("goal", ""))
    intro_str = f"intro {' '.join(intro_names)}; " if intro_names else ""

    if use_forward_sat and lib is not None:
        sats = lib.build_forward_sat_clauses(branch, extra_hyps=added_hyps, max_facts=3)
        j_s = f" [{', '.join(pivs['simp'][:4])}]" if pivs["simp"] else ""
        for cl in sats[:3]:
            parts.append(f"({intro_str}{cl}; simp_all{j_s})")
            if has_omega:
                parts.append(f"({intro_str}{cl}; simp_all; omega)")

    # Reflected constructors for this branch's goal head (0 hardcoded relation names!)
    bhead = extract_primary_goal_head(core_goal)
    cand_tis: List[dict] = []
    if bhead in type_info and type_info[bhead].get("constructors"):
        cand_tis.append(type_info[bhead])
    elif bhead in ("TildeRel", "SubRel", "SubsetRel"):
        # Branch pretty-printed an infix Prop relation: include reflected `is_prop` inductives from this module!
        seen_tn: Set[str] = set()
        for tv in type_info.values():
            if tv.get("is_prop") and tv.get("constructors") and tv["name"] not in seen_tn:
                seen_tn.add(tv["name"])
                cand_tis.append(tv)
    for ti in cand_tis[:2]:
        for c in ti["constructors"]:
            cnm = c["name"]
            if c.get("is_trans"):
                parts.append(f"(apply {cnm} <;> assumption)")
                if has_grind:
                    parts.append(f"(grind [{cnm}])")
            elif c.get("is_nullary"):
                parts.append(f"(exact {cnm})")
            else:
                parts.append(f"(exact {cnm} ..)")
                parts.append(f"(apply {cnm} <;> assumption)")

    if pivs["simp"]:
        j_s = ", ".join(pivs["simp"])
        if intro_str:
            parts.append(f"({intro_str}simp_all [{j_s}])")
        parts.append(f"(simp_all [{j_s}])")
    if pivs["grind"] and has_grind:
        parts.append(f"(grind [{', '.join(pivs['grind'])}])")

    if intro_str:
        parts.append(f"({intro_str}simp_all)")
        if has_grind:
            parts.append(f"({intro_str}grind)")
    parts.extend(["assumption", "rfl", "simp_all"])
    if has_omega:
        parts.append("omega")
    if has_grind:
        parts.append("grind")

    # Symmetric upstream closing (placed cleanly at tail after local closers!)
    if upstream_idx is not None:
        q = branch.get("goal", "") + " " + " ".join(vt for _, vt in branch.get("hyps", []))
        ups = upstream_idx.retrieve(q, k=3)
        hvs = branch.get("hyp_vars", [])
        for u in ups[:2]:
            if hvs:
                parts.append(f"(simpa using {u['name']} {hvs[0]})")
            parts.append(f"(simpa using {u['name']})")

    dedup: List[str] = []
    seen: Set[str] = set()
    for p in parts:
        if p not in seen:
            seen.add(p)
            dedup.append(p)
    return "first | " + " | ".join(dedup[:14])


# ---------------------------------------------------------------------------
# Unified Arm Solver (Shared Substrate Across ALL Comparators!)
# ---------------------------------------------------------------------------

class UnifiedProverSession:
    """Continual stream session for ONE arm on ONE module (fresh per arm/module)."""

    def __init__(
        self,
        cfg: ArmConfig,
        meta: dict,
        extra_imports: Sequence[str],
        type_info: Dict[str, dict],
        upstream_idx: Optional[UpstreamDAGIndex],
        has_grind: bool,
        has_omega: bool,
    ) -> None:
        self.cfg = cfg
        self.meta = meta
        self.extra_imports = list(extra_imports)
        self.type_info = type_info
        self.upstream_idx = upstream_idx if cfg.use_upstream else None
        self.has_grind = has_grind
        self.has_omega = has_omega

        self.lib = ContinualTheoremLibrary() if cfg.use_continual_library else None
        self.wormholes = CarrierWormholeEngine(type_info, self.upstream_idx) if cfg.use_carrier_wormhole else None
        self.bridge_helper = (
            CarrierWormholeEngine(type_info, self.upstream_idx)
            if (cfg.use_bridge_assist and not cfg.use_carrier_wormhole)
            else None
        )
        self.macros = TypedMacroLibrary() if cfg.use_typed_macros else None
        self.scheduler = RobustAmbiguityScheduler(mode=cfg.scheduler_mode)

        self.step_idx: int = 0
        self.total_certified_pruned: int = 0
        self.total_shadow_false_deletions: int = 0
        self.total_soft_demoted: int = 0

    def solve_theorem(
        self,
        row: dict,
        state: dict,
        backend: LeanVerifierBackend,
        wall_cap_s: float = 5.0,
        max_launched_calls: int = 20,
        max_atoms: Optional[int] = None,
        per_req_cap_s: float = 2.5,
    ) -> TheoremBudgetLedger:
        self.step_idx += 1
        ledger = TheoremBudgetLedger(
            theorem_name=row["name"],
            wall_cap_s=wall_cap_s,
            max_launched_calls=max_launched_calls,
            max_atoms=max_atoms,
        )
        t_gen0 = time.perf_counter()

        proved_decls = self.lib.proved_decls if self.lib is not None else []
        env_hash = compute_env_hash(self.meta, self.extra_imports, proved_decls)
        preds = extract_context_predicates(state, self.type_info)
        blanket = MinCutFailureBlanket(env_hash, state, self.type_info) if self.cfg.use_min_cut_blanket else None

        dvs = state.get("data_vars", [])
        hvs = state.get("hyp_vars", [])
        goal = state.get("goal", "")
        pivs = (
            self.lib.retrieve_pivots(state, use_tactic_cond=self.cfg.use_tactic_cond_pivots)
            if self.lib is not None else {"simp": [], "grind": [], "eq": [], "iff": [], "rel": []}
        )

        # Build typed slot bindings for genuine synthesized macro instantiation
        local_vars = set(dvs) | set(hvs) | {vn for vn, _ in state.get("hyps", [])}
        def_heads = [
            h for h in state.get("head_syms", [])
            if h not in ("Eq", "Iff", "Other", "Not", "Impl", "Forall", "Exists", "LE", "LT", "Mem", "TildeRel", "SubRel", "SubsetRel")
            and h not in local_vars
        ]
        intro_names, added_hyps, _ = peel_forall_and_implications(goal)
        sat_clauses = (
            self.lib.build_forward_sat_clauses(state, extra_hyps=added_hyps, max_facts=5)
            if (self.lib is not None and self.cfg.use_forward_sat) else []
        )
        slot_bindings: Dict[str, str] = {}
        if dvs:
            slot_bindings["$D0"] = dvs[0]
            dtypes = state.get("data_types", {})
            for dv in dvs:
                dt = dtypes.get(dv, "")
                ti_d = self.type_info.get(dt) or self.type_info.get(dt.split(".")[-1])
                if ti_d and ti_d.get("kind") == "structure" and ti_d.get("carrier_type"):
                    slot_bindings["$D_CARRIER"] = dv
                    break
        if len(dvs) >= 2:
            slot_bindings["$D1"] = dvs[1]
        if hvs:
            slot_bindings["$H0"] = hvs[0]
        if len(hvs) >= 2:
            slot_bindings["$H1"] = hvs[1]
        if pivs["simp"]:
            slot_bindings["$P_SIMP"] = ", ".join(pivs["simp"])
        if pivs["grind"]:
            slot_bindings["$P_GRIND"] = ", ".join(pivs["grind"])
        if pivs["iff"] or pivs["eq"]:
            slot_bindings["$P_RW"] = (pivs["iff"] + pivs["eq"])[0]
            slot_bindings["$P_RW_LIST"] = ", ".join((pivs["eq"][:3] + pivs["iff"][:2])[:4])
        if def_heads:
            slot_bindings["$DEF0"] = def_heads[0]
        if sat_clauses:
            m_fn = re.search(r"have _f := ([A-Za-z0-9_']+)", sat_clauses[0])
            if m_fn:
                slot_bindings["$P_FWD"] = m_fn.group(1)

        # Bind synthesized multi-branch macro closer slots purely from reflected constructors / local lib / wormhole!
        ctor_opts: List[str] = []
        phead = state.get("primary_head", "Other")
        cand_tis_m: List[dict] = []
        if phead in self.type_info and self.type_info[phead].get("constructors"):
            cand_tis_m.append(self.type_info[phead])
        else:
            for tv in self.type_info.values():
                if tv.get("is_prop") and tv.get("constructors"):
                    cand_tis_m.append(tv)
                    break
        for ti_m in cand_tis_m[:1]:
            for c in ti_m["constructors"]:
                cnm = c["name"]
                if c.get("is_trans"):
                    ctor_opts.append(f"(apply {cnm} <;> assumption)")
                    if self.has_grind:
                        ctor_opts.append(f"(grind [{cnm}])")
                elif c.get("is_nullary"):
                    ctor_opts.append(f"(exact {cnm})")
                else:
                    ctor_opts.append(f"(exact {cnm} ..)")
                    ctor_opts.append(f"(apply {cnm} <;> assumption)")
        js_m = f" [{', '.join(pivs['simp'][:4])}]" if pivs["simp"] else ""
        ctor_opts.extend([f"(simp_all{js_m})", "assumption", "rfl"])
        if self.has_grind:
            ctor_opts.append("grind")
        slot_bindings["$BRANCH_CTOR_CLOSER"] = "(first | " + " | ".join(list(dict.fromkeys(ctor_opts))[:9]) + ")"

        if sat_clauses:
            sat_opts = [f"({cl}; simp_all{js_m})" for cl in sat_clauses[:3]] + [f"(simp_all{js_m})", "assumption", "rfl"]
            slot_bindings["$BRANCH_SAT_CLOSER"] = "(first | " + " | ".join(sat_opts[:7]) + ")"

        sp_opts: List[str] = []
        for pr in (pivs["eq"][:2] + pivs["iff"][:1])[:2]:
            sp_opts.append(f"(rw [{pr}]; split <;> simp_all{js_m} <;> omega)")
            if self.has_grind:
                sp_opts.append(f"(rw [{pr}]; split <;> grind)")
                sp_opts.append(f"(rw [{pr}]; split <;> simp_all{js_m} <;> grind)")
            sp_opts.append(f"(rw [{pr}]; split <;> simp_all{js_m})")
        sp_opts.extend([f"(simp_all{js_m}; split <;> simp_all <;> omega)", f"(simp_all{js_m}; split <;> simp_all)"])
        if self.has_grind:
            sp_opts.append(f"(simp_all{js_m}; split <;> grind)")
        slot_bindings["$BRANCH_SPLIT_CLOSER"] = "first | " + " | ".join(list(dict.fromkeys(sp_opts))[:8])

        if self.wormholes is not None and dvs:
            wh_cands = self.wormholes.propose_wormhole_tactics(state)
            for wc in wh_cands:
                if "\n" in wc["tactic"]:
                    slot_bindings["$BRANCH_CARRIER_CLOSER"] = wc["tactic"].split("\n", 1)[1].strip()
                    break

        frontier: List[dict] = []
        seen_t: Set[str] = set()

        def push(
            tac: str,
            base_prior: float,
            action_key: str,
            source_kind: str = "primitive",
            macro_id: Optional[str] = None,
            is_probe: bool = False,
            extra: Optional[dict] = None,
        ) -> None:
            s = tac.strip()
            if not s or s in seen_t:
                return
            seen_t.add(s)
            boost = self.scheduler.score_boost(action_key, preds, is_probe=is_probe)
            sc = base_prior + boost
            if is_probe:
                sc = min(4.35, sc)
            elif source_kind in ("synthesized_macro", "wormhole", "bridge_assist", "rewire_aufhebung") and ("<;>" in s or "\n" in s or "first |" in s):
                # Never let heavy compound `<;>` / multi-line / `first |` macros preempt fast 200ms
                # Batch #1 primitives (`rfl`/`simp_all`/`grind`); applied symmetrically to BOTH
                # `wormhole` and `bridge_assist` (`Codex P1-5`!) so scheduling priority is 100% matched!
                sc = min(4.48, sc)
            item = {
                "tactic": s,
                "score": sc,
                "action_key": action_key,
                "source_kind": source_kind,
                "macro_id": macro_id,
                "is_probe": is_probe,
            }
            if extra:
                item.update(extra)
            frontier.append(item)

        # --- POPULATE SHARED SYMMETRIC FRONTIER (Zero privilege asymmetry!) ---
        # 1. Relational path docking (0/1/2-hop, domain-neutral)
        for gt in find_rel_path_tactics(state, self.type_info, self.lib)[:2]:
            push(gt, 5.2, "A_REL_PATH", source_kind="rel_path")

        # 2. Core Lean 4.35.0 symbolic closers
        push("rfl", 5.0, "A_RFL")
        push("simp_all", 4.9, "A_SIMP_ALL")
        if self.has_grind:
            push("grind", 4.6, "A_GRIND")
        if def_heads:
            push(f"simp_all [{def_heads[0]}]", 4.5, "A_UNFOLD_DEF")
        if self.has_omega:
            push("omega", 3.5, "A_OMEGA")
        push("simp +contextual", 3.2, "A_SIMP_CTX")

        # 3. Symmetric initial-state upstream premise retrieval (GIVEN EQUALLY TO ALL ARMS WITH use_upstream=True!)
        if self.upstream_idx is not None and self.cfg.use_initial_upstream:
            q_init = goal + " " + " ".join(vt for _, vt in state.get("hyps", []))
            ups = self.upstream_idx.retrieve(q_init, k=4)
            if ups:
                u_alts: List[str] = []
                for u in ups[:4]:
                    if hvs:
                        u_alts.append(f"(simpa using {u['name']} {hvs[0]})")
                    u_alts.append(f"(simpa using {u['name']})")
                push("first | " + " | ".join(u_alts[:6]), 4.0, "A_UPSTREAM_DIRECT", source_kind="upstream")
                # Symmetric single-case + upstream for ALL arms (NO hardcoded List/Array!)
                if dvs:
                    push(f"cases {dvs[0]}\nfirst | " + " | ".join(u_alts[:6]), 3.3, "A_CASE_UPSTREAM_GENERIC", source_kind="upstream")

        # 4. Continual library pivots & forward saturation (shared by M2_Plus, Flat_Strong, Flat_Macro, Full!)
        if self.lib is not None:
            if pivs["simp"]:
                js = ", ".join(pivs["simp"])
                push(f"simp_all [{js}]", 4.45, "A_SIMP_PIVOTS", source_kind="continual_lib")
                push(f"simp +contextual [{js}]", 3.6, "A_SIMP_CTX_PIVOTS", source_kind="continual_lib")
            if pivs["grind"] and self.has_grind:
                push(f"grind [{', '.join(pivs['grind'])}]", 4.3, "A_GRIND_PIVOTS", source_kind="continual_lib")
            for p_rw in (pivs["iff"][:2] + pivs["eq"][:2])[:3]:
                js4 = f" [{', '.join(pivs['simp'][:4])}]" if pivs["simp"] else ""
                push(f"rw [{p_rw}] <;> simp_all{js4}", 3.85, "A_RW_PIVOT", source_kind="continual_lib")
                push(f"rw [← {p_rw}] <;> simp_all{js4}", 3.25, "A_RW_REV_PIVOT", source_kind="continual_lib")
            if pivs["rel"]:
                js4 = f" [{', '.join(pivs['simp'][:4])}]" if pivs["simp"] else ""
                push(f"apply {pivs['rel'][0]} <;> simp_all{js4}", 3.3, "A_APPLY_PIVOT", source_kind="continual_lib")
            if sat_clauses:
                intro_s = f"intro {' '.join(intro_names)}; " if intro_names else ""
                js4 = f" [{', '.join(pivs['simp'][:4])}]" if pivs["simp"] else ""
                push(
                    "first | " + " | ".join(f"({intro_s}{cl}; simp_all{js4})" for cl in sat_clauses[:5]),
                    4.25, "A_FWD_SAT_SIMP", source_kind="forward_sat",
                )
                if self.has_grind:
                    jg3 = f" [{', '.join(pivs['grind'][:3])}]" if pivs["grind"] else ""
                    push(
                        "first | " + " | ".join(f"({intro_s}{cl}; grind{jg3})" for cl in sat_clauses[:4]),
                        3.95, "A_FWD_SAT_GRIND", source_kind="forward_sat",
                    )

        # 5. Hegel Operator 2: Domain-Neutral Cross-Type Carrier Wormholes (OR premise-matched Flat_BridgeAssist!)
        if self.wormholes is not None:
            for wh_it in self.wormholes.propose_wormhole_tactics(state, has_grind=self.has_grind):
                push(
                    wh_it["tactic"], 3.9, wh_it["macro_id"],
                    source_kind=wh_it["source_kind"], macro_id=wh_it["macro_id"],
                    extra={"wormhole_key": wh_it["wormhole_key"]},
                )
        elif self.bridge_helper is not None:
            # Premise-matched control (`6 Pro Max` §4.4 / `Codex P0-6`): shares EXACT retrieval,
            # learned hyp-bridges, ordered alternatives, and 12-alt cap with CTMR, WITHOUT `cases dv`!
            for ba_it in self.bridge_helper.propose_bridge_assist_tactics(state, has_grind=self.has_grind):
                push(
                    ba_it["tactic"], 3.9, ba_it["macro_id"],
                    source_kind=ba_it["source_kind"], macro_id=ba_it["macro_id"],
                    extra={"wormhole_key": ba_it.get("wormhole_key")},
                )

        # 6. Hegel Operator 3: Genuine Synthesized Typed Macro Bodies (ONLY when enabled!)
        # Base prior sits at `4.15` (below fast base anchors `rfl`/`simp_all`/`grind`); ONLY macros whose
        # robust worst-case bound `U_worst > θ_safe` proves reliability jump into Batch #1!
        if self.macros is not None:
            for m_it in self.macros.instantiate_macros(state, self.type_info, slot_bindings, max_macros=6):
                push(
                    m_it["tactic"], 4.15, m_it["macro_id"],
                    source_kind="synthesized_macro", macro_id=m_it["macro_id"],
                )

        # 7. Domain-neutral structural decomposition probes & fallbacks
        if preds["is_iff"] or goal.startswith(("Equivalence ", "And ")):
            push("constructor", 4.1, "P_CONSTR", source_kind="probe", is_probe=True)
            push("constructor <;> simp_all", 3.4, "A_CONSTR_SIMP")
        if hvs:
            push(f"induction {hvs[0]}", 4.0, "P_IND_HYP", source_kind="probe", is_probe=True)
            push(f"cases {hvs[0]}", 3.15, "P_CASE_HYP", source_kind="probe", is_probe=True)
            push(f"induction {hvs[0]} <;> simp_all", 3.55, "A_IND_HYP_SIMP")
        if dvs:
            if len(dvs) >= 2:
                push(f"induction {dvs[0]} generalizing {dvs[1]}", 3.75, "P_IND_GEN", source_kind="probe", is_probe=True)
                push(f"induction {dvs[0]} generalizing {dvs[1]} <;> simp_all", 3.35, "A_IND_GEN_SIMP")
            push(f"induction {dvs[0]}", 3.85, "P_IND_DATA", source_kind="probe", is_probe=True)
            push(f"cases {dvs[0]}", 3.65, "P_CASE_DATA", source_kind="probe", is_probe=True)
            push(f"cases {dvs[0]} <;> simp_all", 3.7, "A_CASE_DATA_SIMP")
            push(f"induction {dvs[0]} <;> simp_all", 3.6, "A_IND_DATA_SIMP")
        if preds["is_impl"]:
            push("intro _h_i", 3.0, "P_INTRO", source_kind="probe", is_probe=True)
        for p_rw in (pivs["iff"][:1] + pivs["eq"][:1]):
            push(f"rw [{p_rw}]", 3.4, "P_RW_PROBE", source_kind="probe", is_probe=True)

        ledger.py_overhead_ms += (time.perf_counter() - t_gen0) * 1e3
        lemma_sides = self.lib.lemma_sides if self.lib is not None else None
        batch_idx = 0

        # --- MAIN UNIFIED BEST-FIRST FRONTIER LOOP (STRICT 3-LEDGER BUDGET!) ---
        while frontier and not ledger.budget_exhausted():
            t_loop = time.perf_counter()
            if blanket is not None:
                t_c0 = time.perf_counter()
                frontier = blanket.carve_frontier(frontier, lemma_sides=lemma_sides)
                ledger.cert_work_ms += (time.perf_counter() - t_c0) * 1e3
            if not frontier:
                ledger.py_overhead_ms += (time.perf_counter() - t_loop) * 1e3
                break

            frontier.sort(key=lambda x: x["score"], reverse=True)
            rem_calls = ledger.remaining_calls()
            desired_sz = min(backend.n_workers, len(frontier))
            if rem_calls < desired_sz:
                ledger.call_cap_truncations += 1
            batch_sz = min(desired_sz, rem_calls)
            popped: List[dict] = []
            rest: List[dict] = []
            from cai_v2.accounting import count_tactic_atoms
            pending_atoms = 0
            for it in frontier:
                a_cnt = count_tactic_atoms(it["tactic"])
                if len(popped) < batch_sz and ledger.can_submit_atoms(pending_atoms + a_cnt):
                    popped.append(it)
                    pending_atoms += a_cnt
                else:
                    if len(popped) < batch_sz and not ledger.can_submit_atoms(pending_atoms + a_cnt):
                        ledger.atom_cap_truncations += 1
                    rest.append(it)
            frontier = rest
            if not popped:
                break
            ledger.py_overhead_ms += (time.perf_counter() - t_loop) * 1e3

            batch_idx += 1
            win_item, failures = backend.run_batch_with_ledger(
                self.meta, self.extra_imports, row, popped, proved_decls, ledger,
                batch_idx=batch_idx, per_req_cap_s=per_req_cap_s,
                allowed_axioms=ALLOWED_TRUST_AXIOMS,
            )

            t_post = time.perf_counter()
            if win_item is not None and ledger.solved:
                # Snapshot ONLY mutable online learner state BEFORE tentative post-win commit
                # (NEVER deepcopy immutable `upstream_idx`/`type_info` — closes Codex P1-2!)
                snap_sched = copy.deepcopy(self.scheduler)
                snap_macros = copy.deepcopy(self.macros)
                snap_wh = (
                    self.wormholes.snapshot_mutable_state()
                    if (self.wormholes is not None and win_item.get("wormhole_key"))
                    else None
                )
                snap_bh = (
                    self.bridge_helper.snapshot_mutable_state()
                    if (self.bridge_helper is not None and win_item.get("wormhole_key"))
                    else None
                )
                snap_piv = copy.deepcopy(self.lib.pivot_u) if self.lib is not None else None

                win_tac = win_item["tactic"]
                win_rec = next((a for a in reversed(ledger.attempts) if a.status == "proved"), None)
                w_ms = win_rec.worker_elapsed_ms if win_rec else 0.0
                self.scheduler.update(win_item["action_key"], preds, solved=True, worker_ms=w_ms, timed_out=False)
                if self.lib is not None:
                    self.lib.update_pivot_stats(win_tac, solved=True, timed_out=False)
                    new_syms = self.lib.add_verified(row, state, win_tac)
                    if blanket is not None:
                        blanket.invalidate_on_env_change(
                            compute_env_hash(self.meta, self.extra_imports, self.lib.proved_decls),
                            new_syms,
                        )
                if self.wormholes is not None and win_item.get("wormhole_key"):
                    self.wormholes.record_wormhole_win(win_item, win_tac)
                if self.bridge_helper is not None and win_item.get("wormhole_key"):
                    self.bridge_helper.record_wormhole_win(win_item, win_tac)
                if self.macros is not None:
                    is_rw = (win_item.get("source_kind") == "rewire_aufhebung")
                    if win_item.get("source_kind") in ("synthesized_macro", "rewire_aufhebung"):
                        self.macros.record_macro_outcome(row["name"], win_item.get("macro_id"), solved=True, is_rewire=is_rw)
                    auf_rec = None
                    if is_rw:
                        auf_rec = {
                            "prior_macro": win_item.get("parent_macro_id"),
                            "rewire_op": win_item.get("rewire_op"),
                            "target_theorem": row["name"],
                        }
                    self.macros.extract_and_lift(
                        thm_name=row["name"],
                        step_idx=self.step_idx,
                        win_tactic=win_tac,
                        state=state,
                        type_info=self.type_info,
                        proved_names=self.lib.proved_names if self.lib else set(),
                        parent_id=win_item.get("parent_macro_id"),
                        aufhebung_receipt=auf_rec,
                    )
                post_ms = (time.perf_counter() - t_post) * 1e3
                if not ledger.account_post_win_overhead(post_ms):
                    # Full atomic rollback of ALL online learner & library state!
                    self.scheduler = snap_sched
                    self.macros = snap_macros
                    if self.wormholes is not None and snap_wh is not None:
                        self.wormholes.restore_mutable_state(snap_wh)
                    if self.bridge_helper is not None and snap_bh is not None:
                        self.bridge_helper.restore_mutable_state(snap_bh)
                    if self.lib is not None:
                        self.lib.rollback_theorem(row["clean_name"])
                        if snap_piv is not None:
                            self.lib.pivot_u = snap_piv
                break

            # Process failures cleanly
            for fail_it, fout, fto, fdt in failures:
                self.scheduler.update(fail_it["action_key"], preds, solved=False, worker_ms=fdt, timed_out=fto)
                if self.lib is not None:
                    self.lib.update_pivot_stats(fail_it["tactic"], solved=False, timed_out=fto)
                if self.macros is not None and fail_it.get("source_kind") == "synthesized_macro":
                    self.macros.record_macro_outcome(row["name"], fail_it.get("macro_id"), solved=False)
                if blanket is not None:
                    t_c1 = time.perf_counter()
                    blanket.ingest_failure(fail_it["tactic"], fout, fto, state, lemma_sides=lemma_sides)
                    ledger.cert_work_ms += (time.perf_counter() - t_c1) * 1e3

                # Expand partial-progress (`unsolved goals`) cleanly!
                if (not fto) and ("unsolved goals" in fout):
                    parsed = parse_lean_goals(fout, type_info=self.type_info)
                    res_goals = parsed["goals"]
                    if not res_goals or len(res_goals) > 6:
                        continue

                    # A) Standard per-branch expansion for decomposition probes (SHARED BY ALL ARMS incl. Flat_Strong!)
                    if fail_it.get("is_probe"):
                        lines_mb = [fail_it["tactic"]]
                        for g in res_goals:
                            cl = synthesize_generic_branch_closer(
                                g, self.type_info, self.lib, self.upstream_idx,
                                self.has_grind, self.has_omega,
                                use_forward_sat=self.cfg.use_forward_sat,
                                use_tactic_cond=self.cfg.use_tactic_cond_pivots,
                            )
                            lines_mb.append(f"· {cl}")
                        push(
                            "\n".join(lines_mb), 4.75,
                            f"CHILD_{fail_it['action_key']}", source_kind="probe_child",
                        )

                        # B) Hegel Operator 2: Near-Miss Carrier Refinement (symmetric non-unpacking for BridgeAssist!)
                        if fail_it["tactic"].startswith("cases "):
                            cvar = fail_it["tactic"].split()[1]
                            if self.wormholes is not None:
                                for nm_it in self.wormholes.refine_wormhole_with_near_miss(cvar, state, res_goals, unpack=True):
                                    push(
                                        nm_it["tactic"], 4.85, nm_it["macro_id"],
                                        source_kind=nm_it["source_kind"], macro_id=nm_it["macro_id"],
                                        extra={"wormhole_key": nm_it["wormhole_key"]},
                                    )
                            elif self.bridge_helper is not None:
                                for nm_it in self.bridge_helper.refine_wormhole_with_near_miss(cvar, state, res_goals, unpack=False):
                                    push(
                                        nm_it["tactic"], 4.85, nm_it["macro_id"],
                                        source_kind=nm_it["source_kind"], macro_id=nm_it["macro_id"],
                                        extra={"wormhole_key": nm_it["wormhole_key"]},
                                    )

                    # C) Hegel Operator 3: `V_frozen ∪̇ V_editable` Rewire on partial-progress Near-Misses!
                    if self.macros is not None and self.cfg.use_v_frozen_rewire:
                        # Use Watergate Min-Cut analyzer to prioritize narrowest-coupling residual branches
                        ordered_res = (
                            [g for _, g, _ in MinCutFailureBlanket.compute_min_cut_editable_branches(res_goals)]
                            if blanket is not None else res_goals
                        )
                        for rw_it in self.macros.propose_v_frozen_rewire(
                            fail_it, state, ordered_res, slot_bindings, sat_clauses
                        ):
                            push(
                                rw_it["tactic"], 4.65, rw_it["macro_id"],
                                source_kind="rewire_aufhebung", macro_id=rw_it["macro_id"],
                                extra={
                                    "parent_macro_id": rw_it.get("parent_macro_id"),
                                    "rewire_op": rw_it.get("rewire_op"),
                                },
                            )

            ledger.py_overhead_ms += (time.perf_counter() - t_post) * 1e3

        # Record exact cap-induced termination when non-empty frontier could not continue (`Codex P0-3`!)
        if (not ledger.solved) and frontier:
            if ledger.elapsed_s() >= ledger.wall_cap_s:
                ledger.wall_cap_refusals += 1
            if ledger.launched_calls >= ledger.max_launched_calls:
                ledger.call_cap_truncations += 1
            if ledger.max_atoms is not None and ledger.atoms_submitted >= ledger.max_atoms:
                ledger.atom_cap_truncations += 1

        # Finalize theorem wall-clock ledger FIRST — offline post-hoc shadow diagnostic checks NEVER
        # mutate or delay the theorem's finalized wall-clock, call, or atom ledgers!
        ledger.finalize()

        # Aggregate blanket diagnostics + optional FULL-COVERAGE offline shadow audit (solved AND unsolved!)
        if blanket is not None:
            self.total_certified_pruned += blanket.certified_pruned_count
            self.total_soft_demoted += blanket.soft_demoted_events
            if self.cfg.shadow_audit_blanket and blanket.pruned_log:
                for p_entry in blanket.pruned_log:
                    ok_sh, _, _, _, _ = backend.check_tactic_verified(
                        self.meta, self.extra_imports, row, p_entry["tactic"], proved_decls,
                        timeout_s=1.5, allowed_axioms=ALLOWED_TRUST_AXIOMS,
                    )
                    if ok_sh:
                        self.total_shadow_false_deletions += 1

        return ledger
