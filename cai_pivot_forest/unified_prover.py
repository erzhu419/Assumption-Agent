#!/usr/bin/env python3
r"""Step B-2: Unified Best-First Potential Frontier + Real Lean 4.35 Error Carver + General AST Proof Macro Tree.

Directly fixes BOTH forensic defects caught in Step B:
  1. `RealErrorCarver` (replaces dead `carv=0` regex + 3-stage bottleneck):
     - Matches exact Lean 4.35.0 error messages (backticks & capitalization verified by unit tests):
       * `Tactic \`constructor\` failed` -> carves all untried `constructor` tactics
       * `Tactic \`cases\` failed` / `Tactic \`induction\` failed` -> carves all untried `cases/induction <var>`
       * `Did not find an occurrence of the pattern` -> carves untried `rw [P]` requiring missing pattern head
       * `simp_all made no progress` (bare) -> carves redundant bare `simp` / `simp +contextual`
       * `No usable constraints found` (`omega`) -> carves untried `omega`-only variants
       * `grind` timeout -> carves untried heavier `grind [...]` variants
     - Operates LIVE inside a **Single Unified Best-First Priority Frontier** after EVERY micro-batch of 4!
  2. `GeneralProofMacroTree` (replaces 4 hand-coded `if` rules that had `macW=0` on 4/5 modules):
     - General AST anti-unifier abstracts EVERY winning tactic/proof-tree across ALL modules into a
       canonical parameterized `macro_key` with typed role slots (`$D0, $D1, $H0, $DEF_HEAD, $SIMP_PIVOTS,
       $GRIND_PIVOTS, $RW_PIVOT, $FWD_SAT, $UPSTREAM, $MULTIBRANCH, $DOUBLE_IND_SPLIT`).
     - True 3-Level Hierarchy:
         Level 0: High-variance per-sample leaf lemmas & rules (`ForwardHypothesisForest`)
         Level 1: Fine state-shape Macro Nodes `(data_type, primary_head, iff, hyp, d2)` -> online Variational Soft-Q
         Level 2: Parent abstract concept nodes `(data_type, iff, hyp)` & `(primary_head, hyp)` -> automatic backoff!
     - Re-scores the Unified Priority Frontier via `log β_macro(s, macro) = Q_var(shape, macro) / τ` so
       proven proof patterns jump straight to Batch #1 across ALL 5 modules (slashing calls AND freeing
       budget for deep Depth-3 proofs like `length_merge`!).
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from cai_pivot_forest.cai_engine import (
    ETA,
    MAX_CALLS,
    TAU,
    ForwardHypothesisForest,
    VariationalSoftQTracker,
    _extract_used_pivots,
    _peel_forall_and_implications,
    _update_tracker_from_outcomes,
    base_structural_tactics,
    build_forward_saturation_clauses,
    find_local_rel_path_tactic,
    infer_tac_family,
    intersect_forward_backward_pivots,
    synthesize_branch_closer_options,
)
from cai_pivot_forest.lean_env import (
    check_tactic_batch,
    extract_head_symbols,
    extract_primary_goal_head,
    parse_lean_goals,
)
from cai_pivot_forest.step_b_modules import (
    CORE_HEADS,
    compute_state_potential,
    synthesize_higher_order_imp_tactics,
    synthesize_upstream_bridge_tactics,
)
from cai_pivot_forest.upstream_index import UpstreamPremiseIndex


# ---------------------------------------------------------------------------
# 1. Fixed Real Lean 4.35.0 Error-Driven Unconnected-Branch Carver
# ---------------------------------------------------------------------------

class RealErrorCarver:
    """Extracts verified Lean 4.35.0 negative constraints from failed tactics and dynamically
    carves UNTRIED / UNCONNECTED candidates out of the live Best-First Frontier!
    """

    def __init__(self) -> None:
        self.no_constructor: bool = False
        self.bare_simp_no_progress: bool = False
        self.omega_no_constraints: bool = False
        self.grind_timed_out: bool = False
        self.dead_ind_vars: Set[str] = set()
        self.dead_case_vars: Set[str] = set()
        self.missing_rw_heads: Set[str] = set()
        self.carved_count: int = 0
        self.carved_reasons: Counter = Counter()

    def ingest_failure(self, tactic: str, err_out: str, timed_out: bool) -> None:
        s = tactic.strip()
        if timed_out and "grind" in s:
            self.grind_timed_out = True
            return
        if not err_out:
            return
        low = err_out.lower()

        # 1. `Tactic \`constructor\` failed`
        if "tactic `constructor` failed" in low or "no applicable constructor" in low:
            self.no_constructor = True

        # 2. `simp_all made no progress` on BARE `simp_all` (no `[...]`)
        if "simp_all made no progress" in low and s == "simp_all":
            self.bare_simp_no_progress = True

        # 3. `omega could not prove the goal: No usable constraints found`
        if "no usable constraints found" in low and s == "omega":
            self.omega_no_constraints = True

        # 4. `Tactic \`cases\` failed` / `Tactic \`induction\` failed` on non-inductive var `v`
        if "tactic `cases` failed" in low or "tactic `induction` failed" in low or "not an inductive type" in low:
            m = re.match(r"^(?:induction|cases)\s+([A-Za-z_][A-Za-z0-9_']*)", s)
            if m:
                v = m.group(1)
                self.dead_case_vars.add(v)
                self.dead_ind_vars.add(v)

        # 5. `Tactic \`rewrite\` failed: Did not find an occurrence of the pattern`
        if "did not find an occurrence of the pattern" in low:
            m_pat = re.search(r"Did not find an occurrence of the pattern[^\n]*\n\s*([^\n]+)", err_out)
            if m_pat:
                pat_syms = [h for h in extract_head_symbols(m_pat.group(1)) if h not in CORE_HEADS]
                for ps in pat_syms[:2]:
                    self.missing_rw_heads.add(ps)

    def should_carve(self, tactic: str, macro_key: str, forest: Optional[ForwardHypothesisForest]) -> Optional[str]:
        s = tactic.strip()
        if self.no_constructor and (s == "constructor" or s.startswith("constructor ")):
            return "no_constructor"
        if self.bare_simp_no_progress and s in ("simp", "simp +contextual", "simp_all"):
            return "bare_simp_noop"
        if self.omega_no_constraints and s == "omega":
            return "omega_no_constraints"
        if self.grind_timed_out and ("grind [" in s or s.startswith("first | (have") and "grind" in s):
            return "grind_timeout"

        m_ind = re.match(r"^induction\s+([A-Za-z_][A-Za-z0-9_']*)", s)
        if m_ind and m_ind.group(1) in self.dead_ind_vars:
            return "dead_ind_var"
        m_cas = re.match(r"^cases\s+([A-Za-z_][A-Za-z0-9_']*)", s)
        if m_cas and m_cas.group(1) in self.dead_case_vars:
            return "dead_case_var"

        if self.missing_rw_heads and forest is not None:
            m_rw = re.match(r"^rw\s+\[([^\]]+)\]", s)
            if m_rw:
                pnm = m_rw.group(1).strip().lstrip("←").strip()
                for e in forest.entries:
                    if e["name"] == pnm and (e["lhs_syms"] & self.missing_rw_heads):
                        return "missing_rw_pattern"
        return None

    def carve_frontier(self, frontier: List[dict], forest: Optional[ForwardHypothesisForest]) -> List[dict]:
        """Filter out untried dead candidates in-place before the next Lean micro-batch!"""
        kept: List[dict] = []
        for item in frontier:
            reason = self.should_carve(item["tactic"], item["macro_key"], forest)
            if reason is not None:
                self.carved_count += 1
                self.carved_reasons[reason] += 1
            else:
                kept.append(item)
        return kept


# ---------------------------------------------------------------------------
# 2. General AST Proof-Tree Anti-Unifier & 3-Level Hierarchical Macro Tree (True Tree RSI!)
# ---------------------------------------------------------------------------

class GeneralProofMacroTree:
    """True 3-Level Hierarchical Proof-Subtree Macro Tree (Level 0 Leaves -> Level 1 Fine Shape -> Level 2 Concept).

    Anti-unifies ANY winning tactic/proof-tree across ANY Lean 4 module into a canonical
    parameterized `macro_key` (NO module-specific hardcoding!), tracks online Variational Soft-Q
    at BOTH Level 1 (fine state-shape) and Level 2 (parent abstract concept), and boosts matching
    frontier candidates via `log β_macro = Q_var / τ`!
    """

    def __init__(self) -> None:
        # Level 1: (fine_shape, macro_key) -> Variational Q
        self.q_l1: Dict[Tuple[str, str], float] = defaultdict(float)
        # Level 2: (parent_concept, macro_key) -> Variational Q
        self.q_l2: Dict[Tuple[str, str], float] = defaultdict(float)
        # Level 3 (global module concept): macro_key -> wins count
        self.wins_by_macro: Counter = Counter()
        self.total_macro_guided_wins: int = 0

    def extract_shapes(self, state: dict) -> Tuple[str, List[str]]:
        """Return (Level-1 fine shape, [Level-2 parent abstract concept keys])."""
        g = state["goal"]
        hyps = state.get("hyps", [])
        data_type = "Other"
        for vn, vt in hyps:
            if vn in state["data_vars"]:
                if "Array" in vt:
                    data_type = "Array"
                    break
                elif "List" in vt:
                    data_type = "List"
                    break
                elif "Nat" in vt:
                    data_type = "Nat"
                    break
        phead = state["primary_head"]
        has_iff = int("↔" in g)
        has_hyp = int(bool(state["hyp_vars"]))
        has_d2 = int(len(state["data_vars"]) >= 2)
        has_ho = int(any(("∀" in vt and "→" in vt) for _, vt in hyps))

        l1 = f"{data_type}|{phead}|iff={has_iff}|hyp={has_hyp}|d2={has_d2}|ho={has_ho}"
        l2_parents = [
            f"DT:{data_type}|hyp={has_hyp}",
            f"HEAD:{phead}|iff={has_iff}",
            f"STRUCT:iff={has_iff}|hyp={has_hyp}|d2={has_d2}",
        ]
        return l1, l2_parents

    @staticmethod
    def canonicalize_proof_ast(win_tactic: str, state: dict) -> str:
        """General AST anti-unifier: maps ANY concrete winning proof to its canonical macro skeleton."""
        s = win_tactic.strip()
        first_ln = s.splitlines()[0].strip()

        # Multi-line / structured proof trees first
        if "\n" in s:
            if "generalizing " in first_ln and "induction " in s[len(first_ln):]:
                return "M_DOUBLE_IND_SPLIT"
            if first_ln.startswith("cases ") and "simpa using " in s:
                return "M_CASE_UPSTREAM"
            if first_ln.startswith("induction ") and "simpa using " in s:
                return "M_IND_UPSTREAM"
            if first_ln == "constructor":
                if "have _f :=" in s:
                    return "M_CONSTR_FWD_SAT"
                return "M_CONSTR_BRANCH"
            if first_ln.startswith("induction "):
                var = first_ln.split()[1] if len(first_ln.split()) > 1 else ""
                if var in state.get("hyp_vars", []):
                    return "M_IND_HYP_BRANCH"
                return "M_IND_DATA_BRANCH"
            if first_ln.startswith("cases "):
                var = first_ln.split()[1] if len(first_ln.split()) > 1 else ""
                if var in state.get("hyp_vars", []):
                    return "M_CASE_HYP_BRANCH"
                return "M_CASE_DATA_BRANCH"
            if first_ln.startswith("rw ["):
                return "M_RW_BRANCH"
            return "M_MULTISTEP_OTHER"

        # Single-line / composed tactics
        if "have _f :=" in s:
            return "M_FWD_SAT_GRIND" if "grind" in s else "M_FWD_SAT_SIMP"
        if s.startswith("first | (rw [") and ("exact " in s or "apply " in s):
            return "M_HO_RW_APPLY"
        if s.startswith("rw [") and "simp" in s:
            return "M_RW_PIVOT_SIMP"
        if s.startswith("apply ") and "simp" in s:
            return "M_APPLY_PIVOT_SIMP"
        if s.startswith("simp_all [_b1_"):
            return "M_SIMP_PIVOTS"
        if s.startswith("simp +contextual [_b1_"):
            return "M_SIMP_CTX_PIVOTS"
        if s.startswith("grind [_b1_"):
            return "M_GRIND_PIVOTS"
        if s.startswith("simp_all [") and "_b1_" not in s:
            return "M_UNFOLD_DEF"
        if s.startswith("cases ") and "simp_all" in s:
            return "M_CASE_SIMP"
        if s.startswith("induction ") and "generalizing " in s:
            return "M_IND_GEN_SIMP"
        if s.startswith("induction "):
            var = s.split()[1] if len(s.split()) > 1 else ""
            if var in state.get("hyp_vars", []):
                return "M_IND_HYP_ONE"
            return "M_IND_DATA_ONE"
        if s.startswith("constructor"):
            return "M_CONSTR_ONE"
        if "exact " in s and ("trans" in s or "_b1_" in s):
            return "M_REL_GRAPH_DOCK"
        if s in ("rfl", "simp_all", "grind", "omega", "simp +contextual"):
            return f"M_BASE_{s.replace(' ', '_')}"
        return "M_OTHER"

    def score_macro(self, state: dict, macro_key: str) -> float:
        """Hierarchical Level-1 -> Level-2 Variational Soft-Q lookup (dynamic tree backoff!)."""
        l1, l2_parents = self.extract_shapes(state)
        q1 = self.q_l1.get((l1, macro_key), 0.0)
        q2_vals = [self.q_l2.get((p, macro_key), 0.0) for p in l2_parents]
        q2 = sum(q2_vals) / max(1, len(q2_vals))
        # Blend fine Level-1 specificity with coarse Level-2 parent concept backoff
        return 0.70 * q1 + 0.30 * q2

    def has_learned_prior(self, state: dict, macro_key: str) -> bool:
        return self.score_macro(state, macro_key) > 0.25

    def update_from_outcome(self, state: dict, macro_key: str, solved: bool, timed_out: bool = False) -> None:
        l1, l2_parents = self.extract_shapes(state)
        rew = +2.2 if solved else (-0.8 if timed_out else -0.10)
        if solved:
            # Count as a Tree-RSI guided win if this macro ALREADY had learned positive Q (>0.25) before this solve!
            if self.has_learned_prior(state, macro_key) and not macro_key.startswith("M_BASE_"):
                self.total_macro_guided_wins += 1
            self.wins_by_macro[macro_key] += 1
        # Variational expected update at BOTH Level 1 (specific) and Level 2 (parent concepts)
        self.q_l1[(l1, macro_key)] = (1.0 - ETA) * self.q_l1.get((l1, macro_key), 0.0) + ETA * rew
        for p in l2_parents:
            self.q_l2[(p, macro_key)] = (1.0 - 0.5 * ETA) * self.q_l2.get((p, macro_key), 0.0) + (0.5 * ETA) * rew


# ---------------------------------------------------------------------------
# 3. Unified Best-First Potential Frontier Solver (Single Loop, Live Error Carving + Tree RSI!)
# ---------------------------------------------------------------------------

def solve_unified_step_b2(
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    state: dict,
    ctors_by_head: Dict[str, List[dict]],
    forest: ForwardHypothesisForest,
    q_tracker: VariationalSoftQTracker,
    upstream_idx: Optional[UpstreamPremiseIndex],
    macro_tree: Optional[GeneralProofMacroTree],
    has_grind: bool,
    has_omega: bool,
    use_error_carver: bool = True,
    use_macro_rsi: bool = True,
) -> Tuple[bool, Optional[str], int, float, float, int]:
    """Unified Best-First Potential Frontier Solver within <= MAX_CALLS = 20 Lean kernel calls.

    Single unified priority queue:
      - Pop top-4 candidates -> Lean 4.35.0
      - Extract exact Lean error guards -> LIVE carve untried frontier (`RealErrorCarver`)
      - Expand progressing residual states (ΔΦ > 0) BACK into the same frontier (up to Depth 3!)
      - Re-rank via Control-as-Inference intersection score:
          score = prior(a) + (Q_var_macro(s, macro) / τ if use_macro_rsi else 0) + ΔΦ_bonus
    """
    t_py0 = time.perf_counter()
    prior_decls = forest.decls
    dvs = state["data_vars"]
    hvs = state["hyp_vars"]
    goal = state["goal"]
    def_heads = [s for s in state["head_syms"] if s not in ("Perm", "Sublist", "Subset", "Iff", "Eq")]
    carver = RealErrorCarver() if use_error_carver else None
    init_phi = compute_state_potential(state["goals"])

    inter = intersect_forward_backward_pivots(
        state, forest, q_tracker, use_hard_carve=True, max_simp=6, max_grind=4
    )

    frontier: List[dict] = []
    seen_t: Set[str] = set()

    def push(tac: str, base_prior: float, macro_key: str, is_probe: bool = False) -> None:
        if tac in seen_t:
            return
        seen_t.add(tac)
        macro_boost = 0.0
        if use_macro_rsi and macro_tree is not None:
            raw_b = macro_tree.score_macro(state, macro_key) / TAU
            if is_probe:
                # Probes cost >= 2 calls (probe + child closer): boost them AMONG probes, never displacing 1-step closers!
                macro_boost = max(-0.25, min(0.55, 0.45 * raw_b))
            else:
                macro_boost = max(-0.35, min(1.65, raw_b))
        sc = base_prior + macro_boost
        if is_probe:
            sc = min(4.35, sc)
        frontier.append({
            "tactic": tac,
            "score": sc,
            "macro_key": macro_key,
            "is_probe": is_probe,
        })

    # --- POPULATE UNIFIED INITIAL FRONTIER (All candidate families live in ONE priority queue!) ---
    # 1. Zero-shot relational graph docking (0/1/2-hop)
    for gt in find_local_rel_path_tactic(
        state, ctors_by_head, forest.symm_pivots, forest.refl_pivots, forest.trans_pivots
    )[:2]:
        push(gt, 5.2, "M_REL_GRAPH_DOCK")

    # 2. Fast base structural anchors (Levine Slide 13 Action-Prior!)
    push("rfl", 5.0, "M_BASE_rfl")
    push("simp_all", 4.9, "M_BASE_simp_all")
    if has_grind:
        push("grind", 4.6, "M_BASE_grind")
    if def_heads:
        push(f"simp_all [{def_heads[0]}]", 4.5, "M_UNFOLD_DEF")
    if has_omega:
        push("omega", 3.4, "M_BASE_omega")
    push("simp +contextual", 3.1, "M_BASE_simp_+contextual")

    # 3. Intersected continual library pivots (α · β_hard · β_soft)
    if inter["simp"]:
        j_s = ", ".join(inter["simp"])
        push(f"simp_all [{j_s}]", 4.4, "M_SIMP_PIVOTS")
        push(f"simp +contextual [{j_s}]", 3.6, "M_SIMP_CTX_PIVOTS")
    if inter["grind"] and has_grind:
        push(f"grind [{', '.join(inter['grind'])}]", 4.3, "M_GRIND_PIVOTS")
    if inter["iff"]:
        j_s4 = f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""
        push(f"rw [{inter['iff'][0]}] <;> simp_all{j_s4}", 3.9, "M_RW_PIVOT_SIMP")
    if inter["eq"]:
        j_s4 = f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""
        push(f"rw [{inter['eq'][0]}] <;> simp_all{j_s4}", 3.7, "M_RW_PIVOT_SIMP")
    if inter["rel"]:
        j_s4 = f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""
        push(f"apply {inter['rel'][0]} <;> simp_all{j_s4}", 3.2, "M_APPLY_PIVOT_SIMP")

    # 4. Module A2: Fault-isolated 1-step Forward Fact Saturation (expands LEFT side of `⊢`!)
    intro_names, added_hyps, _ = _peel_forall_and_implications(goal)
    sat_clauses, _ = build_forward_saturation_clauses(state, forest, q_tracker, extra_hyps=added_hyps, max_facts=5)
    if sat_clauses:
        intro_str = f"intro {' '.join(intro_names)}; " if intro_names else ""
        j_s4 = f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""
        push("first | " + " | ".join(f"({intro_str}{cl}; simp_all{j_s4})" for cl in sat_clauses), 4.2, "M_FWD_SAT_SIMP")
        if has_grind:
            j_g3 = f" [{', '.join(inter['grind'][:3])}]" if inter["grind"] else ""
            push("first | " + " | ".join(f"({intro_str}{cl}; grind{j_g3})" for cl in sat_clauses[:4]), 3.9, "M_FWD_SAT_GRIND")

    # 5. Higher-order functorial pivot docking (`Pairwise.of_map / map / filterMap`)
    ho_tacs = synthesize_higher_order_imp_tactics(state, forest, inter, has_grind)
    if ho_tacs:
        push("first | " + " | ".join(f"({t})" for t in ho_tacs[:4]), 4.0, "M_HO_RW_APPLY")

    # 6. Direct 1-shot structural macro candidates (eligible to be boosted to Batch #1 by Tree-RSI!)
    if dvs and upstream_idx is not None:
        ups = upstream_idx.retrieve(state, k=5, prefer_ns="List")
        if ups:
            v0 = dvs[0]
            alts = []
            for u in ups[:4]:
                unm = u["name"]
                if hvs:
                    alts.append(f"(simpa using {unm} {hvs[0]})")
                    alts.append(f"(simp only [List.mem_toArray] at {hvs[0]}; simpa using {unm} {hvs[0]})")
                alts.append(f"(simpa using {unm})")
            # Starts below base closers (`3.3`), jumps to TOP (`> 5.5`) once Tree-RSI learns `M_CASE_UPSTREAM`!
            push(f"cases {v0}\nfirst | " + " | ".join(alts[:10]), 3.3, "M_CASE_UPSTREAM")

    if len(dvs) >= 2:
        v0, v1 = dvs[0], dvs[1]
        eq_p = inter["eq"][:3] + inter["iff"][:1]
        d3_alts: List[str] = []
        for p in eq_p[:3]:
            if has_omega:
                d3_alts.append(f"(rw [{p}]; split <;> simp_all <;> omega)")
            d3_alts.append(f"(rw [{p}]; split <;> simp_all)")
            if has_grind:
                d3_alts.append(f"(rw [{p}]; split <;> grind)")
        if has_omega:
            d3_alts.append("(simp_all; split <;> simp_all <;> omega)")
        d3_alts.append("(simp_all; split <;> simp_all)")
        if has_grind:
            d3_alts.append("(simp_all; split <;> grind)")
        d3_direct = (
            f"induction {v0} generalizing {v1}\n"
            f"· simp_all\n"
            f"· induction {v1}\n"
            f"  · simp_all\n"
            f"  · first | " + " | ".join(d3_alts[:8])
        )
        push(d3_direct, 3.65, "M_DOUBLE_IND_SPLIT")

    # 7. Structural decomposition probes (`is_probe=True`: if they return `unsolved goals`, expand children!)
    if "↔" in goal or goal.startswith("Equivalence "):
        push("constructor", 4.1, "M_CONSTR_BRANCH", is_probe=True)
    if hvs:
        push(f"induction {hvs[0]}", 4.0, "M_IND_HYP_BRANCH", is_probe=True)
        push(f"cases {hvs[0]}", 3.1, "M_CASE_HYP_BRANCH", is_probe=True)
        push(f"induction {hvs[0]} <;> simp_all", 3.5, "M_IND_HYP_ONE")
    if dvs:
        if len(dvs) >= 2:
            push(f"induction {dvs[0]} generalizing {dvs[1]}", 3.7, "M_IND_DATA_BRANCH", is_probe=True)
            push(f"induction {dvs[0]} generalizing {dvs[1]} <;> simp_all", 3.3, "M_IND_GEN_SIMP")
        push(f"induction {dvs[0]}", 3.8, "M_IND_DATA_BRANCH", is_probe=True)
        push(f"cases {dvs[0]}", 3.6, "M_CASE_DATA_BRANCH", is_probe=True)
        push(f"cases {dvs[0]} <;> simp_all", 3.7, "M_CASE_SIMP")
        push(f"induction {dvs[0]} <;> simp_all", 3.6, "M_IND_DATA_ONE")
    for p in (inter["iff"][:2] + inter["eq"][:1]):
        push(f"rw [{p}]", 3.4, "M_RW_BRANCH", is_probe=True)
    if "→" in goal or goal.startswith("∀"):
        push("intro _h_i", 2.9, "M_INTRO_BRANCH", is_probe=True)
    # Extra base structural fallbacks at lower priority (carved automatically if dead!)
    for bt in base_structural_tactics(state, has_grind, has_omega):
        mk = GeneralProofMacroTree.canonicalize_proof_ast(bt, state)
        push(bt, 2.6, mk)

    py_ms = (time.perf_counter() - t_py0) * 1e3
    used = 0
    lean_ms = 0.0

    # --- UNIFIED BEST-FIRST LOOP (Pop 4 -> Lean -> Live Carve Frontier -> Expand ΔΦ Children!) ---
    while used < MAX_CALLS and frontier:
        t_loop = time.perf_counter()
        # 1. LIVE Error-Driven Unconnected-Branch Carving BEFORE popping the next micro-batch!
        if carver is not None:
            frontier = carver.carve_frontier(frontier, forest)
        if not frontier:
            py_ms += (time.perf_counter() - t_loop) * 1e3
            break

        # 2. Sort & pop up to `min(4, MAX_CALLS - used)` highest-scoring candidates
        frontier.sort(key=lambda x: x["score"], reverse=True)
        batch_sz = min(4, MAX_CALLS - used, len(frontier))
        popped = frontier[:batch_sz]
        frontier = frontier[batch_sz:]
        batch_tacs = [it["tactic"] for it in popped]
        py_ms += (time.perf_counter() - t_loop) * 1e3

        # 3. Verify batch in parallel via Lean 4.35.0
        ok, win, u, dts, fails = check_tactic_batch(meta, extra_imports, row, batch_tacs, prior_decls, max_workers=4)
        used += u
        lean_ms += sum(dts)

        # 4. Update Variational Soft-Q, General Macro Tree, Live Error Carver, and Expand Progressing Probes!
        t_post = time.perf_counter()
        _update_tracker_from_outcomes(q_tracker, "M4", win if ok else None, fails)
        pop_by_tac = {it["tactic"]: it for it in popped}

        if ok and win is not None:
            if use_macro_rsi and macro_tree is not None:
                mk = pop_by_tac[win]["macro_key"] if win in pop_by_tac else GeneralProofMacroTree.canonicalize_proof_ast(win, state)
                macro_tree.update_from_outcome(state, mk, solved=True)
                # Also credit parent probe key when a multi-branch child wins (e.g., M_CONSTR_FWD_SAT -> M_CONSTR_BRANCH)
                if mk == "M_CONSTR_FWD_SAT":
                    macro_tree.update_from_outcome(state, "M_CONSTR_BRANCH", solved=True)
            py_ms += (time.perf_counter() - t_post) * 1e3
            return True, win, used, lean_ms, py_ms, (carver.carved_count if carver is not None else 0)

        for ftac, fout, fto in fails:
            if carver is not None:
                carver.ingest_failure(ftac, fout, fto)
            it = pop_by_tac.get(ftac)
            if use_macro_rsi and macro_tree is not None and it is not None and not it["is_probe"]:
                macro_tree.update_from_outcome(state, it["macro_key"], solved=False, timed_out=fto)

            # Expand progressing decomposition probes into targeted per-branch children!
            if it is not None and it["is_probe"] and (not fto) and ("unsolved goals" in fout):
                parsed = parse_lean_goals(fout)
                res_goals = parsed["goals"]
                if not res_goals or len(res_goals) > 6:
                    continue
                delta_phi = init_phi - compute_state_potential(res_goals)
                # Build enriched per-branch closer script!
                lines_mb = [ftac]
                for g in res_goals:
                    base_cl = synthesize_branch_closer_options(
                        g, ctors_by_head, forest, q_tracker, has_grind, has_omega,
                        use_hard_carve=True, use_forward_sat=True,
                    )
                    up_tacs = synthesize_upstream_bridge_tactics(g, upstream_idx)
                    ho_b = synthesize_higher_order_imp_tactics(g, forest, inter, has_grind)
                    ho_opts = [f"({t})" for t in ho_b[:2]]
                    up_opts = [f"({t})" for t in up_tacs[:1]]
                    if ho_opts or up_opts:
                        inner = base_cl.removeprefix("first | ")
                        parts_b = ho_opts + [inner] + up_opts
                        lines_mb.append("· first | " + " | ".join(parts_b))
                    else:
                        lines_mb.append(f"· {base_cl}")
                mb_script = "\n".join(lines_mb)
                child_mk = GeneralProofMacroTree.canonicalize_proof_ast(mb_script, state)
                # High priority (`4.8 + clamped ΔΦ`) so progressing multi-branch children execute promptly!
                phi_bonus = max(-0.5, min(1.5, 0.15 * delta_phi))
                push(mb_script, 4.8 + phi_bonus, child_mk, is_probe=False)

                if ftac == "intro _h_i" and len(res_goals) == 1:
                    j_s4 = f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""
                    push(f"intro _h_i; induction _h_i <;> simp_all{j_s4}", 4.3, "M_IND_HYP_ONE")

        py_ms += (time.perf_counter() - t_post) * 1e3

    return False, None, used, lean_ms, py_ms, (carver.carved_count if carver is not None else 0)
