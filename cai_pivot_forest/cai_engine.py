#!/usr/bin/env python3
"""Control-as-Inference Bidirectional Pivot Forest Engine (Gate B-1 + Increment Step A).

Implements Levine (2018) / CS 285 Lec-19 Slide 18 Forward-Backward Message Intersection:
    p(a | s)  ∝  α(s, a) · β_hard(s, a) · β_soft(f_tac, p)

Increment Step A adds two clean, orthogonal modules:
  A1 (Constraint side β_soft): Tactic-conditioned Variational Soft-Q `Q_var(f_tac, p)` with NO global
      hard deletion — timeout-prone `(grind, p)` pairs are suppressed ONLY for `grind` while keeping
      `p` 100% alive for `simp`, `rw`/`apply`, and forward saturation.
  A2 (Generator side α)      : 1-Step Local Hypothesis Forward Fact Saturation (`have _f_i := P h` and
      `rw [P] at h` expanding the LEFT side of `⊢` — the blue forward cone α on Slide 18!) plus
      multi-binder `∀`/`→` support in the generic 0/1/2-hop relational graph docker.

Five strictly controlled arms at EXACT EQUAL kernel budget (MAX_CALLS = 20):
  - B0 : Strong from-scratch baseline (generic `#print` constructors + per-branch decomposition)
  - M1 : Strict low-variance collapsed forward tree (Old Hegel: 1 summary rule per head-kind, no sat)
  - M2 : High-variance per-sample memory, flat Unicode BM25, NO β_hard / β_soft carving, no sat
  - M3 : High-variance α (incl. forward saturation) + β_hard + Optimistic Max Backup (Levine Eq. 7)
  - M4 : High-variance MaxEnt α (incl. forward saturation) + β_hard + Tactic-Conditioned Variational β_soft (Levine Eq. 15/19)
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from cai_pivot_forest.lean_env import (
    STOP_SYMS,
    check_tactic_batch,
    extract_head_symbols,
    extract_primary_goal_head,
    full_unicode_tokens,
    parse_binary_rel,
    parse_lean_goals,
    verified_sig_as_cached_decl,
)

MAX_CALLS = 20
TAU = 0.60
ETA = 0.35
GAMMA = 0.85


# ---------------------------------------------------------------------------
# 1. Generic Relational Graph Path Finder (Handles `∀`, Multi-`→`, 0/1/2-Hop)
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


def _peel_forall_and_implications(goal_str: str) -> Tuple[List[str], List[Tuple[str, str]], str]:
    """Peel leading `∀ (x y : T), ...` and `A → B → C` into intro binder names, new hyps, and core goal."""
    s = goal_str.strip()
    intro_names: List[str] = []
    added_hyps: List[Tuple[str, str]] = []

    # Peel leading `∀ ... , body`
    if s.startswith("∀"):
        # Find top-level comma separating binders from body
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
            binders_str = s[1:comma_idx].strip()
            body = s[comma_idx + 1:].strip()
            # Count binder variables (handles `{x y : T}`, `(x : T)`, or bare `x y`)
            grps = re.findall(r"[\(\{\[]([^\)\}\]]+)[\)\}\]]", binders_str)
            if grps:
                for grp in grps:
                    lhs = grp.split(":", 1)[0].strip()
                    for tok in lhs.split():
                        if tok.isidentifier():
                            intro_names.append(tok)
            else:
                for tok in binders_str.split():
                    if tok.isidentifier() and tok != ":":
                        intro_names.append(tok)
                    elif tok == ":":
                        break
            s = body

    # Peel up to 3 top-level implications `A → B`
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


def find_local_rel_path_tactic(
    branch: dict,
    ctors_by_head: Dict[str, List[dict]],
    symm_pivots: Dict[str, List[str]],
    refl_pivots: Dict[str, List[str]],
    trans_pivots: Dict[str, List[str]],
) -> List[str]:
    """Generic 0/1/2-hop forward-backward path intersection in local relational hypotheses."""
    hyps = list(branch["hyps"])
    intro_names, added_hyps, core_goal = _peel_forall_and_implications(branch["goal"])
    hyps.extend(added_hyps)
    intro_prefix = f"intro {' '.join(intro_names)}; " if intro_names else ""

    brel = parse_binary_rel(core_goal)
    if brel is None:
        return []
    rtag, target_l, target_r = brel
    out: List[str] = []

    trans_ops: List[str] = list(trans_pivots.get(rtag, []))
    for c in ctors_by_head.get(rtag, []):
        if c["is_trans"] and c["name"] not in trans_ops:
            trans_ops.append(c["name"])
    symm_ops: List[str] = list(symm_pivots.get(rtag, []))
    refl_ops: List[str] = list(refl_pivots.get(rtag, []))

    # 0-hop reflexivity
    if target_l == target_r:
        out.append(f"{intro_prefix}rfl")
        for rp in refl_ops[:2]:
            out.append(f"{intro_prefix}exact {rp}")
        return out

    # Directed graph from local hypotheses (+ 1-step forward symmetry edges from α!)
    adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for hname, hty in hyps:
        hrel = parse_binary_rel(hty)
        if hrel is not None and hrel[0] == rtag:
            _, u, v = hrel
            adj[u].append((v, hname))
            for sp in symm_ops[:1]:
                adj[v].append((u, f"({sp} {hname})"))

    # 1-hop direct / symmetry match
    for nxt, expr in adj.get(target_l, []):
        if nxt == target_r:
            cand = f"{intro_prefix}exact {expr}"
            if cand not in out:
                out.append(cand)

    # 2-hop transitive meet-in-the-middle docking
    if trans_ops:
        top_t = trans_ops[0]
        for mid, e1 in adj.get(target_l, []):
            for nxt, e2 in adj.get(mid, []):
                if nxt == target_r:
                    cand = f"{intro_prefix}exact {top_t} {e1} {e2}"
                    if cand not in out:
                        out.append(cand)
                        if len(out) >= 3:
                            return out
    return out


# ---------------------------------------------------------------------------
# 2. Module A1: Tactic-Conditioned Variational Soft-Q Tracker (β_soft)
# ---------------------------------------------------------------------------

def infer_tac_family(tactic: str) -> str:
    if "grind" in tactic:
        return "grind"
    if "have _f" in tactic:
        return "forward"
    if "rw [" in tactic or "apply " in tactic:
        return "rw_apply"
    return "simp"


class VariationalSoftQTracker:
    """Tactic-conditioned backward utility β_soft(f_tac, p) = exp(Q(f_tac, p) / τ).

    Modes:
      - 'variational' (M4, Levine Eq. 15/19): Expected soft-Bellman update PER `(tac_family, pivot)`.
          NEVER globally bans a pivot! Only suppresses `(grind, p)` if `grind` repeatedly times out on `p`,
          preserving `p` at full strength in `simp`, `rw_apply`, and `forward` saturation!
      - 'optimistic'  (M3, Levine Eq. 7)    : Optimistic max backup per `(tac_family, pivot)`, no timeout carving.
      - 'flat'        (M1/M2/B0)            : Constant 0.0.
    """

    def __init__(self, mode: str = "variational") -> None:
        self.mode = mode
        self.q_pair: Dict[Tuple[str, str], float] = defaultdict(float)
        self.timeouts_pair: Dict[Tuple[str, str], int] = Counter()
        self.uses_pair: Dict[Tuple[str, str], int] = Counter()

    def score(self, family: str, pivot: str) -> float:
        if self.mode == "flat":
            return 0.0
        return self.q_pair.get((family, pivot), 0.0)

    def admit_for_family(self, family: str, pivot: str) -> bool:
        """Module A1: Tactic-conditioned anti-bloat gate (ONLY suppresses timeout-bloat inside `grind`!)."""
        if self.mode != "variational":
            return True
        if family == "grind":
            if self.timeouts_pair.get(("grind", pivot), 0) >= 2 and self.q_pair.get(("grind", pivot), 0.0) < -0.15:
                return False
        # For simp / rw_apply / forward: NEVER hard-delete! Soft Boltzmann score handles ranking smoothly.
        return True

    def count_suppressed_grind(self, pivot_names: Sequence[str]) -> int:
        if self.mode != "variational":
            return 0
        return sum(1 for nm in pivot_names if not self.admit_for_family("grind", nm))

    def soft_v(self, family: str, keys: Sequence[str]) -> float:
        if not keys or self.mode == "flat":
            return 0.0
        vals = [self.q_pair.get((family, k), 0.0) / TAU for k in keys]
        m = max(vals)
        return TAU * (m + math.log(sum(math.exp(v - m) for v in vals) / len(vals)))

    def update(self, family: str, pivot: str, reward: float, next_keys: Sequence[str] = (), timed_out: bool = False) -> None:
        if self.mode == "flat":
            return
        key = (family, pivot)
        self.uses_pair[key] += 1
        if timed_out:
            self.timeouts_pair[key] += 1
        target = reward + GAMMA * self.soft_v(family, next_keys)
        cur = self.q_pair.get(key, 0.0)
        if self.mode == "variational":
            self.q_pair[key] = (1.0 - ETA) * cur + ETA * target
        elif self.mode == "optimistic":
            self.q_pair[key] = max(cur, target)


# ---------------------------------------------------------------------------
# 3. Module A2: High-Variance Forward Hypothesis Forest (α) + Forward Fact Saturation
# ---------------------------------------------------------------------------

def _count_explicit_non_hyp_binders(sig: str, hyp_vars: Sequence[str]) -> int:
    """Count explicit `(...)` binder groups in theorem header that are NOT the single hypothesis."""
    before_colon = sig.rsplit(":", 1)[0] if ":" in sig else sig
    hyp_set = set(hyp_vars)
    extra = 0
    for grp in re.findall(r"\(([^\)]+)\)", before_colon):
        lhs = grp.split(":", 1)[0].strip()
        toks = [t for t in lhs.split() if t.isidentifier()]
        if toks and not any(t in hyp_set for t in toks):
            extra += len(toks)
    return extra


class ForwardHypothesisForest:
    """Continual Forward Knowledge Representation (α) with optional strict collapse (Old Hegel M1)."""

    def __init__(self, strict_collapse: bool = False) -> None:
        self.strict_collapse = strict_collapse
        self.decls: List[str] = []
        self.entries: List[dict] = []
        self.by_head: Dict[str, List[dict]] = defaultdict(list)
        self.strict_slot: Dict[Tuple[str, str], dict] = {}
        self.symm_pivots: Dict[str, List[str]] = defaultdict(list)
        self.refl_pivots: Dict[str, List[str]] = defaultdict(list)
        self.trans_pivots: Dict[str, List[str]] = defaultdict(list)
        # Module A2: Forward-chaining unary elimination rules indexed by premise head!
        # PremHead -> list of {"name": clean_name, "prem_head": str, "conc_head": str, "tokens": set}
        self.forward_rules: Dict[str, List[dict]] = defaultdict(list)
        self.schemas_by_sig: Dict[str, List[str]] = defaultdict(list)
        self.bm25_corpus: List[Tuple[str, Set[str]]] = []

    def sig_key(self, state: dict) -> str:
        g = state["goal"]
        return f"{state['primary_head']}|iff={int('↔' in g)}|hyp={int(bool(state['hyp_vars']))}|d2={int(len(state['data_vars']) >= 2)}"

    def add_verified_theorem(self, row: dict, state: dict, win_tactic: str) -> None:
        self.decls.append(verified_sig_as_cached_decl(row["sig"]))
        name = row["clean_name"]
        goal = state["goal"]
        phead = state["primary_head"]
        heads = list(state["head_syms"])
        q_toks = full_unicode_tokens(row["sig"], goal)
        self.bm25_corpus.append((name, q_toks))

        kind = "iff" if "↔" in goal else ("eq" if "=" in goal else "rel")
        lhs_syms: Set[str] = set()
        is_definitional = False
        if "↔" in goal:
            lhs_part, rhs_part = goal.split("↔", 1)
            lhs_syms = set(extract_head_symbols(lhs_part))
            is_definitional = (
                (len(lhs_part.strip()) < len(rhs_part.strip()) and any(
                    k in rhs_part for k in ("∀", "∃", "∧", "∨", "∈", "→", "=")
                ))
                or ("=" in rhs_part and "=" not in lhs_part and len(rhs_part.strip()) <= len(lhs_part.strip()) + 8)
            )
        elif "=" in goal:
            lhs_part, rhs_part = goal.split("=", 1)
            lhs_syms = set(extract_head_symbols(lhs_part))
            is_definitional = len(lhs_syms) >= 1 and len(lhs_part.strip()) <= len(rhs_part.strip()) + 15
        else:
            lhs_syms = set(heads[:3])

        entry = {
            "name": name,
            "orig_name": row["name"],
            "kind": kind,
            "primary_head": phead,
            "heads": heads,
            "lhs_syms": lhs_syms,
            "is_definitional": is_definitional,
            "goal": goal,
            "tokens": q_toks,
            "sig_len": len(goal),
        }

        if self.strict_collapse:
            # M1_OldHegel: low-variance rigid compression — 1 single summary per (primary_head, kind)
            slot = (phead, kind)
            prev = self.strict_slot.get(slot)
            if prev is None or entry["sig_len"] <= prev["sig_len"]:
                self.strict_slot[slot] = entry
            self.entries = list(self.strict_slot.values())
            self.by_head = defaultdict(list)
            for e in self.entries:
                self.by_head[e["primary_head"]].append(e)
            lifted = self._abstract_tactic(win_tactic, state)
            if lifted:
                self.schemas_by_sig[self.sig_key(state)] = [lifted]
            return

        # HIGH-VARIANCE MULTI-GRANULARITY FORWARD FOREST (M3 / M4)
        self.entries.append(entry)
        for h in set([phead] + heads + list(lhs_syms)):
            self.by_head[h].append(entry)

        # 1. Lift algebraic relational properties (refl / symm / trans)
        brel = state.get("bin_rel")
        if brel is not None:
            rtag, gl, gr = brel
            rel_hyps = [parse_binary_rel(ty) for _, ty in state["hyps"]]
            rel_hyps = [rh for rh in rel_hyps if rh is not None and rh[0] == rtag]
            if gl == gr and len(rel_hyps) == 0:
                if name not in self.refl_pivots[rtag]:
                    self.refl_pivots[rtag].append(name)
            elif len(rel_hyps) == 1:
                _, hl, hr = rel_hyps[0]
                if hl == gr and hr == gl:
                    if name not in self.symm_pivots[rtag]:
                        self.symm_pivots[rtag].append(name)
            elif len(rel_hyps) == 2:
                (_, a1, b1), (_, a2, b2) = rel_hyps[0], rel_hyps[1]
                if (a1 == gl and b1 == a2 and b2 == gr) or (a2 == gl and b2 == a1 and b1 == gr):
                    if name not in self.trans_pivots[rtag]:
                        self.trans_pivots[rtag].append(name)
        elif _split_top_implication(goal) is not None:
            ant, cons = _split_top_implication(goal)
            ar, cr = parse_binary_rel(ant), parse_binary_rel(cons)
            if ar is not None and cr is not None and ar[0] == cr[0]:
                if ar[1] == cr[2] and ar[2] == cr[1]:
                    if name not in self.symm_pivots[ar[0]]:
                        self.symm_pivots[ar[0]].append(name)

        # 2. Module A2: Lift unary Forward-Chaining Saturation Rules (`h : Prem → Conc`)!
        # Only lift clean unary rules (0 extra explicit non-hyp binders) so `P h` typechecks cleanly!
        extra_exp = _count_explicit_non_hyp_binders(row["sig"], state["hyp_vars"])
        if extra_exp == 0:
            prem_ty: Optional[str] = None
            conc_str: str = goal
            if len(state["hyp_vars"]) == 1:
                hv0 = state["hyp_vars"][0]
                for vn, vt in state["hyps"]:
                    if vn == hv0:
                        prem_ty = vt
                        break
            elif len(state["hyp_vars"]) == 0 and _split_top_implication(goal) is not None:
                prem_ty, conc_str = _split_top_implication(goal)

            if prem_ty is not None:
                prem_head = extract_primary_goal_head(prem_ty)
                prem_syms = set(extract_head_symbols(prem_ty))
                conc_head = extract_primary_goal_head(conc_str)
                conc_syms = set(extract_head_symbols(conc_str))
                f_rec = {
                    "name": name,
                    "prem_head": prem_head,
                    "prem_syms": prem_syms,
                    "conc_head": conc_head,
                    "conc_syms": conc_syms,
                    "tokens": q_toks,
                }
                for ph in set([prem_head] + [s for s in prem_syms if s not in ("Eq", "Iff", "Other")]):
                    if all(x["name"] != name for x in self.forward_rules[ph]):
                        self.forward_rules[ph].append(f_rec)

        # 3. Lift role-abstracted tactic schemas (keep up to 6 diverse competing schemas!)
        lifted = self._abstract_tactic(win_tactic, state)
        if lifted:
            sk = self.sig_key(state)
            if lifted not in self.schemas_by_sig[sk]:
                self.schemas_by_sig[sk].insert(0, lifted)
                self.schemas_by_sig[sk] = self.schemas_by_sig[sk][:6]

    def _abstract_tactic(self, tac: str, state: dict) -> Optional[str]:
        if "\n" in tac or tac in ("rfl", "simp", "simp_all", "omega", "grind"):
            return None
        s = tac
        if state["data_vars"]:
            s = re.sub(rf"\b{re.escape(state['data_vars'][0])}\b", "$D0", s)
        if len(state["data_vars"]) >= 2:
            s = re.sub(rf"\b{re.escape(state['data_vars'][1])}\b", "$D1", s)
        if state["hyp_vars"]:
            s = re.sub(rf"\b{re.escape(state['hyp_vars'][0])}\b", "$H0", s)
        if len(state["hyp_vars"]) >= 2:
            s = re.sub(rf"\b{re.escape(state['hyp_vars'][1])}\b", "$H1", s)
        return s

    def instantiate_schemas(self, state: dict) -> List[str]:
        sk = self.sig_key(state)
        out: List[str] = []
        for tmpl in self.schemas_by_sig.get(sk, []):
            if "$D0" in tmpl and not state["data_vars"]:
                continue
            if "$D1" in tmpl and len(state["data_vars"]) < 2:
                continue
            if "$H0" in tmpl and not state["hyp_vars"]:
                continue
            if "$H1" in tmpl and len(state["hyp_vars"]) < 2:
                continue
            s = tmpl
            if state["data_vars"]:
                s = s.replace("$D0", state["data_vars"][0])
            if len(state["data_vars"]) >= 2:
                s = s.replace("$D1", state["data_vars"][1])
            if state["hyp_vars"]:
                s = s.replace("$H0", state["hyp_vars"][0])
            if len(state["hyp_vars"]) >= 2:
                s = s.replace("$H1", state["hyp_vars"][1])
            if s not in out:
                out.append(s)
        return out


# ---------------------------------------------------------------------------
# 4. Backward Constraint Carving (β_hard) & Forward Saturation Prefix Builder
# ---------------------------------------------------------------------------

def bm25_rank(query_tokens: Set[str], corpus: List[Tuple[str, Set[str]]], k: int = 8) -> List[str]:
    if not corpus:
        return []
    n_docs = len(corpus)
    df: Counter = Counter()
    for _, toks in corpus:
        for t in toks:
            df[t] += 1
    avgdl = sum(len(toks) for _, toks in corpus) / max(1, n_docs)
    scored = []
    for nm, toks in corpus:
        score = 0.0
        dl = len(toks)
        for q in query_tokens:
            if q in toks:
                idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
                score += idf * (2.5 / (1.0 + 1.5 * (0.25 + 0.75 * dl / max(1.0, avgdl))))
        scored.append((score, nm))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [nm for sc, nm in scored[:k] if sc > 0.0]


def intersect_forward_backward_pivots(
    state: dict,
    forest: ForwardHypothesisForest,
    q_tracker: VariationalSoftQTracker,
    use_hard_carve: bool = True,
    max_simp: int = 6,
    max_grind: int = 4,
) -> dict:
    """Compute tactic-conditioned intersection `α(s,p) · β_hard(s,p) · β_soft(f_tac, p)`."""
    goal = state["goal"]
    hyp_str = " ".join(ty for _, ty in state.get("hyps", []))
    full_syms = set(state["head_syms"]) | set(extract_head_symbols(hyp_str))
    non_generic_syms = {s for s in full_syms if s not in ("Eq", "Iff", "Other", "Impl", "Forall", "Exists")}
    g_toks = full_unicode_tokens("", goal + " " + hyp_str)

    pool: Dict[str, dict] = {}
    for sym in full_syms:
        for e in forest.by_head.get(sym, []):
            pool[e["name"]] = e
    if not use_hard_carve:
        for e in forest.entries:
            pool[e["name"]] = e

    base_scored: List[Tuple[float, dict]] = []
    for nm, e in pool.items():
        if use_hard_carve:
            e_non_gen = {s for s in (e["lhs_syms"] | set(e["heads"])) if s not in ("Eq", "Iff", "Other")}
            if not (e_non_gen & non_generic_syms):
                continue
            lhs_non_gen = {s for s in e["lhs_syms"] if s not in ("Eq", "Iff", "Other")}
            if e["kind"] in ("eq", "iff") and lhs_non_gen and not (lhs_non_gen & non_generic_syms):
                continue
        shared_lhs = len((e["lhs_syms"] - {"Eq", "Iff"}) & non_generic_syms)
        tok_ov = len(g_toks & e["tokens"]) / max(1.0, math.sqrt(len(e["tokens"]) + 1.0))
        log_alpha = (
            (2.2 if e["is_definitional"] else 0.4)
            + 1.6 * shared_lhs
            + (1.2 if e["primary_head"] == state["primary_head"] else 0.0)
            + 0.7 * tok_ov
        )
        base_scored.append((log_alpha, e))

    # Tactic-conditioned ranking (Module A1!): rank separately for `simp`, `grind`, and `rw_apply`!
    simp_ranked = sorted(
        [(la + q_tracker.score("simp", e["name"]) / TAU, e) for la, e in base_scored],
        key=lambda x: x[0], reverse=True,
    )
    grind_ranked = sorted(
        [
            (la + q_tracker.score("grind", e["name"]) / TAU, e)
            for la, e in base_scored
            if q_tracker.admit_for_family("grind", e["name"])
        ],
        key=lambda x: x[0], reverse=True,
    )
    rw_ranked = sorted(
        [(la + q_tracker.score("rw_apply", e["name"]) / TAU, e) for la, e in base_scored],
        key=lambda x: x[0], reverse=True,
    )

    return {
        "simp": [e["name"] for _, e in simp_ranked[:max_simp]],
        "grind": [e["name"] for sc, e in grind_ranked[:max_grind] if sc > 0.5],
        "eq": [e["name"] for _, e in rw_ranked if e["kind"] == "eq"][:4],
        "iff": [e["name"] for _, e in rw_ranked if e["kind"] == "iff"][:4],
        "rel": [e["name"] for _, e in rw_ranked if e["kind"] == "rel"][:4],
        "all_ranked": [e["name"] for _, e in simp_ranked[:8]],
    }


def build_forward_saturation_clauses(
    state: dict,
    forest: Optional[ForwardHypothesisForest],
    q_tracker: Optional[VariationalSoftQTracker],
    extra_hyps: Sequence[Tuple[str, str]] = (),
    max_facts: int = 5,
) -> Tuple[List[str], List[str]]:
    """Module A2: Fault-isolated 1-step (and symm-chained 2-step) Forward Fact Saturation clauses!

    Returns (list of isolated step-clauses like `have _f := P h` or `rw [iff_p] at h`, used_pivot_names).
    Each clause is wrapped independently inside Lean's `first | (<clause>; <closer>) | ...` so a single
    type mismatch NEVER swallows subsequent clauses!
    """
    if forest is None or forest.strict_collapse:
        return [], []
    hyps = list(state.get("hyps", [])) + list(extra_hyps)
    hyp_vars_set = set(state.get("hyp_vars", [])) | {vn for vn, _ in extra_hyps}
    goal_head = state.get("primary_head", "Other")
    goal_syms = set(state.get("head_syms", []))
    goal_toks = full_unicode_tokens("", state.get("goal", ""))

    cands: List[Tuple[float, str, str]] = []
    for vn, vt in hyps:
        if vn not in hyp_vars_set:
            continue
        h_head = extract_primary_goal_head(vt)
        h_syms = set(extract_head_symbols(vt))
        seen_r: Set[str] = set()
        for key in set([h_head] + [s for s in h_syms if s not in ("Eq", "Iff", "Other")]):
            for frec in forest.forward_rules.get(key, []):
                rname = frec["name"]
                if rname in seen_r:
                    continue
                seen_r.add(rname)
                conc_match = 2.0 if (frec["conc_head"] == goal_head or (frec["conc_syms"] & goal_syms)) else 0.0
                proj_bonus = 1.2 if frec["conc_head"] in ("Eq", "Iff", "LT", "LE", "Exists", "Perm") else 0.3
                tok_ov = 0.5 * len(goal_toks & frec["tokens"])
                q_s = (q_tracker.score("forward", rname) / TAU) if q_tracker is not None else 0.0
                cands.append((conc_match + proj_bonus + tok_ov + q_s, rname, vn))

    cands.sort(key=lambda x: x[0], reverse=True)
    clauses: List[str] = []
    used_names: List[str] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for _, rname, vn in cands:
        if (rname, vn) in seen_pairs:
            continue
        seen_pairs.add((rname, vn))
        clauses.append(f"have _f := {rname} {vn}")
        used_names.append(rname)
        # If this hypothesis has a proved symmetry pivot, also emit 2-hop `P (symm h)` (e.g. `p.symm.eq_nil`!)
        for vn2, vt2 in hyps:
            if vn2 == vn:
                h_head2 = extract_primary_goal_head(vt2)
                if h_head2 in forest.symm_pivots and rname not in forest.symm_pivots[h_head2]:
                    sp = forest.symm_pivots[h_head2][0]
                    clauses.append(f"have _f := {rname} ({sp} {vn})")
                    used_names.append(sp)
                break
        if len(clauses) >= max_facts:
            break

    # Also isolated forward hypothesis rewriting (`rw [iff_p] at h`) when a proved `iff` pivot matches `h`
    for vn, vt in hyps[:2]:
        if vn not in hyp_vars_set:
            continue
        h_syms = {s for s in extract_head_symbols(vt) if s not in ("Eq", "Iff", "Other")}
        if not h_syms:
            continue
        for sym in h_syms:
            for e in forest.by_head.get(sym, []):
                if e["kind"] == "iff" and (e["lhs_syms"] & h_syms):
                    clauses.append(f"rw [{e['name']}] at {vn}")
                    used_names.append(e["name"])
                    break
            if len(clauses) >= max_facts + 2:
                break

    return clauses[:max_facts + 2], list(dict.fromkeys(used_names))


# ---------------------------------------------------------------------------
# 5. Shared Base Structural Tactics & Per-Branch Bidirectional Docking Synthesizer
# ---------------------------------------------------------------------------

def base_structural_tactics(state: dict, has_grind: bool, has_omega: bool) -> List[str]:
    tacs: List[str] = ["rfl", "simp_all", "simp +contextual"]
    if has_omega:
        tacs.append("omega")
    if has_grind:
        tacs.append("grind")
    def_heads = [s for s in state["head_syms"] if s not in ("Perm", "Sublist", "Subset", "Iff", "Eq")]
    if def_heads:
        tacs.append(f"simp_all [{def_heads[0]}]")
    tacs.append("constructor <;> simp_all")
    if has_grind:
        tacs.append("constructor <;> grind")

    hvs = state["hyp_vars"]
    dvs = state["data_vars"]
    for h in hvs[:2]:
        tacs.append(f"cases {h} <;> simp_all")
        tacs.append(f"induction {h} <;> simp_all")
        if has_grind:
            tacs.append(f"induction {h} <;> grind")
    for v in dvs[:2]:
        tacs.append(f"cases {v} <;> simp_all")
        if has_grind:
            tacs.append(f"cases {v} <;> grind")
        tacs.append(f"induction {v} <;> simp_all")
        if has_grind:
            tacs.append(f"induction {v} <;> grind")
    if len(dvs) >= 2:
        tacs.append(f"induction {dvs[0]} generalizing {dvs[1]} <;> simp_all")
        tacs.append(f"cases {dvs[0]} <;> cases {dvs[1]} <;> simp_all")
    tacs.append("intro h; induction h <;> simp_all")

    seen: Set[str] = set()
    out: List[str] = []
    for t in tacs:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def synthesize_branch_closer_options(
    branch: dict,
    ctors_by_head: Dict[str, List[dict]],
    forest: Optional[ForwardHypothesisForest],
    q_tracker: Optional[VariationalSoftQTracker],
    has_grind: bool,
    has_omega: bool,
    use_hard_carve: bool,
    use_forward_sat: bool,
    flat_top_lemmas: Sequence[str] = (),
    upstream_idx=None,
) -> str:
    """Synthesize a targeted per-branch Lean closer combining forward saturation α + backward carving β."""
    parts: List[str] = []

    # 1. Generic local relational graph docking (0/1/2-hop incl. ∀ and multi-→!)
    symm_p = forest.symm_pivots if forest is not None else {}
    refl_p = forest.refl_pivots if forest is not None else {}
    trans_p = forest.trans_pivots if forest is not None else {}
    graph_tacs = find_local_rel_path_tactic(branch, ctors_by_head, symm_p, refl_p, trans_p)
    for gt in graph_tacs[:3]:
        parts.append(f"({gt})")

    # 2. Retrieve branch-specific intersected pivots α(branch) · β(branch)
    simp_p: List[str] = []
    grind_p: List[str] = []
    rel_p: List[str] = []
    if forest is not None and q_tracker is not None:
        if flat_top_lemmas:
            simp_p = list(flat_top_lemmas[:6])
            grind_p = list(flat_top_lemmas[:6])
            rel_p = list(flat_top_lemmas[:2])
        else:
            inter = intersect_forward_backward_pivots(
                branch, forest, q_tracker, use_hard_carve=use_hard_carve,
                max_simp=5, max_grind=4 if q_tracker.mode == "variational" else 6,
            )
            simp_p = inter["simp"]
            grind_p = inter["grind"]
            rel_p = inter["rel"] + inter["iff"]

    # 3. Module A2: Fault-isolated 1-step Forward Fact Saturation inside the branch (incl. after `intro`!)
    goal = branch["goal"]
    intro_names, added_hyps, core_goal = _peel_forall_and_implications(goal)
    if use_forward_sat and forest is not None:
        sat_clauses, _ = build_forward_saturation_clauses(branch, forest, q_tracker, extra_hyps=added_hyps, max_facts=4)
        if sat_clauses:
            intro_str = f"intro {' '.join(intro_names)}; " if intro_names else ""
            j_s = f" [{', '.join(simp_p[:4])}]" if simp_p else ""
            for cl in sat_clauses[:4]:
                parts.append(f"({intro_str}{cl}; simp_all{j_s})")
                if has_omega:
                    parts.append(f"({intro_str}{cl}; simp_all; omega)")

    # 4. Generic `#print`-discovered inductive constructors for this branch's goal head
    bhead = extract_primary_goal_head(core_goal)
    if bhead in ctors_by_head:
        trans_ctors = [c["name"] for c in ctors_by_head[bhead] if c["is_trans"]]
        for tc in trans_ctors[:1]:
            parts.append(f"(apply {tc} <;> assumption)")
            if has_grind:
                parts.append(f"(grind [{tc}])")
        for c in ctors_by_head[bhead]:
            cname = c["name"]
            if c["is_nullary"]:
                parts.append(f"(exact {cname})")
            elif not c["is_trans"]:
                parts.append(f"(exact {cname} ..)")
                parts.append(f"(apply {cname} <;> assumption)")
                ih_vars = [v for v, _ in branch["hyps"] if v.startswith("ih") or v.startswith("h")]
                for ih in ih_vars[:2]:
                    parts.append(f"(exact {cname} _ {ih})")

    # 5. Handle top-level implication/forall inside branch
    if intro_names:
        intro_str = f"intro {' '.join(intro_names)}; "
        for rp in rel_p[:2]:
            parts.append(f"({intro_str}apply {rp} <;> simp_all)")
        if simp_p:
            parts.append(f"({intro_str}simp_all [{', '.join(simp_p)}])")
        parts.append(f"({intro_str}simp_all)")
        if has_grind:
            parts.append(f"({intro_str}grind)")

    # 6. Core closers (fast first, heavier last) + fair Upstream Premise Index if provided
    if upstream_idx is not None:
        ups = upstream_idx.retrieve(branch, k=4, prefer_ns="List")
        hvs_b = branch.get("hyp_vars", [])
        for u in ups[:3]:
            unm = u["name"]
            if hvs_b:
                parts.append(f"(simpa using {unm} {hvs_b[0]})")
            parts.append(f"(simpa using {unm})")
    parts.extend(["assumption", "rfl"])
    if simp_p:
        parts.append(f"(simp_all [{', '.join(simp_p)}])")
        parts.append(f"(simp +contextual [{', '.join(simp_p)}])")
    parts.append("simp_all")
    parts.append("(simp +contextual)")
    if has_omega:
        parts.append("omega")
    if "if " in goal or "match " in goal:
        parts.append("(split <;> simp_all" + (f" [{', '.join(simp_p)}]" if simp_p else "") + ")")
    if branch["data_vars"]:
        u = branch["data_vars"][-1]
        parts.append(f"(cases {u} <;> simp_all" + (f" [{', '.join(simp_p)}]" if simp_p else "") + ")")
    for rp in rel_p[:2]:
        parts.append(f"(apply {rp} <;> simp_all" + (f" [{', '.join(simp_p)}]" if simp_p else "") + ")")
    if has_grind:
        if grind_p:
            parts.append(f"(grind [{', '.join(grind_p)}])")
        parts.append("grind")

    seen: Set[str] = set()
    uniq: List[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return "first | " + " | ".join(uniq[:16])


def build_multibranch_script(
    step1: str,
    res_goals: Sequence[dict],
    ctors_by_head: Dict[str, List[dict]],
    forest: Optional[ForwardHypothesisForest],
    q_tracker: Optional[VariationalSoftQTracker],
    has_grind: bool,
    has_omega: bool,
    use_hard_carve: bool,
    use_forward_sat: bool,
    flat_top_lemmas: Sequence[str] = (),
    upstream_idx=None,
) -> str:
    lines = [step1]
    for g in res_goals:
        closer = synthesize_branch_closer_options(
            g, ctors_by_head, forest, q_tracker, has_grind, has_omega,
            use_hard_carve=use_hard_carve, use_forward_sat=use_forward_sat,
            flat_top_lemmas=flat_top_lemmas, upstream_idx=upstream_idx,
        )
        lines.append(f"· {closer}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Unified 5-Arm Solver (EXACT EQUAL MAX_CALLS = 20 Kernel Budget!)
# ---------------------------------------------------------------------------

def _extract_used_pivots(tactic: str) -> List[str]:
    return list(dict.fromkeys(re.findall(r"\b_b1_[A-Za-z0-9_']+\b", tactic)))


def _update_tracker_from_outcomes(
    q_tracker: Optional[VariationalSoftQTracker],
    arm: str,
    win: Optional[str],
    fails: Sequence[Tuple[str, str, bool]],
    progressing_pivots: Sequence[str] = (),
) -> None:
    if q_tracker is None or arm not in ("M3", "M4"):
        return
    if win is not None:
        fam = infer_tac_family(win)
        for p in _extract_used_pivots(win):
            q_tracker.update(fam, p, reward=+2.0, timed_out=False)
    for p in set(progressing_pivots):
        q_tracker.update("rw_apply", p, reward=+0.6, timed_out=False)
    for ftac, _, to in fails:
        used_ps = _extract_used_pivots(ftac)
        if not used_ps:
            continue
        fam = infer_tac_family(ftac)
        if to:
            rew = -1.5 / max(1.0, math.sqrt(len(used_ps)))
        elif len(used_ps) == 1:
            rew = -0.15
        else:
            rew = -0.04
        for p in used_ps:
            q_tracker.update(fam, p, reward=rew, timed_out=to)


def solve_theorem_arm(
    arm: str,
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    state: dict,
    ctors_by_head: Dict[str, List[dict]],
    forest: Optional[ForwardHypothesisForest],
    q_tracker: Optional[VariationalSoftQTracker],
    has_grind: bool,
    has_omega: bool,
    upstream_idx=None,
) -> Tuple[bool, Optional[str], int, float, float]:
    t_py0 = time.perf_counter()
    prior_decls = forest.decls if forest is not None else ()
    dvs = state["data_vars"]
    hvs = state["hyp_vars"]
    goal = state["goal"]
    def_heads = [s for s in state["head_syms"] if s not in ("Perm", "Sublist", "Subset", "Iff", "Eq")]

    flat_top8: List[str] = []
    inter: dict = {"simp": [], "grind": [], "eq": [], "iff": [], "rel": [], "all_ranked": []}
    lifted_schemas: List[str] = []
    use_hard_carve = arm in ("M1", "M3", "M4")
    use_forward_sat = arm in ("M3", "M4")

    if arm == "M2" and forest is not None:
        q_toks = full_unicode_tokens(row["sig"], goal)
        flat_top8 = bm25_rank(q_toks, forest.bm25_corpus, k=8)
        inter = {
            "simp": flat_top8, "grind": flat_top8,
            "eq": flat_top8[:2], "iff": flat_top8[:2], "rel": flat_top8[:2], "all_ranked": flat_top8,
        }
    elif arm in ("M1", "M3", "M4") and forest is not None and q_tracker is not None:
        max_g = 4 if arm == "M4" else 8
        max_s = 6 if arm == "M4" else 8
        inter = intersect_forward_backward_pivots(
            state, forest, q_tracker, use_hard_carve=use_hard_carve, max_simp=max_s, max_grind=max_g
        )
        lifted_schemas = forest.instantiate_schemas(state)

    # --- STAGE 0: Prior-Anchored + Intersected + 1-Step Forward Saturation Shots (cap=8 so Stage 1+2 get 12!) ---
    stage0: List[str] = []
    if forest is not None:
        stage0.extend(find_local_rel_path_tactic(
            state, ctors_by_head, forest.symm_pivots, forest.refl_pivots, forest.trans_pivots
        )[:2])
    else:
        stage0.extend(find_local_rel_path_tactic(state, ctors_by_head, {}, {}, {})[:2])

    if arm in ("M1", "M2", "M3", "M4"):
        stage0.extend(["rfl", "simp_all"])
        if has_grind:
            stage0.append("grind")
        if def_heads:
            stage0.append(f"simp_all [{def_heads[0]}]")
        for sc in lifted_schemas[:2]:
            stage0.append(sc)
        if inter["simp"]:
            j_s = ", ".join(inter["simp"])
            stage0.append(f"simp_all [{j_s}]")
            stage0.append(f"simp +contextual [{j_s}]")
        if inter["grind"] and has_grind:
            stage0.append(f"grind [{', '.join(inter['grind'])}]")
        # Module A2: Fault-isolated Top-Level Forward Fact Saturation (1 fast `simp_all` + 1 `grind` call!)
        if use_forward_sat and forest is not None:
            intro_names, added_hyps, _ = _peel_forall_and_implications(goal)
            sat_clauses, _ = build_forward_saturation_clauses(state, forest, q_tracker, extra_hyps=added_hyps, max_facts=5)
            if sat_clauses:
                intro_str = f"intro {' '.join(intro_names)}; " if intro_names else ""
                j_s = f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""
                alts_simp = " | ".join(f"({intro_str}{cl}; simp_all{j_s})" for cl in sat_clauses)
                stage0.append(f"first | {alts_simp}")
                if has_grind:
                    j_g = f" [{', '.join(inter['grind'][:3])}]" if inter["grind"] else ""
                    alts_grind = " | ".join(f"({intro_str}{cl}; grind{j_g})" for cl in sat_clauses[:4])
                    stage0.append(f"first | {alts_grind}")
        if inter["iff"]:
            stage0.append(f"rw [{inter['iff'][0]}] <;> simp_all" + (f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""))
        if inter["eq"]:
            stage0.append(f"rw [{inter['eq'][0]}] <;> simp_all" + (f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""))
        if inter["rel"]:
            stage0.append(f"apply {inter['rel'][0]} <;> simp_all" + (f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""))
        s0_cap = 10
    else:  # B0_Strong_FromScratch
        stage0.extend(base_structural_tactics(state, has_grind, has_omega)[:10])
        s0_cap = 10

    seen_t: Set[str] = set()
    s0_batch: List[str] = []
    for t in stage0:
        if t not in seen_t:
            seen_t.add(t)
            s0_batch.append(t)
    s0_batch = s0_batch[:s0_cap]
    py_ms = (time.perf_counter() - t_py0) * 1e3

    ok, win, used, dts, fails0 = check_tactic_batch(meta, extra_imports, row, s0_batch, prior_decls, max_workers=4)
    lean_ms = sum(dts)

    t_u0 = time.perf_counter()
    _update_tracker_from_outcomes(q_tracker, arm, win if ok else None, fails0)
    py_ms += (time.perf_counter() - t_u0) * 1e3
    if ok:
        return True, win, used, lean_ms, py_ms

    budget_left = MAX_CALLS - used
    if budget_left <= 0:
        return False, None, used, lean_ms, py_ms

    # --- STAGE 1: Backward Decomposition Probes (read exact Lean multi-branch `unsolved goals`!) ---
    t_py1 = time.perf_counter()
    step1_cands: List[str] = []
    if "↔" in goal or goal.startswith("Equivalence "):
        step1_cands.append("constructor")
    if hvs:
        step1_cands.append(f"induction {hvs[0]}")
    if dvs:
        if len(dvs) >= 2:
            step1_cands.append(f"induction {dvs[0]} generalizing {dvs[1]}")
        step1_cands.append(f"induction {dvs[0]}")
        step1_cands.append(f"cases {dvs[0]}")
    for p in (inter["iff"][:2] + inter["eq"][:1]):
        step1_cands.append(f"rw [{p}]")
    if hvs:
        step1_cands.append(f"cases {hvs[0]}")
    if "→" in goal or goal.startswith("∀"):
        step1_cands.append("intro _h_i")
    if def_heads:
        step1_cands.append(f"simp only [{def_heads[0]}]")
    step1_cands = [s for s in step1_cands if s not in seen_t][:min(5, budget_left)]
    for s in step1_cands:
        seen_t.add(s)
    py_ms += (time.perf_counter() - t_py1) * 1e3

    ok1, win1, u1, dts1, fails1 = check_tactic_batch(meta, extra_imports, row, step1_cands, prior_decls, max_workers=4)
    used += u1
    lean_ms += sum(dts1)
    if ok1:
        _update_tracker_from_outcomes(q_tracker, arm, win1, [])
        return True, win1, used, lean_ms, py_ms

    budget_left = MAX_CALLS - used
    if budget_left <= 0:
        return False, None, used, lean_ms, py_ms

    # --- STAGE 2: Per-Branch Forward-Backward Docking Intersection (`α(G_i) · β(G_i)`) + Base Anchor Fallback ---
    t_py2 = time.perf_counter()
    stage2: List[str] = []
    progressing_pivots: List[str] = []

    for s1, err_out, to1 in fails1:
        if to1 or "unsolved goals" not in err_out:
            continue
        parsed = parse_lean_goals(err_out)
        res_goals = parsed["goals"]
        if not res_goals or len(res_goals) > 6:
            continue
        progressing_pivots.extend(_extract_used_pivots(s1))

        mb_script = build_multibranch_script(
            s1, res_goals, ctors_by_head, forest, q_tracker, has_grind, has_omega,
            use_hard_carve=use_hard_carve, use_forward_sat=use_forward_sat,
            flat_top_lemmas=flat_top8 if arm == "M2" else (),
            upstream_idx=upstream_idx,
        )
        stage2.append(mb_script)

        if s1 == "intro _h_i" and len(res_goals) == 1:
            stage2.append("intro _h_i; induction _h_i <;> simp_all" + (f" [{', '.join(inter['simp'][:4])}]" if inter["simp"] else ""))

    # Also add remaining high-value Stage 0 pivot shots that didn't fit in cap=8 BEFORE base fallback
    for t in stage0:
        if t not in seen_t and t not in stage2:
            stage2.append(t)
    for bt in base_structural_tactics(state, has_grind, has_omega):
        if bt not in seen_t and bt not in stage2:
            stage2.append(bt)

    s2_batch: List[str] = []
    for t in stage2:
        if t not in seen_t and t not in s2_batch:
            seen_t.add(t)
            s2_batch.append(t)
    s2_batch = s2_batch[:budget_left]
    py_ms += (time.perf_counter() - t_py2) * 1e3

    ok2, win2, u2, dts2, fails2 = check_tactic_batch(meta, extra_imports, row, s2_batch, prior_decls, max_workers=4)
    used += u2
    lean_ms += sum(dts2)

    t_u2 = time.perf_counter()
    _update_tracker_from_outcomes(q_tracker, arm, win2 if ok2 else None, fails2, progressing_pivots)
    py_ms += (time.perf_counter() - t_u2) * 1e3

    return ok2, win2, used, lean_ms, py_ms
