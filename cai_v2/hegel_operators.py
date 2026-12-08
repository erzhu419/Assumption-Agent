#!/usr/bin/env python3
"""Four Adapted Hegel Bidirectional Structural-Revision Operators (100% Domain-Neutral).

Implements:
  1. `MinCutFailureBlanket`    : User's "Watergate Min-Cut" + Hegel Revision Blanket (B_edit / B_verify / B_boundary)
                                 with sound orientation/location/env-scoped failure certificates & selective invalidation.
  2. `CarrierWormholeEngine`   : Hegel HorizontalWormhole + `refine_wormhole_with_near_miss` using generic `#print`
                                 structure carrier discovery (100% domain-neutral!).
  3. `TypedMacroLibrary`       : Genuine Extract + ConceptLift restricted typed anti-unification (`M[σ_i] ≡_α F_i`)
                                 + `V_frozen ∪̇ V_editable` Rewire (Aufhebung 4-receipt) + Merge retirement.
  4. `RobustAmbiguityScheduler`: User's 3-scenario `[U_worst, U_mean, U_best]` robust uncertainty set
                                 + KL-regularized downside-robust energy + disagreement-triggered `LocalSplit` guards!
"""
from __future__ import annotations

import copy
import hashlib
import math
import re
import textwrap
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from cai_v2.lean_backend import extract_head_symbols, extract_primary_goal_head, parse_lean_goals
from cai_v2.upstream_dag import UpstreamDAGIndex, tokenize_lean_expr


# ---------------------------------------------------------------------------
# Shared Typed Context Features (100% Domain-Neutral, Derived From Lean State + Reflection)
# ---------------------------------------------------------------------------

def extract_context_predicates(state: dict, type_info: Dict[str, dict]) -> Dict[str, bool]:
    """Boolean AST/reflection predicates used for overlapping typed guards & LocalSplit."""
    g = state.get("goal", "")
    hyps = state.get("hyps", [])
    dvs = state.get("data_vars", [])
    hvs = state.get("hyp_vars", [])
    dtypes = state.get("data_types", {})

    has_carrier = False
    for vn in dvs:
        dt = dtypes.get(vn, "")
        ti = type_info.get(dt) or type_info.get(dt.split(".")[-1])
        if ti and ti.get("kind") == "structure" and ti.get("carrier_type"):
            has_carrier = True
            break

    has_ind_hyp = False
    for hv in hvs:
        for vn, vt in hyps:
            if vn == hv:
                h_head = vt.strip().split()[0].lstrip("(") if vt.strip() else ""
                ti = type_info.get(h_head) or type_info.get(h_head.split(".")[-1])
                if ti and ti.get("kind") == "inductive":
                    has_ind_hyp = True
                    break

    has_ho_hyp = any(("∀" in vt and "→" in vt) for vn, vt in hyps if vn in hvs)
    phead = state.get("primary_head", "Other")
    return {
        "is_iff": phead == "Iff" or ("↔" in g),
        "is_eq": phead == "Eq",
        "is_neg": phead == "Not" or g.startswith("¬"),
        "is_impl": phead in ("Impl", "Forall"),
        "has_hyp": bool(hvs),
        "has_d2": len(dvs) >= 2,
        "has_carrier_struct": has_carrier,
        "has_ind_hyp": has_ind_hyp,
        "has_ho_hyp": has_ho_hyp,
    }


def state_semantic_hash(state: dict) -> str:
    """Hash over ordered goal + local context types (semantic state identity for certificates)."""
    h = hashlib.sha256()
    for g in state.get("goals", [state]):
        h.update(g.get("goal", "").encode("utf-8"))
        h.update(b"|")
        for vn, vt in g.get("hyps", []):
            h.update(f"{vn}:{vt};".encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Operator 1: Min-Cut Scoped Failure Certificate Blanket (B_edit / B_verify / B_boundary)
# ---------------------------------------------------------------------------

@dataclass
class FailureCertificate:
    """Context-indexed failure certificate record (6 Pro Max §3.2)."""
    env_hash: str
    state_hash: str
    cert_kind: str        # "no_constructor" | "non_inductive_var" | "rw_missing_oriented" | "exact_observed"
    reason: str
    witness_key: Tuple[str, ...]
    interface_syms: Set[str] = field(default_factory=set)
    stale: bool = False


class MinCutFailureBlanket:
    """Revision Blanket for backward failure isolation:
      - B_edit     (`CertifiedInapplicable`) : Sound hard pruning bound to exact (env, state, orientation, location)
      - Observed   (`ObservedFailure`)       : Exact invocation memoization
      - B_verify   (`ResourceFailure`)       : Timeouts / non-diagnostic failures -> SOFT utility demotion ONLY!
      - B_boundary (Orthogonal Shield)       : Protects reverse rewrites `rw [← P]`, `cases` vs `induction`,
                                               and distinct tactic families from false negative propagation!
    """

    def __init__(self, env_hash: str, state: dict, type_info: Dict[str, dict]) -> None:
        self.env_hash = env_hash
        self.state_hash = state_semantic_hash(state)
        self.type_info = type_info
        self.certificates: List[FailureCertificate] = []
        self.no_constructor: bool = False
        self.non_inductive_vars: Set[str] = set()
        # Orientation & location scoped: (lemma_name_or_head, orientation "fwd"|"rev", location "goal"|hyp_var)
        self.missing_rw_oriented: Set[Tuple[str, str, str]] = set()
        self.exact_failed_tactics: Set[str] = set()
        # B_verify soft timeout demotion prefixes (NEVER hard-carved; preserves Reachability Theorem!)
        self.soft_demoted_prefixes: Set[str] = set()

        # Diagnostics
        self.certified_pruned_count: int = 0
        self.pruned_reasons: Counter = Counter()
        self.soft_demoted_events: int = 0
        self.pruned_log: List[dict] = []  # For shadow zero-false-deletion auditing!

    def _add_cert(self, kind: str, reason: str, witness: Tuple[str, ...], syms: Set[str]) -> None:
        self.certificates.append(FailureCertificate(
            env_hash=self.env_hash,
            state_hash=self.state_hash,
            cert_kind=kind,
            reason=reason,
            witness_key=witness,
            interface_syms=set(syms),
        ))

    def invalidate_on_env_change(self, new_env_hash: str, new_theorem_syms: Set[str]) -> int:
        """Cross-theorem Revision Blanket: mark ONLY interface-intersecting certificates stale!"""
        self.env_hash = new_env_hash
        invalidated = 0
        for c in self.certificates:
            if not c.stale and (not c.interface_syms or (c.interface_syms & new_theorem_syms)):
                c.stale = True
                invalidated += 1
        return invalidated

    @staticmethod
    def _parse_rw_step(tactic: str, single_step_only: bool = False) -> Optional[Tuple[str, str, str]]:
        """Parse leading `rw [← P]` or `rw [P] at h` into (lemma_name, orientation, location).

        - Uses sentinel `"__GOAL__"` for target location (NEVER collides with a hypothesis named `goal`!).
        - When `single_step_only=True` (during `ingest_failure`), rejects composite `;`/`<;>`/`\n` scripts
          so a failure in a later step can NEVER mis-certify the leading `rw` as inapplicable!
        - Strictly rejects multi-lemma `rw [a, b]`, multi-location `at h1 h2`, `at *`, `at h ⊢`.
        """
        s = tactic.strip()
        if single_step_only and re.search(r"(?:<;>|;|\n)", s):
            return None
        lead = re.split(r"\s*(?:<;>|;|\n)\s*", s, maxsplit=1)[0].strip()
        m = re.fullmatch(
            r"rw\s+\[\s*(←\s*)?([A-Za-z_][A-Za-z0-9_.']*)\s*\](?:\s+at\s+([A-Za-z_][A-Za-z0-9_']*))?",
            lead,
        )
        if not m:
            return None
        ori = "rev" if m.group(1) else "fwd"
        lemma = m.group(2)
        loc = f"HYP:{m.group(3)}" if m.group(3) else "__GOAL__"
        return lemma, ori, loc

    def ingest_failure(
        self,
        tactic: str,
        err_out: str,
        timed_out: bool,
        state: dict,
        lemma_sides: Optional[Dict[str, Tuple[Set[str], Set[str]]]] = None,
    ) -> str:
        """Classify failure into `CertifiedInapplicable` | `ObservedFailure` | `ResourceFailure`."""
        s = tactic.strip()
        if timed_out:
            # Rule (6 Pro Max §2.4): Timeout supplies NO hard failure certificate -> B_verify soft demotion ONLY!
            self.soft_demoted_events += 1
            lead_toks = s.splitlines()[0].strip().split()
            if len(lead_toks) >= 2 and lead_toks[0] in ("induction", "cases") and "<;>" in s:
                self.soft_demoted_prefixes.add(f"{lead_toks[0]} {lead_toks[1]} <;>")
            elif s.startswith("grind ["):
                self.soft_demoted_prefixes.add("grind [")
            elif s.startswith("simp_all ["):
                self.soft_demoted_prefixes.add("simp_all [")
            return "ResourceFailure"

        self.exact_failed_tactics.add(s)
        if not err_out:
            return "ObservedFailure"
        low = err_out.lower()

        # 1. Sound Constructor Inapplicability:
        #    ONLY accept a verified single-step `constructor` (no `;`, `<;>`, or newline continuations)
        #    so a later `constructor` failure in a compound script can NEVER certify the first step!
        if s == "constructor" and ("tactic `constructor` failed" in low or "no applicable constructor" in low):
            self.no_constructor = True
            self._add_cert("no_constructor", "constructor_inapplicable", (state.get("primary_head", ""),),
                           set(state.get("head_syms", [])))
            return "CertifiedInapplicable"

        # 2. Sound Non-Inductive Variable Check (ONLY for `cases v` / `induction v` WITHOUT `generalizing`,
        #    AND double-checked against Lean's explicit `not an inductive` / `failed` message!)
        m_cas = re.match(r"^(cases|induction)\s+([A-Za-z_][A-Za-z0-9_']*)\s*$", s)
        if m_cas and ("not an inductive" in low or "expected inductive" in low):
            var = m_cas.group(2)
            self.non_inductive_vars.add(var)
            self._add_cert("non_inductive_var", "not_inductive_type", (var,), {var})
            return "CertifiedInapplicable"

        # 3. Sound Orientation- & Location-Scoped Rewrite Pattern Absence:
        #    - ONLY records exact `(lemma, orientation, location)` from PURE single-step `rw [...]`!
        #    - ZERO orientation-free head-token heuristics and ZERO composite-step mis-attribution!
        #    - B_boundary SHIELD: NEVER certifies `rw [← P]` or `rw [P] at h` when forward goal `rw [P]` failed!
        if "did not find an occurrence of the pattern" in low:
            rw_info = self._parse_rw_step(s, single_step_only=True)
            if rw_info is not None:
                lemma, ori, loc = rw_info
                self.missing_rw_oriented.add((lemma, ori, loc))
                self._add_cert("rw_missing_oriented", "rw_pattern_absent", (lemma, ori, loc), {lemma})
                return "CertifiedInapplicable"

        # Note: `simp_all made no progress`, `grind` failure, `induction x generalizing y` failure
        # are NOT universal certificates -> stay ObservedFailure / B_verify soft!
        return "ObservedFailure"

    def check_fail_certificate(
        self,
        tactic: str,
        lemma_sides: Optional[Dict[str, Tuple[Set[str], Set[str]]]] = None,
    ) -> Optional[str]:
        """`CheckFail(z, p, π) ∈ {accept (reason str), reject (None)}` with sound composition rules!

        Composition rules (6 Pro Max §2.4):
          - Sequence `p; q` or `p <;> q`: rejected ONLY if leading step `p` is certified inapplicable.
          - Alternative `first | p | q`: rejected ONLY if EVERY branch in the `first` is certified inapplicable!
        """
        s = tactic.strip()
        if s in self.exact_failed_tactics:
            return "exact_observed"

        # Composition rule for `first | a | b | ...` (MUST cover ALL branches!)
        if s.startswith("first |"):
            branches = [b.strip().strip("()") for b in s[len("first |"):].split(" | ")]
            if branches and all(self._check_atomic_or_seq(b, lemma_sides) is not None for b in branches):
                return "first_all_branches_certified"
            return None

        return self._check_atomic_or_seq(s, lemma_sides)

    def _check_atomic_or_seq(
        self,
        tactic: str,
        lemma_sides: Optional[Dict[str, Tuple[Set[str], Set[str]]]] = None,
    ) -> Optional[str]:
        s = tactic.strip()
        # Extract the COMPLETE leading tactic across indented continuation lines (e.g. `rw [h]\n  at goal`)
        # before the next top-level tactic line, bullet `·`, `;`, or `<;>`!
        raw_lines = [ln for ln in s.splitlines() if ln.strip()]
        if not raw_lines:
            return None
        base_indent = len(raw_lines[0]) - len(raw_lines[0].lstrip(" "))
        lead_parts = [raw_lines[0].strip()]
        for ln in raw_lines[1:]:
            ind = len(ln) - len(ln.lstrip(" "))
            st_ln = ln.strip()
            if ind > base_indent and not st_ln.startswith(("·", "|", "case ")):
                lead_parts.append(st_ln)
            else:
                break
        lead_joined = " ".join(lead_parts)
        lead = re.split(r"\s*(?:<;>|;)\s*", lead_joined, maxsplit=1)[0].strip()

        # 1. `constructor` applicability (sequence `constructor; ...` or `constructor <;> ...` fails if `constructor` fails!)
        if self.no_constructor and lead == "constructor":
            return "no_constructor"

        # 2. Non-inductive variable certificate (ONLY without custom `using <elim>` anywhere in tactic!)
        m_ind = re.match(r"^(?:cases|induction)\s+([A-Za-z_][A-Za-z0-9_']*)", lead)
        if m_ind and m_ind.group(1) in self.non_inductive_vars and not re.search(r"\busing\b", s):
            return "non_inductive_var"

        # 3. Exact Orientation- & Location-scoped rewrite certificate (strict B_boundary shield!)
        # Decline target-only multiline `rw` certificates if ANY subsequent non-bullet line (ignoring
        # comments) starts with `at `, since Lean's syntax parser attaches `at goal` even at same indent
        # or across intervening comments (`Codex P1-2`!).
        rw_info = self._parse_rw_step(lead, single_step_only=True)
        if rw_info is not None:
            lemma, ori, loc = rw_info
            if loc == "__GOAL__" and len(raw_lines) > 1:
                from cai_v2.lean_backend import strip_lean_comments
                tail_clean = strip_lean_comments("\n".join(raw_lines[1:]))
                for tln in tail_clean.splitlines():
                    ts = tln.strip()
                    if not ts:
                        continue
                    if ts.startswith(("·", "|", "case ")):
                        break
                    if re.match(r"^at\b", ts):
                        return None
                    break
            if (lemma, ori, loc) in self.missing_rw_oriented:
                return "rw_missing_oriented"
        return None

    def carve_frontier(
        self,
        frontier: List[dict],
        lemma_sides: Optional[Dict[str, Tuple[Set[str], Set[str]]]] = None,
    ) -> List[dict]:
        """Remove ONLY certified-inapplicable untried candidates (B_edit), and softly demote timed-out
        sibling families (B_verify) without EVER deleting them!
        """
        kept: List[dict] = []
        for item in frontier:
            reason = self.check_fail_certificate(item["tactic"], lemma_sides=lemma_sides)
            if reason is not None:
                self.certified_pruned_count += 1
                self.pruned_reasons[reason] += 1
                self.pruned_log.append({
                    "tactic": item["tactic"],
                    "reason": reason,
                    "source_kind": item.get("source_kind", ""),
                })
            else:
                if self.soft_demoted_prefixes and not item.get("_soft_demoted"):
                    ts = item["tactic"].strip()
                    if any(ts.startswith(pref) for pref in self.soft_demoted_prefixes):
                        item["score"] -= 2.5
                        item["_soft_demoted"] = True
                kept.append(item)
        return kept

    @staticmethod
    def compute_min_cut_editable_branches(residual_goals: Sequence[dict]) -> List[Tuple[int, dict, int]]:
        """Watergate Min-Cut Analyzer: rank residual branches by minimum interface coupling width.

        Returns list of `(branch_idx, branch_goal_dict, coupling_width)` sorted narrowest-cut-first so
        `V_editable` targets the cleanest decoupled failure boundary first while keeping closed branches in `V_frozen`.
        """
        scored: List[Tuple[int, dict, int]] = []
        for idx, g in enumerate(residual_goals):
            g_str = g.get("goal", "")
            # Interface thickness = shared metavariables (`?m.`) + coupled hypotheses + AST width
            mvars = len(re.findall(r"\?[A-Za-z0-9_.]+", g_str))
            coupling = 3 * mvars + len(g.get("hyp_vars", [])) + len(g.get("data_vars", []))
            scored.append((idx, g, coupling))
        scored.sort(key=lambda x: x[2])
        return scored


# ---------------------------------------------------------------------------
# Operator 2: Domain-Neutral Cross-Type Carrier Wormhole + Near-Miss Refinement
# ---------------------------------------------------------------------------

@dataclass
class CarrierWormhole:
    """Learned verified morphism edge connecting outer structure `T` to carrier `U`."""
    outer_type: str
    carrier_type: str
    carrier_proj: Optional[str]
    goal_bridges: List[str] = field(default_factory=list)
    hyp_bridges: List[str] = field(default_factory=list)
    verified_wins: int = 0
    near_miss_refinements: int = 0


class CarrierWormholeEngine:
    """100% Domain-Neutral Cross-Type Carrier Wormholes (zero hardcoded bridge lemmas!).

    Discovers structure -> carrier relations purely from Lean `#print` reflection (`type_info`),
    retrieves bridges structurally from `UpstreamDAGIndex.retrieve_bridges`, and refines hyp-side
    bridges automatically upon Near-Miss residual goals!
    """

    def __init__(self, type_info: Dict[str, dict], upstream_idx: Optional[UpstreamDAGIndex]) -> None:
        self.type_info = type_info
        self.upstream_idx = upstream_idx
        self.wormholes: Dict[Tuple[str, str], CarrierWormhole] = {}
        self.total_wormhole_wins: int = 0
        self.total_near_miss_refinements: int = 0

    def snapshot_mutable_state(self) -> Tuple[Dict[Tuple[str, str], CarrierWormhole], int, int]:
        """Lightweight O(wormholes) snapshot that NEVER copies immutable `upstream_idx`/`type_info` (Codex P1-2!)."""
        return (copy.deepcopy(self.wormholes), self.total_wormhole_wins, self.total_near_miss_refinements)

    def restore_mutable_state(self, snap: Tuple[Dict[Tuple[str, str], CarrierWormhole], int, int]) -> None:
        whs, tot_w, tot_nm = snap
        self.wormholes = whs
        self.total_wormhole_wins = tot_w
        self.total_near_miss_refinements = tot_nm

    def discover_carrier_for_var(self, var_name: str, state: dict) -> Optional[Tuple[str, str, Optional[str]]]:
        """Return (outer_type, carrier_type, carrier_proj) from `#print` reflection if var is a wrapper structure."""
        dt = state.get("data_types", {}).get(var_name, "")
        if not dt:
            return None
        ti = self.type_info.get(dt) or self.type_info.get(dt.split(".")[-1])
        if not ti or ti.get("kind") != "structure":
            return None
        ct = ti.get("carrier_type")
        if not ct or ct == ti.get("short_name"):
            return None
        return ti["short_name"], ct, ti.get("carrier_proj")

    def retrieve_carrier_premises(self, state: dict, include_learned_hyp_bridges: bool = True) -> dict:
        """Shared deterministic retrieval for BOTH `CTMR` and `Flat_BridgeAssist` (`Codex P0-6`!).

        Guarantees 100% matched query construction, bridge-token translation, carrier-namespace retrieval,
        hypothesis-bridge retrieval, and selection caps before rendering carrier-unpacking vs ordinary tactics!
        """
        if self.upstream_idx is None:
            return {"binary": None, "per_var": [], "hyp_vars": list(state.get("hyp_vars", []))}
        dvs = state.get("data_vars", [])
        hvs = list(state.get("hyp_vars", []))
        carrier_vars: List[Tuple[str, str, str, Optional[str]]] = []
        for dv in dvs:
            c_info = self.discover_carrier_for_var(dv, state)
            if c_info is not None:
                carrier_vars.append((dv, c_info[0], c_info[1], c_info[2]))

        raw_consts = [
            rc for rc in state.get("raw_constants", [])
            if len(rc) >= 3 and not rc.startswith("u_")
        ]
        raw_ctx_str = " ".join(raw_consts)
        base_query = state.get("goal", "") + " " + " ".join(vt for _, vt in state.get("hyps", [])) + " " + raw_ctx_str

        binary_info = None
        if len(carrier_vars) >= 2:
            v0, o0, c0, _ = carrier_vars[0]
            v1, o1, c1, _ = carrier_vars[1]
            bin_bridges = self.upstream_idx.retrieve_bridges(o0, c0, base_query, k=3)
            binary_info = {
                "v0": v0, "o0": o0, "c0": c0,
                "v1": v1, "o1": o1, "c1": c1,
                "bridge_names": [b["name"] for b in bin_bridges[:3]],
            }

        per_var: List[dict] = []
        for dv, outer_t, carrier_t, carrier_proj in carrier_vars[:2]:
            key = (outer_t, carrier_t)
            wh = self.wormholes.get(key) if include_learned_hyp_bridges else None
            bridges = self.upstream_idx.retrieve_bridges(outer_t, carrier_t, base_query, k=6)
            q_toks = tokenize_lean_expr(base_query)
            outer_low = outer_t.lower()
            carrier_low = carrier_t.lower()
            proj_low = carrier_proj.split(".")[-1].lower() if carrier_proj else ""
            translated_extra: List[str] = []
            for b in bridges[:3]:
                if b["lhs_tokens"] & q_toks:
                    for rt in b["rhs_tokens"]:
                        rl = rt.lower()
                        if len(rt) >= 3 and rl not in (outer_low, carrier_low, proj_low) and outer_low not in rl and not rt.startswith("OP:") and rt not in translated_extra:
                            translated_extra.append(rt)
                elif b["rhs_tokens"] & q_toks:
                    for lt in b["lhs_tokens"]:
                        ll = lt.lower()
                        if len(lt) >= 3 and ll not in (outer_low, carrier_low, proj_low) and outer_low not in ll and not lt.startswith("OP:") and lt not in translated_extra:
                            translated_extra.append(lt)

            clean_raw = [rc for rc in raw_consts if outer_low not in rc.lower()]
            carrier_query = (
                state.get("goal", "")
                + " " + " ".join(vt for _, vt in state.get("hyps", []))
                + " " + " ".join(clean_raw)
                + (" " + " ".join(translated_extra[:6]) if translated_extra else "")
            )
            carrier_thms = self.upstream_idx.retrieve(
                carrier_query, k=6, strict_ns=carrier_t, exclude_substrings=(outer_low,),
            )
            hyp_ctx = " ".join(vt for vn, vt in state.get("hyps", []) if vn in hvs)
            hyp_bridges_q = self.upstream_idx.retrieve_bridges(outer_t, carrier_t, hyp_ctx, k=3) if hyp_ctx else []
            learned_h_bridges = list(wh.hyp_bridges[:3]) if wh is not None else []
            all_h_bridges = list(dict.fromkeys(
                learned_h_bridges + [b["name"] for b in hyp_bridges_q[:2]] + [b["name"] for b in bridges[:3]]
            ))
            per_var.append({
                "dv": dv, "outer_t": outer_t, "carrier_t": carrier_t, "carrier_proj": carrier_proj,
                "key": key, "bridges": bridges, "carrier_query": carrier_query,
                "carrier_thms": carrier_thms, "all_h_bridges": all_h_bridges,
            })

        return {"binary": binary_info, "per_var": per_var, "hyp_vars": hvs}

    @staticmethod
    def _build_shared_carrier_alternatives(
        pv: dict,
        hvs: Sequence[str],
        has_grind: bool = True,
        max_alts: int = 12,
    ) -> List[str]:
        """Build & cap the EXACT SAME ordered premise-bearing alternatives ONCE for BOTH `CTMR` and
        `Flat_BridgeAssist` (`Codex P0-6`) so the two arms search identical premise sets and cap slots!
        """
        carrier_thms = pv["carrier_thms"]
        all_h_bridges = pv["all_h_bridges"]
        alts: List[str] = []
        # 1) Direct carrier theorem premises (with Iff.mp/mpr & learned/discovered hyp bridges)
        for ct in carrier_thms[:5]:
            cnm = ct["name"]
            if hvs:
                alts.append(f"(simpa using {cnm} {hvs[0]})")
                if ct["kind"] == "iff":
                    alts.append(f"(simpa using {cnm}.mp {hvs[0]})")
                    alts.append(f"(simpa using {cnm}.mpr {hvs[0]})")
                if all_h_bridges:
                    alts.append(f"(simp only [{all_h_bridges[0]}] at {hvs[0]}; simpa using {cnm} {hvs[0]})")
            alts.append(f"(simpa using {cnm})")
        # 2) Combined bridge + top carrier theorem simplification (and grind when permitted)
        if all_h_bridges:
            b_str = ", ".join(all_h_bridges[:3])
            if carrier_thms:
                alts.append(f"(simp_all [{b_str}, {carrier_thms[0]['name']}])")
            alts.append(f"(simp_all [{b_str}])")
            if has_grind:
                alts.append(f"(grind [{b_str}])")
        # Cap AFTER deduplication ONCE before either renderer wraps with `cases dv` or leaves unwrapped!
        return list(dict.fromkeys(alts))[:max_alts]

    def propose_wormhole_tactics(self, state: dict, has_grind: bool = True) -> List[dict]:
        """Generate candidate carrier-unpacking wormhole tactics using shared premises & shared cap."""
        bundle = self.retrieve_carrier_premises(state, include_learned_hyp_bridges=True)
        hvs = bundle["hyp_vars"]
        out: List[dict] = []
        seen: Set[str] = set()

        bi = bundle["binary"]
        if bi is not None:
            b_names = bi["bridge_names"]
            mb_alts = ["simp_all"]
            if has_grind:
                mb_alts.append("grind")
            if b_names:
                mb_alts.insert(0, f"(simp_all [{', '.join(b_names)}])")
                if has_grind:
                    mb_alts.insert(1, f"(grind [{', '.join(b_names)}])")
            tac_bin = f"cases {bi['v0']}; cases {bi['v1']}; first | " + " | ".join(mb_alts)
            if tac_bin not in seen:
                seen.add(tac_bin)
                out.append({
                    "tactic": tac_bin,
                    "source_kind": "wormhole",
                    "macro_id": f"WH_BIN:{bi['o0']}->{bi['c0']}",
                    "wormhole_key": (bi["o0"], bi["c0"]),
                    "is_probe": False,
                })

        for pv in bundle["per_var"]:
            shared_alts = self._build_shared_carrier_alternatives(pv, hvs, has_grind=has_grind, max_alts=12)
            if shared_alts:
                tac = f"cases {pv['dv']}\nfirst | " + " | ".join(shared_alts)
                if tac not in seen:
                    seen.add(tac)
                    out.append({
                        "tactic": tac,
                        "source_kind": "wormhole",
                        "macro_id": f"WH:{pv['outer_t']}->{pv['carrier_t']}",
                        "wormhole_key": pv["key"],
                        "is_probe": False,
                    })
        return out

    def propose_bridge_assist_tactics(self, state: dict, has_grind: bool = True) -> List[dict]:
        """Exact premise-matched control (`6 Pro Max` §4.4 / `Codex P0-6`): shares IDENTICAL retrieval,
        learned hyp-bridges, ordered premise alternatives, AND 12-alternative cap with `CTMR`,
        omitting ONLY the `cases dv` carrier-unpacking transport prefix!
        """
        bundle = self.retrieve_carrier_premises(state, include_learned_hyp_bridges=True)
        hvs = bundle["hyp_vars"]
        out: List[dict] = []
        seen: Set[str] = set()

        bi = bundle["binary"]
        if bi is not None and bi["bridge_names"]:
            bs_bin = ", ".join(bi["bridge_names"])
            mb_alts = [f"(simp_all [{bs_bin}])"]
            if has_grind:
                mb_alts.append(f"(grind [{bs_bin}])")
            tac_bin = "first | " + " | ".join(mb_alts)
            if tac_bin not in seen:
                seen.add(tac_bin)
                out.append({
                    "tactic": tac_bin,
                    "source_kind": "bridge_assist",
                    "macro_id": f"BA_BIN:{bi['o0']}->{bi['c0']}",
                    "wormhole_key": (bi["o0"], bi["c0"]),
                    "is_probe": False,
                })

        for pv in bundle["per_var"]:
            shared_alts = self._build_shared_carrier_alternatives(pv, hvs, has_grind=has_grind, max_alts=12)
            if shared_alts:
                tac = "first | " + " | ".join(shared_alts)
                if tac not in seen:
                    seen.add(tac)
                    out.append({
                        "tactic": tac,
                        "source_kind": "bridge_assist",
                        "macro_id": f"BA:{pv['outer_t']}->{pv['carrier_t']}",
                        "wormhole_key": pv["key"],
                        "is_probe": False,
                    })
        return out

    def refine_wormhole_with_near_miss(
        self,
        outer_var: str,
        state: dict,
        residual_goals: Sequence[dict],
        *,
        unpack: bool = True,
    ) -> List[dict]:
        """Hegel `refine_wormhole_with_near_miss`: when `cases outer_var` reduces the goal toward `carrier_type`
        but an untouched hypothesis still wraps `outer_type`, dynamically discover & inject the hyp-side bridge!
        """
        if self.upstream_idx is None or not residual_goals:
            return []
        c_info = self.discover_carrier_for_var(outer_var, state)
        if c_info is None:
            return []
        outer_t, carrier_t, carrier_proj = c_info
        g0 = residual_goals[0]
        g0_text = g0.get("goal", "")
        hvs = g0.get("hyp_vars", [])

        # Detect Near-Miss: residual goal or hypothesis still mentions outer_type constructor / projection
        outer_ti = self.type_info.get(outer_t) or {}
        outer_ctors = [c["name"].split(".")[-1] for c in outer_ti.get("constructors", [])]
        outer_markers = {outer_t, outer_t.lower()} | set(outer_ctors)
        if carrier_proj:
            outer_markers.add(carrier_proj.split(".")[-1])

        mismatched_hyps: List[Tuple[str, str]] = []
        for vn, vt in g0.get("hyps", []):
            if vn in hvs and any(mk in vt for mk in outer_markers):
                mismatched_hyps.append((vn, vt))

        # Retrieve targeted bridges specifically for the residual goal + mismatched hyp!
        outer_low = outer_t.lower()
        carrier_low = carrier_t.lower()
        proj_low = carrier_proj.split(".")[-1].lower() if carrier_proj else ""
        raw_consts = [rc for rc in state.get("raw_constants", []) if len(rc) >= 3 and not rc.startswith("u_")]
        ctx = g0_text + " " + " ".join(vt for _, vt in mismatched_hyps) + " " + " ".join(raw_consts)
        bridges = self.upstream_idx.retrieve_bridges(outer_t, carrier_t, ctx, k=5)
        q_toks = tokenize_lean_expr(ctx)
        trans_toks: List[str] = []
        for b in bridges[:3]:
            if b["lhs_tokens"] & q_toks:
                for rt in b["rhs_tokens"]:
                    rl = rt.lower()
                    if len(rt) >= 3 and rl not in (outer_low, carrier_low, proj_low) and outer_low not in rl and not rt.startswith("OP:") and rt not in trans_toks:
                        trans_toks.append(rt)
        clean_raw = [rc for rc in raw_consts if outer_low not in rc.lower()]
        carrier_q = g0_text + " " + " ".join(vt for _, vt in mismatched_hyps) + " " + " ".join(clean_raw) + " " + " ".join(trans_toks[:6])
        carrier_thms = self.upstream_idx.retrieve(
            carrier_q, k=5, strict_ns=carrier_t, exclude_substrings=(outer_low,),
        )
        if not bridges and not carrier_thms:
            return []

        alts: List[str] = []
        for b in bridges[:3]:
            bnm = b["name"]
            for hvn, _ in mismatched_hyps[:2]:
                for ct in carrier_thms[:3]:
                    alts.append(f"(simp only [{bnm}] at {hvn}; simpa using {ct['name']} {hvn})")
                    if ct["kind"] == "iff":
                        alts.append(f"(simp only [{bnm}] at {hvn}; simpa using {ct['name']}.mp {hvn})")
                alts.append(f"(simp only [{bnm}] at {hvn}; simp_all)")
            if carrier_thms:
                alts.append(f"(simp_all [{bnm}, {carrier_thms[0]['name']}])")
            alts.append(f"(simp_all [{bnm}])")
        for ct in carrier_thms[:3]:
            if hvs:
                alts.append(f"(simpa using {ct['name']} {hvs[0]})")
                if ct["kind"] == "iff":
                    alts.append(f"(simpa using {ct['name']}.mp {hvs[0]})")
            alts.append(f"(simpa using {ct['name']})")

        dedup_alts = list(dict.fromkeys(alts))[:10]
        if not dedup_alts:
            return []
        if unpack:
            tac = f"cases {outer_var}\nfirst | " + " | ".join(dedup_alts)
            src_kind = "wormhole_nearmiss"
            mid = f"WH:{outer_t}->{carrier_t}"
        else:
            tac = "first | " + " | ".join(dedup_alts)
            src_kind = "bridge_assist_nearmiss"
            mid = f"BA:{outer_t}->{carrier_t}"
        return [{
            "tactic": tac,
            "source_kind": src_kind,
            "macro_id": mid,
            "wormhole_key": (outer_t, carrier_t),
            "candidate_bridges": [b["name"] for b in bridges[:3]],
            "is_probe": False,
        }]

    def record_wormhole_win(self, item: dict, win_tactic: str) -> None:
        key = item.get("wormhole_key")
        if not key:
            return
        outer_t, carrier_t = key
        if key not in self.wormholes:
            ti = self.type_info.get(outer_t) or {}
            self.wormholes[key] = CarrierWormhole(outer_t, carrier_t, ti.get("carrier_proj"))
        wh = self.wormholes[key]
        wh.verified_wins += 1
        self.total_wormhole_wins += 1
        if item.get("source_kind") == "wormhole_nearmiss":
            wh.near_miss_refinements += 1
            self.total_near_miss_refinements += 1
        # Extract any bridge lemma names actually present in `simp only [...]`
        for bnm in re.findall(r"simp only \[([^\]]+)\]", win_tactic):
            for part in bnm.split(","):
                p = part.strip()
                if p and p not in wh.hyp_bridges:
                    wh.hyp_bridges.insert(0, p)
                    wh.hyp_bridges = wh.hyp_bridges[:6]


# ---------------------------------------------------------------------------
# Operator 3: Genuine Typed Proof-Macro Library (Extract + ConceptLift + V_frozen/Rewire + Merge)
# ---------------------------------------------------------------------------

@dataclass
class SynthesizedMacro:
    """Actual executable parameterized proof-tree AST extracted from verified winning proofs!"""
    macro_id: str
    ast_template: str                 # Concrete executable Lean template with typed slots (`$D0`, `$H0`, `$P_SIMP`, ...)
    required_slots: Tuple[str, ...]
    source_theorems: List[str]
    created_at_step: int
    guard_preds: Dict[str, bool] = field(default_factory=dict)
    parent_id: Optional[str] = None
    aufhebung_receipt: Optional[dict] = None
    extraction_kind: str = "exact_anti_unify"  # "exact_anti_unify" | "bounded_skeleton"
    reconstruction_witness: Dict[str, str] = field(default_factory=dict)
    retired: bool = False
    reuses_ok: int = 0
    reuses_fail: int = 0


class TypedMacroLibrary:
    """Genuine AST-based typed macro extraction, anti-unification, instantiation, and V_frozen/Rewire!

    NO hardcoded macro bucket tables! Every macro body is extracted from verified winning Lean proofs,
    verified against its source proof (`M[σ_i] ≡_α F_i`), instantiated onto new typed states, and
    accounted with strict separation of distinct winning theorems vs invocations vs Aufhebung rewires.
    """

    TRIVIAL_PRIMITIVES = frozenset({"rfl", "simp", "simp_all", "grind", "omega", "simp +contextual", "assumption"})

    def __init__(self) -> None:
        self.macros: Dict[str, SynthesizedMacro] = {}
        self._by_template: Dict[str, str] = {}
        self._seq: int = 0
        # Strict non-double-counted disjoint telemetry (closes R1-6 completely!)
        self.direct_macro_win_theorems: Set[str] = set()
        self.rewire_win_theorems: Set[str] = set()
        self.distinct_macro_win_theorems: Set[str] = set()  # Exact union: direct | rewire
        self.synthesized_body_reuses: int = 0               # Direct `synthesized_macro` wins ONLY
        self.rewired_aufhebung_wins: int = 0                # `rewire_aufhebung` wins ONLY (incl. fresh rewires!)
        self.retired_count: int = 0

    def extract_and_lift(
        self,
        thm_name: str,
        step_idx: int,
        win_tactic: str,
        state: dict,
        type_info: Dict[str, dict],
        proved_names: Set[str],
        parent_id: Optional[str] = None,
        aufhebung_receipt: Optional[dict] = None,
    ) -> Optional[SynthesizedMacro]:
        """Extract & anti-unify a verified multi-step / premise-parameterized proof into an executable AST macro.

        Verifies substitution witness `M[σ] == win_tactic` (alpha-equivalent reconstruction check!) and
        rejects vacuous 1-hole or single-primitive proofs.
        """
        raw = win_tactic.strip()
        if raw in self.TRIVIAL_PRIMITIVES:
            return None

        # Multi-branch / probe-child / wormhole / `<;> (first | ...)` AST abstraction:
        # Preserve EXACT verbatim lines, blank lines, and trailing spaces (`Codex P0-8` + `P1-6`!)
        # so nested branch trees AND multiline string literals can NEVER be altered in a witness!
        raw_dedented = textwrap.dedent(win_tactic).strip("\n")
        raw_lines = raw_dedented.splitlines()
        is_first_blob = ("first |" in raw_dedented) and (raw_dedented.count(" | ") >= 2)
        if is_first_blob and (len(raw_lines) >= 2 or "<;>" in raw_dedented):
            if len(raw_lines) >= 2:
                prefix = raw_lines[0]
                body_rest = "\n".join(raw_lines[1:])
            else:
                prefix, body_rest = raw_dedented.split("<;>", 1)
                prefix = prefix.rstrip()
                body_rest = body_rest.lstrip()
            dvs = state.get("data_vars", [])
            hvs = state.get("hyp_vars", [])
            dtypes = state.get("data_types", {})
            p_tmpl = prefix
            p_slots: List[str] = []

            # Typed carrier-variable slot `$D_CARRIER` for `cases <carrier_var>` wormhole macros!
            is_carrier_closer = ("simpa using " in body_rest) and prefix.startswith("cases ")
            carrier_matched = False
            if is_carrier_closer:
                for dv in dvs:
                    dt = dtypes.get(dv, "")
                    ti_d = type_info.get(dt) or type_info.get(dt.split(".")[-1])
                    if ti_d and ti_d.get("kind") == "structure" and ti_d.get("carrier_type"):
                        if re.search(rf"\b{re.escape(dv)}\b", p_tmpl):
                            p_tmpl = re.sub(rf"\b{re.escape(dv)}\b", "$D_CARRIER", p_tmpl)
                            p_slots.append("$D_CARRIER")
                            carrier_matched = True
                            break
            if not carrier_matched:
                if dvs and re.search(rf"\b{re.escape(dvs[0])}\b", p_tmpl):
                    p_tmpl = re.sub(rf"\b{re.escape(dvs[0])}\b", "$D0", p_tmpl)
                    p_slots.append("$D0")
                if len(dvs) >= 2 and re.search(rf"\b{re.escape(dvs[1])}\b", p_tmpl):
                    p_tmpl = re.sub(rf"\b{re.escape(dvs[1])}\b", "$D1", p_tmpl)
                    p_slots.append("$D1")
            if hvs and re.search(rf"\b{re.escape(hvs[0])}\b", p_tmpl):
                p_tmpl = re.sub(rf"\b{re.escape(hvs[0])}\b", "$H0", p_tmpl)
                p_slots.append("$H0")

            # Abstract the branch-closing strategy cleanly (ZERO hardcoded concrete upstream lemma names!)
            # ALWAYS build & verify an EXACT indentation-preserving reconstruction witness `M[σ] == raw_layout`!
            mb_subst: Dict[str, str] = {}
            if carrier_matched:
                for dv in dvs:
                    dt = dtypes.get(dv, "")
                    ti_d = type_info.get(dt) or type_info.get(dt.split(".")[-1])
                    if ti_d and ti_d.get("kind") == "structure" and ti_d.get("carrier_type") and re.search(rf"\b{re.escape(dv)}\b", prefix):
                        mb_subst["$D_CARRIER"] = dv
                        break
            else:
                if "$D0" in p_slots and dvs:
                    mb_subst["$D0"] = dvs[0]
                if "$D1" in p_slots and len(dvs) >= 2:
                    mb_subst["$D1"] = dvs[1]
            if "$H0" in p_slots and hvs:
                mb_subst["$H0"] = hvs[0]

            if is_carrier_closer and len(raw_lines) >= 2:
                # Preserve exact relative indentation on every line of carrier closer!
                tmpl_mb = f"{p_tmpl}\n$BRANCH_CARRIER_CLOSER"
                p_slots.append("$BRANCH_CARRIER_CLOSER")
                mb_subst["$BRANCH_CARRIER_CLOSER"] = body_rest
            elif "have _f :=" in body_rest and "<;>" in raw_dedented and len(raw_lines) == 1:
                tmpl_mb = f"{p_tmpl} <;> $BRANCH_SAT_CLOSER"
                p_slots.append("$BRANCH_SAT_CLOSER")
                mb_subst["$BRANCH_SAT_CLOSER"] = body_rest
            elif ("exact " in body_rest or "apply " in body_rest) and prefix.startswith(("induction ", "cases ", "constructor")) and "<;>" in raw_dedented and len(raw_lines) == 1:
                tmpl_mb = f"{p_tmpl} <;> $BRANCH_CTOR_CLOSER"
                p_slots.append("$BRANCH_CTOR_CLOSER")
                mb_subst["$BRANCH_CTOR_CLOSER"] = body_rest
            elif (
                "induction " in body_rest
                and "generalizing" in prefix
                and len(dvs) >= 2
                and len(raw_lines) == 5
                and raw_lines[1] == "· simp_all"
                and raw_lines[2] == f"· induction {dvs[1]}"
                and raw_lines[3] == "  · simp_all"
                and raw_lines[4].startswith("  · ")
            ):
                tmpl_mb = f"{p_tmpl}\n· simp_all\n· induction $D1\n  · simp_all\n  · $BRANCH_SPLIT_CLOSER"
                for sl in ("$D1", "$BRANCH_SPLIT_CLOSER"):
                    if sl not in p_slots:
                        p_slots.append(sl)
                mb_subst["$D1"] = dvs[1]
                mb_subst["$BRANCH_SPLIT_CLOSER"] = raw_lines[4][4:]
            else:
                return None

            if not p_slots:
                return None
            # Verify EXACT verbatim reconstruction witness `M[σ] == raw_dedented` (ZERO line/space stripping!)
            recon_mb = tmpl_mb
            for sl, val in mb_subst.items():
                recon_mb = recon_mb.replace(sl, val)
            if recon_mb != raw_dedented:
                return None
            return self._register_macro_template(
                tmpl_mb, tuple(dict.fromkeys(p_slots)), thm_name, step_idx, raw_dedented, state, type_info,
                parent_id, aufhebung_receipt, extraction_kind="bounded_skeleton", reconstruction_witness=mb_subst,
            )

        # Reject un-abstracted concrete `first | ...` blobs so bloated library-specific alternatives never leak in!
        if "first |" in raw and raw.count(" | ") >= 2:
            return None

        tmpl = raw
        subst: Dict[str, str] = {}
        slots: List[str] = []

        # 1. Replace concrete data/hyp variable names with typed role slots
        dvs = state.get("data_vars", [])
        hvs = state.get("hyp_vars", [])
        if dvs:
            new_t = re.sub(rf"\b{re.escape(dvs[0])}\b", "$D0", tmpl)
            if new_t != tmpl:
                tmpl = new_t; subst["$D0"] = dvs[0]; slots.append("$D0")
        if len(dvs) >= 2:
            new_t = re.sub(rf"\b{re.escape(dvs[1])}\b", "$D1", tmpl)
            if new_t != tmpl:
                tmpl = new_t; subst["$D1"] = dvs[1]; slots.append("$D1")
        if hvs:
            new_t = re.sub(rf"\b{re.escape(hvs[0])}\b", "$H0", tmpl)
            if new_t != tmpl:
                tmpl = new_t; subst["$H0"] = hvs[0]; slots.append("$H0")
        if len(hvs) >= 2:
            new_t = re.sub(rf"\b{re.escape(hvs[1])}\b", "$H1", tmpl)
            if new_t != tmpl:
                tmpl = new_t; subst["$H1"] = hvs[1]; slots.append("$H1")

        # 2. Abstract proved-library premise lists `[ _cv2_a, _cv2_b, ... ]` -> typed slot `$P_SIMP` / `$P_GRIND` / `$P_RW`
        def _repl_bracket_list(m: re.Match) -> str:
            head_op = m.group(1)
            inside = m.group(2)
            toks = [x.strip().lstrip("←").strip() for x in inside.split(",")]
            if any(t in proved_names or t.startswith("_cv2_") for t in toks):
                if head_op.startswith("grind"):
                    slot = "$P_GRIND"
                elif head_op.startswith("rw"):
                    slot = "$P_RW"
                else:
                    slot = "$P_SIMP"
                if slot not in subst:
                    subst[slot] = inside
                    slots.append(slot)
                return f"{head_op} [{slot}]"
            if len(toks) == 1 and toks[0] in state.get("head_syms", []):
                slot = "$DEF0"
                if slot not in subst:
                    subst[slot] = toks[0]
                    slots.append(slot)
                return f"{head_op} [{slot}]"
            return m.group(0)

        tmpl = re.sub(r"\b(simp_all|simp \+contextual|simp only|simp|grind|rw)\s+\[([^\]]+)\]", _repl_bracket_list, tmpl)

        # 3. Abstract unary forward-saturation premise `have _f := _cv2_... $H0` -> `$P_FWD`
        m_fwd = re.search(r"have\s+_f\s*:=\s*(_cv2_[A-Za-z0-9_']+)", tmpl)
        if m_fwd:
            pnm = m_fwd.group(1)
            tmpl = tmpl.replace(pnm, "$P_FWD")
            subst["$P_FWD"] = pnm
            slots.append("$P_FWD")

        # Reject vacuous generalizations (no slots OR single-slot OR identical to base single-line tactic)
        if not slots or tmpl.strip() in slots:
            return None
        if tmpl.strip() in ("simp_all [$P_SIMP]", "grind [$P_GRIND]", "simp +contextual [$P_SIMP]"):
            return None

        # Verify exact reconstruction witness `M[σ] == raw`!
        recon = tmpl
        for sl, val in subst.items():
            recon = recon.replace(sl, val)
        if recon.strip() != raw:
            return None

        return self._register_macro_template(
            tmpl, tuple(dict.fromkeys(slots)), thm_name, step_idx, raw, state, type_info,
            parent_id, aufhebung_receipt, extraction_kind="exact_anti_unify", reconstruction_witness=subst,
        )

    def _register_macro_template(
        self,
        tmpl: str,
        req_slots: Tuple[str, ...],
        thm_name: str,
        step_idx: int,
        raw: str,
        state: dict,
        type_info: Dict[str, dict],
        parent_id: Optional[str],
        aufhebung_receipt: Optional[dict],
        extraction_kind: str = "exact_anti_unify",
        reconstruction_witness: Optional[Dict[str, str]] = None,
    ) -> SynthesizedMacro:
        if tmpl in self._by_template:
            mid = self._by_template[tmpl]
            m_obj = self.macros[mid]
            if thm_name not in m_obj.source_theorems:
                m_obj.source_theorems.append(thm_name)
            return m_obj

        self._seq += 1
        mid = f"MAC_{self._seq:03d}"
        preds = extract_context_predicates(state, type_info)
        guard: Dict[str, bool] = {}
        if "$H0" in req_slots:
            guard["has_hyp"] = True
        if "$D1" in req_slots:
            guard["has_d2"] = True
        if raw.startswith("constructor"):
            guard["is_iff"] = preds["is_iff"]
        if "$BRANCH_CARRIER_CLOSER" in req_slots:
            guard["has_carrier_struct"] = True

        m_obj = SynthesizedMacro(
            macro_id=mid,
            ast_template=tmpl,
            required_slots=req_slots,
            source_theorems=[thm_name],
            created_at_step=step_idx,
            guard_preds=guard,
            parent_id=parent_id,
            aufhebung_receipt=aufhebung_receipt,
            extraction_kind=extraction_kind,
            reconstruction_witness=dict(reconstruction_witness or {}),
        )
        self.macros[mid] = m_obj
        self._by_template[tmpl] = mid
        return m_obj

    def instantiate_macros(
        self,
        state: dict,
        type_info: Dict[str, dict],
        slot_bindings: Dict[str, str],
        max_macros: int = 8,
    ) -> List[dict]:
        """Instantiate all admissible, non-retired synthesized macro ASTs against the new typed state!"""
        preds = extract_context_predicates(state, type_info)
        out: List[dict] = []
        seen: Set[str] = set()

        for mid, m in self.macros.items():
            if m.retired:
                continue
            # Check typed guard predicates (hard admissibility)
            if any(preds.get(k) != v for k, v in m.guard_preds.items()):
                continue
            # Check all required typed slots have valid bindings in this state!
            if any(not slot_bindings.get(sl) for sl in m.required_slots):
                continue
            inst = m.ast_template
            for sl in m.required_slots:
                inst = inst.replace(sl, slot_bindings[sl])
            if inst in seen:
                continue
            seen.add(inst)
            out.append({
                "tactic": inst,
                "source_kind": "synthesized_macro",
                "macro_id": mid,
                "is_probe": False,
            })
            if len(out) >= max_macros:
                break
        return out

    def propose_v_frozen_rewire(
        self,
        failed_item: dict,
        state: dict,
        residual_goals: Sequence[dict],
        slot_bindings: Dict[str, str],
        sat_clauses: Sequence[str],
    ) -> List[dict]:
        """Hegel M10.2 `V_frozen ∪̇ V_editable` Rewire on a partial-progress Near-Miss!

        When a macro/prefix closes some branches (`V_frozen`) and leaves 1-2 residual goals (`V_editable`),
        synthesizes surgical rewired candidates:
          1. Generalization rewire: `induction $D0` -> `induction $D0 generalizing $D1`
          2. Branch-localized forward-saturation / split / omega / grind injection on `V_editable` ONLY!
        """
        tactic = failed_item["tactic"].strip()
        dvs = state.get("data_vars", [])
        out: List[dict] = []

        # Rewire 1: Missing upstream dependency (`generalizing $D1`) when outer `induction $D0` left residual goals!
        if len(dvs) >= 2 and tactic.startswith(f"induction {dvs[0]}") and "generalizing" not in tactic:
            rewired = tactic.replace(f"induction {dvs[0]}", f"induction {dvs[0]} generalizing {dvs[1]}", 1)
            out.append({
                "tactic": rewired,
                "source_kind": "rewire_aufhebung",
                "macro_id": failed_item.get("macro_id") or "REWIRE_GEN",
                "parent_macro_id": failed_item.get("macro_id"),
                "rewire_op": "add_generalizing",
                "is_probe": False,
            })

        # Rewire 1b: Nested-variable induction rewire (V_frozen base case + nested induction on `$D1` in V_editable!)
        # Discovered purely from residual goals when `induction d0 generalizing d1` still has inductive `d1`!
        if len(dvs) >= 2 and tactic == f"induction {dvs[0]} generalizing {dvs[1]}" and len(residual_goals) == 2:
            d1 = dvs[1]
            p_rws = [x.strip() for x in slot_bindings.get("$P_RW_LIST", "").split(",") if x.strip()]
            p_simp = slot_bindings.get("$P_SIMP", "")
            s_arg = f" [{p_simp}]" if p_simp else ""
            sp_alts: List[str] = []
            for prw in p_rws[:3]:
                sp_alts.append(f"(rw [{prw}]; split <;> simp_all{s_arg} <;> omega)")
                sp_alts.append(f"(rw [{prw}]; split <;> simp_all{s_arg})")
                sp_alts.append(f"(rw [{prw}]; split <;> grind)")
            sp_alts.extend([f"(simp_all{s_arg}; split <;> simp_all <;> omega)", f"(simp_all{s_arg}; split <;> simp_all)"])
            nested_rewire = (
                f"induction {dvs[0]} generalizing {d1}\n"
                f"· simp_all\n"
                f"· induction {d1}\n"
                f"  · simp_all\n"
                f"  · first | " + " | ".join(sp_alts[:8])
            )
            out.append({
                "tactic": nested_rewire,
                "source_kind": "rewire_aufhebung",
                "macro_id": failed_item.get("macro_id") or "REWIRE_NESTED_IND",
                "parent_macro_id": failed_item.get("macro_id"),
                "rewire_op": "nested_ind_split_v_editable",
                "is_probe": False,
            })

        # Rewire 2: Single-step prefix (`induction`/`cases`/`constructor`) -> close ALL residual branches surgically
        # preserving closed branches (`V_frozen`) and injecting `sat_clauses` / `split` on `V_editable`!
        if "\n" not in tactic and re.match(r"^(induction|cases|constructor)\b", tactic) and 1 <= len(residual_goals) <= 4:
            p_simp = slot_bindings.get("$P_SIMP", "")
            p_rw = slot_bindings.get("$P_RW", "")
            s_arg = f" [{p_simp}]" if p_simp else ""
            lines = [tactic]
            for g in residual_goals:
                branch_opts: List[str] = []
                if p_rw:
                    branch_opts.append(f"(rw [{p_rw}]; split <;> simp_all{s_arg} <;> omega)")
                    branch_opts.append(f"(rw [{p_rw}]; split <;> simp_all{s_arg})")
                for cl in sat_clauses[:3]:
                    branch_opts.append(f"({cl}; simp_all{s_arg})")
                branch_opts.append(f"(simp_all{s_arg})")
                branch_opts.append("(split <;> simp_all)")
                branch_opts.append("omega")
                branch_opts.append("grind")
                lines.append("· first | " + " | ".join(branch_opts[:7]))
            rewired_mb = "\n".join(lines)
            out.append({
                "tactic": rewired_mb,
                "source_kind": "rewire_aufhebung",
                "macro_id": failed_item.get("macro_id") or "REWIRE_BRANCH",
                "parent_macro_id": failed_item.get("macro_id"),
                "rewire_op": "v_frozen_branch_close",
                "is_probe": False,
            })

        return out[:2]

    def record_macro_outcome(self, thm_name: str, macro_id: Optional[str], solved: bool, is_rewire: bool = False) -> None:
        m = self.macros.get(macro_id) if macro_id else None
        if solved:
            # Strict mutual exclusion per theorem: mixed repeat calls can NEVER populate both sets!
            if thm_name in self.direct_macro_win_theorems or thm_name in self.rewire_win_theorems:
                return
            self.distinct_macro_win_theorems.add(thm_name)
            if is_rewire:
                self.rewire_win_theorems.add(thm_name)
                self.rewired_aufhebung_wins += 1
            else:
                if m is not None:
                    m.reuses_ok += 1
                self.direct_macro_win_theorems.add(thm_name)
                self.synthesized_body_reuses += 1
        elif m is not None and not is_rewire:
            m.reuses_fail += 1
            # Merge / Retire dominated macros that fail >= 6 times with 0 reuses!
            if m.reuses_ok == 0 and m.reuses_fail >= 6 and not m.retired:
                m.retired = True
                self.retired_count += 1


# ---------------------------------------------------------------------------
# Operator 4: 3-Scenario Robust Ambiguity-Set Scheduler + Disagreement LocalSplit
# ---------------------------------------------------------------------------

@dataclass
class AmbiguityStats:
    """Empirical 3-scenario uncertainty set [U_worst, U_mean, U_best] + labeled contexts for LocalSplit."""
    n: int = 0
    sum_u: float = 0.0
    sum_sq: float = 0.0
    timeouts: int = 0
    min_u: float = 1.0
    max_u: float = -1.0
    # Context snapshots (preds_dict, utility) for online LocalSplit guard induction
    history: List[Tuple[Dict[str, bool], float]] = field(default_factory=list)

    def update(self, u: float, timed_out: bool, preds: Optional[Dict[str, bool]] = None) -> None:
        self.n += 1
        self.sum_u += u
        self.sum_sq += u * u
        if timed_out:
            self.timeouts += 1
        self.min_u = min(self.min_u, u)
        self.max_u = max(self.max_u, u)
        if preds is not None and len(self.history) < 32:
            self.history.append((dict(preds), u))

    def envelope(self, lambda_cost: float = 0.25) -> Tuple[float, float, float]:
        """Return (U_worst, U_mean, U_best) over bounded rollout utility [-lambda_cost, 1.0]."""
        if self.n == 0:
            # Unobserved prior: conservative lower bound, neutral mean, optimistic upside
            return (-0.15, 0.0, 0.85)
        mean = self.sum_u / self.n
        var = max(0.0, (self.sum_sq / self.n) - mean * mean)
        std = math.sqrt(var)
        rad = math.sqrt(math.log(2.0 + self.n) / (2.0 * self.n))
        to_rate = self.timeouts / self.n
        # Downside-sensitive worst-case bound (penalizes variance, low-n uncertainty, AND timeout tail!)
        u_worst = max(-lambda_cost, mean - rad * max(0.35, std) - 0.20 * to_rate)
        u_best = min(1.0, mean + rad * max(0.35, 1.0 - max(0.0, mean)))
        return u_worst, mean, u_best


class RobustAmbiguityScheduler:
    """3-Scenario Robust Uncertainty-Set Scheduler + Disagreement-Triggered `LocalSplit` Guard Branching!

    Directly implements:
      - KL-regularized robust search energy: log α(a|s) + (1/τ) * (U_mean - ρ * (U_mean - U_worst))
      - Safe Fast-Path boost ONLY when even the WORST-CASE bound `U_worst > θ_safe` (eliminates n=1 negative transfer!)
      - Disagreement-driven `LocalSplit`: when `U_best - U_worst > δ_split` and `n >= 4`, splits action key into
        overlapping context-guarded regimes `(action_key, pred=True)` vs `(action_key, pred=False)`!
    """

    def __init__(
        self,
        mode: str = "robust_split",   # "robust_split" (Full) | "flat_expected" (Flat_Strong / Flat_Macro) | "frozen"
        tau: float = 0.55,
        risk_rho: float = 0.45,
        lambda_cost: float = 0.25,
        safe_theta: float = 0.35,
        split_delta: float = 0.42,
    ) -> None:
        self.mode = mode
        self.tau = tau
        self.risk_rho = risk_rho
        self.lambda_cost = lambda_cost
        self.safe_theta = safe_theta
        self.split_delta = split_delta

        self.stats: Dict[str, AmbiguityStats] = defaultdict(AmbiguityStats)
        # action_key -> splitting predicate name (learned dynamically by LocalSplit!)
        self.split_predicate: Dict[str, str] = {}
        self.local_splits_created: int = 0

    def _resolve_key(self, action_key: str, preds: Dict[str, bool]) -> str:
        if self.mode != "robust_split":
            return action_key
        pred_nm = self.split_predicate.get(action_key)
        if pred_nm is not None:
            return f"{action_key}|{pred_nm}={int(bool(preds.get(pred_nm, False)))}"
        return action_key

    def rollout_utility(self, solved: bool, worker_ms: float, cap_ms: float = 2500.0) -> float:
        """Exact bounded utility `U = 1{solved} - λ * min(C, B) / B` (6 Pro Max §2.2)."""
        cost_frac = min(max(0.0, worker_ms), cap_ms) / max(1.0, cap_ms)
        return (1.0 if solved else 0.0) - self.lambda_cost * cost_frac

    def score_boost(self, action_key: str, preds: Dict[str, bool], is_probe: bool = False) -> float:
        if self.mode == "frozen":
            return 0.0
        rk = self._resolve_key(action_key, preds)
        st = self.stats.get(rk)
        if st is None or st.n == 0:
            # Backoff to unsplit parent if child regime unseen
            st = self.stats.get(action_key)
            if st is None or st.n == 0:
                return 0.0
        u_worst, u_mean, u_best = st.envelope(self.lambda_cost)
        if self.mode == "flat_expected":
            raw = u_mean / self.tau
        else:
            # Robust downside-penalized expected utility + safe worst-case fast-path bonus (requires n >= 3 & 0 timeouts!)
            robust_u = u_mean - self.risk_rho * max(0.0, u_mean - u_worst)
            safe_bonus = 0.45 if (st.n >= 3 and st.timeouts == 0 and u_worst > self.safe_theta and not is_probe) else 0.0
            raw = (robust_u / self.tau) + safe_bonus

        if is_probe:
            return max(-0.25, min(0.50, 0.5 * raw))
        return max(-0.60, min(1.80, raw))

    def update(
        self,
        action_key: str,
        preds: Dict[str, bool],
        solved: bool,
        worker_ms: float,
        timed_out: bool,
        cap_ms: float = 2500.0,
    ) -> None:
        if self.mode == "frozen":
            return
        u = self.rollout_utility(solved, worker_ms, cap_ms=cap_ms)
        # Always update parent node + resolved split child (if split exists)
        self.stats[action_key].update(u, timed_out, preds=preds)
        rk = self._resolve_key(action_key, preds)
        if rk != action_key:
            self.stats[rk].update(u, timed_out, preds=None)
        elif self.mode == "robust_split":
            self._maybe_local_split(action_key)

    def _maybe_local_split(self, action_key: str) -> None:
        """Trigger Hegel `LocalSplit` ONLY when 3-scenario spread `U_best - U_worst` signals mixed regimes!"""
        st = self.stats[action_key]
        if st.n < 4 or action_key in self.split_predicate:
            return
        u_worst, u_mean, u_best = st.envelope(self.lambda_cost)
        if (u_best - u_worst) < self.split_delta:
            return
        # Need at least 1 positive and 1 negative observation to separate regimes
        if st.max_u <= 0.2 or st.min_u >= 0.2:
            return

        best_pred: Optional[str] = None
        best_sep: float = 0.0
        cand_preds = list(st.history[0][0].keys()) if st.history else []
        for pnm in cand_preds:
            t_vals = [u for pr, u in st.history if pr.get(pnm, False)]
            f_vals = [u for pr, u in st.history if not pr.get(pnm, False)]
            if len(t_vals) < 1 or len(f_vals) < 1:
                continue
            sep = abs((sum(t_vals) / len(t_vals)) - (sum(f_vals) / len(f_vals)))
            if sep > best_sep:
                best_sep = sep
                best_pred = pnm

        # Only split if separation is sharp (`Inconclusive` otherwise — M10.2 §6.4!)
        if best_pred is not None and best_sep >= 0.35:
            self.split_predicate[action_key] = best_pred
            self.local_splits_created += 1
            for pr, u in st.history:
                ck = f"{action_key}|{best_pred}={int(bool(pr.get(best_pred, False)))}"
                self.stats[ck].update(u, timed_out=(u <= -self.lambda_cost + 1e-6), preds=None)
