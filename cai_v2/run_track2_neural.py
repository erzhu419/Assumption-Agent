#!/usr/bin/env python3
"""Track-2 Neural High-Variance Prover × Hegel Bidirectional Constraints Runner & Analyzer (`cai_v2`).

Tests the core `lec-19` p.18 + Hegel Bidirectional Cones hypothesis on the pre-frozen 100-target
Track-2 Holdout panel (`5` targets/module × `20` modules in `cai_v2/holdout_manifest_v1.json`,
verified fail-closed by `manifest_sha256`), using strictly budget-matched 4-arm ablation:

  - `N0_PlainPassK`         : Plain Best-of-8 (2 rounds × 4 candidates, NO error feedback, NO retrieval)
  - `N1_ErrorRetry`         : Self-Debug (4 + 4 candidates with raw Lean 4.35.0 error messages)
  - `N2_RAG_Continual`      : Strong RAG + Continual Stream + Self-Debug (4 + 4 with strictly acyclic
                              upstream lemmas + previously proved stream theorem signatures + raw errors)
  - `N3_Hegel_Bidirectional`: Same exact 4 + 4 neural call/candidate budget, adding:
                              (1) Reflected Lean `#print` structure/carrier geometry (incl. multi-field
                                  proof-carrying wrappers) + `CarrierWormholeEngine` bridges & carrier lemmas;
                              (2) In-context verified proof exemplars from earlier solved theorems in the stream;
                              (3) Backward Min-Cut constraint carving (forbidden hallucinated constants &
                                  carved dead-end tactics + exact surviving `unsolved goals` / prefix cut-point
                                  state via `MinCutFailureBlanket` + residual-targeted premise/bridge re-retrieval!).

Soundness & Integrity Guarantees:
  - ZERO tool access, ZERO repo access (`--cd <empty_tmp>`, all Codex tools/plugins disabled, `--ephemeral`).
  - Candidate tactic body ONLY is extracted and spliced into OUR exact `row["sig"]` via
    `format_proved_theorem_decl`; comment-stripped static filter rejects `sorry`/`admit`/`axiom`/meta-cmds.
  - Every candidate verified via `LeanVerifierBackend.check_tactic_verified` with REAL prior proofs and
    line-pinned `#print axioms` inside `ALLOWED_TRUST_AXIOMS`.
  - Every `(module, arm)` stream MUST pass standalone clean-environment `certify_full_arm_replay` AND
    fail-closed `validate_track2_checkpoint` before atomic commit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_v2.hegel_operators import CarrierWormholeEngine, MinCutFailureBlanket
from cai_v2.lean_backend import (
    ALLOWED_TRUST_AXIOMS,
    LeanVerifierBackend,
    build_header,
    certify_full_arm_replay,
    format_proved_theorem_decl,
    get_initial_state,
    parse_file_preamble_and_theorems,
    parse_lean_goals,
    reflect_types_and_relations,
    select_safe_extra_imports,
)
from cai_v2.prover_engine import ContinualTheoremLibrary
from cai_v2.run_stage2b_holdout import (
    MANIFEST_PATH,
    _paired_cluster_bootstrap_exact,
    load_verified_manifest,
)
from cai_v2.upstream_dag import UpstreamDAGIndex, strip_lean_comments, tokenize_lean_expr

CODEX_BIN = "/home/erzhu419/.local/bin/codex"
TRACK2_RESULTS_ROOT = WT / "cai_v2/results_track2_neural"
STAGE2B_PRIMARY_DIR = WT / "cai_v2/results_stage2b/primary_wall5s"

TRACK2_ARMS: Tuple[str, ...] = (
    "N0_PlainPassK",
    "N1_ErrorRetry",
    "N2_RAG_Continual",
    "N3_Hegel_Bidirectional",
)

# Fixed, outcome-independent hypothesis family (preregistered BEFORE any Track-2 Holdout execution!)
TRACK2_FIXED_CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    ("N3_vs_N2_RAG_Continual", "N3_Hegel_Bidirectional", "N2_RAG_Continual"),
    ("N3_vs_N1_ErrorRetry", "N3_Hegel_Bidirectional", "N1_ErrorRetry"),
    ("N3_vs_N0_PlainPassK", "N3_Hegel_Bidirectional", "N0_PlainPassK"),
    ("N2_vs_N0_PlainPassK", "N2_RAG_Continual", "N0_PlainPassK"),
)

# Disallowed tokens inside candidate tactic scripts (checked AFTER stripping Lean comments!)
FORBIDDEN_TACTIC_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("set_option", re.compile(r"\bset_option\b")),
    ("unsafe_decl", re.compile(r"(?:^|\n)\s*(?:theorem|lemma|def|instance|local\s+instance|macro|elab|syntax|attribute|import|open|namespace)\b")),
)

_SCRUBBED_ENV_KEYS = frozenset({
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GPT5_API_KEY",
    "GPT5_BASE_URL",
    "RUOLI_API_KEY",
    "RUOLI_BASE_URL",
})

SYS_INSTR = (
    "You are a Lean 4.35.0 formal theorem prover working strictly inside Lean 4 Init/Std (NO Mathlib). "
    "Return ONLY valid JSON matching the output schema with diverse, concise, valid Lean 4 tactic scripts "
    "(ONLY the tactic body that goes after `:= by`, WITHOUT repeating `theorem ... := by` or adding declarations). "
    "NEVER use `sorry`, `admit`, `axiom`, `set_option`, `linarith`, `ring`, `aesop`, `tauto`, `norm_num`, or Mathlib lemmas. "
    "Prefer short, idiomatic Lean 4.35.0 proofs (1-6 lines). Each candidate in `candidates` must try a genuinely distinct proof path."
)


def make_candidates_schema(k: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "candidates": {
                "type": "array",
                "minItems": int(k),
                "maxItems": int(k),
                "items": {
                    "type": "object",
                    "properties": {
                        "strategy": {"type": "string"},
                        "tactic": {"type": "string"},
                    },
                    "required": ["strategy", "tactic"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["candidates"],
        "additionalProperties": False,
    }


def sanitize_candidate_tactic(
    raw_tactic: str,
    allowed_header_names: Sequence[str] = (),
) -> Tuple[Optional[str], Optional[str]]:
    """Extract and sanitize ONE tactic body; returns (clean_tactic, reject_reason_or_None).

    Preserves internal `have h : ... := by ...` clauses intact while stripping ONLY a matching
    outer `theorem <target> ... := by` wrapper when `allowed_header_names` is provided!
    """
    if not isinstance(raw_tactic, str):
        return None, "not_string"
    txt = raw_tactic.strip()
    if not txt:
        return None, "empty"
    # Strip optional markdown code fences if the model wrapped the tactic
    m_fence = re.search(r"```(?:lean4|lean)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if m_fence:
        txt = m_fence.group(1).strip()

    # Only strip a leading `theorem <allowed_name> ... := by` wrapper (NEVER slice on internal `have ... := by`!)
    m_hdr = re.match(
        r"^\s*(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+([^\s:\(\{\[\)\}\],;]+)",
        txt,
    )
    if m_hdr and allowed_header_names:
        decl_nm = m_hdr.group(1)
        if decl_nm in allowed_header_names or decl_nm.split(".")[-1] in allowed_header_names:
            m_first_by = re.search(r":=\s*by\b", txt)
            if m_first_by:
                txt = txt[m_first_by.end():].lstrip("\r\n")

    # Strip leading standalone `by` (preserving next-line indentation!)
    m_lead_by = re.match(r"^\s*by(?:\r?\n|[ \t]+)", txt)
    if m_lead_by:
        txt = txt[m_lead_by.end():]
    if not txt.strip():
        return None, "empty_after_strip"

    # Normalize common indentation while preserving relative sub-indents
    lines = txt.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None, "empty_lines"
    non_empty_ind = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip()]
    min_ind = min(non_empty_ind) if non_empty_ind else 0
    norm_lines = [ln[min_ind:] if len(ln) >= min_ind else ln.lstrip(" ") for ln in lines]
    clean = "\n".join(norm_lines).strip()

    # Check forbidden patterns on comment-stripped text so comments neither hide `sorry` nor cause false rejects!
    no_comments = strip_lean_comments(clean)
    if not no_comments.strip():
        return None, "comments_only"
    for tag, pat in FORBIDDEN_TACTIC_PATTERNS:
        if pat.search(no_comments):
            return None, f"forbidden:{tag}"
    return clean, None


# ---------------------------------------------------------------------------
# 1. Zero-Tool Ephemeral Codex CLI Generator (With Circuit Breaker & Token Accounting)
# ---------------------------------------------------------------------------

class QuotaCircuitBreakerError(RuntimeError):
    """Raised immediately upon quota exhaustion to prevent retry storms / network leaks."""


class CodexTacticProposer:
    """Zero-tool, zero-repo-access, ephemeral structured-JSON Codex CLI client."""

    def __init__(
        self,
        model: str = "gpt-6-luna",
        effort: str = "low",
        timeout_s: int = 90,
        max_retries: int = 2,
        codex_bin: str = CODEX_BIN,
    ) -> None:
        self.model = str(model)
        self.effort = str(effort)
        self.timeout_s = int(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.codex_bin = str(codex_bin)
        self._lock = threading.Lock()
        self.quota_tripped = False

    def propose(self, prompt: str, k: int = 4, allowed_header_names: Sequence[str] = ()) -> dict:
        if self.quota_tripped:
            raise QuotaCircuitBreakerError("Codex quota circuit breaker already tripped.")
        schema = make_candidates_schema(k)
        t_start = time.perf_counter()
        last_err = ""
        in_tok = cached_tok = out_tok = 0
        returned_model = self.model

        with tempfile.TemporaryDirectory(prefix="cai_t2_codex_") as td:
            tdp = Path(td)
            schema_p = tdp / "schema.json"
            instr_p = tdp / "sys.txt"
            resp_p = tdp / "resp.json"
            schema_p.write_text(json.dumps(schema), encoding="utf-8")
            instr_p.write_text(SYS_INSTR, encoding="utf-8")

            cmd = [
                self.codex_bin, "-a", "never",
                "-c", "features.plugins=false",
                "-c", "features.remote_plugin=false",
                "exec", "--sandbox", "read-only",
                "--cd", str(tdp), "--skip-git-repo-check", "--ephemeral", "--json", "--color", "never",
                "--output-schema", str(schema_p),
                "--output-last-message", str(resp_p),
                "-c", "model_instructions_file=" + json.dumps(str(instr_p)),
                "-c", "project_doc_max_bytes=0",
                "-c", 'developer_instructions=""',
                "-c", 'web_search="disabled"',
                "-c", "mcp_servers={}",
                "-c", "plugins={}",
                "-c", "notify=[]",
                "-c", "features.memories=false",
                "-c", "features.multi_agent=false",
                "-c", f"model_reasoning_effort={json.dumps(self.effort)}",
                "--enable", "skip_host_skill_discovery",
            ]
            for feat in (
                "shell_tool", "unified_exec", "apps", "browser_use",
                "computer_use", "skill_search", "view_image", "sleep_tool", "tool_suggest",
            ):
                cmd.extend(("--disable", feat))
            cmd.extend(("--model", self.model, "-"))

            clean_env = {k_e: v_e for k_e, v_e in os.environ.items() if k_e not in _SCRUBBED_ENV_KEYS}

            for attempt in range(self.max_retries + 1):
                if resp_p.exists():
                    resp_p.unlink()
                try:
                    proc = subprocess.run(
                        cmd,
                        input=prompt,
                        text=True,
                        capture_output=True,
                        env=clean_env,
                        timeout=self.timeout_s,
                    )
                except subprocess.TimeoutExpired:
                    last_err = f"timeout_{self.timeout_s}s"
                    if attempt < self.max_retries:
                        time.sleep(4.0 * (attempt + 1))
                        continue
                    return {
                        "ok": False, "error": last_err, "candidates": [], "rejected": [],
                        "wall_ms": (time.perf_counter() - t_start) * 1e3,
                        "input_tokens": in_tok, "cached_input_tokens": cached_tok, "output_tokens": out_tok,
                        "returned_model": returned_model, "prompt_chars": len(prompt),
                    }

                ev_errs: List[str] = []
                for ln in proc.stdout.splitlines():
                    s = ln.strip()
                    if not s:
                        continue
                    try:
                        ev = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("model"):
                        returned_model = str(ev["model"])
                    if ev.get("type") == "turn.completed":
                        u = ev.get("usage") or {}
                        in_tok = int(u.get("input_tokens") or 0)
                        cached_tok = int(u.get("cached_input_tokens") or 0)
                        out_tok = int(u.get("output_tokens") or 0)
                    elif ev.get("type") in ("error", "turn.failed"):
                        ev_errs.append(str(ev.get("message") or ev.get("error") or ""))

                if proc.returncode == 0 and resp_p.is_file():
                    try:
                        obj = json.loads(resp_p.read_text(encoding="utf-8"))
                    except Exception as exc:
                        last_err = f"bad_json:{exc}"
                        if attempt < self.max_retries:
                            time.sleep(2.0)
                            continue
                        break
                    cands: List[dict] = []
                    rejected: List[dict] = []
                    seen_tacs: Set[str] = set()
                    for item in (obj.get("candidates") or [])[:k]:
                        strat = str(item.get("strategy", ""))[:120]
                        raw_t = str(item.get("tactic", ""))
                        clean_t, rej = sanitize_candidate_tactic(raw_t, allowed_header_names=allowed_header_names)
                        if clean_t is None:
                            rejected.append({"strategy": strat, "reason": rej or "invalid"})
                        elif clean_t in seen_tacs:
                            rejected.append({"strategy": strat, "reason": "duplicate"})
                        else:
                            seen_tacs.add(clean_t)
                            cands.append({"strategy": strat, "tactic": clean_t})
                    return {
                        "ok": True, "error": "", "candidates": cands, "rejected": rejected,
                        "wall_ms": (time.perf_counter() - t_start) * 1e3,
                        "input_tokens": in_tok, "cached_input_tokens": cached_tok, "output_tokens": out_tok,
                        "returned_model": returned_model, "prompt_chars": len(prompt),
                    }

                blob = (proc.stdout + "\n" + proc.stderr + "\n" + " ".join(ev_errs)).lower()
                last_err = f"rc={proc.returncode}:{('; '.join(ev_errs) or proc.stderr[-220:])[:240]}"
                if any(q in blob for q in ("usage limit", "you've hit your", "you have hit your", "upgrade to pro")):
                    with self._lock:
                        self.quota_tripped = True
                    raise QuotaCircuitBreakerError(f"Codex quota exhausted: {last_err}")
                if attempt < self.max_retries and any(
                    tok in blob for tok in ("429", "rate limit", "too many requests", "overloaded", "stream disconnected", "connection", "temporarily unavailable")
                ):
                    time.sleep((5.0, 15.0)[min(attempt, 1)] + random.uniform(0.5, 2.0))
                    continue
                break

        return {
            "ok": False, "error": last_err, "candidates": [], "rejected": [],
            "wall_ms": (time.perf_counter() - t_start) * 1e3,
            "input_tokens": in_tok, "cached_input_tokens": cached_tok, "output_tokens": out_tok,
            "returned_model": returned_model, "prompt_chars": len(prompt),
        }


# ---------------------------------------------------------------------------
# 2. Backward Constraint Carving & Watergate Min-Cut Residual Analyzer (`N3`)
# ---------------------------------------------------------------------------

def _extract_concise_lean_errors(raw_out: str, max_chars: int = 320) -> str:
    """Extract crisp error lines from Lean output (ignoring benign warnings)."""
    if not raw_out:
        return "(no diagnostic output)"
    err_lines: List[str] = []
    lines = raw_out.splitlines()
    capture = False
    for ln in lines:
        s = ln.rstrip()
        low = s.lower()
        if low.startswith("error:") or ": error:" in low:
            capture = True
            err_lines.append(s)
        elif low.startswith(("warning:", "info:")):
            capture = False
        elif capture and s.strip():
            err_lines.append(s)
        if sum(len(x) + 1 for x in err_lines) >= max_chars:
            break
    if not err_lines:
        err_lines = [ln.strip() for ln in lines if ln.strip()][:6]
    return "\n".join(err_lines)[:max_chars]


def _extract_prefix_residual_state(
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    failed_tactic: str,
    proved_decls: Sequence[str],
    type_info: Dict[str, dict],
    backend: LeanVerifierBackend,
) -> Optional[Tuple[str, dict]]:
    """For a multi-line failed tactic that did not emit `unsolved goals`, probe its longest
    compiling prefix (at most 1 fast Lean call!) to recover the exact live goal state at the cut-point.
    """
    lines = [ln for ln in failed_tactic.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    # Probe prefix dropping the last line (most common cut-point: setup `cases`/`rcases`/`simp` succeeded, closer failed)
    prefix_tac = "\n".join(lines[:-1])
    probe_tac = f"{prefix_tac}\ntrace_state\nsorry"
    hdr = build_header(meta, extra_imports)
    decl = format_proved_theorem_decl(row["sig"], probe_tac, section_vars=row.get("section_vars", ()))
    code = "\n".join(hdr + [""] + list(proved_decls) + ["", decl]) + "\n"
    rc, out, _, to = backend.eval_code(code, timeout_s=1.5)
    if to or rc != 0:
        return None
    st = parse_lean_goals(out, type_info=type_info)
    if st.get("goals"):
        return prefix_tac, st
    return None


def analyze_round1_backward_constraints(
    *,
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    init_state: dict,
    round1_failures: Sequence[dict],
    proved_decls: Sequence[str],
    type_info: Dict[str, dict],
    upstream_idx: UpstreamDAGIndex,
    wormholes: CarrierWormholeEngine,
    backend: LeanVerifierBackend,
) -> dict:
    """Hegel Backward Cone (`N3` Round 2):
      1. Extracts hard carved dead-ends (nonexistent constants, unavailable tactics, failed rewrites/closers);
      2. Identifies the best Watergate Min-Cut surviving prefix (`V_frozen`) + narrowest residual goal (`V_editable`);
      3. Performs residual-targeted upstream + carrier-bridge re-retrieval directly against `V_editable`!
    """
    forbidden_consts: List[str] = []
    forbidden_tactics: List[str] = []
    carved_dead_ends: List[str] = []
    seen_fc: Set[str] = set()
    seen_ft: Set[str] = set()

    best_cut: Optional[dict] = None  # {"prefix": str, "residual_goal": dict, "coupling": int, "source": str}

    for rec in round1_failures:
        tac = rec["tactic"]
        raw_out = rec.get("raw_out", "")
        timed_out = bool(rec.get("timed_out", False))
        low = raw_out.lower()

        if timed_out:
            lead = tac.splitlines()[0].strip()[:60]
            carved_dead_ends.append(f"TIMED OUT (too slow, avoid): `{lead}`")
            continue

        # 1) Unknown constants / identifiers -> hard forbidden names
        for m_u in re.finditer(r"unknown (?:constant|identifier)\s+[`']([^`']+)[`']", raw_out, flags=re.I):
            nm = m_u.group(1).strip()
            if nm and nm not in seen_fc:
                seen_fc.add(nm)
                forbidden_consts.append(nm)

        # 2) Unknown tactics (e.g. Mathlib tactic hallucinated)
        if "unknown tactic" in low or "unexpected token" in low:
            lead_tok = tac.strip().split()[0] if tac.strip() else ""
            if lead_tok and lead_tok not in seen_ft:
                seen_ft.add(lead_tok)
                forbidden_tactics.append(lead_tok)

        # 3) Explicit inapplicability / dead-end signals
        if "simp made no progress" in low:
            carved_dead_ends.append(f"`{tac.splitlines()[0].strip()[:70]}` -> simp made no progress (goal already simp-normal or needs unfolding/cases first)")
        elif "did not find an occurrence of the pattern" in low:
            carved_dead_ends.append(f"`{tac.splitlines()[0].strip()[:70]}` -> rewrite pattern absent (check orientation `←` or unfold/cases first)")
        elif "tactic `constructor` failed" in low or "no applicable constructor" in low:
            carved_dead_ends.append("`constructor` inapplicable on this goal head")
        elif "omega could not prove" in low:
            carved_dead_ends.append("`omega` alone cannot close this goal without arithmetic/length bridges")
        elif "invalid field notation" in low:
            carved_dead_ends.append(f"`{tac.splitlines()[0].strip()[:70]}` -> invalid dot-notation (use explicit qualified lemma name)")

        # 4) Exact surviving `unsolved goals` (best progress signal -> Min-Cut analysis!)
        if "unsolved goals" in low:
            res_st = parse_lean_goals(raw_out, type_info=type_info)
            res_goals = res_st.get("goals", [])
            if res_goals:
                ranked = MinCutFailureBlanket.compute_min_cut_editable_branches(res_goals)
                _, min_g, coupling = ranked[0]
                # Prefer fewer remaining goals, then narrower Min-Cut interface coupling!
                rank_key = (len(res_goals), coupling)
                if best_cut is None or rank_key < best_cut["rank_key"]:
                    best_cut = {
                        "rank_key": rank_key,
                        "prefix": tac,
                        "residual_goal": min_g,
                        "n_residual_goals": len(res_goals),
                        "coupling": coupling,
                        "source": "unsolved_goals",
                    }

    # If no Round-1 candidate emitted `unsolved goals`, probe at most 1 multi-line candidate's compiling prefix!
    if best_cut is None:
        for rec in round1_failures:
            if not rec.get("timed_out") and "\n" in rec["tactic"]:
                probed = _extract_prefix_residual_state(
                    meta, extra_imports, row, rec["tactic"], proved_decls, type_info, backend
                )
                if probed is not None:
                    pref_tac, res_st = probed
                    res_goals = res_st.get("goals", [])
                    if res_goals:
                        ranked = MinCutFailureBlanket.compute_min_cut_editable_branches(res_goals)
                        _, min_g, coupling = ranked[0]
                        best_cut = {
                            "rank_key": (len(res_goals), coupling),
                            "prefix": pref_tac,
                            "residual_goal": min_g,
                            "n_residual_goals": len(res_goals),
                            "coupling": coupling,
                            "source": "prefix_cut_probe",
                        }
                        break

    # 5) Residual-targeted upstream & carrier bridge re-retrieval directly against `V_editable`!
    residual_lemmas: List[dict] = []
    residual_bridges: List[str] = []
    residual_carrier_thms: List[dict] = []
    if best_cut is not None:
        rg = best_cut["residual_goal"]
        rg_query = rg.get("goal", "") + " " + " ".join(vt for _, vt in rg.get("hyps", []))
        residual_lemmas = upstream_idx.retrieve(rg_query, k=6)
        # Check if residual state exposes carrier wrappers / bridges!
        rbundle = wormholes.retrieve_carrier_premises(rg, include_learned_hyp_bridges=True)
        for pv in rbundle.get("per_var", []):
            for b in pv.get("all_h_bridges", [])[:4]:
                if b not in residual_bridges:
                    residual_bridges.append(b)
            for ct in pv.get("carrier_thms", [])[:4]:
                if all(x["name"] != ct["name"] for x in residual_carrier_thms):
                    residual_carrier_thms.append(ct)

    return {
        "forbidden_consts": forbidden_consts[:12],
        "forbidden_tactics": forbidden_tactics[:8],
        "carved_dead_ends": carved_dead_ends[:8],
        "best_cut": best_cut,
        "residual_lemmas": residual_lemmas[:6],
        "residual_bridges": residual_bridges[:6],
        "residual_carrier_thms": residual_carrier_thms[:6],
    }


# ---------------------------------------------------------------------------
# 3. Domain-Neutral Prompt Builders (Strict Arm Separation: N0 / N1 / N2 / N3)
# ---------------------------------------------------------------------------

def _available_tactics_line(extra_imports: Sequence[str]) -> str:
    avail = [
        "simp", "simp_all", "simpa", "rw", "cases", "induction", "rcases", "obtain",
        "ext", "ext1", "funext", "congr", "exact", "apply", "refine", "constructor",
        "intro", "intros", "have", "by_cases", "split", "rfl", "decide", "contradiction", "assumption",
    ]
    if any("Init.Omega" in x for x in extra_imports):
        avail.append("omega")
    if any("Init.Grind" in x for x in extra_imports):
        avail.append("grind")
    return ", ".join(avail)


def _format_reflected_structure_geometry(state: dict, type_info: Dict[str, dict]) -> List[str]:
    """Expose 100% domain-neutral `#print` reflected fields/constructors for ALL variables in state."""
    lines: List[str] = []
    seen_types: Set[str] = set()
    for vn in state.get("data_vars", []):
        dt = state.get("data_types", {}).get(vn, "")
        if not dt:
            continue
        ti = type_info.get(dt) or type_info.get(dt.split(".")[-1])
        if not ti:
            continue
        t_name = ti.get("name", dt)
        if t_name in seen_types:
            continue
        seen_types.add(t_name)
        kind = ti.get("kind", "")
        if kind == "structure":
            fields = ti.get("fields", [])
            f_desc = ", ".join(f"{f['name']} : {f['type'][:60]}" for f in fields[:4])
            ct = ti.get("carrier_type")
            has_prop_f = any(f.get("is_prop_field") for f in fields)
            if len(fields) >= 2 and has_prop_f:
                unpack_hint = f"multi-field proof-carrying structure -> try `rcases {vn} with ⟨val, hwf⟩` or `cases {vn}`"
            elif ct:
                unpack_hint = f"wrapper over carrier `{ct}` -> try `cases {vn}` or `ext` / carrier bridges"
            else:
                unpack_hint = f"try `cases {vn}` or `ext`"
            lines.append(f"- `{vn} : {t_name}` (structure; fields: {f_desc}; {unpack_hint})")
        elif kind == "inductive":
            ctors = [c["name"].split(".")[-1] for c in ti.get("constructors", [])[:6]]
            if ctors:
                lines.append(f"- `{vn} : {t_name}` (inductive; constructors: {', '.join(ctors)}; try `cases {vn}` / `induction {vn}`)")
    return lines[:6]


def _retrieve_continual_entries(
    lib: ContinualTheoremLibrary,
    state: dict,
    k: int = 6,
) -> List[dict]:
    """Rank previously verified theorems in the current module stream by lexical & head overlap."""
    if not lib.entries:
        return []
    q_toks = tokenize_lean_expr(state.get("goal", "") + " " + " ".join(vt for _, vt in state.get("hyps", [])))
    q_heads = set(state.get("head_syms", [])) | {state.get("primary_head", "")}
    scored: List[Tuple[float, int, dict]] = []
    for idx, e in enumerate(lib.entries):
        ov_tok = len(q_toks & e["tokens"])
        ov_head = len(q_heads & (set(e["heads"]) | {e["primary_head"]}))
        # Slight recency bonus in continual stream
        sc = 2.0 * ov_head + 1.0 * ov_tok + 0.02 * idx
        scored.append((sc, idx, e))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [e for _, _, e in scored[:k]]


def _retrieve_verified_exemplars(
    exemplars: Sequence[dict],
    state: dict,
    k: int = 3,
) -> List[dict]:
    """Rank kernel-verified `(orig_name, goal, win_tactic)` proof exemplars from earlier in the SAME module."""
    if not exemplars:
        return []
    q_toks = tokenize_lean_expr(state.get("goal", "") + " " + " ".join(vt for _, vt in state.get("hyps", [])))
    q_phead = state.get("primary_head", "")
    q_dtypes = set(state.get("data_types", {}).values())
    scored: List[Tuple[float, int, dict]] = []
    for idx, ex in enumerate(exemplars):
        ov_tok = len(q_toks & ex["tokens"])
        same_head = 2.5 if ex["primary_head"] == q_phead else 0.0
        same_dt = 2.0 * len(q_dtypes & ex["data_types"])
        # Prefer concise, non-trivial reusable patterns over huge messy scripts
        concise = 0.5 if len(ex["win_tactic"]) <= 180 else 0.0
        sc = same_head + same_dt + 1.0 * ov_tok + concise + 0.05 * idx
        scored.append((sc, idx, ex))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [ex for _, _, ex in scored[:k]]


def build_arm_prompt(
    *,
    arm: str,
    round_idx: int,
    k_cands: int,
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    state: dict,
    type_info: Dict[str, dict],
    upstream_idx: UpstreamDAGIndex,
    lib: ContinualTheoremLibrary,
    wormholes: CarrierWormholeEngine,
    verified_exemplars: Sequence[dict],
    round1_failures: Sequence[dict],
    backward_analysis: Optional[dict],
) -> str:
    """Build strictly separated prompt per arm (`N0`, `N1`, `N2`, `N3`) and round (`1` or `2`)."""
    hdr_str = "\n".join(build_header(meta, extra_imports))
    sv = "\n".join(row.get("section_vars", ()))
    sig_block = f"{sv}\n{row['sig']} := by\n  sorry" if sv else f"{row['sig']} := by\n  sorry"
    hyps_txt = "\n".join(f"{vn} : {vt}" for vn, vt in state.get("hyps", []))
    avail_str = _available_tactics_line(extra_imports)

    parts: List[str] = [
        f"Module: {meta['module_name']} (Lean 4.35.0 Init/Std ONLY — NO Mathlib)",
        f"Available tactics: {avail_str}",
        f"Header:\n```lean4\n{hdr_str}\n```",
        f"Target theorem (clean name `{row['clean_name']}`, original `{row['name']}`):\n```lean4\n{sig_block}\n```",
        f"Initial Lean goal state:\n```\n{hyps_txt}\n⊢ {state.get('goal', '')}\n```",
    ]

    # N2 and N3: Upstream RAG + Continual library statements
    if arm in ("N2_RAG_Continual", "N3_Hegel_Bidirectional"):
        raw_consts = " ".join(state.get("raw_constants", [])[:12])
        init_query = state.get("goal", "") + " " + " ".join(vt for _, vt in state.get("hyps", [])) + " " + raw_consts
        up_lemmas = upstream_idx.retrieve(init_query, k=8)
        if up_lemmas:
            lines = ["Relevant strictly-upstream lemmas in scope:"]
            for u in up_lemmas:
                lines.append(f"- `{u['name']}` : {u['body'][:150]}")
            parts.append("\n".join(lines))

        cont_entries = _retrieve_continual_entries(lib, state, k=6)
        if cont_entries:
            lines = ["Previously proved theorems in this module (in scope by clean name):"]
            for ce in cont_entries:
                lines.append(f"- `{ce['name']}` (orig `{ce['orig_name']}`) : {ce['goal'][:150]}")
            parts.append("\n".join(lines))

    # N3 ONLY (Forward Cone): Reflected carrier/structure geometry + carrier bridges + verified proof exemplars!
    if arm == "N3_Hegel_Bidirectional":
        geom_lines = _format_reflected_structure_geometry(state, type_info)
        if geom_lines:
            parts.append("Reflected Type & Carrier Structure Geometry (`#print`):\n" + "\n".join(geom_lines))

        bundle = wormholes.retrieve_carrier_premises(state, include_learned_hyp_bridges=True)
        wh_lines: List[str] = []
        for pv in bundle.get("per_var", []):
            wh_lines.append(f"- Carrier transport `{pv['dv']} : {pv['outer_t']} -> {pv['carrier_t']}`:")
            if pv.get("all_h_bridges"):
                wh_lines.append(f"  Bridges: {', '.join(pv['all_h_bridges'][:6])}")
            if pv.get("carrier_thms"):
                ct_str = "; ".join(f"`{c['name']}` : {c['body'][:90]}" for c in pv["carrier_thms"][:5])
                wh_lines.append(f"  Carrier lemmas: {ct_str}")
        if wh_lines:
            parts.append("Discovered Cross-Type Carrier Wormhole Bridges:\n" + "\n".join(wh_lines))

        exs = _retrieve_verified_exemplars(verified_exemplars, state, k=3)
        if exs:
            ex_lines = ["Verified proof patterns that ALREADY succeeded earlier in this module (reuse idioms/helpers):"]
            for ex in exs:
                tac_one = ex["win_tactic"].replace("\n", "\n    ")
                ex_lines.append(f"- Goal `{ex['goal'][:120]}` proved by:\n    {tac_one[:220]}")
            parts.append("\n".join(ex_lines))

    # Round 2 additions (strictly differentiated by arm!)
    if round_idx == 2:
        if arm == "N0_PlainPassK":
            parts.append(
                f"Generate {k_cands} fresh, diverse Lean 4 tactic proof candidates exploring different strategies "
                "(e.g. direct `simp`/`grind`/`omega`, structural `cases`/`rcases`/`ext`, or term-level `exact`)."
            )
        elif arm in ("N1_ErrorRetry", "N2_RAG_Continual"):
            fb_lines = ["Previous Round-1 attempts FAILED with these Lean 4.35.0 compiler errors:"]
            for idx_f, rec in enumerate(round1_failures[:4], 1):
                err_short = _extract_concise_lean_errors(rec.get("raw_out", ""), max_chars=240)
                fb_lines.append(f"Attempt {idx_f}:\n```lean4\n{rec['tactic'][:220]}\n```\nLean error:\n```\n{err_short}\n```")
            parts.append("\n".join(fb_lines))
            parts.append(f"Fix the errors above and produce {k_cands} diverse corrected tactic bodies.")
        elif arm == "N3_Hegel_Bidirectional":
            ba = backward_analysis or {}
            bc_lines: List[str] = ["=== BACKWARD CONSTRAINT CARVING (Hegel Min-Cut Feedback from Round 1) ==="]
            if ba.get("forbidden_consts"):
                bc_lines.append(
                    "FORBIDDEN NONEXISTENT CONSTANTS (do NOT reference these — Lean confirmed they do not exist): "
                    + ", ".join(f"`{c}`" for c in ba["forbidden_consts"])
                )
            if ba.get("forbidden_tactics"):
                bc_lines.append(
                    "FORBIDDEN/INVALID TACTICS: " + ", ".join(f"`{t}`" for t in ba["forbidden_tactics"])
                )
            if ba.get("carved_dead_ends"):
                bc_lines.append("CARVED DEAD-END PATHS (prune these directions, do NOT repeat):")
                for de in ba["carved_dead_ends"]:
                    bc_lines.append(f"  * {de}")

            best_cut = ba.get("best_cut")
            if best_cut is not None:
                rg = best_cut["residual_goal"]
                r_hyps = "\n".join(f"{vn} : {vt}" for vn, vt in rg.get("hyps", [])[:12])
                bc_lines.append(
                    f"BEST PARTIAL PROGRESS CUT-POINT ({best_cut['source']}, {best_cut['n_residual_goals']} surviving subgoal(s), "
                    f"Min-Cut coupling={best_cut['coupling']}):\n"
                    f"Compiling prefix (`V_frozen`):\n```lean4\n{best_cut['prefix'][:260]}\n```\n"
                    f"Exact surviving residual goal (`V_editable`) to close:\n```\n{r_hyps}\n⊢ {rg.get('goal', '')}\n```"
                )
            else:
                # Include concise summary of failed Round-1 attempts so N3 never loses error info vs N1/N2!
                for idx_f, rec in enumerate(round1_failures[:4], 1):
                    err_short = _extract_concise_lean_errors(rec.get("raw_out", ""), max_chars=200)
                    bc_lines.append(f"Failed R1 #{idx_f}: `{rec['tactic'][:140]}` -> {err_short}")

            if ba.get("residual_bridges"):
                bc_lines.append(
                    "RESIDUAL-TARGETED CARRIER BRIDGES (for `V_editable`): "
                    + ", ".join(f"`{b}`" for b in ba["residual_bridges"])
                )
            if ba.get("residual_carrier_thms"):
                bc_lines.append("RESIDUAL-TARGETED CARRIER LEMMAS:")
                for ct in ba["residual_carrier_thms"]:
                    bc_lines.append(f"  * `{ct['name']}` : {ct['body'][:130]}")
            if ba.get("residual_lemmas"):
                bc_lines.append("RESIDUAL-TARGETED UPSTREAM LEMMAS (retrieved specifically for the surviving goal above):")
                for rl in ba["residual_lemmas"]:
                    bc_lines.append(f"  * `{rl['name']}` : {rl['body'][:140]}")
            parts.append("\n".join(bc_lines))
            parts.append(
                f"Using the carved constraints and residual goal above, produce {k_cands} diverse tactic bodies: "
                "at least 2 extending/repairing the compiling prefix on `V_editable` using the residual lemmas, "
                "and at least 2 exploring cleanly alternative carrier/unfolding strategies avoiding all carved dead-ends."
            )
    else:
        parts.append(f"Produce {k_cands} diverse tactic bodies (JSON `candidates`) that close the goal cleanly in Lean 4.35.0.")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# 4. Single-Stream Execution + Fail-Closed Checkpoint Validator
# ---------------------------------------------------------------------------

def _track2_ckpt_path(exp_dir: Path, label: str, arm: str) -> Path:
    return exp_dir / f"{label}__{arm}.json"


def validate_track2_checkpoint(
    payload: dict,
    *,
    expected_sha: str,
    expected_config: dict,
    mod_spec: dict,
    expected_arm: str,
) -> Tuple[bool, str]:
    """Unified fail-closed validator enforced identically on commit, resume, AND analysis."""
    if not isinstance(payload, dict):
        return False, "payload_not_dict"
    if payload.get("manifest_sha256") != expected_sha:
        return False, "manifest_sha256_mismatch"
    if payload.get("family") != mod_spec["family"]:
        return False, "family_mismatch"
    if payload.get("label") != mod_spec["label"]:
        return False, "label_mismatch"
    if payload.get("module") != mod_spec["module"]:
        return False, "module_mismatch"
    if payload.get("arm") != expected_arm:
        return False, "arm_mismatch"
    if payload.get("config") != expected_config:
        return False, "config_mismatch"

    t2_indices = mod_spec.get("track2_neural_panel_indices") or []
    targets = mod_spec.get("targets") or []
    expected_fqs = [targets[idx]["fq_name"] for idx in t2_indices]
    expected_n = len(expected_fqs)
    if expected_n == 0:
        return False, "empty_track2_panel"
    if payload.get("n") != expected_n:
        return False, "n_mismatch"

    per_thm = payload.get("per_theorem")
    if not isinstance(per_thm, list) or len(per_thm) != expected_n:
        return False, "per_theorem_len_mismatch"
    actual_fqs = [r.get("fq_name") for r in per_thm if isinstance(r, dict)]
    if actual_fqs != expected_fqs:
        return False, "target_order_fq_mismatch"

    max_rounds = int(expected_config["max_rounds"])
    k_per_round = int(expected_config["k_per_round"])
    max_cands = max_rounds * k_per_round

    row_solved = 0
    for idx_r, r in enumerate(per_thm):
        if type(r.get("solved")) is not bool:
            return False, f"row_{idx_r}_solved_not_bool"
        for ik in ("llm_calls", "candidates_generated", "candidates_verified", "input_tokens", "cached_input_tokens", "output_tokens"):
            v = r.get(ik)
            if type(v) is not int or v < 0:
                return False, f"row_{idx_r}_bad_{ik}"
        if r["llm_calls"] > max_rounds:
            return False, f"row_{idx_r}_llm_calls_overrun({r['llm_calls']}>{max_rounds})"
        if r["candidates_generated"] > max_cands:
            return False, f"row_{idx_r}_cands_overrun({r['candidates_generated']}>{max_cands})"
        if r["candidates_verified"] > max_cands:
            return False, f"row_{idx_r}_verified_overrun({r['candidates_verified']}>{max_cands})"
        for fk in ("llm_wall_ms", "lean_wall_ms", "total_wall_ms"):
            fv = r.get(fk)
            if not isinstance(fv, (int, float)) or isinstance(fv, bool) or (not math.isfinite(fv)) or fv < 0:
                return False, f"row_{idx_r}_bad_{fk}"
        if r["solved"]:
            row_solved += 1
            if not isinstance(r.get("win_tactic"), str) or not r["win_tactic"].strip():
                return False, f"row_{idx_r}_missing_win_tactic"
            ax = r.get("win_axioms")
            if not isinstance(ax, list) or any(a not in ALLOWED_TRUST_AXIOMS for a in ax):
                return False, f"row_{idx_r}_bad_win_axioms"

    if payload.get("solved") != row_solved:
        return False, f"solved_count_mismatch({payload.get('solved')}!={row_solved})"

    rep = payload.get("replay_certified")
    if not isinstance(rep, dict):
        return False, "missing_replay_certified"
    if not (
        rep.get("ok") is True
        and rep.get("has_axiom_decl") is False
        and rep.get("timed_out") is False
        and rep.get("rc") == 0
        and rep.get("replayed_count") == row_solved
        and rep.get("expected_count") == row_solved
        and not rep.get("bad_axioms")
    ):
        return False, f"replay_failed:{rep}"

    return True, "ok"


def run_single_track2_stream(
    *,
    mod_spec: dict,
    manifest_sha: str,
    arm: str,
    proposer: CodexTacticProposer,
    config: dict,
    prepared_module_ctx: Optional[dict] = None,
) -> dict:
    """Execute ONE `(module, arm)` Track-2 neural stream with fresh Lean pool & standalone replay certification."""
    if arm not in TRACK2_ARMS:
        raise ValueError(f"Unknown Track-2 arm: {arm}")

    rel_path = mod_spec["module"]
    extra_imports = list(mod_spec["extra_imports"])
    max_rounds = int(config["max_rounds"])
    k_per_round = int(config["k_per_round"])
    lean_timeout_s = float(config["lean_timeout_s"])
    n_lean_workers = int(config["lean_workers"])

    if prepared_module_ctx is not None:
        meta = prepared_module_ctx["meta"]
        target_rows = prepared_module_ctx["target_rows"]
        init_states = prepared_module_ctx["init_states"]
        type_info = prepared_module_ctx["type_info"]
        upstream_idx = prepared_module_ctx["upstream_idx"]
    else:
        meta, all_cands = parse_file_preamble_and_theorems(rel_path, max_cands=200)
        by_fq = {r["fq_name"]: r for r in all_cands}
        t2_indices = mod_spec["track2_neural_panel_indices"]
        target_rows = []
        for idx in t2_indices:
            fq = mod_spec["targets"][idx]["fq_name"]
            if fq not in by_fq:
                raise RuntimeError(f"FAIL-CLOSED missing target {fq} in {rel_path}")
            target_rows.append(by_fq[fq])
        raw_sts = [get_initial_state(meta, extra_imports, r)[0] for r in target_rows]
        type_info = reflect_types_and_relations(meta, extra_imports, raw_sts)
        init_states = [get_initial_state(meta, extra_imports, r, type_info=type_info)[0] for r in target_rows]
        upstream_idx = UpstreamDAGIndex(rel_path, meta["imports"], max_depth=4, max_files=80)

    prefix_hdr = "\n".join(build_header(meta, extra_imports)) + "\n"
    lib = ContinualTheoremLibrary()
    wormholes = CarrierWormholeEngine(type_info, upstream_idx)
    verified_exemplars: List[dict] = []
    accepted_pairs: List[Tuple[dict, str]] = []
    per_theorem: List[dict] = []

    use_continual_env = arm in ("N2_RAG_Continual", "N3_Hegel_Bidirectional")

    t_stream0 = time.perf_counter()
    with LeanVerifierBackend(mode="persistent", n_workers=n_lean_workers) as backend:
        backend.warmup_prefix(prefix_hdr)

        for row, st in zip(target_rows, init_states):
            t_thm0 = time.perf_counter()
            llm_calls = 0
            cands_gen = 0
            cands_ver = 0
            in_tok = cached_tok = out_tok = 0
            llm_wall_ms = 0.0
            lean_wall_ms = 0.0
            solved = False
            solved_round = 0
            win_tactic: Optional[str] = None
            win_strategy: Optional[str] = None
            win_axioms: List[str] = []
            round_logs: List[dict] = []
            round1_failures: List[dict] = []
            backward_analysis: Optional[dict] = None
            proved_decls_snap = list(lib.proved_decls) if use_continual_env else []

            for rnd in range(1, max_rounds + 1):
                if rnd == 2 and arm == "N3_Hegel_Bidirectional" and round1_failures:
                    t_ba0 = time.perf_counter()
                    backward_analysis = analyze_round1_backward_constraints(
                        meta=meta,
                        extra_imports=extra_imports,
                        row=row,
                        init_state=st,
                        round1_failures=round1_failures,
                        proved_decls=proved_decls_snap,
                        type_info=type_info,
                        upstream_idx=upstream_idx,
                        wormholes=wormholes,
                        backend=backend,
                    )
                    lean_wall_ms += (time.perf_counter() - t_ba0) * 1e3

                prompt = build_arm_prompt(
                    arm=arm,
                    round_idx=rnd,
                    k_cands=k_per_round,
                    meta=meta,
                    extra_imports=extra_imports,
                    row=row,
                    state=st,
                    type_info=type_info,
                    upstream_idx=upstream_idx,
                    lib=lib,
                    wormholes=wormholes,
                    verified_exemplars=verified_exemplars,
                    round1_failures=round1_failures,
                    backward_analysis=backward_analysis,
                )

                hdr_names = (row["clean_name"], row["name"], row.get("short_name", ""))
                resp = proposer.propose(prompt, k=k_per_round, allowed_header_names=hdr_names)
                llm_calls += 1
                llm_wall_ms += float(resp["wall_ms"])
                in_tok += int(resp["input_tokens"])
                cached_tok += int(resp["cached_input_tokens"])
                out_tok += int(resp["output_tokens"])
                cands = resp["candidates"]
                cands_gen += len(cands)

                # Verify all candidates in this round in parallel using persistent Lean pool!
                t_l0 = time.perf_counter()
                ver_results: List[Tuple[int, dict, bool, float, str, bool, List[str]]] = []
                if cands:
                    def _check_one(pos: int, item: dict):
                        ok_v, dt_v, out_v, to_v, ax_v = backend.check_tactic_verified(
                            meta, extra_imports, row, item["tactic"],
                            proved_decls=proved_decls_snap,
                            timeout_s=lean_timeout_s,
                            allowed_axioms=ALLOWED_TRUST_AXIOMS,
                        )
                        return pos, item, ok_v, dt_v, out_v, to_v, ax_v

                    with ThreadPoolExecutor(max_workers=min(n_lean_workers, len(cands))) as ex:
                        futs = [ex.submit(_check_one, pos, it) for pos, it in enumerate(cands)]
                        ver_results = [f.result() for f in futs]
                    ver_results.sort(key=lambda x: x[0])
                lean_wall_ms += (time.perf_counter() - t_l0) * 1e3
                cands_ver += len(ver_results)

                rnd_attempts_log: List[dict] = []
                for pos, item, ok_v, dt_v, out_v, to_v, ax_v in ver_results:
                    if ok_v and not solved:
                        solved = True
                        solved_round = rnd
                        win_tactic = item["tactic"]
                        win_strategy = item["strategy"]
                        win_axioms = list(ax_v)
                    elif not ok_v:
                        if rnd == 1:
                            round1_failures.append({
                                "strategy": item["strategy"],
                                "tactic": item["tactic"],
                                "raw_out": out_v,
                                "timed_out": to_v,
                            })
                    rnd_attempts_log.append({
                        "pos": pos,
                        "strategy": item["strategy"][:80],
                        "tactic": item["tactic"][:240],
                        "ok": bool(ok_v),
                        "timed_out": bool(to_v),
                        "lean_ms": round(dt_v, 2),
                        "err_head": "" if ok_v else _extract_concise_lean_errors(out_v, max_chars=180),
                    })

                round_logs.append({
                    "round": rnd,
                    "llm_ok": bool(resp["ok"]),
                    "llm_error": str(resp.get("error", ""))[:180],
                    "prompt_chars": int(resp.get("prompt_chars", len(prompt))),
                    "llm_wall_ms": round(float(resp["wall_ms"]), 2),
                    "in_tok": int(resp["input_tokens"]),
                    "cached_tok": int(resp["cached_input_tokens"]),
                    "out_tok": int(resp["output_tokens"]),
                    "rejected_count": len(resp.get("rejected", [])),
                    "attempts": rnd_attempts_log,
                    "backward_summary": (
                        {
                            "forbidden_consts": backward_analysis.get("forbidden_consts", []),
                            "forbidden_tactics": backward_analysis.get("forbidden_tactics", []),
                            "carved_count": len(backward_analysis.get("carved_dead_ends", [])),
                            "cut_source": (backward_analysis.get("best_cut") or {}).get("source"),
                            "residual_lemmas": [x["name"] for x in backward_analysis.get("residual_lemmas", [])],
                            "residual_bridges": backward_analysis.get("residual_bridges", []),
                        }
                        if rnd == 2 and backward_analysis is not None
                        else None
                    ),
                })

                if solved:
                    break

            total_wall_ms = (time.perf_counter() - t_thm0) * 1e3
            if solved and win_tactic is not None:
                accepted_pairs.append((row, win_tactic))
                if use_continual_env:
                    lib.add_verified(row, st, win_tactic)
                if arm == "N3_Hegel_Bidirectional":
                    verified_exemplars.append({
                        "orig_name": row["name"],
                        "clean_name": row["clean_name"],
                        "goal": st.get("goal", ""),
                        "primary_head": st.get("primary_head", ""),
                        "data_types": set(st.get("data_types", {}).values()),
                        "tokens": tokenize_lean_expr(st.get("goal", "") + " " + " ".join(vt for _, vt in st.get("hyps", []))),
                        "win_tactic": win_tactic,
                    })

            per_theorem.append({
                "name": row["name"],
                "fq_name": row["fq_name"],
                "clean_name": row["clean_name"],
                "solved": solved,
                "solved_round": solved_round,
                "win_tactic": win_tactic,
                "win_strategy": win_strategy,
                "win_axioms": win_axioms,
                "llm_calls": llm_calls,
                "candidates_generated": cands_gen,
                "candidates_verified": cands_ver,
                "input_tokens": in_tok,
                "cached_input_tokens": cached_tok,
                "output_tokens": out_tok,
                "llm_wall_ms": round(llm_wall_ms, 2),
                "lean_wall_ms": round(lean_wall_ms, 2),
                "total_wall_ms": round(total_wall_ms, 2),
                "rounds": round_logs,
            })

    # MANDATORY G0: Standalone Clean-Environment End-to-End Replay Certifier (FAIL-CLOSED!)
    replay = certify_full_arm_replay(meta, extra_imports, accepted_pairs, allowed_axioms=ALLOWED_TRUST_AXIOMS, timeout_s=90.0)
    if not replay.get("ok"):
        raise RuntimeError(
            f"FAIL-CLOSED G0 REPLAY CERTIFIER FAILED for Track-2 {mod_spec['label']}/{arm}: {replay}"
        )

    solved_n = sum(1 for r in per_theorem if r["solved"])
    return {
        "schema_version": "track2_neural_v1",
        "manifest_sha256": manifest_sha,
        "family": mod_spec["family"],
        "label": mod_spec["label"],
        "module": rel_path,
        "arm": arm,
        "config": dict(config),
        "n": len(per_theorem),
        "solved": solved_n,
        "rate": round(solved_n / max(1, len(per_theorem)), 4),
        "solved_round1": sum(1 for r in per_theorem if r["solved_round"] == 1),
        "solved_round2": sum(1 for r in per_theorem if r["solved_round"] == 2),
        "total_llm_calls": sum(r["llm_calls"] for r in per_theorem),
        "total_input_tokens": sum(r["input_tokens"] for r in per_theorem),
        "total_cached_tokens": sum(r["cached_input_tokens"] for r in per_theorem),
        "total_output_tokens": sum(r["output_tokens"] for r in per_theorem),
        "stream_wall_s": round(time.perf_counter() - t_stream0, 2),
        "replay_certified": replay,
        "per_theorem": per_theorem,
    }


def prepare_module_context(mod_spec: dict) -> dict:
    """Prepare shared read-only Lean reflection + upstream DAG context ONCE per module across all 4 arms."""
    rel_path = mod_spec["module"]
    extra_imports = list(mod_spec["extra_imports"])
    meta, all_cands = parse_file_preamble_and_theorems(rel_path, max_cands=200)
    by_fq = {r["fq_name"]: r for r in all_cands}
    t2_indices = mod_spec["track2_neural_panel_indices"]
    target_rows = []
    for idx in t2_indices:
        fq = mod_spec["targets"][idx]["fq_name"]
        if fq not in by_fq:
            raise RuntimeError(f"FAIL-CLOSED missing target {fq} in {rel_path}")
        target_rows.append(by_fq[fq])
    with ThreadPoolExecutor(max_workers=5) as ex:
        raw_sts = [st for st, _ in ex.map(lambda r: get_initial_state(meta, extra_imports, r), target_rows)]
    type_info = reflect_types_and_relations(meta, extra_imports, raw_sts)
    with ThreadPoolExecutor(max_workers=5) as ex:
        init_states = [st for st, _ in ex.map(lambda r: get_initial_state(meta, extra_imports, r, type_info=type_info), target_rows)]
    upstream_idx = UpstreamDAGIndex(rel_path, meta["imports"], max_depth=4, max_files=80)
    return {
        "meta": meta,
        "target_rows": target_rows,
        "init_states": init_states,
        "type_info": type_info,
        "upstream_idx": upstream_idx,
    }


# ---------------------------------------------------------------------------
# 5. Exact Rational 20-Module-Cluster Bootstrap Analyzer & Route A Gate Verdict
# ---------------------------------------------------------------------------

def analyze_track2_experiment(
    manifest: dict,
    exp_dir: Path,
    arms: Sequence[str],
    expected_config: dict,
    n_boot: int = 20000,
) -> dict:
    if len(set(arms)) != len(arms):
        raise RuntimeError(f"FAIL-CLOSED duplicate arms: {arms}")

    modules = manifest["modules"]
    expected_sha = manifest["manifest_sha256"]
    fam_to_mods: Dict[str, List[str]] = defaultdict(list)
    for m in modules:
        fam_to_mods[m["family"]].append(m["label"])

    data: Dict[Tuple[str, str], dict] = {}
    invalid: List[str] = []
    total_cells = 0
    for m in modules:
        lb = m["label"]
        for a in arms:
            total_cells += 1
            cp = _track2_ckpt_path(exp_dir, lb, a)
            if not cp.exists():
                invalid.append(f"{lb}/{a}:missing")
                continue
            try:
                d = json.loads(cp.read_text(encoding="utf-8"))
            except Exception as exc:
                invalid.append(f"{lb}/{a}:json_err({exc})")
                continue
            ok, reason = validate_track2_checkpoint(
                d, expected_sha=expected_sha, expected_config=expected_config, mod_spec=m, expected_arm=a
            )
            if not ok:
                invalid.append(f"{lb}/{a}:{reason}")
                continue
            data[(lb, a)] = d

    if invalid:
        raise RuntimeError(
            f"FAIL-CLOSED Track-2 analysis rejected {len(invalid)}/{total_cells} invalid/missing checkpoints "
            f"(first 5: {invalid[:5]})"
        )

    mod_rate: Dict[str, Dict[str, Fraction]] = {a: {} for a in arms}
    fam_rate: Dict[str, Dict[str, Fraction]] = {a: {} for a in arms}
    arm_summary: Dict[str, dict] = {}

    for a in arms:
        tot_s = tot_n = tot_r1 = tot_r2 = 0
        tot_calls = tot_in = tot_cached = tot_out = 0
        tot_llm_ms = tot_lean_ms = tot_wall_ms = 0.0
        strata = {
            "never_exposed_in_dev": [0, 0],
            "strict_unseen_carrier": [0, 0],
            "shared_dev_carrier": [0, 0],
        }
        for m in modules:
            lb = m["label"]
            d = data[(lb, a)]
            rows_m = d["per_theorem"]
            s_m = sum(1 for r in rows_m if r["solved"])
            n_m = len(rows_m)
            mod_rate[a][lb] = Fraction(s_m, n_m)
            tot_s += s_m
            tot_n += n_m
            tot_r1 += sum(1 for r in rows_m if r["solved_round"] == 1)
            tot_r2 += sum(1 for r in rows_m if r["solved_round"] == 2)
            tot_calls += sum(r["llm_calls"] for r in rows_m)
            tot_in += sum(r["input_tokens"] for r in rows_m)
            tot_cached += sum(r["cached_input_tokens"] for r in rows_m)
            tot_out += sum(r["output_tokens"] for r in rows_m)
            tot_llm_ms += sum(float(r["llm_wall_ms"]) for r in rows_m)
            tot_lean_ms += sum(float(r["lean_wall_ms"]) for r in rows_m)
            tot_wall_ms += sum(float(r["total_wall_ms"]) for r in rows_m)

            t_by_fq = {t["fq_name"]: t for t in m["targets"]}
            for r in rows_m:
                sv = int(r["solved"])
                tm = t_by_fq[r["fq_name"]]
                if tm.get("never_exposed_in_dev"):
                    strata["never_exposed_in_dev"][0] += sv
                    strata["never_exposed_in_dev"][1] += 1
                if tm.get("touches_dev_carrier_type"):
                    strata["shared_dev_carrier"][0] += sv
                    strata["shared_dev_carrier"][1] += 1
                else:
                    strata["strict_unseen_carrier"][0] += sv
                    strata["strict_unseen_carrier"][1] += 1

        for f, mlist in sorted(fam_to_mods.items()):
            fam_rate[a][f] = sum((mod_rate[a][lb] for lb in mlist), Fraction(0, 1)) / len(mlist)

        arm_summary[a] = {
            "solve_rate": round(tot_s / max(1, tot_n), 4),
            "_raw_solve_rate": Fraction(tot_s, max(1, tot_n)),
            "solved_total": tot_s,
            "target_total": tot_n,
            "solved_round1": tot_r1,
            "solved_round2": tot_r2,
            "mean_llm_calls": round(tot_calls / max(1, tot_n), 3),
            "total_llm_calls": tot_calls,
            "total_input_tokens": tot_in,
            "total_cached_tokens": tot_cached,
            "total_output_tokens": tot_out,
            "mean_llm_wall_ms": round(tot_llm_ms / max(1, tot_n), 1),
            "mean_lean_wall_ms": round(tot_lean_ms / max(1, tot_n), 1),
            "mean_total_wall_ms": round(tot_wall_ms / max(1, tot_n), 1),
            "by_family": {f: round(float(v), 4) for f, v in fam_rate[a].items()},
            "by_module": {lb: round(float(mod_rate[a][lb]), 4) for lb in sorted(mod_rate[a])},
            "strata": {
                k: {"rate": round(v[0] / max(1, v[1]), 4), "solved": v[0], "n": v[1]}
                for k, v in strata.items()
            },
        }

    # Fixed 4-contrast exact rational cluster bootstrap + Holm-Bonferroni + Bonferroni Simultaneous 95% CIs
    m_hyp = len(TRACK2_FIXED_CONTRASTS)
    alpha_sim = 0.05 / m_hyp
    comp_specs = [(cid, a, b) for cid, a, b in TRACK2_FIXED_CONTRASTS if a in arms and b in arms]
    raw_comps = []
    for cid, a, b in comp_specs:
        bs_strat = _paired_cluster_bootstrap_exact(fam_to_mods, mod_rate[a], mod_rate[b], n_boot=n_boot, stratified=True)
        bs_unstrat = _paired_cluster_bootstrap_exact(fam_to_mods, mod_rate[a], mod_rate[b], n_boot=n_boot, stratified=False)
        lofo_raw = {
            drop_f: Fraction(100, 1) * sum(
                (mod_rate[a][m["label"]] - mod_rate[b][m["label"]] for m in modules if m["family"] != drop_f),
                Fraction(0, 1),
            ) / sum(1 for m in modules if m["family"] != drop_f)
            for drop_f in sorted(fam_to_mods)
        }
        fam_d_raw = {f: Fraction(100, 1) * (fam_rate[a][f] - fam_rate[b][f]) for f in sorted(fam_to_mods)}
        b_ints = bs_strat["boot_ints"]
        sd = bs_strat["scale_denom"]
        sim_lo = Fraction(100, 1) * Fraction(b_ints[int((alpha_sim / 2.0) * len(b_ints))], sd)
        sim_hi = Fraction(100, 1) * Fraction(b_ints[min(len(b_ints) - 1, int((1.0 - alpha_sim / 2.0) * len(b_ints)))], sd)
        raw_comps.append({
            "contrast_id": cid, "arm_a": a, "arm_b": b,
            "delta_pp_raw": Fraction(100, 1) * bs_strat["point"],
            "ci95_lo_raw": Fraction(100, 1) * bs_strat["ci95_lo"],
            "ci95_hi_raw": Fraction(100, 1) * bs_strat["ci95_hi"],
            "sim_lo_raw": sim_lo, "sim_hi_raw": sim_hi,
            "unstrat_lo_raw": Fraction(100, 1) * bs_unstrat["ci95_lo"],
            "unstrat_hi_raw": Fraction(100, 1) * bs_unstrat["ci95_hi"],
            "p_raw": bs_strat["p_two_sided"],
            "fam_deltas_raw": fam_d_raw,
            "lofo_raw": lofo_raw,
        })

    # Holm-Bonferroni adjustment
    order = sorted(range(len(raw_comps)), key=lambda i: raw_comps[i]["p_raw"])
    p_holm_map: Dict[int, float] = {}
    running_max = 0.0
    for rank, idx_c in enumerate(order):
        adj = min(1.0, raw_comps[idx_c]["p_raw"] * (m_hyp - rank))
        running_max = max(running_max, adj)
        p_holm_map[idx_c] = running_max

    comparisons: Dict[str, dict] = {}
    for idx_c, rc in enumerate(raw_comps):
        cid = rc["contrast_id"]
        comparisons[cid] = {
            "arm_a": rc["arm_a"], "arm_b": rc["arm_b"],
            "delta_pp": round(float(rc["delta_pp_raw"]), 2),
            "ci95_strat_pp": [round(float(rc["ci95_lo_raw"]), 2), round(float(rc["ci95_hi_raw"]), 2)],
            "simul_ci95_bonf_pp": [round(float(rc["sim_lo_raw"]), 2), round(float(rc["sim_hi_raw"]), 2)],
            "ci95_unstrat_pp": [round(float(rc["unstrat_lo_raw"]), 2), round(float(rc["unstrat_hi_raw"]), 2)],
            "p_two_sided": round(rc["p_raw"], 5),
            "p_holm": round(p_holm_map[idx_c], 5),
            "family_deltas_pp": {f: round(float(v), 2) for f, v in rc["fam_deltas_raw"].items()},
            "families_positive": sum(1 for v in rc["fam_deltas_raw"].values() if v > 0),
            "min_family_delta_pp": round(float(min(rc["fam_deltas_raw"].values())), 2),
            "lofo_pp": {f: round(float(v), 2) for f, v in rc["lofo_raw"].items()},
            "lofo_all_positive": all(v > 0 for v in rc["lofo_raw"].values()),
            "_raw": rc,
        }

    # Optional Hybrid Analysis with frozen Stage 2B Symbolic `CTMR_Flat` (source ordering, same 100 Track-2 targets!)
    hybrid_summary: Optional[dict] = None
    if STAGE2B_PRIMARY_DIR.is_dir() and "N3_Hegel_Bidirectional" in arms:
        sym_solved_set: Set[Tuple[str, str]] = set()
        sym_found = 0
        for m in modules:
            lb = m["label"]
            sp = STAGE2B_PRIMARY_DIR / f"{lb}__source__CTMR_Flat.json"
            if sp.is_file():
                sym_found += 1
                sd = json.loads(sp.read_text(encoding="utf-8"))
                for r in sd.get("per_theorem", []):
                    if r.get("solved"):
                        sym_solved_set.add((lb, r["fq_name"]))
        if sym_found == len(modules):
            t2_pairs = [(m["label"], m["targets"][idx]["fq_name"]) for m in modules for idx in m["track2_neural_panel_indices"]]
            sym_on_t2 = sum(1 for pair in t2_pairs if pair in sym_solved_set)
            hyb_by_arm: Dict[str, dict] = {}
            for a in arms:
                n_set = {(m["label"], r["fq_name"]) for m in modules for r in data[(m["label"], a)]["per_theorem"] if r["solved"]}
                union_n = sum(1 for pair in t2_pairs if (pair in sym_solved_set) or (pair in n_set))
                neural_only = sum(1 for pair in t2_pairs if (pair not in sym_solved_set) and (pair in n_set))
                hyb_by_arm[a] = {
                    "union_solved": union_n,
                    "union_rate": round(union_n / max(1, len(t2_pairs)), 4),
                    "delta_over_symbolic_pp": round((union_n - sym_on_t2) * 100.0 / max(1, len(t2_pairs)), 2),
                    "unique_neural_rescues": neural_only,
                }
            hybrid_summary = {
                "symbolic_arm": "CTMR_Flat(source,wall_only_5s)",
                "symbolic_solved_on_track2": sym_on_t2,
                "symbolic_rate_on_track2": round(sym_on_t2 / max(1, len(t2_pairs)), 4),
                "by_neural_arm": hyb_by_arm,
            }

    # Route A Pass/Fail Gate Evaluation (exact rational comparisons — ZERO IEEE-754 boundary bugs!)
    full_arms_ok = set(arms) == set(TRACK2_ARMS)
    gates: Dict[str, Any] = {"G0_integrity_and_replay": "PASS", "full_arms_complete": full_arms_ok}
    if full_arms_ok:
        c_n2 = comparisons["N3_vs_N2_RAG_Continual"]["_raw"]
        c_n1 = comparisons["N3_vs_N1_ErrorRetry"]["_raw"]
        c_n0 = comparisons["N3_vs_N0_PlainPassK"]["_raw"]
        beat_all_5pp = (
            c_n2["delta_pp_raw"] >= Fraction(5, 1)
            and c_n1["delta_pp_raw"] >= Fraction(5, 1)
            and c_n0["delta_pp_raw"] >= Fraction(5, 1)
        )
        n2_ci_pos = c_n2["sim_lo_raw"] > 0
        fam_pos_cnt = sum(1 for v in c_n2["fam_deltas_raw"].values() if v > 0)
        gates["G1_beat_all_baselines_5pp"] = "PASS" if beat_all_5pp else "FAIL"
        gates["G2_N3_vs_N2_simul_CI_positive"] = "PASS" if n2_ci_pos else "FAIL"
        gates["G3_family_breadth_ge_4_of_5"] = "PASS" if fam_pos_cnt >= 4 else "FAIL"
        gates["ROUTE_A_OVERALL"] = "PASS" if (beat_all_5pp and n2_ci_pos and fam_pos_cnt >= 4) else "FAIL"
    else:
        gates["ROUTE_A_OVERALL"] = "INCOMPLETE_ARM_SET"

    # Strip non-JSON Fraction helpers before returning
    for a in arm_summary:
        arm_summary[a].pop("_raw_solve_rate", None)
    for cid in comparisons:
        comparisons[cid].pop("_raw", None)

    return {
        "schema_version": "track2_neural_summary_v1",
        "manifest_sha256": expected_sha,
        "config": dict(expected_config),
        "arms": list(arms),
        "n_boot": int(n_boot),
        "valid_checkpoints": len(data),
        "total_checkpoints": total_cells,
        "arm_summary": arm_summary,
        "comparisons": comparisons,
        "hybrid_with_stage2b_symbolic": hybrid_summary,
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# 6. Dev-Only Smoke Runner (ZERO Holdout Touch!) & Main CLI
# ---------------------------------------------------------------------------

def run_dev_smoke(model: str, effort: str, k_per_round: int, max_rounds: int, n_per_mod: int, llm_timeout_s: int) -> None:
    """Run all 4 Track-2 arms on Dev modules ONLY (`Array_Lemmas` + `List_Sort`), 1 CLI thread."""
    dev_specs = [
        ("Array_Lemmas", "Init/Data/Array/Lemmas.lean"),
        ("List_Sort", "Init/Data/List/Sort/Lemmas.lean"),
    ]
    proposer = CodexTacticProposer(model=model, effort=effort, timeout_s=llm_timeout_s, max_retries=2)
    cfg = {
        "model": model, "effort": effort, "max_rounds": max_rounds,
        "k_per_round": k_per_round, "lean_timeout_s": 4.0, "lean_workers": 4,
    }
    totals = {a: [0, 0, 0, 0] for a in TRACK2_ARMS}  # [solved, n, calls, out_tok]

    for label, rel in dev_specs:
        meta, cands = parse_file_preamble_and_theorems(rel, max_cands=60)
        extra_imports, aud = select_safe_extra_imports(meta, cands)
        # Pick evenly spaced Dev theorems so difficulty is genuinely mixed
        elig = aud["eligible_rows"]
        step = max(1, len(elig) // max(1, n_per_mod))
        picked = [elig[min(len(elig) - 1, i * step)] for i in range(n_per_mod)]
        raw_sts = [get_initial_state(meta, extra_imports, r)[0] for r in picked]
        ti = reflect_types_and_relations(meta, extra_imports, raw_sts)
        sts = [get_initial_state(meta, extra_imports, r, type_info=ti)[0] for r in picked]
        uidx = UpstreamDAGIndex(rel, meta["imports"], max_depth=4, max_files=80)
        mod_spec = {
            "family": "Dev", "label": label, "module": rel, "extra_imports": extra_imports,
            "track2_neural_panel_indices": list(range(len(picked))),
            "targets": [{"fq_name": r["fq_name"]} for r in picked],
        }
        prep = {"meta": meta, "target_rows": picked, "init_states": sts, "type_info": ti, "upstream_idx": uidx}
        print(f"\n=== DEV SMOKE: {label} (N={len(picked)}) ===", flush=True)
        for arm in TRACK2_ARMS:
            res = run_single_track2_stream(
                mod_spec=mod_spec, manifest_sha="dev_smoke", arm=arm,
                proposer=proposer, config=cfg, prepared_module_ctx=prep,
            )
            totals[arm][0] += res["solved"]
            totals[arm][1] += res["n"]
            totals[arm][2] += res["total_llm_calls"]
            totals[arm][3] += res["total_output_tokens"]
            print(
                f"  {arm:24s} | solved={res['solved']}/{res['n']} (R1={res['solved_round1']}, R2={res['solved_round2']}) | "
                f"calls={res['total_llm_calls']} | out_tok={res['total_output_tokens']} | "
                f"wall={res['stream_wall_s']:.1f}s | replay={'OK' if res['replay_certified']['ok'] else 'FAIL'}",
                flush=True,
            )

    print("\n=== DEV SMOKE TOTALS (STRICTLY DEV ONLY) ===", flush=True)
    for arm in TRACK2_ARMS:
        s, n, cl, ot = totals[arm]
        print(f"  {arm:24s} | {s}/{n} ({s*100/max(1,n):5.1f}%) | calls={cl} | out_tok={ot}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Track-2 Neural High-Variance Prover × Hegel Bidirectional Runner")
    ap.add_argument("--dev-smoke", action="store_true", help="Run 4-arm smoke test strictly on Dev modules (NO Holdout!)")
    ap.add_argument("--dev-n", type=int, default=5, help="Theorems per Dev module in --dev-smoke")
    ap.add_argument("--exp-name", type=str, default="track2_luna_low_r2k4", help="Subdirectory under results_track2_neural")
    ap.add_argument("--model", type=str, default="gpt-6-luna")
    ap.add_argument("--effort", type=str, default="low")
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--k-per-round", type=int, default=4)
    ap.add_argument("--lean-timeout-s", type=float, default=4.0)
    ap.add_argument("--llm-timeout-s", type=int, default=0, help="Per-call Codex CLI timeout (0=auto: 240s for ultra/max/xhigh, 90s otherwise)")
    ap.add_argument("--lean-workers", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel (module, arm) streams (audit scale-safety if >=2!)")
    ap.add_argument("--arms", type=str, default=",".join(TRACK2_ARMS))
    ap.add_argument("--modules", type=str, default="", help="Optional comma-separated module labels")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()

    eff_llm_to = int(args.llm_timeout_s) if args.llm_timeout_s > 0 else (240 if args.effort in ("xhigh", "max", "ultra") else 90)

    if args.dev_smoke:
        run_dev_smoke(args.model, args.effort, args.k_per_round, args.max_rounds, args.dev_n, eff_llm_to)
        return

    manifest = load_verified_manifest(MANIFEST_PATH)
    expected_sha = manifest["manifest_sha256"]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in TRACK2_ARMS:
            raise ValueError(f"Unknown arm: {a}")
    mod_filter = {m.strip() for m in args.modules.split(",") if m.strip()}
    modules = [m for m in manifest["modules"] if (not mod_filter or m["label"] in mod_filter)]

    config = {
        "model": args.model,
        "effort": args.effort,
        "max_rounds": int(args.max_rounds),
        "k_per_round": int(args.k_per_round),
        "lean_timeout_s": float(args.lean_timeout_s),
        "lean_workers": int(args.lean_workers),
    }

    exp_dir = TRACK2_RESULTS_ROOT / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        proposer = CodexTacticProposer(model=args.model, effort=args.effort, timeout_s=eff_llm_to, max_retries=2)
        pending: List[Tuple[dict, str]] = []
        skipped = 0
        for m in modules:
            for a in arms:
                cp = _track2_ckpt_path(exp_dir, m["label"], a)
                if cp.exists():
                    try:
                        existing = json.loads(cp.read_text(encoding="utf-8"))
                        ok_v, _ = validate_track2_checkpoint(
                            existing, expected_sha=expected_sha, expected_config=config, mod_spec=m, expected_arm=a
                        )
                        if ok_v:
                            skipped += 1
                            continue
                    except Exception:
                        pass
                pending.append((m, a))

        print(
            f"[track2] exp={args.exp_name} | model={args.model}@{args.effort} | "
            f"pending={len(pending)} skipped_valid={skipped} | concurrency={args.concurrency}",
            flush=True,
        )

        # Prepare per-module read-only context once for modules that have pending arms
        needed_labels = {m["label"] for m, _ in pending}
        mod_ctxs: Dict[str, dict] = {}
        for m in modules:
            if m["label"] in needed_labels:
                mod_ctxs[m["label"]] = prepare_module_context(m)
        print(f"[track2] Prepared read-only Lean reflection & DAG context for {len(mod_ctxs)} modules.", flush=True)

        def _exec_cell(m_spec: dict, arm_nm: str) -> Tuple[str, str, dict]:
            res = run_single_track2_stream(
                mod_spec=m_spec,
                manifest_sha=expected_sha,
                arm=arm_nm,
                proposer=proposer,
                config=config,
                prepared_module_ctx=mod_ctxs[m_spec["label"]],
            )
            ok_v, reason = validate_track2_checkpoint(
                res, expected_sha=expected_sha, expected_config=config, mod_spec=m_spec, expected_arm=arm_nm
            )
            if not ok_v:
                raise RuntimeError(f"FAIL-CLOSED post-run validation failed for {m_spec['label']}/{arm_nm}: {reason}")
            cp = _track2_ckpt_path(exp_dir, m_spec["label"], arm_nm)
            tmp = cp.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cp)
            return m_spec["label"], arm_nm, res

        done_cnt = 0
        if args.concurrency <= 1:
            for m_spec, arm_nm in pending:
                lb, a, res = _exec_cell(m_spec, arm_nm)
                done_cnt += 1
                print(
                    f"  [{done_cnt:02d}/{len(pending):02d}] {lb:24s} {a:24s} | "
                    f"solved={res['solved']}/{res['n']} (R1={res['solved_round1']},R2={res['solved_round2']}) | "
                    f"calls={res['total_llm_calls']} | wall={res['stream_wall_s']:.1f}s | replay=OK",
                    flush=True,
                )
        else:
            with ThreadPoolExecutor(max_workers=int(args.concurrency)) as ex:
                fut_map = {ex.submit(_exec_cell, m_spec, arm_nm): (m_spec["label"], arm_nm) for m_spec, arm_nm in pending}
                for fut in as_completed(fut_map):
                    lb, a, res = fut.result()
                    done_cnt += 1
                    print(
                        f"  [{done_cnt:02d}/{len(pending):02d}] {lb:24s} {a:24s} | "
                        f"solved={res['solved']}/{res['n']} (R1={res['solved_round1']},R2={res['solved_round2']}) | "
                        f"calls={res['total_llm_calls']} | wall={res['stream_wall_s']:.1f}s | replay=OK",
                        flush=True,
                    )

    if not mod_filter:
        summary = analyze_track2_experiment(manifest, exp_dir, arms, config, n_boot=args.n_boot)
        out_p = exp_dir / "_TRACK2_SUMMARY.json"
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== TRACK-2 FROZEN 100-TARGET SUMMARY ===", flush=True)
        for a, s in summary["arm_summary"].items():
            print(
                f"  {a:24s} | {s['solve_rate']*100:5.2f}% ({s['solved_total']:3d}/{s['target_total']}) | "
                f"R1={s['solved_round1']:2d} R2={s['solved_round2']:2d} | calls={s['total_llm_calls']:3d} | "
                f"mean_wall={s['mean_total_wall_ms']/1000:.1f}s",
                flush=True,
            )
        print("\n=== TRACK-2 FIXED CONTRASTS (20-MODULE CLUSTER BOOTSTRAP) ===", flush=True)
        for cid, c in summary["comparisons"].items():
            print(
                f"  {cid:26s} | Δ={c['delta_pp']:+6.2f} pp | CI95={c['ci95_strat_pp']} | "
                f"SimulCI={c['simul_ci95_bonf_pp']} | p_holm={c['p_holm']:.4f} | "
                f"fams+={c['families_positive']}/5 | LOFO+={c['lofo_all_positive']}",
                flush=True,
            )
        if summary.get("hybrid_with_stage2b_symbolic"):
            hs = summary["hybrid_with_stage2b_symbolic"]
            print(f"\n=== HYBRID WITH STAGE-2B SYMBOLIC ({hs['symbolic_arm']}: {hs['symbolic_solved_on_track2']}/100) ===", flush=True)
            for a, hv in hs["by_neural_arm"].items():
                print(
                    f"  Symbolic ∪ {a:24s} | {hv['union_solved']:3d}/100 ({hv['union_rate']*100:5.1f}%) | "
                    f"+{hv['delta_over_symbolic_pp']:.2f} pp (unique neural rescues={hv['unique_neural_rescues']})",
                    flush=True,
                )
        print(f"\nGATES: {summary['gates']}", flush=True)
        print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
