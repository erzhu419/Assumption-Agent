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
                              (1) Reflected Lean `#print` definitions and structure/carrier geometry,
                                  goal-specific upstream lemmas, and `CarrierWormholeEngine` bridges & carrier lemmas;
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
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_v2.hegel_operators import CarrierWormholeEngine, MinCutFailureBlanket
from cai_v2.lean_backend import (
    ALLOWED_TRUST_AXIOMS,
    INFIX_REL_PATTERNS,
    LANG_STOP_SYMS,
    LeanVerifierBackend,
    build_header,
    certify_full_arm_replay,
    get_initial_state,
    parse_file_preamble_and_theorems,
    parse_lean_goals,
    reflect_types_and_relations,
    run_lean_subprocess,
    select_safe_extra_imports,
)
from cai_v2.prover_engine import ContinualTheoremLibrary
from cai_v2 import run_stage2b_holdout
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
    ("lean_command", re.compile(r"#\s*(?:eval|print|check|reduce)\b")),
    ("lean_namespace", re.compile(r"\b(?:(?:IO|System)\s*\.|Lean\s*\.\s*(?:Elab|Meta|Core)\b)")),
    ("metaprogramming", re.compile(
        r"\b(?:by_elab|run_tac|run_meta|run_cmd|include_str|include_bin|TacticM|MetaM|CoreM|"
        r"unsafe|implemented_by|extern|macro_rules|elab_rules|declare_syntax_cat)\b"
    )),
    ("declaration", re.compile(
        r"\b(?:partial|opaque|open_locale|local|scoped|universe|variable|section|end|inductive|"
        r"structure|class|abbrev|noncomputable|private|protected)\b"
    )),
)

MAX_CANDIDATE_BYTES = 4096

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
    try:
        if len(raw_tactic) > MAX_CANDIDATE_BYTES or len(raw_tactic.encode("utf-8")) > MAX_CANDIDATE_BYTES:
            return None, "too_large"
    except UnicodeEncodeError:
        return None, "invalid_unicode"
    txt = raw_tactic
    # Strip optional markdown code fences if the model wrapped the tactic
    m_fence = re.fullmatch(r"\s*```(?:lean4?)?[ \t]*\r?\n(.*?)```\s*", txt, flags=re.S | re.I)
    if m_fence:
        txt = m_fence.group(1)

    # Only strip a leading `theorem <allowed_name> ... := by` wrapper (NEVER slice on internal `have ... := by`!)
    m_hdr = re.match(
        r"^\s*(?:@\[[^\]]*\]\s*)*(?:theorem|lemma)\s+([^\s:\(\{\[\)\}\],;]+)",
        txt,
    )
    if m_hdr and allowed_header_names:
        decl_nm = m_hdr.group(1)
        if decl_nm in allowed_header_names or decl_nm.split(".")[-1] in allowed_header_names:
            m_first_by = re.search(r":=\s*by\b", txt)
            if m_first_by:
                txt = txt[m_first_by.end():].lstrip("\r\n")

    # Strip leading standalone `by` while preserving column alignment for multiline `by tac1\n   tac2`!
    m_lead_by = re.match(r"^([ \t]*)by(\r?\n|[ \t]+)", txt)
    if m_lead_by:
        if "\n" in m_lead_by.group(2):
            txt = txt[m_lead_by.end():]
        else:
            txt = m_lead_by.group(1) + (" " * (2 + len(m_lead_by.group(2)))) + txt[m_lead_by.end():]

    # Normalize common indentation while preserving relative sub-indents
    lines = txt.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None, "empty_lines"
    min_ind = min(len(ln) - len(ln.lstrip(" \t")) for ln in lines if ln.strip())
    clean = "\n".join(ln[min_ind:].rstrip() for ln in lines)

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

class ProposerTransportError(RuntimeError):
    """The CLI did not deliver a usable, tool-free model turn."""


class VerifierTransportError(RuntimeError):
    """The Lean LSP/verifier process disconnected or failed infrastructure checks."""


class ToolIsolationViolationError(ProposerTransportError):
    """The supposedly tool-free CLI emitted a tool activity event."""


class QuotaCircuitBreakerError(ProposerTransportError):
    """The shared quota stop event was set."""


_DISABLED_CODEX_FEATURES = (
    "plugins", "remote_plugin", "apps", "shell_tool", "unified_exec", "unified_exec_tty", "browser_use",
    "computer_use", "view_image", "image_generation", "sleep_tool", "tool_suggest",
    "code_mode", "code_mode_host", "goals", "memories", "hooks", "skill_search",
    "skill_mcp_dependency_install", "multi_agent", "multi_agent_v2",
    "request_permissions_tool", "default_mode_request_user_input", "standalone_web_search",
)
_CODEX_ISOLATION_ARGS = (
    "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0", "-c", "notify=[]",
    "-c", 'developer_instructions=""', "-c", "skills.bundled.enabled=false",
    "-c", "skills.include_instructions=false", "-c", "cloud.skills.enabled=false",
    "-c", "tools.update_plan.enabled=false", "-c", "tools.experimental_request_user_input.enabled=false",
    "-c", "suppress_unstable_features_warning=true",
    "--enable", "skip_host_skill_discovery",
    *(arg for feature in _DISABLED_CODEX_FEATURES for arg in ("--disable", feature)),
)
_TOOL_EVENT_TYPES = frozenset({
    "command_execution", "mcp_tool_call", "file_change", "web_search", "function_call",
    "tool_use", "tool_call", "custom_tool_call", "collab_tool_call", "dynamic_tool_call",
    "image_generation", "image_generation_call",
})
_QUOTA_MARKERS = (
    "insufficient_quota", "quota_exceeded", "rate_limit_exceeded", "usage_limit_reached",
    "usagelimitexceeded", "usage limit", "you've hit your", "you have hit your", "upgrade to pro",
)
_MAX_CLI_LOG_BYTES = 4 * 1024 * 1024


def _terminate_codex_group(proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + 2.0
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.communicate()
        return
    try:
        proc.communicate(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass
    else:
        try:
            os.killpg(proc.pid, 0)  # Descendants may remain after their parent and pipes exit.
        except ProcessLookupError:
            return
        time.sleep(max(0.0, deadline - time.monotonic()))
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.communicate()


def _inspect_codex_events(stdout: str, usage: Counter, returned_models: List[str]) -> Tuple[str, bool]:
    """Inspect every JSONL record, including records from failed and timed-out attempts."""
    last_error = ""
    completed = False
    quota_error = False
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except (ValueError, RecursionError):
            last_error = "malformed Codex JSON event"
            continue
        if not isinstance(ev, dict) or not isinstance(ev.get("type"), str):
            last_error = "invalid Codex event"
            continue
        kind = ev["type"]
        item = ev.get("item")
        item_kind = item.get("type") if isinstance(item, dict) else None
        if kind.startswith("item.") and item_kind == "error":
            msg = str(item.get("message") or "")
            low_msg = msg.lower()
            if any(marker in low_msg for marker in _QUOTA_MARKERS):
                quota_error = True
                last_error = msg[:240]
            elif not any(w in low_msg for w in ("under-development features enabled", "unrecognized configuration settings")):
                last_error = msg[:240]
            continue
        if (kind in _TOOL_EVENT_TYPES or (isinstance(item_kind, str) and item_kind in _TOOL_EVENT_TYPES)
                or (kind.startswith("item.") and item_kind not in ("agent_message", "reasoning"))):
            raise ToolIsolationViolationError(f"Codex tool activity: {kind}, item={item_kind}"[:240])
        for obj in (ev, item, ev.get("response"), ev.get("turn"), ev.get("thread")):
            if isinstance(obj, dict):
                for model_key in ("model", "model_id", "to_model"):
                    model = obj.get(model_key)
                    if isinstance(model, str) and model and model not in returned_models:
                        returned_models.append(model)
        if kind in ("error", "turn.failed"):
            detail = str(ev.get("error") or ev.get("message") or kind)
            if any(marker in line.lower() for marker in _QUOTA_MARKERS):
                quota_error = True
            last_error = detail[:240]
        if kind in ("turn.completed", "turn.failed"):
            completed |= kind == "turn.completed"
            counts = ev.get("usage") or {}
            if not isinstance(counts, dict):
                last_error = "invalid usage"
                continue
            for name in ("input_tokens", "cached_input_tokens", "output_tokens"):
                value = counts.get(name, 0)
                if type(value) is not int or value < 0:
                    last_error = "invalid token count"
                else:
                    usage[name] += value
    return last_error or ("" if completed else "missing turn.completed"), quota_error


def _tool_free_catalog(proposer: CodexTacticProposer, env: dict) -> str:
    """Read bundled metadata offline and check the same configuration without user config or auth."""
    with tempfile.TemporaryDirectory(prefix="cai_t2_inventory_") as td:
        root = Path(td)
        inventory_env = dict(env, CODEX_HOME=td)

        def read_inventory(args: list) -> Any:
            cmd = [proposer.codex_bin, *_CODEX_ISOLATION_ARGS, *args]
            rc, stdout, stderr, timed_out = proposer._run_attempt(cmd, "", inventory_env, root)
            proposer._check_stop()
            if rc or timed_out:
                raise ProposerTransportError(f"Codex inventory failed: {stderr}"[:240])
            return json.loads(stdout)

        try:
            catalog = read_inventory(["debug", "models", "--bundled"])
            metadata = next((m for m in catalog["models"] if m["slug"] == proposer.model), None)
            if metadata is None:
                raise ProposerTransportError(f"No bundled Codex tool metadata for {proposer.model}")
            # Model defaults can re-enable apply_patch, code-mode or collaboration despite feature flags.
            metadata.update(
                shell_type="disabled", apply_patch_tool_type=None, tool_mode=None,
                multi_agent_version=None, experimental_supported_tools=[], node_repl_disabled=True,
                supports_search_tool=False, multi_agent_tools_in_code_mode=False,
            )
            catalog_json = json.dumps({"models": [metadata]})
            path = root / "tool_free_models.json"
            path.write_text(catalog_json, encoding="utf-8")
            common = ["-c", f"model_catalog_json={json.dumps(str(path))}", "-c", 'sandbox_mode="read-only"']
            if read_inventory([*common, "mcp", "list", "--json"]) != []:
                raise ToolIsolationViolationError("Nonempty effective Codex MCP inventory")
            prompt_input = read_inventory([*common, "--model", proposer.model, "debug", "prompt-input", "inventory"])
            if (not isinstance(prompt_input, list) or not prompt_input
                    or prompt_input[-1].get("role") != "user"
                    or prompt_input[-1].get("content") != [{"type": "input_text", "text": "inventory"}]):
                raise ProposerTransportError("Invalid Codex prompt inventory")
            for item in prompt_input:
                if item.get("type") == "additional_tools" and item.get("tools") == []:
                    continue
                if item.get("type") != "message" or "tools" in item:
                    raise ToolIsolationViolationError("Unexpected model-visible Codex tool inventory")
        except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            raise ProposerTransportError(f"Invalid Codex inventory: {exc}"[:240]) from exc
        return catalog_json


class CodexTacticProposer:
    """Ephemeral structured-JSON client using the account selected by the routing wrapper."""

    def __init__(
        self,
        model: str = "gpt-6-luna",
        effort: str = "low",
        timeout_s: float = 90,
        max_retries: int = 2,
        codex_bin: str = CODEX_BIN,
    ) -> None:
        self.model = str(model)
        self.effort = str(effort)
        self.timeout_s = float(timeout_s)
        self.max_retries = max_retries
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("llm_timeout_s must be positive and finite")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        self.codex_bin = str(codex_bin)
        self.stop_event = threading.Event()
        self._launch_lock = threading.Lock()
        self._catalog_lock = threading.Lock()
        self._catalog_json: Optional[str] = None

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            raise QuotaCircuitBreakerError("Codex quota circuit breaker tripped")

    def _run_attempt(self, cmd: list, prompt: str, env: dict, cwd: Path) -> Tuple[int, str, str, bool]:
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            with self._launch_lock:
                self._check_stop()
                proc = subprocess.Popen(
                    cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                    text=True, encoding="utf-8", start_new_session=True,
                )
            deadline = time.monotonic() + self.timeout_s
            stdin: Optional[str] = prompt
            timed_out = False
            try:
                while True:
                    if max(stdout.tell(), stderr.tell()) > _MAX_CLI_LOG_BYTES:
                        raise ProposerTransportError("Oversized Codex CLI output")
                    remaining = deadline - time.monotonic()
                    if self.stop_event.is_set() or remaining <= 0:
                        _terminate_codex_group(proc)
                        timed_out = True
                        break
                    try:
                        proc.communicate(input=stdin, timeout=min(remaining, 0.5))
                        break
                    except subprocess.TimeoutExpired:
                        stdin = None  # communicate resumes the first write without re-supplying the prompt.
            except BaseException:
                _terminate_codex_group(proc)
                raise
            if max(stdout.tell(), stderr.tell()) > _MAX_CLI_LOG_BYTES:
                raise ProposerTransportError("Oversized Codex CLI output")
            stdout.seek(0)
            stderr.seek(0)
            try:
                events = stdout.read(_MAX_CLI_LOG_BYTES + 1).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ProposerTransportError("Invalid UTF-8 in Codex stdout") from exc
            return proc.returncode, events, stderr.read(_MAX_CLI_LOG_BYTES + 1).decode("utf-8", "replace"), timed_out

    def propose(self, prompt: str, k: int = 4, allowed_header_names: Sequence[str] = ()) -> dict:
        self._check_stop()
        t_start = time.perf_counter()
        usage: Counter = Counter()
        returned_models: List[str] = []
        env = {key: value for key, value in os.environ.items() if key not in _SCRUBBED_ENV_KEYS}
        # The router forwards SIGTERM to its separate child session. Allow its escalation to finish first.
        env["CODEX_ROUTER_TERM_GRACE_SEC"] = "1"
        with self._catalog_lock:
            self._check_stop()
            if self._catalog_json is None:
                self._catalog_json = _tool_free_catalog(self, env)
        with tempfile.TemporaryDirectory(prefix="cai_t2_codex_") as td:
            tdp = Path(td)
            schema_p = tdp / "schema.json"
            instr_p = tdp / "sys.txt"
            resp_p = tdp / "resp.json"
            catalog_p = tdp / "tool_free_models.json"
            catalog_p.write_text(self._catalog_json, encoding="utf-8")
            schema_p.write_text(json.dumps(make_candidates_schema(k)), encoding="utf-8")
            instr_p.write_text(SYS_INSTR, encoding="utf-8")

            # --ignore-user-config is exec-specific. Auth still uses the router-selected CODEX_HOME.
            cmd = [
                self.codex_bin, "-a", "never", *_CODEX_ISOLATION_ARGS,
                "exec", "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only",
                "--cd", str(tdp), "--skip-git-repo-check", "--ephemeral", "--json", "--color", "never",
                "--output-schema", str(schema_p), "--output-last-message", str(resp_p),
                "-c", "model_catalog_json=" + json.dumps(str(catalog_p)),
                "-c", "model_instructions_file=" + json.dumps(str(instr_p)),
                "-c", f"model_reasoning_effort={json.dumps(self.effort)}",
            ]
            cmd.extend(("--model", self.model, "-"))
            for attempt in range(self.max_retries + 1):
                resp_p.unlink(missing_ok=True)
                try:
                    rc, stdout, stderr, timed_out = self._run_attempt(cmd, prompt, env, tdp)
                except OSError as exc:
                    raise ProposerTransportError(str(exc)[:240]) from exc
                event_error, quota = _inspect_codex_events(stdout, usage, returned_models)
                if quota or any(marker in stderr.lower() for marker in _QUOTA_MARKERS):
                    with self._launch_lock:
                        self.stop_event.set()
                    raise QuotaCircuitBreakerError((event_error or stderr or "Codex quota exhausted")[:240])
                self._check_stop()
                if timed_out:
                    last_error = f"Codex timed out after {self.timeout_s}s"
                elif rc != 0:
                    last_error = f"Codex exit {rc}: {stderr or event_error}"[:240]
                elif event_error:
                    last_error = event_error
                else:
                    try:
                        if resp_p.stat().st_size > (k + 1) * 65536:
                            raise ValueError("oversized Codex response")
                        obj = json.loads(resp_p.read_text(encoding="utf-8"))
                        if (not isinstance(obj, dict) or set(obj) != {"candidates"}
                                or not isinstance(obj["candidates"], list) or len(obj["candidates"]) != k):
                            raise ValueError("invalid candidate array")
                        for item in obj["candidates"]:
                            if (not isinstance(item, dict) or set(item) != {"strategy", "tactic"}
                                    or not isinstance(item["strategy"], str) or not isinstance(item["tactic"], str)):
                                raise ValueError("invalid candidate fields")
                    except (OSError, ValueError, RecursionError) as exc:
                        last_error = str(exc)[:240]
                    else:
                        break
                if attempt < self.max_retries:
                    self.stop_event.wait(2.0 * (attempt + 1))
                    self._check_stop()
            else:
                raise ProposerTransportError(last_error)

            cands = []
            rejected = []
            duplicates = 0
            seen = set()
            for item in obj["candidates"]:
                strategy = item["strategy"][:120]
                tactic, reason = sanitize_candidate_tactic(item["tactic"], allowed_header_names)
                if tactic is None:
                    rejected.append({"strategy": strategy, "reason": reason})
                elif tactic in seen:
                    duplicates += 1
                else:
                    seen.add(tactic)
                    cands.append({"strategy": strategy, "tactic": tactic})
            return {
                "ok": True, "error": "", "candidates": cands, "rejected": rejected,
                "raw_candidates_returned": len(obj["candidates"]), "rejected_candidates": len(rejected),
                "duplicate_candidates": duplicates, "candidates_generated": len(cands),
                "physical_llm_attempts": attempt + 1, "returned_models": returned_models,
                "wall_ms": (time.perf_counter() - t_start) * 1e3, "prompt_chars": len(prompt),
                "input_tokens": usage["input_tokens"], "cached_input_tokens": usage["cached_input_tokens"],
                "output_tokens": usage["output_tokens"],
            }


# ---------------------------------------------------------------------------
# 2. Backward Constraint Carving & Watergate Min-Cut Residual Analyzer (`N3`)
# ---------------------------------------------------------------------------

def _extract_concise_lean_errors(raw_out: str, max_chars: int = 240) -> str:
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


def _format_round1_diagnostics(round1_failures: Sequence[dict]) -> str:
    lines = ["Previous Round-1 attempts FAILED with these Lean 4.35.0 compiler errors:"]
    for pos, failure in enumerate(round1_failures[:4], 1):
        error = _extract_concise_lean_errors(failure["raw_out"])
        lines.append(f"Attempt {pos}:\n```lean4\n{failure['tactic'][:220]}\n```\nLean error:\n```\n{error}\n```")
    return "\n".join(lines)


_GENERIC_RETRIEVAL_TOKENS = frozenset({
    "bool", "true", "false", "nat", "prop", "type", "ite", "dite", "fst", "snd",
    "val", "mk", "list", "option", "subtype", "prod", "eq", "iff", "and", "or", "not",
    "mem", "length", "size",
})


def _filter_high_signal_lemmas(
    lemmas: Sequence[dict], state: dict, upstream_idx: UpstreamDAGIndex, max_k: int = 5,
) -> List[dict]:
    """Keep BM25 order, requiring goal-specific lexical overlap whenever available."""
    if max_k <= 0:
        return []
    # Split qualified names before tokenizing so e.g. List.length cannot match as a unit.
    components = [part for name in _goal_definition_names(state) for part in name.split(".")
                  if part not in _REFLECTION_PRIMITIVES]
    specific = {
        tok for tok in tokenize_lean_expr(" ".join(components))
        if tok.lower() not in _GENERIC_RETRIEVAL_TOKENS
    }
    if not specific:
        return list(lemmas[:min(3, max_k)])

    selected: List[dict] = []
    for lemma in lemmas:
        # Entries from upstream_idx.retrieve already carry tokens for the name and conclusion.
        tokens = lemma.get("tokens")
        if tokens is None:
            tokens = tokenize_lean_expr(lemma["name"] + " " + lemma["body"])
        if not specific.isdisjoint(tokens):
            selected.append(lemma)
    return selected[:max_k]


def analyze_round1_backward_constraints(
    *,
    round1_failures: Sequence[dict],
    type_info: Dict[str, dict],
    upstream_idx: UpstreamDAGIndex,
    wormholes: CarrierWormholeEngine,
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

        if timed_out:
            lead = tac.splitlines()[0].strip()[:60]
            carved_dead_ends.append(f"TIMED OUT (too slow, avoid): `{lead}`")
            continue

        # Backend diagnostics are prefixed with their severity. Ignore trace_state and #print info,
        # including output from verified declarations earlier in the continual environment.
        diagnostics = re.split(r"(?im)^(?:[^\n]*?:\d+:\d+:[ \t]*)?(error|info|warning):[ \t]*", raw_out)
        errors = [msg.strip() for kind, msg in zip(diagnostics[1::2], diagnostics[2::2]) if kind.lower() == "error"]
        error_text = "\n".join(errors)
        low = error_text.lower()

        for m_u in re.finditer(r"unknown (?:constant|identifier)\s+[`']([^`'\n]+)[`']", error_text, flags=re.I):
            nm = m_u.group(1).strip()
            if nm and nm not in seen_fc:
                seen_fc.add(nm)
                forbidden_consts.append(nm)

        # 2) Unknown tactics (e.g. Mathlib tactic hallucinated)
        for msg in errors:
            unknown = re.match(r"unknown tactic\b(?:\s*:?\s*[`']([\w.?!']+)[`'])?", msg, flags=re.I)
            if unknown:
                token = unknown.group(1)
                # With no token or position in the diagnostic, only a bare tactic is unambiguous.
                if not token and re.fullmatch(r"[\w.?!']+", tac.strip()):
                    token = tac.strip()
                if token and token not in seen_ft:
                    seen_ft.add(token)
                    forbidden_tactics.append(token)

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
        # Require a single top-level `unsolved goals` error and no nested `:= by` subproofs that could
        # hide an incomplete inner subgoal inside a failing outer script (`P1-3`).
        if (errors
                and all(re.match(r"(?i)^unsolved goals[ \t]*(?:\n|$)", msg) for msg in errors)
                and not re.search(r":=\s*by\b", strip_lean_comments(tac))):
            goal_section = re.split(r"(?im)^unsolved goals[ \t]*$", errors[-1])[-1]
            res_st = parse_lean_goals(goal_section, type_info=type_info)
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

    # 5) Residual-targeted upstream & carrier bridge re-retrieval directly against `V_editable`!
    residual_lemmas: List[dict] = []
    residual_bridges: List[str] = []
    residual_carrier_thms: List[dict] = []
    if best_cut is not None:
        rg = best_cut["residual_goal"]
        rg_query = rg.get("goal", "") + " " + " ".join(vt for _, vt in rg.get("hyps", []))
        residual_lemmas = _filter_high_signal_lemmas(upstream_idx.retrieve(rg_query, k=6), rg, upstream_idx, max_k=4)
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
        "residual_lemmas": residual_lemmas,
        "residual_bridges": residual_bridges[:6],
        "residual_carrier_thms": residual_carrier_thms[:6],
    }


# ---------------------------------------------------------------------------
# 3. Domain-Neutral Prompt Builders (Strict Arm Separation: N0 / N1 / N2 / N3)
# ---------------------------------------------------------------------------

def _available_tactics_line(imports: Sequence[str]) -> str:
    avail = [
        "simp", "simp_all", "simpa", "rw", "cases", "induction", "rcases", "obtain",
        "ext", "ext1", "funext", "congr", "exact", "apply", "refine", "constructor",
        "intro", "intros", "have", "by_cases", "split", "rfl", "decide", "contradiction", "assumption",
    ]
    if any("Init.Omega" in imp.split() for imp in imports):
        avail.append("omega")
    if any("Init.Grind" in imp.split() for imp in imports):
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


def _format_reflected_definitions(
    title: str, state: dict, def_info: Dict[str, str], shown: Set[str], limit: int,
) -> List[str]:
    """Look up complete Lean identifiers in the module cache and show each declaration once."""
    lines = []
    for name in _goal_definition_names(state):
        summary = def_info.get(name)
        if summary and summary not in shown:
            shown.add(summary)
            lines.append(f"- {summary}")
            if len(lines) == limit:
                break
    if not lines:
        return []
    if any("@[irreducible]" in line for line in lines):
        lines.append("To unfold an @[irreducible] definition, try `simp [name]` "
                     "or its equation lemma (`name.eq_def` if available).")
    return [title, *lines]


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
    def_info: Optional[Dict[str, str]] = None,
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
    avail_str = _available_tactics_line([*meta["imports"], *extra_imports])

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
        lemma_heading = "Relevant strictly-upstream lemmas in scope:"
        if arm == "N3_Hegel_Bidirectional":
            up_lemmas = _filter_high_signal_lemmas(up_lemmas, state, upstream_idx)
            lemma_heading = "Optional high-signal upstream lemmas (ignore if unneeded):"
        if up_lemmas:
            lines = [lemma_heading]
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
        shown_definitions: Set[str] = set()
        def_info = def_info or {}
        definition_lines = _format_reflected_definitions(
            "Reflected upstream definitions (`#print`):", state, def_info, shown_definitions, limit=4,
        )
        if definition_lines:
            parts.append("\n".join(definition_lines))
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
        if arm in ("N1_ErrorRetry", "N2_RAG_Continual", "N3_Hegel_Bidirectional"):
            parts.append(_format_round1_diagnostics(round1_failures))
        if arm == "N0_PlainPassK":
            parts.append(
                f"Generate {k_cands} fresh, diverse Lean 4 tactic proof candidates exploring different strategies "
                "(e.g. simplification, structural `cases`/`rcases`/`ext`, or term-level `exact`)."
            )
        elif arm in ("N1_ErrorRetry", "N2_RAG_Continual"):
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
                bc_lines.extend(_format_reflected_definitions(
                    "Reflected residual definitions (`#print`):", rg, def_info, shown_definitions, limit=2,
                ))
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
                bc_lines.append("Optional high-signal upstream lemmas for the residual goal (ignore if unneeded):")
                for rl in ba["residual_lemmas"]:
                    bc_lines.append(f"  * `{rl['name']}` : {rl['body'][:140]}")
            parts.append("\n".join(bc_lines))
            request = f"Produce {k_cands} candidate tactic bodies avoiding the carved dead-ends."
            if best_cut:
                repair_count = max(1, k_cands // 2)
                request += f" Base {repair_count} on the compiling prefix and close `V_editable`."
                if k_cands > repair_count:
                    request += f" Explore other strategies in the remaining {k_cands - repair_count}."
            else:
                request += " Use the Round-1 errors to explore alternative proof strategies."
            parts.append(request)
    else:
        parts.append(f"Produce {k_cands} diverse tactic bodies (JSON `candidates`) that close the goal cleanly in Lean 4.35.0.")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# 4. Single-Stream Execution + Fail-Closed Checkpoint Validator
# ---------------------------------------------------------------------------

def _track2_ckpt_path(exp_dir: Path, label: str, arm: str) -> Path:
    return exp_dir / f"{label}__{arm}.json"


TRACK2_SCHEMA_VERSION = "track2_neural_v2"
TRACK2_PROTOCOL_VERSION = "track2_protocol_v2.1"
TRACK2_WORK_COUNTERS = (
    "physical_llm_attempts", "raw_candidates_returned", "rejected_candidates",
    "duplicate_candidates", "candidates_generated", "candidates_verified",
)


def _track2_replay_mode(arm: str) -> str:
    if arm not in TRACK2_ARMS:
        raise ValueError(f"Unknown Track-2 arm: {arm}")
    return "independent" if arm in TRACK2_ARMS[:2] else "cumulative"


def _replay_header_sha256(meta: dict, extra_imports: Sequence[str]) -> str:
    # Match the standalone certifier's header, including its replay heartbeat budget.
    header = "\n".join(build_header(meta, extra_imports, max_heartbeats=400000))
    return hashlib.sha256(header.encode("utf-8")).hexdigest()


def compute_track2_pairs_sha256(
    meta: dict, extra_imports: Sequence[str], accepted_pairs: Sequence[Tuple[dict, str]],
    *, replay_mode: str = "cumulative",
) -> str:
    material = {
        "header_sha256": _replay_header_sha256(meta, extra_imports),
        "replay_mode": replay_mode,
        "pairs": [
            [r["fq_name"], r["clean_name"], r["sig"], r["section_vars"], tactic, sorted(r["win_axioms"])]
            for r, tactic in accepted_pairs
        ],
    }
    encoded = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _valid_receipt(receipt: dict, count: int) -> bool:
    return (
        isinstance(receipt, dict) and receipt.get("ok") is True
        and receipt.get("has_axiom_decl") is False and receipt.get("timed_out") is False
        and receipt.get("bad_axioms") == []
        and _nonnegative_float(receipt.get("replay_ms")) and receipt.get("error_tail") == ""
        and all(type(receipt.get(k)) is int and receipt[k] == n
                for k, n in (("rc", 0), ("replayed_count", count), ("expected_count", count)))
    )


def certify_track2_replay(
    meta: dict, extra_imports: Sequence[str], accepted_pairs: Sequence[Tuple[dict, str]], arm: str,
) -> dict:
    mode = _track2_replay_mode(arm)
    groups = [[pair] for pair in accepted_pairs] if mode == "independent" else [accepted_pairs]
    elapsed_ms = 0.0
    for group in groups or [[]]:
        receipt = certify_full_arm_replay(meta, extra_imports, group, allowed_axioms=ALLOWED_TRUST_AXIOMS, timeout_s=90.0)
        if not _valid_receipt(receipt, len(group)):
            raise RuntimeError(f"Track-2 replay failed for {arm}: {str(receipt)[:240]}")
        elapsed_ms += receipt["replay_ms"]
    return {
        "ok": True, "has_axiom_decl": False, "timed_out": False, "rc": 0, "bad_axioms": [],
        "replayed_count": len(accepted_pairs), "expected_count": len(accepted_pairs),
        "replay_ms": round(elapsed_ms, 2), "error_tail": "", "replay_mode": mode,
        "header_sha256": _replay_header_sha256(meta, extra_imports),
        "pairs_sha256": compute_track2_pairs_sha256(meta, extra_imports, accepted_pairs, replay_mode=mode),
    }


def _nonnegative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _nonnegative_float(value: Any) -> bool:
    return type(value) is float and math.isfinite(value) and value >= 0


def _valid_track2_config(config: dict) -> bool:
    return (
        isinstance(config, dict) and config.get("protocol_version") == TRACK2_PROTOCOL_VERSION
        and all(isinstance(config.get(k), str) and config[k].strip() for k in ("model", "effort"))
        and _nonnegative_float(config.get("lean_timeout_s")) and config["lean_timeout_s"] > 0
        and all(_nonnegative_int(config.get(k)) and config[k] > 0
                for k in ("max_rounds", "k_per_round", "lean_workers", "llm_timeout_s"))
        and config["max_rounds"] <= 2 and _nonnegative_int(config.get("max_retries"))
    )


def _model_matches(requested: str, observed: str) -> bool:
    # A family alias can resolve to its dated snapshot. Explicit snapshots must match exactly.
    return isinstance(observed, str) and (
        observed == requested or re.fullmatch(re.escape(requested) + r"-\d{4}-\d{2}-\d{2}", observed) is not None
    )


def _validate_round(log: dict, index: int, config: dict, winning_round: bool) -> bool:
    if not isinstance(log, dict) or type(log.get("round")) is not int or log["round"] != index or log.get("llm_ok") is not True:
        return False
    if not all(_nonnegative_int(log.get(k)) for k in (*TRACK2_WORK_COUNTERS, "in_tok", "cached_tok", "out_tok")):
        return False
    if (not _nonnegative_float(log.get("llm_wall_ms")) or not _nonnegative_int(log.get("prompt_chars"))
            or log.get("llm_error") != ""):
        return False
    if not (1 <= log["physical_llm_attempts"] <= 1 + config["max_retries"]
            and log["cached_tok"] <= log["in_tok"]
            and log["raw_candidates_returned"] == config["k_per_round"]
            and log["raw_candidates_returned"] == log["candidates_generated"] + log["duplicate_candidates"] + log["rejected_candidates"]
            and log["candidates_verified"] == log["candidates_generated"]):
        return False
    models = log.get("returned_models")
    if not isinstance(models, list) or not all(_model_matches(config["model"], model) for model in models):
        return False
    attempts = log.get("attempts")
    if not isinstance(attempts, list) or len(attempts) != log["candidates_verified"]:
        return False
    for pos, attempt in enumerate(attempts):
        if not (isinstance(attempt, dict) and type(attempt.get("pos")) is int and attempt["pos"] == pos
                and isinstance(attempt.get("tactic"), str) and 0 < len(attempt["tactic"]) <= 240
                and isinstance(attempt.get("strategy"), str) and len(attempt["strategy"]) <= 80
                and type(attempt.get("ok")) is bool and type(attempt.get("timed_out")) is bool
                and not (attempt["ok"] and attempt["timed_out"])
                and _nonnegative_float(attempt.get("lean_ms")) and isinstance(attempt.get("err_head"), str)
                and len(attempt["err_head"]) <= 240):
            return False
    return any(attempt["ok"] for attempt in attempts) == winning_round


def validate_track2_checkpoint(
    payload: dict, *, expected_sha: str, expected_config: dict, mod_spec: dict, expected_arm: str,
) -> Tuple[bool, str]:
    """Check the same source signatures, replay digest and work ledger on commit, resume and analysis."""
    if not isinstance(payload, dict) or payload.get("schema_version") != TRACK2_SCHEMA_VERSION:
        return False, "schema_version_mismatch"
    if expected_arm not in TRACK2_ARMS or payload.get("arm") != expected_arm:
        return False, "arm_mismatch"
    if payload.get("manifest_sha256") != expected_sha or any(payload.get(k) != mod_spec[k] for k in ("family", "module", "label")):
        return False, "manifest_or_module_mismatch"
    config = payload.get("config")
    if not _valid_track2_config(config) or not _valid_track2_config(expected_config) or config != expected_config:
        return False, "config_mismatch"
    if expected_sha != "dev_smoke" and (config["max_rounds"], config["k_per_round"]) != (2, 4):
        return False, "scored_budget_mismatch"

    targets = [mod_spec["targets"][i] for i in mod_spec["track2_neural_panel_indices"]]
    rows = payload.get("per_theorem")
    if (not targets or type(payload.get("n")) is not int or payload["n"] != len(targets)
            or not isinstance(rows, list) or len(rows) != len(targets)):
        return False, "target_count_mismatch"
    meta, parsed = parse_file_preamble_and_theorems(mod_spec["module"], max_cands=200)
    by_fq = {r["fq_name"]: r for r in parsed}
    pairs = []
    for i, (row, target) in enumerate(zip(rows, targets)):
        canonical = by_fq.get(target["fq_name"])
        if (not isinstance(row, dict) or not canonical
                or any(row.get(k) != canonical[k] for k in ("name", "fq_name", "clean_name", "sig", "section_vars"))
                or any(k in target and canonical[k] != target[k] for k in ("clean_name", "sig", "section_vars"))):
            return False, f"row_{i}_target_signature_mismatch"
        if (type(row.get("solved")) is not bool or not _nonnegative_int(row.get("solved_round"))
                or not _nonnegative_int(row.get("llm_calls")) or not 1 <= row["llm_calls"] <= config["max_rounds"]):
            return False, f"row_{i}_bad_outcome"
        calls = row["llm_calls"]
        if row["solved_round"] != (calls if row["solved"] else 0) or (not row["solved"] and calls != config["max_rounds"]):
            return False, f"row_{i}_inconsistent_solved_round"
        rounds = row.get("rounds")
        if not isinstance(rounds, list) or len(rounds) != calls or not all(
            _validate_round(log, n, config, n == row["solved_round"]) for n, log in enumerate(rounds, 1)
        ):
            return False, f"row_{i}_bad_round_evidence"
        counters = {k: k for k in TRACK2_WORK_COUNTERS}
        counters.update(input_tokens="in_tok", cached_input_tokens="cached_tok", output_tokens="out_tok")
        if any(not _nonnegative_int(row.get(k)) or row[k] != sum(log[v] for log in rounds) for k, v in counters.items()):
            return False, f"row_{i}_bad_counters"
        models = list(dict.fromkeys(model for log in rounds for model in log["returned_models"]))
        if row.get("returned_models") != models:
            return False, f"row_{i}_model_provenance"
        if not all(_nonnegative_float(row.get(k)) for k in ("llm_wall_ms", "lean_wall_ms", "total_wall_ms")):
            return False, f"row_{i}_bad_time"
        if row["llm_wall_ms"] != round(sum(log["llm_wall_ms"] for log in rounds), 2):
            return False, f"row_{i}_llm_time_mismatch"
        tactic, axioms = row.get("win_tactic"), row.get("win_axioms")
        if row["solved"]:
            if (not isinstance(tactic, str) or not tactic.strip()
                    or not isinstance(axioms, list) or not all(isinstance(a, str) and a in ALLOWED_TRUST_AXIOMS for a in axioms)):
                return False, f"row_{i}_bad_winner"
            try:
                tactic_bytes = len(tactic.encode("utf-8"))
            except UnicodeEncodeError:
                return False, f"row_{i}_invalid_utf8"
            winner = next(att for att in rounds[-1]["attempts"] if att["ok"])
            if (tactic_bytes > MAX_CANDIDATE_BYTES or winner["tactic"] != tactic[:240]
                    or not isinstance(row.get("win_strategy"), str) or winner["strategy"] != row["win_strategy"][:80]):
                return False, f"row_{i}_winning_attempt_mismatch"
            pairs.append((row, tactic))
        elif tactic is not None or row.get("win_strategy") is not None or axioms != []:
            return False, f"row_{i}_unexpected_winner"

    solved = len(pairs)
    sums = {f"total_{k}": sum(row[k] for row in rows)
            for k in ("llm_calls", *TRACK2_WORK_COUNTERS, "input_tokens", "output_tokens")}
    sums.update(solved=solved, solved_round1=sum(r["solved_round"] == 1 for r in rows),
                solved_round2=sum(r["solved_round"] == 2 for r in rows),
                total_cached_tokens=sum(row["cached_input_tokens"] for row in rows))
    if any(type(payload.get(k)) is not int or payload[k] != v for k, v in sums.items()):
        return False, "aggregate_mismatch"
    if (not _nonnegative_float(payload.get("rate")) or payload["rate"] != round(solved / len(rows), 4)
            or not _nonnegative_float(payload.get("stream_wall_s"))):
        return False, "bad_rate_or_wall_time"
    models = list(dict.fromkeys(model for row in rows for model in row["returned_models"]))
    if payload.get("returned_models") != models:
        return False, "aggregate_models_mismatch"

    receipt = payload.get("replay_certified")
    if not _valid_receipt(receipt, solved):
        return False, "replay_failed"
    mode = _track2_replay_mode(expected_arm)
    extra_imports = mod_spec["extra_imports"]
    if receipt.get("replay_mode") != mode or receipt.get("header_sha256") != _replay_header_sha256(meta, extra_imports):
        return False, "replay_environment_mismatch"
    expected_pairs_sha256 = compute_track2_pairs_sha256(meta, extra_imports, pairs, replay_mode=mode)
    if receipt.get("pairs_sha256") != expected_pairs_sha256:
        return False, "replay_pairs_mismatch"
    return True, "ok"


def _require_initial_goals(target_rows: Sequence[dict], states: Sequence[dict]) -> None:
    if len(states) != len(target_rows):
        raise RuntimeError("FAIL-CLOSED missing initial Lean states")
    for row, st in zip(target_rows, states):
        if not st.get("goal", "").strip():
            raise RuntimeError(f"FAIL-CLOSED empty initial Lean goal for {row['fq_name']}")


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
    if not _valid_track2_config(config):
        raise ValueError("Invalid Track-2 execution config")

    rel_path = mod_spec["module"]
    extra_imports = list(mod_spec["extra_imports"])
    max_rounds = int(config["max_rounds"])
    k_per_round = int(config["k_per_round"])
    lean_timeout_s = float(config["lean_timeout_s"])
    n_lean_workers = int(config["lean_workers"])
    if manifest_sha != "dev_smoke" and (max_rounds, k_per_round) != (2, 4):
        raise ValueError("Scored Track-2 cells require exactly 2 rounds of 4 candidates")
    ctx = prepare_module_context(mod_spec) if prepared_module_ctx is None else prepared_module_ctx
    meta = ctx["meta"]
    target_rows = ctx["target_rows"]
    init_states = ctx["init_states"]
    type_info = ctx["type_info"]
    def_info = ctx.get("def_info", {})
    upstream_idx = ctx["upstream_idx"]
    expected_fqs = [mod_spec["targets"][i]["fq_name"] for i in mod_spec["track2_neural_panel_indices"]]
    if not target_rows or [row["fq_name"] for row in target_rows] != expected_fqs:
        raise RuntimeError(f"FAIL-CLOSED prepared targets do not match the selected panel in {rel_path}")
    _require_initial_goals(target_rows, init_states)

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
                prompt = build_arm_prompt(
                    arm=arm,
                    round_idx=rnd,
                    k_cands=k_per_round,
                    meta=meta,
                    extra_imports=extra_imports,
                    row=row,
                    state=st,
                    type_info=type_info,
                    def_info=def_info,
                    upstream_idx=upstream_idx,
                    lib=lib,
                    wormholes=wormholes,
                    verified_exemplars=verified_exemplars,
                    round1_failures=round1_failures,
                    backward_analysis=backward_analysis,
                )

                hdr_names = (row["clean_name"], row["name"], row.get("short_name", ""))
                resp = proposer.propose(prompt, k=k_per_round, allowed_header_names=hdr_names)
                if resp.get("ok") is not True:
                    raise ProposerTransportError(f"Proposer failed on {row['fq_name']}: {str(resp.get('error', ''))[:240]}")
                cands = resp["candidates"]
                if not 0 <= len(cands) <= k_per_round or resp["raw_candidates_returned"] != k_per_round:
                    raise ProposerTransportError(f"Invalid candidate count for {row['fq_name']}: {len(cands)}")
                if any(not _model_matches(config["model"], model) for model in resp["returned_models"]):
                    raise ProposerTransportError(f"Unexpected returned model for {row['fq_name']}: {resp['returned_models']}")

                # Verify all admissible candidates in this round in parallel using persistent Lean pool!
                def _check_one(item: dict):
                    return backend.check_tactic_verified(
                        meta, extra_imports, row, item["tactic"],
                        proved_decls=proved_decls_snap,
                        timeout_s=lean_timeout_s,
                        allowed_axioms=ALLOWED_TRUST_AXIOMS,
                    )

                t_l0 = time.perf_counter()
                if cands:
                    with ThreadPoolExecutor(max_workers=min(n_lean_workers, len(cands))) as ex:
                        ver_results = list(ex.map(_check_one, cands))
                else:
                    ver_results = []
                lean_wall_ms += (time.perf_counter() - t_l0) * 1e3

                rnd_attempts_log: List[dict] = []
                for pos, (item, (ok_v, dt_v, out_v, to_v, ax_v)) in enumerate(zip(cands, ver_results)):
                    if out_v.strip().startswith("LSP_BROKEN_PIPE"):
                        raise VerifierTransportError(f"Lean LSP broken pipe on {row['fq_name']} candidate {pos}")
                    if ok_v and not solved:
                        solved = True
                        solved_round = rnd
                        win_tactic = item["tactic"]
                        win_strategy = item["strategy"]
                        win_axioms = list(ax_v)
                    elif not ok_v and rnd == 1 and arm != "N0_PlainPassK":
                        round1_failures.append({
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
                        "lean_ms": round(float(dt_v), 2),
                        "err_head": "" if ok_v else _extract_concise_lean_errors(out_v, max_chars=180),
                    })

                round_logs.append({
                    "round": rnd,
                    "llm_ok": True,
                    "llm_error": str(resp.get("error", ""))[:180],
                    "prompt_chars": int(resp.get("prompt_chars", len(prompt))),
                    "llm_wall_ms": round(float(resp["wall_ms"]), 2),
                    "in_tok": int(resp["input_tokens"]),
                    "cached_tok": int(resp["cached_input_tokens"]),
                    "out_tok": int(resp["output_tokens"]),
                    "physical_llm_attempts": resp["physical_llm_attempts"],
                    "raw_candidates_returned": resp["raw_candidates_returned"],
                    "rejected_candidates": resp["rejected_candidates"],
                    "duplicate_candidates": resp["duplicate_candidates"],
                    "candidates_generated": len(cands),
                    "candidates_verified": len(ver_results),
                    "returned_models": list(resp["returned_models"]),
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

                del ver_results
                if solved:
                    break
                if rnd == 1 and max_rounds > 1:
                    if arm == "N3_Hegel_Bidirectional":
                        backward_analysis = analyze_round1_backward_constraints(
                            round1_failures=round1_failures, type_info=type_info,
                            upstream_idx=upstream_idx, wormholes=wormholes,
                        )
                    for failure in round1_failures:
                        failure["raw_out"] = _extract_concise_lean_errors(failure["raw_out"])

            total_wall_ms = (time.perf_counter() - t_thm0) * 1e3
            if solved and win_tactic is not None:
                accepted_pairs.append((dict(row, win_axioms=list(win_axioms)), win_tactic))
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
                "sig": row["sig"],
                "section_vars": list(row.get("section_vars", ())),
                "solved": solved,
                "solved_round": solved_round,
                "win_tactic": win_tactic,
                "win_strategy": win_strategy,
                "win_axioms": win_axioms,
                "llm_calls": len(round_logs),
                **{key: sum(log[key] for log in round_logs) for key in TRACK2_WORK_COUNTERS},
                "input_tokens": sum(log["in_tok"] for log in round_logs),
                "cached_input_tokens": sum(log["cached_tok"] for log in round_logs),
                "output_tokens": sum(log["out_tok"] for log in round_logs),
                "returned_models": list(dict.fromkeys(model for log in round_logs for model in log["returned_models"])),
                "llm_wall_ms": round(sum(log["llm_wall_ms"] for log in round_logs), 2),
                "lean_wall_ms": round(lean_wall_ms, 2),
                "total_wall_ms": round(total_wall_ms, 2),
                "rounds": round_logs,
            })

    # MANDATORY G0: Standalone Clean-Environment End-to-End Replay Certifier (FAIL-CLOSED!)
    replay = certify_track2_replay(meta, extra_imports, accepted_pairs, arm)
    solved_n = sum(1 for r in per_theorem if r["solved"])
    return {
        "schema_version": TRACK2_SCHEMA_VERSION,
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
        **{f"total_{key}": sum(r[key] for r in per_theorem) for key in TRACK2_WORK_COUNTERS},
        "returned_models": list(dict.fromkeys(model for r in per_theorem for model in r["returned_models"])),
        "total_input_tokens": sum(r["input_tokens"] for r in per_theorem),
        "total_cached_tokens": sum(r["cached_input_tokens"] for r in per_theorem),
        "total_output_tokens": sum(r["output_tokens"] for r in per_theorem),
        "stream_wall_s": round(time.perf_counter() - t_stream0, 2),
        "replay_certified": replay,
        "per_theorem": per_theorem,
    }


_GOAL_IDENTIFIER = re.compile(r"[^\W\d][\w'?!]*(?:\.[^\W\d][\w'?!]*)*")
_PRIMITIVE_PROJECTIONS = frozenset({
    "HAdd.hAdd", "HMul.hMul", "HSub.hSub", "HDiv.hDiv", "HMod.hMod", "HAppend.hAppend", "LT.lt", "LE.le",
    "BEq.beq", "OfNat.ofNat", "Prod.fst", "Prod.snd", "Subtype.val", "Membership.mem",
})
_REFLECTION_PRIMITIVES = (
    LANG_STOP_SYMS | _PRIMITIVE_PROJECTIONS | {name.rsplit(".", 1)[-1] for name in _PRIMITIVE_PROJECTIONS}
    | {"Nat", "Bool", "ite", "dite", "Ne", "_"}
)
_INFIX_HEAD_TAGS = {tag for _, tag in INFIX_REL_PATTERNS}


def _goal_definition_names(state: dict, *, include_heads: bool = False) -> List[str]:
    """Collect exact names from the unnotated state and the displayed goal, in order."""
    hyps = state.get("hyps", [])
    locals_ = {var for var, _ in hyps}
    locals_.update(state.get("data_vars", []))
    locals_.update(state.get("hyp_vars", []))
    goal = state.get("goal", "")
    context = "\n".join([goal, *(typ for _, typ in hyps)])
    for binders in re.findall(r"(?:[∀∃λ]!?|\bfun\b|\blet\b)\s*[({⦃]?\s*([\w'?!]+(?:[ \t]+[\w'?!]+)*)", context):
        locals_.update(binders.split())
    raw = state.get("raw_constants", [])
    raw_shorts = {name.rsplit(".", 1)[-1] for name in raw if name.partition(".")[0] not in locals_}
    names = {}
    tokens = [(name, False) for name in raw]
    for match in _GOAL_IDENTIFIER.finditer(goal):
        # A projection on a parenthesized expression has no named local receiver.
        start = match.start()
        field = start >= 2 and goal[start - 1] == "." and goal[start - 2] in ")]}⟩"
        tokens.append((match.group(), field))
    if include_heads:
        # The unnotated goal can expose extra heads beyond the raw_constants truncation.
        tokens.extend((head, False) for head in state.get("head_syms", []) if head not in _INFIX_HEAD_TAGS)
    for name, field in tokens:
        if not _GOAL_IDENTIFIER.fullmatch(name):
            continue
        components = name.split(".")
        if field or components[0] in locals_:
            fields = components if field else components[1:]
            candidates = [part for part in fields if part not in raw_shorts]
        else:
            candidates = [name] if name in raw or name not in raw_shorts else []
        for candidate in candidates:
            if not candidate.startswith("u_") and candidate not in _REFLECTION_PRIMITIVES:
                names[candidate] = None
    return list(names)


def reflect_goal_definitions(
    meta: dict, extra_imports: Sequence[str], init_states: Sequence[dict], type_info: Dict[str, dict],
) -> Dict[str, str]:
    """Read compact definition bodies from the same audited header used for the initial states."""
    names = dict.fromkeys(
        name for state in init_states for name in _goal_definition_names(state, include_heads=True)
        if type_info.get(name, {}).get("kind") not in {"structure", "inductive"}
    )
    header = "\n".join(build_header(meta, extra_imports))
    declaration = re.compile(
        rf"^(?P<attrs>(?:@\[[^\]\n]*\]\s*)*)(?:(?:private|protected|noncomputable|unsafe)\s+)*"
        rf"(?P<kind>def|abbrev)\s+(?P<name>{_GOAL_IDENTIFIER.pattern})(?:\.\{{[^}}\n]*\}})?\s*:",
        re.MULTILINE,
    )

    def read_definition(name: str) -> Optional[Tuple[str, str, str]]:
        code = f"{header}\n\nset_option pp.notation false in\n#print {name}\n"
        rc, output, _, timed_out = run_lean_subprocess(code, timeout_s=4.0)
        if timed_out or rc != 0:
            return None
        match = declaration.search(output)
        if not match:
            return None
        # Lean prints the declaration's := at the end of its type, before the body.
        parts = re.split(r"\s+:=[ \t]*\n", output[match.end():], maxsplit=1)
        if len(parts) == 1:
            parts = re.split(r"\s+:=\s+", parts[0], maxsplit=1)
        if len(parts) != 2:
            return None
        sig, body = (" ".join(part.split()) for part in parts)
        sig = re.sub(r"\bautoParam (\([^()]*\)|[\w.]+) [\w.]*_auto_\d+\b", r"\1", sig)
        full_name = match["name"]
        tag = "@[irreducible] " if re.search(r"\birreducible\b", match["attrs"]) else ""
        prefix = f"{tag}{match['kind']} {full_name} : "
        # Reserve room for the body even when a dependent type is very long.
        sig_room = max(1, 280 - len(prefix) - len(" := ") - min(130, len(body)))
        if len(sig) > sig_room:
            sig = sig[:sig_room - 1].rstrip() + "…"
        summary = f"{prefix}{sig} := {body}"
        if len(summary) > 280:
            summary = summary[:279].rstrip() + "…"
        return name, full_name, summary

    definitions: Dict[str, str] = {}
    short_aliases: Dict[str, Set[str]] = defaultdict(set)
    with ThreadPoolExecutor(max_workers=6) as executor:
        for result in executor.map(read_definition, list(names)[:40]):
            if result:
                queried, full_name, summary = result
                definitions[queried] = definitions[full_name] = summary
                short_aliases[full_name.rsplit(".", 1)[-1]].add(full_name)
    for short, matches in short_aliases.items():
        if len(matches) == 1:
            definitions.setdefault(short, definitions[next(iter(matches))])
    return definitions


def prepare_module_context(mod_spec: dict, *, parsed_module: Optional[Tuple[dict, Sequence[dict]]] = None) -> dict:
    """Prepare shared read-only Lean reflection + upstream DAG context ONCE per module across all 4 arms."""
    rel_path = mod_spec["module"]
    extra_imports = list(mod_spec["extra_imports"])
    meta, all_cands = (parse_file_preamble_and_theorems(rel_path, max_cands=200)
                       if parsed_module is None else parsed_module)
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
    _require_initial_goals(target_rows, raw_sts)
    type_info = reflect_types_and_relations(meta, extra_imports, raw_sts)
    with ThreadPoolExecutor(max_workers=5) as ex:
        init_states = [st for st, _ in ex.map(lambda r: get_initial_state(meta, extra_imports, r, type_info=type_info), target_rows)]
    _require_initial_goals(target_rows, init_states)
    def_info = reflect_goal_definitions(meta, extra_imports, init_states, type_info)
    upstream_idx = UpstreamDAGIndex(rel_path, meta["imports"], max_depth=4, max_files=80)
    return {
        "meta": meta,
        "target_rows": target_rows,
        "init_states": init_states,
        "type_info": type_info,
        "def_info": def_info,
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
    if not modules or not arms or any(arm not in TRACK2_ARMS for arm in arms) or n_boot < 1:
        raise ValueError("Track-2 analysis requires selected modules, known arms and positive bootstrap count")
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
            **{f"total_{k}": sum(data[(m["label"], a)][f"total_{k}"] for m in modules) for k in TRACK2_WORK_COUNTERS},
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
            for drop_f in sorted(fam_to_mods) if len(fam_to_mods) > 1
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
            "lofo_all_positive": all(v > 0 for v in rc["lofo_raw"].values()) if rc["lofo_raw"] else None,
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
                valid, reason = run_stage2b_holdout.validate_checkpoint(
                    sd, expected_sha=expected_sha,
                    expected_budget=run_stage2b_holdout.BUDGET_PROFILES["wall_only_5s"],
                    expected_backend="persistent", expected_n_workers=4, mod_spec=m,
                    expected_ordering="source", expected_arm="CTMR_Flat",
                )
                if not valid:
                    raise RuntimeError(f"FAIL-CLOSED invalid symbolic checkpoint {sp.name}: {reason}")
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
    if full_arms_ok and len(modules) == 20:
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
        gates["ROUTE_A_OVERALL"] = "INCOMPLETE_MODULE_SET" if full_arms_ok else "INCOMPLETE_ARM_SET"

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

def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _existing_checkpoint_valid(path: Path, mod_spec: dict, arm: str, manifest_sha: str, config: dict) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        return False
    valid, _ = validate_track2_checkpoint(
        payload, expected_sha=manifest_sha, expected_config=config, mod_spec=mod_spec, expected_arm=arm,
    )
    return valid


def _run_track2_cell(
    exp_dir: Path, mod_spec: dict, arm: str, manifest_sha: str, config: dict,
    proposer: CodexTacticProposer, prepared_module_ctx: dict,
) -> Optional[str]:
    cp = _track2_ckpt_path(exp_dir, mod_spec["label"], arm)
    lock = cp.with_suffix(".lock")
    fd = None
    for _claim_try in range(2):
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            break
        except FileExistsError as exc:
            # Recover stale lock left behind by an abruptly killed PID (`P1-11`).
            stale = False
            try:
                old_pid = int(lock.read_text(encoding="utf-8").strip())
                if old_pid > 0:
                    try:
                        os.kill(old_pid, 0)
                    except ProcessLookupError:
                        stale = True
                    except PermissionError:
                        stale = False
            except (OSError, ValueError):
                stale = False
            if stale and _claim_try == 0:
                lock.unlink(missing_ok=True)
                continue
            raise RuntimeError(f"Track-2 cell already claimed: {lock}") from exc
    assert fd is not None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as claim:
            claim.write(str(os.getpid()))
        if _existing_checkpoint_valid(cp, mod_spec, arm, manifest_sha, config):
            return None
        if proposer.stop_event.is_set():
            raise QuotaCircuitBreakerError("Quota breaker stopped pending Track-2 cell")
        res = run_single_track2_stream(
            mod_spec=mod_spec, manifest_sha=manifest_sha, arm=arm, proposer=proposer,
            config=config, prepared_module_ctx=prepared_module_ctx,
        )
        valid, reason = validate_track2_checkpoint(
            res, expected_sha=manifest_sha, expected_config=config, mod_spec=mod_spec, expected_arm=arm,
        )
        if not valid:
            raise RuntimeError(f"FAIL-CLOSED post-run validation failed for {cp.name}: {reason}")
        _atomic_write_json(cp, res)
        return (f"{mod_spec['label']:24s} {arm:24s} | solved={res['solved']}/{res['n']} "
                f"(R1={res['solved_round1']}, R2={res['solved_round2']}) | "
                f"calls={res['total_llm_calls']} | wall={res['stream_wall_s']:.1f}s | replay=OK")
    finally:
        lock.unlink()


def _select_labels(raw: str, available: Sequence[str], option: str) -> List[str]:
    labels = [part.strip() for part in raw.split(",")]
    if any(label not in available for label in labels) or len(set(labels)) != len(labels):
        raise ValueError(f"Unknown, empty or duplicate label in {option}: {raw!r}")
    return labels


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
        "llm_timeout_s": llm_timeout_s, "max_retries": proposer.max_retries, "protocol_version": TRACK2_PROTOCOL_VERSION,
    }
    totals = {a: [0, 0, 0, 0] for a in TRACK2_ARMS}  # [solved, n, calls, out_tok]

    for label, rel in dev_specs:
        meta, cands = parse_file_preamble_and_theorems(rel, max_cands=60)
        extra_imports, aud = select_safe_extra_imports(meta, cands)
        # Pick evenly spaced Dev theorems so difficulty is genuinely mixed
        elig = aud["eligible_rows"]
        step = max(1, len(elig) // max(1, n_per_mod))
        picked = [elig[min(len(elig) - 1, i * step)] for i in range(n_per_mod)]
        mod_spec = {
            "family": "Dev", "label": label, "module": rel, "extra_imports": extra_imports,
            "track2_neural_panel_indices": list(range(len(picked))),
            "targets": [{"fq_name": r["fq_name"]} for r in picked],
        }
        prep = prepare_module_context(mod_spec, parsed_module=(meta, picked))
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
    ap.add_argument("--llm-timeout-s", type=int, help="Per-attempt timeout (default: 240s for ultra/max/xhigh, 90s otherwise)")
    ap.add_argument("--lean-workers", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel (module, arm) streams (audit scale-safety if >=2!)")
    ap.add_argument("--arms", type=str, default=",".join(TRACK2_ARMS))
    ap.add_argument("--modules", type=str, help="Optional comma-separated module labels")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()

    arms = _select_labels(args.arms, TRACK2_ARMS, "--arms")
    eff_llm_to = args.llm_timeout_s
    if eff_llm_to is None:
        eff_llm_to = 240 if args.effort in ("xhigh", "max", "ultra") else 90
    if args.concurrency < 1 or args.n_boot < 1 or args.dev_n < 1:
        ap.error("concurrency, n-boot and dev-n must be positive")
    config = {
        "model": args.model,
        "effort": args.effort,
        "max_rounds": int(args.max_rounds),
        "k_per_round": int(args.k_per_round),
        "lean_timeout_s": float(args.lean_timeout_s),
        "lean_workers": int(args.lean_workers),
        "llm_timeout_s": eff_llm_to,
        "max_retries": 2,
        "protocol_version": TRACK2_PROTOCOL_VERSION,
    }
    if not _valid_track2_config(config):
        ap.error("invalid Track-2 configuration (expected positive finite budgets and 1 or 2 rounds)")
    if args.dev_smoke:
        if args.modules is not None or args.analyze_only:
            ap.error("--modules and --analyze-only select Holdout checkpoints and cannot be used with --dev-smoke")
        run_dev_smoke(args.model, args.effort, args.k_per_round, args.max_rounds, args.dev_n, eff_llm_to)
        return
    if (args.max_rounds, args.k_per_round) != (2, 4):
        ap.error("scored Track-2 runs require exactly 2 rounds and 4 candidates per round")

    manifest = load_verified_manifest(MANIFEST_PATH)
    expected_sha = manifest["manifest_sha256"]
    modules = manifest["modules"]
    if args.modules is not None:
        selected = _select_labels(args.modules, [m["label"] for m in modules], "--modules")
        modules = [m for m in modules if m["label"] in selected]

    exp_dir = TRACK2_RESULTS_ROOT / args.exp_name
    if not args.analyze_only:
        exp_dir.mkdir(parents=True, exist_ok=True)
        proposer = CodexTacticProposer(
            model=args.model, effort=args.effort, timeout_s=eff_llm_to, max_retries=config["max_retries"],
        )
        pending = [
            (m, arm) for m in modules for arm in arms
            if not _existing_checkpoint_valid(_track2_ckpt_path(exp_dir, m["label"], arm), m, arm, expected_sha, config)
        ]
        print(f"[track2] exp={args.exp_name} | pending={len(pending)} | concurrency={args.concurrency}", flush=True)
        needed = {m["label"] for m, _ in pending}
        contexts = {m["label"]: prepare_module_context(m) for m in modules if m["label"] in needed}

        def execute(m: dict, arm: str) -> Optional[str]:
            return _run_track2_cell(exp_dir, m, arm, expected_sha, config, proposer, contexts[m["label"]])

        if args.concurrency == 1:
            for m, arm in pending:
                print(execute(m, arm) or f"{m['label']}/{arm} already complete", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = {executor.submit(execute, m, arm) for m, arm in pending}
                try:
                    for future in as_completed(futures):
                        futures.remove(future)
                        print(future.result() or "Already complete", flush=True)
                except QuotaCircuitBreakerError:
                    proposer.stop_event.set()
                    for future in futures:
                        future.cancel()
                    raise

    summary = analyze_track2_experiment({**manifest, "modules": modules}, exp_dir, arms, config, n_boot=args.n_boot)
    full_panel = len(modules) == 20 and len(modules) == len(manifest["modules"]) and set(arms) == set(TRACK2_ARMS)
    filename = "_TRACK2_SUMMARY.json" if full_panel else "_TRACK2_SUMMARY_PARTIAL.json"
    out_p = exp_dir / filename
    _atomic_write_json(out_p, summary)
    print(f"\n=== TRACK-2 SUMMARY ({len(modules)} MODULES, {len(arms)} ARMS) ===", flush=True)
    for a, s in summary["arm_summary"].items():
        print(
            f"  {a:24s} | {s['solve_rate']*100:5.2f}% ({s['solved_total']:3d}/{s['target_total']}) | "
            f"R1={s['solved_round1']:2d} R2={s['solved_round2']:2d} | calls={s['total_llm_calls']:3d} | "
            f"mean_wall={s['mean_total_wall_ms']/1000:.1f}s",
            flush=True,
        )
    print("\n=== TRACK-2 FIXED CONTRASTS (MODULE CLUSTER BOOTSTRAP) ===", flush=True)
    for cid, c in summary["comparisons"].items():
        lofo = c["lofo_all_positive"] if c["lofo_all_positive"] is not None else "n/a"
        print(
            f"  {cid:26s} | Δ={c['delta_pp']:+6.2f} pp | CI95={c['ci95_strat_pp']} | "
            f"SimulCI={c['simul_ci95_bonf_pp']} | p_holm={c['p_holm']:.4f} | "
            f"fams+={c['families_positive']}/{len(c['family_deltas_pp'])} | LOFO+={lofo}",
            flush=True,
        )
    if summary.get("hybrid_with_stage2b_symbolic"):
        hs = summary["hybrid_with_stage2b_symbolic"]
        panel_size = summary["arm_summary"][arms[0]]["target_total"]
        print(f"\n=== HYBRID WITH STAGE-2B SYMBOLIC ({hs['symbolic_arm']}: {hs['symbolic_solved_on_track2']}/{panel_size}) ===", flush=True)
        for a, hv in hs["by_neural_arm"].items():
            print(
                f"  Symbolic ∪ {a:24s} | {hv['union_solved']:3d}/{panel_size} ({hv['union_rate']*100:5.1f}%) | "
                f"+{hv['delta_over_symbolic_pp']:.2f} pp (unique neural rescues={hv['unique_neural_rescues']})",
                flush=True,
            )
    print(f"\nGATES: {summary['gates']}", flush=True)
    print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
