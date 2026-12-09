"""
Hegel v2 SciGym — Zero-Leakage Isolated LLM Interface (`zl701465` Codex CLI + Scripted Mock Backend).

Security, Token-Budget & Call-Ceiling Guarantees (`03_web_diagnosis.md`, `02_codex_audit.md` & User Mandate):
  1. Strictly pins `env["CODEX_ROUTER_ACCOUNT"] = "zl701465"` and disables backup failover (`CODEX_ROUTER_BACKUP_AUTO_REDEEM=0`).
     Verifies routed account stderr receipt when present; fails closed on any non-`zl701465` account configuration.
  2. Executes EVERY `codex exec` subprocess inside a brand-new empty temporary directory outside the repository
     (`tempfile.mkdtemp(prefix="hegel_v2_llm_sandbox_")`), removed immediately in `finally:`, with full Codex v0.174.0
     lockdown flags (`--ignore-user-config`, `--ignore-rules`, `-s read-only`, `--ephemeral`, `--skip-git-repo-check`,
     `web_search="disabled"`, `mcp_servers={}`, `default_permissions="none"`, `permissions.none.filesystem={}`,
     `permissions.none.network={enabled=false}`, all tool/plugin/memory/hook/browser features disabled, and
     `-c model_max_output_tokens=2000`).
  3. Enforces a strict **12,000-token input cap** (`truncate_prompt_to_token_budget` via `estimate_tokens`) and
     **2,000-token output cap** (`-c model_max_output_tokens=2000` + receipt telemetry) uniformly across all 6 paid arms.
  4. Defaults to `max_transport_retries=0` and `timeout_sec=240` so each slot launches **at most 1 CLI subprocess**
     (enforcing the mathematical hard ceiling of `4` launches/episode and `240` launches across 60 Pilot-10 cells!),
     with explicit `cli_launches` and `total_cli_launches` receipts and zero extra repair calls on malformed JSON.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

PINNED_CODEX_ACCOUNT = "zl701465"
DEFAULT_CODEX_BIN = "/home/erzhu419/.local/bin/codex"
TRUNCATION_MARKER = "\n...[UNIFORM_CONTEXT_TRUNCATION]...\n"

DEFAULT_MAX_INPUT_TOKENS = 12000
DEFAULT_MAX_OUTPUT_TOKENS = 2000

CODEX_V0174_LOCKDOWN_FLAGS: tuple[str, ...] = (
    "--ignore-user-config",
    "--ignore-rules",
    "-s",
    "read-only",
    "--ephemeral",
    "--skip-git-repo-check",
    "-c",
    'web_search="disabled"',
    "-c",
    "mcp_servers={}",
    "-c",
    'default_permissions="none"',
    "-c",
    "permissions.none.filesystem={}",
    "-c",
    "permissions.none.network={enabled=false}",
    "-c",
    "features.shell_tool=false",
    "-c",
    "features.unified_exec=false",
    "-c",
    "features.code_mode_host=false",
    "-c",
    "features.plugins=false",
    "-c",
    "features.remote_plugin=false",
    "-c",
    "features.memories=false",
    "-c",
    "features.view_image=false",
    "-c",
    "features.apps=false",
    "-c",
    "features.browser_use=false",
    "-c",
    "features.computer_use=false",
    "-c",
    "features.hooks=false",
    "-c",
    "features.sleep_tool=false",
)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_ROUTED_ALIAS_RE = re.compile(r"\[codex-router\]\s+routed\s+to\s+([^\s(]+)")
_NON_WS_TOKEN_RE = re.compile(r"\S+")

_TIKTOKEN_ENC: Any = None
_TIKTOKEN_PROBED = False


@runtime_checkable
class LLMClient(Protocol):
    """Uniform slot-metered LLM client interface shared identically across all 6 paid arms."""

    def _reserve_global_launch_slot(self, slot_meta: dict[str, Any]) -> tuple[bool, int]:
        """
        Atomically reserves and records one live CLI launch in the append-only persistent ledger
        BEFORE spawning `codex exec`, strictly enforcing `max_global_launches` (e.g. 240) across
        all concurrent workers, circuit-breaker trips, crashes, and restarts!
        """
        if self.launch_ledger_path is None:
            return True, self.total_cli_launches + 1
        self.launch_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.launch_ledger_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.seek(0)
                existing = sum(1 for ln in fh if ln.strip())
                if self.max_global_launches is not None and existing >= self.max_global_launches:
                    return False, existing
                rec = {
                    "ts": round(time.time(), 3),
                    "pid": os.getpid(),
                    "account": PINNED_CODEX_ACCOUNT,
                    "model": self.model,
                    "effort": self.effort,
                    "model_id": slot_meta.get("model_id"),
                    "arm": slot_meta.get("arm"),
                    "slot": slot_meta.get("slot"),
                }
                fh.seek(0, os.SEEK_END)
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                return True, existing + 1
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def call(self, prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        ...


def _get_tiktoken_encoding() -> Any:
    global _TIKTOKEN_ENC, _TIKTOKEN_PROBED
    if not _TIKTOKEN_PROBED:
        _TIKTOKEN_PROBED = True
        try:
            import tiktoken  # type: ignore[import-not-found]

            try:
                _TIKTOKEN_ENC = tiktoken.get_encoding("o200k_base")
            except Exception:
                _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENC = None
    return _TIKTOKEN_ENC


def estimate_tokens(text: str) -> int:
    """
    Deterministic token estimator: uses `tiktoken` (`o200k_base` / `cl100k_base`) when installed,
    otherwise a strictly conservative upper bound counting every alphanumeric word AND every
    punctuation/symbol token (`[A-Za-z0-9_]+|[^\\sA-Za-z0-9_]`) as well as `ceil(len(text) / 3.0)`
    so dense numeric/JSON punctuation (e.g. `1,2,3,...`) is never undercounted.
    """
    if not text:
        return 0
    enc = _get_tiktoken_encoding()
    if enc is not None:
        return len(enc.encode(text))
    gran_tokens = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))
    return max(math.ceil(len(text) / 3.0), gran_tokens)


def truncate_prompt_uniformly(prompt: str, max_input_chars: int = 44000) -> str:
    """
    Uniformly truncates oversized prompts by character count (`<= max_input_chars`),
    preserving 65% head (system + parsimony instructions) and 35% tail (slot schema).
    """
    if max_input_chars <= 0:
        raise ValueError(f"max_input_chars must be positive, got {max_input_chars}")
    if len(prompt) <= max_input_chars:
        return prompt
    if max_input_chars <= len(TRUNCATION_MARKER) + 32:
        return prompt[:max_input_chars]
    avail = max_input_chars - len(TRUNCATION_MARKER)
    head_len = int(avail * 0.65)
    tail_len = avail - head_len
    return prompt[:head_len] + TRUNCATION_MARKER + prompt[-tail_len:]


def truncate_prompt_to_token_budget(prompt: str, max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS) -> str:
    """
    Enforces the registered `max_input_tokens` (default `12,000` tokens) uniformly across all 6 paid arms,
    preserving both the top system/parsimony header and the bottom slot response schema.
    Guarantees `estimate_tokens(result) <= max_input_tokens`.
    """
    if max_input_tokens <= 0:
        raise ValueError(f"max_input_tokens must be positive, got {max_input_tokens}")
    if estimate_tokens(prompt) <= max_input_tokens:
        return prompt

    enc = _get_tiktoken_encoding()
    if enc is not None:
        toks = enc.encode(prompt)
        marker_toks = enc.encode(TRUNCATION_MARKER)
        if max_input_tokens <= len(marker_toks) + 8:
            out_s = enc.decode(toks[:max_input_tokens])
            while out_s and estimate_tokens(out_s) > max_input_tokens:
                out_s = out_s[:-1]
            return out_s
        avail = max_input_tokens - len(marker_toks)
        while avail > 0:
            head_t = int(avail * 0.65)
            tail_t = avail - head_t
            cand = enc.decode(toks[:head_t]) + TRUNCATION_MARKER + (enc.decode(toks[-tail_t:]) if tail_t > 0 else "")
            if estimate_tokens(cand) <= max_input_tokens:
                return cand
            avail -= 1
        return ""

    # Deterministic binary search over character budget under conservative `estimate_tokens`
    if max_input_tokens * 3 <= len(TRUNCATION_MARKER) + 32:
        cand_small = prompt[: max_input_tokens * 3]
        while cand_small and estimate_tokens(cand_small) > max_input_tokens:
            cand_small = cand_small[:-1]
        return cand_small

    lo = 1
    hi = len(prompt)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = truncate_prompt_uniformly(prompt, mid)
        if estimate_tokens(cand) <= max_input_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _enforce_input_budgets(prompt: str, max_input_tokens: int, max_input_chars: int | None) -> str:
    eff = truncate_prompt_to_token_budget(prompt, max_input_tokens=max_input_tokens)
    if max_input_chars is not None and len(eff) > max_input_chars:
        eff = truncate_prompt_uniformly(eff, max_input_chars=max_input_chars)
        if estimate_tokens(eff) > max_input_tokens:
            eff = truncate_prompt_to_token_budget(eff, max_input_tokens=max_input_tokens)
    return eff


def extract_first_json_object(raw_text: str) -> dict[str, Any] | None:
    """
    Extracts the first valid JSON object (`dict`) from either raw text or fenced ```json ... ``` blocks.
    Never raises; returns `None` if no valid JSON dictionary is present.
    """
    if not isinstance(raw_text, str):
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None

    try:
        direct = json.loads(stripped)
        if isinstance(direct, dict):
            return direct
    except Exception:
        pass

    decoder = json.JSONDecoder()

    for match in _FENCED_JSON_RE.finditer(raw_text):
        block = match.group(1).strip()
        if not block:
            continue
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        for idx, ch in enumerate(block):
            if ch == "{":
                try:
                    obj, _ = decoder.raw_decode(block, idx)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    continue

    for idx, ch in enumerate(raw_text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(raw_text, idx)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue

    return None


def _is_transient_transport_failure(returncode: int, stderr_text: str, stdout_text: str) -> bool:
    """
    Distinguishes transient transport / 429 / capacity errors when `max_transport_retries > 0` is
    explicitly opted into in non-ceiling debug tests. Default production `max_transport_retries=0`
    never retries so CLI launches strictly obey `<= 1` per slot (`<= 240` across Pilot-10).
    """
    if returncode == 0:
        return False
    combined = f"{stderr_text}\n{stdout_text}".lower()
    permanent_markers = (
        "unrecognized codex subcommand",
        "account isolation breach",
        "unexpected argument",
        "invalid value for",
        "unknown option",
        "no such file or directory",
    )
    if any(m in combined for m in permanent_markers):
        return False
    transient_markers = (
        "429",
        "rate limit",
        "too many requests",
        "timeout",
        "timed out",
        "connection",
        "network",
        "econnreset",
        "500",
        "502",
        "503",
        "504",
        "overloaded",
        "temporarily unavailable",
        "try again",
        "stream disconnected",
        "broken pipe",
    )
    if any(m in combined for m in transient_markers):
        return True
    return returncode != 0 and "routingerror" not in combined


class CodexCLIZl701465Client:
    """
    Production zero-leakage Codex CLI client strictly pinned to `CODEX_ROUTER_ACCOUNT=zl701465`,
    full Codex v0.174.0 filesystem/network/tool/config lockdown, `12,000` input token cap,
    `2,000` output token cap (`-c model_max_output_tokens=2000`), and `max_transport_retries=0`
    (hard 1-launch-per-slot ceiling).
    """

    def __init__(
        self,
        model: str = "gpt-6.2-sol",
        effort: str = "medium",
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        max_input_chars: int | None = None,
        max_output_tokens_hint: int | None = None,
        timeout_sec: int = 240,
        max_transport_retries: int = 0,
        circuit_breaker_threshold: int = 3,
        codex_bin: str = DEFAULT_CODEX_BIN,
        backoff_schedule_sec: Sequence[float] = (2.0, 6.0),
        sleep_fn: Callable[[float], None] = time.sleep,
        launch_ledger_path: str | Path | None = None,
        max_global_launches: int | None = None,
    ) -> None:
        if effort not in ("low", "medium", "high", "xhigh"):
            raise ValueError(f"Unsupported reasoning effort: {effort!r}")
        if max_transport_retries < 0:
            raise ValueError("max_transport_retries must be >= 0")
        env_acct = os.environ.get("CODEX_ROUTER_ACCOUNT", "").strip()
        if env_acct and env_acct != PINNED_CODEX_ACCOUNT:
            raise RuntimeError(
                f"Account mandate violation: environment CODEX_ROUTER_ACCOUNT={env_acct!r} != {PINNED_CODEX_ACCOUNT!r}"
            )
        eff_out_tokens = int(max_output_tokens_hint) if max_output_tokens_hint is not None else int(max_output_tokens)
        if max_input_tokens <= 0 or eff_out_tokens <= 0:
            raise ValueError("Token budgets must be positive")

        self.model = model
        self.effort = effort
        self.max_input_tokens = int(max_input_tokens)
        self.max_output_tokens = eff_out_tokens
        self.max_output_tokens_hint = eff_out_tokens
        self.max_input_chars = int(max_input_chars) if max_input_chars is not None else None
        self.timeout_sec = int(timeout_sec)
        self.max_transport_retries = int(max_transport_retries)
        self.circuit_breaker_threshold = int(circuit_breaker_threshold)
        self.codex_bin = str(codex_bin)
        self.backoff_schedule_sec = tuple(float(x) for x in backoff_schedule_sec)
        self._sleep_fn = sleep_fn
        self.launch_ledger_path = Path(launch_ledger_path) if launch_ledger_path is not None else None
        self.max_global_launches = int(max_global_launches) if max_global_launches is not None else None

        self.consecutive_transport_failures = 0
        self.total_calls = 0
        self.total_cli_launches = 0
        self.live_cli_launches = 0
        self.mock_slot_calls = 0
        self.total_transport_retries = 0
        self.call_history: list[dict[str, Any]] = []

    def _build_isolated_env(self) -> dict[str, str]:
        caller_acct = os.environ.get("CODEX_ROUTER_ACCOUNT", "").strip()
        if caller_acct and caller_acct != PINNED_CODEX_ACCOUNT:
            raise RuntimeError(
                f"Account mandate violation at call time: CODEX_ROUTER_ACCOUNT={caller_acct!r} != {PINNED_CODEX_ACCOUNT!r}"
            )
        env = dict(os.environ)
        env["CODEX_ROUTER_ACCOUNT"] = PINNED_CODEX_ACCOUNT
        env["CODEX_ROUTER_BACKUP_AUTO_REDEEM"] = "0"
        env.pop("CODEX_ROUTER_DISABLED", None)
        env.pop("CODEX_ROUTER_ALLOW_REMOTE_PLUGINS", None)
        return env

    def _build_command(self, out_path: Path) -> list[str]:
        return [
            self.codex_bin,
            "exec",
            *CODEX_V0174_LOCKDOWN_FLAGS,
            "-c",
            f"model_max_output_tokens={self.max_output_tokens}",
            "-m",
            self.model,
            "-c",
            f"model_reasoning_effort={self.effort}",
            "-o",
            str(out_path),
            "-",
        ]

    def _reserve_global_launch_slot(self, slot_meta: dict[str, Any]) -> tuple[bool, int]:
        """
        Atomically reserves and records one live CLI launch in the append-only persistent ledger
        BEFORE spawning `codex exec`, strictly enforcing `max_global_launches` (e.g. 240) across
        all concurrent workers, circuit-breaker trips, crashes, and restarts!
        """
        if self.launch_ledger_path is None:
            return True, self.total_cli_launches + 1
        self.launch_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.launch_ledger_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.seek(0)
                existing = sum(1 for ln in fh if ln.strip())
                if self.max_global_launches is not None and existing >= self.max_global_launches:
                    return False, existing
                rec = {
                    "ts": round(time.time(), 3),
                    "pid": os.getpid(),
                    "account": PINNED_CODEX_ACCOUNT,
                    "model": self.model,
                    "effort": self.effort,
                    "model_id": slot_meta.get("model_id"),
                    "arm": slot_meta.get("arm"),
                    "slot": slot_meta.get("slot"),
                }
                fh.seek(0, os.SEEK_END)
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                return True, existing + 1
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def call(self, prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        effective_prompt = _enforce_input_budgets(
            prompt,
            max_input_tokens=self.max_input_tokens,
            max_input_chars=self.max_input_chars,
        )
        input_chars = len(effective_prompt)
        est_in_tokens = estimate_tokens(effective_prompt)
        self.total_calls += 1

        if self.consecutive_transport_failures >= self.circuit_breaker_threshold:
            wall = round(time.perf_counter() - t0, 4)
            res = {
                "raw_text": "",
                "parsed_json": None,
                "parse_ok": False,
                "cli_launches": 0,
                "live_cli_launches": 0,
                "mock_slot_calls": 0,
                "is_mock_backend": False,
                "input_chars": input_chars,
                "output_chars": 0,
                "estimated_input_tokens": est_in_tokens,
                "estimated_output_tokens": 0,
                "output_within_2000_tokens": True,
                "wall_sec": wall,
                "model": self.model,
                "effort": self.effort,
                "account": PINNED_CODEX_ACCOUNT,
                "error": f"circuit_breaker_open(consecutive_failures={self.consecutive_transport_failures})",
            }
            self.call_history.append({"slot_meta": dict(slot_meta), "result_meta": dict(res)})
            return res

        env = self._build_isolated_env()
        last_err: str | None = None
        raw_text = ""
        launches_this_call = 0

        for attempt in range(self.max_transport_retries + 1):
            admitted_global, global_count = self._reserve_global_launch_slot(slot_meta)
            if not admitted_global:
                last_err = f"global_launch_ceiling_reached({global_count}/{self.max_global_launches})"
                break
            sandbox_dir = tempfile.mkdtemp(prefix="hegel_v2_llm_sandbox_")
            out_fd, out_path_str = tempfile.mkstemp(prefix="hegel_v2_llm_out_", suffix=".txt")
            os.close(out_fd)
            out_path = Path(out_path_str)
            try:
                cmd = self._build_command(out_path)
                launches_this_call += 1
                self.total_cli_launches += 1
                self.live_cli_launches += 1
                proc = subprocess.run(
                    cmd,
                    input=effective_prompt,
                    cwd=sandbox_dir,
                    env=env,
                    text=True,
                    encoding="utf-8",
                    capture_output=True,
                    timeout=self.timeout_sec,
                    check=False,
                )

                stderr_txt = proc.stderr or ""
                stdout_txt = proc.stdout or ""

                routed_match = _ROUTED_ALIAS_RE.search(stderr_txt)
                if routed_match and routed_match.group(1).strip() != PINNED_CODEX_ACCOUNT:
                    wrong_alias = routed_match.group(1).strip()
                    raise RuntimeError(
                        f"Account isolation breach: codex-router selected {wrong_alias!r} instead of {PINNED_CODEX_ACCOUNT!r}"
                    )

                file_out = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
                candidate_text = file_out if file_out.strip() else stdout_txt

                if proc.returncode == 0:
                    self.consecutive_transport_failures = 0
                    raw_text = candidate_text
                    est_out_tokens = estimate_tokens(raw_text)
                    within_out = est_out_tokens <= self.max_output_tokens
                    if not within_out:
                        parsed = None
                        parse_ok = False
                        err_msg: str | None = f"output_token_limit_exceeded({est_out_tokens}>{self.max_output_tokens})"
                    else:
                        parsed = extract_first_json_object(raw_text)
                        parse_ok = parsed is not None
                        err_msg = None if parse_ok else "malformed_json_output"
                    wall = round(time.perf_counter() - t0, 4)
                    res = {
                        "raw_text": raw_text,
                        "parsed_json": parsed,
                        "parse_ok": parse_ok,
                        "cli_launches": launches_this_call,
                        "live_cli_launches": launches_this_call,
                        "mock_slot_calls": 0,
                        "is_mock_backend": False,
                        "input_chars": input_chars,
                        "output_chars": len(raw_text),
                        "estimated_input_tokens": est_in_tokens,
                        "estimated_output_tokens": est_out_tokens,
                        "output_within_2000_tokens": within_out,
                        "wall_sec": wall,
                        "model": self.model,
                        "effort": self.effort,
                        "account": PINNED_CODEX_ACCOUNT,
                        "error": err_msg,
                    }
                    self.call_history.append(
                        {"slot_meta": dict(slot_meta), "result_meta": {k: v for k, v in res.items() if k != "raw_text"}}
                    )
                    return res

                err_snippet = (stderr_txt.strip() or stdout_txt.strip() or f"returncode={proc.returncode}")[:240]
                last_err = f"subprocess_error(rc={proc.returncode}): {err_snippet}"
                is_transient = _is_transient_transport_failure(proc.returncode, stderr_txt, stdout_txt)

            except subprocess.TimeoutExpired:
                last_err = f"timeout_expired({self.timeout_sec}s)"
                is_transient = True
            finally:
                try:
                    if out_path.exists():
                        out_path.unlink()
                except Exception:
                    pass
                shutil.rmtree(sandbox_dir, ignore_errors=True)

            if is_transient and attempt < self.max_transport_retries:
                self.total_transport_retries += 1
                delay = (
                    self.backoff_schedule_sec[attempt]
                    if attempt < len(self.backoff_schedule_sec)
                    else self.backoff_schedule_sec[-1]
                )
                self._sleep_fn(delay)
                continue
            break

        self.consecutive_transport_failures += 1
        est_out_tokens = estimate_tokens(raw_text)
        wall = round(time.perf_counter() - t0, 4)
        res = {
            "raw_text": raw_text,
            "parsed_json": None,
            "parse_ok": False,
            "cli_launches": launches_this_call,
            "live_cli_launches": launches_this_call,
            "mock_slot_calls": 0,
            "is_mock_backend": False,
            "input_chars": input_chars,
            "output_chars": len(raw_text),
            "estimated_input_tokens": est_in_tokens,
            "estimated_output_tokens": est_out_tokens,
            "output_within_2000_tokens": est_out_tokens <= self.max_output_tokens,
            "wall_sec": wall,
            "model": self.model,
            "effort": self.effort,
            "account": PINNED_CODEX_ACCOUNT,
            "error": last_err or "unknown_transport_error",
        }
        self.call_history.append(
            {"slot_meta": dict(slot_meta), "result_meta": {k: v for k, v in res.items() if k != "raw_text"}}
        )
        return res


class ScriptedMockLLMClient:
    """
    Deterministic zero-cost scripted LLM backend for parity, token-budget, slot-accounting, and malformed-JSON testing.
    """

    def __init__(
        self,
        script: dict[Any, Any] | list[Any] | Callable[[str, dict[str, Any]], Any] | None = None,
        *,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        max_input_chars: int | None = None,
        model: str = "gpt-6.2-sol",
        effort: str = "medium",
        account: str = PINNED_CODEX_ACCOUNT,
    ) -> None:
        self.script = script if script is not None else {}
        self.max_input_tokens = int(max_input_tokens)
        self.max_output_tokens = int(max_output_tokens)
        self.max_input_chars = int(max_input_chars) if max_input_chars is not None else None
        self.model = model
        self.effort = effort
        self.account = account
        self.total_cli_launches = 0
        self.live_cli_launches = 0
        self.mock_slot_calls = 0
        self.calls: list[dict[str, Any]] = []
        self._seq_cursor = 0

    def _resolve_payload(self, effective_prompt: str, slot_meta: dict[str, Any]) -> Any:
        if callable(self.script):
            return self.script(effective_prompt, slot_meta)
        if isinstance(self.script, list):
            if self._seq_cursor >= len(self.script):
                raise IndexError(f"ScriptedMockLLMClient exhausted {len(self.script)} scripted responses")
            item = self.script[self._seq_cursor]
            self._seq_cursor += 1
            return item
        if isinstance(self.script, dict):
            arm = str(slot_meta.get("arm", ""))
            slot = int(slot_meta.get("slot", -1))
            mid = str(slot_meta.get("model_id", ""))
            for key in (
                (mid, arm, slot),
                f"{mid}:{arm}:{slot}",
                (arm, slot),
                f"{arm}:{slot}",
                slot,
                str(slot),
                "default",
            ):
                if key in self.script:
                    val = self.script[key]
                    return val(effective_prompt, slot_meta) if callable(val) else val
        return {}

    def _reserve_global_launch_slot(self, slot_meta: dict[str, Any]) -> tuple[bool, int]:
        """
        Atomically reserves and records one live CLI launch in the append-only persistent ledger
        BEFORE spawning `codex exec`, strictly enforcing `max_global_launches` (e.g. 240) across
        all concurrent workers, circuit-breaker trips, crashes, and restarts!
        """
        if self.launch_ledger_path is None:
            return True, self.total_cli_launches + 1
        self.launch_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.launch_ledger_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.seek(0)
                existing = sum(1 for ln in fh if ln.strip())
                if self.max_global_launches is not None and existing >= self.max_global_launches:
                    return False, existing
                rec = {
                    "ts": round(time.time(), 3),
                    "pid": os.getpid(),
                    "account": PINNED_CODEX_ACCOUNT,
                    "model": self.model,
                    "effort": self.effort,
                    "model_id": slot_meta.get("model_id"),
                    "arm": slot_meta.get("arm"),
                    "slot": slot_meta.get("slot"),
                }
                fh.seek(0, os.SEEK_END)
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                return True, existing + 1
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def call(self, prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        effective_prompt = _enforce_input_budgets(
            prompt,
            max_input_tokens=self.max_input_tokens,
            max_input_chars=self.max_input_chars,
        )
        est_in_tokens = estimate_tokens(effective_prompt)
        self.total_cli_launches += 1
        self.mock_slot_calls += 1
        payload = self._resolve_payload(effective_prompt, slot_meta)
        if isinstance(payload, str):
            raw_text = payload
        else:
            raw_text = json.dumps(payload, sort_keys=True)
        est_out_tokens = estimate_tokens(raw_text)
        within_out = est_out_tokens <= self.max_output_tokens
        if not within_out:
            parsed = None
            parse_ok = False
            err_msg_m: str | None = f"output_token_limit_exceeded({est_out_tokens}>{self.max_output_tokens})"
        else:
            parsed = extract_first_json_object(raw_text)
            parse_ok = parsed is not None
            err_msg_m = None if parse_ok else "malformed_json_output"
        wall = round(time.perf_counter() - t0, 6)
        res = {
            "raw_text": raw_text,
            "parsed_json": parsed,
            "parse_ok": parse_ok,
            "cli_launches": 1,
            "live_cli_launches": 0,
            "mock_slot_calls": 1,
            "is_mock_backend": True,
            "input_chars": len(effective_prompt),
            "output_chars": len(raw_text),
            "estimated_input_tokens": est_in_tokens,
            "estimated_output_tokens": est_out_tokens,
            "output_within_2000_tokens": within_out,
            "wall_sec": wall,
            "model": self.model,
            "effort": self.effort,
            "account": self.account,
            "error": err_msg_m,
        }
        self.calls.append({
            "slot_meta": dict(slot_meta),
            "raw_prompt_chars": len(prompt),
            "prompt": effective_prompt,
            "response": dict(res),
        })
        return res
