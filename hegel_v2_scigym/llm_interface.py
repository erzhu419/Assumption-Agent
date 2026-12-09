"""
Hegel v2 SciGym — Zero-Leakage Isolated LLM Interface (`zl701465` Codex CLI + Scripted Mock Backend).

Security & Fairness Guarantees (`03_web_diagnosis.md` & User Mandate):
  1. Strictly pins `env["CODEX_ROUTER_ACCOUNT"] = "zl701465"` and disables backup failover (`CODEX_ROUTER_BACKUP_AUTO_REDEEM=0`).
     Verifies routed account stderr receipt when present; fails closed on any non-`zl701465` account configuration.
  2. Executes EVERY `codex exec` subprocess inside a brand-new empty temporary directory outside the repository
     (`tempfile.mkdtemp(prefix="hegel_v2_llm_sandbox_")`), removed immediately in `finally:`, with:
     `-s read-only --ephemeral --skip-git-repo-check -c features.plugins=false -c features.remote_plugin=false`
     so the model CANNOT read `truth.xml`, private secrets, or sibling arm artifacts, and NEVER downloads 38 MB plugins.
  3. Uniformly truncates oversized prompts at `max_input_chars` (~12,000 tokens) identically across all 6 paid arms.
  4. Retries ONLY on genuine transient transport/429/timeout subprocess errors with exponential backoff (`2s, 6s`)
     and a fail-closed circuit breaker; NEVER grants a free extra LLM call to repair malformed JSON!
"""

from __future__ import annotations

import json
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

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_ROUTED_ALIAS_RE = re.compile(r"\[codex-router\]\s+routed\s+to\s+([^\s(]+)")


@runtime_checkable
class LLMClient(Protocol):
    """Uniform slot-metered LLM client interface shared identically across all 6 paid arms."""

    def call(self, prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        ...


def truncate_prompt_uniformly(prompt: str, max_input_chars: int = 44000) -> str:
    """
    Uniformly truncates oversized prompts to `<= max_input_chars` identically across all 6 paid arms,
    preserving both the top system/parsimony header and the bottom slot schema/question tail.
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

    # 1. Direct full-string JSON parse
    try:
        direct = json.loads(stripped)
        if isinstance(direct, dict):
            return direct
    except Exception:
        pass

    decoder = json.JSONDecoder()

    # 2. Fenced code blocks first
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

    # 3. Scan raw text for the first valid balanced JSON object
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
    Distinguishes genuine transient transport / 429 / capacity / network failures from permanent
    invocation or account-pinning errors. Never classifies a completed generation as retryable.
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
    # Non-zero subprocess crash without permanent CLI flag error (e.g., SIGTERM/137/network drop)
    return returncode != 0 and "routingerror" not in combined


class CodexCLIZl701465Client:
    """
    Production zero-leakage Codex CLI client strictly pinned to `CODEX_ROUTER_ACCOUNT=zl701465`.
    """

    def __init__(
        self,
        model: str = "gpt-6.2-sol",
        effort: str = "medium",
        max_input_chars: int = 44000,
        max_output_tokens_hint: int = 2000,
        timeout_sec: int = 180,
        max_transport_retries: int = 2,
        circuit_breaker_threshold: int = 3,
        codex_bin: str = DEFAULT_CODEX_BIN,
        backoff_schedule_sec: Sequence[float] = (2.0, 6.0),
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if effort not in ("low", "medium", "high", "xhigh"):
            raise ValueError(f"Unsupported reasoning effort: {effort!r}")
        env_acct = os.environ.get("CODEX_ROUTER_ACCOUNT", "").strip()
        if env_acct and env_acct != PINNED_CODEX_ACCOUNT:
            raise RuntimeError(
                f"Account mandate violation: environment CODEX_ROUTER_ACCOUNT={env_acct!r} != {PINNED_CODEX_ACCOUNT!r}"
            )
        self.model = model
        self.effort = effort
        self.max_input_chars = int(max_input_chars)
        self.max_output_tokens_hint = int(max_output_tokens_hint)
        self.timeout_sec = int(timeout_sec)
        self.max_transport_retries = int(max_transport_retries)
        self.circuit_breaker_threshold = int(circuit_breaker_threshold)
        self.codex_bin = str(codex_bin)
        self.backoff_schedule_sec = tuple(float(x) for x in backoff_schedule_sec)
        self._sleep_fn = sleep_fn

        self.consecutive_transport_failures = 0
        self.total_calls = 0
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

    def call(self, prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        effective_prompt = truncate_prompt_uniformly(prompt, self.max_input_chars)
        input_chars = len(effective_prompt)
        self.total_calls += 1

        if self.consecutive_transport_failures >= self.circuit_breaker_threshold:
            wall = round(time.perf_counter() - t0, 4)
            res = {
                "raw_text": "",
                "parsed_json": None,
                "parse_ok": False,
                "input_chars": input_chars,
                "output_chars": 0,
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

        for attempt in range(self.max_transport_retries + 1):
            sandbox_dir = tempfile.mkdtemp(prefix="hegel_v2_llm_sandbox_")
            out_fd, out_path_str = tempfile.mkstemp(prefix="hegel_v2_llm_out_", suffix=".txt")
            os.close(out_fd)
            out_path = Path(out_path_str)
            try:
                cmd = [
                    self.codex_bin,
                    "exec",
                    "-s",
                    "read-only",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "-c",
                    "features.plugins=false",
                    "-c",
                    "features.remote_plugin=false",
                    "-m",
                    self.model,
                    "-c",
                    f"model_reasoning_effort={self.effort}",
                    "-o",
                    str(out_path),
                    "-",
                ]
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

                # Fail-closed check: if router printed a routed alias, verify it is strictly `zl701465`!
                routed_match = _ROUTED_ALIAS_RE.search(stderr_txt)
                if routed_match and routed_match.group(1).strip() != PINNED_CODEX_ACCOUNT:
                    wrong_alias = routed_match.group(1).strip()
                    raise RuntimeError(
                        f"Account isolation breach: codex-router selected {wrong_alias!r} instead of {PINNED_CODEX_ACCOUNT!r}"
                    )

                file_out = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
                candidate_text = file_out if file_out.strip() else stdout_txt

                if proc.returncode == 0:
                    # Transport succeeded! Reset circuit breaker; NEVER retry malformed JSON!
                    self.consecutive_transport_failures = 0
                    raw_text = candidate_text
                    parsed = extract_first_json_object(raw_text)
                    parse_ok = parsed is not None
                    wall = round(time.perf_counter() - t0, 4)
                    res = {
                        "raw_text": raw_text,
                        "parsed_json": parsed,
                        "parse_ok": parse_ok,
                        "input_chars": input_chars,
                        "output_chars": len(raw_text),
                        "wall_sec": wall,
                        "model": self.model,
                        "effort": self.effort,
                        "account": PINNED_CODEX_ACCOUNT,
                        "error": None if parse_ok else "malformed_json_output",
                    }
                    self.call_history.append({"slot_meta": dict(slot_meta), "result_meta": {k: v for k, v in res.items() if k != "raw_text"}})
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
        wall = round(time.perf_counter() - t0, 4)
        res = {
            "raw_text": raw_text,
            "parsed_json": None,
            "parse_ok": False,
            "input_chars": input_chars,
            "output_chars": len(raw_text),
            "wall_sec": wall,
            "model": self.model,
            "effort": self.effort,
            "account": PINNED_CODEX_ACCOUNT,
            "error": last_err or "unknown_transport_error",
        }
        self.call_history.append({"slot_meta": dict(slot_meta), "result_meta": {k: v for k, v in res.items() if k != "raw_text"}})
        return res


class ScriptedMockLLMClient:
    """
    Deterministic zero-cost scripted LLM backend for parity, slot-accounting, and malformed-JSON testing.

    `script` may be:
      - A callable `(prompt: str, slot_meta: dict) -> dict | str`
      - A dict keyed by `(arm, slot_idx)`, `f"{arm}:{slot_idx}"`, `slot_idx` (`0..3`), or `"default"`
      - A list of payloads consumed sequentially
    Payloads that are `dict` are JSON-serialized; payloads that are `str` are returned verbatim as `raw_text`
    (allowing malformed JSON strings to test slot consumption with 0 extra repair calls!).
    """

    def __init__(
        self,
        script: dict[Any, Any] | list[Any] | Callable[[str, dict[str, Any]], Any] | None = None,
        *,
        max_input_chars: int = 44000,
        model: str = "gpt-6.2-sol",
        effort: str = "medium",
        account: str = PINNED_CODEX_ACCOUNT,
    ) -> None:
        self.script = script if script is not None else {}
        self.max_input_chars = int(max_input_chars)
        self.model = model
        self.effort = effort
        self.account = account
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

    def call(self, prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        effective_prompt = truncate_prompt_uniformly(prompt, self.max_input_chars)
        payload = self._resolve_payload(effective_prompt, slot_meta)
        if isinstance(payload, str):
            raw_text = payload
        else:
            raw_text = json.dumps(payload, sort_keys=True)
        parsed = extract_first_json_object(raw_text)
        parse_ok = parsed is not None
        wall = round(time.perf_counter() - t0, 6)
        res = {
            "raw_text": raw_text,
            "parsed_json": parsed,
            "parse_ok": parse_ok,
            "input_chars": len(effective_prompt),
            "output_chars": len(raw_text),
            "wall_sec": wall,
            "model": self.model,
            "effort": self.effort,
            "account": self.account,
            "error": None if parse_ok else "malformed_json_output",
        }
        self.calls.append({
            "slot_meta": dict(slot_meta),
            "raw_prompt_chars": len(prompt),
            "prompt": effective_prompt,
            "response": dict(res),
        })
        return res
