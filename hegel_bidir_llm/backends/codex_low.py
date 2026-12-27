"""Generate one proposal with an isolated, low-effort Codex CLI turn."""
from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ALLOWED_ACCOUNTS = ("erzhu419-gmail", "zl701465")
MODEL_ID = "codex:gpt-6.3-astra@low"
INSTRUCTION = "Do not invoke any tools or shell commands. Reply with one complete ```python code block only.\n\n"
_SAFE_ITEMS = ("agent_message", "reasoning", "error")
_SAFE_EVENTS = (
    "thread.started", "turn.started", "turn.completed", "turn.failed",
    "item.started", "item.updated", "item.completed", *_SAFE_ITEMS,
)


def _validate_accounts(accounts: Sequence[str]) -> tuple[str, ...]:
    accounts = tuple(accounts)
    if not accounts or any(account not in ALLOWED_ACCOUNTS for account in accounts):
        raise ValueError("Select Codex accounts from " + ", ".join(ALLOWED_ACCOUNTS))
    if len(set(accounts)) != len(accounts):
        raise ValueError("Codex accounts must be unique")
    return accounts


def parse_accounts(comma_separated: str) -> tuple[str, ...]:
    return _validate_accounts([name.strip() for name in comma_separated.split(",")])


def parse_codex_events(stdout: str) -> dict:
    """Scan the entire NDJSON stream, including events after the final message."""
    message = ""
    tool_activity = turn_failed = malformed = False
    usage = dict.fromkeys(("input_tokens", "cached_input_tokens", "output_tokens"), 0)
    for line in stdout.split("\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            malformed = True
            continue
        if not isinstance(event, dict):
            malformed = True
            continue
        event_type = event.get("type")
        if event_type not in _SAFE_EVENTS:
            tool_activity = True
            if not isinstance(event_type, str):
                malformed = True
            continue
        item = event.get("item", event)
        kind = item.get("type") if isinstance(item, dict) else None
        has_typed_item = "item" in event and isinstance(item, dict) and "type" in item
        if (event_type.startswith("item.") or has_typed_item) and kind not in _SAFE_ITEMS:
            tool_activity = True
        if kind == "agent_message" and event_type in ("item.completed", "agent_message"):
            text = item.get("text")
            if isinstance(text, str):
                message = text
            else:
                malformed = True
        if event_type == "turn.failed":
            turn_failed = True
        if event_type == "turn.completed" and isinstance(event.get("usage"), dict):
            for key in usage:
                value = event["usage"].get(key)
                if type(value) is int and value >= 0:
                    usage[key] += value
    error = "CLI turn failed" if turn_failed else "Malformed CLI event" if malformed else None
    return {
        "message": message, "output_tokens": usage["output_tokens"], "tool_activity": tool_activity,
        "turn_failed": turn_failed, "malformed": malformed,
        "raw_response": message, "usage": usage, "error": error,
    }


class CodexLowGenerator:
    def __init__(
        self, accounts: Sequence[str] = ALLOWED_ACCOUNTS, timeout_s: int = 180,
        max_retries: int = 1, codex_bin: str = "codex", accounts_root: Path | None = None,
    ):
        self.accounts = _validate_accounts(accounts)
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.codex_bin = codex_bin
        self.accounts_root = accounts_root or Path.home() / ".codex-accounts"
        self.model_id = MODEL_ID
        self._counter = 0

    def render_prompt(self, text: str) -> str:
        return INSTRUCTION + text

    def __call__(self, prompt: str, seed: int) -> tuple[str, int, bool, float]:
        """Rotate the starting account each turn. The CLI has no seed parameter."""
        start = time.perf_counter()
        idx = self._counter % len(self.accounts)
        self._counter += 1
        command = [
            self.codex_bin, "exec", "--sandbox", "read-only", "--skip-git-repo-check",
            "--ephemeral", "--json", "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="low"', "-",
        ]
        for attempt in range(min(len(self.accounts), self.max_retries + 1)):
            account = self.accounts[(idx + attempt) % len(self.accounts)]
            if account not in ALLOWED_ACCOUNTS:
                raise ValueError("Disallowed Codex account")
            env = os.environ.copy()
            env["CODEX_ROUTER_ACCOUNT"] = account
            env["CODEX_HOME"] = str(self.accounts_root / account)
            with tempfile.TemporaryDirectory() as cwd:
                try:
                    proc = subprocess.run(command, input=prompt, cwd=cwd, env=env,
                                          capture_output=True, text=True, timeout=self.timeout_s)
                    stdout, succeeded = proc.stdout or "", proc.returncode == 0
                except subprocess.TimeoutExpired as exc:
                    stdout, succeeded = exc.stdout or "", False
                    if isinstance(stdout, bytes):
                        stdout = stdout.decode("utf-8", errors="replace")
                except OSError:
                    continue
            parsed = parse_codex_events(stdout)
            if parsed["tool_activity"]:
                return "", parsed["output_tokens"], False, time.perf_counter() - start
            if succeeded and not parsed["error"] and parsed["message"].strip():
                return parsed["message"], parsed["output_tokens"], False, time.perf_counter() - start
        raise RuntimeError("All allowed Codex accounts failed for this turn")
