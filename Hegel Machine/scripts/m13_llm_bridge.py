"""Isolated Stage 1 proposal dispatch and durable, per-round attempt accounting."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Condition
from time import monotonic

from hegel_machine.cognition.m11_os_isolation import BwrapCodexIsolationWrapper


MODEL = "gpt-6.2-sol"
EFFORT = "low"
INPUT_CAP = 12_000
OUTPUT_CAP = 2_000
ACCOUNTS = ("erzhu419-gmail", "erzhu419-me", "zl701465")


@dataclass(frozen=True)
class Attempt:
    status: str
    proposal: dict | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    account: str = ""
    prompt_sha256: str = ""
    incomplete_usage: bool = False
    tool_activity: bool = False

    @property
    def C_tok(self) -> float:
        """Known token cost only. Missing usage stays explicit in the raw counters."""
        if self.input_tokens is None:
            return 0.0
        uncached = self.input_tokens - self.cached_input_tokens
        return (10 * uncached + self.cached_input_tokens + 40 * self.output_tokens) / 10


def _object(text: str) -> dict:
    """Accept one raw or fenced JSON object. Reject prose and nonfinite numbers."""
    fence = re.fullmatch(r"```(?:json)?(.*)```", text.strip(), re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            json.dumps(data, allow_nan=False)
            return data
    except (ValueError, RecursionError):
        pass
    return {}


def parse_codex_json(stdout: str, *, account: str = "", stderr: str = "",
                     returncode: int = 0) -> Attempt:
    """Sum completed turns independently of exit status or proposal validity."""
    counts = None
    malformed_usage = False
    tool_activity = False
    errors = []
    message = ""
    for line in stdout.splitlines():
        event = _object(line)
        kind = event.get("type")
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") in (
            "command_execution", "mcp_tool_call", "web_search", "file_change", "collab_tool_call",
        ):
            tool_activity = True
        if kind == "turn.completed":
            usage = event.get("usage")
            fields = ("input_tokens", "cached_input_tokens", "output_tokens")
            if (not isinstance(usage, dict)
                    or any(type(usage.get(k)) is not int or usage[k] < 0 for k in fields)
                    or usage["cached_input_tokens"] > usage["input_tokens"]):
                malformed_usage = True
                continue
            counts = tuple(n + usage[k] for n, k in zip(counts or (0, 0, 0), fields))
        elif kind in ("turn.failed", "error"):
            errors.append(str(event.get("error") or event.get("message")))
        elif (kind == "item.completed" and isinstance(item, dict)
              and item.get("type") == "agent_message"):
            message = item.get("text")

    result = Attempt("ok", None, *(counts or (None, None, None)), account=account,
                     incomplete_usage=malformed_usage or counts is None, tool_activity=tool_activity)
    if tool_activity:
        return replace(result, status="tool_activity")
    if counts and (counts[0] > INPUT_CAP or counts[2] > OUTPUT_CAP):
        return replace(result, status="token_limit")
    if returncode or errors:
        detail = " ".join([stderr, *errors]).lower().replace("_", " ").replace("-", " ")
        quota = any(s in detail for s in ("quota", "usage limit", "rate limit", "429",
                                          "too many requests", "out of credits", "credit balance"))
        return replace(result, status="quota" if quota else "error")
    if not counts or malformed_usage:
        return replace(result, status="unknown_usage")
    proposal = _object(message) if isinstance(message, str) else None
    if not proposal:
        return replace(result, status="malformed")
    return replace(result, proposal=proposal)


def mock_proposal(prompt: str) -> dict:
    """A deterministic proposer with exactly the same public input as a live call."""
    public = json.loads(prompt)
    active = public["can_measure"]
    control = public["control_sig"]
    archive = public["archive"]
    # A simple feedback policy. Ties at the first passive decision favor action 0.
    if control == "queue_2lane_h3":
        score = "((public.step == 1) - (public.step == 2)) * (1 - 2 * public.previous)"
    else:
        score = "(public.step > 0) * (2 * public.previous - 1)"
    if active:
        score += " + (public.step == 0) * z.balance"
    policy = next((r["policy"] for r in reversed(archive)
                   if r["control_sig"] == control and r["policy"] and bool(r["decoder"]) == active),
                  {"0": score, "1": f"-({score})"})
    proposal = dict(policy=policy, probe=[], references=[], decoder=None)
    if active:
        lens = next((r for r in reversed(archive) if r["instrument_handle"] == public["instrument_handle"]
                     and r["fit"] and r["decoder"]), None)
        if lens:
            proposal.update({k: lens[k] for k in ("probe", "references", "decoder")})
        else:
            proposal.update(probe=[0, 1], references=[0, 1], decoder="(raw.x - raw.y) / cal.slope")
    return proposal


def _command() -> list[str]:
    args = ["-a", "never", "exec", "--skip-git-repo-check", "--sandbox", "read-only",
            "--json", "--ephemeral", "--model", MODEL, "-c", f'model_reasoning_effort="{EFFORT}"',
            "-c", "project_doc_max_bytes=0", "-c", 'web_search="disabled"', "-c", "mcp_servers={}",
            "-c", f'developer_instructions="Return only JSON in at most {OUTPUT_CAP} tokens. Use no tools."',
            "--enable", "skip_host_skill_discovery"]
    for feature in ("code_mode", "code_mode_host", "shell_tool", "unified_exec", "apps",
                    "browser_use", "computer_use", "view_image", "tool_suggest", "sleep_tool",
                    "plugins", "remote_plugin", "memories", "multi_agent"):
        args.extend(("-c", f"features.{feature}=false"))
    return [*args, "-"]


def _dispatch(command: list[str], cwd: str, home: Path, prompt: str) -> Attempt:
    """The host selects the alias. The verified guest sees only its staged credentials."""
    account = home.name
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "CODEX_HOME": str(home),
           "CODEX_ROUTER_DISABLED": "1"}
    try:
        proc = subprocess.run(command, cwd=cwd, env=env, input=prompt, encoding="utf-8",
                              errors="replace", capture_output=True, timeout=300, check=False)
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode(errors="replace")
        result = parse_codex_json(partial, account=account, returncode=1)
        return replace(result, status="timeout")
    except OSError:
        return Attempt("error", account=account)
    return parse_codex_json(proc.stdout, account=account, stderr=proc.stderr,
                            returncode=proc.returncode)


class Bridge:
    """Share one instance across workers. The runner owns the output-directory lock."""

    def __init__(self, *, mock: bool, limit: int, journal: Path | None = None):
        if not 1 <= limit <= 232 or (not mock and journal is None):
            raise ValueError("A bounded budget and a live attempt journal are required")
        self.mock = mock
        self.limit = limit
        self.journal = journal
        self.attempts: dict[str, Attempt] = {}
        self._condition = Condition()
        self._load = dict.fromkeys(ACCOUNTS, 0)
        self._ready = dict.fromkeys(ACCOUNTS, 0.0)
        self._cursor = 0
        if journal is not None:
            journal.mkdir(parents=True, exist_ok=True)
            for path in journal.glob("*.json"):
                entry = Attempt(**json.loads(path.read_text(encoding="utf-8")))
                if entry.status == "pending":
                    raise RuntimeError(f"Unresolved dispatch {path.stem}. Refusing to retry.")
                if entry.account not in (("mock",) if mock else ACCOUNTS):
                    raise ValueError("Journal belongs to a different proposal mode")
                self.attempts[path.stem] = entry
        if len(self.attempts) > limit:
            raise ValueError("Existing attempt journal exceeds the requested budget")
        self.physical_calls = 0 if mock else len(self.attempts)
        self.billed_calls = self.physical_calls

    @contextmanager
    def _account(self):
        """Quota failover applies to the next round. A failed round has spent its call."""
        with self._condition:
            while True:
                order = ACCOUNTS[self._cursor:] + ACCOUNTS[:self._cursor]
                available = [a for a in order if self._load[a] < 2]
                now = monotonic()
                ready = [a for a in available if self._ready[a] <= now]
                if ready:
                    alias = min(ready, key=self._load.__getitem__)
                    self._cursor = (ACCOUNTS.index(alias) + 1) % len(ACCOUNTS)
                    self._load[alias] += 1
                    break
                delay = min((self._ready[a] - now for a in available), default=None)
                self._condition.wait(delay)
        try:
            yield alias
        finally:
            with self._condition:
                self._load[alias] -= 1
                self._condition.notify_all()

    def _record(self, key: str, attempt: Attempt):
        """Publish an intent before dispatch and atomically replace it on completion."""
        if self.journal is not None:
            path = self.journal / f"{key}.json"
            with tempfile.TemporaryDirectory(dir=self.journal) as folder:
                tmp = Path(folder) / path.name
                with tmp.open("w", encoding="utf-8") as file:
                    json.dump(vars(attempt), file, sort_keys=True, allow_nan=False)
                    file.flush()
                    os.fsync(file.fileno())
                if key in self.attempts:
                    tmp.replace(path)
                else:
                    os.link(tmp, path)
                fd = os.open(self.journal, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        self.attempts[key] = attempt

    def _check(self, key: str, digest: str) -> Attempt | None:
        prior = self.attempts.get(key)
        if prior:
            if prior.prompt_sha256 != digest:
                raise ValueError("A round cannot be replayed with a different prompt")
            if prior.status == "pending":
                raise RuntimeError("Dispatch already pending")
        elif len(self.attempts) >= self.limit:
            raise RuntimeError("Pilot call budget exhausted")
        return prior

    def propose(self, request_id: str, prompt: str) -> Attempt:
        """One idempotent dispatch per round, including partial-stream restarts."""
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", request_id):
            raise ValueError("Invalid round identifier")
        raw = prompt.encode("utf-8")
        if len(raw) > INPUT_CAP:  # Conservative upper bound on byte-pair tokens.
            raise ValueError("Public prompt exceeds input budget")
        digest = sha256(raw).hexdigest()
        with self._condition:
            if prior := self._check(request_id, digest):
                return prior
            if self.mock:
                result = Attempt("ok", mock_proposal(prompt), 0, 0, 0, "mock", digest)
                self._record(request_id, result)
                return result

        with self._account() as alias, tempfile.TemporaryDirectory(dir="/tmp") as cwd:
            home = Path.home() / ".codex-accounts" / alias
            wrapper = BwrapCodexIsolationWrapper(
                cwd, guest_sandbox_dir=BwrapCodexIsolationWrapper.DEFAULT_GUEST_SANDBOX_DIR)
            with wrapper.verified_codex_argv(_command(), codex_home=home) as command:
                with self._condition:
                    if prior := self._check(request_id, digest):
                        return prior
                    self._record(request_id, Attempt("pending", account=alias, prompt_sha256=digest))
                    self.physical_calls += 1
                    self.billed_calls += 1
                result = replace(_dispatch(command, cwd, home, prompt), prompt_sha256=digest)
                with self._condition:
                    if result.status == "quota":
                        self._ready[alias] = monotonic() + 300
                    self._record(request_id, result)
                return result
