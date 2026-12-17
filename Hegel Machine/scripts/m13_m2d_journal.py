"""M2d proposal journal. One process owns a run and its workers share one journal."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Condition, RLock
from time import monotonic, time

from hegel_machine.cognition.m11_os_isolation import BwrapCodexIsolationWrapper
from m13_llm_bridge import INPUT_CAP, parse_codex_json
from m13_m2d_compiler import M2D_INSTRUCTIONS, mock_m2d_proposal


MODELS = ("gpt-6.2-sol", "gpt-6.2-astra")
EFFORT = "low"
ACCOUNTS = ("erzhu419-me", "zl701465", "erzhu419-gmail")
QUOTA_COOLDOWN_SEC = 300
GLOBAL_LIMIT = 528
STAGE_LIMITS = {"track_a_block1": 72, "track_a_full": 144, "track_b": 528,
                "all": 528, "canary": 2}
TRACK_LIMITS = {"A": 144, "B": 384, "canary": 2}
STAGE_TRACKS = {"track_a_block1": ("A",), "track_a_full": ("A",), "track_b": ("B",),
                "all": ("A", "B"), "canary": ("canary",)}


class BudgetExhaustedError(RuntimeError):
    """No physical reservation is available for this stage or track."""


class PendingDispatchError(RuntimeError):
    """The process stopped between durable reservation and completion."""


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Receipt:
    request_id: str
    track: str
    model: str
    account: str
    prompt_sha256: str
    started_at: str
    effort: str = EFFORT
    status: str = "pending"
    returned_model: str | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    incomplete_usage: bool = True
    tool_activity: bool = False
    proposal: dict | None = None
    completed_at: str | None = None
    latency_sec: float | None = None

    @property
    def C_tok(self) -> float:
        """Known token tariff from the M13 bridge. Unknown usage stays flagged."""
        if self.input_tokens is None:
            return 0.0
        cached = self.cached_input_tokens
        return (10 * (self.input_tokens - cached) + cached + 40 * self.output_tokens) / 10


@dataclass
class ArmLedger:
    """Counterfactual consumption in one arm, fork and verification regime."""
    N_LLM: int = 0
    N_read: int = 0
    C_tok: float = 0.0
    verification_ops: int = 0
    full_recertifications: int = 0
    renewals_saved: int = 0
    cpu_sec: float = 0.0
    wall_sec: float = 0.0
    incomplete_usage: int = 0
    _charged: set[str] = field(default_factory=set, init=False, repr=False)

    def charge(self, receipt: Receipt) -> None:
        if receipt.request_id in self._charged:
            raise ValueError("Duplicate logical package in arm ledger")
        self._charged.add(receipt.request_id)
        self.N_LLM += 1
        self.C_tok += receipt.C_tok
        self.incomplete_usage += int(receipt.incomplete_usage)

    @property
    def C(self) -> float:
        return (20 * self.N_LLM + 3 * self.N_read) / 100

    def as_dict(self, U: float) -> dict:
        return {**{k: v for k, v in vars(self).items() if not k.startswith("_")},
                "U": U, "C": self.C, "G": U - self.C}


class AccountPool:
    """Reserve at most two concurrent workers per enrolled alias."""
    def __init__(self, home: Path):
        self.home = home
        self.aliases = tuple(a for a in ACCOUNTS if (home / a / "auth.json").is_file())
        if not self.aliases:
            raise RuntimeError("No enrolled Codex accounts available")
        self._load = dict.fromkeys(self.aliases, 0)
        self._ready = dict.fromkeys(self.aliases, 0.0)
        self._cursor = 0
        self._condition = Condition()

    def _priority(self) -> str | None:
        try:
            pin = json.loads((self.home / "_router_state/manual_override.json").read_text())
            if not isinstance(pin, dict) or pin.get("active") is False:
                return None
            expiry = pin.get("expires_at")
            if expiry is None or float(expiry) > time():
                return pin.get("alias")
        except (OSError, TypeError, ValueError):
            pass
        return None

    @contextmanager
    def account(self):
        with self._condition:
            while True:
                order = self.aliases[self._cursor:] + self.aliases[:self._cursor]
                available = [a for a in order if self._load[a] < 2]
                now = monotonic()
                ready = [a for a in available if self._ready[a] <= now]
                if ready:
                    pin = self._priority()
                    alias = pin if pin in ready else min(ready, key=self._load.get)
                    self._cursor = (self.aliases.index(alias) + 1) % len(self.aliases)
                    self._load[alias] += 1
                    break
                self._condition.wait(min((self._ready[a] - now for a in available), default=None))
        try:
            yield alias
        finally:
            with self._condition:
                self._load[alias] -= 1
                self._condition.notify_all()

    def cooldown(self, alias: str, seconds: float = QUOTA_COOLDOWN_SEC) -> None:
        with self._condition:
            if alias in self._ready:
                self._ready[alias] = max(self._ready[alias], monotonic() + seconds)


def _command(model: str) -> list[str]:
    args = ["-a", "never", "exec", "--skip-git-repo-check", "--sandbox", "read-only",
            "--ephemeral", "--json", "--model", model, "-c", f'model_reasoning_effort="{EFFORT}"',
            "-c", "project_doc_max_bytes=0", "-c", 'web_search="disabled"', "-c", "mcp_servers={}",
            "-c", f"developer_instructions={json.dumps(M2D_INSTRUCTIONS)}",
            "--enable", "skip_host_skill_discovery"]
    for feature in ("code_mode", "code_mode_host", "shell_tool", "unified_exec", "apps",
                    "browser_use", "computer_use", "view_image", "tool_suggest", "sleep_tool",
                    "plugins", "remote_plugin", "memories", "multi_agent"):
        args.extend(("-c", f"features.{feature}=false"))
    return [*args, "-"]


def parse_response(stdout: str, *, pending: Receipt, stderr: str = "",
                   returncode: int = 0) -> Receipt:
    """Keep returned metadata distinct from the requested slug, even when absent."""
    parsed = parse_codex_json(stdout, account=pending.account, stderr=stderr, returncode=returncode)
    returned = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(event, dict):
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") not in ("agent_message", "reasoning"):
                parsed = replace(parsed, status="tool_activity", proposal=None, tool_activity=True)
            for item in (event, event.get("metadata"), event.get("response"), event.get("item")):
                if isinstance(item, dict):
                    model = item.get("model") or item.get("model_slug")
                    if isinstance(model, str):
                        returned = model
    return replace(pending, status=parsed.status, proposal=parsed.proposal, returned_model=returned,
                   input_tokens=parsed.input_tokens, cached_input_tokens=parsed.cached_input_tokens,
                   output_tokens=parsed.output_tokens, incomplete_usage=parsed.incomplete_usage,
                   tool_activity=parsed.tool_activity)


def _mock_response(prompt: str, pending: Receipt) -> Receipt:
    """Use the live response parser with a zero-token synthetic turn."""
    proposal = mock_m2d_proposal(prompt)
    message = {"type": "agent_message", "text": json.dumps(proposal)}
    usage = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0)
    events = (dict(type="item.completed", item=message),
              dict(type="turn.completed", model=pending.model, usage=usage))
    return parse_response("\n".join(map(json.dumps, events)), pending=pending)


def _dispatch(command: list[str], cwd: str, home: Path, prompt: str, pending: Receipt) -> Receipt:
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "CODEX_HOME": str(home),
           "CODEX_ROUTER_DISABLED": "1"}
    try:
        proc = subprocess.run(command, cwd=cwd, env=env, input=prompt, encoding="utf-8",
                              errors="replace", capture_output=True, timeout=300, check=False)
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode(errors="replace")
        receipt = parse_response(partial, pending=pending, returncode=1)
        return replace(receipt, status="timeout")
    except OSError:
        return replace(pending, status="error")
    return parse_response(proc.stdout, pending=pending, stderr=proc.stderr, returncode=proc.returncode)


class AttemptJournal:
    """One durable reservation per physical invocation, including failed calls.

    The manifest binds the campaign across stage upgrades. A hard link to each
    original reservation survives replacement and detects lost receipts on
    restart. The directory lock prevents runner processes racing on the cap.
    """
    def __init__(self, journal_dir: Path, *, stage: str, assignment: list[dict], mock: bool,
                 models=MODELS, allow_count_pending_as_failed: bool = False):
        self.models = tuple(models)
        if (stage not in STAGE_LIMITS or not self.models or len(set(self.models)) != len(self.models)
                or not set(self.models) <= set(MODELS)):
            raise ValueError("Invalid stage or backbone selection")
        self.stage = stage
        self.stage_limit = len(self.models) if stage == "canary" else STAGE_LIMITS[stage]
        self.global_limit = GLOBAL_LIMIT
        self.mock = mock
        self.journal_dir = Path(journal_dir)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self.attempts: dict[str, Receipt] = {}
        self.canary_models = set()
        self._tracks = Counter()
        self._fd = os.open(self.journal_dir, os.O_DIRECTORY)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._open(assignment, allow_count_pending_as_failed)
            self._pool = None if mock else AccountPool(Path.home() / ".codex-accounts")
            if self._pool:
                for prior in self.attempts.values():
                    if prior.status == "quota":
                        elapsed = time() - datetime.fromisoformat(prior.completed_at).timestamp()
                        if elapsed < QUOTA_COOLDOWN_SEC:
                            self._pool.cooldown(prior.account, QUOTA_COOLDOWN_SEC - elapsed)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    @property
    def physical_attempts(self) -> int:
        return len(self.attempts)

    billed_attempts = physical_attempts
    physical_calls = physical_attempts
    billed_calls = physical_attempts

    def _write(self, path: Path, payload: dict, *, create: bool = False) -> None:
        """Publish fully synced JSON. Refuse to clobber a previous reservation."""
        with tempfile.NamedTemporaryFile(dir=self.journal_dir, mode="w", encoding="utf-8",
                                         delete=False) as tmp:
            name = Path(tmp.name)
            try:
                json.dump(payload, tmp, sort_keys=True, allow_nan=False)
                tmp.flush()
                os.fsync(tmp.fileno())
                if create:
                    os.link(name, path)
                    if path.name != "manifest.json":
                        os.link(name, path.with_suffix(".reserved"))
                else:
                    os.replace(name, path)
                os.fsync(self._fd)
            finally:
                name.unlink(missing_ok=True)

    def _receipt_ids(self) -> set[str]:
        return {p.stem for p in self.journal_dir.glob("*.json") if p.name != "manifest.json"}

    def _indexed_ids(self) -> set[str]:
        return {p.stem for p in self.journal_dir.glob("*.reserved")}

    def _open(self, assignment: list[dict], allow_pending: bool) -> None:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=Path(__file__).parent, text=True).strip()
        manifest = dict(git_head=head, models=list(self.models), mock=self.mock,
                        efforts=dict.fromkeys(self.models, EFFORT), assignment=assignment,
                        stage_limits=STAGE_LIMITS, track_limits=TRACK_LIMITS,
                        canary_slot="A/00/shared/Fam_A", global_limit=GLOBAL_LIMIT)
        path = self.journal_dir / "manifest.json"
        indexed, actual = self._indexed_ids(), self._receipt_ids()
        if path.exists():
            sealed = json.loads(path.read_text(encoding="utf-8"))
            if not sealed.pop("started_at", None) or sealed != json.loads(json.dumps(manifest)):
                raise ValueError("Journal manifest does not match the requested campaign")
        elif indexed or actual:
            raise RuntimeError("Missing journal manifest")
        else:
            self._write(path, dict(manifest, started_at=_timestamp()), create=True)
        if indexed - actual:
            raise RuntimeError("Missing journal receipt. Refusing to dispatch")
        pending = []
        for key in sorted(actual):
            entry = self.journal_dir / f"{key}.json"
            prior = Receipt(**json.loads(entry.read_text(encoding="utf-8")))
            if (prior.request_id != key or prior.model not in self.models or prior.effort != EFFORT
                    or prior.account not in (("mock",) if self.mock else ACCOUNTS)
                    or prior.track not in TRACK_LIMITS
                    or (self.stage == "canary" and prior.track != "canary")):
                raise ValueError("Receipt does not match campaign")
            if prior.status == "pending":
                if not allow_pending:
                    raise PendingDispatchError(f"Unresolved dispatch {key}. Refusing to retry")
            elif key not in indexed:
                raise RuntimeError("Unindexed journal receipt")
            if prior.track == "canary" and self.stage != "canary":
                # The health probe is the very first fixed Track A package.
                # Retain the original receipt on disk and count the slot once
                # toward both the Block 1 limit and the lifetime limit.
                if key != f"A_00_{prior.model}_shared_Fam_A":
                    raise ValueError("Unexpected canary request")
                self.canary_models.add(prior.model)
                prior = replace(prior, track="A")
            if prior.status == "pending":
                pending.append(prior)
            self.attempts[key] = prior
            self._tracks[prior.track] += 1
        if self._budget_violations():
            raise BudgetExhaustedError("Journal exceeds requested stage cap")
        for prior in pending:
            if prior.request_id not in indexed:
                # A crash between the two links still spends a slot.
                entry = self.journal_dir / f"{prior.request_id}.json"
                os.link(entry, entry.with_suffix(".reserved"))
                os.fsync(self._fd)
            self._finish(replace(prior, status="failed_pending"), None)

    def _budget_violations(self) -> int:
        return int(self.physical_attempts > min(self.stage_limit, self.global_limit)
                   or any(self._tracks[t] > limit for t, limit in TRACK_LIMITS.items()))

    def _check(self, request_id: str, prompt: str, model: str, track: str) -> Receipt | None:
        if self._fd is None:
            raise RuntimeError("Closed journal")
        if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,199}", request_id) or request_id == "manifest":
            raise ValueError("Invalid request identifier")
        if model not in self.models or track not in STAGE_TRACKS[self.stage]:
            raise ValueError("Model or track outside requested campaign")
        raw = prompt.encode("utf-8")
        if len(raw) > INPUT_CAP:
            raise ValueError("Public prompt exceeds input budget")
        prior = self.attempts.get(request_id)
        if prior:
            if (prior.model, prior.track, prior.prompt_sha256) != (model, track, sha256(raw).hexdigest()):
                raise ValueError("Request replay changed prompt, model or track")
            if prior.status == "pending":
                raise PendingDispatchError(f"Already pending {request_id}")
        elif (self.physical_attempts >= min(self.stage_limit, self.global_limit)
              or self._tracks[track] >= TRACK_LIMITS[track]):
            raise BudgetExhaustedError("Physical attempt cap exhausted")
        return prior

    def reserve(self, request_id: str, prompt: str, model: str, *, track: str = "A",
                account: str = "mock") -> Receipt:
        with self._lock:
            if prior := self._check(request_id, prompt, model, track):
                return prior
            if account not in (("mock",) if self.mock else ACCOUNTS):
                raise ValueError("Invalid account")
            digest = sha256(prompt.encode("utf-8")).hexdigest()
            pending = Receipt(request_id, track, model, account, digest, _timestamp())
            self._write(self.journal_dir / f"{request_id}.json", vars(pending), create=True)
            self.attempts[request_id] = pending
            self._tracks[track] += 1
            return pending

    def _finish(self, result: Receipt, latency_sec: float | None) -> Receipt:
        with self._lock:
            key = result.request_id
            if self.attempts[key].status != "pending" or result.status == "pending":
                raise RuntimeError("Invalid reservation transition")
        # Concurrent completions have exclusive ownership of different keys.
        # Keep the pending entry until both the file and directory are durable.
        result = replace(result, completed_at=_timestamp(), latency_sec=latency_sec)
        self._write(self.journal_dir / f"{key}.json", vars(result))
        with self._lock:
            self.attempts[key] = result
            return result

    def propose(self, request_id: str, prompt: str, model: str, *, track: str = "A") -> Receipt:
        """Replay only the same logical call. No physical retry on any failure."""
        with self._lock:
            if prior := self._check(request_id, prompt, model, track):
                return prior
        if self.mock:
            pending = self.reserve(request_id, prompt, model, track=track)
            if pending.status != "pending":
                return pending
            return self._finish(_mock_response(prompt, pending), 0.0)

        with self._pool.account() as alias, tempfile.TemporaryDirectory(dir="/tmp") as cwd:
            home = self._pool.home / alias
            wrapper = BwrapCodexIsolationWrapper(
                cwd, guest_sandbox_dir=BwrapCodexIsolationWrapper.DEFAULT_GUEST_SANDBOX_DIR)
            with wrapper.verified_codex_argv(_command(model), codex_home=home) as command:
                pending = self.reserve(request_id, prompt, model, track=track, account=alias)
                if pending.status != "pending":
                    return pending
                start = monotonic()
                result = _dispatch(command, cwd, home, prompt, pending)
                if result.status == "quota":
                    self._pool.cooldown(alias)
                return self._finish(result, monotonic() - start)

    def physical_ledger(self) -> dict:
        with self._lock:
            indexed, actual = self._indexed_ids(), self._receipt_ids()
            receipts = []
            for key, receipt in sorted(self.attempts.items()):
                summary = vars(receipt).copy()
                summary.pop("proposal")
                if self.mock:
                    summary.pop("started_at")
                    summary.pop("completed_at")
                receipts.append(summary)
            return dict(physical_attempts=self.physical_attempts, billed_attempts=self.billed_attempts,
                        physical_calls=self.physical_calls, billed_calls=self.billed_calls,
                        live_calls=0 if self.mock else self.physical_attempts,
                        by_track=dict(self._tracks), by_status=dict(Counter(r["status"] for r in receipts)),
                        incomplete_usage=sum(r["incomplete_usage"] for r in receipts),
                        input_tokens=sum(r["input_tokens"] or 0 for r in receipts),
                        cached_input_tokens=sum(r["cached_input_tokens"] or 0 for r in receipts),
                        output_tokens=sum(r["output_tokens"] or 0 for r in receipts),
                        budget_violations=self._budget_violations(),
                        lost_receipts=len((indexed | self.attempts.keys()) - actual),
                        unaccounted_attempts=len((indexed ^ self.attempts.keys()) | (actual - indexed)),
                        C_tok=sum(r.C_tok for r in self.attempts.values()), receipts=receipts)
