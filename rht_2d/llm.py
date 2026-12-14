"""RHT-2D proposal sources. Generated code is data for the execution sandbox.

Use the dictionary form of EpisodePublicView for public inputs. Proposals carry
independently executable Python sources in predicate_code, probe_code, solver_code
and bridge_code. Only verified observations should be passed to a solver.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

from .contracts import canonical_json


DEFAULT_POOL_ACCOUNTS = ("erzhu419-gmail", "erzhu419-me", "zl701465")
DEFAULT_PER_ACCOUNT_CONCURRENCY = 8


@dataclass(frozen=True)
class LLMResponse:
    """One process attempt, including malformed responses and timeouts."""

    text: str
    parsed_json: dict | None
    model: str
    effort: str
    latency_sec: float
    prompt_chars: int
    completion_chars: int
    est_cost: float
    ok: bool
    error: str = ""
    account: str = ""

    @property
    def estimated_tokens(self) -> int:
        return _token_estimate(self.prompt_chars, self.completion_chars)


def _token_estimate(prompt_chars: int, completion_chars: int) -> int:
    return (prompt_chars + 3) // 4 + (completion_chars + 3) // 4


def classify_cli_failure(stderr: str) -> tuple[bool, bool]:
    """Return whether to try another account and whether to use the quota cooldown."""
    message = stderr.lower()
    quota = any(marker in message for marker in (
        "usage limit", "quota", "insufficient_quota", "credit balance", "out of credits", "weekly limit",
    ))
    failover = quota or any(marker in message for marker in (
        "rate limit", "429", "too many requests", "overloaded", "capacity", "temporarily unavailable",
        "503", "unauthorized", "401", "403", "token expired", "authentication",
    ))
    return failover, quota


def _schema_rejected(stderr: str) -> bool:
    # An echoed argv can mention --output-schema before an unrelated error.
    for line in stderr.lower().splitlines():
        message = re.sub(r"[-_ ]+", " ", line)
        if re.search(r"\b(invalid schema|unsupported schema|schema validation|"
                     r"schema (?:is )?(?:invalid|unsupported|not supported|rejected))\b", message):
            return True
        if not any(key in message for key in ("output schema", "response format", "json schema")):
            continue
        if any(marker in message for marker in (
            "invalid", "unsupported", "not supported", "does not support", "unknown", "unexpected",
            "unrecognized", "not allowed", "not valid", "not a valid", "failed to validate",
        )):
            return True
    return False


@contextmanager
def _output_schema_args(schema: dict | None) -> Iterator[list[str]]:
    if schema is None:
        yield []
        return
    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False)
    try:
        with handle:
            json.dump(schema, handle)
        yield ["--output-schema", handle.name]
    finally:
        Path(handle.name).unlink(missing_ok=True)


class CodexAccountPool:
    """Share bounded CLI slots across proposers, with independent account cooldowns."""

    def __init__(
        self,
        accounts: Sequence[str] = DEFAULT_POOL_ACCOUNTS,
        *,
        per_account_concurrency: int = DEFAULT_PER_ACCOUNT_CONCURRENCY,
        accounts_root: str | Path | None = None,
        cooldown_sec: float = 120.0,
        quota_cooldown_sec: float = 300.0,
        verify_auth: bool = True,
    ):
        if isinstance(accounts, str) or not isinstance(accounts, Sequence):
            raise ValueError("accounts must be a sequence of aliases")
        self.accounts = tuple(accounts)
        if not self.accounts or any(
            not isinstance(a, str) or not a.strip() or a == ".." or Path(a).name != a
            for a in self.accounts
        ):
            raise ValueError("accounts must contain non-empty account aliases")
        self._account_set = frozenset(self.accounts)
        if len(self._account_set) != len(self.accounts):
            raise ValueError("accounts must be distinct")
        if type(per_account_concurrency) is not int or per_account_concurrency < 1:
            raise ValueError("per_account_concurrency must be a positive integer")
        if any(not math.isfinite(t) or t < 0 for t in (cooldown_sec, quota_cooldown_sec)):
            raise ValueError("Cooldowns must be finite and nonnegative")
        self.per_account_concurrency = per_account_concurrency
        self.cooldown_sec = cooldown_sec
        self.quota_cooldown_sec = quota_cooldown_sec
        root = accounts_root or os.environ.get("CODEX_ACCOUNTS_ROOT") or Path.home() / ".codex-accounts"
        self.accounts_root = Path(root).expanduser().resolve()
        if verify_auth:
            missing = [a for a in self.accounts if not (self.accounts_root / a / "auth.json").is_file()]
            if missing:
                raise ValueError(f"Missing auth.json for Codex accounts: {', '.join(missing)}")

        self._cond = threading.Condition()
        self._in_flight = dict.fromkeys(self.accounts, 0)
        self._cooldown_until = dict.fromkeys(self.accounts, 0.0)
        self._rr_cursor = 0
        self._stats = {
            a: dict(calls=0, ok=0, errors=0, rate_limits=0, failovers=0, max_in_flight=0)
            for a in self.accounts
        }

    @property
    def max_concurrency(self) -> int:
        return len(self.accounts) * self.per_account_concurrency

    def resolve_env(self, alias: str, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        if alias not in self._account_set:
            raise ValueError(f"Unknown Codex account {alias!r}")
        env = dict(os.environ if base_env is None else base_env)
        # codex_routed_bin.py passthrough avoids manual_override and the global pool.lock.
        env["CODEX_ROUTER_DISABLED"] = "1"
        env["CODEX_HOME"] = str(self.accounts_root / alias)
        env.pop("CODEX_ROUTER_ACCOUNT", None)
        return env

    def acquire(self, *, excluded: set[str] | frozenset[str] = frozenset()) -> str:
        with self._cond:
            while True:
                # min() keeps the first tie, so scan in round-robin order.
                order = self.accounts[self._rr_cursor:] + self.accounts[:self._rr_cursor]
                candidates = [a for a in order if a not in excluded]
                if not candidates:
                    raise RuntimeError("All pooled Codex accounts excluded/exhausted for this request")
                now = time.monotonic()
                available = [a for a in candidates if self._in_flight[a] < self.per_account_concurrency]
                ready = [a for a in available if now >= self._cooldown_until[a]]
                if ready:
                    chosen = min(ready, key=self._in_flight.__getitem__)
                    self._rr_cursor = (self.accounts.index(chosen) + 1) % len(self.accounts)
                    self._in_flight[chosen] += 1
                    stats = self._stats[chosen]
                    stats["calls"] += 1
                    stats["max_in_flight"] = max(stats["max_in_flight"], self._in_flight[chosen])
                    return chosen
                if available:
                    remaining = min(self._cooldown_until[a] for a in available) - now
                    self._cond.wait(max(0.01, remaining))
                else:
                    self._cond.wait()

    def release(
        self, alias: str, *, ok: bool = True, rate_limited: bool = False,
        quota_exhausted: bool = False, failed_over: bool = False,
    ) -> None:
        with self._cond:
            self._in_flight[alias] = max(0, self._in_flight[alias] - 1)
            stats = self._stats[alias]
            stats["ok" if ok else "errors"] += 1
            stats["rate_limits"] += int(rate_limited)
            stats["failovers"] += int(failed_over)
            if quota_exhausted or rate_limited:
                cooldown = self.quota_cooldown_sec if quota_exhausted else self.cooldown_sec
                self._cooldown_until[alias] = max(self._cooldown_until[alias], time.monotonic() + cooldown)
            self._cond.notify_all()

    def snapshot_stats(self) -> dict[str, dict[str, int]]:
        with self._cond:
            return {a: {**stats, "in_flight": self._in_flight[a]} for a, stats in self._stats.items()}


class LLMProposer(ABC):
    @abstractmethod
    def propose_hypotheses_and_inquiries(self, context_bundle: dict) -> dict:
        """Propose candidate laws and executable investigations."""

    @abstractmethod
    def invent_probe_and_predicate(self, aliasing_bundle: dict) -> dict:
        """Distinguish the supplied rivals and try to predict the probe passively."""

    @abstractmethod
    def propose_horizontal_revision(self, failure_bundle: dict) -> dict:
        """Repair or refine a law while retaining verified special cases."""

    @abstractmethod
    def abstract_diagonal_template(self, success_trace: dict) -> dict:
        """Transfer an inquiry method across surface vocabularies."""


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number {value}")


def extract_json_object(text: str) -> dict:
    """Parse one raw or fenced JSON object, allowing surrounding model prose."""
    body = text.strip()
    fenced = False
    if not body.startswith(("{", "[", '"')):
        block = re.search(r"```(?:json)?\s*(?=[{\[])", body, re.IGNORECASE)
        if block:
            body = body[block.end():]
            fenced = True
        else:
            first = re.search(r"[\[{]", body)
            if first:
                body = body[first.start():]
    # Let the decoder find the object boundary, including braces and fences
    # inside generated source. Never salvage a field from a broken parent.
    result, end = json.JSONDecoder(parse_constant=_reject_constant).raw_decode(body)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    tail = body[end:].lstrip()
    if fenced and not tail.startswith("```"):
        raise ValueError("Incomplete JSON block")
    if not fenced and tail.startswith(("{", "[", "}", "]", ",")):
        raise ValueError("Expected exactly one proposal")
    return result


def _strict_object(**properties: dict) -> dict:
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


_CODE_FIELDS = {
    name: {"type": "string"} for name in ("predicate_code", "probe_code", "solver_code", "bridge_code")
}
_SCHEMA_HYPOTHESES = _strict_object(
    hypotheses={"type": "array", "items": {"type": "string"}},
    inquiries={"type": "array", "items": {"type": "string"}},
    **_CODE_FIELDS,
)
_SCHEMA_INVENT = _strict_object(explanation={"type": "string"}, **_CODE_FIELDS)
_SCHEMA_REVISION = _strict_object(
    revision={"type": "string"},
    limiting_guard={
        "type": "array",
        "items": _strict_object(
            field_name={"type": "string"}, op={"type": "string"},
            value={"anyOf": [{"type": kind} for kind in ("string", "number", "boolean")]},
        ),
    },
    **_CODE_FIELDS,
)
_SCHEMA_DIAGONAL = _strict_object(
    template=_strict_object(strategy={"type": "string"}, surface_independent={"type": "boolean"}),
    predicate_code={"type": "string"}, probe_code={"type": "string"}, bridge_code={"type": "string"},
)


_PROGRAM_REQUEST = """Return one JSON object. Include all four programs unless the
task specifies a smaller schema. Each program must be an independent top-level
Python 3.10 source string. Use only decision-time observations, handle arbitrary
action names and sizes, and never key answers by episode or family.

Strict sandbox Python rules
Write pure functions only, apart from the public replica calls below. Import only
from math, itertools, collections, statistics, functools, copy, heapq. No tools,
files, introspection, dynamic execution, or global state. Forbidden syntax and
names include getattr, setattr, delattr, hasattr, class, with, try/finally,
.format(), .format_map(), and leading-underscore attributes such as obj._x.
Never use bare except: handlers. Use typed handlers such as except ValueError:
and return finite JSON data.

Public data contract
public is a dict with episode_id, step_index, family_tag, task_view, context
(deploy_mode, channel_ids, optional scale), coarse_features (degree,
deficit_histogram, single_action_unlocks, num_tasks, num_actions, action_budget),
raw_passive_log, available_actions (list[str]), action_budget (int) and
probe_budget (float). raw_passive_log may be empty. When visible, its
partial_incidence_events is a list of {"event_id": ..., "actions": [...]}.

replica.step_batch(actions) and replica.read_channel(channel_id) return
ProbeResult(ok, cost, payload, error). Use attributes .ok, .cost, .payload, .error,
NEVER .get() on a ProbeResult. Check result.ok before reading result.payload.
replica.reset() and replica.inspect_state() return plain Python dicts.
Use res = replica.reset() then res["ok"] and res["cost"], and read
replica.inspect_state()["selected_actions"]. NEVER use .ok or .cost attributes
on these dicts. Access replica.remaining_budget directly
as an attribute, never via getattr. Batches accumulate, even across retries.
replica.step_batch(actions) has payload {"unlocked_count": int,
"selected_actions": list[str], "utility": float, "penalty": float}.
replica.read_channel(channel_id) returns a channel ID and signal. For the schema
{"channel_id": str, "signal": ...}, the signal field may be named "encoded_signal".
Use payload.get("signal", payload.get("encoded_signal")).

Passive inference and decision
predicate_code defines extract_features(public) returning a dict. Test a uniform
threshold relaxation using collections.Counter and these public quantities:
    coarse = public["coarse_features"]
    events = public["raw_passive_log"].get("partial_incidence_events", [])
    total_deg = sum(coarse["degree"].values())
    total_def = sum(int(d) * c for d, c in coarse["deficit_histogram"].items())
    n = coarse["num_tasks"]
    complete = False
    if n > 0 and total_deg >= total_def and (total_deg - total_def) % n == 0:
        shift = (total_deg - total_def) // n
        expected = Counter({int(d): c for d, c in coarse["deficit_histogram"].items()})
        complete = len(events) == n and Counter(len(e["actions"]) - shift for e in events) == expected
When complete, include {"complete": True, "relaxation": shift} even for nonzero
shifts. Otherwise include {"complete": False}. Count repeated action sets separately.

solver_code defines solve(public, features, probe_results) returning a list of
exactly k = public["action_budget"] distinct strings from public["available_actions"].
Use verified best_actions or the highest-utility measured batch when available.
With complete features and no active observations overriding them, score EVERY
batch in itertools.combinations(public["available_actions"], k) for arbitrary
k >= 2, including k == 3. Using relaxation = features["relaxation"], maximize
    sum(len(set(batch) & set(e["actions"])) >= len(e["actions"]) - relaxation for e in events)
Return the first maximizer as a list. On partial evidence without measurements,
use a conservative passive estimate.

Active inquiry
bridge_code defines check_bridge(replica, payload) returning
bool(payload.get("bridge_consistent", False)). If false, use only passive evidence
and never trust replica readings.
probe_code defines run_probe(replica, context). context contains public, features,
bridge_consistent, channel_ids, probe_budget (remaining), calibration (dict),
passive_decision, prior_observations, suffix, rivals (list, [] when none) and
template. Return a dict of the form
{"resolved": bool, "observations": [{"actions": list[str], "utility": float}, ...],
"best_actions": list[str] | None, "calibration": dict}.
Maximize G_tau = utility - probe_cost - llm_cost. Respect probe_budget and
replica.remaining_budget. Allow 0.15 per read_channel, 0.25 per step_batch and
0.05 per reset. Before each independent trial, including retries, reset if
replica.inspect_state()["selected_actions"] is nonempty. Initialize seen with
{frozenset(row["actions"]) for row in context["prior_observations"]} and add
each tested set. Never repeat a seen batch, even in a different order.

On a trusted replica, get public and features from context and use
    from itertools import combinations
    k = public["action_budget"]
    order = list(combinations(public["available_actions"], 2))
    count = len(order)
    calibration = context["calibration"]
1. When features["complete"] and bridge_consistent and not rivals, do NOT call
step_batch. If not calibration.get("ready"), always learn a nonempty calibration.
Use pair = tuple(sorted(context["passive_decision"])) if it has length 2, else
compute the best passive pair by the same score. Use rank = order.index(pair)
(match by set if public order differs). For EVERY ch in context["channel_ids"],
call replica.read_channel(ch) and set offsets[ch] = (signal - rank) % count.
Compare with the previous calibration before replacing it. For equal counts
and two distinct ranks, if exactly one channel ch has the same offset off, set
calibration = {"ready": True, "channel": ch, "offset": off, "count": count,
"rank": rank, "offsets": offsets}. Otherwise save {"ready": False, "count": count,
"rank": rank, "offsets": offsets}. Preserve an already ready calibration.
Return {"resolved": True, "observations": [], "best_actions": None,
"calibration": calibration}. Never return empty calibration on a visible control.

2. On hidden or partial logs with k == 2, calibration.get("ready") and
calibration.get("count") == count, read ONLY replica.read_channel(calibration["channel"]).
Decode cand = list(order[(signal - calibration["offset"]) % count]).
If unseen, verify with ONE replica.step_batch(cand). If utility > 0, immediately
return {"resolved": True, "observations": [{"actions": cand, "utility": utility}],
"best_actions": cand, "calibration": calibration}. Never trust an untested decode.

3. Otherwise, including a nonpositive verification, test 3–4 distinct untested
size-k batches with replica.step_batch(batch) as budget permits. Test rivals
first and prefer disjoint pairs of unused actions when k == 2. Record every measured batch in
observations. If the best utility > 0, set resolved=True and best_actions to
that batch. Otherwise set resolved=False. Preserve calibration in the result.

Repairs and revisions
When supplied, use probe_error to repair failed_probe. On retry, use the
supplied prior_observations to plan new trials and skip those sets at runtime.
Use predicate_error to repair failed_predicate and solver_errors to repair
failed_code. Fix the reported runtime or schema errors in the supplied programs.
Use recent_counterexample and prior_failed_revisions when supplied. In that
history, utility is from replay and penalty is from the original failed decision.
For a revision include limiting_guard as a list of {field_name, op, value} on
public or extracted features retaining the old law."""


class CodexCLIProposer(LLMProposer):
    """Run codex exec in read-only mode with the prompt on stdin and JSON on stdout.

    call_ledger contains an LLMResponse per attempt. Pooled proposals default to
    structured output. Rejected schemas get one retry without the schema, and
    one malformed object gets a fresh attempt. Pooled calls may fail over once
    per remaining account. All attempts share the request's call budget.
    Final process failures or a second malformed response raise RuntimeError.
    est_cost defaults to estimated tokens (one per four characters, rounded up
    separately for input and output). Set cost_per_token to convert to other units.
    """

    extract_json_object = staticmethod(extract_json_object)

    def __init__(
        self,
        model: str = "gpt-6.3-astra",
        effort: str = "medium",
        timeout_sec: float = 300.0,
        cost_per_token: float = 1.0,
        executable: str = "/home/erzhu419/.local/bin/codex",
        *,
        account_pool: CodexAccountPool | None = None,
        ephemeral: bool | None = None,
        structured_output: bool | None = None,
    ):
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive and finite")
        if not math.isfinite(cost_per_token) or cost_per_token < 0:
            raise ValueError("cost_per_token must be nonnegative and finite")
        self.model = model
        self.effort = effort
        self.timeout_sec = timeout_sec
        self.cost_per_token = cost_per_token
        self.executable = executable
        self.account_pool = account_pool
        self.ephemeral = (account_pool is not None) if ephemeral is None else bool(ephemeral)
        self.structured_output = (
            (account_pool is not None) if structured_output is None else bool(structured_output)
        )
        self._lock = threading.Lock()
        self.call_ledger: list[LLMResponse] = []

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.call_ledger)

    @property
    def total_cost(self) -> float:
        with self._lock:
            return sum(call.est_cost for call in self.call_ledger)

    @property
    def estimated_tokens(self) -> int:
        with self._lock:
            return sum(call.estimated_tokens for call in self.call_ledger)

    def _invoke(
        self, prompt: str, *, output_schema: dict | None = None,
        remaining_llm_calls: int | None = None, retry_malformed: bool = False,
    ) -> LLMResponse:
        if remaining_llm_calls is not None and remaining_llm_calls <= 0:
            raise RuntimeError("No LLM calls remaining")
        command = [
            self.executable, "exec", *(["--ephemeral"] if self.ephemeral else []),
            "--sandbox", "read-only", "-m", self.model,
            "-c", f"model_reasoning_effort={json.dumps(self.effort)}",
        ]
        pool = self.account_pool
        excluded: set[str] = set()
        attempts = 0
        with _output_schema_args(output_schema if self.structured_output else None) as schema_args:
            while True:
                alias = pool.acquire(excluded=excluded) if pool is not None else ""
                ok = failover = quota = retry = False
                try:
                    response, process_failed, stderr = self._attempt(
                        [*command, *schema_args, "-"], prompt, alias,
                    )
                    attempts += 1
                    can_retry = remaining_llm_calls is None or attempts < remaining_llm_calls
                    ok = response.ok
                    if not process_failed:
                        if ok or not retry_malformed or not can_retry:
                            return response
                        retry_malformed = False
                        prompt += "\nRetry. Emit only one valid JSON object with escaped source strings."
                        excluded.clear()
                        continue
                    if schema_args and can_retry and _schema_rejected(stderr):
                        schema_args = []
                        continue
                    if pool is not None and stderr:
                        failover, quota = classify_cli_failure(stderr)
                        retry = can_retry and failover and len(excluded) + 1 < len(pool.accounts)
                    if not retry:
                        raise RuntimeError(response.error)
                    excluded.add(alias)
                finally:
                    if pool is not None:
                        pool.release(
                            alias, ok=ok, rate_limited=failover, quota_exhausted=quota, failed_over=retry,
                        )

    def _attempt(self, command: list[str], prompt: str, alias: str) -> tuple[LLMResponse, bool, str]:
        """Record one attempt, retaining the full failure stderr for classification."""
        started = time.monotonic()
        text, error, stderr = "", "", ""
        parsed = None
        try:
            options = {"env": self.account_pool.resolve_env(alias)} if self.account_pool is not None else {}
            proc = subprocess.run(
                command, input=prompt, text=True, capture_output=True, timeout=self.timeout_sec,
                **options,
            )
            text = proc.stdout or ""
            if proc.returncode:
                stderr = proc.stderr or ""
                detail = " ".join(stderr.split())[-512:]
                error = f"codex exited {proc.returncode}" + (f": {detail}" if detail else "")
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout or ""
            text = partial.decode(errors="replace") if isinstance(partial, bytes) else partial
            error = f"timeout after {self.timeout_sec}s"
        except (OSError, UnicodeError) as exc:
            error = str(exc) or type(exc).__name__

        process_failed = bool(error)
        if not process_failed:
            try:
                parsed = extract_json_object(text)
            except ValueError as exc:
                error = f"malformed JSON: {exc}"
        response = LLMResponse(
            text=text, parsed_json=parsed, model=self.model, effort=self.effort,
            latency_sec=time.monotonic() - started, prompt_chars=len(prompt),
            completion_chars=len(text),
            est_cost=self.cost_per_token * _token_estimate(len(prompt), len(text)),
            ok=parsed is not None, error=error, account=alias,
        )
        with self._lock:
            self.call_ledger.append(response)
        return response, process_failed, stderr

    def _request(self, task: str, data: dict, output_schema: dict) -> dict:
        prompt = f"{task}\n{_PROGRAM_REQUEST}\nInput data\n{canonical_json(data)}"
        result = self._invoke(
            prompt, output_schema=output_schema, remaining_llm_calls=data.get("remaining_llm_calls"),
            retry_malformed=True,
        )
        if result.parsed_json is None:
            raise RuntimeError(result.error)
        return deepcopy(result.parsed_json)

    def propose_hypotheses_and_inquiries(self, context_bundle: dict) -> dict:
        return self._request(
            "Propose hypotheses and inquiries as two lists of strings AND always include all four "
            "executable Python strings: predicate_code, probe_code, solver_code, and bridge_code.",
            context_bundle, _SCHEMA_HYPOTHESES,
        )

    def invent_probe_and_predicate(self, aliasing_bundle: dict) -> dict:
        return self._request(
            "Invent a distinguishing probe and a passive predicate. Describe their information requirements "
            "in the explanation string.",
            aliasing_bundle, _SCHEMA_INVENT,
        )

    def propose_horizontal_revision(self, failure_bundle: dict) -> dict:
        if failure_bundle.get("refinement_reason"):
            goal = (
                "This decision succeeded. Address refinement_reason while preserving the successful "
                "decision and all previously passed cases. Do not invent a counterexample. "
            )
        else:
            goal = (
                "Inspect counterexample_summary (especially failed_actions, penalty, utility vs "
                "max_possible_utility) and prior_failed_revisions. Your revised solver_code MUST change "
                "the failing decision on this witness to achieve higher utility (and zero penalty) "
                "while still preserving all previously passed cases. "
            )
        return self._request(
            "Propose a revision retaining verified cases. Check bridge and scope before revising the law. "
            f"{goal}"
            "When partial_incidence_events covers all num_tasks distinct tasks and deficit_histogram "
            "is consistent with a uniform relaxation of event lengths, update both predicate_code "
            "and solver_code. Set complete=True for consistent full coverage even under relaxation. "
            "Infer the shift from public evidence and optimize for arbitrary action_budget k >= 2 "
            "using the relaxed thresholds. Preserve strict conjunction when shift == 0. "
            "Always return valid JSON containing predicate_code, probe_code, solver_code, "
            "bridge_code, a revision string, and limiting_guard.",
            failure_bundle, _SCHEMA_REVISION,
        )

    def abstract_diagonal_template(self, success_trace: dict) -> dict:
        return self._request(
            "Abstract a reusable inquiry across action vocabularies. Keep surface-independent code "
            "unchanged where possible. Omit solver_code, actions and learned calibration values. "
            'Return only {"template": {"strategy": "...", "surface_independent": true}, '
            '"predicate_code": "...", "probe_code": "...", "bridge_code": "..."}.',
            success_trace, _SCHEMA_DIAGONAL,
        )


_PREDICATE = '''def extract_features(public, plan=True):
    from collections import Counter
    from itertools import combinations

    log = public.get("raw_passive_log", {})
    edges = {task: set(items) for task, items in log.get("dependencies", {}).items()}
    for event in log.get("events", []):
        edges.setdefault(event["task"], set()).add(event["action"])
    for event in log.get("partial_incidence_events", []):
        edges[str(event["event_id"])] = set(event["actions"])
    pairs = {}
    for items in edges.values():
        for x, y in combinations(sorted(items), 2):
            left, right = pairs.setdefault(x, {}), pairs.setdefault(y, {})
            left[y] = left.get(y, 0) + 1
            right[x] = right.get(x, 0) + 1
    extra = {}
    coarse = public.get("coarse_features", {})
    if "deficit_histogram" in coarse:
        # Test a uniform relaxation using the two public incidence totals.
        gaps = Counter({int(d): n for d, n in coarse["deficit_histogram"].items()})
        degree = Counter(coarse["degree"])
        n = sum(gaps.values())
        shift = (sum(degree.values()) - sum(d * gaps[d] for d in gaps)) / n
        actions, k = public["available_actions"], public["action_budget"]
        extra = {"relaxation": shift, "complete": len(edges) == n}
        if plan and k == 2 and shift == 0 and set(gaps) == {2}:
            order = list(combinations(actions, 2))
            extra["calibration_key"] = max(range(len(order)), key=lambda i:
                pairs.get(order[i][0], {}).get(order[i][1], 0)) if edges else None
        # Upper-bound hidden gains by allocating unobserved incidence to
        # the cheapest missing deficits first. No hidden edges are assumed.
        if plan and len(edges) < n:
            if not edges and k == 2 and shift == 0:
                extra["capacities"] = dict(degree)
            singles = Counter(coarse["single_action_unlocks"])
            for edge in edges.values():
                degree.subtract(edge)
                gaps[len(edge) - shift] -= 1
                if len(edge) - shift == 1:
                    singles.subtract(edge)
            bounds = []
            for batch in combinations(actions, k):
                visible = sum(len(edge.intersection(batch)) >= len(edge) - shift
                              for edge in edges.values())
                cap = sum(degree[x] - singles[x] for x in batch)
                upper = visible + min(gaps[1], sum(singles[x] for x in batch))
                for d in range(2, k + 1):
                    gain = min(gaps[d], cap // d)
                    upper += gain
                    cap -= d * gain
                bounds.append([list(batch), visible, upper])
            extra["bounds"] = sorted(bounds, key=lambda b: (-b[2], -b[1]))
    return {
        **extra,
        "dependencies": {task: sorted(items) for task, items in edges.items()},
        "cooccurrence": pairs,
        "thresholds": log.get("thresholds", {}),
        "conflicts": log.get("conflicts", []),
    }
'''


_PASSIVE_PREDICATE = _PREDICATE.replace("plan=True", "plan=False")


_PROBE = '''def run_probe(public, features, replica=None):
    import math
    from itertools import combinations

    # Live sandbox uses (replica, context). The offline planner below also
    # accepts the original (public, features[, replica]) interface.
    if not isinstance(public, dict):
        replica, ctx = public, features
        public, features = ctx["public"], ctx["features"]
        cal = ctx.get("calibration", {})
        order = list(combinations(public["available_actions"], 2))
        count = len(order)
        rank = features.get("calibration_key")
        rivals = ctx.get("rivals")
        if rank is not None and features["complete"] and not rivals:
            readings = {ch: replica.read_channel(ch).payload["encoded_signal"]
                        for ch in public["context"]["channel_ids"]}
            offsets = {ch: (value - rank) % count for ch, value in readings.items()}
            stable = [ch for ch in offsets if offsets[ch] == cal.get("offsets", {}).get(ch)]
            new = {"rank": rank, "offsets": offsets, "count": count, "ready": False}
            if cal.get("count") == count and cal.get("rank") != rank and len(stable) == 1:
                new.update(channel=stable[0], offset=offsets[stable[0]], ready=True)
            out = {"calibration": new, "resolved": True}
            if not cal and not ctx.get("template", {}).get("verified_pair_count"):
                x, y = order[rank]
                replica.step_batch([x])
                joint = replica.step_batch([y])
                value = joint.payload["utility"]
                out["verified_pair_count"] = value == features["cooccurrence"][x][y]
                out["observations"] = [{"actions": [x, y], "utility": value}]
            return out
        if (not rivals and "calibration_key" in features and not features["dependencies"]
                and cal.get("count") == count and "channel" in cal):
            signal = replica.read_channel(cal["channel"]).payload["encoded_signal"]
            return {"decoded": order[(signal - cal["offset"]) % count], "resolved": True}
        observations = []
        best = -float("inf")
        bounds = [[batch, 0, float("inf")] for batch in rivals] if rivals else features.get("bounds", [])
        capacity = None if rivals else features.get("capacities")
        reset = bool(replica.inspect_state().get("selected_actions"))
        if ctx.get("suffix"):
            bounds.sort(key=lambda row: row[0] != ctx["suffix"])
        for batch, lower, upper in bounds:
            # Distinct completed conjunctions consume disjoint incidence.
            if capacity:
                upper = min(upper, min(capacity[x] for x in batch))
            if upper <= best:
                continue
            if replica.remaining_budget < (0.30 if reset else 0.25):
                return {"observations": observations, "resolved": False, "budget_exhausted": True}
            if reset:
                replica.reset()
            value = replica.step_batch(batch).payload["utility"]
            reset = True
            if capacity:
                for x in batch:
                    capacity[x] -= value
            observations.append({"actions": batch, "utility": value})
            best = max(best, value)
        return {"observations": observations, "resolved": bool(observations) or features.get("complete", False),
                "singletons": public["coarse_features"].get("single_action_unlocks", {})}

    actions = public["available_actions"]
    k = min(public["action_budget"], len(actions))
    cost = public.get("context", {}).get("batch_cost", 1.0)
    if isinstance(cost, bool) or not math.isfinite(cost) or cost <= 0:
        raise ValueError("Expected a positive batch cost")
    limit = max(0, int(public["probe_budget"] / cost))
    pairs = features.get("cooccurrence", {})
    def priority(batch):
        return sum(pairs.get(x, {}).get(y, 0) for x, y in combinations(batch, 2))

    candidates = (batch for size in range(min(2, k), k + 1) if size > 0
                  for batch in combinations(actions, size))
    plan = [list(batch) for batch in sorted(candidates, key=priority, reverse=True)[:limit]]
    if replica is None:
        return plan
    observations = []
    start = replica.spent_cost
    for batch in plan:
        if replica.remaining_budget < cost:
            break
        replica.reset()
        result = replica.step_batch(batch)
        if not result.ok:
            break
        value = result.payload.get("utility", result.payload.get("unlocked"))
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            observations.append({"actions": batch, "utility": value})
    return {"observations": observations, "cost": replica.spent_cost - start}
'''


_SOLVER = '''def solve(public, features, probe_results):
    import math
    from itertools import combinations

    edges = features.get("dependencies", {})
    thresholds = dict(features.get("thresholds", {}))
    conflicts = features.get("conflicts", [])
    # revision
    if "identified" in probe_results:
        return list(probe_results["identified"])
    if "decoded" in probe_results:
        return list(probe_results["decoded"])
    observed = {}
    for row in probe_results.get("observations", []):
        value = row.get("utility")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            observed[frozenset(row["actions"])] = value
    actions = public["available_actions"]
    if observed and not features.get("complete", False):
        winner = max(observed, key=observed.get)
        return [x for x in actions if x in winner]
    best, best_value = [], -float("inf")
    for batch in combinations(actions, public["action_budget"]):
        selected = frozenset(batch)
        if any(set(lock) <= selected for lock in conflicts):
            continue
        if selected in observed:
            value = observed[selected]
        else:
            value = sum(0 < thresholds.get(task, len(items)) <= len(selected.intersection(items))
                        for task, items in edges.items())
        if value > best_value:
            best, best_value = list(batch), value
    return best
'''


_REVISION = '''if "relaxation" in features:
        thresholds.update({t: len(edge) - features["relaxation"] for t, edge in edges.items()})
    thresholds.update(probe_results.get("thresholds", {}))
    conflicts = probe_results.get("conflicts", conflicts)
    if probe_results.get("bridge_consistent") is False and edges:
        # A canary exposes no endpoints. Hedge against contention by
        # avoiding the pair producing the highest simultaneous demand.
        def demand(pair):
            return sum(len(set(pair).intersection(e)) >= thresholds.get(t, len(e))
                       for t, e in edges.items())
        hot = max(combinations(public["available_actions"], 2), key=demand)
        conflicts = conflicts + [hot]'''


_BRIDGE = '''def check_bridge(replica, production):
    import math

    if isinstance(production, dict) and "bridge_consistent" in production:
        return production["bridge_consistent"] is True

    def reading(result):
        actions = None
        if isinstance(result, dict):
            if result.get("ok", True) is not True or result.get("error"):
                return None
            result = result.get("payload", result)
            if not isinstance(result, dict):
                return None
            actions = result.get("actions", result.get("chosen_actions"))
            if actions is not None:
                if not isinstance(actions, (list, tuple)):
                    return None
                actions = tuple(actions)
            result = result.get("utility")
        if isinstance(result, bool) or not isinstance(result, (int, float)) or not math.isfinite(result):
            return None
        return result, actions

    left, right = reading(replica), reading(production)
    return left is not None and left == right
'''


class ScriptedProposer(LLMProposer):
    """Offline hypergraph programs parameterized by the public input at run time.

    The sandbox programs consume partial incidence events, resettable batches,
    encoded channels and a production canary. They also accept the original
    event-log, offline planner and aligned numeric reading interfaces.
    """

    @staticmethod
    def _programs(revise: bool = False) -> dict:
        return {
            "predicate_code": _PREDICATE,
            "probe_code": _PROBE,
            "solver_code": _SOLVER.replace("# revision", _REVISION if revise else ""),
            "bridge_code": _BRIDGE,
        }

    def propose_hypotheses_and_inquiries(self, context_bundle: dict) -> dict:
        return {
            **self._programs(),
            "predicate_code": _PASSIVE_PREDICATE,
            "hypotheses": ["Unmet prerequisites act jointly unless a lower threshold is observed."],
            "inquiries": ["Probe co-occurring actions on reset copies and compare a production sentinel."],
        }

    def invent_probe_and_predicate(self, aliasing_bundle: dict) -> dict:
        return self._programs()

    def propose_horizontal_revision(self, failure_bundle: dict) -> dict:
        programs = self._programs(revise=True)
        # A solver-only revision preserves the passive planner setting and
        # hence the representation shared with future passive proposals.
        if failure_bundle.get("programs", {}).get("predicate_code") == _PASSIVE_PREDICATE:
            programs["predicate_code"] = _PASSIVE_PREDICATE
        return {
            **programs,
            "limiting_guard": [{"field_name": "relaxation", "op": "==", "value": 0}],
            "revision": "Use verified thresholds and conflict locks, retaining all-required defaults.",
        }

    def abstract_diagonal_template(self, success_trace: dict) -> dict:
        return {
            **self._programs(revise=True),
            "template": {
                "trigger": "Marginal unlock counts fail to predict joint gains.",
                "verified_pair_count": success_trace.get("observations", {}).get("verified_pair_count", False),
                "steps": ["recover co-occurrences", "test joint batches", "validate replica utility"],
            },
        }
