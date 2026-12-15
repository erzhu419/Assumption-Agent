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
from hashlib import sha256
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
    prompt_sha256: str = ""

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


_PROGRAM_CONTRACT = """Return one JSON object. Include all four programs unless the
task specifies a smaller schema. Each program must be an independent top-level
Python 3.10 source string. Use only decision-time observations, handle arbitrary
action names and sizes, and never key answers by episode or family.

Strict sandbox Python rules
Write pure functions apart from the public replica calls below. Return only
finite JSON data. Import only allowed exports from math, itertools, collections,
statistics, functools, copy, heapq. No tools, files, introspection, dynamic
execution or global state. Forbidden names include type, open, eval, exec, compile,
getattr, setattr, delattr, hasattr, globals, locals, vars, dir, input, breakpoint
and names starting with __. Use isinstance(...) instead of type(...). No class definitions or class patterns, async def,
with, try/finally or bare except. Use typed exception handlers. Attributes are
read-only. The sandbox forbids .format(), .format_map() and attributes starting
with _, gi_, cr_, ag_, tb_ or f_.

Public data contract
public is an EpisodePublicView dict with episode_id, step_index, family_tag,
task_view, context, coarse_features, raw_passive_log, available_actions
(list[str]), action_budget (int) and probe_budget (float). raw_passive_log
may be empty. Follow arena_contract in the input for legal actions, observation
formats, available methods and prices. Choose only from available_actions.

replica.step_batch(actions) returns ProbeResult(ok, cost, payload, error).
Use attributes .ok, .cost, .payload, .error,
NEVER .get() on a ProbeResult. Check result.ok before reading result.payload.
replica.reset() and replica.inspect_state() return plain Python dicts. Read
res["ok"] and res["cost"] from the reset result and selected actions from
replica.inspect_state()["selected_actions"]. NEVER use .ok or .cost attributes
on these dicts. Access replica.remaining_budget directly as an attribute."""


_DIAGONAL_REQUEST = _PROGRAM_CONTRACT + """

Preserve the signatures and return formats of extract_features(public),
run_probe(replica, context) and check_bridge(replica, payload). Handle arbitrary
action_budget >= 2. Preserve the checks on passive_decision, prior_observations,
calibration, bridge consistency and the remaining probe budget."""


_PROGRAM_REQUEST = _PROGRAM_CONTRACT + """

Passive inference and decision
predicate_code defines extract_features(public) returning a JSON-safe dict
including "complete": bool. Compare raw_passive_log with the public summary
statistics in coarse_features. Set "complete": True only when the evidence is
internally consistent and determines the decision without active probing.
Set "complete": False when observations are missing, redacted, inconsistent
with your current model or insufficient to choose a batch.

solver_code defines solve(public, features, probe_results) returning a list of
exactly public["action_budget"] strings in a legal production action.
Handle arbitrary action_budget >= 2. Prefer verified best_actions or the
highest-utility measured batch in observations. Without verified measurements,
choose the batch best supported by features and raw_passive_log.

Active inquiry and calibration
bridge_code defines check_bridge(replica, payload) returning a bool for the
control in arena_contract. The host obtains and pays for the control.

probe_code defines run_probe(replica, context). context contains public, features,
bridge_consistent, channel_ids, probe_budget (remaining), calibration (dict),
passive_decision, prior_observations, control_observations, suffix, rivals
(list, [] when none) and template (a read-only collections.abc.Mapping).
Use context["template"] with [], .get(), in, iteration and len(). Do not
assume isinstance(template, dict) or call dict.get(template, ...).
Each prior control provides a
host-verified winner and channel_signals from that scope. The host checks
decoder readiness independently. Return a dict of the form
{"resolved": bool, "observations": [{"actions": list[str], "utility": float}, ...],
"best_actions": list[str] | None, "calibration": dict}.

Maximize G_tau, the utility after probe and LLM costs. Respect context["probe_budget"]
and replica.remaining_budget. Actions accumulate across calls and retries.
Before each independent trial, allow for the reset cost and call replica.reset()
if selected_actions is nonempty. Check that the whole trial is affordable.
Skip trials already in prior_observations or tested during this call. Record
every complete measurement with its utility and preserve calibration.

Repairs and revisions
When supplied, use probe_error to repair failed_probe. On retry, use the
supplied prior_observations to plan new trials. Use predicate_error to repair
failed_predicate and solver_errors to repair failed_code. Fix the reported
runtime or schema errors in the supplied programs. Use recent_counterexample
and prior_failed_revisions when supplied. In that history, utility is from
replay and penalty is from the original failed decision. Address refinement_reason
when present without discarding a successful decision. For a revision include
limiting_guard as a list of {field_name, op, value} on public or extracted
features retaining the old law."""


_SET_GUIDANCE = """Unordered actions
Use distinct actions. Permutations of a batch count as the same trial.
When present, partial_incidence_events is a list of records with event_id and
actions. The step_batch payload includes unlocked_count, selected_actions,
utility and penalty. replica.read_channel(channel_id) also returns a ProbeResult.
Read channel signals with
payload.get("signal", payload.get("encoded_signal")).
For check_bridge return bool(payload.get("bridge_consistent", False)).
If false, use only passive evidence and never trust replica readings.

On a trusted replica with bridge_consistent true, use the following protocol.
When features["complete"] is true and rivals is empty, do NOT call step_batch.
If calibration.get("ready") is true, preserve calibration unchanged.
Otherwise read the diagnostic channels in context["channel_ids"]. Compare
their signals with context["passive_decision"] and the public candidate
structure across visible controls. Store observations
and your running hypothesis in calibration. Set "ready": True only when exactly
one channel's decoding rule is consistently validated across at least two
visible controls with distinct winning decisions.
Return {"resolved": True, "observations": [], "best_actions": None,
"calibration": calibration}. Never return an empty calibration on a visible control.

For hidden or incomplete logs or nonempty rivals, first check whether
calibration.get("ready") is true and the mapping applies to the current
candidate space. If so, read the calibrated channel and verify its proposed
batch with ONE replica.step_batch call if untested. Accept the measured batch
if it reaches a clear public upper bound (implied by public metadata).
Also accept it if its utility matches the expected utility and neither
raw_passive_log nor coarse_features suggests a better untested candidate.
On acceptance return "resolved": True with that batch as best_actions.

Otherwise, including when no verified decode is available, test 3–4 informative,
distinct, untested batches via replica.step_batch, testing rivals first. Rank
batches by raw_passive_log and coarse_features. Stop early ONLY at a clear
public upper bound or if another trial is unaffordable. After exploration,
if any measurement was positive, return "resolved": True with the highest-utility
measured batch as best_actions. Otherwise return "resolved": False."""


_TX_GUIDANCE = """Ordered actions
Preserve order throughout. Different orders are different trials, even when
they contain the same actions. Expand public macros to their atoms before
submission and account for each atom. Keep commit_op last. A prefix receipt
without a commit bit gives no utility. For a complete legal word ending in
commit_op, step_batch(word).payload returns {"committed": True, "commit_bit": 0|1,
"utility": float(bit)}. Record every complete measured word in observations as
{"actions": list(word), "utility": float(result.payload["utility"])}. Use only
methods listed in arena_contract.

For check_bridge compare replica_commit and production_commit in the raw
control payload. A match only covers the tested control. The solver can receive
that payload in probe_results["control"] and the comparison in
probe_results["bridge_consistent"]. Distinguish a control from a target
measurement. A mismatch invalidates direct use of replica outcomes in production.
If passive evidence is insufficient, test rivals first.
Expand any public macros into atoms and explore diverse, untested complete legal orders
(beyond merely swapping the first two atoms), testing up to 3–4 informative
distinct orders per call within probe_budget.
Call replica.reset() whenever selected_actions is nonempty.
Stop immediately once result.payload.get('commit_bit') == 1 (utility > 0) and return
{'resolved': True, 'observations': obs, 'best_actions': list(word),
'calibration': calibration}. Never exhaust probe_budget by brute-forcing all
permutations."""


_FLAT_GUIDANCE = """Flat archive
Use the retrieved archive of prior public inputs, programs, receipts, outcomes
and repairs when relevant. Recheck compatibility before reusing a program or
calibration. Rebind action names on a new surface and use the same replica
tools to test uncertain decisions. Keep earlier successful cases working."""


def _is_tx(bundle: dict) -> bool:
    public = bundle.get("public", bundle)
    contract = bundle.get("arena_contract") or {}
    return (contract.get("arena") == "tx_recovery" or contract.get("ordered") is True
            or public.get("task_view", {}).get("goal_kind") == "tx_recovery")


def _program_request(data: dict) -> str:
    sections = [_PROGRAM_REQUEST, _TX_GUIDANCE if _is_tx(data) else _SET_GUIDANCE]
    if data.get("mode") == "flat_strong":
        sections.append(_FLAT_GUIDANCE)
    return "\n\n".join(sections)


_PROMPT_BYTES = 24_000
_RETRY_INSTRUCTION = "\nRetry. Emit only one valid JSON object with escaped source strings."


class MalformedProposal(RuntimeError):
    """A completed CLI invocation whose response failed JSON validation."""


class PromptTooLarge(RuntimeError):
    """Mandatory input exceeded the wire budget before any CLI invocation."""


def _mandatory_inputs(bundle: dict) -> dict:
    return {k: bundle[k] for k in ("public", "arena_contract", "programs") if k in bundle}


def _compact_bundle(bundle: dict, limit: int = _PROMPT_BYTES, *, wire: bool = False) -> dict:
    """Bound the complete JSON input without changing execution or replay data."""
    def size(value):
        if wire:
            return len(canonical_json(value).encode("utf-8"))
        return len(json.dumps(value, default=str))

    separator = 1 if wire else 2
    if size(bundle) <= limit:
        return bundle

    def fit(value, budget, *, skip_oversized=False):
        if size(value) <= budget:
            return value
        if isinstance(value, (tuple, list)):
            items = []
            remaining = budget - 2
            for item in value:
                cost = size(item) + (separator if items else 0)
                if cost > remaining:
                    if skip_oversized:
                        continue
                    break
                items.append(item)
                remaining -= cost
            return items
        if not isinstance(value, dict):
            return ""  # Never send a partial source program.
        # Preserve small fields (contract, schema, budgets) intact, then
        # share remaining bytes among oversized maps and summaries.
        fields = sorted(value, key=lambda k: size(value[k]))
        result = {}
        remaining = budget - 2
        if wire and value.get("prompt_truncated") is True:
            # A per-field share can turn True into "" even when the flag fits.
            fields.remove("prompt_truncated")
            marker_size = size({"prompt_truncated": True})
            if marker_size <= budget:
                result["prompt_truncated"] = True
                remaining = budget - marker_size
        for i, key in enumerate(fields):
            # Remove the braces and empty string, then account for the separator.
            overhead = size({key: ""}) - 4 + (separator if result else 0)
            allowance = remaining // (len(fields) - i) - overhead
            if allowance >= 2:
                result[key] = fit(value[key], allowance)
                remaining -= overhead + size(result[key])
        return result

    bundle = bundle.copy()
    cases = bundle.pop("prior_solved_cases", None)
    solver = bundle.get("programs", {}).get("solver_code")
    if isinstance(solver, str) and solver == bundle.get("failed_code"):
        del bundle["failed_code"]

    # Reserve all current inputs and other history before packing complete
    # solved cases in recency order. Never recursively sample a solved case.
    if size(bundle) <= limit:
        marked = {**bundle, "prompt_truncated": True}
        if size(marked) <= limit:
            bundle = marked
        if cases:
            space = limit - size({**bundle, "prior_solved_cases": []})
            if space >= 0:
                bundle["prior_solved_cases"] = fit(cases, space + 2, skip_oversized=True)
        return bundle

    bundle["prompt_truncated"] = True
    reserved = {}
    if wire:
        mandatory = _mandatory_inputs(bundle)
        mandatory_size = size(mandatory)
        if mandatory_size > limit:
            raise PromptTooLarge("Mandatory CLI input exceeds byte budget")
    if wire or cases is not None:
        history_fields = ("archive", "prior_failed_revisions")
        repair = wire and ("probe_error" in bundle or "failed_probe" in bundle)
        if not repair:
            history_fields += ("prior_observations",)
        elif bundle.get("prior_observations"):
            # Reserve paid trials before sharing space among source and history.
            # Only an oversized list itself can force a cut between whole trials.
            empty = size({"prior_observations": []})
            if empty <= limit:
                records = bundle.pop("prior_observations")
                reserved["prior_observations"] = fit(records, limit - empty + 2)
                # Merging the two objects removes two braces and adds a comma.
                limit -= size(reserved) - 1
        # Preserve current evidence and executable sources while ranked
        # historical examples can absorb the excess.
        for key in history_fields:
            history = bundle.get(key)
            if isinstance(history, (list, tuple)):
                bundle[key] = []
                space = limit - size(bundle)
                if space >= 0:
                    bundle[key] = fit(history, space + 2)
                    return reserved | bundle
                del bundle[key]
                if size(bundle) <= limit:
                    return reserved | bundle
    if wire:
        # Failed snippets are diagnostics. Keep the executable bundle intact.
        sources = ("failed_probe", "failed_code", "failed_predicate")
        if reserved:
            sources += ("observations",)  # Paid trials are already reserved.
        for key in sorted((k for k in sources if k in bundle), key=lambda k: size(bundle[k]), reverse=True):
            del bundle[key]
            if size(bundle) <= limit:
                return reserved | bundle
        if mandatory_size <= limit:
            extra = {k: v for k, v in bundle.items() if k not in mandatory}
            if not mandatory:
                return reserved | fit(extra, limit)
            # Joining two nonempty JSON objects trades two braces for one comma.
            extra_budget = limit - mandatory_size + 1
            if extra and extra_budget >= 2:
                fitted_extra = fit(extra, extra_budget)
                if fitted_extra:
                    return reserved | mandatory | fitted_extra
            return reserved | mandatory
        if "programs" in mandatory:
            raise PromptTooLarge("Mandatory CLI input exceeds byte budget")

    # Sample long event streams, retaining real records and the original totals.
    public = bundle.get("public", {})
    if "raw_passive_log" in public:
        log = {k: v[:12] if isinstance(v, (list, tuple)) else v
               for k, v in public["raw_passive_log"].items()}
        bundle["public"] = {**public, "raw_passive_log": log}
    if wire and size(bundle) > limit:
        # A large feature map can still force a generic fit. Keep the action
        # contract alongside the paid trials whenever both fit in full.
        if reserved and "public" in bundle:
            public_size = size({"public": bundle["public"]})
            if public_size <= limit:
                reserved["public"] = bundle.pop("public")
                limit -= public_size - 1
    return reserved | fit(bundle, limit)


class CodexCLIProposer(LLMProposer):
    """Run codex exec in read-only mode with the prompt on stdin and JSON on stdout.

    call_ledger contains an LLMResponse per attempt. Pooled proposals default to
    structured output. Rejected schemas get one retry without the schema, and
    one malformed object gets a fresh attempt. Pooled calls may fail over once
    per remaining account. All attempts share the request's call budget.
    Metered inventions require a new engine authorization for every attempt.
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
                        prompt += _RETRY_INSTRUCTION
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
        if len(prompt.encode("utf-8")) > _PROMPT_BYTES:
            raise RuntimeError("Complete CLI prompt exceeds byte budget")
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
            prompt_sha256=sha256(prompt.encode("utf-8")).hexdigest(),
            completion_chars=len(text),
            est_cost=self.cost_per_token * _token_estimate(len(prompt), len(text)),
            ok=parsed is not None, error=error, account=alias,
        )
        with self._lock:
            self.call_ledger.append(response)
        return response, process_failed, stderr

    @staticmethod
    def _build_prompt(task: str, data: dict, output_schema: dict) -> str:
        def header_and_limit(instructions):
            header = f"{task}\n{instructions}\nInput data\n"
            # Reserve space for the one optional retry line before fitting JSON.
            return header, _PROMPT_BYTES - len((header + _RETRY_INSTRUCTION).encode("utf-8"))

        header, limit = header_and_limit(_program_request(data))
        if limit < 2:
            raise PromptTooLarge("CLI instructions exceed byte budget")
        if (output_schema is _SCHEMA_DIAGONAL and data.get("programs")
                and len(canonical_json(_mandatory_inputs(data)).encode("utf-8")) > limit):
            # Omit the excluded solver only when the current programs cannot fit.
            programs = {k: v for k, v in data["programs"].items() if k != "solver_code"}
            data = {**data, "programs": programs, "prompt_truncated": True}
            if len(canonical_json(_mandatory_inputs(data)).encode("utf-8")) > limit:
                # Large working probes can require the space used by general
                # synthesis guidance. Keep the sandbox rules and public contract.
                header, limit = header_and_limit(_DIAGONAL_REQUEST)
        elif (output_schema is _SCHEMA_REVISION and data.get("programs")
              and len(canonical_json(_mandatory_inputs(data)).encode("utf-8")) > limit):
            # Revision can reuse the incumbent probe and bridge without resending their source.
            programs = {k: v for k, v in data["programs"].items() if k not in ("probe_code", "bridge_code")}
            data = {**data, "programs": programs, "prompt_truncated": True}
        return header + canonical_json(_compact_bundle(data, limit, wire=True))

    def _request(self, task: str, data: dict, output_schema: dict, *, single_attempt=False) -> dict:
        prompt = self._build_prompt(task, data, output_schema)
        if len((prompt + _RETRY_INSTRUCTION).encode("utf-8")) > _PROMPT_BYTES:
            raise PromptTooLarge("Complete CLI prompt exceeds byte budget")
        allowance = data.get("remaining_llm_calls")
        if single_attempt:
            allowance = 1 if allowance is None else min(allowance, 1)
        result = self._invoke(
            prompt, output_schema=output_schema, remaining_llm_calls=allowance,
            retry_malformed=not single_attempt,
        )
        if result.parsed_json is None:
            raise MalformedProposal(result.error)
        return deepcopy(result.parsed_json)

    def propose_hypotheses_and_inquiries(self, context_bundle: dict) -> dict:
        return self._request(
            "Propose hypotheses and inquiries as two lists of strings AND always include all four "
            "executable Python strings: predicate_code, probe_code, solver_code, and bridge_code.",
            context_bundle, _SCHEMA_HYPOTHESES,
        )

    def invent_probe_and_predicate(self, aliasing_bundle: dict, *, single_attempt: bool | None = None) -> dict:
        if single_attempt is None:
            mode = aliasing_bundle.get("mode")
            single_attempt = mode is not None and mode not in ("flat_base", "flat_strong")
        return self._request(
            "Invent a distinguishing probe and a passive predicate. Describe their information requirements "
            "in the explanation string.",
            aliasing_bundle, _SCHEMA_INVENT, single_attempt=single_attempt,
        )

    def propose_horizontal_revision(self, failure_bundle: dict) -> dict:
        reason = failure_bundle.get("refinement_reason")
        if reason:
            # The engine appends a proposed solution to its observation on paid successes.
            if isinstance(reason, str):
                observation = reason.partition("; refine predicate_code and solver_code ")[0]
                failure_bundle = {**failure_bundle, "refinement_reason": observation}
            goal = (
                "This decision succeeded. Address refinement_reason by reproducing the successful "
                "decision from passive evidence. Do not invent a counterexample. "
            )
        elif _is_tx(failure_bundle):
            goal = (
                "Inspect the witnessed failure, ordered observations and available control results. "
                "Distinguish a deployment mismatch from an incomplete rule. Repair the decision "
                "using only inputs available at decision time. "
            )
        else:
            goal = (
                "Fix the witnessed failure. Inspect counterexample_summary for failed_actions, "
                "penalty and utility versus max_possible_utility. Diagnose a staging-vs-production "
                "bridge mismatch (such as a hidden contention penalty), a scope limit or a narrow "
                "rule that needs conservative generalization. For a witnessed failing decision, "
                "your revised solver_code MUST change that decision to improve utility with zero penalty. "
            )
        if "prior_solved_cases" in failure_bundle:
            goal += (
                "When prior_solved_cases is present, use those committed public examples and their successful "
                "chosen_actions to synthesize a general passive representation and solver consistent with all of them. "
            )
        return self._request(
            "Propose a general revision that preserves all previously verified cases. "
            "Inspect public, prior_failed_revisions and refinement_reason when present. "
            f"{goal}"
            "When generalizing the rule, update both predicate_code and solver_code so consistent "
            "full-coverage passive evidence sets complete=True and the solver handles arbitrary "
            "action_budget >= 2. Include limiting_guard to retain the old law on its verified "
            "special cases. Always return valid JSON matching the required schema with a revision "
            "string, limiting_guard, predicate_code, probe_code, solver_code and bridge_code.",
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
        prior = {frozenset(row["actions"]): row["utility"] for row in ctx.get("prior_observations", [])}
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
            # Resume in the original order, rebuilding the bounds from paid
            # observations without resetting or measuring those batches again.
            key = frozenset(batch)
            if key in prior:
                value = prior[key]
            else:
                if replica.remaining_budget < (0.07 if reset else 0.06):
                    return {"observations": observations, "resolved": False, "budget_exhausted": True}
                if reset and replica.reset().get("error") == "probe_call_trial_cap_reached":
                    return {"observations": observations, "resolved": False, "continue_probe": True}
                value = replica.step_batch(batch).payload["utility"]
                reset = True
                observations.append({"actions": batch, "utility": value})
            if capacity:
                for x in batch:
                    capacity[x] -= value
            best = max(best, value)
        return {"observations": observations, "resolved": best > -float("inf") or features.get("complete", False),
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


_TX_PREDICATE = '''def extract_features(public):
    log, context = public["raw_passive_log"], public["context"]
    balance, undos = 0, 0
    stack = [(event, 1) for event in log["edits"]]
    while stack:
        event, sign = stack.pop()
        if event["op"] == "edit":
            balance += sign * event["delta"]
        else:
            if event["op"] == "undo":
                sign = -sign
                undos += 1
            stack.extend((child, sign) for child in event["edits"])
    state = log["checkpoint"]
    if state is not None:
        state = (state + balance) % context["modulus"]
    rebind = bool(context.get("macros"))
    return {"checkpoint_state": state, "n_undo": undos, "d": (-1) ** undos,
            "requires_rebinding": rebind, "complete": state is not None and not rebind}
'''


_TX_PROBE = '''def run_probe(replica, context):
    public = context["public"]
    api = public["context"]
    commit = api["commit_op"]
    writes = [a for a in public["available_actions"] if a != commit]
    # Rebind roles from local macro recipes. Never split a macro around a rival.
    left = list(next(iter(api.get("macros", {}).values()), writes[:1]))
    right = [a for a in writes if a not in left]
    rivals = context.get("rivals")
    words = rivals or [left + right + [commit], right + left + [commit]]
    if not rivals and context["features"].get("complete"):
        return {"resolved": True, "observations": []}
    seen = {tuple(row["actions"]): row["utility"] for row in context.get("prior_observations", [])}
    observations = []
    budget = context.get("probe_budget", replica.remaining_budget)
    exhausted = False
    for word in words:
        if not rivals and seen and (len(writes) == 2 or max(seen.values()) > 0):
            break
        if tuple(word) in seen:
            continue
        reset = bool(replica.inspect_state()["selected_actions"])
        cost = len(word) * api["atom_cost"] + (api["reset_cost"] if reset else 0)
        if cost > min(budget, replica.remaining_budget) + 1e-12:
            exhausted = True
            break
        if reset and not replica.reset()["ok"]:
            break
        result = replica.step_batch(word)
        if not result.ok or not result.payload.get("committed"):
            break
        budget -= cost
        value = result.payload["utility"]
        seen[tuple(word)] = value
        observations.append({"actions": list(word), "utility": value})
    # Only the two-write kernel has a complementary order after one miss.
    winner = next((list(word) for word, value in seen.items() if value > 0), None)
    resolved = (all(tuple(word) in seen for word in rivals) if rivals else
                winner is not None or (len(writes) == 2 and bool(seen)))
    return {"observations": observations, "best_actions": winner, "resolved": resolved,
            "budget_exhausted": exhausted}
'''


_TX_SOLVER = '''def solve(public, features, probe_results):
    api = public["context"]
    commit = api["commit_op"]
    writes = [a for a in public["available_actions"] if a != commit]
    measured = probe_results.get("observations", [])
    state = features.get("checkpoint_state")
    if measured:
        best = max(measured, key=lambda row: row["utility"])
        writes = list(best["actions"][:-1])
        if len(writes) == 2 and not best["utility"]:
            writes.reverse()
    elif state is not None:
        # Without a paid control, a passive arm can only hypothesize a direction.
        control = probe_results.get("control") or {}
        order = control.get("control_word", [])
        if order:
            shared = [a for a in order if a in writes]
            writes = shared + [a for a in writes if a not in shared]
        modulus = api["modulus"]
        direction = 1
        same = direction * state % modulus == control.get("control_initial_state", modulus - 1)
        if same != bool(control.get("replica_commit", 1)):
            writes.reverse()
    if probe_results.get("bridge_consistent") is False:
        writes.reverse()
    return writes + [commit]
'''


_TX_BRIDGE = '''def check_bridge(replica, payload):
    left, right = payload.get("replica_commit"), payload.get("production_commit")
    return left in (0, 1) and left == right
'''


_TX_TRANSFER_PREDICATE = '''def extract_features(public):
    # A source calibration cannot authorize passive decisions in new coordinates.
    return {"complete": False, "requires_rebinding": True}
'''


def _tx_programs(*, revise: bool = False) -> dict:
    solver = _TX_SOLVER.replace("direction = 1", 'direction = features["d"]') if revise else _TX_SOLVER
    return {
        "predicate_code": _TX_PREDICATE, "probe_code": _TX_PROBE,
        "solver_code": solver, "bridge_code": _TX_BRIDGE,
    }


class ScriptedProposer(LLMProposer):
    """Offline programs parameterized by the public arena contract at run time.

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
        if _is_tx(context_bundle):
            return {
                **_tx_programs(),
                "hypotheses": ["A visible checkpoint and a control can predict the winning order."],
                "inquiries": ["Compare complete orders from the same snapshot and check the control."],
            }
        return {
            **self._programs(),
            "predicate_code": _PREDICATE if context_bundle.get("mode") == "flat_strong" else _PASSIVE_PREDICATE,
            "hypotheses": ["Unmet prerequisites act jointly unless a lower threshold is observed."],
            "inquiries": ["Probe co-occurring actions on reset copies and compare a production sentinel."],
        }

    def invent_probe_and_predicate(self, aliasing_bundle: dict) -> dict:
        if _is_tx(aliasing_bundle):
            return _tx_programs()
        return self._programs()

    def propose_horizontal_revision(self, failure_bundle: dict) -> dict:
        if _is_tx(failure_bundle):
            return {
                **_tx_programs(revise=True),
                "limiting_guard": [{"field_name": "d", "op": "==", "value": 1}],
                "revision": "Apply undo parity to the forward rule and retain it on even undo counts.",
            }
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
        if _is_tx(success_trace):
            return {
                "predicate_code": _TX_TRANSFER_PREDICATE,
                "probe_code": _TX_PROBE, "bridge_code": _TX_BRIDGE,
                "template": {
                    "strategy": "Rebind local blocks, exchange their order on reset copies and compare commits.",
                    "surface_independent": True,
                },
            }
        return {
            **self._programs(revise=True),
            "template": {
                "trigger": "Marginal unlock counts fail to predict joint gains.",
                "verified_pair_count": success_trace.get("observations", {}).get("verified_pair_count", False),
                "steps": ["recover co-occurrences", "test joint batches", "validate replica utility"],
            },
        }
