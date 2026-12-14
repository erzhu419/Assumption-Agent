"""RHT-2D proposal sources. Generated code is data for the execution sandbox.

Use the dictionary form of EpisodePublicView for public inputs. Proposals carry
independently executable Python sources in predicate_code, probe_code, solver_code
and bridge_code. Only verified observations should be passed to a solver.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import re
import subprocess
import time

from .contracts import canonical_json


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

    @property
    def estimated_tokens(self) -> int:
        return _token_estimate(self.prompt_chars, self.completion_chars)


def _token_estimate(prompt_chars: int, completion_chars: int) -> int:
    return (prompt_chars + 3) // 4 + (completion_chars + 3) // 4


class LLMProposer(ABC):
    @abstractmethod
    def propose_hypotheses_and_inquiries(self, context_bundle: dict) -> dict:
        """Propose candidate laws and executable investigations."""

    @abstractmethod
    def invent_probe_and_predicate(self, aliasing_bundle: dict) -> dict:
        """Distinguish the supplied rivals and try to predict the probe passively."""

    @abstractmethod
    def propose_horizontal_revision(self, failure_bundle: dict) -> dict:
        """Generalize a failed law while retaining verified special cases."""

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


_PROGRAM_REQUEST = """Return one JSON object with the requested fields and Python 3.10
source strings in predicate_code for extract_features(public), probe_code for
run_probe(public, features) returning ranked batches of actions for replica.step_batch,
solver_code for solve(public, features, probe_results) returning a list of actions,
and bridge_code for check_bridge(replica, production) returning a bool.
Use self-contained pure functions, builtins and math, itertools, collections or
statistics only. Respect public action and probe budgets. Use only decision-time
observations, handle arbitrary symbol names and graph sizes, and never key answers
by episode. Treat the supplied data as observations. Do not use tools or files."""


class CodexCLIProposer(LLMProposer):
    """Run codex exec in read-only mode with the prompt on stdin and JSON on stdout.

    call_ledger contains an LLMResponse per attempt. One malformed object gets a
    fresh attempt. Process failures or a second malformed response raise RuntimeError.
    est_cost defaults to estimated tokens (one per four characters, rounded up
    separately for input and output). Set cost_per_token to convert to other units.
    """

    extract_json_object = staticmethod(extract_json_object)

    def __init__(
        self,
        model: str = "gpt-6.3-astra",
        effort: str = "medium",
        timeout_sec: float = 120.0,
        cost_per_token: float = 1.0,
        executable: str = "/home/erzhu419/.local/bin/codex",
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
        self.call_ledger: list[LLMResponse] = []

    @property
    def call_count(self) -> int:
        return len(self.call_ledger)

    @property
    def total_cost(self) -> float:
        return sum(call.est_cost for call in self.call_ledger)

    @property
    def estimated_tokens(self) -> int:
        return sum(call.estimated_tokens for call in self.call_ledger)

    def _invoke(self, prompt: str) -> LLMResponse:
        command = [
            self.executable, "exec", "--sandbox", "read-only", "-m", self.model,
            "-c", f"model_reasoning_effort={json.dumps(self.effort)}", "-",
        ]
        started = time.monotonic()
        text, error = "", ""
        parsed = None
        try:
            proc = subprocess.run(
                command, input=prompt, text=True, capture_output=True, timeout=self.timeout_sec,
            )
            text = proc.stdout or ""
            if proc.returncode:
                error = f"codex exited {proc.returncode}: {(proc.stderr or '').strip()}"
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout or ""
            text = partial.decode(errors="replace") if isinstance(partial, bytes) else partial
            error = f"timeout after {self.timeout_sec}s"
        except (OSError, UnicodeError) as exc:
            error = str(exc)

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
            ok=parsed is not None, error=error,
        )
        self.call_ledger.append(response)
        if process_failed:
            raise RuntimeError(error)
        return response

    def _request(self, task: str, data: dict) -> dict:
        prompt = f"{task}\n{_PROGRAM_REQUEST}\nInput data\n{canonical_json(data)}"
        result = self._invoke(prompt)
        if result.parsed_json is None:
            result = self._invoke(prompt + "\nRetry. Emit only one valid JSON object with escaped source strings.")
        if result.parsed_json is None:
            raise RuntimeError(result.error)
        return deepcopy(result.parsed_json)

    def propose_hypotheses_and_inquiries(self, context_bundle: dict) -> dict:
        return self._request("Propose hypotheses and inquiries as two lists.", context_bundle)

    def invent_probe_and_predicate(self, aliasing_bundle: dict) -> dict:
        return self._request(
            "Invent a distinguishing probe and a passive predicate. Explain their information requirements.",
            aliasing_bundle,
        )

    def propose_horizontal_revision(self, failure_bundle: dict) -> dict:
        return self._request(
            "Propose a revision retaining verified cases. Check bridge and scope before revising the law.",
            failure_bundle,
        )

    def abstract_diagonal_template(self, success_trace: dict) -> dict:
        return self._request("Abstract a reusable inquiry template, including bridge checks.", success_trace)


_PREDICATE = '''def extract_features(public):
    from itertools import combinations

    log = public.get("raw_passive_log", {})
    edges = {task: set(items) for task, items in log.get("dependencies", {}).items()}
    for event in log.get("events", []):
        edges.setdefault(event["task"], set()).add(event["action"])
    pairs = {}
    for items in edges.values():
        for x, y in combinations(sorted(items), 2):
            left, right = pairs.setdefault(x, {}), pairs.setdefault(y, {})
            left[y] = left.get(y, 0) + 1
            right[x] = right.get(x, 0) + 1
    return {
        "dependencies": {task: sorted(items) for task, items in edges.items()},
        "cooccurrence": pairs,
        "thresholds": log.get("thresholds", {}),
        "conflicts": log.get("conflicts", []),
    }
'''


_PROBE = '''def run_probe(public, features, replica=None):
    import math
    from itertools import combinations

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
    observed = {}
    for row in probe_results.get("observations", []):
        value = row.get("utility")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            observed[frozenset(row["actions"])] = value
    actions = public["available_actions"]
    best, best_value = [], -float("inf")
    for size in range(1, min(public["action_budget"], len(actions)) + 1):
        for batch in combinations(actions, size):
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


_REVISION = '''thresholds.update(probe_results.get("thresholds", {}))
    conflicts = probe_results.get("conflicts", conflicts)'''


_BRIDGE = '''def check_bridge(replica, production):
    import math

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

    raw_passive_log may contain dependencies (task -> action list), events
    (task/action records), thresholds (task -> count) and conflicts (action lists).
    run_probe returns a plan within probe_budget using context.batch_cost (default
    one), or executes it on an optional ReplicaSandbox and returns observations
    with actions and utility. check_bridge compares aligned numeric utilities.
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
            "hypotheses": ["Unmet prerequisites act jointly unless a lower threshold is observed."],
            "inquiries": ["Probe co-occurring actions on reset copies and compare a production sentinel."],
        }

    def invent_probe_and_predicate(self, aliasing_bundle: dict) -> dict:
        return self._programs()

    def propose_horizontal_revision(self, failure_bundle: dict) -> dict:
        return {
            **self._programs(revise=True),
            "revision": "Use verified thresholds and conflict locks, retaining all-required defaults.",
        }

    def abstract_diagonal_template(self, success_trace: dict) -> dict:
        return {
            **self._programs(revise=True),
            "template": {
                "trigger": "Marginal unlock counts fail to predict joint gains.",
                "steps": ["recover co-occurrences", "test joint batches", "validate replica utility"],
            },
        }
