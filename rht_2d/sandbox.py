"""Receipt-backed execution of proposed predicates, solvers and replica experiments.

Pure calls use a fresh interpreter with a hard deadline and a JSON-only channel.
Live calls keep the replica in process, expose only its public protocol and bound
Python execution. This mode assumes trusted replica methods and cannot impose
OS-level memory or CPU isolation on native operations.
"""

from __future__ import annotations

import ast
import builtins
import collections
import copy
import functools
import heapq
import inspect
import itertools
import json
import math
import signal
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from uuid import uuid4

from .contracts import ExecutionReceipt, ProbeResult, ReplicaSandbox, canonical_sha256


class ReceiptLedger:
    """Append-only store. Even frozen receipts can contain mutable output trees."""

    def __init__(self) -> None:
        self._by_id: dict[str, ExecutionReceipt] = {}
        self._by_sha: dict[str, str] = {}
        self._positions: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._by_id)

    @staticmethod
    def _check(receipt: ExecutionReceipt) -> None:
        if not receipt.receipt_id or replace(receipt, sha256="").sha256 != receipt.sha256:
            raise ValueError("Invalid receipt ID or content digest")

    def append(self, receipt: ExecutionReceipt) -> None:
        snapshot = copy.deepcopy(receipt)
        self._check(snapshot)
        for key in (snapshot.receipt_id, snapshot.sha256):
            if key in self._by_id or key in self._by_sha:
                raise ValueError("Receipt ID or digest already in ledger")
        self._by_id[snapshot.receipt_id] = snapshot
        self._by_sha[snapshot.sha256] = snapshot.receipt_id
        self._positions[snapshot.receipt_id] = len(self)

    def position(self, receipt_id: str) -> int | None:
        """One-based append order, comparable to a frozen ledger length."""
        return self._positions.get(receipt_id)

    def get(self, key: str) -> ExecutionReceipt | None:
        receipt_id = self._by_sha.get(key, key)
        receipt = self._by_id.get(receipt_id)
        if receipt is None:
            return None
        self._check(receipt)
        if (key not in (receipt.receipt_id, receipt.sha256) or receipt.receipt_id != receipt_id
                or self._by_sha.get(receipt.sha256) != receipt_id):
            raise ValueError("Inconsistent receipt index")
        return copy.deepcopy(receipt)

    def verify(self, key: str) -> bool:
        try:
            return self.get(key) is not None
        except ValueError:
            return False


_KINDS = {"extract_features": "predicate", "solve": "solve",
          "run_probe": "probe", "check_bridge": "bridge_check"}
_INTERACTIVE = {"run_probe", "check_bridge"}
_UNSET = object()
_FILENAME = "<rht-2d>"

# Expose selected exports. Real module objects also contain other modules,
# implementation helpers and shared mutable state.
_EXPORTS = {
    math: [key for key in vars(math) if not key.startswith("_")],
    itertools: [key for key in vars(itertools) if not key.startswith("_")],
    collections: ("Counter", "OrderedDict", "defaultdict", "deque", "ChainMap", "namedtuple"),
    statistics: statistics.__all__,
    functools: ("cache", "lru_cache", "partial", "reduce", "cmp_to_key"),
    copy: ("copy", "deepcopy"),
    heapq: heapq.__all__,
}
_MODULES = {module.__name__: {name: getattr(module, name) for name in names}
            for module, names in _EXPORTS.items()}
_BUILTINS = {
    name: getattr(builtins, name) for name in (
        "abs all any bin bool chr dict divmod enumerate filter float frozenset hex int "
        "isinstance iter len list map max min next oct ord pow range reversed round set "
        "slice sorted str sum tuple zip Exception ArithmeticError IndexError KeyError "
        "LookupError RuntimeError StopIteration TypeError ValueError ZeroDivisionError"
    ).split()
}
_FORBIDDEN = {"open", "eval", "exec", "compile", "getattr", "setattr", "delattr", "hasattr",
              "globals", "locals", "vars", "dir", "input", "breakpoint"}


def _metered(iterator, charge):
    # A native consumer such as sum(count()) can run without another Python
    # opcode or signal check. Put a budget check on each producer step.
    def generate(*args, **kwargs):
        for item in iterator(*args, **kwargs):
            charge()
            yield item

    return generate


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0, *, charge=None):
    if level or name not in _MODULES:
        raise ImportError(name)
    module = SimpleNamespace(**_MODULES[name])
    if name == "itertools" and charge:
        for op in ("count", "cycle", "repeat", "product", "permutations", "combinations",
                   "combinations_with_replacement"):
            setattr(module, op, _metered(getattr(module, op), charge))
    return module


def _validated_tree(code: str) -> ast.Module:
    if len(code) > 65_536:
        raise ValueError("Source too long")
    tree = ast.parse(code, filename=_FILENAME)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _MODULES:
                    raise ValueError(f"Disallowed import: {alias.name[:128]}")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if node.level or alias.name not in _MODULES.get(node.module, {}):
                    source = "." * node.level + (node.module or "")
                    raise ValueError(f"Disallowed import: from {source[:128]} import {alias.name[:128]}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _FORBIDDEN:
                raise ValueError(f"Disallowed name: {node.id[:128]}")
        elif isinstance(node, ast.Attribute):
            # Format strings and frame/traceback APIs permit indirect traversal.
            if (not isinstance(node.ctx, ast.Load) or node.attr in {"format", "format_map"}
                    or node.attr.startswith(("_", "gi_", "cr_", "ag_", "tb_", "f_"))):
                raise ValueError(f"Disallowed attribute: {node.attr[:128]}")
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.With, ast.MatchClass)):
            raise ValueError(f"Unsupported syntax: {type(node).__name__}")
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            raise ValueError("Unqualified exception handler")
        elif isinstance(node, ast.Try) and node.finalbody:
            raise ValueError("Cleanup blocks may mask a timeout")
    return tree


class _SchemaError(ValueError):
    pass


class _Deadline(BaseException):
    """Separate from exceptions authored code can handle."""


def _error_message(exc: Exception) -> str:
    """Keep repair feedback bounded and omit tracebacks and host process details."""
    name = type(exc).__name__
    if isinstance(exc, (OSError, subprocess.SubprocessError)):
        return name
    try:
        message = str(exc)[:512]
    except Exception:
        return name
    clean = "".join(c if c.isprintable() else " " for c in message)
    return f"{name}: {clean}"[:512] if clean else name


@contextmanager
def _live_budget(timeout_s: float, max_operations: int):
    deadline = time.monotonic() + timeout_s

    def charge():
        nonlocal max_operations
        max_operations -= 1
        if max_operations < 0 or time.monotonic() >= deadline:
            raise _Deadline

    def bounded_range(*args):
        sequence = range(*args)
        if len(sequence) > max_operations:
            raise _Deadline
        return sequence

    def trace(frame, event, arg):
        if frame.f_code.co_filename != _FILENAME:
            return None
        if event == "call":
            frame.f_trace_opcodes = True  # Includes single-line busy loops on Python 3.10.
        if event == "opcode":
            charge()
        return trace

    def expire(signum, frame):
        raise _Deadline

    old_trace = sys.gettrace()
    use_timer = (threading.current_thread() is threading.main_thread()
                 and hasattr(signal, "setitimer") and not any(signal.getitimer(signal.ITIMER_REAL)))
    if use_timer:
        old_handler = signal.signal(signal.SIGALRM, expire)
    try:
        if use_timer:
            signal.setitimer(signal.ITIMER_REAL, timeout_s)
        sys.settrace(trace)
        yield {
            "__import__": functools.partial(_safe_import, charge=charge),
            "iter": _metered(iter, charge),
            "range": bounded_range,
        }
        if time.monotonic() >= deadline:
            raise _Deadline
    finally:
        sys.settrace(old_trace)
        if use_timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)


def _json_data(value: Any) -> Any:
    """Detach data, reject non-finite numbers and enforce a bounded wire format."""
    def encode_probe(obj):
        if isinstance(obj, ProbeResult):
            return asdict(obj)
        raise TypeError("Unsupported wire type")

    try:
        data = json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True,
                          default=encode_probe).encode()
        if len(data) > 1_048_576:
            raise _SchemaError("Payload too large")
        return json.loads(data)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise _SchemaError("Expected JSON data") from exc


def probe_trial_limit(ordered: bool) -> int:
    """Maximum completed trials per invocation, independent of physical prices."""
    return 4 if ordered else 6


def _trace_context_reads(reads: set[str], field: str) -> type[dict]:
    """Observe actual probe accesses, including missing-key lookups in the sham."""
    def tracked(method):
        def read(self, *args, **kwargs):
            reads.add(field)
            return method(self, *args, **kwargs)
        return read

    class TracedMapping(dict):
        __slots__ = ()
        __getitem__ = tracked(dict.__getitem__)
        __contains__ = tracked(dict.__contains__)
        __iter__ = tracked(dict.__iter__)
        __len__ = tracked(dict.__len__)
        __eq__ = tracked(dict.__eq__)
        __ne__ = tracked(dict.__ne__)
        __or__ = tracked(dict.__or__)
        __ror__ = tracked(dict.__ror__)
        __repr__ = tracked(dict.__repr__)
        get = tracked(dict.get)
        items = tracked(dict.items)
        keys = tracked(dict.keys)
        values = tracked(dict.values)
        copy = tracked(dict.copy)
        pop = tracked(dict.pop)
        popitem = tracked(dict.popitem)
        setdefault = tracked(dict.setdefault)

    return TracedMapping


class _ReplicaView:
    """Forward metered calls to the same replica. Never expose its internal state."""

    _CAP_ERROR = "probe_call_trial_cap_reached"

    def __init__(self, replica: ReplicaSandbox, *, limit_trials: bool = True):
        self._replica = replica
        self._error = ""
        self._limit_trials = limit_trials
        self._trials_left = probe_trial_limit(ordered=False)

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    @property
    def spent_cost(self) -> float:
        return self._replica.spent_cost

    @property
    def remaining_budget(self) -> float:
        return self._replica.remaining_budget

    def reset(self):
        if not self._trials_left:
            return {"ok": False, "cost": 0.0, "error": self._CAP_ERROR}
        return self._call(self._replica.reset)

    def inspect_state(self):
        return self._call(self._replica.inspect_state)

    def _call(self, method, *args):
        try:
            result = method(*args)
            if isinstance(result, ProbeResult):
                if not result.ok:
                    self._error = _error_message(RuntimeError(result.error or "Replica call failed"))
                return replace(result, payload=_json_data(result.payload))
            return _json_data(result)
        except Exception as exc:
            # Even if authored code handles a failed measurement, it cannot
            # promote it to evidence against a bridge.
            self._error = _error_message(exc)
            raise

    def step_batch(self, actions):
        # A refused trial is a normal stop signal with zero physical cost.
        if not self._trials_left:
            return ProbeResult(False, 0.0, {}, self._CAP_ERROR)
        if not isinstance(actions, (list, tuple)) or not all(isinstance(a, str) for a in actions):
            self._error = "Expected a sequence of actions"
            raise _SchemaError(self._error)
        result = self._call(self._replica.step_batch, list(actions))
        if self._limit_trials and result.ok:
            # Ordered replicas buffer prefixes. Only a commit completes a trial.
            if "committed" in result.payload:
                self._trials_left = min(self._trials_left, probe_trial_limit(ordered=True))
            if result.payload.get("committed", True):
                self._trials_left -= 1
        return result

    def read_channel(self, channel_id):
        if not isinstance(channel_id, str):
            self._error = "Expected a channel ID"
            raise _SchemaError(self._error)
        return self._call(self._replica.read_channel, channel_id)


def _invoke(code: str, name: str, args: tuple, **limits) -> Any:
    allowed = {**_BUILTINS, "__import__": _safe_import, **limits}
    env = {"__builtins__": allowed}
    exec(compile(_validated_tree(code), _FILENAME, "exec"), env)
    function = env.get(name)
    if not inspect.isfunction(function):
        raise _SchemaError("Missing entry point")
    try:
        inspect.signature(function).bind(*args)
    except TypeError as exc:
        raise _SchemaError("Invalid signature") from exc
    result = function(*args)
    if name == "solve":
        if not isinstance(result, (list, tuple)) or not all(isinstance(a, str) for a in result):
            raise _SchemaError("Expected a sequence of actions")
    elif name == "check_bridge":
        if not isinstance(result, bool):
            raise _SchemaError("Expected a boolean")
    elif name == "run_probe" and isinstance(result, ProbeResult):
        return replace(result, payload=_json_data(result.payload))
    elif not isinstance(result, dict):
        raise _SchemaError("Expected a dictionary")
    return _json_data(result)


def _worker() -> None:
    """Run only in the disposable child interpreter."""
    try:
        import resource
        limit = 256 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, OSError, ValueError):
        pass  # Resource limits are platform dependent.
    code, name, args = json.load(sys.stdin)
    try:
        reply = ("none", _invoke(code, name, args), "")
    except Exception as exc:
        error = "schema_error" if isinstance(exc, _SchemaError) else "execution_error"
        reply = (error, None, _error_message(exc))
    json.dump(reply, sys.stdout)


def _pure_call(code: str, name: str, args: tuple, timeout_s: float):
    # Avoid inheriting the parent's interpreter state or unpickling child data.
    program = ("import sys; sys.path.insert(0, sys.argv[1]); "
               "from rht_2d.sandbox import _worker; _worker()")
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", program, str(Path(__file__).resolve().parents[1])],
        input=json.dumps([code, name, args]).encode(), stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, timeout=timeout_s, check=True,
    )
    return json.loads(child.stdout)


class SafeCodeSandbox:
    """Execute one entry point and append a receipt for every outcome."""

    def __init__(self, ledger: ReceiptLedger | None = None, timeout_s: float = 2.0,
                 max_operations: int = 100_000):
        if (not math.isfinite(timeout_s) or timeout_s <= 0
                or not isinstance(max_operations, int) or max_operations <= 0):
            raise ValueError("Execution budgets must be positive")
        self.ledger = ledger if ledger is not None else ReceiptLedger()
        self.timeout_s = timeout_s
        self.max_operations = max_operations
        self.last_error: str = ""

    @staticmethod
    def validate(code: str, *, entrypoint: str | None = None) -> None:
        tree = _validated_tree(code)
        if entrypoint and not any(isinstance(node, ast.FunctionDef) and node.name == entrypoint
                                  for node in tree.body):
            raise _SchemaError(f"Missing entry point: top-level def {entrypoint}")

    def preflight_probe(self, code: str, context: dict, *, episode_id: str,
                        scope_digest: str = "") -> ExecutionReceipt | None:
        """Receipt a rejected probe without executing any source or accessing a replica."""
        try:
            self.validate(code, entrypoint="run_probe")
        except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
            error = "schema_error" if isinstance(exc, _SchemaError) else "execution_error"
            return self._record(code, "run_probe", episode_id, canonical_sha256([context]),
                                None, 0.0, error, _error_message(exc), scope_digest=scope_digest)
        return None

    def execute(self, code: str, function_name: str, *args: Any,
                episode_id: str = "", expected: Any = _UNSET, subject_id: str = "",
                scope_digest: str = "", validate_actions: bool | Callable[[dict, list], str | None] = False,
                normalize_output: Callable[[dict], dict] | None = None,
                context_reads: set[str] | None = None) -> tuple[ExecutionReceipt, Any]:
        """Pass positional arguments matching the entry point, replica first for live calls.

        A failed bridge prediction or a discrepancy with an external expected
        value counts as a scientific mismatch only after a valid execution.
        The host may require legal solver actions or normalize a probe payload
        before the receipt enters the append-only ledger.
        """
        result = None
        cost = 0.0
        error = "none"
        detail = ""
        input_digest = ""
        try:
            live = function_name in _INTERACTIVE
            inputs = _json_data(args[1:] if live else args)
            input_digest = canonical_sha256(inputs)
            if function_name not in _KINDS or not all(isinstance(v, dict) for v in inputs):
                raise _SchemaError("Invalid call")
            if live:
                if len(args) != 2:
                    raise _SchemaError("Expected replica and context")
                # Trace this dispatch only, on the detached wire value.
                if function_name == "run_probe" and context_reads is not None:
                    for field in ("template", "calibration"):
                        if isinstance(inputs[0].get(field), dict):
                            inputs[0][field] = _trace_context_reads(context_reads, field)(inputs[0][field])
                view = _ReplicaView(args[0], limit_trials=function_name == "run_probe")
                before = view.spent_cost
                try:
                    with _live_budget(self.timeout_s, self.max_operations) as limits:
                        result = _invoke(code, function_name, (view, *inputs), **limits)
                finally:
                    cost = view.spent_cost - before
                if view._error:
                    error, result, detail = "execution_error", None, view._error
                elif function_name == "run_probe" and normalize_output is not None:
                    payload = result.payload if isinstance(result, ProbeResult) else result
                    payload = _json_data(normalize_output(payload))
                    if not isinstance(payload, dict):
                        raise _SchemaError("Expected a dictionary")
                    result = replace(result, payload=payload) if isinstance(result, ProbeResult) else payload
            else:
                if len(inputs) != (3 if function_name == "solve" else 1):
                    raise _SchemaError("Wrong argument count")
                error, result, detail = _pure_call(code, function_name, inputs, self.timeout_s)
                if function_name == "solve" and validate_actions and error == "none":
                    public = inputs[0]
                    if callable(validate_actions):
                        reason = validate_actions(public, result)
                        if reason:
                            error, detail = "schema_error", reason
                    elif (len(result) != public.get("action_budget") or len(set(result)) != len(result)
                          or not set(result).issubset(public.get("available_actions", ()))):
                        error, detail = "schema_error", "Solver did not produce a legal action"
            if error == "none":
                if function_name == "check_bridge" and result is False:
                    error = "scientific_mismatch"
                elif expected is not _UNSET and _json_data(result) != _json_data(expected):
                    error = "scientific_mismatch"
        except (_Deadline, subprocess.TimeoutExpired):
            error, result = "timeout", None
        except Exception as exc:
            error = "schema_error" if isinstance(exc, _SchemaError) else "execution_error"
            result, detail = None, _error_message(exc)

        receipt = self._record(code, function_name, episode_id, input_digest, result, cost, error, detail,
                               subject_id=subject_id, scope_digest=scope_digest)
        return receipt, result

    def _record(self, code: str, function_name: str, episode_id: str, input_digest: str,
                result: Any, cost: float, error: str, detail: str, *,
                subject_id: str = "", scope_digest: str = "") -> ExecutionReceipt:
        receipt = ExecutionReceipt(
            receipt_id=uuid4().hex, kind=_KINDS.get(function_name, function_name),
            episode_id=episode_id, input_digest=input_digest, code_digest=canonical_sha256(code),
            passed=error == "none", utility=0.0, cost=cost, error_kind=error,
            error_detail="" if error == "none" else detail or error,
            subject_id=subject_id, scope_digest=scope_digest,
            output=asdict(result) if isinstance(result, ProbeResult) else copy.deepcopy(result),
        )
        self.ledger.append(receipt)
        self.last_error = receipt.error_detail
        return receipt
