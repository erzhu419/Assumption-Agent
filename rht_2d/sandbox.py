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
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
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
_SUPPRESS_TEMPLATE_RECEIPT = ContextVar("suppress_template_receipt", default=False)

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
        "isinstance iter len list map max min next oct ord pow range repr reversed round set "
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
    token = _SUPPRESS_TEMPLATE_RECEIPT.set(True)
    try:
        message = str(exc)[:512]
    except Exception:
        return name
    finally:
        _SUPPRESS_TEMPLATE_RECEIPT.reset(token)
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


def _json_data(value: Any, *, authored_return: bool = False) -> Any:
    """Detach data, reject non-finite numbers and enforce a bounded wire format."""
    def encode_probe(obj):
        if isinstance(obj, _TemplateContainer):
            if authored_return:
                obj._record("export", hit=bool(obj._payload))
            return obj._payload
        if isinstance(obj, _TemplateSingleton):
            return obj.value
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


# Scalar copies carry their origin across a calibration refresh. Equality of
# JSON values alone cannot distinguish a copy from an independent channel read.
class _TemplateString(str):
    pass


class _TemplateInt(int):
    pass


class _TemplateFloat(float):
    pass


class _TemplateSingleton:
    """A Boolean or null copied directly into the outgoing JSON tree."""

    def __init__(self, value):
        self.value = value


_SCALARS = {str: _TemplateString, int: _TemplateInt, float: _TemplateFloat}
_COPIES = (*_SCALARS.values(), _TemplateSingleton)
_MAX_TEMPLATE_EVENTS = 64


def _trace_key(key):
    """Keep even adversarial lookup labels small on the JSON wire."""
    if isinstance(key, str) and (len(key) > 30 or len(json.dumps(key)) > 32):
        return "sha256:" + canonical_sha256(key)
    if isinstance(key, int) and key.bit_length() > 96:
        return "sha256:" + canonical_sha256(hex(key))
    return key


@dataclass
class TemplateAccessReceipt:
    """Count the entire dispatch, retaining only a small sample for inspection."""

    total_events: int = 0
    hit_count: int = 0
    miss_count: int = 0
    shape_count: int = 0
    operations: dict[str, int] = field(default_factory=dict)
    keys_hit: list = field(default_factory=list)
    keys_missed: list = field(default_factory=list)
    truncated: bool = False
    events: list[dict] = field(default_factory=list)

    def append(self, event):
        self.total_events += 1
        op, key, hit = event["operation"], event["key"], event["hit"]
        self.operations[op] = self.operations.get(op, 0) + 1
        self.hit_count += hit is True
        self.miss_count += hit is False
        self.shape_count += hit is None
        if key is not None:
            event["key"] = _trace_key(key)
            self.truncated |= event["key"] != key
            key = event["key"]
            keys = self.keys_hit if hit else self.keys_missed
            if key not in keys:
                if len(keys) < 64:
                    keys.append(key)
                else:
                    self.truncated = True
        if len(self.events) < _MAX_TEMPLATE_EVENTS:
            path = event["path"]
            event["path"] = tuple(map(_trace_key, path[:8]))
            self.truncated |= event["path"] != path
            self.events.append(event)
        else:
            self.truncated = True

    def serialize(self, package_digest, rid):
        # Preserve the legacy direct-read trace. Exports occur separately at
        # the wire boundary and contribute to the same aggregate statistics.
        summary = vars(self).copy()
        reads, exports = [], []
        events = summary.pop("events")
        # Budget the complete samples including the package and receipt IDs.
        # json.dumps defaults to ASCII, so character and byte counts coincide.
        remaining = 7000 - len(json.dumps(summary))
        for event in events:
            sample = dict(event, package_digest=package_digest, execution_receipt=rid)
            remaining -= len(json.dumps(sample)) + 2
            if remaining < 0:
                summary["truncated"] = True
                break
            dest = exports if event["operation"] == "export" else reads
            dest.append(sample)
        summary["export_events"] = exports
        return tuple(reads), summary


class _TemplateContainer:
    """The model sees read-only children. The host serializes the raw payload."""

    def __init__(self, payload, events=None, path=(), *, exporting=False):
        self._payload = payload
        self._events = TemplateAccessReceipt() if events is None else events
        self._path = path
        self._exporting = exporting

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def _record(self, operation, key=None, hit=None):
        if _SUPPRESS_TEMPLATE_RECEIPT.get():
            return
        if isinstance(self._events, list) and len(self._events) >= _MAX_TEMPLATE_EVENTS:
            return
        kind = "shape_access" if hit is None else "value_hit" if hit else "value_miss"
        self._events.append(dict(operation=operation, key=key, path=self._path,
                                 hit=hit, kind=kind))

    def _content_read(self, operation):
        if isinstance(self._events, list):
            # Preserve the legacy shape notification for bare host observers.
            self._record(operation)
        self._record(operation, hit=bool(self._payload))

    def _child(self, key, value):
        if isinstance(value, Mapping):
            return TemplateView(value, self._events, (*self._path, key))
        if isinstance(value, (list, tuple)):
            return TemplateSequence(value, self._events, (*self._path, key))
        if self._exporting and (value is None or isinstance(value, bool)):
            return _TemplateSingleton(value)
        tag = _SCALARS.get(type(value))
        return tag(value) if tag else value

    def __len__(self):
        self._record("len")
        return len(self._payload)

    def __repr__(self):
        if _SUPPRESS_TEMPLATE_RECEIPT.get():
            return f"<{type(self).__name__}>"
        self._content_read("repr")
        return repr(self._payload)

    def __eq__(self, other):
        self._content_read("eq")
        if isinstance(other, _TemplateContainer):
            if other is not self:
                other._content_read("eq")
            other = other._payload
        return self._payload == other


class TemplateView(_TemplateContainer, Mapping):
    """Read-only Mapping with distinct missing, present and shape events."""

    def _lookup(self, operation, key, default=_UNSET):
        hit = key in self._payload
        # Arbitrary hashable lookup arguments need not be JSON serializable.
        label = key if isinstance(key, (str, int)) else type(key).__name__
        self._record(operation, label, hit)
        if operation == "contains":
            return hit
        if hit:
            return self._child(label, self._payload[key])
        if default is _UNSET:
            raise KeyError(key)
        return default

    def __getitem__(self, key):
        return self._lookup("getitem", key)

    def __contains__(self, key):
        return self._lookup("contains", key)

    def get(self, key, default=None):
        return self._lookup("get", key, default)

    def __iter__(self):
        self._record("iter")
        return iter(self._payload)

    def keys(self):
        self._record("keys")
        return super().keys()

    def items(self):
        self._record("items")
        return super().items()

    def values(self):
        self._record("values")
        return super().values()


class TemplateSequence(_TemplateContainer, Sequence):
    """Sequence slices and nested objects retain the same execution trace."""

    def __getitem__(self, index):
        key = index if isinstance(index, int) else str(index)
        try:
            value = self._payload[index]
        except IndexError:
            self._record("getitem", key, False)
            raise
        self._record("getitem", key, True)
        return self._child(key, value)

    def __iter__(self):
        self._record("iter")
        return (self[index] for index in range(len(self._payload)))

    def __contains__(self, value):
        hit = value in self._payload
        key = value if isinstance(value, (str, int)) else type(value).__name__
        self._record("contains", key, hit)
        return hit


class TemplateCalibration(dict):
    """Host-only copy paths. Decoder checks always see ordinary JSON scalars."""

    paths: tuple[tuple, ...] = ()

    def _locations(self, data):
        for path in self.paths:
            parent = data
            try:
                for key in path[:-1]:
                    parent = parent[key]
                value = parent[path[-1]]
            except (KeyError, IndexError, TypeError):
                # Host normalization can remove unsupported claims.
                continue
            yield parent, path[-1], value

    def tag_inputs(self, wire):
        for parent, key, value in self._locations(wire):
            parent[key] = _mark_tree(value)

    def mask(self):
        for parent, key, _ in self._locations(self):
            if isinstance(parent, list):
                parent[key] = None
            else:
                parent.pop(key, None)
        self.paths = ()


def _mark_tree(value):
    if isinstance(value, dict):
        return {k: _mark_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_mark_tree(v) for v in value]
    tag = _SCALARS.get(type(value))
    return tag(value) if tag else value


def _copied_paths(value, path=()):
    if isinstance(value, (_TemplateContainer, *_COPIES)):
        yield path
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _copied_paths(item, (*path, str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _copied_paths(item, (*path, index))


def _probe_data(raw, *, authored_return=False):
    """Preserve direct copies in authored calibration, without inferring causality from a read."""
    wire = _json_data(raw, authored_return=authored_return)
    if not isinstance(wire, dict):
        return wire
    payload = wire
    if "ok" in wire and isinstance(wire.get("payload"), dict):
        payload = wire["payload"]
        if not isinstance(raw, TemplateView):
            raw = raw["payload"]
    params = payload.get("calibration")
    if not isinstance(params, dict) or not params:
        return wire
    original = raw if isinstance(raw, TemplateView) else raw["calibration"]
    if isinstance(original, TemplateCalibration):
        paths = original.paths
    elif isinstance(original, TemplateView):
        paths = tuple((key,) for key in params)
    else:
        paths = tuple(_copied_paths(original))
    # Host status and certification fields are normalized independently.
    paths = tuple(p for p in paths if p[0] not in {"ready", "status", "host_certified"} and p[0] in params)
    if paths:
        payload["calibration"] = TemplateCalibration(params)
        payload["calibration"].paths = paths
    return wire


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


def _export_source(obj):
    if isinstance(obj, _TemplateContainer):
        return type(obj)(obj._payload, obj._events, obj._path, exporting=True)
    return obj


def _has_singleton(value):
    if isinstance(value, dict):
        return any(_has_singleton(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_singleton(item) for item in value)
    return value is None or isinstance(value, bool)


def _mark_return_copies(tree):
    """Track singleton copies only at the wire boundary, preserving 'is True' in authored logic."""
    def visit(expr):
        if isinstance(expr, ast.Dict):
            for item in expr.values:
                visit(item)
        elif isinstance(expr, (ast.List, ast.Tuple)):
            for item in expr.elts:
                visit(item)
        elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "dict":
            for keyword in expr.keywords:
                visit(keyword.value)
        elif isinstance(expr, ast.Subscript) or (
                isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "get"):
            lookup = expr if isinstance(expr, ast.Subscript) else expr.func
            lookup.value = ast.Call(ast.Name("__export_source", ast.Load()), [lookup.value], [])

    def returns(node):
        if isinstance(node, ast.Return):
            visit(node.value)
        elif not isinstance(node, ast.FunctionDef):
            for child in ast.iter_child_nodes(node):
                returns(child)

    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == "run_probe":
            for statement in fn.body:
                returns(statement)
    ast.fix_missing_locations(tree)


def _invoke(code: str, name: str, args: tuple, **limits) -> Any:
    allowed = {**_BUILTINS, "__import__": _safe_import, **limits}
    env = {"__builtins__": allowed}
    tree = _validated_tree(code)
    template = args[1].get("template") if name == "run_probe" else None
    if isinstance(template, TemplateView) and _has_singleton(template._payload):
        _mark_return_copies(tree)
        env["__export_source"] = _export_source
    exec(compile(tree, _FILENAME, "exec"), env)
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
        return replace(result, payload=_json_data(result.payload, authored_return=True))
    elif not isinstance(result, (dict, TemplateView, TemplateSequence)):
        raise _SchemaError("Expected a dictionary")
    if name == "run_probe":
        return _probe_data(result, authored_return=True)
    return _json_data(result, authored_return=True)


def _worker() -> None:
    """Run only in the disposable child interpreter."""
    try:
        import resource
        limit = 256 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, OSError, ValueError):
        pass  # Resource limits are platform dependent.
    code, name, args = json.load(sys.stdin)
    events = TemplateAccessReceipt()
    try:
        if name == "extract_features" and isinstance(args[0].get("template"), dict):
            args[0]["template"] = TemplateView(args[0]["template"], events)
        reply = ("none", _invoke(code, name, args), "", vars(events))
    except Exception as exc:
        error = "schema_error" if isinstance(exc, _SchemaError) else "execution_error"
        reply = (error, None, _error_message(exc), vars(events))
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
            return self._record(code, "run_probe", episode_id, canonical_sha256(_json_data([context])),
                                None, 0.0, error, _error_message(exc), scope_digest=scope_digest)
        return None

    def execute(self, code: str, function_name: str, *args: Any,
                episode_id: str = "", expected: Any = _UNSET, subject_id: str = "",
                scope_digest: str = "", validate_actions: bool | Callable[[dict, list], str | None] = False,
                normalize_output: Callable[[dict], dict] | None = None,
                context_reads: set[str] | None = None, package_digest: str = "") -> tuple[ExecutionReceipt, Any]:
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
        events = TemplateAccessReceipt()
        try:
            live = function_name in _INTERACTIVE
            inputs = _json_data(args[1:] if live else args)
            input_digest = canonical_sha256(inputs)
            if function_name not in _KINDS or not all(isinstance(v, dict) for v in inputs):
                raise _SchemaError("Invalid call")
            if not package_digest and inputs and isinstance(inputs[0].get("template"), dict):
                package_digest = canonical_sha256((code, inputs[0]["template"]))
            if live:
                if len(args) != 2:
                    raise _SchemaError("Expected replica and context")
                # Trace this dispatch only, on the detached wire value.
                if function_name == "run_probe":
                    if isinstance(inputs[0].get("template"), dict):
                        inputs[0]["template"] = TemplateView(inputs[0]["template"], events)
                    calibration = args[1].get("calibration") if isinstance(args[1], dict) else None
                    if isinstance(calibration, TemplateCalibration):
                        calibration.tag_inputs(inputs[0]["calibration"])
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
                    if not isinstance(payload, dict):
                        raise _SchemaError("Expected a dictionary")
                    payload = _probe_data(normalize_output(payload))
                    if not isinstance(payload, dict):
                        raise _SchemaError("Expected a dictionary")
                    result = replace(result, payload=payload) if isinstance(result, ProbeResult) else payload
            else:
                if len(inputs) != (3 if function_name == "solve" else 1):
                    raise _SchemaError("Wrong argument count")
                error, result, detail, *trace = _pure_call(code, function_name, inputs, self.timeout_s)
                if trace:
                    events = TemplateAccessReceipt(**trace[0])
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

        if context_reads is not None and events.total_events:
            context_reads.add("template")
        receipt = self._record(code, function_name, episode_id, input_digest, result, cost, error, detail,
                               subject_id=subject_id, scope_digest=scope_digest, events=events,
                               package_digest=package_digest)
        return receipt, result

    def _record(self, code: str, function_name: str, episode_id: str, input_digest: str,
                result: Any, cost: float, error: str, detail: str, *,
                subject_id: str = "", scope_digest: str = "", events: TemplateAccessReceipt | None = None,
                package_digest="") -> ExecutionReceipt:
        rid = uuid4().hex
        accesses, summary = events.serialize(package_digest, rid) if events and events.total_events else ((), None)
        receipt = ExecutionReceipt(
            receipt_id=rid, kind=_KINDS.get(function_name, function_name),
            episode_id=episode_id, input_digest=input_digest, code_digest=canonical_sha256(code),
            passed=error == "none", utility=0.0, cost=cost, error_kind=error,
            error_detail="" if error == "none" else detail or error,
            subject_id=subject_id, scope_digest=scope_digest,
            template_accesses=accesses, template_access_summary=summary,
            output=asdict(result) if isinstance(result, ProbeResult) else copy.deepcopy(result),
        )
        self.ledger.append(receipt)
        self.last_error = receipt.error_detail
        return receipt
