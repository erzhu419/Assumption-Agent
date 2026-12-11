"""Deterministic safe Python execution sandbox with AST guards, timeout ticks, and dynamic edge tracing."""

from __future__ import annotations

import ast
import collections
import copy
import functools
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
from types import CodeType, MappingProxyType
from typing import Any, Callable, Mapping
import weakref

from cepr_drift.accounting import MeteredChildProcess, charge_subprocess_cpu

ResourceObserver = Callable[[str, str, str, tuple], None]


def clear_compilation_cache() -> None:
    """Start an independent benchmark stream with cold compilation costs."""
    _compile_component.cache_clear()
    worker = getattr(_local, "worker", None)
    if worker is not None and worker.process.poll() is None:
        worker.request({"op": "clear"}, 1.0)

# Expose explicit pure-data operations only. Imported module globals and
# mutable interpreter internals are never part of the candidate ABI.
class _ModuleExports:
    __slots__ = ("_symbols",)

    def __init__(self, module, names):
        object.__setattr__(self, "_symbols", MappingProxyType({key: getattr(module, key) for key in names}))

    def __getattr__(self, key):
        try:
            return self._symbols[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        raise AttributeError("Sandbox module exports are read-only")


WHITELISTED_MODULES = {
    "math": _ModuleExports(math, [k for k in dir(math) if not k.startswith("_")]),
    "collections": _ModuleExports(collections, ("deque", "Counter", "defaultdict")),
    "itertools": _ModuleExports(itertools, ("product", "permutations", "combinations", "chain", "islice", "groupby")),
    "functools": _ModuleExports(functools, ("reduce", "partial", "lru_cache")),
    "re": _ModuleExports(re, ("match", "search", "fullmatch", "findall", "sub", "split", "escape")),
    "json": _ModuleExports(json, ("loads", "dumps")),
    "statistics": _ModuleExports(statistics, ("mean", "median", "stdev")),
    "copy": _ModuleExports(copy, ("copy", "deepcopy")),
}

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "memoryview",
        "type",
    }
)

FORBIDDEN_ATTR_PREFIXES: tuple[str, ...] = ("__",)


class SandboxError(RuntimeError):
    """Base error for sandbox safety, timeout, or execution failures."""


class SandboxOutputError(SandboxError, ValueError):
    """The candidate returned data outside the finite JSON result ABI."""


class SandboxSecurityError(SandboxError):
    """Raised when synthesized code violates AST or import safety constraints."""


class SandboxTimeoutError(SandboxError):
    """Raised when synthesized code exceeds loop/call tick or wall-time budget."""


def code_sha256(code: str) -> str:
    """Compute canonical SHA-256 digest of Python source code (normalized trailing whitespace)."""
    lines = [line.rstrip() for line in code.strip().splitlines()]
    canonical = "\n".join(lines)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe_import(
    name: str,
    globals_dict: Any = None,
    locals_dict: Any = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise SandboxSecurityError("Relative imports are forbidden inside sandbox")
    root = name.split(".")[0]
    if root not in WHITELISTED_MODULES:
        raise SandboxSecurityError(f"Import of non-whitelisted module {name!r} is forbidden")
    return WHITELISTED_MODULES[root]


SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "Exception": Exception,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "RuntimeError": RuntimeError,
    "__import__": _safe_import,
}


def validate_ast_safety(code: str, allowed_peer_modules: frozenset[str] = frozenset()) -> ast.Module:
    """Parse and statically verify Python source contains no sandbox escapes or forbidden imports."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxError(f"SyntaxError in candidate code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in WHITELISTED_MODULES and root not in allowed_peer_modules:
                    raise SandboxSecurityError(f"Disallowed import: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise SandboxSecurityError("Relative ImportFrom is disallowed")
            if any(n.name.startswith("_") or n.name == "*" for n in node.names):
                raise SandboxSecurityError("Private and wildcard imports are disallowed")
            root = node.module.split(".")[0]
            if root not in WHITELISTED_MODULES and root not in allowed_peer_modules:
                raise SandboxSecurityError(f"Disallowed from-import: {node.module!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or isinstance(node.ctx, (ast.Store, ast.Del)) or node.attr in {"format", "format_map"}:
                raise SandboxSecurityError(f"Disallowed attribute access or assignment: {node.attr!r}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_BUILTINS:
                raise SandboxSecurityError(f"Forbidden builtin reference: {node.id!r}")
            if node.id.startswith("__"):
                raise SandboxSecurityError(f"Dunder identifier {node.id!r} is disallowed")

    return tree


class _LoopTickInjector(ast.NodeTransformer):
    """Inject `_sandbox_tick()` into functions and loops to bound execution without OS signals."""

    def _make_tick_stmt(self) -> ast.stmt:
        return ast.Expr(
            value=ast.Call(
                func=ast.Name(id="_sandbox_tick", ctx=ast.Load()),
                args=[],
                keywords=[],
            )
        )

    def visit_For(self, node: ast.For) -> ast.For:
        self.generic_visit(node)
        node.body.insert(0, self._make_tick_stmt())
        return node

    def visit_While(self, node: ast.While) -> ast.While:
        self.generic_visit(node)
        node.body.insert(0, self._make_tick_stmt())
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        self.generic_visit(node)
        node.body.insert(0, self._make_tick_stmt())
        return node


@functools.lru_cache(maxsize=256)
def _compile_component(comp_id: str, src: str, peer_names: frozenset[str]) -> CodeType:
    tree = validate_ast_safety(src, allowed_peer_modules=peer_names)
    instrumented = _LoopTickInjector().visit(tree)
    ast.fix_missing_locations(instrumented)
    return compile(instrumented, filename=f"<sandbox:{comp_id}>", mode="exec")


class _PeerModuleProxy:
    """Proxy exposing functions of a peer component while recording dynamic dependency edges."""

    def __init__(
        self,
        caller_id: str,
        callee_id: str,
        callee_ns: Mapping[str, Any],
        edge_sink: set[tuple[str, str]],
        on_call: ResourceObserver | None,
    ) -> None:
        self._caller_id = caller_id
        self._callee_id = callee_id
        self._callee_ns = callee_ns
        self._edge_sink = edge_sink
        self._on_call = on_call

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_") or item not in self._callee_ns:
            raise AttributeError(f"Component {self._callee_id!r} has no public symbol {item!r}")
        target = self._callee_ns[item]
        if callable(target):
            def _traced_call(*args: Any, **kwargs: Any) -> Any:
                # Callee impacts caller: (callee_id, caller_id)
                self._edge_sink.add((self._callee_id, self._caller_id))
                if self._on_call is not None:
                    self._on_call(self._caller_id, self._callee_id, item, args)
                return target(*args, **kwargs)

            return _traced_call
        self._edge_sink.add((self._callee_id, self._caller_id))
        return target


class _WorkerBundle:
    """Compiled multi-component isolated Python sandbox with wall-time, tick cap, and edge tracing."""

    def __init__(
        self,
        components: Mapping[str, str],
        max_ticks: int = 50_000,
        timeout_sec: float = 0.5,
        on_peer_call: ResourceObserver | None = None,
        native_solver: Callable | None = None,
    ) -> None:
        self._native_solver = native_solver
        self.component_sources: dict[str, str] = {str(k): str(v) for k, v in components.items()}
        self.max_ticks = int(max_ticks)
        self.timeout_sec = float(timeout_sec)
        self.dynamic_edges: set[tuple[str, str]] = set()
        self._on_peer_call = on_peer_call
        self._namespaces: dict[str, dict[str, Any]] = {}
        self._active_deadline: float = 0.0
        self._ticks: int = 0
        self._compile_all()

    def _sandbox_tick(self) -> None:
        self._ticks += 1
        if self._ticks > self.max_ticks:
            raise SandboxTimeoutError(f"Exceeded max_ticks={self.max_ticks}")
        if (self._ticks & 63) == 0 and time.perf_counter() > self._active_deadline:
            raise SandboxTimeoutError(f"Exceeded wall timeout {self.timeout_sec:.3f}s")

    def _reset_budget(self) -> None:
        self._ticks = 0
        self._active_deadline = time.perf_counter() + self.timeout_sec

    def _compile_all(self) -> None:
        from cepr_drift.blanket import extract_ast_impact_edges

        peer_names = frozenset(self.component_sources.keys())
        compiled_code: dict[str, Any] = {}

        for comp_id, src in self.component_sources.items():
            compiled_code[comp_id] = _compile_component(comp_id, src, peer_names)
            self._namespaces[comp_id] = {}

        # Topological order (callees before callers) so top-level `from peer import fn` works cleanly.
        impact_edges = extract_ast_impact_edges(self.component_sources)
        indeg: dict[str, int] = {c: 0 for c in self.component_sources}
        downstream: dict[str, list[str]] = {c: [] for c in self.component_sources}
        for callee, caller in impact_edges:
            if callee in indeg and caller in indeg and callee != caller:
                downstream[callee].append(caller)
                indeg[caller] += 1
        ready = sorted(c for c, d in indeg.items() if d == 0)
        exec_order: list[str] = []
        while ready:
            curr = ready.pop(0)
            exec_order.append(curr)
            for nxt in sorted(downstream[curr]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort()
        for c in sorted(self.component_sources):
            if c not in exec_order:
                exec_order.append(c)

        for comp_id in exec_order:
            code_obj = compiled_code[comp_id]
            ns = self._namespaces[comp_id]
            peer_proxies: dict[str, _PeerModuleProxy] = {}
            for peer_id, peer_ns in self._namespaces.items():
                if peer_id != comp_id:
                    proxy = _PeerModuleProxy(comp_id, peer_id, peer_ns, self.dynamic_edges, self._on_peer_call)
                    peer_proxies[peer_id] = proxy
                    ns[peer_id] = proxy

            def _make_peer_aware_import(
                proxies: Mapping[str, _PeerModuleProxy],
            ) -> Callable[..., Any]:
                def _peer_import(
                    name: str,
                    globals_dict: Any = None,
                    locals_dict: Any = None,
                    fromlist: tuple[str, ...] = (),
                    level: int = 0,
                ) -> Any:
                    if level != 0:
                        raise SandboxSecurityError("Relative imports are forbidden inside sandbox")
                    root = name.split(".")[0]
                    if root in proxies:
                        return proxies[root]
                    return _safe_import(name, globals_dict, locals_dict, fromlist, level)

                return _peer_import

            comp_builtins = dict(SAFE_BUILTINS)
            comp_builtins["__import__"] = _make_peer_aware_import(peer_proxies)
            ns["__builtins__"] = comp_builtins
            ns["_sandbox_tick"] = self._sandbox_tick
            if self._native_solver is not None:
                ns["solve_jssp_cpsat"] = self._native_solver

            def _make_call_component(caller: str) -> Callable[..., Any]:
                def _call_component(callee: str, fn_name: str, *args: Any, **kwargs: Any) -> Any:
                    if callee not in self._namespaces:
                        raise SandboxError(f"Unknown peer component {callee!r}")
                    if fn_name.startswith("_") or fn_name not in self._namespaces[callee]:
                        raise SandboxError(f"Unknown symbol {fn_name!r} in component {callee!r}")
                    if callee != caller:
                        self.dynamic_edges.add((callee, caller))
                        if self._on_peer_call is not None:
                            self._on_peer_call(caller, callee, fn_name, args)
                    return self._namespaces[callee][fn_name](*args, **kwargs)

                return _call_component

            ns["call_component"] = _make_call_component(comp_id)
            self._reset_budget()
            exec(code_obj, ns, ns)  # noqa: S102 - AST-validated restricted sandbox namespace

    def call(
        self,
        component_id: str,
        fn_name: str,
        *args: Any,
        deepcopy_inputs: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Invoke a public function inside component_id with deep-copied arguments and budget checks."""
        if component_id not in self._namespaces:
            raise SandboxError(f"Component {component_id!r} not found in SandboxBundle")
        ns = self._namespaces[component_id]
        if fn_name.startswith("_") or fn_name not in ns or not callable(ns[fn_name]):
            raise SandboxError(f"Callable {fn_name!r} not found in component {component_id!r}")

        call_args = copy.deepcopy(args) if deepcopy_inputs else args
        call_kwargs = copy.deepcopy(kwargs) if deepcopy_inputs else kwargs
        self._reset_budget()
        try:
            return ns[fn_name](*call_args, **call_kwargs)
        except SandboxError:
            raise
        except Exception as exc:
            raise SandboxError(f"Runtime exception in {component_id}.{fn_name}: {exc}") from exc

_MAX_FRAME = 16 * 1024 * 1024
_local = threading.local()


def _wait_io(fd, deadline, writing=False):
    if deadline is None:
        return
    timeout = deadline - time.monotonic()
    if timeout <= 0:
        raise TimeoutError("sandbox I/O deadline")
    rd, wr, _ = select.select([] if writing else [fd], [fd] if writing else [], [], timeout)
    if not rd and not wr:
        raise TimeoutError("sandbox I/O deadline")


def _receive(fd, size, deadline):
    data = bytearray()
    while len(data) < size:
        _wait_io(fd, deadline)
        part = os.read(fd, size - len(data))
        if not part:
            raise EOFError("sandbox worker exited")
        data.extend(part)
    return bytes(data)


def _receive_json(fd, deadline=None):
    size, = struct.unpack("!I", _receive(fd, 4, deadline))
    if size > _MAX_FRAME:
        raise SandboxError("sandbox message exceeds memory budget")
    try:
        return json.loads(_receive(fd, size, deadline))
    except (RecursionError, ValueError, UnicodeError) as exc:
        raise SandboxError("Invalid JSON from sandbox worker") from exc


def _send_json(fd, value, deadline=None):
    try:
        msg = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise SandboxOutputError(f"malformed_output:{exc}") from exc
    if len(msg) > _MAX_FRAME:
        raise SandboxOutputError("malformed_output:sandbox message exceeds memory budget")
    view = memoryview(struct.pack("!I", len(msg)) + msg)
    while view:
        _wait_io(fd, deadline, writing=True)
        try:
            written = os.write(fd, view)
        except BlockingIOError:
            continue
        view = view[written:]


def _terminate_worker(process):
    if process.poll() is None:
        process.kill()
    process.wait()
    process.stdin.close()
    process.stdout.close()


class _Worker:
    def __init__(self):
        try:
            self.process = MeteredChildProcess(
                [sys.executable, "-I", "-S", str(Path(__file__).with_name("_sandbox_worker.py"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd="/", env={},
            )
        except OSError as exc:
            raise SandboxError("Could not launch isolated interpreter") from exc
        self.close = weakref.finalize(self, _terminate_worker, self.process)
        self.reader = self.process.stdout.fileno()
        self.writer = self.process.stdin.fileno()
        os.set_blocking(self.writer, False)
        self.retired = []
        self.serial = 0
        self.lock = threading.Lock()
        self.owner_thread = None
        try:
            ready = _receive_json(self.reader, time.monotonic() + 5.0)
            self.cpu_watermark = ready["cpu_total"]
        except (OSError, EOFError, ValueError, KeyError, SandboxError) as exc:
            self.close()
            raise SandboxError("Isolated interpreter failed during startup") from exc

    def _charge_until(self, total):
        charge_subprocess_cpu(max(0.0, total - self.cpu_watermark))
        self.cpu_watermark = total

    def request(self, message, timeout, native_solver=None):
        if self.owner_thread == threading.get_ident():
            raise SandboxError("Reentrant sandbox RPC on an occupied interpreter")
        deadline = time.monotonic() + timeout
        if not self.lock.acquire(timeout=timeout):
            raise SandboxTimeoutError("Worker busy past call deadline")
        self.owner_thread = threading.get_ident()
        try:
            if self.process.returncode is not None:
                raise SandboxError("Isolated interpreter is closed")
            message["retire"] = self.retired
            self.retired = []
            message["allow_solver"] = native_solver is not None
            try:
                _send_json(self.writer, message, deadline)
                result = _receive_json(self.reader, deadline)
                used_solver = False
                solver_result = None
                if isinstance(result, dict) and result.get("request") == "solve_jssp_cpsat":
                    if (native_solver is None or message["op"] != "call" or not message["args"]
                            or set(result) != {"request", "instance", "id"} or result["id"] != message["id"]):
                        raise SandboxError("Invalid solver capability request")
                    original = message["args"][0]
                    # Compare JSON rather than Python equality, which conflates booleans
                    # and integers, and dispatch on the evaluator-owned original only.
                    if json.dumps(original, sort_keys=True) != json.dumps(result["instance"], sort_keys=True):
                        reply = {"error": "Solver capability requires the original unmodified instance"}
                    else:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Solver request exceeded deadline")
                        used_solver = True
                        try:
                            solver_result = native_solver(original)
                            reply = {"result": solver_result}
                        except Exception as exc:
                            reply = {"error": f"Native solver failure: {exc}"}
                    _send_json(self.writer, reply, deadline)
                    # The only subsequent frame allowed is the terminal response.
                    result = _receive_json(self.reader, deadline)
                if not isinstance(result, dict) or "request" in result:
                    raise SandboxError("Unexpected sandbox response frame")
                self._charge_until(result["cpu_total"])
                result["used_native_solver"] = used_solver
                result["native_solver_result"] = solver_result
            except (TimeoutError, EOFError, OSError, ValueError, TypeError, KeyError, SandboxError) as exc:
                self.close()
                # On an interrupted RPC there is no reply. wait4 accounts the
                # outstanding work on precisely this interpreter's PID.
                self._charge_until(self.process.cpu_sec)
                if isinstance(exc, TimeoutError) or self.process.returncode == -signal.SIGXCPU:
                    raise SandboxTimeoutError(f"Worker exceeded {timeout:g}s deadline") from exc
                raise SandboxError("Worker exited or returned an invalid response") from exc
            except BaseException:
                self.close()
                self._charge_until(self.process.cpu_sec)
                raise
            if "error" in result:
                kind = {"SandboxTimeoutError": SandboxTimeoutError, "SandboxSecurityError": SandboxSecurityError,
                        "SandboxOutputError": SandboxOutputError}
                raise kind.get(result["kind"], SandboxError)(result["error"])
            return result
        finally:
            self.owner_thread = None
            self.lock.release()


class SandboxBundle:
    """Candidate state lives only in a resource-limited worker with a parent-enforced deadline."""

    def __init__(self, components: Mapping[str, str], max_ticks: int = 50_000,
                 timeout_sec: float = 0.5, on_peer_call: ResourceObserver | None = None):
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise SandboxError("timeout_sec must be positive and finite")
        worker = getattr(_local, "worker", None)
        if worker is None or worker.process.poll() is not None:
            _local.worker = worker = _Worker()
        self._worker = worker
        worker.serial += 1
        self._id = worker.serial
        self.timeout_sec = timeout_sec
        self.component_sources = dict(components)
        self._on_peer_call = on_peer_call
        self.dynamic_edges = set()
        weakref.finalize(self, lambda w, i: w.retired.append(i), worker, self._id)
        self._rpc("init", sources=self.component_sources, ticks=max_ticks, trace=on_peer_call is not None)

    def _rpc(self, op, *, native_solver=None, **params):
        self.last_used_native_solver = False
        self.last_native_solver_result = None
        result = self._worker.request(dict(op=op, id=self._id, timeout=self.timeout_sec, **params),
                                      self.timeout_sec, native_solver)
        self.last_used_native_solver = result["used_native_solver"]
        self.last_native_solver_result = result["native_solver_result"]
        self.last_worker_cpu_sec = result["cpu"]
        self.dynamic_edges.update(tuple(edge) for edge in result.get("edges", ()))
        if self._on_peer_call:
            for caller, callee, fn, args in result.get("trace", ()):
                self._on_peer_call(caller, callee, fn, tuple(args))
        return result.get("value")

    def call(self, component_id, fn_name, *args, deepcopy_inputs=True, native_solver=None, **kwargs):
        from cepr_drift.suites import mark_executed_components
        try:
            return self._rpc("call", component=component_id, function=fn_name, args=args, kwargs=kwargs,
                             native_solver=native_solver)
        finally:
            mark_executed_components({component_id} | {callee for callee, _ in self.dynamic_edges})
