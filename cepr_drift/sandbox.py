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
import re
import statistics
import time
from types import CodeType
from typing import Any, Callable, Mapping

ResourceObserver = Callable[[str, str, str, tuple], None]


def clear_compilation_cache() -> None:
    """Start an independent benchmark stream with cold compilation costs."""
    _compile_component.cache_clear()

WHITELISTED_MODULES: dict[str, Any] = {
    "math": math,
    "collections": collections,
    "itertools": itertools,
    "functools": functools,
    "re": re,
    "json": json,
    "statistics": statistics,
    "copy": copy,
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
            root = node.module.split(".")[0]
            if root not in WHITELISTED_MODULES and root not in allowed_peer_modules:
                raise SandboxSecurityError(f"Disallowed from-import: {node.module!r}")
        elif isinstance(node, ast.Attribute):
            if any(node.attr.startswith(p) for p in FORBIDDEN_ATTR_PREFIXES):
                raise SandboxSecurityError(f"Dunder attribute access {node.attr!r} is disallowed")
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


class SandboxBundle:
    """Compiled multi-component isolated Python sandbox with wall-time, tick cap, and edge tracing."""

    def __init__(
        self,
        components: Mapping[str, str],
        max_ticks: int = 50_000,
        timeout_sec: float = 0.5,
        on_peer_call: ResourceObserver | None = None,
    ) -> None:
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
