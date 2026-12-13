"""Static Python AST call/import graph + dynamic trace + resource-incidence DependencyBlanket."""

from __future__ import annotations

import ast
import re
from collections import deque
from functools import lru_cache
from typing import Collection, Iterable, Mapping, Sequence

from cepr_drift.types import DependencyBlanket


def clear_ast_cache() -> None:
    """Start an independent benchmark stream with cold static-analysis costs."""
    _cached_ast_edges.cache_clear()


def ignores_extra_keys(components: Mapping[str, str], component_interfaces: Sequence[tuple[str, str]],
                      extra_keys: Collection[str]) -> bool:
    """Prove that added top-level keys in a JSON object cannot affect the supplied entrypoints.

    The caller identifies every public entrypoint that can receive the object. Follow direct
    positional forwarding through sandbox components. Treat each entrypoint parameter as a
    potential input. Aliasing, iteration, whole-object escape and unresolved calls lack a proof.
    """
    if not extra_keys or not component_interfaces:
        return False

    @lru_cache(maxsize=None)
    def symbols(module):
        # The sandbox executes module bodies. Accept only declarations with unambiguous bindings.
        table = {}
        for stmt in ast.parse(components[module]).body:
            if isinstance(stmt, ast.FunctionDef):
                header = [*stmt.args.defaults, *filter(None, stmt.args.kw_defaults),
                          *(a.annotation for a in ast.walk(stmt.args) if isinstance(a, ast.arg) and a.annotation)]
                if stmt.returns:
                    header.append(stmt.returns)
                if stmt.decorator_list or any(isinstance(n, (ast.NamedExpr, ast.Call))
                                              for expr in header for n in ast.walk(expr)):
                    return {}
                bindings = [(stmt.name, stmt)]
            elif isinstance(stmt, ast.Import):
                bindings = [(a.asname or a.name, (a.name, None)) for a in stmt.names]
            elif isinstance(stmt, ast.ImportFrom) and not stmt.level:
                bindings = [(a.asname or a.name, (stmt.module, a.name)) for a in stmt.names]
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            else:
                return {}
            for name, value in bindings:
                if name in table or name == "*":
                    return {}
                table[name] = value
        return table

    def known_key(node):
        return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value not in extra_keys

    pending = []
    try:
        for module, signature in component_interfaces:
            match = re.match(r"(?:def\s+)?(\w+)\s*\(", signature)
            func = symbols(module).get(match[1]) if match else None
            if not isinstance(func, ast.FunctionDef):
                return False
            params = [*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs]
            if not params or func.args.vararg or func.args.kwarg:
                return False
            pending.extend((module, func, p.arg) for p in params)

        checked = set()
        while pending:
            module, func, param = pending.pop()
            if (module, func, param) in checked:
                continue
            checked.add((module, func, param))
            parents = {child: n for n in ast.walk(func) for child in ast.iter_child_nodes(n)}
            # Include nested scopes and pattern/exception captures conservatively. A shadowed
            # peer import, helper or builtin must never be resolved to its module binding.
            bound = {n.id for n in parents if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            bound.update(v for n in parents for field, v in ast.iter_fields(n)
                         if field in ("name", "asname", "arg", "rest") and isinstance(v, str))
            table = symbols(module)
            for ref, parent in parents.items():
                if not isinstance(ref, ast.Name) or ref.id != param:
                    continue
                if isinstance(parent, ast.Subscript) and parent.value is ref and isinstance(parent.ctx, ast.Load):
                    if known_key(parent.slice):
                        continue
                if isinstance(parent, ast.Compare) and parent.comparators == [ref] and known_key(parent.left):
                    if isinstance(parent.ops[0], (ast.In, ast.NotIn)):
                        continue
                if isinstance(parent, ast.Attribute) and parent.attr == "get":
                    call = parents.get(parent)
                    if (isinstance(call, ast.Call) and call.func is parent and not call.keywords and
                            1 <= len(call.args) <= 2 and known_key(call.args[0])):
                        continue
                if not isinstance(parent, ast.Call) or ref not in parent.args or parent.keywords:
                    return False
                if any(isinstance(a, ast.Starred) for a in parent.args):
                    return False
                index = parent.args.index(ref)
                callee = parent.func
                if isinstance(callee, ast.Name) and callee.id not in bound:
                    name = callee.id
                    if name == "isinstance" and name not in table and index == 0 and len(parent.args) == 2:
                        continue
                    owner = module
                    if name == "call_component" and name not in table and index >= 2:
                        labels = parent.args[:2]
                        if not all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in labels):
                            return False
                        owner, name = (a.value for a in labels)
                        index -= 2
                    target = symbols(owner).get(name)
                    if isinstance(target, tuple):
                        owner, entrypoint = target
                        target = symbols(owner).get(entrypoint)
                elif (isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name)
                      and callee.value.id not in bound):
                    peer = table.get(callee.value.id)
                    if not isinstance(peer, tuple) or peer[1] is not None:
                        return False
                    owner, _ = peer
                    target = symbols(owner).get(callee.attr)
                else:
                    return False
                if not isinstance(target, ast.FunctionDef):
                    return False
                positional = [*target.args.posonlyargs, *target.args.args]
                if index >= len(positional):
                    return False
                pending.append((owner, target, positional[index].arg))
    except (KeyError, SyntaxError, ValueError, RecursionError):
        return False
    return True


def extract_ast_impact_edges(components: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    """Extract directed impact edges (callee_comp -> caller_comp) via Python AST inspection.

    If component B imports, calls, or accesses symbols defined by component A, then mutating A
    can affect B's behavior, yielding an impact edge (A, B).
    """
    return _cached_ast_edges(tuple(sorted(components.items())))


@lru_cache(maxsize=256)
def _cached_ast_edges(sources: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    comp_names = {name for name, _ in sources}
    symbol_owners: dict[str, set[str]] = {}
    parsed_trees: dict[str, ast.Module] = {}

    for comp_id, source in sources:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        parsed_trees[comp_id] = tree
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbol_owners.setdefault(stmt.name, set()).add(comp_id)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        symbol_owners.setdefault(target.id, set()).add(comp_id)

    edges: set[tuple[str, str]] = set()

    for caller_id, tree in parsed_trees.items():
        for node in ast.walk(tree):
            # 1. Explicit module imports: `import parser` or `from parser import parse_row`
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in comp_names and root != caller_id:
                        edges.add((root, caller_id))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    if root in comp_names and root != caller_id:
                        edges.add((root, caller_id))

            # 2. Attribute calls/references: `parser.parse_row(...)`
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                target_comp = node.value.id
                if target_comp in comp_names and target_comp != caller_id:
                    edges.add((target_comp, caller_id))

            # 3. Cross-component sandbox bridge: `call_component("parser", "parse_row", ...)`
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "call_component"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    callee = node.args[0].value
                    if callee in comp_names and callee != caller_id:
                        edges.add((callee, caller_id))
                elif isinstance(node.func, ast.Name):
                    owners = symbol_owners.get(node.func.id, set())
                    if len(owners) == 1:
                        only_owner = next(iter(owners))
                        if only_owner != caller_id:
                            edges.add((only_owner, caller_id))

    return tuple(sorted(edges))


def extract_resource_incidence_edges(
    component_resources: Mapping[str, Collection[str]],
    directed_downstream: Sequence[tuple[str, str]] = (),
) -> tuple[tuple[str, str], ...]:
    """Build Suite 2 resource/constraint incidence edges across scheduling/planning sub-policies."""
    edges: set[tuple[str, str]] = set()
    comp_items = list(component_resources.items())
    for i, (comp_a, res_a) in enumerate(comp_items):
        set_a = set(res_a)
        if not set_a:
            continue
        for comp_b, res_b in comp_items[i + 1 :]:
            if set_a & set(res_b):
                edges.add((comp_a, comp_b))
                edges.add((comp_b, comp_a))

    for src, dst in directed_downstream:
        if src != dst:
            edges.add((src, dst))

    return tuple(sorted(edges))


def dependency_closure(roots: Iterable[str], edges: Iterable[tuple[str, str]]) -> frozenset[str]:
    """Close a historical read set over both providers and consumers.

    Resource vertices may connect two components without being components
    themselves. Keep them until the fixed point is reached.
    """
    adjacent: dict[str, set[str]] = {}
    for left, right in edges:
        adjacent.setdefault(left, set()).add(right)
        adjacent.setdefault(right, set()).add(left)
    reached = set(roots)
    pending = list(reached)
    while pending:
        for other in adjacent.get(pending.pop(), ()):
            if other not in reached:
                reached.add(other)
                pending.append(other)
    return frozenset(reached)


def compute_dependency_blanket(
    touched_components: Iterable[str],
    all_components: Iterable[str],
    static_edges: Sequence[tuple[str, str]] = (),
    dynamic_edges: Sequence[tuple[str, str]] = (),
    sentinel_components: Iterable[str] = (),
) -> DependencyBlanket:
    """Compute B_verify(touched_components) as forward reachability in (static union dynamic) impact graph."""
    all_set = frozenset(str(c) for c in all_components)
    touched_set = frozenset(str(c) for c in touched_components if str(c) in all_set)
    sentinel_set = frozenset(str(c) for c in sentinel_components if str(c) in all_set)

    adj: dict[str, set[str]] = {c: set() for c in all_set}
    valid_static: list[tuple[str, str]] = []
    for u, v in static_edges:
        if u in all_set and v in all_set:
            adj[u].add(v)
            valid_static.append((u, v))

    valid_dynamic: list[tuple[str, str]] = []
    for u, v in dynamic_edges:
        if u in all_set and v in all_set:
            adj[u].add(v)
            valid_dynamic.append((u, v))

    visited: set[str] = set(touched_set)
    queue: deque[str] = deque(sorted(touched_set))
    while queue:
        curr = queue.popleft()
        for nxt in sorted(adj.get(curr, ())):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    reachable = frozenset(visited)
    outside_sentinels = sentinel_set - reachable

    return DependencyBlanket(
        touched_components=touched_set,
        reachable_components=reachable,
        outside_sentinel_components=outside_sentinels,
        static_edges=tuple(sorted(set(valid_static))),
        dynamic_edges=tuple(sorted(set(valid_dynamic))),
    )
