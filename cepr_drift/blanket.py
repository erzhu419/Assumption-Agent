"""Static Python AST call/import graph + dynamic trace + resource-incidence DependencyBlanket."""

from __future__ import annotations

import ast
from collections import deque
from functools import lru_cache
from typing import Collection, Iterable, Mapping, Sequence

from cepr_drift.types import DependencyBlanket


def clear_ast_cache() -> None:
    """Start an independent benchmark stream with cold static-analysis costs."""
    _cached_ast_edges.cache_clear()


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
