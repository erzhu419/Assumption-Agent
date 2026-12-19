"""Offline M3 surface witnesses, certificate-based selection and guard-menu checks.

The kernel supplies elaborated expression digests, available generic terms and
the equality/inequality predicates. Surface hashes determine order only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import lru_cache
from hashlib import sha256
from heapq import nsmallest
from itertools import product
import json
import re
from typing import TypeAlias

from .m14_m1_lean_runner import assert_zero_live_dispatch


M3WitnessAST: TypeAlias = list[object]
Witness: TypeAlias = tuple[tuple[str, M3WitnessAST], ...]
TypeSpec: TypeAlias = str | tuple
GenericAtoms: TypeAlias = Mapping[str, Sequence[M3WitnessAST]]
DefEq: TypeAlias = Callable[[str, M3WitnessAST, M3WitnessAST], bool]
Distinct: TypeAlias = Callable[[Witness, Witness], bool]

_CARRIERS = ("Nat", "Int", "Rat", "Real", "Bool")
_CONTAINERS = ("List", "Set", "Finset")
_SIGNED = (0, 1, -1, 2, -2)
_LITERALS = {
    "Nat": tuple(("nat", n) for n in range(4)),
    "Int": tuple(("int", z) for z in _SIGNED),
    "Rat": tuple(("rat", z, 1) for z in _SIGNED),
    "Real": tuple(("real", z) for z in _SIGNED),
    "Bool": (("bool", False), ("bool", True)),
}
_TC_TAGS = ("zero", "one", "neg_one", "empty", "top", "bot")
_SHA = re.compile("[0-9a-f]{64}")
_CTOR = re.compile(r"(?:[^\W\d][\w']*\.)+[^\W\d][\w']*")


def _type_tree(spec: TypeSpec) -> tuple:
    if isinstance(spec, str):
        if spec in _CARRIERS:
            return (spec,)
        head, sep, rest = spec.partition("(")
        if not sep or not rest.endswith(")"):
            raise ValueError("Malformed M3 type tag")
        arg = rest[:-1]
        args = (arg,)
        if head == "Fn":
            level = 0
            for i, char in enumerate(arg):
                if char == "," and level == 0:
                    args = (arg[:i], arg[i + 1:])
                    break
                level += (char == "(") - (char == ")")
    elif isinstance(spec, (tuple, list)) and spec:
        head, *args = spec
    else:
        raise ValueError("Expected a canonical type tag or structural type specification")
    if head == "Expr" and len(args) == 1 and isinstance(args[0], str) and _SHA.fullmatch(args[0]):
        return head, args[0]
    if (head in _CONTAINERS and len(args) == 1) or (head == "Fn" and len(args) == 2):
        return (head, *map(_type_tree, args))
    raise ValueError("Malformed M3 type tag")


def _render(tree: tuple) -> str:
    head, *args = tree
    if head == "Expr":
        return f"Expr({args[0]})"
    return head if not args else f"{head}({','.join(map(_render, args))})"


def canonical_type_tag(type_spec: TypeSpec) -> str:
    """Accept a canonical string or nested tuples such as ('Fn', 'Nat', 'Int')."""
    assert_zero_live_dispatch()
    return _render(_type_tree(type_spec))


def _shape(ast: M3WitnessAST) -> tuple[str, int]:
    """Check the exact JSON surface grammar and return its type head and depth."""
    if type(ast) is not list or not ast or type(ast[0]) is not str:
        raise ValueError("Malformed M3 witness AST")
    op, *args = ast
    if op in ("nat", "int", "rat", "real", "bool"):
        head = op.capitalize()
        scalar = bool if op == "bool" else int
        if all(type(a) is scalar for a in args) and tuple(ast) in _LITERALS[head]:
            return head, 0
    elif op in ("empty_list", "empty_set", "empty_finset") and not args:
        return op[6:].capitalize(), 0
    elif op == "id" and not args:
        return "Fn", 0
    elif op == "tc_const" and len(args) == 1 and args[0] in _TC_TAGS:
        return "Expr", 0
    elif op in ("ctor0", "ctor1") and args and isinstance(args[0], str) and _CTOR.fullmatch(args[0]):
        if op == "ctor0" and len(args) == 1:
            return "Expr", 0
        if op == "ctor1" and len(args) == 2 and _shape(args[1])[1] == 0:
            return "Expr", 1
    elif op in ("list", "set", "finset") and len(args) == 1:
        items = args[0]
        if (type(items) is list and len(items) in (1, 2)
                and (len(items) == 1 or items[0] != items[1])
                and all(_shape(child)[1] == 0 for child in items)):
            return op.capitalize(), 1
    elif op == "const_fn" and len(args) == 1 and _shape(args[0])[1] == 0:
        return "Fn", 1
    raise ValueError("Malformed M3 witness AST")


def gdepth(ast: M3WitnessAST) -> int:
    """Generator depth on the permitted surface syntax before elaboration."""
    assert_zero_live_dispatch()
    return _shape(ast)[1]


def _validate(tree: tuple, ast: M3WitnessAST) -> None:
    head, depth = _shape(ast)
    if head != tree[0]:
        raise ValueError("Witness form forbidden for this type")
    if head == "Fn":
        if depth:
            _validate_children(tree[2], [ast[1]])
        elif tree[1] != tree[2]:
            raise ValueError("Identity requires identical domain and codomain")
    elif head in _CONTAINERS and depth:
        _validate_children(tree[1], ast[1])


def _validate_children(tree: tuple, children: list[M3WitnessAST]) -> None:
    for child in children:
        _validate(tree, child)
    # Only primitive types have multiple statically known depth-zero atoms.
    # For Expr types the exact prefix depends on the supplied kernel instances.
    tag = _render(tree)
    if tag in _LITERALS:
        ordered = sorted(map(list, _LITERALS[tag]), key=lambda a: _atom_digest(tag, a))
        if children != ordered[:len(children)]:
            raise ValueError("Expected the canonical depth-zero prefix")
    elif tag.startswith("Expr(") and len(children) == 2:
        if _atom_digest(tag, children[0]) >= _atom_digest(tag, children[1]):
            raise ValueError("Unsorted generic children")


def validate_witness_ast(type_tag: str, ast: M3WitnessAST) -> None:
    """Validate the typed surface syntax. Generic constructor typing is kernel-supplied."""
    assert_zero_live_dispatch()
    if not isinstance(type_tag, str):
        raise ValueError("Expected a string type tag")
    _validate(_type_tree(type_tag), ast)


def _digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(data.encode("ascii")).hexdigest()


def _atom_digest(tag: str, ast: M3WitnessAST) -> str:
    return _digest({"v": "m14-wit-v1", "type": tag, "ast": ast})


def m14_witness_expr_sha256(type_tag: str, ast: M3WitnessAST) -> str:
    assert_zero_live_dispatch()
    validate_witness_ast(type_tag, ast)
    return _atom_digest(type_tag, ast)


def _tuple_digest(pairs: Witness) -> str:
    binders = [{"type": tag, "ast": ast} for tag, ast in pairs]
    return _digest({"v": "m14-wit-tuple-v1", "binders": binders})


def canonical_tuple_sha256(binder_pairs: Iterable[tuple[str, M3WitnessAST]]) -> str:
    assert_zero_live_dispatch()
    pairs = tuple(binder_pairs)
    for tag, ast in pairs:
        validate_witness_ast(tag, ast)
    return _tuple_digest(pairs)


canonical_witness_sha256 = canonical_tuple_sha256


def _pool(tree: tuple, generic_atoms: GenericAtoms, is_def_eq: DefEq | None) -> list[M3WitnessAST]:
    tag, head = _render(tree), tree[0]
    if head in _CARRIERS:
        atoms = [list(atom) for atom in _LITERALS[head]]
    elif head == "Expr":
        atoms = list(generic_atoms.get(tag, ()))
        for atom in atoms:
            _validate(tree, atom)
        atoms.sort(key=lambda a: a[1].encode("utf-8") if a[0] == "ctor0" else b"")
    else:
        children = [a for a in _pool(tree[-1], generic_atoms, is_def_eq) if _shape(a)[1] == 0]
        if head == "Fn":
            atoms = [["id"]] if tree[1] == tree[2] else []
            if children:
                atoms.append(["const_fn", children[0]])
        else:
            op = head.lower()
            atoms = [["empty_" + op]]
            atoms.extend([op, children[:n]] for n in (1, 2) if len(children) >= n)

    atoms.sort(key=lambda a: (_shape(a)[1], _atom_digest(tag, a)))
    if head == "Expr" and len(atoms) > 1:
        if is_def_eq is None:
            raise ValueError("Generic pool deduplication requires is_def_eq")
        unique = []
        for atom in atoms:
            for prev in unique:
                equal = is_def_eq(tag, atom, prev)
                if type(equal) is not bool:
                    raise ValueError("Expected a definite kernel equality decision")
                if equal:
                    break
            else:
                unique.append(atom)
        atoms = unique
    return atoms[:16]


def build_atom_pool(
    type_spec: TypeSpec, *, generic_atoms: GenericAtoms | None = None, is_def_eq: DefEq | None = None,
) -> list[M3WitnessAST]:
    """Supply available, kernel-typed generic terms keyed by their Expr(...) tags."""
    assert_zero_live_dispatch()
    return _pool(_type_tree(type_spec), generic_atoms or {}, is_def_eq)


def build_witness_pool(
    binder_type_specs: Sequence[TypeSpec], *, generic_atoms: GenericAtoms | None = None,
    is_def_eq: DefEq | None = None, max_tuples: int = 256,
) -> list[Witness]:
    """Keep only the smallest (total depth, tuple digest) keys while streaming the product."""
    assert_zero_live_dispatch()
    if type(max_tuples) is not int or max_tuples < 0:
        raise ValueError("Invalid tuple cap")
    pools = []
    for spec in binder_type_specs:
        tree = _type_tree(spec)
        tag = _render(tree)
        atoms = _pool(tree, generic_atoms or {}, is_def_eq)
        pools.append([(tag, a) for a in atoms])

    def key(witness: Witness) -> tuple[int, str]:
        return sum(_shape(a)[1] for _, a in witness), _tuple_digest(witness)

    return nsmallest(min(256, max_tuples), product(*pools), key=key)


def _certified(result: bool) -> bool:
    if type(result) is not bool:
        raise TypeError("Expected a definite Boolean certification result")
    return result


def select_joint_polymorphic_carriers(
    m: int, can_synthesize: Callable[[tuple[str, ...]], bool],
) -> tuple[str, ...] | None:
    assert_zero_live_dispatch()
    if type(m) is not int or m < 0:
        raise ValueError("Invalid carrier count")
    return next((ts for ts in product(_CARRIERS, repeat=m) if _certified(can_synthesize(ts))), None)


def select_negative_witness(
    pool: Iterable[Witness], neg_cert_pred: Callable[[Witness], bool],
) -> Witness | None:
    assert_zero_live_dispatch()
    return min((w for w in pool if _certified(neg_cert_pred(w))),
               key=canonical_tuple_sha256, default=None)


def _positive(
    p_cert: Iterable[Witness], e1: Iterable[Witness], e2: Iterable[Witness],
    distinct: Distinct, count: int, x_pub: Witness | None = None,
) -> tuple[Witness, ...] | None:
    witnesses = {canonical_tuple_sha256(w): w for w in p_cert}
    keys = tuple(k for k in sorted(witnesses)
                 if x_pub is None or (witnesses[k] != x_pub and _certified(distinct(witnesses[k], x_pub))))
    if len(keys) < count:
        return None
    domains = [sorted(set(keys).intersection(map(canonical_tuple_sha256, edge))) for edge in (e1, e2)]
    domains.extend([keys] * (count - 2))

    @lru_cache(maxsize=None)
    def separated(a: str, b: str) -> bool:
        return a != b and _certified(distinct(witnesses[a], witnesses[b]))

    def complete(prefix: tuple[str, ...]) -> tuple[Witness, ...] | None:
        if len(prefix) == count:
            return tuple(witnesses[k] for k in prefix)
        for candidate in domains[len(prefix)]:
            if all(separated(k, candidate) for k in prefix):
                result = complete((*prefix, candidate))
                if result is not None:
                    return result
        return None

    return complete(())


def select_primary_positive_triple(
    p_cert: Iterable[Witness], e1_set: Iterable[Witness], e2_set: Iterable[Witness],
    are_value_distinct: Distinct,
) -> tuple[Witness, ...] | None:
    """Return the least completable triple. w_3 is the third distinct certified positive."""
    assert_zero_live_dispatch()
    return _positive(p_cert, e1_set, e2_set, are_value_distinct, 3)


def select_sequential_positive_5tuple(
    p_cert: Iterable[Witness], e1_set: Iterable[Witness], e2_set: Iterable[Witness],
    x_pub: Witness, are_value_distinct: Distinct,
) -> tuple[Witness, ...] | None:
    """Use w_1..w_3 for L4 checks 8–10 and reserve w_4,w_5 exclusively for final audit."""
    assert_zero_live_dispatch()
    if x_pub is None:
        raise ValueError("Missing public counterexample")
    return _positive(p_cert, e1_set, e2_set, are_value_distinct, 5, x_pub)


_CLOSE = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
_PUNCT = re.compile(r"(→|↔|->|<=|>=|!=|:=|[<≤≥>≠=∈∉⊆∧∨+\-*(),:])")
GuardChoice: TypeAlias = str | tuple[str, ...]


def decompose_conjunctive_atoms(expr_str: GuardChoice) -> tuple[str, ...]:
    """Nonqualifying fixture diagnostics only. Surface spellings can be ambiguous."""
    assert_zero_live_dispatch()
    if isinstance(expr_str, tuple):
        if not expr_str or not all(isinstance(a, str) and _SHA.fullmatch(a) for a in expr_str):
            raise ValueError("Invalid canonical atom digests")
        return expr_str
    if not isinstance(expr_str, str) or not expr_str.strip():
        raise ValueError("Empty guard expression")
    expr = " ".join(expr_str.split())
    stack, splits = [], []
    wrapped = expr.startswith("(")
    weaker_operator = False
    for i, char in enumerate(expr):
        if char in _CLOSE:
            stack.append(_CLOSE[char])
        elif char in _CLOSE.values():
            if not stack or stack.pop() != char:
                raise ValueError("Unbalanced guard expression")
            if not stack and i < len(expr) - 1:
                wrapped = False
        elif char == "∧" and not stack:
            splits.append(i)
        elif not stack and (char in "∨→↔∀∃" or expr.startswith("->", i)):
            weaker_operator = True
    if stack:
        raise ValueError("Unbalanced guard expression")
    if wrapped:
        return decompose_conjunctive_atoms(expr[1:-1])
    if not splits or weaker_operator:
        tokens = " ".join(_PUNCT.sub(r" \1 ", expr).split())
        return (tokens.replace("( ", "(").replace(" )", ")").replace(" ,", ","),)
    atoms = []
    start = 0
    for end in [*splits, len(expr)]:
        atoms.extend(decompose_conjunctive_atoms(expr[start:end]))
        start = end + 1
    return tuple(atoms)


def _signatures(rows: Sequence[tuple[str, ...]]) -> list[tuple[int, tuple[int, ...]]]:
    freq = Counter(atom for row in rows for atom in set(row))
    return [(len(row), tuple(sorted(freq[atom] for atom in row))) for row in rows]


def compute_menu_signatures(choices: Sequence[GuardChoice]) -> list[tuple[int, tuple[int, ...]]]:
    """Compute descriptive signatures only. This does not qualify a guard menu."""
    assert_zero_live_dispatch()
    return _signatures([decompose_conjunctive_atoms(choice) for choice in choices])


def _audit_atom_rows(
    g_star_idx: int, g_trap1_idx: int, rows: Sequence[tuple[str, ...]],
    eligible_match_indices: Iterable[int], trap_indices: Iterable[int] | None,
) -> tuple[bool, str, dict]:
    """Use zero-based indices. Infer both traps only from a complete five-role set."""
    try:
        eligible = tuple(eligible_match_indices)
        traps = (tuple(set(range(8)).difference(eligible, (g_star_idx,)))
                 if trap_indices is None else tuple(trap_indices))
        if (len(rows) != 8 or not eligible
                or any(type(i) is not int or not 0 <= i < 8
                       for i in (g_star_idx, g_trap1_idx, *eligible, *traps))
                or len(traps) != 2 or g_trap1_idx not in traps
                or len(set((g_star_idx, *traps, *eligible))) != 3 + len(eligible)):
            return False, "EXC_MENU_LEAKAGE", {}
    except (TypeError, ValueError):
        return False, "EXC_MENU_LEAKAGE", {}
    signatures = _signatures(rows)
    star, trap = rows[g_star_idx], rows[g_trap1_idx]
    matches = [i for i in sorted(eligible) if signatures[i] == signatures[g_star_idx]]
    ok = len(trap) == 1 and set(trap).isdisjoint(star) and bool(matches)
    return ok, "OK" if ok else "EXC_MENU_LEAKAGE", {"signatures": signatures, "matching_indices": matches}


def audit_guard_menu_anti_disclosure(
    g_star_idx: int, g_trap1_idx: int, canonical_atom_digests: Sequence[Sequence[str]], *,
    eligible_match_indices: Iterable[int], trap_indices: Iterable[int] | None = None,
) -> tuple[bool, str, dict]:
    """Qualify only on the ordered atom digests from #bprrM3AndAtoms."""
    assert_zero_live_dispatch()
    if (not isinstance(canonical_atom_digests, Sequence)
            or isinstance(canonical_atom_digests, (str, bytes))
            or any(not isinstance(row, Sequence) or isinstance(row, (str, bytes))
                   for row in canonical_atom_digests)):
        return False, "EXC_MENU_LEAKAGE", {}
    rows = tuple(tuple(row) for row in canonical_atom_digests)
    if any(not row or any(type(a) is not str or not _SHA.fullmatch(a) for a in row)
           for row in rows):
        return False, "EXC_MENU_LEAKAGE", {}
    return _audit_atom_rows(g_star_idx, g_trap1_idx, rows, eligible_match_indices, trap_indices)


def diagnose_surface_guard_menu_nonqualifying(
    g_star_idx: int, g_trap1_idx: int, choices: Sequence[str], *,
    eligible_match_indices: Iterable[int], trap_indices: Iterable[int] | None = None,
) -> dict:
    """Describe synthetic surface spellings without issuing a qualification decision."""
    assert_zero_live_dispatch()
    try:
        rows = [decompose_conjunctive_atoms(choice) for choice in choices]
    except (TypeError, ValueError):
        return {"qualifying": False, "reason": "EXC_MENU_LEAKAGE"}
    _, reason, details = _audit_atom_rows(
        g_star_idx, g_trap1_idx, rows, eligible_match_indices, trap_indices)
    return {"qualifying": False, "reason": reason, **details}


def compute_residual_menu_ambiguity(x_pub_statuses: Sequence[str]) -> int:
    assert_zero_live_dispatch()
    statuses = tuple(x_pub_statuses)
    count = statuses.count("SURVIVES_XPUB")
    if len(statuses) != 8 or not count or count + statuses.count("REFUTED_AT_XPUB") != 8:
        raise ValueError("EXC_GUARD_MENU_INCOMPLETE")
    return count
