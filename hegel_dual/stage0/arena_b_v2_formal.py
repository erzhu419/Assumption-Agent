"""Auditable proof-state transformations and kernel replay for the formal arena.

The input is the authenticated, scoped Expr tree emitted by the original
inspector. Candidate generation never imports a solution or inspects its proof.
The only joins are between independently replayed client obligations.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from itertools import islice, permutations, product
from pathlib import Path

from ..core.engine import _live
from ..core.schema import VerifierReceipt, canonical_semantic_hash as digest
from . import k0_3_census as inspector
from . import structural_maps as maps
from .k0_3_census import _free_vars, _head, _telescope, _walk
from .k0_admission import _BUILD, _stage_sources
from .k0_catalog import ARENA_B_CLASSES
from .structural_maps import BATTERIES_IMPORTS, BATTERIES_RULES, BatteriesPositiveMap


@dataclass(frozen=True)
class _Theorem(inspector._Theorem):
    """Retain the original receipt-bound rendering for independent AST replay."""

    ast_digest: str
    type_text: str


def _inspected_theorem(t, type_text):
    # Only bind at the inspector boundary, after the slot, declaration name
    # and original rendered ci.type have passed the admission receipt check.
    if sha256(type_text.encode()).hexdigest() != t.digest:
        raise ValueError("inspected type text mismatch")
    type_digest = digest(type_text)
    return _Theorem(t.name, t.module, t.receipt, type_digest, t.expr,
                    digest((t.module, t.name, t.receipt, type_digest, t.expr)), type_text)


def inspect_types(session, details):
    """Replay K0-2 receipts before discarding the inspector's location fields."""
    # The historical Python reader discards ci.type's text. Consume the
    # unchanged inspector wire format here, in the same isolated build.
    candidates = {f.candidates[0].module: f.candidates[0] for f in ARENA_B_CLASSES}
    expected = {}
    script = [inspector._INSPECTOR]
    build, marker, _ = _BUILD.partition('build "$1"')
    if not marker:
        raise ValueError("missing isolated build recipe")
    for detail in details:
        module = detail["module"]
        if module not in candidates:
            raise ValueError("unknown solution module")
        receipts = dict(detail["challenge_receipts"])
        names = [n for n, split in detail["bundles"] if split in ("D1", "D2", "Eval")]
        expected.update({(module, n): receipts[n] for n in names})
        script.append(f'#eval inspect `{module} {json.dumps(names, ensure_ascii=False)}')
        build += "build " + module.replace(".", "/") + ".lean\n"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        if _stage_sources(session._release, "batteries-4.35.0/", "Batteries", root):
            raise ValueError("missing pinned sources")
        (root / "Types.lean").write_text("\n".join(script), encoding="utf-8")
        lean = maps.lean
        output = lean._run(("/bin/sh", "-ec", build + "lean -j1 Types.lean"),
                           mounts=lean._TOOLS + ("--ro-bind", temp, "/src"), timeout=240).require()
    goals = {}
    for line in output.splitlines():
        mod, row, col, name, typ, expr = json.loads(line)
        receipt = digest((candidates[mod], maps.BATTERIES_SHA256, (), lean.COMMIT,
                          ("Init",), (row, col, name, typ)))
        if receipt != expected.pop((mod, name), None):
            raise ValueError("theorem type receipt mismatch")
        t = inspector._Theorem(name, mod, receipt, sha256(typ.encode()).hexdigest(), expr)
        goals[mod, name] = _inspected_theorem(t, typ)
    if expected:
        raise ValueError("incomplete authenticated theorem inventory")
    return goals


@lru_cache(maxsize=256)
def _type_proposition(type_text, prefix="v"):
    """Independently read Lean 4.35's fully applied Expr.dbgToString grammar."""
    # The scoped inspector instantiates universe parameters at zero. Strip
    # only universe annotations, retaining all ordinary literal arguments.
    text = re.sub(r"\bSort\.\{[^\W\d]\w*\}", "Prop", type_text)
    text = re.sub(r"\.\{[^{}]*\}", "", text).replace("->", "→").replace("=>", "⇒")

    def parse(term, scope, depth):
        term = _strip(term)
        if term.startswith(("let ", "have ")):
            # The inspector instantiates letE before emitting its scoped tree.
            # Resolve the value in its defining scope, even under shadowing.
            binding, *tail = _split(term, ";")
            lhs, assign, value = binding.partition(":=")
            name, colon, _ = lhs.split(" ", 1)[1].partition(":")
            if not (assign and colon and tail and name.strip()):
                raise ValueError("unsupported local definition")
            local = {**scope, name.strip(): (value, scope)}
            return parse(";".join(tail), local, depth)
        if term.startswith(("forall ", "fun ")):
            kind, rest = term.split(" ", 1)
            sep = "," if kind == "forall" else "⇒"
            head, *tail = _split(rest, sep)
            if not tail:
                raise ValueError("missing binder body")
            binders = []
            for group in _split(head):
                name, colon, domain = group[1:-1].partition(":")
                if not colon or group[0] not in "([{":
                    raise ValueError("unsupported type binder")
                variable = f"{prefix}{depth}"
                binders.append((variable, parse(domain, scope, depth)))
                scope = {**scope, name.strip(): variable}
                depth += 1
            body = parse(sep.join(tail), scope, depth)
            for name, domain in reversed(binders):
                body = [kind, name, domain, body]
            return body
        first, *more = _split(term, "→")
        if more:
            return ["forall", f"{prefix}{depth}", parse(first, scope, depth),
                    parse("→".join(more), scope, depth + 1)]
        head, *args = _split(term)
        if args:
            return ["app", parse(head, scope, depth), [parse(arg, scope, depth) for arg in args]]
        if head in scope:
            local = scope[head]
            if isinstance(local, str):
                return ["var", local]
            value, captured = local
            return parse(value, captured, depth)
        if head in ("Type", "Prop"):
            return ["sort", "1" if head == "Type" else "0"]
        return ["nat" if head.isdecimal() else "const", head]

    return _render(parse(text, {}, 0), {})


def _authenticated(t, session=None):
    try:
        if (type(t) is not _Theorem or t.module not in inspector._PROPER or not t.receipt
                or type(t.type_text) is not str or digest(t.type_text) != t.digest
                or t.ast_digest != digest((t.module, t.name, t.receipt, t.digest, t.expr))):
            return False
        original = _type_proposition(t.type_text)
        replay = _render(t.expr, {})
        if original != replay:
            return False
        if session is None:
            return True
        imports = (inspector._PROPER[t.module],)
        expected = session.canonical(imports, _type_proposition(t.type_text, prefix="arg"))
        return bool(expected) and expected == session.canonical(imports, replay)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class DerivationTrace:
    rule: str
    ast_path: tuple[int, ...]
    steps: tuple
    binder_substitutions: tuple[tuple[str, str], ...]
    guards: tuple
    original_decl: str
    original_type_digest: str
    proper_imports: tuple[str, ...]
    ast_digest: str
    binder_dependencies: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class FormalDemand:
    origin: inspector._Origin
    claim: str
    trace: DerivationTrace
    key: str
    theorem: _Theorem = field(repr=False, metadata={"wire": False})

    @property
    def theorem_type_digest(self):
        return self.trace.original_type_digest


@dataclass(frozen=True)
class FormalPair:
    source: FormalDemand
    target: FormalDemand
    mapping: BatteriesPositiveMap

    @property
    def rule(self):
        return self.mapping.rule_kind

    @property
    def proof(self):
        return self.mapping.proof


# The same ground terms are used for demand generation and structural joins.
# Unsupported or ill-typed instances have no canonical Prop in proper imports.
_CONSTRUCTORS = {
    "Nat": ("0", "1", "2", "3", "4", "5"),
    "Bool": ("false", "true"),
    "List": ("[]", "(List.cons 0 [])", "(List.cons 1 [])"),
    "Vector": ("(Vector.mk (Array.mk []) rfl)", "(Vector.mk (Array.mk (List.cons 0 [])) rfl)",
               "(Vector.mk (Array.mk (List.cons 1 [])) rfl)",
               "(Vector.mk (Array.mk (List.cons 0 (List.cons 0 []))) rfl)",
               "(Vector.mk (Array.mk (List.cons 1 (List.cons 0 []))) rfl)"),
    "Fin": ("(Fin.last 0)", "(Fin.last 1)", "(Fin.last 2)"),
    "Batteries.AssocList": ("Batteries.AssocList.nil",
                            "(Batteries.AssocList.cons 0 0 Batteries.AssocList.nil)"),
    "RBTree.RBNode": ("RBTree.RBNode.nil",
                      "(RBTree.RBNode.node RBTree.RBColor.black RBTree.RBNode.nil 0 RBTree.RBNode.nil)"),
}


def _render(expr, subst):
    # Re-elaborating a raw literal as ordinary surface notation would insert
    # a second OfNat instance and change the canonical identity of its parent.
    def literals(node):
        if not isinstance(node, list):
            return node
        if node and node[0] == "nat":
            return ["nat", f"(nat_lit {node[1]})"]
        return [literals(child) for child in node]

    return inspector._render(literals(expr), subst)


def _replace_at(expr, path, replacement):
    """Use the inspector's argument ordinals, never textual search and replace."""
    if not path:
        return replacement
    i, *rest = path
    result = list(expr)
    if expr[0] == "app":
        result[2] = list(expr[2])
        result[2][i] = _replace_at(expr[2][i], rest, replacement)
    else:
        result[i] = _replace_at(expr[i], rest, replacement)
    return result


def _literal_type(e):
    if _head(e) in ("Bool.true", "Bool.false"):
        return "Bool"
    if _head(e) == "Nat.zero" or (
            _head(e) == "OfNat.ofNat" and e[2][0] == ["const", "Nat"]):
        return "Nat"
    return None


def _derivations(theorem):
    if not _authenticated(theorem):
        return
    binders, body = _telescope(theorem.expr)
    used = _free_vars(body)
    path = (3,) * len(binders)
    imports = (inspector._PROPER[theorem.module],)
    deps = {v: _free_vars(d) for v, d, _ in binders}
    dependencies = tuple((v, tuple(sorted(names))) for v, names in deps.items())
    guards = tuple((v, _render(d, {})) for v, d, prop in binders if prop)
    types = {v: "Nat" for v, d, _ in binders if v in used and d == ["sort", "1"]}

    def emit(rule, at, step, conclusion, subst=types, drop=None):
        # Keep every premise and dependent binder except the one justified by
        # this step. An unused proof argument is an ordinary implication.
        needs = used.copy()
        for v, d, prop in reversed(binders):
            if v == drop or v in subst:
                continue
            domain = _render(d, subst)
            if prop and v not in needs:
                conclusion = f"({domain}) → ({conclusion})"
            else:
                conclusion = f"∀ ({v} : {domain}), {conclusion}"
            needs.update(deps[v])
        trace = DerivationTrace(rule, at, (theorem.ast_digest, step), tuple(subst.items()), guards,
                                theorem.name, theorem.digest, imports, theorem.ast_digest, dependencies)
        return trace, conclusion

    for i, (v, d, prop) in enumerate(binders):
        at = (3,) * i + (2,)
        if prop:
            if (deps[v] and deps[v] <= used and v not in used
                    and all(v not in deps[w] for w, _, _ in binders[i+1:])):
                yield emit("DROP_HYP", at, v, _render(body, types), drop=v)
            continue
        if v not in used:
            continue
        head = _head(d)
        for k, value in enumerate(_CONSTRUCTORS.get(head, ())):
            subst = {**types, v: value}
            if head in ("Vector", "Fin"):
                size = (k + 1) // 2 if head == "Vector" else k + 1
                index = d[2][-1]
                if index[0] == "var":
                    subst[index[1]] = str(size)
                elif inspector._ground_size(index, subst) != size:
                    continue
            yield emit("SPECIALIZE_GOAL", at, (v, k), _render(body, subst), subst)

    op = _head(body)
    if op in ("And", "Iff"):
        parts = [_render(arg, types) for arg in body[2]]
        for i, part in enumerate(parts):
            goal = part if op == "And" else f"({part}) → ({parts[1-i]})"
            yield emit("SPLIT_CONJ_OR_IFF", path + (i,), (op, i), goal)
    if op == "LE.le":
        a, b = (_render(e, types) for e in body[2][-2:])
        yield emit("STRENGTHEN_EQ_OF_LE", path, op, f"({a}) = ({b})")
    if op == "Eq":
        a, b = body[2][-2:]
        if (a[0] == b[0] == "app" and a[1] == b[1] and a[2][:-1] == b[2][:-1]
                and a[2][-1] != b[2][-1]):
            x, y = (_render(e[2][-1], types) for e in (a, b))
            yield emit("DROP_CONGRUENCE_WRAPPER", path, _render(a[1], types), f"({x}) = ({y})")
    for subpath, term in _walk(body):
        ty = _literal_type(term)
        if ty and subpath and not _free_vars(term):
            changed = _replace_at(body, subpath, ["var", "z"])
            goal = f"∀ (z : {ty}), {_render(changed, types)}"
            yield emit("GENERALIZE_TERM", path + subpath, (_render(term, types), ty), goal)


def validate_client_demand(theorem_ast, trace, claim_prop, session=None) -> bool:
    """Replay a specific frozen step against the actual type, including all indices."""
    if type(trace) is not DerivationTrace or type(claim_prop) is not str:
        return False
    try:
        return (_authenticated(theorem_ast, session) and maps._batteries_prop(claim_prop)
                and any(trace == t and claim_prop == p for t, p in _derivations(theorem_ast))
                and bool(maps.canonical_batteries_claim(claim_prop, trace.proper_imports)))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def validate_semantic_fidelity(theorem_ast, trace, claim_prop, session=None) -> bool:
    # Exact replay is stricter than looking for familiar operator substrings.
    # In particular a changed index or new projection changes the rendered goal.
    return validate_client_demand(theorem_ast, trace, claim_prop, session)


def _origin_matches(origin, theorem):
    return ((origin.group, origin.client, origin.challenge_receipt) ==
            (theorem.module, theorem.name, theorem.receipt)
            and origin.split in ("D1", "D2", "Eval")
            and origin.stream_kind in ("intervened", "unmodified"))


def _key(session, imports, prop):
    normal = session.canonical(imports, prop)
    return maps.claim_id(normal) if normal else None


def derive_authentic_subgoals(theorem_ast, origin, session):
    """Retain only independently replayable propositions in the solution-free environment."""
    if not _authenticated(theorem_ast, session) or not _origin_matches(origin, theorem_ast):
        raise ValueError("theorem provenance mismatch")
    seen = set()
    for trace, prop in _derivations(theorem_ast):
        if prop in seen or not maps._batteries_prop(prop):
            continue
        key = _key(session, trace.proper_imports, prop)
        if key and validate_client_demand(theorem_ast, trace, prop):
            seen.add(prop)
            yield FormalDemand(origin, prop, trace, key, theorem_ast)


def formal_inventory(arena, goals, session):
    return tuple(demand for origin in inspector._clients(arena)
                 for demand in derive_authentic_subgoals(goals[origin.group, origin.client], origin, session))


# Read only the closed first-order proof grammar used by the planner. All
# parsed statements and generated proof obligations must also pass Lean.
def _split(text, sep=None):
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "([{⟨":
            depth += 1
        elif ch in ")]}⟩":
            depth -= 1
        elif not depth and (ch.isspace() if sep is None else ch == sep):
            if text[start:i].strip():
                yield text[start:i].strip()
            start = i + 1
    if text[start:].strip():
        yield text[start:].strip()


def _strip(text):
    text = text.strip()
    while text.startswith("(") and text.endswith(")"):
        # Remove a pair only when it encloses the entire expression.
        depth = 0
        for i, ch in enumerate(text):
            depth += (ch == "(") - (ch == ")")
            if not depth:
                break
        if i != len(text)-1:
            break
        text = text[1:-1].strip()
    return text


def _spine(statement):
    body = _strip(statement)
    xs = []
    while body.startswith(("∀", "forall ")):
        head, *rest = _split(body.removeprefix("∀").removeprefix("forall ").strip(), ",")
        if not rest:
            raise ValueError("missing quantified body")
        groups = list(_split(head)) if head.startswith("(") else [head]
        for group in groups:
            names, colon, domain = _strip(group).partition(":")
            if not colon:
                raise ValueError("untyped domain")
            for name in names.split():
                if not re.fullmatch(maps._IDENT, name) or name in dict(xs):
                    raise ValueError("ambiguous binder")
                xs.append((name, domain.strip()))
        body = _strip(",".join(rest))
    return tuple(xs), body


def _relation(text, op):
    text = _strip(text)
    parts = list(_split(text, op))
    if len(parts) == 2:
        return parts
    terms = list(_split(text))
    if terms and ((op == "=" and len(terms) == 4 and terms[0] == "@Eq")
                  or (op == "∧" and len(terms) == 3 and terms[0] in ("And", "@And"))):
        return terms[-2:]
    return None


def _close(xs, body, quantifier="∀"):
    if not xs:
        return body
    return quantifier + " " + " ".join(f"({n} : {d})" for n, d in xs) + ", " + body


def _instantiate(prop, subst):
    return re.sub(r"\b[A-Za-z_][a-zA-Z0-9_']*\b", lambda m: subst.get(m[0], m[0]), prop)


def _values(domain):
    head = next(_split(_strip(domain)), "").lstrip("@")
    return _CONSTRUCTORS.get(head, ())


def _samples(xs):
    """Three fixed base/boundary instantiations, with no outcome feedback."""
    for i in (0, 1, -1):
        subst = {}
        for j, (name, domain) in enumerate(xs):
            vals = _values(_instantiate(domain, subst))
            if not vals:
                return
            subst[name] = vals[(i+j) % len(vals)]
        yield subst


def _witnessed(session, imports, goal, witness, proofs):
    attempts = (witness,) if witness is not None else proofs
    return any(session.check(imports, goal, p) for p in attempts)


def _relation_operands(text):
    """Recognize the planner's elaborated binary comparisons and surface syntax."""
    text = _strip(text)
    terms = tuple(_split(text))
    names = {"@Eq": "=", "@LE.le": "≤", "@LT.lt": "<", "@GE.ge": "≥", "@GT.gt": ">"}
    if terms and terms[0] in names:
        return names[terms[0]], *map(_strip, terms[-2:])
    for symbol in ("=", "≤", "<", "≥", ">"):
        args = _relation(text, symbol)
        if args:
            return symbol, *map(_strip, args)
    raise ValueError("unsupported relation")


def _positive_samples(xs):
    # Distinct from the bounded source-refutation tape. No endpoint statement
    # is instantiated or solved here, only the schema's operand obligations.
    if not xs:
        yield ()
        return
    for i in range(6):
        values = {}
        for j, (name, domain) in enumerate(xs):
            ty = _instantiate(domain, values)
            choices = _values(ty)
            if not choices:
                return
            if choices == _CONSTRUCTORS["Fin"]:
                choices = ("⟨0, by decide⟩", "⟨1, by decide⟩")
            # Include both a diagonal base case and off-diagonal tuples.
            values[name] = choices[(i + j if i else 0) % len(choices)]
        yield tuple(values.values())


def _exists(mapping, session, xs, body, witness=None, *, independent=False):
    """Require positive kernel evidence. The witness search may abstain."""
    samples = tuple(dict.fromkeys(_positive_samples(xs)))
    if independent:
        # Each operand has a separate telescope. Never even propose an
        # assignment evaluating both sides at a shared argument tuple.
        if not xs:
            return False
        copies = []
        operands = _relation_operands(_spine(mapping.target)[1])[1:]
        for side, operand in zip(("left", "right"), operands, strict=True):
            subst = {name: f"arg{side}{i}" for i, (name, _) in enumerate(xs)}
            copies.extend((subst[n], _instantiate(d, subst)) for n, d in xs)
            body = body.replace(f"{{{side}}}", _instantiate(operand, subst))
        xs = copies
        samples = (a + b for a, b in permutations(samples, 2))
    proofs = ("⟨" + ", ".join((*s, "by decide")) + "⟩" if s else "by decide"
              for s in samples)
    return _witnessed(session, mapping.imports, _close(xs, body, "∃"), witness, proofs)


def _proper_slice(mapping, session, xs, body, witness):
    """An omitted argument must change an actual operand, not just its syntax."""
    intro, _, app = mapping.proof.partition("=>")
    bound = intro.split()[2:]
    head, *args = _split(app.strip().removeprefix("@"))
    if head != "hB" or len(args) > len(xs):
        return False
    retained = {}
    for arg, (name, domain) in zip(args, xs):
        if arg in bound and arg not in retained:
            retained[arg] = name
            continue
        fixed = _instantiate(arg, retained)
        if witness is not None and not session.check(
                mapping.imports, f"∃ (omitted : {domain}), omitted ≠ ({fixed})", witness):
            return False
        for operand in _relation_operands(body)[1:]:
            changed = _instantiate(operand, {name: f"({fixed})"})
            if changed != operand and _exists(
                    mapping, session, xs,
                    f"{name} ≠ ({fixed}) ∧ ({operand}) ≠ ({changed})"):
                return True
        return False
    return False


def _entails(mapping, session, xs, premise, conclusion):
    """A constructive reverse proof vetoes an otherwise admissible schema."""
    goal = _close(xs, f"({premise}) → ({conclusion})")
    # These explicit proofs also work when the automation would import
    # axioms disallowed by the solution-free worker.
    intro = " ".join([n for n, _ in xs] + ["hLocal"])
    proof = (f"by intro {intro}; solve | exact hLocal | exact Eq.symm hLocal "
             "| exact Nat.le_of_eq hLocal | exact Nat.le_of_eq (Eq.symm hLocal) "
             "| exact Nat.eq_zero_of_le_zero hLocal | exact Nat.le_of_not_lt hLocal "
             "| exact Nat.lt_of_not_ge hLocal | exact Nat.zero_le _ "
             "| exact Nat.le_antisymm hLocal (Nat.sub_le _ _) "
             "| exact Nat.le_antisymm hLocal (Nat.pred_le _) "
             "| exact Nat.le_trans hLocal (by decide) | exact Nat.le_trans (by decide) hLocal "
             "| exact Nat.le_trans (Nat.le_of_not_lt hLocal) (by decide) "
             "| exact Nat.le_trans (by decide) (Nat.le_of_not_lt hLocal) | rfl | decide "
             "| rw [hLocal] | rw [hLocal]; decide | rw [← hLocal]; decide")
    return any(session.check(mapping.imports, goal, p)
               for p in (proof, "by intros; omega", "by decide"))


def _proper_guard(mapping, session, witness):
    xs, body = _spine(mapping.source)
    guard, *rest = _split(body, "→")
    if not rest:
        return False
    conclusion = " → ".join(rest)
    # Normalize flipped syntax before testing complementary order partitions.
    def order(expr):
        op, a, b = _relation_operands(expr)
        return ({"≥": "≤", ">": "<"}[op], b, a) if op in ("≥", ">") else (op, a, b)

    op, a, b = order(guard)
    reverse, c, d = order(conclusion)
    if {op, reverse} == {"<", "≤"} and (a, b) == (d, c):
        return False
    return (_exists(mapping, session, xs, f"¬ ({guard})", witness)
            and _exists(mapping, session, xs, guard)
            and not _entails(mapping, session, xs, f"¬ ({guard})", conclusion))


def _proper_projection(mapping, session, xs, body):
    a, b = _relation(body, "∧")
    omit, keep = (b, a) if mapping.rule_kind == "CONJ_PROJ_LEFT" else (a, b)
    omitted = session.canonical(mapping.imports, _close(xs, omit))
    if (not omitted or omitted == session.canonical(mapping.imports, _close(xs, keep))
            or omitted == session.canonical(mapping.imports, _close(xs, "True"))):
        return False
    op, x, y = _relation_operands(keep)
    other, u, v = _relation_operands(omit)
    if op == "=" and other in ("=", "≤", "≥"):
        if (u, v) in ((x, y), (y, x)):
            return False
        # Shared application prefixes allow congrArg to recover the omitted
        # relation, including the case of symmetric equality.
        lhs, rhs = list(_split(u)), list(_split(v))
        if (lhs and rhs and lhs[:-1] == rhs[:-1]
                and (_strip(lhs[-1]), _strip(rhs[-1])) in ((x, y), (y, x))):
            return False
    return not _entails(mapping, session, xs, keep, omit)


def _proper_order(mapping, session, xs, body):
    a, b = _relation(body, "=")
    # Eq.symm determines which operand is the upper bound in the source.
    flipped = "Eq.symm" in mapping.proof
    if flipped:
        a, b = b, a
    goal = _close(xs, f"({a} : Nat) = ({b} : Nat)")
    same = _close(xs, f"({a} : Nat) = ({a} : Nat)")
    canonical = session.canonical(mapping.imports, goal)
    reflexive = session.canonical(mapping.imports, same)
    overlap = "({right}) < ({left})" if flipped else "({left}) < ({right})"
    return bool(canonical and reflexive and canonical != reflexive
                and not session.check(mapping.imports, f"({goal}) = ({same})", "rfl")
                and _exists(mapping, session, xs, f"0 < ({b} : Nat)")
                and _exists(mapping, session, xs, overlap, independent=True)
                and not _entails(mapping, session, xs, f"({a}) ≤ ({b})", f"({a}) = ({b})"))


def _proper_congruence(mapping, session, xs):
    match = re.search(
        r"\bcongrArg\s+(Nat\.pred|(?:Batteries\.AssocList|List)\.length)\b", mapping.proof)
    if not match:
        return False
    f = match[1]
    return _exists(mapping, session, xs,
                   "({left}) ≠ ({right}) ∧ " + f"{f} ({{left}}) = {f} ({{right}})",
                   independent=True)


def verify_structural_properness(mapping, session, *, properness_witness=None) -> tuple[bool, str]:
    """Check the actual positive application independently of either denial."""
    if type(mapping) is not BatteriesPositiveMap or not mapping.verify(session.archive):
        return False, "INVALID_POSITIVE_MAP"
    rule = mapping.rule_kind
    try:
        xs, body = _spine(mapping.target)
        if rule == "UNIV_SPECIALIZE":
            valid = _proper_slice(mapping, session, xs, body, properness_witness)
        elif rule == "GUARD_DROP":
            valid = _proper_guard(mapping, session, properness_witness)
        elif rule in ("CONJ_PROJ_LEFT", "CONJ_PROJ_RIGHT"):
            valid = _proper_projection(mapping, session, xs, body)
        elif rule == "EQ_TO_LE":
            valid = _proper_order(mapping, session, xs, body)
        else:
            valid = rule == "CONGR_ARG" and _proper_congruence(mapping, session, xs)
    except (TypeError, ValueError, IndexError):
        return False, "UNSUPPORTED_SCHEMA"
    return (True, "PROPER") if valid else (False, "PROPERNESS_UNPROVED")


def _neighbors(demand):
    """Generate the other end of each structural rule for an indexed join."""
    xs, body = _spine(demand.claim)
    names = [x for x, _ in xs]
    params = " ".join(names)
    h = f"(hB {params})" if xs else "hB"
    start = f"fun hB {params} => "
    for i, (name, dom) in enumerate(xs):
        for arg in _values(dom):
            others = xs[:i] + xs[i+1:]
            args = names[:i] + [arg] + names[i+1:]
            instance = _instantiate(_close(others, body), {name: arg})
            proof = f"fun hB {' '.join(x for x, _ in others)} => hB {' '.join(args)}"
            yield False, "UNIV_SPECIALIZE", instance, proof
    guard = _relation(body, "→")
    if guard:
        yield True, "GUARD_DROP", _close(xs, guard[1]), f"fun hB {params} _ => hB {params}"
    conj = _relation(body, "∧")
    if conj:
        for side, term in zip(("LEFT", "RIGHT"), conj, strict=True):
            yield False, f"CONJ_PROJ_{side}", _close(xs, term), start + f"And.{side.lower()} {h}"
    equality = _relation(body, "=")
    if equality:
        a, b = equality
        for term, leaf in ((f"({a}) ≤ ({b})", h), (f"({b}) ≤ ({a})", f"(Eq.symm {h})")):
            yield False, "EQ_TO_LE", _close(xs, term), start + f"Nat.le_of_eq {leaf}"
        for op in ("Nat.pred", "List.length", "Batteries.AssocList.length"):
            term = f"{op} ({a}) = {op} ({b})"
            yield False, "CONGR_ARG", _close(xs, term), start + f"congrArg {op} {h}"


def _authentic(demand, session):
    return (_origin_matches(demand.origin, demand.theorem)
            and validate_semantic_fidelity(demand.theorem, demand.trace, demand.claim, session)
            and demand.key == _key(session, demand.trace.proper_imports, demand.claim))


def _scope(demand):
    o = demand.origin
    return o.group, o.split, o.stream_kind, demand.trace.proper_imports


def candidate_counts(inventory):
    counts = Counter((d.origin.group, rule) for d in inventory for _, rule, _, _ in _neighbors(d))
    return {(family, rule): counts[family, rule]
            for family in inspector._PROPER for rule in BATTERIES_RULES}


def plan_v2_formal_pairs(inventory, session, *, audit=None):
    index = defaultdict(list)
    ordered = sorted(inventory, key=digest)
    for d in ordered:
        if not _authentic(d, session):
            raise ValueError("unreplayable formal inventory")
        index[_scope(d), d.key].append(d)
    pairs, joins = {}, {}
    for d in ordered:
        imports = d.trace.proper_imports
        for reverse, rule, prop, proof in _neighbors(d):
            key = _key(session, imports, prop)
            if not key:
                continue
            for other in index.get((_scope(d), key), ()):
                if d.origin.client == other.origin.client:
                    continue
                a, b = (d, other) if reverse else (other, d)
                mapping = BatteriesPositiveMap(imports, a.claim, b.claim, proof, rule)
                pair = FormalPair(a, b, mapping)
                identity = digest(pair)
                if identity in joins:
                    continue
                accepted, reason = ((False, "IDENTICAL_ENDPOINTS") if key == d.key
                                    else verify_structural_properness(mapping, session))
                joins[identity] = dict(family=a.origin.group, rule_kind=rule, candidate_id=identity,
                                       source_key=a.key, target_key=b.key, proof=proof,
                                       source_origin=a.origin, target_origin=b.origin,
                                       accepted=accepted, rejection_reason=None if accepted else reason)
                if accepted:
                    pairs[identity] = pair
    if audit is not None:
        audit.extend(joins[k] for k in sorted(joins))
    return tuple(pairs[k] for k in sorted(pairs))


def formal_counterexamples(source):
    """A fixed, source-only search for a constructive ground counterexample."""
    xs, body = _spine(source.claim)
    if not xs:
        yield "by decide"
        return
    for subst in _samples(xs):
        instance = _instantiate(body, subst)
        yield f"fun h => (by decide : ¬ ({instance})) (h {' '.join(subst.values())})"


def witness_digest(source, proof_text):
    return digest(("formal_witness", source.key, source.trace.proper_imports, proof_text))


_TOOLCHAIN = digest((maps.lean.COMMIT, {p.name: h for p, h in maps.lean.PINS.items()},
                     maps.BATTERIES_SHA256))


def formal_context(pair, manifest_digest):
    """Both precommitted origins are fixed before the source denial is settled."""
    return digest(("formal-v2", manifest_digest, _TOOLCHAIN, pair))


def _expr_spine(text):
    """Flatten application spines in the pinned worker's Lean.Expr repr."""
    args = []
    tag, *fields = _split(_strip(text))
    while tag == "Lean.Expr.app":
        function, arg = fields
        args.append(arg)
        tag, *fields = _split(_strip(function))
    name = fields[0].removeprefix("`") if tag == "Lean.Expr.const" else None
    return tag, name, fields, tuple(reversed(args))


def _closed_nat(expr):
    """Recognize closed Nat arithmetic without evaluating large powers."""
    tag, name, fields, args = _expr_spine(expr)
    if tag == "Lean.Expr.lit":
        return fields[0].startswith("(Lean.Literal.natVal ")
    if name == "Nat.zero":
        return not args
    if name == "OfNat.ofNat" and len(args) == 3:
        return (_expr_spine(args[0])[1] == "Nat" and _expr_spine(args[1])[0] == "Lean.Expr.lit"
                and _expr_spine(args[2])[1] == "instOfNatNat")
    if name in ("Nat.succ", "Nat.pred"):
        return len(args) == 1 and _closed_nat(args[0])
    if name in ("HAdd.hAdd", "HSub.hSub", "HMul.hMul", "HDiv.hDiv", "HMod.hMod", "HPow.hPow"):
        if (len(args) != 6 or any(_expr_spine(t)[1] != "Nat" for t in args[:3])
                or "Lean.Expr.bvar" in args[3]):
            return False
        args = args[-2:]
    elif name not in ("Nat.add", "Nat.sub", "Nat.mul", "Nat.div", "Nat.mod", "Nat.pow"):
        return False
    return len(args) == 2 and all(_closed_nat(arg) for arg in args)


def _canonicalize_thresholds(expr):
    """Walk the elaborated goal, including implication domains and lambdas."""
    if _closed_nat(expr):
        return "<NAT_CONST>"
    tag, name, fields, args = _expr_spine(expr)
    if tag in ("Lean.Expr.forallE", "Lean.Expr.lam"):
        binder, domain, body, info = fields
        # An implication is a forall over a proposition. Its premise is a
        # cut position, unlike a data binder's type (including its indices).
        domain_tag, predicate, _, _ = _expr_spine(domain)
        if domain_tag == "Lean.Expr.forallE" or predicate in (
                "And", "Or", "Iff", "Not", "Eq", "Ne", "LE.le", "LT.lt", "GE.ge", "GT.gt"):
            domain = _canonicalize_thresholds(domain)
        fields = (binder, domain, _canonicalize_thresholds(body), info)
    elif tag == "Lean.Expr.proj":
        fields[-1] = _canonicalize_thresholds(fields[-1])
    # Keep complete carriers and literal instances of non-Nat types. Preserve
    # explicit size parameters even when introduced implicitly by elaboration.
    if name in ("Vector", "Fin", "OfNat.ofNat"):
        return expr
    sizes = {"Vector": 1, "Fin": 0}
    index = sizes.get(name.partition(".")[0]) if name else None
    return (tag, tuple(fields), tuple(a if i == index else _canonicalize_thresholds(a)
                                    for i, a in enumerate(args)))


def _threshold_shape(demand):
    # The generated proposition (not the original theorem) is the endpoint.
    # Canonicalization has already validated its type and alpha-normalized it.
    normal = maps.canonical_batteries_claim(demand.claim, demand.trace.proper_imports)
    return _canonicalize_thresholds(normal)


def formal_ladder_key(pair):
    """Collapse scalar threshold variants even when both endpoints change."""
    return digest((_threshold_shape(pair.source), _threshold_shape(pair.target), pair.rule))


def v2_formal_target_exclusion(pair, state, witness_id, proof, session, manifest_digest) -> VerifierReceipt | None:
    if type(pair) is not FormalPair:
        return None
    a, b, m = pair.source, pair.target, pair.mapping
    if (a.origin.client == b.origin.client or _scope(a) != _scope(b) or a.key == b.key
            or (m.source, m.target, m.imports) != (a.claim, b.claim, a.trace.proper_imports)
            or not _authentic(a, session) or not _authentic(b, session)
            or not verify_structural_properness(m, session)[0]):
        return None
    receipt = maps.batteries_target_exclusion(m, state, witness_id, proof, session.archive)
    if receipt is None or receipt.context_digest != formal_context(pair, manifest_digest):
        return None
    endpoints = []
    for demand in (a, b):
        matches = [c for c in state.claims if c.claim_id == maps.claim_id(demand.claim)]
        if len(matches) != 1 or not matches[0].claim_version:
            return None
        endpoints.append((f"claim:{matches[0].claim_id}", matches[0].claim_version))
    dependencies = (*receipt.dependencies, *endpoints)
    if not _live(state, dependencies):
        return None
    application = maps._contravariant_application(m, proof)
    binding = (a.origin, b.origin, a.theorem_type_digest, b.theorem_type_digest, a.key, b.key,
               m.imports, _TOOLCHAIN, pair.rule, pair.proof, dependencies, digest(application),
               receipt.context_digest)
    return replace(receipt, receipt_id=digest(binding), dependencies=dependencies)


def _pointwise_separation(mapping):
    """Align both endpoint predicates on the very same target arguments."""
    xs, target = _spine(mapping.target)
    ys, source = _spine(mapping.source)
    retained = xs
    if mapping.rule_kind == "UNIV_SPECIALIZE":
        # The proof spine binds the remaining parameters in source order.
        # A specialized middle binder can shift every later local ID.
        intro, _, app = mapping.proof.partition("=>")
        bound = intro.split()[2:]
        head, *args = _split(_strip(app).removeprefix("@"))
        if (head != "hB" or len(args) != len(xs) or len(bound) + 1 != len(xs)
                or [arg for arg in args if arg in bound] != bound):
            raise ValueError("ambiguous specialization")
        retained = tuple(x for x, arg in zip(xs, args, strict=True) if arg in bound)
    elif mapping.rule_kind in ("CONJ_PROJ_LEFT", "CONJ_PROJ_RIGHT"):
        left, right = _relation(target, "∧")
        target = right if mapping.rule_kind == "CONJ_PROJ_LEFT" else left
    elif mapping.rule_kind not in ("GUARD_DROP", "EQ_TO_LE", "CONGR_ARG"):
        raise ValueError("unsupported rule")
    # Keep the actual guarded, ordered (including Eq.symm), or wrapped
    # source predicate. Never search independent tuples for its operands.
    subst = {y: x for (y, _), (x, _) in zip(ys, retained, strict=True)}
    body = f"({_instantiate(source, subst)}) ∧ ¬ ({target})"
    return xs, _close(xs, body, "∃")


def certify_instantiated_nonreversibility(pair, session) -> tuple[bool, str, str | None]:
    """Offline auditor gate, invoked only after contravariant receipt replay."""
    mapping = pair.mapping
    try:
        xs, sep_prop = _pointwise_separation(mapping)
    except (IndexError, TypeError, ValueError):
        return False, "", None
    grid = []
    for _, domain in xs:
        values = _values(domain)
        if values == _CONSTRUCTORS["Fin"]:
            values = tuple(f"⟨{i}, by decide⟩" for i in range(3))
        grid.append(values)
    # Search every Nat pair in the fixed constructor set. Higher arities
    # have the same bounded budget and abstain on exhaustion.
    for args in islice(product(*grid), 64):
        proof = "⟨" + ", ".join((*args, "by decide")) + "⟩" if args else "by decide"
        if session.check(mapping.imports, sep_prop, proof):
            return True, sep_prop, proof
    return False, sep_prop, None


def audit_v2_formal_target_exclusion(pair, state, witness_id, proof, session, manifest_digest):
    """Standalone auditor replay awards credit only after both checks succeed."""
    receipt = v2_formal_target_exclusion(pair, state, witness_id, proof, session, manifest_digest)
    if receipt is None or not certify_instantiated_nonreversibility(pair, session)[0]:
        return None
    return receipt


@dataclass(frozen=True)
class FormalTransitionCandidate:
    family: str
    old_prop: str
    new_prop: str
    guard_witness_prop: str
    embedding_proof: str
    old_refutation_proof: str
    new_attainment_proof: str
    guard_witness_proof: str
    is_binary_guard: bool


def _guard_obligation(candidate, imports, session):
    """Derive O4 from the actual guard. Never trust a freestanding existential."""
    xs, body = _spine(candidate.new_prop)
    if type(candidate.is_binary_guard) is not bool or len(xs) != 1 + candidate.is_binary_guard:
        return False
    guard, *rest = _split(body, "→")
    if not rest:
        return False
    old = _close(xs, " → ".join(rest))
    if not session.check(imports, f"({candidate.old_prop}) = ({old})", "rfl"):
        return False
    x, domain = xs[0]
    if candidate.is_binary_guard:
        y, other = xs[1]
        if domain != other or _relation(guard, "="):
            return False
        guarded = f"({guard})"
    else:
        y = "otherPoint"
        if y in candidate.new_prop:
            return False
        guarded = f"({guard}) ∧ ({_instantiate(guard, {x: y})})"
    expected = f"∃ ({x} {y} : {domain}), {guarded} ∧ {x} ≠ {y}"
    return session.check(imports, f"({candidate.guard_witness_prop}) = ({expected})", "rfl")


def _nonidentity_source(theorem, imports, session):
    if session is None or not _authenticated(theorem, session):
        return False
    prop = _render(theorem.expr, {})
    if session.check(imports, prop, "by intros; rfl"):
        return False
    # Some reflexive theorem types are themselves in the M0 quarantine.
    # Compare propositions by kernel definitional equality as a second veto.
    binders, conclusion = _telescope(theorem.expr)
    if _head(conclusion) == "Eq":
        reflexive = _replace_at(theorem.expr, (3,) * len(binders) + (2,), conclusion[2][-2])
        if session.check(imports, f"({prop}) = ({_render(reflexive, {})})", "rfl"):
            return False
    return True


def verify_v2_formal_transition(candidate, imports, session, source_theorem=None) -> dict:
    """Require a proper, nonempty guard and all four zero-axiom proofs."""
    if (type(candidate) is not FormalTransitionCandidate or not maps._proper_imports(imports)
            or type(candidate.family) is not str or candidate.family not in inspector._PROPER
            or tuple(imports) != (inspector._PROPER[candidate.family],)):
        return {"verified": False, "obligations": {}}
    if source_theorem is not None and (
            not _nonidentity_source(source_theorem, imports, session)
            or source_theorem.module != candidate.family or _reserved_candidate(source_theorem) != candidate):
        return {"verified": False, "obligations": {}, "rejection_reason": "INVALID_TRANSITION_SOURCE"}
    c = candidate
    checks = (
        (f"({c.old_prop}) → ({c.new_prop})", c.embedding_proof),
        (f"¬ ({c.old_prop})", c.old_refutation_proof),
        (c.new_prop, c.new_attainment_proof),
        (c.guard_witness_prop, c.guard_witness_proof),
    )
    results = {f"O{i}": session.check(imports, statement, proof)
               for i, (statement, proof) in enumerate(checks, 1)}
    try:
        binding = _guard_obligation(c, imports, session)
    except (TypeError, ValueError, IndexError):
        binding = False
    results["O4"] = results["O4"] and binding
    return dict(verified=all(results.values()), obligations=results, guard_bound=binding,
                imports=imports, toolchain_hash=_TOOLCHAIN, allowed_axioms=[])


def _reserved_candidate(theorem):
    """Require an operator on the actual carrier, beyond a bare equality."""
    binders, conclusion = _telescope(theorem.expr)
    used = _free_vars(conclusion)
    generic = {v for v, d, _ in binders if d == ["sort", "1"]}

    def natural(arg):
        return arg == ["const", "Nat"] or (arg[0] == "var" and arg[1] in generic)

    def structural(node, variable):
        if node[0] != "app" or variable not in _free_vars(node):
            return False
        op = _head(node)
        if op == "Eq" and node[2][-2] == node[2][-1]:
            return False
        if op in ("Eq", "And", "Iff", "Or"):
            return any(structural(arg, variable) for arg in node[2][-2:])
        return op is not None

    for v, domain, prop in binders:
        if prop or v not in used or not structural(conclusion, v):
            continue
        head = _head(domain)
        refutation = None
        if head == "List" and natural(domain[2][0]):
            ty = "List Nat"
            body = "x.tail.length < x.length"
            guard, empty = "x ≠ []", "[]"
            attained = ("fun x h => by cases x with "
                        "| nil => exact (h rfl).elim | cons a xs => exact Nat.lt_succ_self _")
            witness = "⟨[0], [1], by decide, by decide, by decide⟩"
        elif head == "Nat":
            ty = "Nat"
            body = "Nat.pred x < x"
            guard, empty = "x ≠ 0", "0"
            attained = "fun x h => Nat.pred_lt h"
            witness = "⟨1, 2, by decide, by decide, by decide⟩"
        elif head == "Batteries.AssocList" and all(map(natural, domain[2])):
            ty = "Batteries.AssocList Nat Nat"
            body = "Nat.pred x.length < x.length"
            guard, empty = "x ≠ .nil", ".nil"
            attained = ("fun x h => by cases x with "
                        "| nil => exact (h rfl).elim | cons k v xs => exact Nat.lt_succ_self _")
            witness = ("⟨.cons 0 0 .nil, .cons 1 0 (.cons 0 0 .nil), "
                       "fun h => (by decide : (1 : Nat) ≠ 0) (congrArg Batteries.AssocList.length h), "
                       "fun h => (by decide : (2 : Nat) ≠ 0) (congrArg Batteries.AssocList.length h), "
                       "fun h => (by decide : (1 : Nat) ≠ 2) (congrArg Batteries.AssocList.length h)⟩")
        elif head == "Fin" and (domain[2][-1][0] == "var"
                                or inspector._ground_size(domain[2][-1], {}) == 3):
            ty = "Fin 3"
            body = "Nat.pred x.val < x.val"
            guard, empty = "x.val ≠ 0", "⟨0, by decide⟩"
            attained = "fun x h => Nat.pred_lt h"
            witness = "⟨⟨1, by decide⟩, ⟨2, by decide⟩, by decide, by decide, by decide⟩"
        elif (head == "Vector" and natural(domain[2][0]) and
              (domain[2][-1][0] == "var" or inspector._ground_size(domain[2][-1], {}) == 2)):
            ty = "Vector Nat 2"
            body = "x.toList ≠ [0, 0]"
            guard = "x.toList = [0, 1] ∨ x.toList = [1, 0]"
            refutation = "fun h => h ⟨Array.mk [0, 0], rfl⟩ rfl"
            attained = ("fun x h eq => Or.elim h "
                        "(fun e => (by decide : ([0, 1] : List Nat) ≠ [0, 0]) (e.symm.trans eq)) "
                        "(fun e => (by decide : ([1, 0] : List Nat) ≠ [0, 0]) (e.symm.trans eq))")
            witness = ("⟨⟨Array.mk [0, 1], rfl⟩, ⟨Array.mk [1, 0], rfl⟩, Or.inl rfl, Or.inr rfl, "
                       "fun h => (by decide : ([0, 1] : List Nat) ≠ [1, 0]) (congrArg Vector.toList h)⟩")
        elif head == "RBTree.RBNode" and natural(domain[2][0]):
            ty = "RBTree.RBNode Nat"
            body = "x.toList ≠ []"
            guard = "(∃ (n : Nat), x = .node .black .nil n .nil)"
            refutation = "fun h => h .nil rfl"
            attained = "fun x h => by obtain ⟨n, rfl⟩ := h; exact List.cons_ne_nil _ _"
            witness = ("⟨.node .black .nil 0 .nil, .node .black .nil 1 .nil, ⟨0, rfl⟩, ⟨1, rfl⟩, "
                       "fun h => (by decide : ([0] : List Nat) ≠ [1]) (congrArg RBTree.RBNode.toList h)⟩")
        else:
            continue
        second = _instantiate(guard, {"x": "y"})
        return FormalTransitionCandidate(
            theorem.module, f"∀ (x : {ty}), {body}", f"∀ (x : {ty}), {guard} → {body}",
            f"∃ (x y : {ty}), ({guard}) ∧ ({second}) ∧ x ≠ y",
            "fun h x _ => h x", refutation or f"fun h => Nat.lt_irrefl 0 (h {empty})",
            attained, witness, False)
    return None


def formal_transitions(arena, goals, session=None):
    if session is None:
        session = maps._ACTIVE.get()
    result = []
    for item in arena["transition_clients"]:
        group, client = item["group"], item["client"]
        theorem = goals[group, client]
        if (not _authenticated(theorem)
                or item["split"] != "Eval" or item["stream_kind"] != "reserved"
                or item["challenge_receipt"] != theorem.receipt
                or (group, client) != (theorem.module, theorem.name)):
            raise ValueError("invalid formal transition origin")
        origin = inspector._Origin(group, "Eval", client, "reserved", item["id"], theorem.receipt)
        imports = (inspector._PROPER[group],)
        candidate = _reserved_candidate(theorem)
        if candidate is not None and _nonidentity_source(theorem, imports, session):
            result.append((origin, imports, candidate))
    return tuple(result)
