"""Auditable proof-state transformations and kernel replay for the formal arena.

The input is the authenticated, scoped Expr tree emitted by the original
inspector. Candidate generation never imports a solution or inspects its proof.
The only joins are between independently replayed client obligations.
"""

from __future__ import annotations

import io
import json
import os
import re
import select
import signal
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from itertools import chain, islice, product, tee, zip_longest
from math import gcd
from pathlib import Path
from types import MappingProxyType

from ..adapters.lean435_verifier import _term
from ..core.engine import _live
from ..core.schema import ContextRecord, EvidenceStatus as S, VerifierReceipt, canonical_semantic_hash as digest
from . import k0_3_census as inspector
from . import structural_maps as maps
from .k0_3_census import _free_vars, _head, _telescope, _walk
from .k0_admission import _AUDIT, _BUILD, _exposed_m0_targets, _stage_sources
from .k0_catalog import ARENA_B_CLASSES
from .structural_maps import BATTERIES_RULES, BatteriesPositiveMap


V2_PROPER_IMPORTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "Batteries.Data.Vector.Lemmas": ("Batteries.Data.Vector.Basic",),
    "Batteries.Data.AssocList.Lemmas": ("Batteries.Data.AssocList.Basic", "Batteries.Data.List.Basic"),
    "Batteries.Recycling.RBTree.Lemmas": ("Batteries.Recycling.RBTree.Basic", "Batteries.Recycling.RBTree.Alter"),
    "Batteries.Data.Fin.Lemmas": ("Batteries.Data.Fin.Basic",),
    "Batteries.Data.List.Perm": ("Batteries.Data.List.Basic",),
})
V2_PROPER_IMPORT_SETS = tuple(V2_PROPER_IMPORTS.values())
_V2_ACTIVE = ContextVar("v2_batteries_session", default=None)
_VECTOR = "Batteries.Data.Vector.Lemmas"
_VECTOR_REGRESSION_IMPORTS = (*V2_PROPER_IMPORTS[_VECTOR], "Batteries.Data.Array.Basic")


def is_v2_proper_imports(imports) -> bool:
    if maps._proper_imports(imports):
        return True
    return (type(imports) is tuple and all(type(m) is str for m in imports)
            and len(set(imports)) == len(imports)
            and tuple(m for m in imports if m != "Init") in V2_PROPER_IMPORT_SETS)


def _fin_basic_without_lemmas(src):
    # Fin.Basic re-exports Nat.Lemmas for the bound in mkDivMod. Keep its
    # data and signature, discharging that Prop in Init. Never rewrite the
    # inspector's sources or apply this change to a different release.
    if sha256(src).hexdigest() != "1007958743122baa3bb74a84b9983ebb5f306381e60404d5f20fe82699ba52ac":
        raise ValueError("unexpected Fin.Basic source")
    return src.replace(b"public import Batteries.Data.Nat.Lemmas -- shake: keep", b"public import Init").replace(
        b"Nat.mul_add_lt_mul_of_lt_of_lt i.is_lt j.is_lt",
        """by
    apply Nat.lt_of_lt_of_le (Nat.add_lt_add_left j.is_lt (n * i))
    rw [← Nat.mul_succ, Nat.mul_comm]
    exact Nat.mul_le_mul_right n i.is_lt""".encode())


def _v2_prepare_family(release, root, modules: tuple[str, ...], *, vector_regression=False):
    """Stage a single worker's closed, dependency-ordered Batteries sources."""
    forbidden = {c.candidates[0].module for c in ARENA_B_CLASSES}

    def reject_solution(name):
        if name in forbidden or name.endswith((".Lemmas", ".Perm")):
            raise ValueError("solution module in proper import closure")

    if not is_v2_proper_imports(modules):
        if type(modules) is tuple:
            for name in modules:
                if type(name) is str:
                    reject_solution(name)
        raise ValueError("invalid proper imports")
    ordered = {}
    visiting = set()

    def visit(name):
        reject_solution(name)
        if name in ordered:
            return
        if name in visiting:
            raise ValueError("cyclic proper imports")
        visiting.add(name)
        path = name.replace(".", "/") + ".lean"
        src = release.read("batteries-4.35.0/" + path)
        if name == "Batteries.Data.Fin.Basic":
            src = _fin_basic_without_lemmas(src)
        for dep in re.findall(rb"^[ \t]*(?:(?:public|meta|private)[ \t]+)*import[ \t]+"
                              rb"(?:all[ \t]+)?(Batteries\.[\w.]+)",
                              src, re.M):
            visit(dep.decode())
        visiting.remove(name)
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(src)
        ordered[name] = path

    imports = tuple(m for m in modules if m != "Init")
    if vector_regression:
        if imports != V2_PROPER_IMPORTS[_VECTOR]:
            raise ValueError("invalid Vector regression imports")
        imports = _VECTOR_REGRESSION_IMPORTS
    for module in imports:
        visit(module)
    (root / "Header.lean").write_text("prelude\nimport Init\n" + "".join(f"import {m}\n" for m in imports))
    audit, marker, _ = _AUDIT.partition("def sourceOrder")
    if not marker or "[TRUST]" not in audit:
        raise ValueError("missing K0 quarantine")
    script = "import Lean.Elab.Frontend\n" + audit.replace("[TRUST]", "([] : List Name)") + maps._CHECKER
    (root / "Check.lean").write_text(script)
    return ("cp -R /src/. .\n" + "".join(f"lean -j1 -o {p[:-5]}.olean {p} >&2\n" for p in ordered.values())
            + 'exec lean -j1 --run Check.lean "$@"\n')


@contextmanager
def _v2_family_worker(release, modules, *, vector_regression=False):
    lean = maps.lean
    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile() as errors:
        build = _v2_prepare_family(release, Path(temp), modules, vector_regression=vector_regression)
        command = (*lean._BASE, *lean._TOOLS, "--ro-bind", temp, "/src", "--remount-ro", "/",
                   "--", "/bin/sh", "-ec", build, "check", *sorted(_exposed_m0_targets()))
        with subprocess.Popen(command, env={}, start_new_session=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=errors) as worker:
            def response(choices, timeout, *, canonical=False):
                if not select.select([worker.stdout], [], [], timeout)[0]:
                    raise RuntimeError("Lean check timed out")
                line = worker.stdout.readline().strip()
                if canonical and line.startswith(b"EXPR "):
                    return json.loads(line[5:])
                if line not in choices:
                    errors.seek(0)
                    raise RuntimeError(f"Batteries driver failed: {line!r} {errors.read(1024)!r}")
                return line

            def check(source):
                if vector_regression and source[0] != "canonical":
                    raise ValueError("type-only worker")
                worker.stdin.write(json.dumps(source, ensure_ascii=False).encode() + b"\n")
                worker.stdin.flush()
                if source[0] == "canonical":
                    result = response((b"REJECT",), lean.WALL_CAP, canonical=True)
                    return None if result == b"REJECT" else result
                return response((b"PASS", b"REJECT"), lean.WALL_CAP) == b"PASS"

            try:
                response((b"READY",), 60)
                yield check
            finally:
                if worker.poll() is None:
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


def _canonical_type(worker, statement):
    # Keep the expression in the type. A definition body may lift a
    # literal's size proof into a fresh, request-local declaration.
    source = f"theorem Submitted (_ : (\n{statement}\n)) : True := True.intro\n"
    return worker(("canonical", source))


class _VectorRegressionTypes:
    """Private scan loop types require Array.Basic. Never offer it to a proof worker."""

    def __init__(self, worker):
        self._worker = worker

    def canonical(self, imports, statement):
        if imports != V2_PROPER_IMPORTS[_VECTOR] or type(statement) is not str or not _term(statement):
            return None
        return _canonical_type(self._worker, statement)


class _V2BatteriesSession:
    def __init__(self, stack, archive, release):
        self._stack, self.archive, self._release = stack, archive, release
        self._workers = {}
        self._results = {}

    def _worker(self, imports):
        modules = tuple(m for m in imports if m != "Init")
        if modules not in self._workers:
            worker = _v2_family_worker(self._release, modules or ("Init",))
            self._workers[modules] = self._stack.enter_context(worker)
        return self._workers[modules]

    def prepare(self):
        """Start and qualify every canonical worker before reservation."""
        for imports in V2_PROPER_IMPORT_SETS:
            if not self.check(imports, "True", "True.intro"):
                raise ValueError("proper-import worker failed readiness check")

    def canonical(self, imports, statement):
        """Serialize a kernel-checked Prop, without a proof or search attempt."""
        if not is_v2_proper_imports(imports) or type(statement) is not str or not _term(statement):
            return None
        key = imports, statement
        if key not in self._results:
            self._results[key] = _canonical_type(self._worker(imports), statement)
        return self._results[key]

    def check(self, imports, statement, proof, *, positive=False):
        if not is_v2_proper_imports(imports) or not all(type(s) is str and _term(s) for s in (statement, proof)):
            return False
        if positive and positive not in BATTERIES_RULES:
            return False
        key = imports, statement, proof, positive
        if key not in self._results:
            source = (f"theorem Submitted : ({statement}) := (\n{proof}\n)\n"
                      f"theorem Replayed : ({statement}) := @Submitted\n")
            self._results[key] = self._worker(imports)((positive or "check", source))
        return self._results[key]


@contextmanager
def v2_batteries_session(archive):
    """Use verified bytes and family-private tmpfs snapshots for one run."""
    archive = Path(archive).resolve()
    active = _V2_ACTIVE.get()
    if active is not None and active.archive == archive:
        yield active
        return
    data = archive.read_bytes()
    if sha256(data).hexdigest() != maps.BATTERIES_SHA256:
        raise ValueError("unexpected Batteries archive")
    maps._qualify()
    with zipfile.ZipFile(io.BytesIO(data)) as release, ExitStack() as stack:
        session = _V2BatteriesSession(stack, archive, release)
        token = _V2_ACTIVE.set(session)
        try:
            yield session
        finally:
            _V2_ACTIVE.reset(token)


def v2_canonical_batteries_claim(statement: str, imports=None, session=None) -> str:
    if imports is not None and not is_v2_proper_imports(imports):
        raise ValueError("invalid proper imports")
    if session is None:
        session = _V2_ACTIVE.get()
    if session is None:
        return maps.canonical_batteries_claim(statement, imports)
    choices = (imports,) if imports is not None else V2_PROPER_IMPORT_SETS
    for modules in choices:
        if normal := session.canonical(modules, statement):
            return normal
    raise ValueError("unable to elaborate proposition in proper imports")


def _v2_kernel_check(archive, imports, statement, proof, *, positive=False):
    if not is_v2_proper_imports(imports):
        return False
    if archive is None:
        return maps._kernel_check(archive, imports, statement, proof, positive=positive)
    try:
        with v2_batteries_session(archive) as session:
            return session.check(imports, statement, proof, positive=positive)
    except (ValueError, TypeError, FileNotFoundError):
        return False
    except (OSError, RuntimeError):
        # Abort a live census on infrastructure failure. A standalone
        # verifier without its archive, toolchain or sandbox cannot certify.
        if _V2_ACTIVE.get() is not None:
            raise
        return False


def v2_verify_batteries_map(mapping: BatteriesPositiveMap, archive) -> bool:
    return (type(mapping) is BatteriesPositiveMap and is_v2_proper_imports(mapping.imports)
            and maps._batteries_prop(mapping.source) and maps._batteries_prop(mapping.target)
            and maps._positive_batteries(mapping.proof, mapping.rule_kind)
            and _v2_kernel_check(archive, mapping.imports, mapping.implication, mapping.proof,
                                 positive=mapping.rule_kind))


def v2_batteries_source_refutation(imports, source, witness, context_digest, archive) -> VerifierReceipt | None:
    if (not maps._batteries_prop(source) or type(witness) is not str or not _term(witness)
            or type(context_digest) is not str or not context_digest
            or not _v2_kernel_check(archive, imports, f"¬ ({source})", witness)):
        return None
    receipt_id = digest((maps.BATTERIES_SHA256, imports, source, witness, context_digest))
    return VerifierReceipt(receipt_id, maps.claim_id(source), context_digest, S.T_MINUS_C0, verified=True)


def v2_batteries_target_exclusion(mapping, state, witness_id, witness, archive) -> VerifierReceipt | None:
    """Use a live ¬A to discharge ¬B. The map receives no negative evidence."""
    if not v2_verify_batteries_map(mapping, archive):
        return None
    source = next((e for e in state.evidence if e.evidence_id == witness_id), None)
    a, b = mapping.source, mapping.target
    if (not source or source.status != S.T_MINUS_C0 or source.claim_id != maps.claim_id(a)
            or not all(any(c.claim_id == maps.claim_id(q) and
                           ContextRecord(c.context_id, source.context_digest) in state.contexts
                           for c in state.claims) for q in (a, b))):
        return None
    dependencies = ((source.evidence_id, source.version),)
    if not _live(state, dependencies):
        return None
    receipt = v2_batteries_source_refutation(mapping.imports, a, witness, source.context_digest, archive)
    if receipt is None or source.receipt != receipt:
        return None
    application = maps._contravariant_application(mapping, witness)
    if not _v2_kernel_check(archive, mapping.imports, f"¬ ({b})", application):
        return None
    return VerifierReceipt(
        digest((maps.BATTERIES_SHA256, mapping)), maps.claim_id(b), source.context_digest,
        S.T_MINUS_C0, verified=True, dependencies=dependencies, witness_id=witness_id,
        translation_checked=True, entailment_checked=True, neg_rechecked=True,
        direction="TARGET_IMPLIES_SOURCE",
    )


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


def inspect_types(session, details, *, all_splits=False):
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
        names = [n for n, split in detail["bundles"] if all_splits or split in ("D1", "D2", "Eval")]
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
        if term.startswith("[mdata ") and term.endswith("]") and len(tuple(_split(term))) == 1:
            # Expr.dbgToString prints e.g. ([mdata borrowed:1 Nat]).
            # Only unwrap metadata nodes, never instance binders [i : T].
            _, *parts = _split(term[1:-1])
            for i, token in enumerate(parts):
                if not re.fullmatch(r"[\w.']+:[^\s\[\]]+", token):
                    return parse(" ".join(parts[i:]), scope, depth)
            raise ValueError("missing metadata payload")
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
                # Lean prints strict implicit binders with double braces.
                if group.startswith("{{") and group.endswith("}}"):
                    group = group[1:-1]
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
        if (type(t) is not _Theorem or t.module not in V2_PROPER_IMPORTS or not t.receipt
                or type(t.type_text) is not str or digest(t.type_text) != t.digest
                or t.ast_digest != digest((t.module, t.name, t.receipt, t.digest, t.expr))):
            return False
        original = _type_proposition(t.type_text)
        replay = _render(t.expr, {})
        if original != replay:
            return False
        if session is None:
            return True
        imports = V2_PROPER_IMPORTS[t.module]
        expected = session.canonical(imports, _type_proposition(t.type_text, prefix="arg"))
        return bool(expected) and expected == session.canonical(imports, replay)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def verify_v2_arena_b_type_compatibility(session, details) -> dict[str, int]:
    """Authenticate the full roster, including type-only Cal and Regression entries."""
    details = tuple(details)
    goals = inspect_types(session, details, all_splits=True)
    counts = Counter()
    with ExitStack() as stack:
        regression = None
        for detail in details:
            module = detail["module"]
            for name, split in detail["bundles"]:
                worker = session
                if module == _VECTOR and split == "Regression":
                    if regression is None:
                        checker = _v2_family_worker(session._release, V2_PROPER_IMPORTS[_VECTOR],
                                                    vector_regression=True)
                        regression = _VectorRegressionTypes(stack.enter_context(checker))
                    worker = regression
                theorem = goals.get((module, name))
                if (not _authenticated(theorem, worker) or (theorem.module, theorem.name) != (module, name)):
                    raise ValueError("theorem provenance mismatch")
                counts[module] += 1
    return dict(counts)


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
    imports = V2_PROPER_IMPORTS[theorem.module]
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
                and bool(v2_canonical_batteries_claim(claim_prop, trace.proper_imports, session)))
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
        if key and validate_client_demand(theorem_ast, trace, prop, session):
            seen.add(prop)
            yield FormalDemand(origin, prop, trace, key, theorem_ast)


def formal_inventory(arena, goals, session):
    return tuple(demand for origin in inspector._clients(arena)
                 for demand in derive_authentic_subgoals(goals[origin.group, origin.client], origin, session))


# Read only the closed first-order proof grammar used by the planner. All
# parsed statements and generated proof obligations must also pass Lean.
_STRING_LITERAL = re.compile(r'"(?:[^"\\]|\\.)*"')


def _mask_strings(text):
    """Ignore delimiters in quoted literals without moving the token boundaries."""
    return _STRING_LITERAL.sub(lambda m: "_" * len(m[0]), text) if '"' in text else text


def _split(text, sep=None):
    depth = 0
    start = 0
    for i, ch in enumerate(_mask_strings(text)):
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
        for i, ch in enumerate(_mask_strings(text)):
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


def _positive_samples(xs):
    # Only the abstract carrier obligation uses this constructor tape.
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


def _exists(imports, session, xs, body, witness=None):
    """Check the specialization carrier without access to either endpoint."""
    goal = _close(xs, body, "∃")
    if witness is not None:
        return session.check(imports, goal, witness)
    proofs = ("⟨" + ", ".join((*s, "by decide")) + "⟩" if s else "by decide"
              for s in dict.fromkeys(_positive_samples(xs)))
    return any(session.check(imports, goal, p) for p in proofs)


def _specialized_index(mapping, xs):
    """Locate the single dropped binder from the verified application spine."""
    intro, _, app = mapping.proof.partition("=>")
    bound = intro.split()[2:]
    head, *args = _split(_strip(app).removeprefix("@"))
    if (head != "hB" or len(args) != len(xs) or len(bound) + 1 != len(xs)
            or [arg for arg in args if arg in bound] != bound):
        raise ValueError("ambiguous specialization")
    return next(i for i, arg in enumerate(args) if arg not in bound)


def _proper_slice(mapping, session, witness):
    # The kernel's positive spine checks free occurrence under binders.
    # Also require occurrence in the body, beyond any dependent domains.
    xs, body = _spine(mapping.target)
    name, domain = xs[_specialized_index(mapping, xs)]
    return (name in re.findall(maps._IDENT, body)
            and _exists(mapping.imports, session, (("u", domain), ("v", domain)), "u ≠ v", witness))


def _proper_guard(mapping, session, witness):
    """Compare guard structure only. Phase 3 proves separation after receipt replay."""
    xs, body = _spine(mapping.source)
    guard, *rest = _split(body, "→")
    equality = _relation(guard, "=")
    if (witness is not None or not rest or _strip(guard) in ("True", "False")
            or equality and _strip(equality[0]) == _strip(equality[1])):
        return False
    premise, *excluded = (session.canonical(mapping.imports, _close(xs, term))
                          for term in (guard, "True", "False", " → ".join(rest)))
    if not premise or not all(excluded) or premise in excluded:
        return False
    # Reject the empty Nat interval x < 0 syntactically, without probing x.
    name, args = _predicate_spine(premise)
    return not (name == "LT.lt" and _expr_spine(args[0])[1] == "Nat" and _order_term(args[-1]) == "0")


def _proper_projection(mapping, session):
    xs, body = _spine(mapping.target)
    a, b = _relation(body, "∧")
    omit, keep = (b, a) if mapping.rule_kind == "CONJ_PROJ_LEFT" else (a, b)
    # Keep the same binder positions in both conjuncts. Canonicalizing the
    # universal closures independently would merge x ≤ y with y ≤ x here,
    # suppressing a valid denial before the quantified reverse audit.
    omitted, kept, truth = (session.canonical(mapping.imports, f"({_close(xs, p)}) = True")
                            for p in (omit, keep, "True"))
    return bool(omitted and kept and truth and omitted not in (kept, truth))


def _predicate_spine(expr):
    tag, name, fields, args = _expr_spine(expr)
    while tag == "Lean.Expr.forallE":
        tag, name, fields, args = _expr_spine(fields[2])
    return name, args


def _canonical_equality(mapping, session):
    """Read the carrier and terms from the kernel's proof-free serialization."""
    expr = session.canonical(mapping.imports, mapping.target)
    if not expr:
        raise ValueError("unavailable equality")
    name, args = _predicate_spine(expr)
    if name != "Eq" or len(args) != 3:
        raise ValueError("expected equality")
    return args


def _kernel_constant(expr, expected, arguments=()):
    """Match a monomorphic constant with exactly the specified arguments."""
    _, name, fields, args = _expr_spine(expr)
    return name == expected and fields[-1] == "[]" and args == arguments


def _standard_nat_literal(params):
    return (len(params) == 3 and _kernel_constant(params[0], "Nat")
            and _kernel_constant(params[2], "instOfNatNat", (params[1],)))


def _order_term(expr):
    """Recognize literal zero and peel neutral syntax without solving any goal."""
    tag, name, fields, args = _expr_spine(expr)
    if name == "Nat.zero" or (tag == "Lean.Expr.lit" and fields == ["(Lean.Literal.natVal 0)"]):
        return "0"
    if name == "OfNat.ofNat" and _standard_nat_literal(args):
        return _order_term(args[1])
    if name == "id":
        return _order_term(args[-1])
    if name in ("HAdd.hAdd", "Nat.add") and _order_term(args[-1]) == "0":
        return _order_term(args[-2])
    return expr


def _proper_order(mapping, session):
    carrier, a, b = _canonical_equality(mapping, session)
    if "Eq.symm" in mapping.proof:
        a, b = b, a
    lower, upper = _order_term(a), _order_term(b)
    return _expr_spine(carrier)[1] == "Nat" and lower != upper and upper != "0"


def _proper_congruence(mapping, session):
    match = re.search(
        r"\bcongrArg\s+(Nat\.pred|(?:Batteries\.AssocList|List)\.length)\b", mapping.proof)
    if not match:
        return False
    f = match[1]
    # Only the abstract wrapper and its input type enter the collision proof.
    if f == "Nat.pred":
        domain, proof = "Nat", "⟨0, 1, by decide⟩"
    else:
        carrier, _, _ = _canonical_equality(mapping, session)
        _, head, _, params = _expr_spine(carrier)
        types = [_expr_spine(p)[1] for p in params]
        if head != f.removesuffix(".length") or any(t not in ("Nat", "Bool") for t in types):
            return False
        domain = " ".join([head, *types])
        u, v = ("0", "1") if types[0] == "Nat" else ("false", "true")
        if head == "List":
            proof = f"⟨[{u}], [{v}], by decide⟩"
        else:
            proof = (f"⟨.cons {u} default .nil, .cons {v} default .nil, "
                     f"fun h => (by decide : ({u} : {types[0]}) ≠ {v}) "
                     "(Batteries.AssocList.cons.inj h).1, rfl⟩")
    goal = f"∃ (u v : {domain}), u ≠ v ∧ {f} u = {f} v"
    return session.check(mapping.imports, goal, proof)


def verify_structural_properness(mapping, session, *, properness_witness=None) -> tuple[bool, str]:
    """Check the actual positive application independently of either denial."""
    if not v2_verify_batteries_map(mapping, session.archive):
        return False, "INVALID_POSITIVE_MAP"
    rule = mapping.rule_kind
    try:
        if rule == "UNIV_SPECIALIZE":
            valid = _proper_slice(mapping, session, properness_witness)
        elif rule == "GUARD_DROP":
            valid = _proper_guard(mapping, session, properness_witness)
        elif rule in ("CONJ_PROJ_LEFT", "CONJ_PROJ_RIGHT"):
            valid = _proper_projection(mapping, session)
        elif rule == "EQ_TO_LE":
            valid = _proper_order(mapping, session)
        else:
            valid = rule == "CONGR_ARG" and _proper_congruence(mapping, session)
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
            for family in V2_PROPER_IMPORTS for rule in BATTERIES_RULES}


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


def _loose_bvars(expr, depth=0):
    """Yield free de Bruijn indices relative to the root of this subtree."""
    if "Lean.Expr.bvar" not in expr:
        return
    tag, _, fields, args = _expr_spine(expr)
    if tag == "Lean.Expr.bvar" and int(fields[0]) >= depth:
        yield int(fields[0]) - depth
    if tag in ("Lean.Expr.forallE", "Lean.Expr.lam"):
        yield from _loose_bvars(fields[1], depth)
        yield from _loose_bvars(fields[2], depth + 1)
    elif tag == "Lean.Expr.letE":
        yield from _loose_bvars(fields[1], depth)
        yield from _loose_bvars(fields[2], depth)
        yield from _loose_bvars(fields[3], depth + 1)
    elif tag in ("Lean.Expr.proj", "Lean.Expr.mdata"):
        yield from _loose_bvars(fields[-1], depth)
    for arg in args:
        yield from _loose_bvars(arg, depth)


def _closed_expr(expr, depth=0):
    return next(_loose_bvars(expr, depth), None) is None


def _constant_signature(name, imports, levels=()):
    """Ask the proof-free worker for the type of a bare constant, with no client operands."""
    if not re.fullmatch(r"[\w.']+", name):
        return None
    # The first implicit argument of Eq is the exact inferred type. The
    # worker caches this declaration-only query in its proper import session.
    # Use the occurrence's actual universes when classifying Sort 0 positions.
    suffix = ".{" + ",".join(str(_level_source(u)) for u in levels) + "}" if levels else ""
    term = f"(@_root_.{name}{suffix})"
    try:
        reflected = v2_canonical_batteries_claim(f"@Eq _ {term} {term}", imports)
    except ValueError:
        return None
    _, head, _, args = _expr_spine(reflected)
    return args[0] if head == "Eq" and len(args) == 3 else None


# Keep the supplied Nat positions even when the result is still a function.
_PARTIAL_APPLICATION = object()


def _nat_positions(signature, args):
    """Read Nat domains and the result of a possibly polymorphic application."""
    def resolve(typ, supplied):
        tag, name, fields, params = _expr_spine(typ)
        # A type argument can itself be a function. Follow only earlier binders.
        while tag == "Lean.Expr.bvar" and not params and int(fields[0]) < supplied:
            supplied -= 1 + int(fields[0])
            tag, name, fields, params = _expr_spine(args[supplied])
        return tag, name, fields

    positions = set()
    for i in range(len(args)):
        tag, _, fields = resolve(signature, i)
        if tag != "Lean.Expr.forallE":
            return positions, False
        if resolve(fields[1], i)[1] == "Nat":
            positions.add(i)
        signature = fields[2]
    tag, name, _ = resolve(signature, len(args))
    if tag == "Lean.Expr.forallE":
        return positions, _PARTIAL_APPLICATION
    return positions, name == "Nat"


# At full arity the last two arguments are operands. Pow has a
# separate exponent type, even in its non-heterogeneous spelling.
_NAT_BINARY = {
    name: (arity, head)
    for head, aliases in {
        "<NAT_ADD>": ("Nat.add", "Add.add", "HAdd.hAdd"),
        "<NAT_SUB>": ("Nat.sub", "Sub.sub", "HSub.hSub"),
        "<NAT_MUL>": ("Nat.mul", "Mul.mul", "HMul.hMul"),
        "<NAT_DIV>": ("Nat.div", "Div.div", "HDiv.hDiv"),
        "<NAT_MOD>": ("Nat.mod", "Mod.mod", "HMod.hMod"),
        "<NAT_POW>": ("Nat.pow", "Pow.pow", "HPow.hPow"),
        "<NAT_MAX>": ("Nat.max", "Max.max"),
        "<NAT_MIN>": ("Nat.min", "Min.min"),
        "<NAT_GCD>": ("Nat.gcd",),
        "<NAT_LCM>": ("Nat.lcm",),
        "<NAT_SHL>": ("Nat.shiftLeft", "ShiftLeft.shiftLeft", "HShiftLeft.hShiftLeft"),
        "<NAT_SHR>": ("Nat.shiftRight", "ShiftRight.shiftRight", "HShiftRight.hShiftRight"),
        "<NAT_AND>": ("Nat.land", "AndOp.and", "HAnd.hAnd"),
        "<NAT_OR>": ("Nat.lor", "OrOp.or", "HOr.hOr"),
        "<NAT_XOR>": ("Nat.xor", "XorOp.xor", "HXor.hXor"),
    }.items()
    for arity, name in zip((2, 5 if head == "<NAT_POW>" else 4, 6), aliases)
}
_NAT_DIRECT = {head: name for name, (arity, head) in _NAT_BINARY.items() if arity == 2}
_NAT_ORDER_INSTANCES = {
    "LE.le": "instLENat", "GE.ge": "instLENat",
    "LT.lt": "instLTNat", "GT.gt": "instLTNat",
}
_NAT_RELATIONS = {
    "Eq": (3, "<NAT_EQ>"), "Ne": (3, "<NAT_NE>"),
    "Nat.le": (2, "<NAT_LE>"), "LE.le": (4, "<NAT_LE>"), "GE.ge": (4, "<NAT_LE>"),
    "Nat.lt": (2, "<NAT_LT>"), "LT.lt": (4, "<NAT_LT>"), "GT.gt": (4, "<NAT_LT>"),
}
_NAT_BOOL_COMPARISONS = {
    "Nat.ble": (2, "<NAT_BLE>"), "Nat.blt": (2, "<NAT_BLT>"), "Nat.beq": (2, "<NAT_BEQ>"),
}
_NAT_ARITIES = {name: arity for ops in (_NAT_BINARY, _NAT_RELATIONS, _NAT_BOOL_COMPARISONS)
                for name, (arity, _) in ops.items()} | {"Nat.succ": 1, "Nat.pred": 1}
_SIZE_INDICES = {"Vector": 1, "Fin": 0}


def _builtin_nat_positions(name, args):
    """Read Nat inputs and result directly from the elaborated application."""
    def nat(i):
        return _expr_spine(args[i])[1] == "Nat"

    n = len(args)
    arity = _NAT_ARITIES.get(name, 0)
    if n < arity:
        # Only the first operand can be supplied. Its type is either
        # fixed by Nat.* or given by the very first type argument.
        supplied = n > 0 and n == arity - 1 and (arity == 2 or nat(0))
        return ({n - 1} if supplied else set()), False
    if name in _NAT_RELATIONS and n == arity and (n == 2 or nat(0)):
        return {n - 2, n - 1}, False
    if _nat_binary_head(name, args):
        return {n - 2, n - 1}, True
    if name in _NAT_BINARY and n == arity == 6 and nat(2):
        return {i + 4 for i in (0, 1) if nat(i)}, True
    if name in ("Nat.succ", "Nat.pred"):
        return {0}, n == 1
    if name in _NAT_BOOL_COMPARISONS and n == 2:
        return {0, 1}, False
    if name == "id" and n >= 2 and nat(0):
        return {n - 1}, True
    if name in ("ite", "dite") and n >= 5 and nat(0):
        return {3, 4}, True
    return None


def _nat_binary_head(name, args, *, partial=False, imports=None):
    """Only discard typeclass arguments for a Nat × Nat → Nat operation."""
    if name not in _NAT_BINARY:
        return None
    arity, head = _NAT_BINARY[name]
    if len(args) != arity - int(partial):
        return None
    if arity == 2:
        return head
    # An alias has type parameters followed by an instance and two operands.
    if not all(_expr_spine(t)[1] == "Nat" for t in args[:arity - 3]):
        return None
    if partial:
        # A supplied instance can change the operator even on Nat. Check
        # the function itself, independently of its captured operand.
        try:
            prefix = " ".join(_scalar_source(arg) for arg in args[:-1])
        except ValueError:
            return None
        if not _kernel_equal(f"(@_root_.{name} {prefix})", f"_root_.{_NAT_DIRECT[head]}", imports):
            return None
    return head


def _threshold_spine(expr):
    """Expose reversible wrappers even in subterms the worker leaves intact."""
    tag, name, fields, args = _expr_spine(expr)
    while name == "id" and len(args) >= 2:
        if len(args) == 2:
            return _threshold_spine(args[1])
        tag, name, fields, prefix = _expr_spine(args[1])
        args = prefix + args[2:]
    if name == "Nat.pred" and len(args) == 1:
        _, head, _, inner = _threshold_spine(args[0])
        if head == "Nat.succ" and len(inner) == 1:
            return _threshold_spine(inner[0])
    return tag, name, fields, args


def _canonical_partial(expr, imports, *, nat_arg=False, nat_positions=None):
    """Keep verified Nat captures exact and group unresolved closed captures."""
    if nat_arg and _closed_expr(expr):
        if (value := _eval_closed_nat(expr, imports)) is not None:
            return "<NAT_VAL>", value
        return "<NAT_CONST>"
    tag, name, fields, args = _threshold_spine(expr)
    if name in _SIZE_INDICES:
        return expr
    if head := _nat_binary_head(name, args, partial=True, imports=imports):
        return "<NAT_PARTIAL>", head, _canonical_partial(args[-1], imports, nat_arg=True)
    if nat_positions is None:
        positions = _builtin_nat_positions(name, args)
        if positions is None and name and args and (signature := _constant_signature(name, imports)):
            positions = _nat_positions(signature, args)
        nat_positions = positions[0] if positions else set()
    if tag in ("Lean.Expr.forallE", "Lean.Expr.lam"):
        fields[1:3] = [_canonical_partial(field, imports) for field in fields[1:3]]
    elif tag == "Lean.Expr.proj":
        fields[-1] = _canonical_partial(fields[-1], imports)
    index = _SIZE_INDICES.get(name.partition(".")[0]) if name else None
    return tag, tuple(fields), tuple(
        a if i == index else _canonical_partial(a, imports, nat_arg=i in nat_positions)
        for i, a in enumerate(args))


def _level_source(level) -> int:
    """Evaluate a closed Lean universe level for use in Sort."""
    tag, *args = _split(_strip(level))
    if tag == "Lean.Level.zero":
        return 0
    if tag == "Lean.Level.succ":
        return _level_source(args[0]) + 1
    if tag in ("Lean.Level.max", "Lean.Level.imax"):
        a, b = map(_level_source, args)
        return 0 if tag == "Lean.Level.imax" and b == 0 else max(a, b)
    raise ValueError("unsupported universe level")


def _scalar_source(expr, depth=0):
    """Restore a closed operand in the worker's own import context."""
    tag, name, fields, args = _threshold_spine(expr)
    if name and re.fullmatch(r"[\w.']+", name):
        head = f"_root_.{name}"
    elif tag == "Lean.Expr.lit":
        kind, value = _split(_strip(fields[0]))
        if kind == "Lean.Literal.natVal" and value.isdecimal():
            head = f"(nat_lit {value})"
        elif kind == "Lean.Literal.strVal" and _STRING_LITERAL.fullmatch(value):
            head = value
        else:
            raise ValueError("unsupported scalar literal")
    elif tag == "Lean.Expr.sort":
        level = _level_source(fields[0])
        head = "Prop" if level == 0 else f"(Sort {level})"
    elif tag in ("Lean.Expr.forallE", "Lean.Expr.lam"):
        domain = _scalar_source(fields[1], depth)
        body = _scalar_source(fields[2], depth + 1)
        if tag == "Lean.Expr.forallE":
            head = f"(∀ (v{depth} : {domain}), {body})"
        else:
            head = f"(fun (v{depth} : {domain}) => {body})"
    elif tag == "Lean.Expr.letE":
        typ = _scalar_source(fields[1], depth)
        val = _scalar_source(fields[2], depth)
        body = _scalar_source(fields[3], depth + 1)
        head = f"(let v{depth} : {typ} := {val}; {body})"
    elif tag == "Lean.Expr.proj":
        struct = _scalar_source(fields[2], depth)
        head = f"({struct}.{int(fields[1]) + 1})"
    elif tag == "Lean.Expr.mdata":
        head = _scalar_source(fields[-1], depth)
    elif tag == "Lean.Expr.bvar" and int(fields[0]) < depth:
        head = f"v{depth - 1 - int(fields[0])}"
    else:
        raise ValueError("unsupported closed scalar")
    if not args:
        return head
    prefix = "@" if name else ""
    return f"({prefix}{head} {' '.join(_scalar_source(arg, depth) for arg in args)})"


def _kernel_equal(left, right, imports):
    # The worker removes the equality from this conjunction only when the
    # kernel finds its operands definitionally equal.
    probe = f"{left} = {right} ∧ True"
    try:
        return _expr_spine(v2_canonical_batteries_claim(probe, imports))[1] == "True"
    except ValueError:
        return False


def _nat_test(op, left, right, imports):
    return _kernel_equal(f"Nat.{op} ({left}) ({right})", "true", imports)


_MAX_EXACT_NAT = 1 << 4096


def _bounded_nat_mul(a, b):
    return a * b if not b or a <= _MAX_EXACT_NAT // b else None


def _bounded_nat_pow(base, exponent):
    if exponent == 0:
        return 1
    if base < 2:
        return base
    if exponent >= _MAX_EXACT_NAT.bit_length():
        return None
    # Check each product before allocating it, including the final odd factor.
    half = _bounded_nat_pow(base, exponent // 2)
    if half is None:
        return None
    square = _bounded_nat_mul(half, half)
    return square if square is None or exponent % 2 == 0 else _bounded_nat_mul(square, base)


_NAT_CALCULATIONS = {
    "<NAT_ADD>": lambda a, b: a + b if a <= _MAX_EXACT_NAT - b else None,
    "<NAT_SUB>": lambda a, b: max(a - b, 0),
    "<NAT_MUL>": _bounded_nat_mul,
    "<NAT_DIV>": lambda a, b: a // b if b else 0,
    "<NAT_MOD>": lambda a, b: a % b if b else a,
    "<NAT_POW>": _bounded_nat_pow,
    "<NAT_MAX>": max,
    "<NAT_MIN>": min,
    "<NAT_GCD>": gcd,
    "<NAT_LCM>": lambda a, b: _bounded_nat_mul(a // gcd(a, b), b) if a and b else 0,
    "<NAT_SHL>": lambda a, b: a << b if a <= (_MAX_EXACT_NAT >> b) else None,
    "<NAT_SHR>": lambda a, b: a >> b if b <= 4096 else 0,
    "<NAT_AND>": lambda a, b: a & b,
    "<NAT_OR>": lambda a, b: a | b,
    "<NAT_XOR>": lambda a, b: a ^ b,
}


def _nat_candidate(src):
    """Guess a numeral from the prefix syntax emitted by _scalar_source."""
    head, *args = _split(_strip(src))
    name = head.removeprefix("@").removeprefix("_root_.")
    if name == "nat_lit":
        if len(args[0]) > 1234:  # Decimal digits of _MAX_EXACT_NAT.
            return None
        value = int(args[0])
        return value if 0 <= value <= _MAX_EXACT_NAT else None
    if name == "Nat.zero":
        return 0
    if name == "OfNat.ofNat" and len(args) == 3 and args[0] == "_root_.Nat":
        return _nat_candidate(args[1])
    if name in ("Nat.succ", "Nat.pred") and len(args) == 1:
        if (value := _nat_candidate(args[0])) is not None:
            if name == "Nat.succ":
                return value + 1 if value < _MAX_EXACT_NAT else None
            return max(0, value - 1)
    if name in _NAT_BINARY:
        arity, op = _NAT_BINARY[name]
        if len(args) == arity:
            a, b = map(_nat_candidate, args[-2:])
            if a is not None and b is not None:
                value = _NAT_CALCULATIONS[op](a, b)
                return value if value is not None and 0 <= value <= _MAX_EXACT_NAT else None
    return None


@lru_cache(maxsize=512)
def _verified_nat_value(src, imports):
    """Only the kernel can establish a captured value, including after search."""
    candidate = _nat_candidate(src)
    if (candidate is not None and 0 <= candidate <= _MAX_EXACT_NAT
            and _nat_test("beq", src, str(candidate), imports)):
        return candidate

    # Squaring the upper bound reaches 2^4096 in 13 probes, even for opaque terms.
    lo, hi = 0, 2
    while not _nat_test("ble", src, str(hi), imports):
        if hi == _MAX_EXACT_NAT:
            return None
        lo, hi = hi + 1, hi * hi
    # A larger intermediate can reduce to the exact ceiling, e.g. (1 <<< 4097) / 2.
    if hi == _MAX_EXACT_NAT and _nat_test("beq", src, str(hi), imports):
        return hi
    while lo < hi:
        mid = (lo + hi) // 2
        if _nat_test("ble", src, str(mid), imports):
            hi = mid
        else:
            lo = mid + 1
    return lo if _nat_test("beq", src, str(lo), imports) else None


def _eval_closed_nat(expr, imports) -> int | None:
    try:
        src = _scalar_source(expr)
    except ValueError:
        return None
    return _verified_nat_value(src, imports)


def _flatten_nat_sum(term, imports) -> tuple[list[str], list[str], list[str]]:
    """Collect open summands and either an additive or a truncated subtractive shift."""
    return _flatten_nat_node(term, imports, {})


def _flatten_nat_node(term, imports, subtractions):
    def summand(child, flattened):
        terms, positive, negative = flattened
        # Addition cannot cross a truncated subtraction: (0 - 1) + 1 = 1.
        # Keep its decomposition for a later cancelling outer subtraction.
        if negative:
            subtractions[child] = terms, negative
            return [child], []
        return terms, positive

    def is_zero(terms, positive, negative):
        return (not terms and not negative and positive
                and _nat_test("beq", " + ".join(positive), "0", imports))

    _, name, _, args = _threshold_spine(term)
    if _closed_expr(term):
        try:
            return [], [_scalar_source(term)], []
        except ValueError:
            return [term], [], []
    if name == "Nat.succ" and len(args) == 1:
        terms, offsets = summand(args[0], _flatten_nat_node(args[0], imports, subtractions))
        return terms, offsets + ["1"], []
    head = _nat_binary_head(name, args)
    if head == "<NAT_ADD>":
        lhs = _flatten_nat_node(args[-2], imports, subtractions)
        rhs = _flatten_nat_node(args[-1], imports, subtractions)
        if is_zero(*lhs):
            return rhs
        if is_zero(*rhs):
            return lhs
        left, left_offsets = summand(args[-2], lhs)
        right, right_offsets = summand(args[-1], rhs)
        return left + right, left_offsets + right_offsets, []
    if name == "Nat.pred" and len(args) == 1:
        inner, sub = args[0], "1"
    elif head == "<NAT_SUB>" and _closed_expr(args[-1]):
        try:
            inner, sub = args[-2], _scalar_source(args[-1])
        except ValueError:
            return [term], [], []
    else:
        return [term], [], []

    terms, positive, negative = _flatten_nat_node(inner, imports, subtractions)
    if negative:
        # (a - b) - c = a - (b + c) even when the inner subtraction truncates.
        return terms, [], negative if _nat_test("beq", sub, "0", imports) else negative + [sub]
    total = " + ".join(positive) or "0"
    if (len(terms) == 1 and positive and terms[0] in subtractions
            and _nat_test("ble", total, sub, imports)):
        # ((x - a) + b) - c = x - (a + (c - b)) when c ≥ b, even for x < a.
        base, prior = subtractions[terms[0]]
        if not _nat_test("beq", sub, total, imports):
            prior = prior + [f"({sub}) - ({total})"]
        return base, [], prior
    if _nat_test("ble", sub, total, imports):
        if _nat_test("beq", total, sub, imports):
            return terms, [], []
        return terms, [f"({total}) - ({sub})"], []
    if _nat_test("ble", f"({total}) + 1", sub, imports):
        return terms, [], [f"({sub}) - ({total})"]
    return [term], [], []


def _nat_sum_base(terms, visit):
    if not terms:
        return "<NAT_CONST>"
    if len(terms) == 1:
        return visit(terms[0], scalar=True)
    return "<NAT_SUM>", *sorted((visit(t, scalar=True) for t in terms), key=repr)


def _cancel_offsets(base, offsets, cut, imports):
    """Compare the entire shift with the cut before erasing scalar magnitudes."""
    if not offsets:
        return base
    if cut is not None:
        total = " + ".join(offsets)
        if _nat_test("ble", total, cut, imports):
            return base
        if _nat_test("ble", f"({cut}) + 1", total, imports):
            return "<NAT_POS_ADD>", base
    # The worker could not establish which side of the boundary applies.
    return "<NAT_ADD>", base, tuple(offsets)


def _residual_shape(base, offsets, imports):
    return _cancel_offsets(base, offsets, "0", imports)


def _subtraction_shape(base, negative, imports, cut=None):
    if not negative:
        return base
    total = " + ".join(negative)
    if _nat_test("beq", total, "0", imports):
        return base
    if not _nat_test("ble", "1", total, imports):
        return "<NAT_SUB>", base, tuple(negative)
    # At a positive cut, comparing x - d with c amounts to comparing x with
    # c + d. At zero the entire interval x ≤ d can map to the boundary.
    if cut is not None and _nat_test("ble", "1", cut, imports):
        return base
    return "<NAT_POS_SUB>", base


def _comparison_operands(left, right, imports, visit):
    """Normalize both sides together before erasing the scalar thresholds."""
    def against_cut(base, terms, positive, negative, cut):
        if cut is not None and positive and not negative and len(terms) == 1:
            total_pos = " + ".join(positive)
            if _nat_test("ble", total_pos, cut, imports):
                # Only the remaining cut can move a truncated subtraction off zero.
                inner_t, inner_pos, inner_neg = _flatten_nat_sum(terms[0], imports)
                if inner_neg and not inner_pos:
                    rem_cut = f"({cut}) - ({total_pos})"
                    return _subtraction_shape(_nat_sum_base(inner_t, visit), inner_neg, imports, cut=rem_cut)
                return base
        return _cancel_offsets(base, positive, cut, imports)

    lhs, left_offsets, left_sub = _flatten_nat_sum(left, imports)
    rhs, right_offsets, right_sub = _flatten_nat_sum(right, imports)
    a, b = _nat_sum_base(lhs, visit), _nat_sum_base(rhs, visit)
    if a == "<NAT_CONST>" and b == "<NAT_CONST>":
        return a, b
    # A closed operand either contributed one scalar source or survived as
    # an opaque leaf. Only an open sum can default its missing offset to zero.
    left_cut = left_offsets[0] if a == "<NAT_CONST>" and left_offsets else None
    right_cut = right_offsets[0] if b == "<NAT_CONST>" and right_offsets else None
    a = _subtraction_shape(a, left_sub, imports, right_cut)
    b = _subtraction_shape(b, right_sub, imports, left_cut)
    if not left_offsets and not right_offsets:
        return a, b
    if a == "<NAT_CONST>":
        return a, against_cut(b, rhs, right_offsets, right_sub, left_cut)
    if b == "<NAT_CONST>":
        return against_cut(a, lhs, left_offsets, left_sub, right_cut), b
    lsum = " + ".join(left_offsets) or "0"
    rsum = " + ".join(right_offsets) or "0"
    if _nat_test("beq", lsum, rsum, imports):
        return a, b
    if _nat_test("ble", lsum, rsum, imports):
        return a, _residual_shape(b, [f"({rsum}) - ({lsum})"], imports)
    if _nat_test("ble", rsum, lsum, imports):
        return _residual_shape(a, [f"({lsum}) - ({rsum})"], imports), b
    return _residual_shape(a, left_offsets, imports), _residual_shape(b, right_offsets, imports)


def _canonicalize_thresholds(expr, *, imports=None, nat_operand=False, domains=()):
    """Erase scalar Nat cuts after normalizing their enclosing comparison."""
    tag, name, fields, args = _threshold_spine(expr)
    if len(args) < _NAT_ARITIES.get(name, 0):
        return _canonical_partial(expr, imports)
    if nat_operand and _closed_expr(expr):
        return "<NAT_CONST>"
    if name in _SIZE_INDICES:
        return expr
    if name == "OfNat.ofNat":
        # The numeral and its instance on a non-Nat carrier (e.g. Fin n)
        # are part of the original term, not independent scalar cuts.
        scalar = len(args) == 3 and _expr_spine(args[0])[1] == "Nat" and _closed_expr(expr)
        return "<NAT_CONST>" if scalar else expr
    if (name == "Nat.zero" or tag == "Lean.Expr.lit" and fields[0].startswith("(Lean.Literal.natVal ")):
        return "<NAT_CONST>"

    def visit(node, scope=domains, scalar=False):
        return _canonicalize_thresholds(node, imports=imports, nat_operand=scalar, domains=scope)

    positions = _builtin_nat_positions(name, args)
    if positions and (comparison := _NAT_RELATIONS.get(name) or _NAT_BOOL_COMPARISONS.get(name)):
        left, right = args[-2:]
        if name in ("GE.ge", "GT.gt"):
            left, right = right, left
        operands = _comparison_operands(left, right, imports, visit)
        if name in ("Eq", "Ne", "Nat.beq"):
            operands = tuple(sorted(operands, key=repr))
        return comparison[1], *operands
    if positions is None and args:
        signature = None
        if name:
            signature = _constant_signature(name, imports)
        elif tag == "Lean.Expr.bvar":
            signature = domains[int(fields[0])]
        if signature:
            positions = _nat_positions(signature, args)
    nat_args, nat_result = positions or (set(), False)
    if nat_result is _PARTIAL_APPLICATION:
        return _canonical_partial(expr, imports, nat_positions=nat_args)
    if nat_result and _closed_expr(expr):
        return "<NAT_CONST>"
    head = _nat_binary_head(name, args)
    if head in ("<NAT_ADD>", "<NAT_SUB>") or (name in ("Nat.succ", "Nat.pred") and len(args) == 1):
        terms, offsets, negative = _flatten_nat_sum(expr, imports)
        if negative:
            return _subtraction_shape(_nat_sum_base(terms, visit), negative, imports)
        if offsets or terms != [expr]:
            return _residual_shape(_nat_sum_base(terms, visit), offsets, imports)
    if head:
        return head, visit(args[-2], scalar=True), visit(args[-1], scalar=True)

    if tag in ("Lean.Expr.forallE", "Lean.Expr.lam"):
        binder, domain, body, info = fields
        scope = (domain, *domains)
        # An implication is a forall over a proposition. Its premise is a
        # cut position, unlike a data binder's type (including its indices).
        domain_tag, predicate, _, _ = _expr_spine(domain)
        if (domain_tag == "Lean.Expr.forallE" or predicate in _NAT_RELATIONS
                or predicate in ("And", "Or", "Iff", "Not")):
            domain = visit(domain)
        if tag == "Lean.Expr.lam" and _expr_spine(scope[0])[1] == "Nat":
            nat_args.add(0)
        fields = (binder, domain, visit(body, scope, scalar=len(args) == 1 and nat_operand), info)
    elif tag == "Lean.Expr.proj":
        fields[-1] = visit(fields[-1])
    # Preserve implicit size parameters on indexed operations too.
    index = _SIZE_INDICES.get(name.partition(".")[0]) if name else None
    return (tag, tuple(fields), tuple(
        a if i == index else visit(a, scalar=i in nat_args)
        for i, a in enumerate(args)))


def _threshold_shape(demand):
    imports = demand.trace.proper_imports
    normal = v2_canonical_batteries_claim(demand.claim, imports)
    return _canonicalize_thresholds(normal, imports=imports)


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
    receipt = v2_batteries_target_exclusion(m, state, witness_id, proof, session.archive)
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
        i = _specialized_index(mapping, xs)
        retained = xs[:i] + xs[i+1:]
    elif mapping.rule_kind not in ("GUARD_DROP", "EQ_TO_LE", "CONGR_ARG",
                                  "CONJ_PROJ_LEFT", "CONJ_PROJ_RIGHT"):
        raise ValueError("unsupported rule")
    # Keep the actual guarded, ordered (including Eq.symm), or wrapped
    # source predicate. Never search independent tuples for its operands.
    subst = {y: x for (y, _), (x, _) in zip(ys, retained, strict=True)}
    body = f"({_instantiate(source, subst)}) ∧ ¬ ({target})"
    return xs, _close(xs, body, "∃")


def _standard_nat_relation(name, args):
    if name not in _NAT_RELATIONS or len(args) != _NAT_ARITIES[name]:
        return False
    if name in ("Nat.le", "Nat.lt"):
        return True
    return (_kernel_constant(args[0], "Nat")
            and (name in ("Eq", "Ne") or _kernel_constant(args[1], _NAT_ORDER_INSTANCES[name])))


def _positive_parts(body, standard_order=None):
    """Read a single connective in surface or inspector syntax, preserving precedence."""
    body = _strip(body)
    if body.startswith(("∀", "forall ")):
        binders, tail = _spine(body)
        (name, domain), *others = binders
        rest = _close(others, tail)
        # The inspector names proof binders even for ordinary implications.
        # Check entire identifiers, including those in later binder domains.
        dependent = name in re.findall(maps._IDENT, _mask_strings(rest))
        return ("∀" if dependent else "→"), domain, rest
    for op in ("→", "∧"):
        first, *tail = _split(body, op)
        if tail:
            return op, first, f" {op} ".join(tail)
    head, *args = _split(body)
    if head in ("@And", "And") and len(args) == 2:
        return "∧", *args
    if (head, len(args)) in (("@Eq", 3), ("Eq", 2)):
        return "=", *args[-2:]
    name = head.removeprefix("@")
    if name in ("Nat.le", "Nat.lt") and len(args) == 2:
        a, b = args
    elif name in _NAT_ORDER_INSTANCES and len(args) == 4:
        # Inspector syntax exposes the instance, including any custom order.
        explicit = tuple(_strip(arg).removeprefix("@") for arg in args[:2])
        if explicit != ("Nat", _NAT_ORDER_INSTANCES[name]) and not (standard_order and standard_order(body)):
            return None, None, None
        a, b = args[-2:]
    else:
        if pair := _relation(body, "="):
            return "=", *pair
        if head in _NAT_ORDER_INSTANCES and len(args) == 2:
            a, b = args
        else:
            for op, name in (("≤", "LE.le"), ("≥", "GE.ge"), ("<", "LT.lt"), (">", "GT.gt")):
                if pair := _relation(body, op):
                    a, b = pair
                    break
            else:
                return None, None, None
        if standard_order and not standard_order(body):
            return None, None, None
    if name in ("GE.ge", "GT.gt"):
        a, b = b, a
    if name in ("Nat.lt", "LT.lt", "GT.gt"):
        a = f"(Nat.succ ({a}))"
    return "≤", a, b


def _endpoint_expr(prop, imports, session):
    # Shield the original binder order and all premises from normalProp.
    reflected = session.canonical(imports, f"({prop}) = True")
    if reflected:
        _, name, _, args = _expr_spine(reflected)
        if name == "Eq" and len(args) == 3:
            return args[1]
    raise ValueError("unavailable kernel endpoint")


_CERTIFIED_ATOMS = frozenset({
    "Eq", "Ne", "LE.le", "GE.ge", "LT.lt", "GT.gt", "Nat.le", "Nat.lt",
    "List.Perm", "True", "False",
})
_CONNECTIVES = {"And": 2, "Or": 2, "Iff": 2, "Not": 1}


class _OutsideCertifiedFragment(ValueError):
    """No separation certificate is defined for this endpoint."""


class _UnsupportedQuantifier(ValueError):
    """Structural abstention takes precedence even with a constructive reverse."""


_FORBIDDEN_DICTIONARIES = frozenset({
    "LE", "LT", "OfNat", "LE.mk", "LT.mk", "OfNat.mk", "LE.opposite", "LT.opposite",
})


def _rebind_expr(expr, argument=None, *, lift=0, depth=0):
    """Instantiate the innermost free binder, or lift free indices into a larger scope."""
    if "Lean.Expr.bvar" not in expr:
        return expr
    tag, *fields = _split(_strip(expr))
    if tag == "Lean.Expr.bvar":
        index = int(fields[0])
        if index < depth:
            return expr
        if argument is not None and index == depth:
            return _rebind_expr(argument, lift=depth)
        return f"(Lean.Expr.bvar {index + lift - int(argument is not None)})"
    # Only the body sees an extra binder. Preserve every other field verbatim.
    body = {"Lean.Expr.forallE": 2, "Lean.Expr.lam": 2, "Lean.Expr.letE": 3}.get(tag)
    for i, field in enumerate(fields):
        if field.startswith("(Lean.Expr."):
            fields[i] = _rebind_expr(field, argument, lift=lift, depth=depth + (i == body))
    return f"({tag} {' '.join(fields)})"


def _validate_certified_formula(expr):
    tag, name, _, args = _expr_spine(expr)
    if (tag != "Lean.Expr.forallE" and name not in _CERTIFIED_ATOMS
            and _CONNECTIVES.get(name) != len(args)):
        raise _OutsideCertifiedFragment("uncertified predicate")


def _check_standard_dictionaries(expr, imports, session, *, allow_custom=False):
    """Audit each actual parameter and result in its enclosing kernel telescope."""
    def telescope(scope):
        return tuple((f"v{i}", _scalar_source(d, i)) for i, d in enumerate(scope))

    def is_proposition(domain, scope):
        # Closing over earlier locals preserves Prop by impredicativity.
        term = _close(telescope(scope), _scalar_source(domain, len(scope)))
        probe = session.canonical(imports, f"({term}) = ({term})")
        if probe:
            _, head, _, args = _expr_spine(probe)
            if head == "Eq" and len(args) == 3:
                tag, _, fields, _ = _expr_spine(args[0])
                if tag == "Lean.Expr.sort":
                    return _level_source(fields[0]) == 0
        raise _OutsideCertifiedFragment("unresolved binder domain")

    def function_type(signature, scope):
        tag, _, fields, _ = _expr_spine(signature)
        if tag != "Lean.Expr.forallE":
            # Reducible function aliases such as DecidableEq Nat need one
            # kernel eta expansion to expose the next parameter and codomain.
            typ = _scalar_source(signature, len(scope))
            eta = f"(fun (g : {typ}) y => @g y)"
            query = _close(telescope(scope), f"@Eq _ {eta} {eta}")
            head, args = _predicate_spine(_endpoint_expr(query, imports, session))
            if head != "Eq" or len(args) != 3:
                raise _OutsideCertifiedFragment("unresolved function type")
            outer_tag, _, outer, _ = _expr_spine(args[0])
            if outer_tag != "Lean.Expr.forallE" or 0 in _loose_bvars(outer[2]):
                raise _OutsideCertifiedFragment("dependent function alias")
            tag, _, fields, _ = _expr_spine(_rebind_expr(outer[2], lift=-1))
            if tag != "Lean.Expr.forallE":
                raise _OutsideCertifiedFragment("unresolved application")
        return fields[1], fields[2]

    @lru_cache(maxsize=256)
    def alias_kind(typ, scope):
        # A caller and its argument can agree on the same reducible alias,
        # so checking just one syntactic head on either side is insufficient.
        if _closed_expr(typ):
            scope = ()
        xs = telescope(scope)
        source = _scalar_source(typ, len(scope))
        for kind in ("Prop", "LE Nat", "LT Nat"):
            if _domains_defeq(imports, xs, source, kind, session):
                return kind
        # With an opaque index there is no syntactic n or P to certify.
        intro = "fun" + " _" * len(xs) + " => " if xs else ""
        for binder, head in (("Nat", "OfNat Nat"), ("Prop", "Decidable")):
            goal = _close(xs, f"∃ i : {binder}, ({source}) = {head} i")
            if session.check(imports, goal, intro + "⟨_, rfl⟩"):
                raise _OutsideCertifiedFragment("unresolved indexed dictionary alias")

    def check_type(node, typ, scope):
        tag, name, fields, params = _expr_spine(typ)
        if tag == "Lean.Expr.sort" and _level_source(fields[0]) == 0:
            _validate_certified_formula(node)
        elif name == "Decidable" and len(params) == 1:
            visit(params[0], scope, formula=True)
        elif name in ("LE", "LT", "OfNat"):
            carrier = _expr_spine(params[0])[1]
            if carrier == "Nat" or (carrier not in _CONSTRUCTORS and _domains_defeq(
                    imports, telescope(scope), _scalar_source(params[0], len(scope)), "Nat", session)):
                instance = {"LE": "instLENat", "LT": "instLTNat", "OfNat": "instOfNatNat"}[name]
                if not _kernel_constant(node, instance, params[1:]):
                    raise _OutsideCertifiedFragment("nonstandard Nat instance")
        elif name and name not in _CONSTRUCTORS and name not in _CERTIFIED_ATOMS and name not in _CONNECTIVES:
            kind = alias_kind(typ, scope)
            if kind == "Prop":
                _validate_certified_formula(node)
            elif kind and not _kernel_constant(node, "instLENat" if kind == "LE Nat" else "instLTNat"):
                raise _OutsideCertifiedFragment("nonstandard Nat instance")
        elif tag not in ("Lean.Expr.const", "Lean.Expr.forallE", "Lean.Expr.sort"):
            raise _OutsideCertifiedFragment("unresolved dependent type")

    @lru_cache(maxsize=512)
    def visit(node, scope, *, formula=False, prefix=False):
        tag, *fields = _split(_strip(node))
        if tag == "Lean.Expr.forallE":
            domain, body = fields[1:3]
            premise = is_proposition(domain, scope)
            if (premise and 0 in _loose_bvars(body)) or (not premise and not prefix):
                raise _UnsupportedQuantifier("unsupported nested quantifier")
            visit(domain, scope, formula=premise)
            visit(body, (*scope, domain), formula=True, prefix=not premise)
            return
        if tag == "Lean.Expr.lam":
            visit(fields[1], scope)
            visit(fields[2], (*scope, fields[1]))
            return
        if tag == "Lean.Expr.app":
            # Recurse on the function too, so every partial application and
            # the bare head are checked before substituting the next operand.
            fn, arg = fields
            signature = visit(fn, scope)
            visit(arg, scope)
            if allow_custom:
                return
            if not signature:
                raise _OutsideCertifiedFragment("unresolved application head")
            domain, body = function_type(signature, scope)
            check_type(arg, domain, scope)
            typ = _rebind_expr(body, arg)
        elif tag == "Lean.Expr.const":
            name = fields[0].removeprefix("`")
            if name in ("Exists", "Sigma", "PSigma", "Subtype"):
                raise _UnsupportedQuantifier("unsupported nested quantifier")
            if allow_custom:
                return
            if name in _FORBIDDEN_DICTIONARIES:
                raise _OutsideCertifiedFragment("explicit order or numeral dictionary")
            levels = tuple(_split(fields[1][1:-1], ","))
            typ = _constant_signature(name, imports, levels)
            if not typ:
                raise _OutsideCertifiedFragment("unresolved constant signature")
        elif tag == "Lean.Expr.bvar":
            if allow_custom:
                return
            index = int(fields[0])
            typ = _rebind_expr(scope[-1 - index], lift=index + 1)
        elif tag in ("Lean.Expr.lit", "Lean.Expr.sort"):
            return
        elif tag == "Lean.Expr.proj" and allow_custom:
            visit(fields[-1], scope)
            return
        else:
            # The pinned worker eliminates letE and metadata before replay.
            raise _OutsideCertifiedFragment("unsupported kernel expression")
        if formula:
            _validate_certified_formula(node)
        check_type(node, typ, scope)
        return typ

    try:
        visit(expr, (), formula=True, prefix=True)
    except (_UnsupportedQuantifier, _OutsideCertifiedFragment):
        raise
    except (IndexError, TypeError, ValueError, RecursionError) as exc:
        raise _OutsideCertifiedFragment("unresolved application type") from exc


def _validate_prenex_endpoints(mapping, session, *, allow_custom=False):
    """Check both scoped expressions before permitting separation credit."""
    for prop in (mapping.source, mapping.target):
        expr = _endpoint_expr(prop, mapping.imports, session)
        _check_standard_dictionaries(expr, mapping.imports, session, allow_custom=allow_custom)


def _domains_defeq(imports, xs, left, right, session):
    # Compare type families over the same telescope so dependent indices
    # remain in scope and the kernel can check the whole equality by rfl.
    if _strip(left) == _strip(right):
        return True
    if not hasattr(session, "_v2_domain_equalities"):
        session._v2_domain_equalities = {}
    cache = session._v2_domain_equalities
    key = imports, xs, left, right
    if key not in cache:
        cache[key] = session.check(imports, f"({_close(xs, left)}) = ({_close(xs, right)})", "rfl")
    return cache[key]


def _list_domain(imports, xs, domain, session):
    # Infer the element type from the equality, including for reducible aliases.
    goal = _close(xs, f"∃ α : Type _, ({domain}) = List α")
    intro = "fun" + " _" * len(xs) + " => " if xs else ""
    return session.check(imports, goal, intro + "⟨_, rfl⟩")


def _reverse_instances(mapping, session):
    """Enumerate complete, type-compatible tuples under each chosen prefix."""
    ys, source = _spine(mapping.source)
    xs, target = _spine(mapping.target)
    text = f"{mapping.source} {mapping.target}"
    # Generate data only from a fixed vocabulary. Never splice an arbitrary
    # term from a theorem into a proof or use an endpoint denial.
    literals = set(re.findall(r"\b[0-9]{1,2}\b", text))
    if "Nat.zero" in text:
        literals.add("0")
    ground = tuple(sorted(literals))

    @lru_cache(maxsize=256)
    def choices(domain):
        # Keep target names in dependent types, and use fresh r_i names only
        # for the proof lambda. A simultaneous permutation changes both.
        variables = tuple((x, f"r{i}") for i, (x, d) in enumerate(xs)
                          if _domains_defeq(mapping.imports, xs, d, domain, session))
        values = variables
        if _domains_defeq(mapping.imports, xs, domain, "Nat", session):
            values += tuple((c, c) for c in ground)
            arguments = values if "Nat.pred" in text else variables
            values += tuple((f"(Nat.succ {x})", f"(Nat.succ {r})") for x, r in arguments)
        elif _domains_defeq(mapping.imports, xs, domain, "Bool", session):
            values += tuple((c, c) for c in ("true", "false") if c in text)
        elif ("[]" in text or "List.nil" in text) and _list_domain(mapping.imports, xs, domain, session):
            values += (("[]", "[]"),)
        return values

    instances = []
    dead = set()

    def extend(subst, args):
        if len(args) == len(ys):
            if len(instances) == 256:
                raise ValueError("reverse instantiation budget exceeded")
            instances.append(args)
            return
        # An incompatible suffix can recur under many irrelevant choices.
        # Only failures can be reused, since every successful prefix counts.
        suffix = tuple(_instantiate(d, subst) for _, d in ys[len(args):])
        if suffix in dead:
            return
        before = len(instances)
        y, _ = ys[len(args)]
        for expr, arg in choices(suffix[0]):
            extend(subst | {y: expr}, (*args, arg))
        if len(instances) == before:
            dead.add(suffix)

    extend({}, ())
    if not instances:
        raise ValueError("unsupported reverse binder")
    return xs, target, ys, source, instances


def _reverse_atom(term, env):
    """Prune only incompatible variables and literals. Lean resolves opaque terms."""
    if term is None:
        return None
    term = _strip(term)
    if term in env:
        value = env[term]
        # A Nat.pred instance can also supply a successor of a literal.
        if not value.isdecimal() and not re.fullmatch(r"\(Nat\.succ \d+\)", value):
            return value
        term = _strip(value)
    if term == "Nat.zero":
        return "0"
    if term.isdecimal():
        return term.lstrip("0") or "0"
    if match := re.fullmatch(r"@OfNat\.ofNat Nat \(nat_lit (\d+)\) (.+)", term):
        instance = _strip(match[2]).removeprefix("@")
        if instance == f"instOfNatNat (nat_lit {match[1]})":
            return match[1].lstrip("0") or "0"
        return None
    if match := re.fullmatch(r"@?Nat\.succ\s+(.+)", term):
        arg = _reverse_atom(match[1], env)
        if arg is None:
            return None
        if not arg.isdecimal():
            return f"(Nat.succ {arg})"
        try:
            return str(int(arg) + 1)
        except ValueError:  # Beyond the runtime's decimal conversion limit.
            return None
    return None


def _reverse_facts(body, env, proof, standard_order=None):
    op, a, b = _positive_parts(body, standard_order)
    yield op, _reverse_atom(a, env), _reverse_atom(b, env), proof
    if op == "∧":
        yield from _reverse_facts(a, env, f"(And.left {proof})", standard_order)
        yield from _reverse_facts(b, env, f"(And.right {proof})", standard_order)
    elif op is None:
        # One projection only. Lean determines whether the opaque predicate
        # actually reduces to a conjunction under this instantiation.
        for side in ("left", "right"):
            yield None, None, None, f"(And.{side} {proof})"


_REVERSE_CANDIDATE_LIMIT = 256


class _ReverseBudgetExhausted(ValueError):
    """The next distinct proof would exceed the per-goal search limit."""


def _opaque_introductions(candidates):
    """Enumerate ordered pairs as their later premise becomes available."""
    earlier = []
    for p, i in candidates:
        for q, j in earlier:
            if i + j <= 1:
                yield f"(And.intro {p} {q})", i + j
                yield f"(And.intro {q} {p})", i + j
        if not i:
            yield f"(And.intro {p} {p})", 0
        earlier.append((p, i))


def _reverse_steps(facts, goal, env, standard_order=None, *, nat_antisymmetry=True,
                   with_steps=False, opaque_intro=False, assembled=(), submitted=None):
    """Charge direct, opaque and recursively assembled proofs to one goal."""
    candidates = _reverse_candidates(facts, goal, env, standard_order, nat_antisymmetry)
    if opaque_intro:
        # Interleave single terms and pairs so neither stream can exhaust
        # the shared query budget before the other is tried.
        singles, premises = tee(candidates)
        candidates = (term for batch in zip_longest(singles, _opaque_introductions(premises))
                      for term in batch if term is not None)
    # Canonicalization may permute binders. Suppress duplicate terms within
    # this spelling, but share the budget across all spellings of the goal.
    local = set()
    if submitted is None:
        submitted = set()
    for proof, steps in chain(candidates, assembled):
        if proof in local:
            continue
        local.add(proof)
        if proof not in submitted:
            if len(submitted) >= _REVERSE_CANDIDATE_LIMIT:
                raise _ReverseBudgetExhausted("reverse candidate budget exceeded")
            submitted.add(proof)
        yield (proof, steps) if with_steps else proof


def _reverse_candidates(facts, goal, env, standard_order, nat_antisymmetry):
    op, a, b = _positive_parts(goal, standard_order)
    left, right = _reverse_atom(a, env), _reverse_atom(b, env)

    def match(u, v):
        return u is None or v is None or u == v

    def fits(x, y):
        return match(x, left) and match(y, right)

    can_flip = op != "≤" and nat_antisymmetry

    def chains(first, second, lemma):
        # Only join links whose outer endpoints can solve this goal. Keep
        # each orientation separate so two large sets of identical equalities
        # cannot generate a quadratic scan of incompatible chains.
        @lru_cache(maxsize=3)
        def outgoing(forward, backward):
            by_start = defaultdict(list)
            for z, w, q in second:
                fits_right, fits_left = match(w, right), can_flip and match(w, left)
                if fits_right or fits_left:
                    links = by_start[z]
                    if (forward and fits_right) or (backward and fits_left):
                        links.append((w, q))
            return by_start

        for x, y, p in first:
            forward, backward = match(x, left), can_flip and match(x, right)
            if forward or backward:
                index = outgoing(forward, backward)
                tails = (chain.from_iterable(index.values()) if y is None else
                         chain(index.get(y, ()), index.get(None, ())))
                for w, q in tails:
                    yield x, w, f"({lemma} {p} {q})"

    base_eq, base_le = [], []
    opaque = op is None or (op in ("=", "≤") and None in (left, right))
    for kind, x, y, proof in dict.fromkeys(facts):
        if opaque or kind is None or (kind == op and (op not in ("=", "≤") or fits(x, y))):
            yield proof, 0
        # Unknown predicates may be definitionally equal to either relation.
        if kind in ("=", None):
            base_eq.append((x, y, proof))
        if kind in ("≤", None):
            base_le.append((x, y, proof))
    if op not in ("=", "≤", None):
        return
    for x, y, p in tuple(base_eq):
        symmetric = f"(Eq.symm {p})"
        base_eq.append((y, x, symmetric))
        if op != "≤" and fits(y, x):
            yield symmetric, 0
    for x, y, p in base_eq:
        weak = f"(Nat.le_of_eq {p})"
        base_le.append((x, y, weak))
        if op != "=" and fits(x, y):
            yield weak, 0

    def antisymmetry(x, y, p, *, flip):
        if match(y, "0"):
            yield x, "0", f"(Nat.le_antisymm {p} (Nat.zero_le _))"
            yield "0", x, f"(Nat.le_antisymm (Nat.zero_le _) {p})"
        for z, w, q in base_le:
            if match(y, z) and match(w, x):
                # A known endpoint on either premise constrains the result.
                u, v = x or w, y or z
                yield u, v, f"(Nat.le_antisymm {p} {q})"
                if flip:
                    yield v, u, f"(Nat.le_antisymm {q} {p})"

    # Level zero. Iterating all base orders already tries both orientations.
    # Retain intermediate equalities even if they do not solve this goal.
    antisymm0_eq = []
    if nat_antisymmetry:
        for order in base_le:
            for x, y, p in antisymmetry(*order, flip=False):
                if op != "≤" and fits(x, y):
                    yield p, 0
                antisymm0_eq.append((x, y, p))

    # Level one. Each derived order may meet only a zero-step bound in
    # antisymmetry. No result of either transitivity rule re-enters a chain.
    def use_order(x, y, p):
        if op != "=" and fits(x, y):
            yield p, 1
        if can_flip:
            for u, v, q in antisymmetry(x, y, p, flip=True):
                if fits(u, v):
                    yield q, 1

    # Try the shortest chains before compositions through antisymmetry.
    def direct_equalities(first, second):
        for x, y, p in chains(first, second, "Eq.trans"):
            if fits(x, y):
                yield p, 1

    if op != "≤":
        yield from direct_equalities(base_eq, base_eq)
    for order in chains(base_le, base_le, "Nat.le_trans"):
        yield from use_order(*order)
    eq0 = base_eq + antisymm0_eq
    if op != "≤":
        yield from direct_equalities(base_eq, antisymm0_eq)
        yield from direct_equalities(antisymm0_eq, eq0)
    if op != "=" or can_flip:
        for x, y, p in chains(eq0, eq0, "Eq.trans"):
            yield from use_order(x, y, f"(Nat.le_of_eq {p})")


def find_constructive_reverse_alias(mapping: BatteriesPositiveMap, session) -> str | None:
    """R_rev uses positive instances, projections, at most one transitivity step,
    and independent introduction of each conjunct or ignored premise.
    Every returned term passes the proper-import worker's zero-axiom check.
    """
    try:
        xs, target, ys, source, instances = _reverse_instances(mapping, session)
    except (ValueError, IndexError, TypeError):
        return None

    def surface_order(scope):
        # Infix notation hides the carrier and selected type-class instance.
        # Reflect it under its original binders before using it for pruning.
        @lru_cache(maxsize=64)
        def standard(body):
            try:
                expr = _endpoint_expr(_close(scope, body), mapping.imports, session)
            except ValueError:
                return False
            name, args = _predicate_spine(expr)
            return name in _NAT_ORDER_INSTANCES and _standard_nat_relation(name, args)
        return standard

    source_order, target_order = surface_order(ys), surface_order(xs)
    env = {x: f"r{i}" for i, (x, _) in enumerate(xs)}
    intro = "fun h" + "".join(f" {v}" for v in env.values()) + " => "
    facts = []
    for args in instances:
        local = {y: arg for (y, _), arg in zip(ys, args, strict=True)}
        application = "(h " + " ".join(args) + ")" if args else "h"
        facts.extend(_reverse_facts(source, local, application, source_order))

    # Try shallow projections across all instances before speculative ones.
    facts.sort(key=lambda fact: fact[3].count("And."))

    @lru_cache(maxsize=64)
    def closed_bound(term):
        # An unknown cut can make every pair of open bounds a candidate.
        # Only prune on a closed arithmetic value confirmed by the kernel.
        try:
            probe = _close(xs, f"({term}) = (0 : Nat)")
            name, args = _predicate_spine(_endpoint_expr(probe, mapping.imports, session))
            if name != "Eq" or not _closed_expr(args[1]) or _expr_spine(args[1])[1] not in _NAT_BINARY:
                return None
            value = _nat_candidate(_scalar_source(args[1]))
            if value is not None and session.check(mapping.imports, f"({term}) = ({value} : Nat)", "rfl"):
                return str(value)
        except ValueError:
            return None

    submitted_per_goal = defaultdict(set)

    def assemble(op, a, b):
        if op == "∧" and (p := solve(a)) and (q := solve(b)):
            steps = p[1] + q[1]
            if steps > 1:
                raise ValueError("reverse transitivity budget exceeded")
            yield f"(And.intro {p[0]} {q[0]})", steps
        if op == "→" and (p := solve(b)):
            yield f"(fun _ => {p[0]})", p[1]

    def solve(goal, *, root=False):
        op, a, b = _positive_parts(goal, target_order)
        closed = mapping.target if root else _close(xs, goal)
        implication = f"({mapping.source}) → ({closed})"
        key = session.canonical(mapping.imports, implication)
        if not key:
            raise ValueError("unavailable reverse goal")
        nat_antisymmetry = True
        goal_env = env
        if op == "=":
            # Nat.le_antisymm cannot prove equality of lists or other rigid
            # non-Nat carriers. Leave unknown heads to Lean, including aliases.
            name, args = _predicate_spine(_endpoint_expr(closed, mapping.imports, session))
            if name == "Eq":
                carrier = _expr_spine(args[0])[1]
                nat_antisymmetry = carrier == "Nat" or carrier not in _CONSTRUCTORS
        elif op == "≤":
            goal_env = env.copy()
            for term in (a, b):
                if _reverse_atom(term, env) is None and (value := closed_bound(term)) is not None:
                    goal_env[_strip(term)] = value
        for proof, steps in _reverse_steps(facts, goal, goal_env, target_order,
                                           nat_antisymmetry=nat_antisymmetry, with_steps=True,
                                           opaque_intro=op is None, assembled=assemble(op, a, b),
                                           submitted=submitted_per_goal[key]):
            if session.check(mapping.imports, implication, intro + proof):
                return proof, steps
        return None

    if result := solve(target, root=True):
        return intro + result[0]
    return None


def _order_formula(expr, constants):
    """Compile the pure universal order fragment from the kernel's scoped Expr."""
    tag, name, fields, args = _expr_spine(expr)
    if tag == "Lean.Expr.forallE":
        body = _order_formula(fields[2], constants)
        if _kernel_constant(fields[1], "Nat"):
            return lambda env, model, le: all(body((x, *env), model, le) for x in model[0])
        premise = _order_formula(fields[1], constants)
        # Push a dummy de Bruijn slot for the implication's proof binder.
        return lambda env, model, le: not premise(env, model, le) or body((None, *env), model, le)
    if name == "And":
        a, b = (_order_formula(arg, constants) for arg in args)
        return lambda env, model, le: a(env, model, le) and b(env, model, le)
    if not _standard_nat_relation(name, args):
        raise ValueError("outside the order fragment")

    def operand(term):
        tag, symbol, parts, params = _expr_spine(term)
        if tag == "Lean.Expr.bvar" and not params:
            return lambda env, model: env[int(parts[0])]
        if symbol == "OfNat.ofNat" and _standard_nat_literal(params):
            return operand(params[1])
        if symbol == "Nat.zero" and not params:
            value = 0
        elif tag == "Lean.Expr.lit" and (m := re.fullmatch(r"\(Lean.Literal.natVal (\d+)\)", parts[0])):
            value = int(m[1])
        else:
            raise ValueError("outside the order fragment")
        constants.add(value)
        return lambda env, model: model[1][value]

    a, b = map(operand, args[-2:])
    if name in ("GE.ge", "GT.gt"):
        a, b = b, a
    if name == "Eq":
        return lambda env, model, le: a(env, model) == b(env, model)
    if name == "Ne":
        return lambda env, model, le: a(env, model) != b(env, model)
    if name in ("Nat.lt", "LT.lt", "GT.gt"):
        return lambda env, model, le: a(env, model) != b(env, model) and (a(env, model), b(env, model)) in le
    return lambda env, model, le: (a(env, model), b(env, model)) in le


def _order_countermodel(mapping, session):
    """Return None outside the fragment and False if no model was certified.

    Interpret at most six positive numeral symbols plus bottom. Every
    assignment to universal variables is checked on the chosen finite order.
    """
    constants = {0}
    formulas = []
    for prop in (mapping.source, mapping.target):
        try:
            expr = _endpoint_expr(prop, mapping.imports, session)
        except ValueError:
            return False
        try:
            formulas.append(_order_formula(expr, constants))
        except ValueError:
            return None
    a, b = formulas
    if len(constants) > 7:
        return False
    # Two chains and the three-point fork with bottom. Check all universal
    # assignments, fixing 0 at bottom and preserving numeral order.
    for n, fork in ((2, False), (3, False), (3, True)):
        domain = tuple(range(n))
        le = tuple((x, y) for x in domain for y in domain
                   if x == y or x == 0 or (not fork and x < y))
        for values in product(domain, repeat=len(constants)-1):
            ordered = (0, *values)
            if not all((x, y) in le for x, y in zip(ordered, values)):
                continue
            interpretation = dict(zip(sorted(constants), ordered, strict=True))
            model = domain, interpretation
            if a((), model, le) and not b((), model, le):
                return dict(domain=domain, le=le, numerals=tuple(interpretation.items()))
    return False


@dataclass(frozen=True)
class FormalSeparation:
    verified: bool
    sep_prop: str = ""
    witness_proof: str | None = None
    rejection_reason: str | None = "UNPROVED_INSTANTIATED_PROPERNESS"
    reverse_proof: str | None = None
    countermodel: dict | None = None
    classification: str | None = None

    def __iter__(self):
        return iter((self.verified, self.sep_prop, self.witness_proof))

    def __getitem__(self, index):
        return tuple(self)[index]


def certify_instantiated_nonreversibility(pair, session) -> FormalSeparation:
    """Bounded offline separation after the Phase-2 denial has been sealed."""
    mapping = pair.mapping
    try:
        try:
            reverse = find_constructive_reverse_alias(mapping, session)
        except ValueError:
            # An exhausted search never reaches separation. Still distinguish
            # an unsupported predicate or dictionary in the audit record.
            _validate_prenex_endpoints(mapping, session)
            return FormalSeparation(False)
        _validate_prenex_endpoints(mapping, session, allow_custom=bool(reverse))
        if reverse:
            return FormalSeparation(False, rejection_reason="CONSTRUCTIVE_REVERSE_ALIAS", reverse_proof=reverse)
        _reverse_instances(mapping, session)  # Unsupported or over-budget searches cannot confer credit.
        xs, sep_prop = _pointwise_separation(mapping)
    except _OutsideCertifiedFragment:
        return FormalSeparation(False, rejection_reason="OUTSIDE_CERTIFIED_FRAGMENT")
    except (IndexError, TypeError, ValueError):
        return FormalSeparation(False)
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
            model = _order_countermodel(mapping, session)
            if model is False:
                break
            return FormalSeparation(True, sep_prop, proof, None, countermodel=model,
                                    classification="BOUNDED_STRUCTURAL_SEPARATION")
    return FormalSeparation(False, sep_prop)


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
    source_decl: str
    source_ast_digest: str
    dropped_hyp_path: tuple[int, ...]
    binder_substitutions: tuple[tuple[str, str], ...]
    theorem: _Theorem = field(repr=False, metadata={"wire": False})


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


# Use the inductive eliminator directly. List.Perm.length_eq in the pinned
# library has propext in its closure, so it cannot serve as a witness here.
_PERM_LENGTH = (
    "List.Perm.rec (motive := fun u v _ => u.length = v.length) rfl "
    "(fun _ {_ _} _ ih => congrArg Nat.succ ih) (fun _ _ _ => rfl) "
    "(fun {_ _ _} _ _ ih ih' => Eq.trans ih ih')"
)
# Direct Nat.lt/Nat.le lack the notation's Decidable instance. Pin the
# carrier so Lean can elaborate the comparison before unifying the operands.
_GUARD_TRUE = (
    "by first | exact List.Perm.swap _ _ _ | decide"
    " | (change (_ : Nat) < _; decide) | (change (_ : Nat) ≤ _; decide)"
)
_DECIDE_FALSE = "decide | (change ¬ ((_ : Nat) < _); decide) | (change ¬ ((_ : Nat) ≤ _); decide)"
_GUARD_FALSE = f"by first | (intro h; have p := {_PERM_LENGTH} h; revert p; decide) | {_DECIDE_FALSE}"


def _transition_points(domain):
    """A fixed constructor tape for proofs only. It never supplies a predicate."""
    head = next(_split(_strip(domain)), "").lstrip("@")
    if head == "List":
        return (*_CONSTRUCTORS["List"], "[0, 1]", "[1, 0]")
    if head == "Fin":
        return tuple(f"⟨{n}, by decide⟩" for n in range(3))
    if head == "Vector":
        return _CONSTRUCTORS["Vector"][-2:]
    return _values(domain)


def _guard_numeral(term, *, zero_only=False):
    """Recognize closed Nat constructors and the standard elaboration of a numeral."""
    while not zero_only and _head(term) == "Nat.succ" and term[0] == "app" and len(term[2]) == 1:
        term = term[2][0]
    if term == ["const", "Nat.zero"]:
        return True
    if _head(term) == "OfNat.ofNat" and term[0] == "app" and len(term[2]) == 3:
        typ, term, instance = term[2]
        if typ != ["const", "Nat"] or instance != ["app", ["const", "instOfNatNat"], [term]]:
            return False
    return term[0] == "nat" and (term[1] == "0" if zero_only else term[1].isdecimal())


def _admissible_transition_guard(guard, variables, binder_domains):
    """Match the scoped guard itself, including implicit arguments, before proof search."""
    if len(variables) not in (1, 2) or not variables <= binder_domains.keys() or guard[0] != "app":
        return False
    op, args = _head(guard), guard[2]
    if op == "Not" and len(args) == 1 and args[0][0] == "app" and _head(args[0]) == "Eq":
        op, args = "Ne", args[0][2]
    nat = ["const", "Nat"]
    projections = {"Fin.val": ("Fin", 1), "List.length": ("List", 1),
                   "Batteries.AssocList.length": ("Batteries.AssocList", 2)}

    def input_var(term, domain):
        if term[0] == "var" and term[1] in variables and binder_domains[term[1]] == domain:
            return term[1]

    def operand(term):
        if term[0] == "app" and _head(term) in projections:
            carrier, arity = projections[_head(term)]
            if len(term[2]) == arity + 1:
                # Compare the entire scoped domain before specialization. Even
                # a definitionally equal replacement can hide a predicate.
                return input_var(term[2][-1], ["app", ["const", carrier], term[2][:-1]])
        return input_var(term, nat)

    def standard_order(name, params):
        return len(params) == 4 and params[:2] == [nat, ["const", _NAT_ORDER_INSTANCES[name]]]

    # An index may itself carry an encoding, even when the binder matches.
    excluded = {"Bool", "Bool.true", "Bool.false", "decide", "Decidable.decide", "BEq", "BEq.beq",
                "List.contains", "List.elem", "List.mem", "List.Mem", "Membership", "Membership.mem",
                "Function.const", "Or", "And", "Eq", "Ne", "Not", "List.Perm", "Iff", "ite", "dite",
                *_FORBIDDEN_DICTIONARIES,
                # Only the fully checked applications below may use these constants.
                "OfNat.ofNat", *_NAT_ORDER_INSTANCES, *projections}

    def contains_encoding(term):
        # The inspector's path walker omits application heads. An implicit
        # type argument can itself be an application of a lambda.
        if term[0] == "app":
            name = _head(term)
            if name in _SIZE_INDICES:
                if len(term[2]) != _SIZE_INDICES[name] + 1:
                    return True
                index = term[2][-1]
                if not ((index[0] == "var" and index[1] in binder_domains) or _guard_numeral(index)):
                    return True
            if name == "OfNat.ofNat":
                return not _guard_numeral(term)
            if name in _NAT_ORDER_INSTANCES:
                if not standard_order(name, term[2]):
                    return True
            elif name in projections:
                if not operand(term):
                    return True
            elif contains_encoding(term[1]):
                return True
            return any(map(contains_encoding, term[2]))
        if term[0] in ("forall", "fun"):
            return contains_encoding(term[2]) or contains_encoding(term[3])
        if term[0] == "proj":
            return term[1] in excluded or contains_encoding(term[3])
        return _head(term) in excluded

    # Check the original domains before substituting constructors. Projection
    # indices must also match these domains exactly in operand() above.
    if any(map(contains_encoding, chain(binder_domains.values(), args))):
        return False

    if op == "List.Perm" and len(args) == 3 and len(variables) == 2:
        domain = ["app", ["const", "List"], args[:1]]
        return {input_var(t, domain) for t in args[1:]} == variables
    if op == "Ne" and len(args) == 3 and len(variables) == 1:
        typ, left, right = args
        sides = ((left, right), (right, left))
        if typ == nat:
            return any(operand(u) and _guard_numeral(c, zero_only=True) for u, c in sides)
        return (typ[0] == "app"
                and _head(typ) in ("List", "Batteries.AssocList", "RBTree.RBNode")
                and any(input_var(u, typ) and c == ["app", ["const", _head(typ) + ".nil"], typ[2]]
                        for u, c in sides))
    if op in _NAT_ORDER_INSTANCES:
        if not standard_order(op, args):
            return False
    elif op not in ("Nat.lt", "Nat.le") or len(args) != 2:
        return False
    left, right = args[-2:]
    if len(variables) == 2:
        return {operand(left), operand(right)} == variables
    return any(operand(u) and _guard_numeral(c) for u, c in ((left, right), (right, left)))


def _reserved_candidate(theorem):
    """Drop one independent guard from a homogeneous unary/binary client."""
    if not _authenticated(theorem):
        return None
    binders, conclusion = _telescope(theorem.expr)
    if not binders or not binders[-1][2] or any(p for _, _, p in binders[:-1]):
        return None
    proof, guard, _ = binders[-1]
    if (guard == conclusion
            or proof in _free_vars(conclusion)
            or (_head(conclusion) == "Eq" and conclusion[2][-2] == conclusion[2][-1])):
        return None
    subst = {v: "Nat" for v, d, _ in binders if d == ["sort", "1"]}
    for _, d, _ in binders[:-1]:
        if _head(d) in ("Fin", "Vector"):
            index = d[2][-1]
            if index[0] == "var":
                value = "3" if _head(d) == "Fin" else "2"
                if subst.setdefault(index[1], value) != value:
                    return None
    xs = tuple((v, _render(d, subst)) for v, d, _ in binders[:-1] if v not in subst)
    if len(xs) not in (1, 2) or len({d for _, d in xs}) != 1:
        return None
    binder_domains = {v: d for v, d, prop in binders[:-1] if not prop}
    variables = binder_domains.keys() - subst.keys()
    if (not _admissible_transition_guard(guard, variables, binder_domains)
            or any(_free_vars(term) - subst.keys() != variables for term in (guard, conclusion))):
        return None
    x, domain = xs[0]
    points = _transition_points(domain)
    if len(points) < 2:
        return None
    names = " ".join(dict(xs))
    binary = len(xs) == 2
    y = xs[1][0] if binary else "otherPoint"
    g, c = _render(guard, subst), _render(conclusion, subst)
    guarded = f"({g})" if binary else f"({g}) ∧ ({_render(guard, {**subst, x: y})})"
    # Precommit bounded tactics, leaving all proof replay to the verifier.
    # Every alternative operates on the actual AST-derived goal.
    old = "by intro h; first " + " ".join(
        f"| (have p := h {' '.join(args)}; revert p; first | {_DECIDE_FALSE})"
        for args in product(points, repeat=len(xs)))
    attainment = (
        f"by intro {names} h; first | exact Nat.le_of_lt h | exact Nat.pred_lt h "
        "| exact Nat.lt_succ_of_le h | exact Nat.pred_lt (Ne.symm h) | exact Nat.pred_lt (Nat.ne_of_gt h) "
        f"| exact {_PERM_LENGTH} h "
        f"| (cases {x} <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _)"
    )
    proofs = _GUARD_TRUE if binary else f"{_GUARD_TRUE}, {_GUARD_TRUE}"
    witness = "by first " + " ".join(
        f"| exact ⟨{a}, {b}, {proofs}, by decide⟩" for a, b in product(points, repeat=2) if a != b)
    return FormalTransitionCandidate(
        theorem.module, _close(xs, c), _close(xs, f"({g}) → ({c})"),
        f"∃ ({x} {y} : {domain}), {guarded} ∧ {x} ≠ {y}",
        f"fun h {names} _ => h {names}", old, attainment, witness, binary,
        theorem.name, theorem.ast_digest, (3,) * (len(binders) - 1) + (2,),
        tuple(subst.items()), theorem)


def _replay_transition_ast(candidate, theorem, imports, session):
    """Rebuild both propositions from the original telescope and check rfl."""
    subst = dict(candidate.binder_substitutions)
    binders, _ = _telescope(theorem.expr)
    binder_domains = {v: d for v, d, prop in binders[:-1] if not prop}
    variables = binder_domains.keys() - subst.keys()
    if not binders or not _admissible_transition_guard(binders[-1][1], variables, binder_domains):
        return False
    # Re-elaborate the entire specialized guard in its telescope, preserving
    # implicit arguments and any dictionary-valued subterm of a domain.
    xs = tuple((v, _render(d, subst)) for v, d in binder_domains.items() if v in variables)
    guard = _close(xs, _render(binders[-1][1], subst))
    try:
        _check_standard_dictionaries(_endpoint_expr(guard, imports, session), imports, session)
    except (IndexError, TypeError, ValueError):
        return False

    def replay(node, path, drop):
        if node[0] != "forall":
            return _render(node, subst)
        _, name, domain, tail, prop = node
        body = replay(tail, (*path, 3), drop)
        if name in subst or (drop and prop and (*path, 2) == candidate.dropped_hyp_path):
            return body
        return f"(∀ ({name} : {_render(domain, subst)}), {body})"

    return all(session.check(imports, f"({prop}) = ({replay(theorem.expr, (), drop)})", "rfl")
               for prop, drop in ((candidate.old_prop, True), (candidate.new_prop, False)))


def _old_guard_invariant(candidate, imports, session):
    """O5. Church-encode the least equality/Boolean grammar over the inputs."""
    xs, body = _spine(candidate.new_prop)
    guard = next(_split(body, "→"))
    domain = xs[0][1]
    arity = len(xs)
    names = " ".join(dict(xs))
    good = bad = None
    # Binary points must have identical equality patterns. O4 permits
    # searching just off the diagonal. The kernel checks this again below.
    for args in product(_transition_points(domain), repeat=arity):
        if len(set(args)) != arity:
            continue
        instance = _instantiate(guard, dict(zip(dict(xs), args, strict=True)))
        if good is None and session.check(imports, instance, _GUARD_TRUE):
            good = " ".join(args)
        elif bad is None and session.check(imports, f"¬ ({instance})", _GUARD_FALSE):
            bad = " ".join(args)
        if good and bad:
            break
    if good is None or bad is None:
        return None

    pred = " → ".join([domain] * arity + ["Prop"])
    grammar = f"InOldGuard{arity}"
    # For each equality and each Boolean constructor, supply its closure
    # proof for the invariant R p := (p good ↔ p bad). No propext required.
    rules = [(f"R (fun {names} => {b})", "Iff.rfl") for b in ("True", "False")]
    for x, y in product(dict(xs), repeat=2):
        rules.append((f"R (fun {names} => {x} = {y})", "(by decide)"))
    rules.append((f"∀ p, R p → R (fun {names} => ¬ p {names})",
                  "(fun _ h => not_congr h)"))
    for op, lemma in (("∧", "and_congr"), ("∨", "or_congr"), ("→", "imp_congr")):
        rules.append((f"∀ p q, R p → R q → R (fun {names} => p {names} {op} q {names})",
                      f"(fun _ _ h k => {lemma} h k)"))
    constructors = " → ".join(f"({r})" for r, _ in rules)
    cases = " ".join(case for _, case in rules)
    invariant = f"∀ P, {grammar} P → (P {good} ↔ P {bad})"
    statement = (
        f"let G : {pred} := fun {names} => {guard}; "
        f"let {grammar} : ({pred}) → Prop := fun P => "
        f"∀ R : ({pred}) → Prop, {constructors} → R P; "
        f"({invariant}) ∧ G {good} ∧ ¬ G {bad} ∧ ¬ {grammar} G"
    )
    proof = (
        f"by intro G {grammar}; "
        f"have inv : {invariant} := fun P hp => hp (fun p => p {good} ↔ p {bad}) {cases}; "
        f"have yes : G {good} := ({_GUARD_TRUE}); "
        f"have no : ¬ G {bad} := ({_GUARD_FALSE}); "
        "exact ⟨inv, yes, no, fun h => no ((inv G h).mp yes)⟩"
    )
    return dict(grammar=grammar, good=good, bad=bad, statement=statement, proof=proof,
                verified=session.check(imports, statement, proof))


def verify_v2_formal_transition(candidate, imports, session, source_theorem=None) -> dict:
    """Authenticate the client, replay the edit, then require O1 through O5."""
    c = candidate
    if (type(c) is not FormalTransitionCandidate or not is_v2_proper_imports(imports)
            or type(c.family) is not str or c.family not in V2_PROPER_IMPORTS
            or imports != V2_PROPER_IMPORTS[c.family]
            or _reserved_candidate(source_theorem) != c
            or not _nonidentity_source(source_theorem, imports, session)
            or not _replay_transition_ast(c, source_theorem, imports, session)):
        return dict(verified=False, obligations={}, rejection_reason="INVALID_TRANSITION_SOURCE")
    checks = (
        (f"({c.old_prop}) → ({c.new_prop})", c.embedding_proof),
        (f"¬ ({c.old_prop})", c.old_refutation_proof),
        (c.new_prop, c.new_attainment_proof),
        (c.guard_witness_prop, c.guard_witness_proof),
    )
    results = {f"O{i}": session.check(imports, statement, proof)
               for i, (statement, proof) in enumerate(checks, 1)}
    binding = _guard_obligation(c, imports, session)
    results["O4"] = results["O4"] and binding
    invariant = _old_guard_invariant(c, imports, session) if all(results.values()) else None
    results["O5"] = bool(invariant and invariant["verified"])
    return dict(verified=all(results.values()), obligations=results, guard_bound=binding,
                ast_replayed=True, old_guard_invariant=invariant, imports=imports,
                toolchain_hash=_TOOLCHAIN, allowed_axioms=[])


def formal_transitions(arena, goals, session=None):
    if session is None:
        session = _V2_ACTIVE.get() or maps._ACTIVE.get()
    result = []
    for item in arena["transition_clients"]:
        group, client = item["group"], item["client"]
        theorem = goals[group, client]
        if (not _authenticated(theorem, session)
                or item["split"] != "Eval" or item["stream_kind"] != "reserved"
                or item["challenge_receipt"] != theorem.receipt
                or (group, client) != (theorem.module, theorem.name)):
            raise ValueError("invalid formal transition origin")
        origin = inspector._Origin(group, "Eval", client, "reserved", item["id"], theorem.receipt)
        imports = V2_PROPER_IMPORTS[group]
        candidate = _reserved_candidate(theorem)
        if candidate is not None and _nonidentity_source(theorem, imports, session):
            result.append((origin, imports, candidate))
    return tuple(result)
