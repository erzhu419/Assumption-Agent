"""Positive Stage-0 maps B → τ(A), separate from both negative proofs.

The source of each map is already expressed in its translated coordinates.
The positive verifier never receives a witness, evidence store or solver.
Only target_exclusion can combine a map with a live source certificate.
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
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from ..adapters import lean435_verifier as lean
from ..adapters.lean435_verifier import Lean435, _term
from ..core.engine import _live
from ..core.schema import (
    ContextRecord, CoreState, EvidenceStatus as S, VerifierReceipt, canonical_semantic_hash,
)


# Canonical numeric covariates from the eight admitted parsers. In particular
# a lag is a distinct field, never a wildcard for the response or its proxies.
_INPUTS = frozenset({
    "voltage", "age_days", "cement", "slag", "fly_ash", "water", "superplasticizer",
    "coarse_aggregate", "fine_aggregate", "cooler", "valve", "pump_leak", "accumulator",
    "batch", "gas_class", "concentration", "wconfid", "pctid", "month", "hour", "day",
    "year", "aridity", "num_reservoir", "no_gw_perc", "sand_perc", "catchment_area",
    "elev_mean", "dpsbar", "precipitation_cehgear_lag_1d", "pet_chess_lag_1d",
    "temperature_chess_lag_1d", "discharge_spec_lag_1d", "load_lag",
    *(f"{channel}_{stat}" for channel in (
        "ts1", "ts2", "ts3", "ts4", "vs1", "fs1", "fs2", "ps1", "ps2", "ps3",
        "ps4", "ps5", "ps6", "eps1") for stat in ("mean", "std")),
    *(f"f{i}" for i in range(9, 129, 8)),
    *(f"{field}_lag_{hour}h" for field in ("pm2_5", "temp", "pres", "dewp", "rain", "wspm")
      for hour in range(24, 48)),
})
# Keep existing K0-1 catalog claims replayable. Neither field is eligible
# for the K0-3 grid, which checks the admitted set above independently.
_CATALOG_INPUTS = _INPUTS | {"cycle_index", "floor"}
_UNITS = MappingProxyType({
    "day": ("time in days", 1), "km²": ("area", 1), "%": ("percent", 1),
    "1": ("scalar", 1), "Hz": ("frequency", 1), "kHz": ("frequency", 1000),
    "A": ("current", 1), "mA": ("current", Fraction(1, 1000)),
    "V": ("voltage", 1), "mV": ("voltage", Fraction(1, 1000)),
    "Pa": ("pressure", 1), "MPa": ("pressure", 1_000_000),
    "W": ("power", 1), "kW": ("power", 1000),
    "Ah": ("charge", 1), "mAh": ("charge", Fraction(1, 1000)),
    "Ω": ("resistance", 1), "kΩ": ("resistance", 1000),
    "μg/m³": ("mass concentration", 1), "mg/m³": ("mass concentration", 1000),
    "mm/day": ("discharge", 1), "m/day": ("discharge", 1000),
    "°C": ("celsius", 1), "m/s²": ("acceleration", 1), "dBm": ("dBm", 1),
})


def _rational(x):
    return type(x) in (int, Fraction)


@dataclass(frozen=True)
class ArenaAClaim:
    """∀ x ∈ domain, guard(x) → slope*x + intercept ≥ lower, in the given unit.

    Guards are exact closed intervals on a single authorized input. The
    coefficients describe a hard contract, never fitted residuals or labels.
    """

    input_field: str
    domain: tuple[Fraction, ...]
    unit: str
    slope: Fraction
    intercept: Fraction
    lower: Fraction = Fraction(0)
    guard: tuple[Fraction, Fraction] | None = None

    def __post_init__(self):
        def rational(value):
            if not _rational(value):
                raise ValueError("an exact rational is required")
            return Fraction(value)

        domain = tuple(sorted(map(rational, self.domain)))
        if len(set(domain)) != len(domain):
            raise ValueError("duplicate domain point")
        object.__setattr__(self, "domain", domain)
        for name in ("slope", "intercept", "lower"):
            object.__setattr__(self, name, rational(getattr(self, name)))
        if self.guard is not None:
            object.__setattr__(self, "guard", tuple(map(rational, self.guard)))

    def in_scope(self, x):
        return self.guard is None or self.guard[0] <= x <= self.guard[1]

    def effective_domain(self):
        return tuple(x for x in self.domain if self.in_scope(x))

    def valid(self):
        return (
            type(self.input_field) is str and self.input_field in _CATALOG_INPUTS
            and type(self.unit) is str and self.unit in _UNITS
            and type(self.domain) is tuple and all(map(_rational, self.domain))
            and len(set(self.domain)) == len(self.domain)
            and all(map(_rational, (self.slope, self.intercept, self.lower)))
            and (self.guard is None or (type(self.guard) is tuple and len(self.guard) == 2
                                       and all(map(_rational, self.guard))))
            and any(map(self.in_scope, self.domain))
        )

    def normalized(self):
        dimension, scale = _UNITS[self.unit]
        return dimension, self.slope * scale, self.intercept * scale, self.lower * scale


@dataclass(frozen=True)
class ArenaAMap:
    source: ArenaAClaim
    target: ArenaAClaim
    kind: str

    def verify(self) -> bool:
        a, b = self.source, self.target
        if (type(a) is not ArenaAClaim or type(b) is not ArenaAClaim or type(self.kind) is not str
                or not a.valid() or not b.valid() or a.input_field != b.input_field
                or a.normalized() != b.normalized()):
            return False
        source, target = a.effective_domain(), b.effective_domain()
        if not set(source) <= set(target):
            return False
        if self.kind == "DOMAIN_INCLUSION":
            return a.unit == b.unit and a.guard == b.guard
        if self.kind == "SCOPE_RESTRICTION":
            # The source guard must entail the target guard for arbitrary x.
            return a.unit == b.unit and (b.guard is None or (
                a.guard is not None and b.guard[0] <= a.guard[0] <= a.guard[1] <= b.guard[1]))
        return self.kind == "DIMENSIONAL_UNIT_IDENTITY" and a.guard == b.guard and source == target


# Positive Nat propositions and a closed proof spine. In particular neither
# statements nor proofs can introduce local definitions, tactics or imports.
_NAT_TERM = r"(?:\b(?:n|min|max|Nat\.succ)\b|[0-9()+* /%-])+"
_CLAIM = re.compile(r"(?:∀|forall ) *n *(?:: *Nat *)?, *" + _NAT_TERM + r"[=≤<]" + _NAT_TERM)
_COMBINATORS = frozenset({
    "Nat.succ.inj", "Nat.add_left_cancel", "Nat.add_right_cancel", "Eq.symm",
    "congrArg Nat.succ", "Nat.succ_le_succ", "Nat.le_of_succ_le_succ", "Nat.le_of_lt",
    "Nat.succ_lt_succ", "Nat.lt_of_succ_lt_succ",
})


def _positive(proof: str) -> bool:
    """The sole leaf is an instantiation of the positive target hypothesis."""
    term = " ".join(proof.split())
    intro = re.match(r"fun (hB|h) (?:=> fun )?n => ", term)
    if not intro:
        return False
    term = term[intro.end():].strip()
    while "(" in term:
        op, _, inner = term.partition("(")
        if op.strip() not in _COMBINATORS or not inner.endswith(")"):
            return False
        term = inner[:-1].strip()
    return term == intro[1] + " n"


def _lean(statement: str, proof: str) -> bool:
    # Fixed header, no bridge, fresh bwrap, kernel replay and transitive
    # type/value quarantine. A missing pin or sandbox cannot certify a map.
    try:
        report = Lean435("B1").verify(statement, proof)
    except (OSError, RuntimeError, ValueError):
        return False
    return report["passed"] and not report["axioms"] and not report["forbidden_hits"]


def _nat_claim(statement):
    return (type(statement) is str and len(statement) <= 4096 and _term(statement)
            and _CLAIM.fullmatch(" ".join(statement.split())) is not None)


@dataclass(frozen=True)
class ArenaBMap:
    source: str
    target: str
    proof: str

    @property
    def implication(self):
        return f"({self.target}) → ({self.source})"

    def verify(self) -> bool:
        return (_nat_claim(self.source) and _nat_claim(self.target)
                and type(self.proof) is str and len(self.proof) <= 4096
                and _positive(self.proof) and _lean(self.implication, self.proof))


def claim_id(statement: ArenaAClaim | str) -> str:
    """Bind the Core claim to the exact statement used in both checks."""
    if type(statement) is ArenaAClaim:
        statement = (statement.input_field, statement.effective_domain(), statement.normalized())
    return canonical_semantic_hash(("stage0", statement))


def source_refutation(source: ArenaAClaim | str, witness: Fraction | str,
                      context_digest: str) -> VerifierReceipt | None:
    """Check just the source. Arena A takes an exact input, Arena B a proof."""
    if type(source) is ArenaAClaim:
        valid = (source.valid() and _rational(witness) and witness in source.domain and source.in_scope(witness)
                 and source.slope * witness + source.intercept < source.lower)
    else:
        valid = (_nat_claim(source) and type(witness) is str
                 and _lean(f"¬ ({source})", witness))
    if not valid:
        return None
    return VerifierReceipt(canonical_semantic_hash((source, witness, context_digest)),
                           claim_id(source), context_digest, S.T_MINUS_C0, verified=True)


def target_exclusion(mapping: ArenaAMap | ArenaBMap, state: CoreState,
                     witness_id: str, witness: Fraction | str) -> VerifierReceipt | None:
    """Recheck the map, liveness and source denial before contravariant reuse."""
    if type(mapping) not in (ArenaAMap, ArenaBMap) or not mapping.verify():
        return None
    source = next((e for e in state.evidence if e.evidence_id == witness_id), None)
    target = claim_id(mapping.target)
    if (not source or source.status != S.T_MINUS_C0 or source.claim_id != claim_id(mapping.source)
            or target == source.claim_id or not any(
                c.claim_id == target and ContextRecord(c.context_id, source.context_digest) in state.contexts
                for c in state.claims)):
        return None
    dependencies = ((source.evidence_id, source.version),)
    if not _live(state, dependencies) or source.receipt != source_refutation(
            mapping.source, witness, source.context_digest):
        return None
    if type(mapping) is ArenaBMap:
        # Check the whole application too. The source proof is outside the
        # scope of hB. The caller supplies no target-denial proof.
        a, b = mapping.source, mapping.target
        application = (f"(fun refute hB => refute (({mapping.proof} : {mapping.implication}) hB)"
                       f" : ¬ ({a}) → ¬ ({b})) ({witness} : ¬ ({a}))")
        if not _lean(f"¬ ({b})", application):
            return None
    return VerifierReceipt(
        canonical_semantic_hash(mapping), target, source.context_digest, S.T_MINUS_C0,
        verified=True, dependencies=dependencies, witness_id=witness_id, translation_checked=True,
        entailment_checked=True, neg_rechecked=True, direction="TARGET_IMPLIES_SOURCE",
    )


# The external panel is intentionally independent of the legacy Nat grammar.
BATTERIES_SHA256 = "161044bb2725d7a9b956332062e7f72c34508843dc77056a37219f5dae059f7e"
BATTERIES_IMPORTS = (
    "Batteries.Data.Vector.Basic", "Batteries.Data.AssocList.Basic",
    "Batteries.Recycling.RBTree.Basic", "Batteries.Data.Fin.Basic", "Batteries.Data.List.Basic",
)
BATTERIES_RULES = (
    "UNIV_SPECIALIZE", "GUARD_DROP", "CONJ_PROJ_LEFT", "CONJ_PROJ_RIGHT", "EQ_TO_LE", "CONGR_ARG",
)
_UNSAFE = re.compile(
    r"\b(?:by|let|have|where|False|Empty|PEmpty|absurd|nomatch|match|cases|induction|"
    r"contradiction|sorry|axiom|Classical|Decidable|import|show|do|if|then|else)\b"
)
_IDENT = r"[A-Za-z_][a-zA-Z0-9_']*"
_TOKEN = re.compile(rf"{_IDENT}(?:\.{_IDENT})*|[0-9]+|=>|\.[12]|[^\s]")
# Only constructors and data operations can supplement the bound arguments.
# An arbitrary (even perfectly well-typed) Lean constant could be a denial.
_DATA = frozenset({
    "Nat.succ", "Nat.pred", "Nat.add", "Nat.mul", "Nat.zero", "Nat.sub",
    "List.length", "List.cons", "List.nil", "List.reverse", "List.map", "List.append",
    "Fin.val", "Fin.succ", "Vector.toList", "Vector.toArray", "Vector.replicate",
    "Batteries.AssocList.length", "Batteries.AssocList.nil", "Batteries.AssocList.toList",
    "RBTree.RBNode.toList", "RBTree.RBNode.nil", "RBTree.RBSet.empty", "RBTree.RBMap.empty",
})
_RESERVED = {"_", "hB", "fun", "And", "Eq", "Nat", "congrArg",
             *(name.partition(".")[0] for name in _DATA)}


def _batteries_prop(text):
    return (type(text) is str and len(text) <= 4096 and _term(text)
            and not _UNSAFE.search(text) and not re.search(r"\b(?:fun|Not|sorryAx)\b|[¬λ]", text)
            and re.fullmatch(r"[\w\s.(),:\[\]⟨⟩∀→∧∨≤≥=<>+*/%'|-]+", text) is not None)


def canonical_batteries_claim(statement: str) -> str:
    """Token and binder normalization for the enumerator's prenex propositions."""
    tokens = _TOKEN.findall(statement)
    bound = {}
    result = []
    names = None
    depth = 0
    for token in tokens:
        if token in ("forall", "∀"):
            token, names = "∀", True
        elif names is not None and token == "(":
            depth += 1
            if depth == 1:
                names = True
        elif names is not None and token == ")":
            depth -= 1
        elif names is not None and token == ":":
            names = False
        elif token == "," and depth == 0:
            names = None
        elif names and re.fullmatch(_IDENT, token):
            bound[token] = f"@{len(bound)}"
        name, dot, field = token.partition(".")
        result.append(bound.get(name, name) + dot + field)
    return " ".join(result)


def _positive_batteries(proof, rule_kind) -> bool:
    """Recognize a closed, single-use hB spine. No reduction or search here."""
    if (type(rule_kind) is not str or rule_kind not in BATTERIES_RULES or type(proof) is not str
            or len(proof) > 4096 or not _term(proof) or _UNSAFE.search(proof)):
        return False
    intro, arrow, body = proof.partition("=>")
    args = intro.split()
    if not arrow or args[:2] != ["fun", "hB"]:
        return False
    binders = args[2:]
    if rule_kind == "GUARD_DROP":
        if not binders or binders.pop() != "_":
            return False
    if (len(set(binders)) != len(binders)
            or any(not re.fullmatch(_IDENT, v) or v in _RESERVED for v in binders)):
        return False

    # A parenthesized application is one argument. Keep brackets on list
    # literals distinct, so no syntax can be spliced through parentheses.
    stack = [[]]
    for token in _TOKEN.findall(body):
        if token == "(":
            if len(stack) > 16:
                return False
            stack.append([])
        elif token == ")":
            if len(stack) == 1 or not stack[-1]:
                return False
            group = stack.pop()
            stack[-1].append(group)
        elif token == "]" and stack[-1] and stack[-1][-1] == "[":
            stack[-1][-1] = "[]"
        else:
            stack[-1].append(token)
    if len(stack) != 1:
        return False

    def data(arg):
        if isinstance(arg, list):
            # A binder can be passed as data but cannot be called as an
            # auxiliary function (which might produce a contradiction).
            return isinstance(arg[0], str) and arg[0] in _DATA and all(map(data, arg[1:]))
        return arg in binders or arg in _DATA or arg == "[]" or arg.isdecimal()

    def leaf(expr):
        if isinstance(expr, str):
            return expr == "hB"
        return expr[0] == "hB" and all(map(data, expr[1:]))

    term = stack[0]
    if not term:
        return False
    if rule_kind in ("UNIV_SPECIALIZE", "GUARD_DROP"):
        return leaf(term) and (len(term) > 1 or rule_kind == "GUARD_DROP")
    if rule_kind in ("CONJ_PROJ_LEFT", "CONJ_PROJ_RIGHT"):
        proj, index = ("And.left", ".1") if rule_kind == "CONJ_PROJ_LEFT" else ("And.right", ".2")
        return len(term) == 2 and (
            (term[0] == proj and leaf(term[1])) or (term[1] == index and leaf(term[0])))
    if rule_kind == "EQ_TO_LE" and len(term) == 2 and term[0] == "Nat.le_of_eq":
        eq = term[1]
        return leaf(eq) or (isinstance(eq, list) and len(eq) == 2 and eq[0] == "Eq.symm" and leaf(eq[1]))
    return (rule_kind == "CONGR_ARG" and len(term) == 3 and term[0] == "congrArg"
            and data(term[1]) and leaf(term[2]))


# One bwrap per proper import. Only the compiled import environment persists.
# Each request re-enters the pristine command state, so neither an earlier
# negative proof nor any submitted declaration is visible to a later map.
_CHECKER = """
open Lean Elab

def verifyRequest (env : Environment) (state : Command.State) (banned : NameSet)
    (excluded : TypeIndex) (source : String) (positive : Bool) : IO Bool := do
  let ctx := Parser.mkInputContext source "<stdin>"
  let (_, ps, messages) ← Parser.parseHeader ctx
  if messages.hasErrors then return false
  let s ← IO.processCommands ctx ps state
  if s.commandState.messages.hasErrors then return false
  let checked := s.commandState.env
  let some ci := checked.find? `Submitted | return false
  if positive then
    let .forallE _ target source _ := ci.type | return false
    let .ok ty := Kernel.check env {} target | return false
    if !ty.isProp || (← equivalent env target source) then return false
  for name in [`Submitted, `Replayed] do
    match ← closure checked banned excluded {} name with
    | .error _ => return false
    | .ok _ => pure ()
  return true

unsafe def main (args : List String) : IO Unit := do
  let header ← IO.FS.readFile "Header.lean"
  let ctx := Parser.mkInputContext header "<header>"
  let opts := autoImplicit.set (Elab.async.set {} false) false
  let (header, _, messages) ← Parser.parseHeader ctx
  enableInitializersExecution
  let (env, messages) ← processHeader header opts messages ctx (mainModule := `Client)
  if messages.hasErrors then throw (IO.userError "invalid import environment")
  let banned := NameSet.ofList (args.map String.toName)
  let mut excluded : TypeIndex := {}
  for name in banned do
    let some ci := env.find? name | throw (IO.userError s!"missing exclusion {name}")
    excluded ← indexType env excluded ci
  let state := Command.mkState env messages opts
  let input ← IO.getStdin
  let out ← IO.getStdout
  out.putStrLn "READY"
  out.flush
  repeat
    let line ← input.getLine
    if line.isEmpty then return
    let .ok json := Json.parse line | throw (IO.userError "bad request")
    let .ok (positive, source) := fromJson? (α := Bool × String) json
      | throw (IO.userError "bad term")
    let ok ← verifyRequest env state banned excluded source positive
    out.putStrLn (if ok then "PASS" else "REJECT")
    out.flush
"""


def _prepare_family(release, root, module):
    """Copy only the pinned Basic module and its actual transitive sources."""
    from .k0_admission import _AUDIT
    from .k0_catalog import ARENA_B_CLASSES

    ordered = []
    forbidden = {c.candidates[0].module for c in ARENA_B_CLASSES}

    def visit(name):
        if name in forbidden:
            raise ValueError("solution module in proper import closure")
        path = name.replace(".", "/") + ".lean"
        destination = root / path
        if destination.exists():
            return
        src = release.read("batteries-4.35.0/" + path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(src)
        for dep in re.findall(rb"^(?:(?:public|meta|private) +)*import +(Batteries\.[\w.]+)", src, re.M):
            visit(dep.decode())
        ordered.append(path)

    if module != "Init":
        visit(module)
    (root / "Header.lean").write_text("prelude\nimport Init\n" +
                                     ("" if module == "Init" else f"import {module}\n"))
    # Reuse exactly the screened type+value closure and semantic alias
    # quarantine. Zero trust axioms are needed for constructive certificates.
    audit, marker, _ = _AUDIT.partition("def sourceOrder")
    if not marker or "[TRUST]" not in audit:
        raise ValueError("missing K0 quarantine")
    script = "import Lean.Elab.Frontend\n" + audit.replace("[TRUST]", "([] : List Name)") + _CHECKER
    (root / "Check.lean").write_text(script)
    return ("cp -R /src/. .\n" + "".join(f"lean -j1 -o {p[:-5]}.olean {p} >&2\n" for p in ordered)
            + 'exec lean -j1 --run Check.lean "$@"\n')


@contextmanager
def _family_worker(release, module):
    from .k0_admission import _exposed_m0_targets

    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile() as errors:
        build = _prepare_family(release, Path(temp), module)
        command = (*lean._BASE, *lean._TOOLS, "--ro-bind", temp, "/src", "--remount-ro", "/",
                   "--", "/bin/sh", "-ec", build, "check", *sorted(_exposed_m0_targets()))
        with subprocess.Popen(command, env={}, start_new_session=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=errors) as worker:
            def response(choices, timeout):
                if not select.select([worker.stdout], [], [], timeout)[0]:
                    raise RuntimeError("Lean check timed out")
                line = worker.stdout.readline().strip()
                if line not in choices:
                    errors.seek(0)
                    raise RuntimeError(f"Batteries driver failed: {line!r} {errors.read(1024)!r}")
                return line

            def check(source):
                worker.stdin.write(json.dumps(source, ensure_ascii=False).encode() + b"\n")
                worker.stdin.flush()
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


def _proper_imports(imports):
    return (type(imports) is tuple and all(type(i) is str for i in imports)
            and len(imports) == len(set(imports)) and 1 <= len(imports) <= 2
            and set(imports).issubset((*BATTERIES_IMPORTS, "Init"))
            and len(set(imports) - {"Init"}) <= 1)


class _BatteriesSession:
    def __init__(self, stack, archive, release):
        self._stack, self.archive, self._release = stack, archive, release
        self._workers = {}
        self._results = {}

    def check(self, imports, statement, proof, *, positive=False):
        if not _proper_imports(imports) or not all(type(s) is str and _term(s) for s in (statement, proof)):
            return False
        module = next((m for m in imports if m != "Init"), "Init")
        if module not in self._workers:
            self._workers[module] = self._stack.enter_context(_family_worker(self._release, module))
        key = module, statement, proof, positive
        if key not in self._results:
            source = (f"theorem Submitted : ({statement}) := (\n{proof}\n)\n"
                      f"theorem Replayed : ({statement}) := @Submitted\n")
            self._results[key] = self._workers[module]((positive, source))
        return self._results[key]


_ACTIVE = ContextVar("batteries_session", default=None)


@contextmanager
def batteries_session(archive):
    """Use verified bytes and family-private tmpfs snapshots for one run."""
    archive = Path(archive).resolve()
    data = archive.read_bytes()
    if sha256(data).hexdigest() != BATTERIES_SHA256:
        raise ValueError("unexpected Batteries archive")
    active = _ACTIVE.get()
    if active is not None and active.archive == archive:
        yield active
        return
    lean._check_pins()
    if not lean._isolation()["passed"]:
        raise ValueError("unqualified Lean or bubblewrap")
    with zipfile.ZipFile(io.BytesIO(data)) as release, ExitStack() as stack:
        session = _BatteriesSession(stack, archive, release)
        token = _ACTIVE.set(session)
        try:
            yield session
        finally:
            _ACTIVE.reset(token)


def _kernel_check(archive, imports, statement, proof, *, positive=False):
    if not _proper_imports(imports):
        return False
    try:
        with batteries_session(archive) as session:
            return session.check(imports, statement, proof, positive=positive)
    except (ValueError, TypeError, FileNotFoundError):
        return False
    except (OSError, RuntimeError):
        # Abort a live census on infrastructure failure. A standalone
        # verifier without its archive, toolchain or sandbox cannot certify.
        if _ACTIVE.get() is not None:
            raise
        return False


@dataclass(frozen=True)
class BatteriesPositiveMap:
    imports: tuple[str, ...]
    source: str
    target: str
    proof: str
    rule_kind: str

    @property
    def implication(self):
        return f"({self.target}) → ({self.source})"

    def verify(self, archive) -> bool:
        return (_batteries_prop(self.source) and _batteries_prop(self.target)
                and canonical_batteries_claim(self.source) != canonical_batteries_claim(self.target)
                and _positive_batteries(self.proof, self.rule_kind)
                and _kernel_check(archive, self.imports, self.implication, self.proof, positive=True))


def batteries_source_refutation(imports, source, witness, context_digest, archive) -> VerifierReceipt | None:
    if (not _batteries_prop(source) or type(witness) is not str or not _term(witness)
            or type(context_digest) is not str or not context_digest
            or not _kernel_check(archive, imports, f"¬ ({source})", witness)):
        return None
    digest = canonical_semantic_hash((BATTERIES_SHA256, imports, source, witness, context_digest))
    return VerifierReceipt(digest, claim_id(source), context_digest, S.T_MINUS_C0, verified=True)


def batteries_target_exclusion(mapping, state, witness_id, witness, archive) -> VerifierReceipt | None:
    """Use a live ¬A to discharge ¬B. The map receives no negative evidence."""
    if type(mapping) is not BatteriesPositiveMap or not mapping.verify(archive):
        return None
    source = next((e for e in state.evidence if e.evidence_id == witness_id), None)
    a, b = mapping.source, mapping.target
    if (not source or source.status != S.T_MINUS_C0 or source.claim_id != claim_id(a)
            or not all(any(c.claim_id == claim_id(q) and
                           ContextRecord(c.context_id, source.context_digest) in state.contexts
                           for c in state.claims) for q in (a, b))):
        return None
    dependencies = ((source.evidence_id, source.version),)
    if not _live(state, dependencies):
        return None
    receipt = batteries_source_refutation(mapping.imports, a, witness, source.context_digest, archive)
    if receipt is None or source.receipt != receipt:
        return None
    application = (f"(fun refute hB => refute (({mapping.proof} : {mapping.implication}) hB)"
                   f" : ¬ ({a}) → ¬ ({b})) ({witness} : ¬ ({a}))")
    if not _kernel_check(archive, mapping.imports, f"¬ ({b})", application):
        return None
    return VerifierReceipt(
        canonical_semantic_hash((BATTERIES_SHA256, mapping)), claim_id(b), source.context_digest,
        S.T_MINUS_C0, verified=True, dependencies=dependencies, witness_id=witness_id,
        translation_checked=True, entailment_checked=True, neg_rechecked=True,
        direction="TARGET_IMPLIES_SOURCE",
    )
