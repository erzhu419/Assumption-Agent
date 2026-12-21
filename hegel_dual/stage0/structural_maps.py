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
    "hour": ("time in days", Fraction(1, 24)), "‰": ("percent", Fraction(1, 10)),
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
            return a.unit == b.unit and a.guard == b.guard and set(a.domain) <= set(b.domain)
        if a.domain != b.domain:
            return False
        if self.kind == "SCOPE_RESTRICTION":
            # The source guard must entail the target guard for arbitrary x.
            return a.unit == b.unit and (b.guard is None or (
                a.guard is not None and b.guard[0] <= a.guard[0] <= a.guard[1] <= b.guard[1]))
        return self.kind == "DIMENSIONAL_UNIT_IDENTITY" and a.unit != b.unit and a.guard == b.guard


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
    "Nat", "Nat.succ", "Nat.pred", "Nat.add", "Nat.mul", "Nat.zero", "Nat.sub",
    "List.length", "List.cons", "List.nil", "List.reverse", "List.map", "List.append",
    "Fin.val", "Fin.succ", "Fin.last", "Vector.toList", "Vector.toArray", "Vector.replicate",
    "Batteries.AssocList.length", "Batteries.AssocList.nil", "Batteries.AssocList.toList",
    "Batteries.AssocList.cons", "RBTree.RBNode.node", "RBTree.RBColor.black",
    "RBTree.RBSet.single", "RBTree.RBMap.single",
    "RBTree.RBNode.toList", "RBTree.RBNode.nil", "RBTree.RBSet.empty", "RBTree.RBMap.empty",
})
_RESERVED = {"_", "hB", "fun", "And", "Eq", "Nat", "congrArg",
             *(name.partition(".")[0] for name in _DATA)}


def _batteries_prop(text):
    return (type(text) is str and len(text) <= 4096 and _term(text)
            and not _UNSAFE.search(text) and not re.search(r"\b(?:fun|sorryAx)\b|λ", text)
            and re.fullmatch(r"[\w\s@.(),:{}\[\]⟨⟩∀→∧∨↔¬≠≤≥=<>+*/%'|-]+", text) is not None)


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
            # A vector literal carries a size certificate in its final
            # field. Only an explicit array and definitional rfl may fill it.
            if len(arg) == 3 and arg[0] == "Vector.mk" and arg[2] == "rfl":
                array = arg[1]
                return (isinstance(array, list) and len(array) == 2 and array[0] == "Array.mk"
                        and data(array[1]))
            # A binder can be passed as data but cannot be called as an
            # auxiliary function (which might produce a contradiction).
            return isinstance(arg[0], str) and arg[0] in _DATA and all(map(data, arg[1:]))
        return arg in binders or arg in _DATA or arg == "[]" or arg.isdecimal()

    def leaf(expr):
        if isinstance(expr, str):
            return expr == "hB"
        return expr[0] == "hB" and all(map(data, expr[1:]))

    term = stack[0]
    if rule_kind == "UNIV_SPECIALIZE" and term[:2] == ["@", "hB"]:
        term = term[1:]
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

-- Inspect open binders in their own local context. P : Prop has domain
-- Sort 0. In h : i < n the *type* of the domain is Sort 0, not the domain.
def extendBinder (ctx : LocalContext) (d : Expr) : LocalContext × Expr :=
  let n := Name.mkSimple s!"_b{ctx.numIndices}"
  (ctx.mkLocalDecl ⟨n⟩ n d, mkFVar ⟨n⟩)

partial def positiveExpr (env : Environment) (ctx : LocalContext) (guard : Bool)
    (e : Expr) : Bool := Id.run do
  match e with
  | .forallE _ d b _ | .lam _ d b _ =>
    let .ok dom := Kernel.whnf env ctx d | return false
    if dom.isProp then return false
    let (next, x) := extendBinder ctx d
    return positiveExpr env ctx true d && positiveExpr env next guard (b.instantiate1 x)
  | .sort l => return !l.isZero
  | .const n _ =>
    return ![`False, `Empty, `PEmpty].contains n && (guard || ![`Not, `Ne].contains n)
  | .app f a => return positiveExpr env ctx guard f && positiveExpr env ctx guard a
  | .proj _ _ a | .mdata _ a => return positiveExpr env ctx guard a
  | .fvar _ | .lit _ => return true
  | _ => return false

def defEqAt (env : Environment) (ctx : LocalContext) (a b : Expr) : Bool :=
  (Kernel.isDefEq env ctx a b).toOption == some true

-- For n+1 use the original argument only if the kernel agrees that this
-- really is succ n. Never serialize a partially unfolded Nat recursor.
def predArg? (env : Environment) (ctx : LocalContext) (e : Expr) : Option Expr := Id.run do
  if e.isAppOfArity `Nat.succ 1 then return some e.appArg!
  if e.isAppOfArity `HAdd.hAdd 6 || e.isAppOfArity `Nat.add 2 then
    let a := e.appFn!.appArg!
    if defEqAt env ctx e (mkApp (mkConst `Nat.succ) a) then return some a
  return none

def stripNatId (env : Environment) (ctx : LocalContext) (e : Expr) : Expr := Id.run do
  if e.isAppOfArity `Nat.pred 1 then
    if let some n := predArg? env ctx e.appArg! then return n
  if e.isAppOfArity `HAdd.hAdd 6 || e.isAppOfArity `Nat.add 2 then
    let n := e.appArg!
    if defEqAt env ctx e (mkApp2 (mkConst `Nat.add) (mkRawNatLit 0) n) then return n
  return e

def trivialGuard (env : Environment) (ctx : LocalContext) (p : Expr) : Bool :=
  p.isConstOf `True || (match p.eq? with
    | some (_, a, b) => defEqAt env ctx (stripNatId env ctx a) (stripNatId env ctx b)
    | none => false)

-- Strip only provably reversible outer structure. Opening and reabstracting
-- retains de Bruijn indices even for nested dependent binders.
partial def unwrap (env : Environment) (ctx : LocalContext) (e : Expr) : Expr := Id.run do
  if let .forallE n d b bi := e then
    let (next, x) := extendBinder ctx d
    let body := unwrap env next (b.instantiate1 x)
    if !(x.occurs body) then
      if trivialGuard env ctx d then return body
      if let .ok sort := Kernel.check env ctx d then
        if sort.isProp && ctx.any (fun decl => defEqAt env ctx decl.type d) then return body
    return .forallE n d (body.abstract #[x]) bi
  if e.isAppOfArity `And 2 then
    let a := unwrap env ctx (e.getArg! 0)
    let b := unwrap env ctx (e.getArg! 1)
    if trivialGuard env ctx a then return b
    if trivialGuard env ctx b || defEqAt env ctx a b then return a
    return mkApp2 (mkConst `And) a b
  if let some (ty, lhs, rhs) := e.eq? then
    if ty.isConstOf `Nat then
      let lhs := stripNatId env ctx lhs
      let rhs := stripNatId env ctx rhs
      let e := mkApp2 e.appFn!.appFn! lhs rhs
      let some a := predArg? env ctx lhs | return e
      let some b := predArg? env ctx rhs | return e
      return unwrap env ctx (mkApp2 e.appFn!.appFn! a b)
  return e

partial def alphaNames (e : Expr) (depth : Nat := 0) : Expr :=
  let n := Name.mkSimple s!"_b{depth}"
  match e with
  | .forallE _ d b _ => .forallE n (alphaNames d depth) (alphaNames b (depth+1)) .default
  | .lam _ d b _ => .lam n (alphaNames d depth) (alphaNames b (depth+1)) .default
  | .app f a => .app (alphaNames f depth) (alphaNames a depth)
  | .proj s i a => .proj s i (alphaNames a depth)
  | _ => e

-- Order universal arguments by first occurrence, keeping every dependent
-- binder after its prerequisites and retaining all unused arguments.
partial def addBinder (ctx : LocalContext) (xs : Array Expr) (x : Expr) : Array Expr :=
  if xs.contains x then xs else
  let deps := (collectFVars {} (ctx.get! x.fvarId!).type).fvarIds
  (deps.foldl (fun ys i => addBinder ctx ys (mkFVar i)) xs).push x

def normalProp (env : Environment) (e : Expr) : Expr := Id.run do
  let mut ctx : LocalContext := {}
  let mut body := unwrap env ctx e
  while body.isForall do
    let (next, x) := extendBinder ctx body.bindingDomain!
    ctx := next
    body := body.bindingBody!.instantiate1 x
  let used := (collectFVars {} body).fvarIds.map mkFVar
  let ordered := (used ++ ctx.getFVars).foldl (addBinder ctx) #[]
  return alphaNames (ctx.mkForall ordered body)

-- Two fixed constructive proof searches. Both run in the original import
-- environment with a fresh heartbeat budget, before any negative replay.
def provable (env : Environment) (goal : Expr) (guard : Bool) : IO Bool := do
  let check : TermElabM Bool := Term.withoutErrToSorry do
    let stx ← if guard then
      `(by
        intros
        solve
        | rfl
        | simp [Nat.zero_add, Nat.add_zero, eq_self_iff_true]
        | decide)
    else
      `(by
        try simp only [Nat.zero_add, Nat.add_zero, Nat.sub_zero, Nat.pred_succ, Nat.add_one,
          Nat.succ_pred_eq_of_pos, Nat.succ.injEq, eq_self_iff_true, true_implies]
        all_goals
          intro hA
          first
          | exact hA
          | intros
            solve
            | apply hA <;> assumption
            | apply Eq.symm; apply hA <;> assumption
            | apply Nat.succ.inj; apply hA <;> assumption
            | apply congrArg Nat.succ; apply hA <;> assumption
            | refine Eq.trans (Nat.succ_pred_eq_of_pos ?_).symm
                (Eq.trans (congrArg Nat.succ ?_) (Nat.succ_pred_eq_of_pos ?_))
              all_goals first | assumption | apply hA <;> assumption)
    try
      let proof ← Term.elabTermAndSynthesize stx goal
      if proof.hasMVar || proof.hasSorry || proof.getUsedConstants.any
          (fun n => [`False.elim, `False.rec, `absurd, `Classical.byContradiction].contains n) then return false
      let .ok ty := Kernel.check env {} proof | return false
      return defEqAt env {} ty goal
    catch ex =>
      if ex.isMaxHeartbeat || ex.isInterrupt then throw ex
      return false
  let ctx := { fileName := "<bounded>", fileMap := default,
               initHeartbeats := ← IO.getNumHeartbeats : Core.Context }
  return (← check.run'.run'.toIO ctx { env }).1

-- The only permitted congruences forget information. In particular lifting
-- equality through succ, cons, reverse or an injective projection is a wrapper.
def positiveSpine (env : Environment) (rule : String) (value : Expr) : IO Bool := do
  let .lam _ d body _ := stripLets value | return false
  let (initial, hB) := extendBinder {} d
  let mut ctx := initial
  let mut t := body.instantiate1 hB
  let mut ignoredGuard := none
  while t.isLambda do
    let .ok ty := Kernel.check env ctx t.bindingDomain! | return false
    ignoredGuard := if ty.isProp && !t.bindingBody!.hasLooseBVar 0 then
      -- Quantify the preceding binders only. hB must not prove the guard.
      some (ctx.mkForall (ctx.getFVars.extract 1 ctx.numIndices) t.bindingDomain!)
    else none
    let (next, x) := extendBinder ctx t.bindingDomain!
    ctx := next
    t := t.bindingBody!.instantiate1 x
  if rule == "GUARD_DROP" then
    let some guard := ignoredGuard | return false
    if guard.hasFVar || (← provable env guard true) then return false
  let direct := rule == "GUARD_DROP" || rule == "UNIV_SPECIALIZE"
  if !direct && !t.isApp then return false
  let leaf := if direct then t else t.appArg!
  if rule == "CONGR_ARG" then
    unless t.isAppOfArity `congrArg 6 do return false
    let some f := t.appFn!.appArg!.getAppFn.constName? | return false
    unless [`Nat.pred, `List.length, `Batteries.AssocList.length].contains f do return false
  let h := if leaf.isAppOf `Eq.symm then leaf.appArg! else leaf
  unless h.getAppFn == hB do return false
  if rule == "UNIV_SPECIALIZE" then
    let mut target := d
    let mut used : Array Expr := #[]
    let mut specialized := false
    for arg in h.getAppArgs do
      let .forallE _ _ b _ := target | return false
      if !arg.isFVar || used.contains arg then
        if !b.hasLooseBVar 0 then return false
        specialized := true
      used := used.push arg
      target := b.instantiate1 arg
    unless specialized do return false
  return true

def verifyRequest (env : Environment) (state : Command.State) (banned : NameSet)
    (excluded : TypeIndex) (source : String) (mode : String) : IO String := do
  let ctx := Parser.mkInputContext source "<stdin>"
  let (_, ps, messages) ← Parser.parseHeader ctx
  if messages.hasErrors then return "REJECT"
  let s ← IO.processCommands ctx ps state
  if s.commandState.messages.hasErrors then return "REJECT"
  let checked := s.commandState.env
  let some ci := checked.find? `Submitted | return "REJECT"
  if mode == "canonical" then
    let .forallE _ prop _ _ := ci.type | return "REJECT"
    let .ok ty := Kernel.check env {} prop | return "REJECT"
    unless ty.isProp do return "REJECT"
    let (_, clean) := canonicalType ci.levelParams prop
    let normal := normalProp env clean
    return "EXPR " ++ (toJson ((reprPrec normal 0).pretty 1000000)).compress
  if mode != "check" then
    let .forallE _ target src _ := stripLets ci.type | return "REJECT"
    for p in [target, src] do
      let .ok ty := Kernel.check env {} p | return "REJECT"
      unless ty.isProp && positiveExpr env {} false p do return "REJECT"
    if (← equivalent env target src) || (← equivalent env (normalProp env target) (normalProp env src)) then
      return "REJECT"
    let some proof := ci.value? (allowOpaque := true) | return "REJECT"
    unless ← positiveSpine env mode proof do return "REJECT"
    if ← provable env (mkForall .anonymous .default src target) false then return "REJECT"
  for name in [`Submitted, `Replayed] do
    match ← closure checked banned excluded {} name with
    | .error _ => return "REJECT"
    | .ok _ => pure ()
  return "PASS"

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
    let .ok (mode, source) := fromJson? (α := String × String) json
      | throw (IO.userError "bad term")
    out.putStrLn (← verifyRequest env state banned excluded source mode)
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

    def _worker(self, imports):
        module = next((m for m in imports if m != "Init"), "Init")
        if module not in self._workers:
            self._workers[module] = self._stack.enter_context(_family_worker(self._release, module))
        return self._workers[module]

    def prepare(self):
        """Pin and start the five solution-free workers before reservation."""
        for module in BATTERIES_IMPORTS:
            if not self.check((module,), "True", "True.intro"):
                raise ValueError("proper-import worker failed readiness check")

    def canonical(self, imports, statement):
        """Serialize a kernel-checked Prop, without a proof or search attempt."""
        if not _proper_imports(imports) or type(statement) is not str or not _term(statement):
            return None
        key = imports, statement
        if key not in self._results:
            # Keep the expression in the type. A definition body may lift a
            # literal's size proof into a fresh, request-local declaration.
            source = f"theorem Submitted (_ : (\n{statement}\n)) : True := True.intro\n"
            self._results[key] = self._worker(imports)(("canonical", source))
        return self._results[key]

    def check(self, imports, statement, proof, *, positive=False):
        if not _proper_imports(imports) or not all(type(s) is str and _term(s) for s in (statement, proof)):
            return False
        if positive and positive not in BATTERIES_RULES:
            return False
        key = imports, statement, proof, positive
        if key not in self._results:
            source = (f"theorem Submitted : ({statement}) := (\n{proof}\n)\n"
                      f"theorem Replayed : ({statement}) := @Submitted\n")
            self._results[key] = self._worker(imports)((positive or "check", source))
        return self._results[key]


_ACTIVE = ContextVar("batteries_session", default=None)


def _qualify():
    lean._check_pins()
    if not lean._isolation()["passed"]:
        raise ValueError("unqualified Lean or bubblewrap")


def canonical_batteries_claim(statement: str, imports=None) -> str:
    """Elaborate against the pinned session, or standalone Init for core claims."""
    session = _ACTIVE.get()
    if session is None:
        if imports and imports != ("Init",):
            raise ValueError("canonical Batteries claims require a verified archive")
        _qualify()
        with ExitStack() as stack:
            result = _BatteriesSession(stack, None, None).canonical(("Init",), statement)
    else:
        choices = (imports,) if imports is not None else ((m,) for m in dict.fromkeys(
            (*session._workers, *BATTERIES_IMPORTS)))
        result = next((s for modules in choices if (s := session.canonical(modules, statement))), None)
    if not result:
        raise ValueError("unable to elaborate proposition in proper imports")
    return result


@contextmanager
def batteries_session(archive):
    """Use verified bytes and family-private tmpfs snapshots for one run."""
    archive = Path(archive).resolve()
    active = _ACTIVE.get()
    if active is not None and active.archive == archive:
        yield active
        return
    data = archive.read_bytes()
    if sha256(data).hexdigest() != BATTERIES_SHA256:
        raise ValueError("unexpected Batteries archive")
    _qualify()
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
                and _positive_batteries(self.proof, self.rule_kind)
                and _kernel_check(archive, self.imports, self.implication, self.proof, positive=self.rule_kind))


def batteries_source_refutation(imports, source, witness, context_digest, archive) -> VerifierReceipt | None:
    if (not _batteries_prop(source) or type(witness) is not str or not _term(witness)
            or type(context_digest) is not str or not context_digest
            or not _kernel_check(archive, imports, f"¬ ({source})", witness)):
        return None
    digest = canonical_semantic_hash((BATTERIES_SHA256, imports, source, witness, context_digest))
    return VerifierReceipt(digest, claim_id(source), context_digest, S.T_MINUS_C0, verified=True)


def _contravariant_application(mapping, witness):
    a, b = mapping.source, mapping.target
    return (f"(fun refute hB => refute (({mapping.proof} : {mapping.implication}) hB)"
            f" : ¬ ({a}) → ¬ ({b})) ({witness} : ¬ ({a}))")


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
    application = _contravariant_application(mapping, witness)
    if not _kernel_check(archive, mapping.imports, f"¬ ({b})", application):
        return None
    return VerifierReceipt(
        canonical_semantic_hash((BATTERIES_SHA256, mapping)), claim_id(b), source.context_digest,
        S.T_MINUS_C0, verified=True, dependencies=dependencies, witness_id=witness_id,
        translation_checked=True, entailment_checked=True, neg_rechecked=True,
        direction="TARGET_IMPLIES_SOURCE",
    )
