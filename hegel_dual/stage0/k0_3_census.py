"""K0-3 custodian entry point. Only run_one_shot_census opens the frozen panel.

A failed attempt consumes the lock, including interruption after reservation.
No enumerator has access to policy state, statistical observations or solutions.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
from pathlib import Path

from ..core.schema import (
    ClaimRecord, ContextRecord, CoreState, EvidenceRecord, EvidenceStatus,
    canonical_semantic_hash, semantic,
)
from . import k0_3_manifest as panel
from . import structural_maps as maps
from .arena_a_parsers import parse_arena_a
from .k0_admission import _BUILD, _file_digest, _stage_sources, _table_hash
from .k0_catalog import ARENA_B_CLASSES


DEFAULT_CENSUS_CUSTODY_DIR = Path.home() / ".config/hegel_dual/stage0_k0_custody"
REPORT_FILE = "k0_3_census_report.json"
AUDITOR_FILE = "k0_3_census_auditor_log.jsonl"
_ROOT = Path(__file__).resolve().parents[2] / "workflow/stage0_k0"
_ACTIVE_RUN = ContextVar("k0_3_custodian", default=None)
_VERSION = "k0-neutral-enum-v1"
_MAX_INPUTS = 256
_DEPTH = 2
# Canonical field, parser column, physical unit, envelope breakpoints. These
# constrain the input itself. A learned response cannot falsify a contract.
_GRID = {
    "1": ("voltage", "V", "V", (12, 24, 48)),
    "3": ("age_days", "Age_days", "day", (7, 28, 90)),
    "4": ("cooler", "cooler", "%", (20, 50, 100)),
    "5": ("batch", "Batch", "1", (3, 6, 9)),
    "6": ("pctid", "pctid", "%", (25, 50, 75)),
    "7": ("month", "Month", "1", (3, 6, 9)),
    "8": ("month", "Date", "1", (3, 6, 9)),
    "R1": ("month", "Timestamp", "1", (3, 6, 9)),
}
_UNIT_CONVERSIONS = {"V": ("mV", 1000), "day": ("hour", 24), "%": ("‰", 10)}


_PROPER = {family.candidates[0].module: module
           for family, module in zip(ARENA_B_CLASSES, maps.BATTERIES_IMPORTS, strict=True)}


def enumerator_spec():
    """JSON wire specification bound to the manifest digest."""
    return dict(
        version=_VERSION, lock_file=panel.LOCK_FILE,
        order="unmodified before intervened, then frozen bundle order, ordered pairs, grid order",
        isolation="same project/family, split and stream, distinct client IDs, exclude twins and reserved Eval",
        normalization="effective domain and unit scale, or elaborated let-free alpha-normal Lean Expr",
        deduplication="ordered canonical claim IDs across clients, folds and copies",
        arena_a=dict(grid={k: [f, c, u, list(xs)] for k, (f, c, u, xs) in _GRID.items()},
                     unit_conversions={k: list(v) for k, v in _UNIT_CONVERSIONS.items()},
                     rules=["SCOPE_RESTRICTION", "DOMAIN_INCLUSION", "DIMENSIONAL_UNIT_IDENTITY"],
                     contracts="x >= cut and x <= cut on lower and upper half vs full client support",
                     max_distinct_inputs_per_client=_MAX_INPUTS, input_order="ascending distinct available values",
                     transition="affine to affine plus hinge at the middle breakpoint on reserved Eval"),
        arena_b=dict(depth=_DEPTH, rules=list(maps.BATTERIES_RULES), imports=_PROPER,
                     subgoals=["DROP_HYP", "SPECIALIZE_GOAL", "CONJ_OR_EQ"],
                     order="authenticated binder order, ground specializations, relation projections",
                     search="specialize each side at the singleton case, try base and next constructor on A only",
                     counterexample_attempts=2, map_attempts="all independent matching universal commitments",
                     transition="guarded congruence of an actual argument or result type on reserved Eval"),
        minima=dict(opportunities_total=10, distinct_groups=3, unmodified_opportunities=2,
                    transition_candidates=1),
    )


@dataclass(frozen=True)
class _Origin:
    group: str
    split: str
    client: str
    stream_kind: str
    bundle_id: str
    challenge_receipt: str | None = None


def _clients(arena):
    for key in ("unmodified", "base_bundles"):
        for item in arena[key]:
            yield _Origin(item["group"], item["split"], item["client"], item["stream_kind"],
                          item["id"], item.get("challenge_receipt"))


def canonical_claim_id(claim, imports=None):
    if isinstance(claim, str):
        claim = maps.canonical_batteries_claim(claim, imports)
    return maps.claim_id(claim)


@dataclass(frozen=True)
class _Candidate:
    origin: _Origin
    claim: maps.ArenaAClaim | str
    derivation_rule: str | None = None
    theorem_type_digest: str | None = None
    trace: tuple = ()
    key: str = field(init=False)

    def __post_init__(self):
        imports = (_PROPER[self.origin.group],) if isinstance(self.claim, str) else None
        object.__setattr__(self, "key", canonical_claim_id(self.claim, imports))


@dataclass(frozen=True)
class _Proposal:
    source: _Candidate
    target: _Candidate
    rule: str
    proof: str | None = None


def _commit(proposals, digest=None):
    """Only independently originated claims from the same partition can meet."""
    if digest is None:
        proposals = tuple(proposals)
        digest = canonical_semantic_hash(proposals)
    for index, plan in enumerate(proposals):
        a, b = plan.source.origin, plan.target.origin
        if (a.client != b.client and (a.group, a.split, a.stream_kind) ==
                (b.group, b.split, b.stream_kind) and a.split in ("D1", "D2", "Eval")
                and (plan.source.key != plan.target.key or plan.rule == "DIMENSIONAL_UNIT_IDENTITY")):
            yield plan, digest, index


def _state(source, target, receipt):
    if (receipt.status != EvidenceStatus.T_MINUS_C0 or not receipt.verified
            or receipt.claim_id != maps.claim_id(source)):
        raise ValueError("missing exact source denial")
    evidence = EvidenceRecord(receipt.receipt_id, receipt.claim_id, receipt.context_digest,
                              receipt.status, receipt)
    claims = tuple(ClaimRecord(maps.claim_id(s), "panel") for s in (source, target))
    return CoreState(claims, (ContextRecord("panel", receipt.context_digest),), (evidence,))


def _attempt(plan, commitment, index, **details):
    a, b = plan.source.origin, plan.target.origin
    return dict(source_claim_id=plan.source.key, target_claim_id=plan.target.key,
                source_claim=plan.source.claim, target_claim=plan.target.claim,
                source_origin=a, target_origin=b, source_client=a.client, target_client=b.client,
                group=a.group, source_bundle=a.bundle_id, target_bundle=b.bundle_id, split=a.split,
                stream_kind=a.stream_kind, rule_kind=plan.rule, proof=plan.proof,
                commitment_sha256=commitment, order=index, **details)


@dataclass(frozen=True, slots=True)
class _Projection:
    project_rank: str
    client_id: str
    split: str
    stream_kind: str
    client_own_sorted_input_domain: tuple[Fraction, ...]


def _inputs(root, rank, source, clients):
    """Custodian replay only. Release no rows or projections until the hash matches."""
    name, column, _, _ = _GRID[rank]
    if name not in maps._INPUTS:
        raise ValueError("unauthorized physical input")
    assets = {}
    for asset in source["assets"]:
        path = root / Path(asset["path"]).relative_to("workflow/stage0_k0")
        receipt = asset["receipt"]
        if (not path.is_file() or path.stat().st_size != receipt["bytes"]
                or _file_digest(path) != receipt["sha256"]):
            raise ValueError("raw archive mismatch")
        assets[receipt["url"]] = path
    selected = {c.client: set() for c in clients}
    counts = Counter()

    def visit(row):
        counts[row.group_id] += 1
        if row.available and row.group_id in selected:
            selected[row.group_id].add(row.fields[column])

    rows = parse_arena_a(rank, assets)["measurements"]
    if (_table_hash(rows, visit) != source["table_sha256"] or counts.total() != source["rows"]
            or set(counts) != source["bundles"].keys() or not all(selected.values())):
        raise ValueError("canonical table or group mismatch")

    def coordinate(raw):
        if column in ("Date", "Timestamp"):
            return Fraction(datetime.fromisoformat(raw).month)
        return Fraction(str(raw))

    return {k: tuple(sorted({coordinate(x) for x in values})[:_MAX_INPUTS])
            for k, values in selected.items()}


def _replay_a(root, arena):
    """Verify the complete panel and retain immutable covariates for both phases."""
    clients = list(_clients(arena))
    clients.extend(_Origin(c["group"], c["split"], c["client"], "reserved", c["id"])
                   for c in arena["transition_clients"])
    inputs = {}
    for rank in arena["selected"]:
        source = arena["sources"][rank]
        group = [c for c in clients if c.group == rank]
        if any(c.split not in ("D1", "D2", "Eval") or source["bundles"][c.client] != c.split
               for c in group):
            raise ValueError("ineligible physical client")
        inputs[rank] = _inputs(root, rank, source, group)
    return tuple(_Projection(c.group, c.client, c.split, c.stream_kind, inputs[c.group][c.client])
                 for c in clients)


def _physical_claims(projection):
    """The entire blind grid for one client, including unpaired candidates."""
    name, _, unit, cuts = _GRID[projection.project_rank]
    domain = projection.client_own_sorted_input_domain
    mid = cuts[1]
    guards = [None]
    if domain[0] <= mid < domain[-1]:
        guards.append((domain[0], mid))
    if domain[0] < mid <= domain[-1]:
        guards.append((mid, domain[-1]))
    for limit in cuts:
        for sign in (1, -1):
            for guard in guards:
                yield maps.ArenaAClaim(name, domain, unit, sign, 0, sign * limit, guard)
            if unit in _UNIT_CONVERSIONS:
                # Domain coordinates stay in the parser's unit. Convert both
                # sides of the contract, e.g. x volts ≥ 12 V to 1000x ≥ 12000 mV.
                translated, factor = _UNIT_CONVERSIONS[unit]
                yield maps.ArenaAClaim(name, domain, translated, sign * factor, 0, sign * factor * limit)


def _physical_plans(inventory):
    """Join independently emitted contracts within the frozen partitions."""
    groups = defaultdict(lambda: defaultdict(dict))
    for candidate in inventory:
        c, claim = candidate.origin, candidate.claim
        groups[c.group, c.split, c.stream_kind][c][claim.normalized(), claim.unit, claim.guard] = candidate
    for partition in groups.values():
        for a, b in permutations(partition, 2):
            unit = _GRID[a.group][2]
            for (normalized, source_unit, guard), source in partition[a].items():
                target = partition[b][normalized, unit, None]
                if source_unit != unit:
                    rule = "DIMENSIONAL_UNIT_IDENTITY"
                elif guard is not None:
                    rule = "SCOPE_RESTRICTION"
                else:
                    rule = "DOMAIN_INCLUSION"
                yield _Proposal(source, target, rule)


def _transition_a(arena, inputs, run=None):
    # Embed every old affine model via (a,b) ↦ (a,b,0). A nonzero 3x3
    # minor shows the new hinge is independent on the actual held-out support.
    uses = set()
    reserved = {(x.project_rank, x.client_id): x.client_own_sorted_input_domain
                for x in inputs if x.stream_kind == "reserved" and x.split == "Eval"}
    for c in arena["transition_clients"]:
        rank = c["group"]
        knee = _GRID[rank][3][1]
        xs = reserved[rank, c["client"]]
        old = [(1, x) for x in xs]
        new = [(1, x, max(0, x - knee)) for x in xs]
        embedding = ((1, 0, 0), (0, 1, 0))
        lifted = [tuple(sum(v*w for v, w in zip(row, col, strict=True)) for col in embedding)
                  for row in new]
        _, left, lo = new[0]
        _, right, hi = new[-1]
        witness = None
        for _, x, hinge in new[1:-1]:
            minor = (x - left)*(hi - lo) - (right - left)*(hinge - lo)
            if minor and lifted == old:
                witness = dict(points=(left, x, right), determinant=minor)
                uses.add(rank)
                break
        if run is not None:
            run.transition("arena_a", origin=c, knee=knee, embedding=embedding,
                           old_basis=old, new_basis=new, embedding_verified=lifted == old,
                           witness=witness, verified=witness is not None)
    return int(len(uses) >= 2)


def run_arena_a_census(run):
    _, arena = _enter(run, "arena_a")
    inputs = run.ready.inputs
    projections = {(p.project_rank, p.client_id): p for p in inputs if p.stream_kind != "reserved"}
    inventory = tuple(_Candidate(c, claim) for c in _clients(arena)
                      for claim in _physical_claims(projections[c.group, c.client]))
    for candidate in inventory:
        c = candidate.origin
        if candidate.claim.domain != projections[c.group, c.client].client_own_sorted_input_domain:
            raise ValueError("claim changed measured client support")
    for projection in inputs:
        if projection.stream_kind == "reserved":
            run.write("arena_a", "transition_commitment", projection=projection,
                      knee=_GRID[projection.project_rank][3][1])
    records, seen = [], set()
    for plan, digest, i in run.seal("arena_a", inventory, _physical_plans(inventory)):
        a, b = plan.source, plan.target
        mapping = maps.ArenaAMap(a.claim, b.claim, plan.rule)
        key = a.key, b.key
        if not run.verify_map(plan, digest, i, mapping):
            continue
        if a.key == b.key or key in seen:
            # A correct change of units alone is still the very same claim.
            run.reject(plan, digest, i, "NORMALIZED_DUPLICATE", mapping=mapping, map_verified=True)
            continue
        seen.add(key)
        context = canonical_semantic_hash((run.digest, a.origin))
        measured = projections[a.origin.group, a.origin.client].client_own_sorted_input_domain
        for x in measured:
            if not a.claim.in_scope(x):
                continue
            denial = maps.source_refutation(a.claim, x, context)
            if denial:
                records.append(run.verify_target(plan, digest, i, x, denial, mapping))
                break
        else:
            run.reject(plan, digest, i, "NO_SOURCE_VIOLATION", mapping=mapping, map_verified=True,
                       checked_inputs=a.claim.effective_domain())
    return records, _transition_a(arena, inputs, run)


# Only this inspector loads the upstream module. Its wire format contains the
# source position and ci.type (to replay K0-2), and a scoped tree of that type.
# Binder domains are classified in the proper environment. No declaration
# values cross this boundary.
_INSPECTOR = r"""
import Lean.Environment
import Lean.DeclarationRange
open Lean

partial def tree (env : Environment) (ctx : LocalContext) (depth : Nat) (e : Expr) : IO Json := do
  match e with
  | .letE _ _ v b _ => tree env ctx depth (b.instantiate1 v)
  | .mdata _ t => tree env ctx depth t
  | .forallE .. | .lam .. =>
    let n := Name.mkSimple s!"v{depth}"
    let d := e.bindingDomain!
    let .ok sort := Kernel.check env ctx d | throw (IO.userError "invalid binder")
    let d' ← tree env ctx depth d
    let ctx := ctx.mkLocalDecl ⟨n⟩ n d
    let body ← tree env ctx (depth+1) (e.bindingBody!.instantiate1 (.fvar ⟨n⟩))
    return .arr #[toJson (if e.isForall then "forall" else "fun"), toJson n.toString,
                  d', body, toJson sort.isProp]
  | .app .. =>
    let args ← e.getAppArgs.mapM (tree env ctx depth)
    return .arr #[toJson "app", ← tree env ctx depth e.getAppFn, .arr args]
  | .fvar id => return toJson ["var", id.name.toString]
  | .const n _ => return toJson ["const", n.toString]
  | .lit (.natVal n) => return toJson ["nat", toString n]
  | .sort u => return toJson ["sort", toString u]
  | .proj s i a => return .arr #[toJson "proj", toJson s.toString, toJson i, ← tree env ctx depth a]
  | _ => throw (IO.userError "open or unsupported expression")

def inspect (mod : Name) (names : List String) : IO Unit := do
  let env ← importModules #[{module := mod}] {}
  let some idx := env.getModuleIdx? mod | throw (IO.userError "missing module")
  let deps := env.header.moduleData[idx.toNat]!.imports.map fun i => ({module := i.module} : Import)
  let bg ← importModules deps {}
  if (bg.getModuleIdx? mod).isSome then throw (IO.userError "circular imports")
  for text in names do
    let n := text.toName
    let some ci := env.find? n | throw (IO.userError s!"missing theorem {text}")
    unless ci.isTheorem && env.getModuleIdxFor? n == some idx do
      throw (IO.userError "wrong theorem origin")
    let some loc := declRangeExt.find? (level := .exported) env n <|>
                    declRangeExt.find? (level := .server) env n | throw (IO.userError "missing range")
    let .ok sort := Kernel.check bg {} ci.type | throw (IO.userError "nonportable statement")
    unless sort.isProp do throw (IO.userError "not a proposition")
    let ty := ci.type.instantiateLevelParams ci.levelParams (ci.levelParams.map fun _ => Level.zero)
    let ast ← tree bg {} 0 ty
    IO.println (Json.arr #[toJson mod.toString, toJson loc.range.pos.line,
        toJson loc.range.pos.column, toJson text, toJson (toString ci.type), ast]).compress
"""


@dataclass(frozen=True)
class _Theorem:
    name: str
    module: str
    receipt: str
    digest: str
    expr: list


def _inspect_types(session, details):
    """Authenticate each admitted type against its position-sensitive K0-2 receipt."""
    candidates = {f.candidates[0].module: f.candidates[0] for f in ARENA_B_CLASSES}
    expected = {}
    script = [_INSPECTOR]
    build, marker, _ = _BUILD.partition('build "$1"')
    if not marker:
        raise ValueError("missing isolated build recipe")
    for detail in details:
        module = detail["module"]
        if module not in candidates:
            raise ValueError("unknown solution module")
        receipts = dict(detail["challenge_receipts"])
        names = [t for t, split in detail["bundles"] if split in ("D1", "D2", "Eval")]
        expected.update({(module, t): receipts[t] for t in names})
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
        receipt = canonical_semantic_hash((candidates[mod], maps.BATTERIES_SHA256, (), lean.COMMIT,
                                           ("Init",), (row, col, name, typ)))
        if receipt != expected.pop((mod, name)):
            raise ValueError("theorem type receipt mismatch")
        goals[mod, name] = _Theorem(name, mod, receipt, sha256(typ.encode()).hexdigest(), expr)
    if expected:
        raise ValueError("incomplete authenticated theorem inventory")
    return goals


def _head(expr):
    if expr[0] == "app":
        expr = expr[1]
    return expr[1] if expr[0] == "const" else None


def _walk(expr, path=()):
    yield path, expr
    if expr[0] == "app":
        for index, arg in enumerate(expr[2]):
            yield from _walk(arg, (*path, index))
    elif expr[0] in ("forall", "fun"):
        for index in (2, 3):
            yield from _walk(expr[index], (*path, index))
    elif expr[0] == "proj":
        yield from _walk(expr[3], (*path, 3))


def _render(expr, subst):
    """Print fully applied constants. Substitution only visits bound variable nodes."""
    tag, name, *_ = expr
    if tag == "var":
        return subst.get(name, name)
    if tag == "sort":
        return "Prop" if name == "0" else f"(Sort {name})"
    if tag in ("nat", "const"):
        return name
    if tag == "proj":
        return f"({_render(expr[3], subst)}).{expr[2] + 1}"
    if tag == "app":
        fn = _render(name, subst)
        args = " ".join(_render(x, subst) for x in expr[2])
        return f"(@{fn} {args})"
    if tag in ("forall", "fun"):
        domain = _render(expr[2], subst)
        body = _render(expr[3], {k: v for k, v in subst.items() if k != name})
        if tag == "fun":
            return f"(fun ({name} : {domain}) => {body})"
        return f"(∀ ({name} : {domain}), {body})"
    raise ValueError("unknown signature node")


def _telescope(expr):
    binders = []
    while expr[0] == "forall":
        _, name, domain, expr, prop = expr
        binders.append((name, domain, prop))
    return binders, expr


def _free_vars(expr):
    """Free local IDs of an inspector Expr, including application heads."""
    tag, name, *_ = expr
    if tag == "var":
        return {name}
    if tag == "app":
        return _free_vars(name).union(*map(_free_vars, expr[2]))
    if tag in ("forall", "fun"):
        return _free_vars(expr[2]) | (_free_vars(expr[3]) - {name})
    if tag == "proj":
        return _free_vars(expr[3])
    return set()


def _rewrites(expr):
    """Transform the real goal, preserving dependencies in the surviving telescope."""
    binders, body = _telescope(expr)
    used = _free_vars(body)
    deps = {v: _free_vars(d) for v, d, _ in binders}
    types = {v: "Nat" for v, d, _ in binders if v in used and d == ["sort", "1"]}

    def close(result, subst, drop=None):
        needed = used.copy()
        for v, d, prop in reversed(binders):
            if v not in subst and v != drop and (prop or v in needed):
                result = f"∀ ({v} : {_render(d, subst)}), {result}"
                needed.update(deps[v])
        return result

    if types:
        yield "SPECIALIZE_GOAL", close(_render(body, types), types), tuple(types.items())
    for i, (v, d, prop) in enumerate(binders):
        if prop:
            # Drop only a premise about the conclusion's variables, and
            # never erase a proof used by another binder or the conclusion.
            if (deps[v] and deps[v] <= used and v not in used
                    and all(v not in deps[w] for w, _, _ in binders[i+1:])):
                yield "DROP_HYP", close(_render(body, types), types, v), (v, _render(d, types))
            continue
        if v not in used:
            continue
        values = {"Nat": ("0", "1"), "List": ("[]",),
                  "Vector": ("(Vector.mk (Array.mk []) rfl)", "(Vector.mk (Array.mk [0]) rfl)"),
                  "Fin": ("(Fin.last 0)",)}.get(_head(d), ())
        for index, value in enumerate(values):
            subst = {**types, v: value}
            if (_head(d) in ("Vector", "Fin") and d[2][-1][0] == "var"
                    and d[2][-1][1] in used):
                subst[d[2][-1][1]] = str(index) if _head(d) == "Vector" else "1"
            yield "SPECIALIZE_GOAL", close(_render(body, subst), subst), tuple(subst.items())
    relation = _head(body)
    if relation in ("And", "Iff"):
        for i, arg in enumerate(body[2]):
            yield "CONJ_OR_EQ", close(_render(arg, types), types), (relation, i)
    elif relation == "LE.le":
        a, b = (_render(x, types) for x in body[2][-2:])
        yield "CONJ_OR_EQ", close(f"{a} = {b}", types), (relation, "strengthen")


@dataclass(frozen=True)
class _Observation:
    """A ground instance of a data type present in the authenticated Expr."""
    carrier: str
    function: str
    low: str
    high: str
    path: tuple
    operator: str
    singleton: str
    next_case: str | None = None

    def apply(self, term):
        if self.operator == "Vector.get":
            return f"({term}.toList.headD 0)"
        if self.operator.endswith(".toList"):
            return f"(List.length ({self.operator} {term}))"
        return f"({self.function} {term})"

    def relation(self, op, x="x", y="y"):
        return f"{self.apply(x)} {op} {self.apply(y)}"

    def quantify(self, body):
        return f"∀ (x y : {self.carrier}), {body}"


def _ground_size(expr, subst):
    """Evaluate only literal, additive and multiplicative Nat indices."""
    if expr[0] == "var":
        value = subst.get(expr[1], "")
        return int(value) if value.isdecimal() else None
    if expr[0] == "nat":
        return int(expr[1])
    if _head(expr) == "OfNat.ofNat":
        return _ground_size(expr[2][1], subst)
    if _head(expr) in ("HAdd.hAdd", "HMul.hMul"):
        a, b = (_ground_size(e, subst) for e in expr[2][-2:])
        if a is not None and b is not None:
            return a+b if _head(expr) == "HAdd.hAdd" else a*b
    return None


def _observation(domain, path, subst):
    """Ground data constructors, never theorem names. No search over outcomes."""
    if domain[0] != "app":
        return None
    head = _head(domain)
    args = domain[2]
    if head in ("Vector", "Fin"):
        # Only ground genuine free size parameters, respecting fixed indices.
        length = _ground_size(args[-1], subst)
        if length is None or length < 2:
            return None
        if head == "Vector":
            if length != 2 or _render(args[0], subst) != "Nat":
                return None
            carrier = "Vector Nat 2"
            terms = [f"(⟨Array.mk [{i}, 0], rfl⟩ : {carrier})" for i in (0, 1)]
            return _Observation(carrier, "(fun z : Vector Nat 2 => z.toList.headD 0)", *terms, path,
                                "Vector.get", "(Vector.mk (Array.mk (List.cons 1 (List.cons 0 []))) rfl)",
                                "(⟨Array.mk [2, 0], rfl⟩ : Vector Nat 2)")
        carrier = f"Fin {length}"
        terms = [f"(⟨{i}, by decide⟩ : {carrier})" for i in (0, 1)]
        return _Observation(carrier, "Fin.val", *terms, path, "Fin.val", f"(Fin.last {length-1})")
    if head in ("RBTree.RBSet", "RBTree.RBMap"):
        # A free order can be specialized. Never replace a fixed comparator.
        order = args[-1]
        nat_order = ["app", ["const", "Ord.compare"], [["const", "Nat"], ["const", "instOrdNat"]]]
        if order[0] != "var" and order != nat_order:
            return None
        args = args[:-1]
    if any(_render(a, subst) != "Nat" for a in args):
        return None
    if head == "Batteries.AssocList":
        return _Observation("Batteries.AssocList Nat Nat", "Batteries.AssocList.length",
                            "(.nil : Batteries.AssocList Nat Nat)", "(.cons 0 0 .nil : Batteries.AssocList Nat Nat)",
                            path, "Batteries.AssocList.length",
                            "(Batteries.AssocList.cons 0 0 Batteries.AssocList.nil)",
                            "(.cons 0 0 (.cons 1 1 .nil) : Batteries.AssocList Nat Nat)")
    if head == "List":
        return _Observation("List Nat", "List.length", "([] : List Nat)", "([0] : List Nat)", path,
                            "List.length", "(List.cons 0 [])", "([0, 1] : List Nat)")
    if head in ("RBTree.RBNode", "RBTree.RBSet", "RBTree.RBMap"):
        ty, lo, hi = {
            "RBTree.RBNode": ("RBTree.RBNode Nat", ".nil", ".node .black .nil 0 .nil"),
            "RBTree.RBSet": ("RBTree.RBSet Nat compare", "RBTree.RBSet.empty", "RBTree.RBSet.single 0"),
            "RBTree.RBMap": ("RBTree.RBMap Nat Nat compare", "RBTree.RBMap.empty", "RBTree.RBMap.single 0 0"),
        }[head]
        one = ("RBTree.RBNode.node RBTree.RBColor.black RBTree.RBNode.nil 0 RBTree.RBNode.nil"
               if head == "RBTree.RBNode" else hi)
        return _Observation(ty, f"(fun z : {ty} => z.toList.length)", f"({lo} : {ty})", f"({hi} : {ty})",
                            path, head + ".toList", f"({one})")
    return None


def _relations(expr):
    """Project a relation, or a congruence obligation for a concrete application.

    List.Perm/Subperm carry an equality/order of lengths. For an application
    f x in the goal, rewriting the argument to y has the side condition
    x = y → f x = f y. Drop that precondition and also project its Nat order
    consequence. A carrier alone can never introduce this conjecture.
    """
    binders, body = _telescope(expr)
    used = _free_vars(body)
    domains = {v: d for v, d, _ in binders}
    subst = {v: "Nat" for v, d, _ in binders if d == ["sort", "1"]}
    subst.update({v: str(_DEPTH) for v, d, _ in binders if d == ["const", "Nat"]})
    for i, (v, domain, prop) in enumerate(binders):
        if prop or v not in used:
            continue
        obs = _observation(domain, (3,) * i + (2,), subst)
        if not obs:
            continue
        # Compare the original Expr parameters before grounding. Distinct
        # types or indices can have identical Nat specializations.
        operand = ["var", v]
        for path, node in _walk(body, (3,) * len(binders)):
            if node[0] != "app":
                continue
            head, args = _head(node), node[2]
            if head in ("List.Perm", "List.Subperm") and obs.operator == "List.length":
                if len(args) != 3:
                    continue
                element, left, right = args
                if (domain[2] == [element] and left == operand and right[0] == "var"
                        and right != left and domains.get(right[1]) == domain):
                    yield obs, path, head
            elif head == obs.operator:
                # Vector.get carries a final Fin index after its vector.
                if (args[:-1] if head == "Vector.get" else args) == [*domain[2], operand]:
                    yield obs, path, head


def _subgoals(origin, theorem, session):
    """Commit only statements that elaborate as Prop in this client's proper imports."""
    if ((origin.group, origin.client, origin.challenge_receipt) !=
            (theorem.module, theorem.name, theorem.receipt) or origin.split not in ("D1", "D2", "Eval")):
        raise ValueError("wrong client theorem")
    imports = (_PROPER[origin.group],)
    seen = set()
    for rule, prop, trace in _rewrites(theorem.expr):
        if prop not in seen and session.canonical(imports, prop):
            seen.add(prop)
            yield _Candidate(origin, prop, rule, theorem.digest, trace)
    for obs, path, head in _relations(theorem.expr):
        # The relation may already be present literally after DROP_HYP.
        # Keep its real derivation in preference to an identical projection.
        general = obs.quantify(obs.relation("≤"))
        parent = session.canonical(imports, general)
        if not parent:
            continue
        if general not in seen:
            seen.add(general)
            yield _Candidate(origin, general, "CONJ_OR_EQ", theorem.digest, ("relation", path, head, obs))
        # Specialize a single operand, never count the symmetric all-pairs
        # inequality against the all-pairs equality (equivalent by antisymmetry).
        for side in (0, 1):
            args = ["x", "x"]
            args[side] = f"({obs.singleton} : {obs.carrier})"
            prop = f"∀ (x : {obs.carrier}), " + obs.relation("≤", *args)
            if prop in seen or not session.canonical(imports, prop):
                continue
            seen.add(prop)
            trace = ("operand", side, obs, path, head, maps.claim_id(parent))
            yield _Candidate(origin, prop, "SPECIALIZE_GOAL", theorem.digest, trace)


def _formal_inventory(arena, ready):
    candidates = []
    for origin in _clients(arena):
        theorem = ready.goals[origin.group, origin.client]
        candidates.extend(_subgoals(origin, theorem, ready.session))
    for c in arena["transition_clients"]:
        theorem = ready.goals[c["group"], c["client"]]
        if c["split"] != "Eval" or c["challenge_receipt"] != theorem.receipt:
            raise ValueError("invalid transition origin")
        obs, checks = _transition_b(theorem, ready.session)
        if checks:
            origin = _Origin(theorem.module, "Eval", theorem.name, "reserved", c["id"], theorem.receipt)
            candidates.append(_Candidate(origin, checks[1][0], "CONJ_OR_EQ", theorem.digest,
                                         ("transition", obs, checks)))
    return tuple(candidates)


def _specialization_proof(source):
    _, side, obs, *_ = source.trace
    args = ["x", "x"]
    args[side] = obs.singleton
    return f"fun hB x => hB {args[0]} {args[1]}"


def _formal_plans(inventory):
    # The positive rule is syntactic universal instantiation. The independently
    # derived target can be any commitment with the matching elaborated type.
    targets = defaultdict(list)
    for candidate in inventory:
        c = candidate.origin
        targets[c.group, c.split, c.stream_kind, candidate.key].append(candidate)
    for a in inventory:
        if a.trace[:1] != ("operand",):
            continue
        parent = a.trace[-1]
        c = a.origin
        for b in targets.get((c.group, c.split, c.stream_kind, parent), ()):
            if a.origin.client != b.origin.client:
                yield _Proposal(a, b, "UNIV_SPECIALIZE", _specialization_proof(a))


def _counterexamples(candidate):
    _, side, obs, *_ = candidate.trace
    for term in (obs.low, obs.next_case):
        if term is None:
            continue
        args = [term, term]
        args[side] = f"({obs.singleton} : {obs.carrier})"
        instance = obs.relation("≤", *args)
        yield f"fun h => (by decide : ¬ ({instance})) (h {term})"


def _transition_b(theorem, session):
    """Use the same conclusion operands as the structural subgoals."""
    imports = (_PROPER[theorem.module],)
    for obs, _, _ in _relations(theorem.expr):
        general = obs.quantify(obs.relation("="))
        guarded = obs.quantify("x = y → " + obs.relation("="))
        instance = obs.relation("=", obs.low, obs.high)
        checks = (
            (f"({general}) → ({guarded})", "fun h x y _ => h x y"),
            (guarded, f"fun x y h => congrArg {obs.function} h"),
            (f"¬ ({general})", f"fun h => (by decide : ¬ ({instance})) (h {obs.low} {obs.high})"),
            (f"∃ (x y : {obs.carrier}), x = y", f"⟨{obs.low}, {obs.low}, rfl⟩"),
        )
        if session.canonical(imports, guarded):
            return obs, checks
    return None, ()


def run_arena_b_census(run):
    _, arena = _enter(run, "arena_b")
    session = run.ready.session
    archive = session.archive
    records, seen = [], set()
    for plan, digest, i in run.formal:
        a, b = plan.source, plan.target
        key = a.key, b.key
        imports = (_PROPER[a.origin.group],)
        mapping = maps.BatteriesPositiveMap(imports, a.claim, b.claim, plan.proof, plan.rule)
        if key in seen:
            run.reject(plan, digest, i, "NORMALIZED_DUPLICATE", mapping=mapping)
            continue
        if not run.verify_map(plan, digest, i, mapping):
            continue
        seen.add(key)
        context = canonical_semantic_hash((run.digest, a.origin, a.theorem_type_digest, imports))
        attempts = []
        for witness in _counterexamples(a):
            attempts.append(witness)
            denial = maps.batteries_source_refutation(imports, a.claim, witness, context, archive)
            if denial:
                break
        else:
            run.reject(plan, digest, i, "NO_SOURCE_DENIAL", mapping=mapping,
                       map_verified=True, witness_attempts=attempts)
            continue
        records.append(run.verify_target(plan, digest, i, witness, denial, mapping,
                                         witness_attempts=attempts))
    uses = set()
    for c in arena["transition_clients"]:
        theorem = run.ready.goals[c["group"], c["client"]]
        obs, checks = run.formal_transitions.get(c["id"], (None, ()))
        imports = (_PROPER[theorem.module],)
        results = [session.check(imports, prop, proof) for prop, proof in checks]
        valid = bool(results) and all(results)
        run.transition("arena_b", origin=c, client_theorem=theorem.name, theorem_type_digest=theorem.digest,
                       imports=imports, observation=obs, checks=checks, results=results, verified=valid)
        if valid:
            uses.add(theorem.module)
    return records, int(len(uses) >= 2)


def _distinct(records):
    seen = set()
    for r in records:
        key = r["source_claim_id"], r["target_claim_id"]
        if (key in seen or key[0] == key[1] or r["source_client"] == r["target_client"]
                or r["map_verified"] is not True or r["exclusion_verified"] is not True
                or r["stream_kind"] not in {"unmodified", "intervened"}):
            continue
        seen.add(key)
        yield r


def _aggregate(records, transitions):
    natural = [r for r in records if r["stream_kind"] == "unmodified"]
    return dict(opportunities_total=len(records), distinct_groups=len({r["group"] for r in records}),
                unmodified_groups=len({r["group"] for r in natural}), unmodified_opportunities=len(natural),
                transition_candidates=transitions,
                per_rule_kind=dict(Counter(r["rule_kind"] for r in records)))


def _passes(totals):
    return all(totals[k] >= minimum for k, minimum in enumerator_spec()["minima"].items())


def _enter(run, name):
    if type(run) is not _Run or _ACTIVE_RUN.get() is not run:
        raise ValueError("no active census custodian")
    return run.enter(name)


@dataclass(frozen=True)
class _Ready:
    inputs: tuple
    session: object
    goals: dict


@contextmanager
def _readiness(root, manifest):
    """Retain the authenticated snapshots and live workers across reservation."""
    formal = manifest["arena_b"]
    if formal["archive_sha256"] != maps.BATTERIES_SHA256:
        raise ValueError("unexpected archive pin")
    inputs = _replay_a(root, manifest["arena_a"])
    with maps.batteries_session(root / formal["archive"]) as session:
        if maps.lean.run_lean435_requalification()["passed"] is not True:
            raise ValueError("failed Lean 4.35.0 requalification")
        session.prepare()
        goals = _inspect_types(session, formal["details"])
        yield _Ready(inputs, session, goals)


class _Run:
    """Single-use arena access while the original custodian owns the lock."""

    def __init__(self, root, manifest, lock, directory, marker_path, ready):
        self.root, self.manifest, self.lock, self.directory = root, manifest, lock, directory
        self.digest, self.marker_path = manifest["manifest_sha256"], marker_path
        self.marker = panel.canonical_json(dict(version=_VERSION, manifest_sha256=self.digest,
                                                protocol_version=manifest["protocol_version"]))
        self.ready = ready
        self.pid = os.getpid()
        self.remaining = ["arena_a", "arena_b"]
        self.hasher = sha256()
        self.log = None

    def check(self):
        if (self.pid != os.getpid() or self.lock.closed
                or not os.path.samestat(os.fstat(self.directory), self.root.lstat())
                or not os.path.samestat(os.fstat(self.lock.fileno()), self.marker_path.lstat())
                or os.pread(self.lock.fileno(), len(self.marker) + 1, 0) != self.marker):
            raise ValueError("lost census lock")

    def enter(self, name):
        self.check()
        if not self.remaining or self.remaining.pop(0) != name:
            raise ValueError("out-of-order or repeated arena")
        return self.root, self.manifest[name]

    def write(self, arena, record_type, **fields):
        record = dict(manifest_sha256=self.digest, arena=arena, record_type=record_type, **fields)
        if arena == "arena_b":
            record.update(lean_commit=maps.lean.COMMIT, archive_sha256=maps.BATTERIES_SHA256,
                          allowed_axioms=[])
        record["verification_sha256"] = canonical_semantic_hash(record)
        line = panel.canonical_json(semantic(record)) + b"\n"
        self.log.write(line)
        self.hasher.update(line)

    def seal(self, arena, inventory, proposals):
        """Persist even unpaired candidates. No join or witness lookup before fsync."""
        digest = canonical_semantic_hash(inventory)
        for i, candidate in enumerate(inventory):
            origin = candidate.origin
            trace = {}
            if arena == "arena_b":
                trace = dict(client_theorem=origin.client, derivation_rule=candidate.derivation_rule,
                             theorem_type_digest=candidate.theorem_type_digest, subgoal_prop=candidate.claim,
                             derivation_trace=candidate.trace, imports=[_PROPER[origin.group]])
            self.write(arena, "candidate_commitment", order=i, commitment_sha256=digest,
                       client_id=origin.client, canonical_claim_id=candidate.key, claim=candidate.claim,
                       stream_kind=origin.stream_kind, origin=origin, **trace)
        _persist(self.log, b"", self.directory)
        return _commit(proposals, digest)

    def reject(self, plan, digest, index, reason, **details):
        arena = "arena_b" if isinstance(plan.source.claim, str) else "arena_a"
        self.write(arena, "opportunity_rejected", reason=reason, **_attempt(plan, digest, index, **details))

    @contextmanager
    def _verification(self, plan, digest, index, **details):
        """Make a failed attempt durable before the outer custodian aborts."""
        try:
            yield
        except Exception as exc:
            self.reject(plan, digest, index, f"{type(exc).__name__}: {exc}",
                        exclusion_verified=False, **details)
            _persist(self.log, b"", self.directory)
            raise

    def verify_map(self, plan, digest, index, mapping):
        details = dict(mapping=mapping, map_verified=False, witness=None)
        with self._verification(plan, digest, index, **details):
            valid = (mapping.verify(self.ready.session.archive) if isinstance(plan.source.claim, str)
                     else mapping.verify())
        if not valid:
            self.reject(plan, digest, index, "INVALID_MAP", **details)
            _persist(self.log, b"", self.directory)
        return valid

    def verify_target(self, plan, digest, index, witness, denial, mapping, **details):
        arena = "arena_b" if isinstance(plan.source.claim, str) else "arena_a"
        details.update(witness=witness, denial=denial, mapping=mapping, map_verified=True)
        with self._verification(plan, digest, index, **details):
            state = _state(plan.source.claim, plan.target.claim, denial)
            if arena == "arena_b":
                exclusion = maps.batteries_target_exclusion(
                    mapping, state, denial.receipt_id, witness, self.ready.session.archive)
                details["application"] = maps._contravariant_application(mapping, witness)
            else:
                exclusion = maps.target_exclusion(mapping, state, denial.receipt_id, witness)
            if exclusion is None:
                raise ValueError("missing target exclusion")
            if (exclusion.status != EvidenceStatus.T_MINUS_C0 or not exclusion.verified
                    or not exclusion.entailment_checked or not exclusion.neg_rechecked
                    or exclusion.claim_id != maps.claim_id(plan.target.claim)):
                raise ValueError("unverified contravariant application")
            record = _attempt(plan, digest, index, exclusion=exclusion, exclusion_verified=True,
                              proof_or_witness_digest=canonical_semantic_hash((mapping, witness, exclusion)),
                              **details)
        self.write(arena, "opportunity_accepted", **record)
        return record

    def transition(self, arena, **details):
        self.write(arena, "transition_candidate", **details)


def _exclusive(directory, name):
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    return os.fdopen(os.open(name, flags, 0o600, dir_fd=directory), "w+b")


def _persist(file, data, directory):
    file.write(data)
    file.flush()
    os.fsync(file.fileno())
    os.fsync(directory)


def _execute(run):
    run.check()
    public = {"manifest_sha256": run.digest, "verdict": "HOLD"}
    with _exclusive(run.directory, AUDITOR_FILE) as run.log:
        os.fsync(run.directory)
        # Seal both inventories before the first search. If A fails its
        # minimum, no formal pair, witness or transition will be evaluated.
        if run.ready.goals:
            inventory = _formal_inventory(run.manifest["arena_b"], run.ready)
            run.formal_transitions = {c.origin.bundle_id: c.trace[1:] for c in inventory
                                      if c.trace[:1] == ("transition",)}
            run.formal = run.seal("arena_b", inventory, _formal_plans(inventory))
        for name, enumerate_arena in (("arena_a", run_arena_a_census), ("arena_b", run_arena_b_census)):
            records, transitions = enumerate_arena(run)
            run.check()
            _persist(run.log, b"", run.directory)
            public[name] = _aggregate(list(_distinct(records)), transitions)
            if not _passes(public[name]):
                break
        else:
            public["verdict"] = "CENSUS_PASS"
    public["auditor_log_sha256"] = run.hasher.hexdigest()
    run.check()
    with _exclusive(run.directory, REPORT_FILE) as output:
        _persist(output, panel.canonical_json(public), run.directory)
    return public


def _directory(stack, path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    stack.callback(os.close, fd)
    return fd


def _custody(stack, root, key):
    """Keep the marker under a private persistent directory across worktrees."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.resolve() != root:
        raise ValueError("indirect custody path")
    fd = _directory(stack, root)
    info = os.fstat(fd)
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("insecure custody root")
    os.fsync(_directory(stack, root.parent))
    path = root / key
    path.mkdir(mode=0o700, exist_ok=True)
    os.fsync(fd)
    return _directory(stack, path)


def _active_pytest():
    label = os.environ.get("PYTEST_CURRENT_TEST", "").strip()
    if "::" not in label or not label.endswith((" (setup)", " (call)", " (teardown)")):
        return False
    runner = hook = False
    frame = sys._getframe(1)
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        runner |= module == "_pytest.runner"
        hook |= module.startswith("pluggy.")
        if runner and hook:
            return True
        frame = frame.f_back
    return False


def run_one_shot_census(root: Path, *, custody_dir: Path | None = None) -> dict:
    """Custodian only. Readiness failures never consume the one-shot marker."""
    root = Path(root).absolute()
    already = dict(verdict="HOLD", reason="ONE_SHOT_ALREADY_EXECUTED")
    if custody_dir is not None and not _active_pytest():
        raise ValueError("alternate custody requires an active pytest session")
    if root != _ROOT:
        return dict(verdict="HOLD", reason="UNTRUSTED_PANEL_DIRECTORY")
    custody = Path(custody_dir).absolute() if custody_dir is not None else DEFAULT_CENSUS_CUSTODY_DIR
    if any(os.path.lexists(root / file) for file in (panel.LOCK_FILE, AUDITOR_FILE, REPORT_FILE)):
        return already

    reserved = False
    try:
        with ExitStack() as stack:
            directory = _directory(stack, root)
            manifest = panel.verify_panel_manifest(root)
            if manifest["power_audit"]["verdict"] != "PASS":
                return dict(verdict="HOLD", reason="POWER_PRE_GATE")
            key = manifest["protocol_version"] + "-" + manifest["manifest_sha256"]
            marker_path = custody / key / panel.LOCK_FILE
            if os.path.lexists(marker_path):
                return already
            ready = stack.enter_context(_readiness(root, manifest))
            if not os.path.samestat(os.fstat(directory), root.lstat()):
                raise ValueError("panel replaced")
            slot = _custody(stack, custody, key)
            try:
                lock = stack.enter_context(_exclusive(slot, panel.LOCK_FILE))
            except FileExistsError:
                return already
            reserved = True
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run = _Run(root, manifest, lock, directory, marker_path, ready)
            _persist(lock, run.marker, slot)
            token = _ACTIVE_RUN.set(run)
            try:
                return _execute(run)
            finally:
                _ACTIVE_RUN.reset(token)
    except Exception:
        # Never expose failed candidates through public diagnostics.
        return dict(verdict="HOLD", reason="CENSUS_ABORTED" if reserved else "INVALID_PANEL")
