"""Prospective B2 station repacking. Synthetic inputs only, no admission or custody.

Station and channel IDs are natural numbers. DIMACS variables and LRAT clause
IDs are one-based. Lean relabels zero-based atoms and signed literals together.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from itertools import chain, combinations, permutations, product
from math import prod
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType

from ..adapters import PairedExecution, lean435_verifier as lean
from ..core.engine import _live
from ..core.schema import (
    ActionTuple, ClaimRecord, ContextRecord, CoreState, EvidenceStatus as S,
    ObservationRecord, VerifierReceipt, canonical_json, canonical_semantic_hash as digest,
)

Choice = tuple[int, int]
Edge = tuple[Choice, Choice]
Domains = Mapping[int, tuple[int, ...]]
Clause = tuple[int, ...]


def _nat(value):
    return type(value) is int and value >= 0


def _ids(values):
    items = tuple(values)
    if not all(map(_nat, items)) or len(items) != len(set(items)):
        raise ValueError("expected distinct natural numbers")
    return tuple(sorted(items))


def _domains(stations, domains):
    if _ids(domains) != stations:
        raise ValueError("domain keys must be exactly the station set")
    result = {s: _ids(domains[s]) for s in stations}
    if not all(result.values()):
        raise ValueError("empty station domain")
    return MappingProxyType(result)


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _labels(*values):
    if any(type(x) is not str or not x.strip() for x in values):
        raise ValueError("expected nonempty identifiers")


@dataclass(frozen=True)
class RepackingEnvironment:
    stations: tuple[int, ...]
    domains: Domains
    interference: tuple[Edge, ...]
    policy_id: str

    def __post_init__(self):
        _labels(self.policy_id)
        stations = _ids(self.stations)
        domains = _domains(stations, self.domains)
        edges = set()
        for (u, c), (v, d) in self.interference:
            if (not all(map(_nat, (u, c, v, d))) or u == v
                    or c not in domains.get(u, ()) or d not in domains.get(v, ())):
                raise ValueError("invalid interference endpoint")
            edges.add(_edge((u, c), (v, d)))
        object.__setattr__(self, "stations", stations)
        object.__setattr__(self, "domains", domains)
        object.__setattr__(self, "interference", tuple(sorted(edges)))

    @property
    def semantic_digest(self):
        return digest(("B2-v2.1", self.policy_id, tuple(self.domains.items()), self.interference))


@dataclass(frozen=True)
class RepackingRequest:
    request_id: str
    client_id: str
    regime_id: str
    trajectory_id: str
    profile_id: str
    active_stations: tuple[int, ...]
    active_domains: Domains
    branch_path: tuple[Choice, ...]
    policy_id: str
    root_request: RepackingRequest | None = None
    root_request_digest: str | None = None
    branch_digest: str | None = None
    is_proof_aid: bool = False

    def __post_init__(self):
        _labels(self.request_id, self.client_id, self.regime_id, self.trajectory_id,
                self.profile_id, self.policy_id)
        stations = _ids(self.active_stations)
        path = tuple((s, c) for s, c in self.branch_path)
        _ids((*stations, *(s for s, _ in path)))
        if type(self.is_proof_aid) is not bool:
            raise ValueError("invalid proof-aid flag")
        if not all(_nat(c) for _, c in path):
            raise ValueError("invalid branch channel")
        object.__setattr__(self, "active_stations", stations)
        object.__setattr__(self, "active_domains", _domains(stations, self.active_domains))
        object.__setattr__(self, "branch_path", path)

    @property
    def semantic_digest(self):
        return digest((self.request_id, self.client_id, self.regime_id, self.trajectory_id,
                       self.profile_id, tuple(self.active_domains.items()), self.branch_path,
                       self.policy_id, self.root_request_digest, self.branch_digest, self.is_proof_aid))


def _validate(req, env):
    root = req.root_request
    if req.branch_path:
        if (type(root) is not RepackingRequest or root.branch_path
                or req.root_request_digest != root.semantic_digest):
            raise ValueError("missing or altered branch root")
        _validate(root, env)
        if _replay(root, env, req.branch_path) != req:
            raise ValueError("branch differs from root replay")
    elif any(x is not None for x in (root, req.root_request_digest, req.branch_digest)):
        raise ValueError("root carries branch provenance")
    active = {(v, c) for v, domain in req.active_domains.items() for c in domain}
    if (req.policy_id != env.policy_id
            or any(c not in env.domains.get(s, ()) for s, c in active.union(req.branch_path))):
        raise ValueError("request outside environment")
    for a, b in env.interference:
        if ((a in req.branch_path and (b in active or b in req.branch_path))
                or (b in req.branch_path and a in active)):
            raise ValueError("inconsistent or unpropagated branch")
    return tuple((a, b) for a, b in env.interference if a in active and b in active)


def _restrict(req, stations, env=None):
    stations = _ids(stations)
    if req.branch_path:
        # A proof aid is a distinct request. Keep every pivot and delete only
        # the requested non-pivots from its root, then replay that same path.
        _validate(req, env)
        root = _restrict(req.root_request, (*stations, *(s for s, _ in req.branch_path)))
        return _replay(root, env, req.branch_path)
    return replace(req, active_stations=stations, active_domains={s: req.active_domains[s] for s in stations},
                   is_proof_aid=req.is_proof_aid or stations != req.active_stations)


def _replay(root, env, path):
    domains = root.active_domains
    forbidden = set(env.interference)
    for pivot, channel in path:
        if channel not in domains.get(pivot, ()):
            raise ValueError("invalid pivot")
        domains = {s: tuple(c for c in values if _edge((pivot, channel), (s, c)) not in forbidden)
                   for s, values in domains.items() if s != pivot}
    return replace(root, active_stations=tuple(domains), active_domains=domains,
                   branch_path=path, root_request=root, root_request_digest=root.semantic_digest,
                   branch_digest=digest((root.semantic_digest, env.semantic_digest, path)))


def condition_repacking(req, env, pivot, channel):
    """Fix one active choice and propagate all its incident bans."""
    _validate(req, env)
    if not _nat(pivot) or not _nat(channel) or channel not in req.active_domains.get(pivot, ()):
        raise ValueError("invalid pivot")
    return _replay(req.root_request or req, env, (*req.branch_path, (pivot, channel)))


def verify_repacking_assignment(req, env, assignment) -> bool:
    """Check a complete assignment directly on the graph, independently of SAT."""
    try:
        _validate(req, env)
        return (isinstance(assignment, Mapping) and _ids(assignment) == req.active_stations
                and all(_nat(c) and c in req.active_domains[s] and c in env.domains[s]
                        for s, c in assignment.items())
                and all(assignment.get(u) != a or assignment.get(v) != b
                        for (u, a), (v, b) in env.interference))
    except (KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class EncodedRepackingCNF:
    request: RepackingRequest
    environment: RepackingEnvironment
    domains: tuple[tuple[int, tuple[int, ...]], ...]
    interference: tuple[Edge, ...]
    variables: tuple[Choice, ...]
    bijection_sha256: str
    clauses: tuple[Clause, ...]

    @property
    def var_of(self):
        return {pair: i for i, pair in enumerate(self.variables, 1)}

    @property
    def choice_of(self):
        return dict(enumerate(self.variables, 1))

    @property
    def semantic_digest(self):
        return digest((self.request.semantic_digest, self.environment.semantic_digest,
                       self.bijection_sha256, self.clauses))


def encode_repacking_to_cnf(req, env) -> EncodedRepackingCNF:
    edges = _validate(req, env)
    domains = tuple(req.active_domains.items())
    variables = tuple((s, c) for s, values in domains for c in values)
    var = {pair: i for i, pair in enumerate(variables, 1)}
    alo = tuple(tuple(var[s, c] for c in values) for s, values in domains)
    amo = tuple((-a, -b) for clause in alo for a, b in combinations(clause, 2))
    conflicts = tuple((-var[a], -var[b]) for a, b in edges)
    return EncodedRepackingCNF(req, env, domains, edges, variables,
                               digest(tuple(enumerate(variables, 1))), alo + amo + conflicts)


def _authentic(encoded):
    """Decode the paid CNF against the semantic obligations in wire order."""
    if (type(encoded) is not EncodedRepackingCNF or type(encoded.request) is not RepackingRequest
            or type(encoded.environment) is not RepackingEnvironment or type(encoded.clauses) is not tuple):
        return False
    try:
        edges = _validate(encoded.request, encoded.environment)
    except ValueError:
        return False
    domains = tuple(encoded.request.active_domains.items())
    groups = tuple(tuple((s, c) for c in cs) for s, cs in domains)
    variables = tuple(chain.from_iterable(groups))
    supplied = encoded.domains, encoded.interference, encoded.variables
    expected = domains, edges, variables
    # Python's True == 1 must not admit an alternate wire representation.
    if (supplied != expected or digest(supplied) != digest(expected)
            or encoded.bijection_sha256 != digest(tuple(enumerate(variables, 1)))):
        return False

    def obligations():
        for group in groups:
            yield 1, group
        for group in groups:
            for pair in combinations(group, 2):
                yield -1, pair
        for edge in edges:
            yield -1, edge

    # Check every literal through the inverse table without emitting another
    # clause set. Both strict zips reject missing or surplus wire data.
    try:
        for clause, (sign, choices) in zip(encoded.clauses, obligations(), strict=True):
            if type(clause) is not tuple:
                return False
            for lit, choice in zip(clause, choices, strict=True):
                if (type(lit) is not int or not 1 <= sign * lit <= len(variables)
                        or variables[sign * lit - 1] != choice):
                    return False
    except ValueError:
        return False
    return True


def verify_semantic_to_cnf_embedding(req, env, encoded, assignment, *, prepay=None) -> bool:
    if prepay is not None:
        prepay("verification", detail="nested direct assignment replay for CNF embedding")
    if not verify_repacking_assignment(req, env, assignment) or not _authentic(encoded):
        return False
    if encoded.request != req or encoded.environment != env:
        return False
    valuation = {i: assignment[s] == c for i, (s, c) in encoded.choice_of.items()}
    return all(any(valuation[abs(lit)] == (lit > 0) for lit in clause)
               for clause in encoded.clauses)


@dataclass(frozen=True)
class LRATAction:
    clause_id: int
    clause: Clause  # Empty iff the final addEmpty action.
    hints: tuple[int, ...]


def _propagate(clauses, decisions):
    """Return the exact unit/conflict trail and a free atom, or 0 for SAT."""
    trail = set(decisions)
    hints = []
    while True:
        pivot = 0
        for index, clause in enumerate(clauses, 1):
            if trail.intersection(clause):
                continue
            remaining = [lit for lit in clause if -lit not in trail]
            if len(remaining) < 2:
                hints.append(index)
                if not remaining:
                    return tuple(hints), None
                trail.add(remaining[0])
                break
            pivot = pivot or abs(remaining[0])
        else:
            return tuple(hints), pivot


def generate_synthetic_lrat_proof(encoded_cnf, *, prepay=None) -> tuple[LRATAction, ...]:
    """DPLL with decision nogoods. An empty result supplies no denial."""
    if not _authentic(encoded_cnf):
        raise ValueError("unauthenticated CNF")
    clauses = list(encoded_cnf.clauses)
    actions = []

    def refute(prefix):
        while True:
            if prepay is not None:
                prepay("discovery", detail=f"DPLL propagation {prefix}")
            hints, pivot = _propagate(clauses, prefix)
            if pivot is None:
                # Assuming the negation of this clause reproduces the trail.
                learned = tuple(-lit for lit in prefix)
                clauses.append(learned)
                actions.append(LRATAction(len(clauses), learned, hints))
                return True
            if not pivot or not refute((*prefix, pivot)):
                return False
            # The learned clause forces the opposite polarity on this prefix.

    return tuple(actions) if refute(()) else ()


def _well_formed(actions, encoded):
    """Std stops at addEmpty and ignores IDs. Enforce an exact transcript here."""
    if not isinstance(actions, tuple) or not actions:
        return False
    clauses = list(encoded.clauses)
    for step, action in enumerate(actions):
        if (type(action) is not LRATAction or not _nat(action.clause_id)
                or action.clause_id != len(clauses) + 1
                or type(action.clause) is not tuple or type(action.hints) is not tuple
                or not action.hints or bool(action.clause) != (step < len(actions) - 1)
                or any(type(x) is not int or not 1 <= abs(x) <= len(encoded.variables)
                       for x in action.clause)
                or len({abs(x) for x in action.clause}) != len(action.clause)):
            return False
        trail = {-x for x in action.clause}
        for j, hint in enumerate(action.hints):
            if not _nat(hint) or not 1 <= hint <= len(clauses):
                return False
            clause = clauses[hint - 1]
            if trail.intersection(clause):
                return False
            remaining = [lit for lit in clause if -lit not in trail]
            if len(remaining) != int(j < len(action.hints) - 1):
                return False
            trail.update(remaining)
        clauses.append(action.clause)
    return True


_LRAT = "Std.Tactic.BVDecide.LRAT"
_HEADER = f"import {_LRAT}.Checker\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 8192\n"
EXPECTED_CHECK_SOUND_AXIOMS = frozenset({"Classical.choice", "Quot.sound", "propext"})
_IMPORT_PINS = {
    "Init": "75080ddb445f04a8e53a25146764cf35a32b92a7f71857a9f62235c8cc19462f",
    _LRAT + ".Checker": "c9ac7a725696ce77fcaa09281d36ad7e371f01aa0930e003f6162be4c41bef1d",
}


@lru_cache(maxsize=2)
def _import_closure(module):
    """Measure all loaded regions once per worker, independently of proof evaluation."""
    expected = _IMPORT_PINS[module]
    imports = "{module := `Init}"
    if module != "Init":
        imports += ", {module := `" + module + "}"
    probe = f"""import Lean.Environment
open Lean
#eval do
  let env ← importModules #[{imports}] {{}}
  for region in env.header.regions do IO.println region.filePath
"""
    result = lean._run(("/lean/bin/lean", "-j1", "--stdin"), probe, timeout=30)
    if result.code or result.timeout or result.err:
        raise ValueError("failed to measure import closure")
    hashes = {}
    for line in result.out.splitlines():
        if not re.fullmatch(r"/lean/lib/lean/(Init|Std)(/[A-Za-z0-9_/]+)?\."
                            r"(olean(\.private|\.server)?|ir(\.sig)?)", line):
            raise ValueError(f"unexpected import region: {line}")
        path = line.removeprefix("/lean/lib/lean/")
        hashes[path] = sha256((lean.LEAN_HOME / "lib/lean" / path).read_bytes()).hexdigest()
    if digest(hashes) != expected:
        raise ValueError("changed import closure")
    return expected


def _kernel(source: str, names: tuple[str, ...], *, allowed=lean.ALLOWED_TRUST_AXIOMS,
            timeout=30.0):
    """Compile evaluator-owned declarations in a fresh bwrap tmpfs, with no imports from cwd."""
    source = source.rstrip() + "\n"
    first_line = source.count("\n") + 1
    source += "".join(f"#print axioms {name}\n" for name in names)
    report = dict(verified=False, axioms=[], source_bytes=len(source.encode()),
                  source_sha256=sha256(source.encode()).hexdigest(), reason="INFRA")
    start = time.monotonic()
    try:
        lean._check_pins()
        imports = re.findall(r"^\s*import\s+(.+)$", source, re.MULTILINE)
        if len(imports) != 1 or imports[0] not in _IMPORT_PINS:
            raise ValueError("unqualified proof import")
        report["import_closure_sha256"] = _import_closure(imports[0])
        result = lean._run(("/bin/sh", "-ec",
                            "cat > Proof.lean\nexec /lean/bin/lean -j1 --json Proof.lean"),
                           source, mounts=lean._TOOLS, timeout=timeout)
        if result.timeout:
            report.update(reason="TIMEOUT")
        elif result.code or result.err:
            report.update(reason="KERNEL", error=(result.err or result.out)[:700])
        else:
            messages = lean._messages(result)
            if len(messages) != len(names) or not names:
                raise ValueError("unexpected kernel diagnostics")
            by_name = {name: sorted(lean._axioms(messages, name, first_line + i, "Proof.lean"))
                       for i, name in enumerate(names)}
            axioms = set().union(*by_name.values())
            ok = axioms <= allowed
            report.update(verified=ok, axioms=sorted(axioms), theorem_axioms=by_name,
                          reason="OK" if ok else "AXIOMS")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report.update(error=str(exc)[:400])
    report.update(wall_seconds=time.monotonic() - start)
    return report


def qualify_lean435_lrat_checker():
    """Check the pinned build, an end-to-end denial and its transitive assumptions."""
    try:
        lean._check_pins()
        version = lean._run(("/lean/bin/lean", "--version")).require().strip()
        if not version.startswith("Lean (version 4.35.0,") or lean.COMMIT not in version:
            raise ValueError("Lean version mismatch")
    except (OSError, RuntimeError, ValueError) as exc:
        return dict(verified=False, reason="INFRA", error=str(exc)[:400])
    domains = {1: (1,), 2: (1,)}
    env = RepackingEnvironment((1, 2), domains, (((1, 1), (2, 1)),), "fixed")
    q = RepackingRequest("q", "c", "r", "t", "p", (1, 2), domains, (), env.policy_id)
    encoded = encode_repacking_to_cnf(q, env)
    report = verify_cnf_unsat_lean435(encoded, generate_synthetic_lrat_proof(encoded))
    return dict(report, version=version, production_authorized=False)


def _array(items):
    return "#[" + ", ".join(map(str, items)) + "]"


def _lean_action(action):
    hints = _array(action.hints)
    if not action.clause:
        return f".addEmpty {action.clause_id} {hints}"
    return f".addRup {action.clause_id} {_array(action.clause)} {hints}"


def _lean_refutation(encoded, actions):
    def clause(literals):
        pairs = (f"({abs(x)-1}, {str(x > 0).lower()})" for x in literals)
        return ".ofLiterals [" + ", ".join(pairs) + "]"

    cnf = _array(map(clause, encoded.clauses))
    proof = _array(map(_lean_action, actions))
    # Ordinary Nat hashes make reduction depend on the opaque platform word
    # size. Distinct multiples of 2^64 all have hash 0, but remain distinct
    # atoms by Nat equality. Lean relabels both inputs and proves the pullback.
    source = _HEADER + f"""
def dense : Std.Sat.CNF Nat := ⟨{cnf}⟩
def denseProof : Array {_LRAT}.IntAction := {proof}
def sparse (i : Nat) := i * 18446744073709551616
def cnf := dense.relabel sparse

def sparseLit (lit : Int) : Int :=
  let id := Int.ofNat (sparse (lit.natAbs - 1) + 1)
  if lit < 0 then -id else if lit > 0 then id else 0

def lratProof : Array Std.Tactic.BVDecide.LRAT.IntAction :=
  denseProof.map fun
    | .addRup id lits hints => .addRup id (lits.map sparseLit) hints
    | .addEmpty id hints => .addEmpty id hints
    | other => other

theorem cnf_unsat : cnf.Unsat :=
  Std.Tactic.BVDecide.LRAT.check_sound lratProof cnf (by with_unfolding_all rfl)
"""
    return source, len(proof.encode())


def verify_cnf_unsat_lean435(encoded_cnf, lrat_actions, *, timeout=30.0, bridge=None):
    """Authorize only an authenticated semantic denial, never a solver status."""
    if not _authentic(encoded_cnf) or not _well_formed(lrat_actions, encoded_cnf):
        return dict(verified=False, reason="INVALID_CERTIFICATE", axioms=[])
    if bridge is not None and (bridge.source != encoded_cnf.request
                               or bridge.env_source != encoded_cnf.environment
                               or not bridge.witness):
        return dict(verified=False, reason="INVALID_BRIDGE", axioms=[])
    source, size = _lean_refutation(encoded_cnf, lrat_actions)
    source += _semantic_bridge(encoded_cnf)
    # A transport replay extends precisely the source declaration sequence.
    denial_hash = sha256(source.encode()).hexdigest()
    names = (_LRAT + ".check_sound", "cnf_unsat", "semantic_to_cnf", "repacking_unsat")
    if bridge is not None:
        source += _lean_projection(bridge)
        names += ("transport", "target_unsat")
    report = _kernel(source, names, timeout=timeout)
    if report["verified"]:
        # The qualified checker has an exact fingerprint. Its clients have a
        # ceiling only. Recheck the named reports independently of their union.
        deps = report.get("theorem_axioms")
        if (not isinstance(deps, Mapping) or set(deps) != set(names)
                or not all(isinstance(values, list) and all(isinstance(x, str) for x in values)
                           for values in deps.values())
                or set(deps[_LRAT + ".check_sound"]) != EXPECTED_CHECK_SOUND_AXIOMS
                or any(not set(deps[name]) <= lean.ALLOWED_TRUST_AXIOMS for name in names[1:])):
            report = dict(report, verified=False, reason="AXIOMS")
    return dict(report, proof_bytes=size, steps=len(lrat_actions), denial_sha256=denial_hash,
                cnf_sha256=encoded_cnf.semantic_digest, proof_sha256=digest(lrat_actions))


def _semantic_bridge(encoded: EncodedRepackingCNF) -> str:
    """Generate a semantic theorem independent of the contradiction argument.

    Declare the request in station/channel coordinates. The kernel checks both
    pullbacks along the variable table, the distinctness premise of each AMO
    clause and exact equality to the CNF consumed by the LRAT checker.
    """
    def lean_list(items):
        return "[" + ", ".join(map(str, items)) + "]"

    domains = lean_list(lean_list((s, c) for c in cs) for s, cs in encoded.domains)
    table = encoded.variables
    positive, exclusive, conflicts = [], [], []
    for clause in encoded.clauses:
        if not clause or clause[0] > 0:
            positive.append(lean_list(v - 1 for v in clause))
        else:
            i, j = (-v - 1 for v in clause)
            group = exclusive if table[i][0] == table[j][0] else conflicts
            group.append((i, j))
    return f"""
open Std.Sat
abbrev Cell := Nat × Nat
def domains : List (List Cell) := {domains}
def bans : List (Cell × Cell) := {lean_list(encoded.interference)}
def ValidRepacking (γ : Nat → Nat) : Prop :=
  (∀ d ∈ domains, ∃ a ∈ d, γ a.1 = a.2) ∧
  (∀ e ∈ bans, γ e.1.1 = e.1.2 → γ e.2.1 ≠ e.2.2)
def table : Array Cell := #{lean_list(table)}
def location (i : Nat) : Cell := table[i]?.getD (0, 0)
def selected (γ : Nat → Nat) (i : Nat) := γ (location i).1 == (location i).2
def encodeAssign (γ : Nat → Nat) (i : Nat) := selected γ (i / 18446744073709551616)
def positive : List (List Nat) := {lean_list(positive)}
def exclusive : List (Nat × Nat) := {lean_list(exclusive)}
def conflicts : List (Nat × Nat) := {lean_list(conflicts)}
def atLeastOne (is : List Nat) : CNF.Clause Nat := .ofLiterals (is.map (·, true))
def excludePair (e : Nat × Nat) : CNF.Clause Nat := .ofLiterals [(e.1, false), (e.2, false)]

theorem semantic_to_cnf : ∀ γ, ValidRepacking γ → cnf.Sat (encodeAssign γ) := by
  intro γ valid
  apply CNF.sat_relabel
  have pullback : encodeAssign γ ∘ sparse = selected γ := by
    funext i
    simp [encodeAssign, sparse]
  rw [pullback]
  have dp : positive.map (List.map location) = domains := rfl
  have np : conflicts.map (Prod.map location location) = bans := rfl
  have amo : ∀ e ∈ exclusive, (location e.1).1 = (location e.2).1 ∧
      (location e.1).2 ≠ (location e.2).2 := by decide
  have clauses : dense.clauses = (positive.map atLeastOne ++
      (exclusive ++ conflicts).map excludePair).toArray := rfl
  apply CNF.sat_iff_all_mem_sat.mpr
  intro c hc
  rw [CNF.Internal.mem_iff, clauses, List.mem_toArray, List.mem_append] at hc
  rcases hc with hp | hn
  · obtain ⟨is, hi, rfl⟩ := List.mem_map.mp hp
    obtain ⟨a, ha, hs⟩ := valid.left (is.map location) (dp ▸ List.mem_map_of_mem hi)
    obtain ⟨i, h, rfl⟩ := List.mem_map.mp ha
    simp [atLeastOne, CNF.Clause.sat_def, CNF.Clause.eval, selected]
    exact ⟨i, h, hs⟩
  · obtain ⟨⟨i, j⟩, he, rfl⟩ := List.mem_map.mp hn
    have forbidden : γ (location i).1 = (location i).2 → γ (location j).1 ≠ (location j).2 := by
      intro a b
      rcases List.mem_append.mp he with hm | hm
      · obtain ⟨st, ne⟩ := amo (i, j) hm
        exact ne (a.symm.trans ((congrArg γ st).trans b))
      · exact valid.right (location i, location j)
          (np ▸ List.mem_map_of_mem (f := Prod.map location location) hm) a b
    simp [excludePair, CNF.Clause.sat_def, CNF.Clause.eval, selected]
    exact (Decidable.em _).elim (fun h => .inr (forbidden h)) .inl

theorem repacking_unsat : ¬ ∃ γ, ValidRepacking γ := by
  rintro ⟨γ, h⟩
  exact Bool.noConfusion ((cnf_unsat (encodeAssign γ)).symm.trans (semantic_to_cnf γ h))
"""


def _lean_projection(bridge):
    """Independently prove the concrete positive implication and its contrapositive."""
    def lookup(rows, default):
        return "\n".join(f"  | {x} => {rows[x]}" for x in sorted(rows)) + f"\n  | _ => {default}"

    i, p = bridge.mapping.station_map, bridge.mapping.channel_maps
    source, target = bridge.source, bridge.target
    domains = [(s, [(s, c) for c in cs]) for s, cs in source.active_domains.items()]
    channels = [(s, d, c) for s in sorted(p) for d, c in sorted(p[s].items())]
    target_domains = {s: list(cs) for s, cs in target.active_domains.items()}
    edges = list(_validate(target, bridge.env_target))
    return f"""
set_option synthInstance.maxSize 4096
def rows : List (Nat × List Cell) := {domains}
def imageStation : Nat → Nat
{lookup(i, 0)}
def projection : List (Nat × Nat × Nat) := {channels}
def channel (s d : Nat) : Nat :=
  ((projection.find? (fun r => r.1 == s && r.2.1 == d)).map (·.2.2)).getD 0
def active : List Nat := {list(target.active_stations)}
def allowed : Nat → List Nat
{lookup(target_domains, "[]")}
def targetBans : List (Cell × Cell) := {edges}
def TargetValid (y : Nat → Nat) : Prop :=
  (∀ s ∈ active, y s ∈ allowed s) ∧
  (∀ e ∈ targetBans, y e.1.1 = e.1.2 → y e.2.1 ≠ e.2.2)
def pull (y : Nat → Nat) (s : Nat) := channel s (y (imageStation s))

theorem transport (y : Nat → Nat) (h : TargetValid y) : ValidRepacking (pull y) := by
  have dom : ∀ r ∈ rows, imageStation r.1 ∈ active ∧
      ∀ d ∈ allowed (imageStation r.1), (r.1, channel r.1 d) ∈ r.2 := by decide
  have safe : ∀ e ∈ bans, imageStation e.1.1 ∈ active ∧ imageStation e.2.1 ∈ active ∧
      ∀ d ∈ allowed (imageStation e.1.1), ∀ b ∈ allowed (imageStation e.2.1),
        channel e.1.1 d = e.1.2 → channel e.2.1 b = e.2.2 →
        ((imageStation e.1.1, d), (imageStation e.2.1, b)) ∈ targetBans ∨
        ((imageStation e.2.1, b), (imageStation e.1.1, d)) ∈ targetBans := by decide
  constructor
  · intro cs hc
    have table : rows.map Prod.snd = domains := rfl
    rw [← table] at hc
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hc
    obtain ⟨ha, hd⟩ := dom r hr
    exact ⟨(r.1, pull y r.1), hd _ (h.left _ ha), rfl⟩
  · intro e he eq1 eq2
    obtain ⟨hu, hv, hp⟩ := safe e he
    rcases hp _ (h.left _ hu) _ (h.left _ hv) eq1 eq2 with hf | hr
    · exact h.right _ hf rfl rfl
    · exact h.right _ hr rfl rfl

theorem target_unsat : ¬ ∃ y, TargetValid y := by
  rintro ⟨y, h⟩
  exact repacking_unsat ⟨pull y, transport y h⟩
"""


# Fixed-policy obstruction certificates. The background is part of the original
# request. Every probe keeps the original client, branch and domains.
@dataclass(frozen=True)
class DeletionProbe:
    stations: tuple[int, ...]
    answer: dict[int, int] | tuple[LRATAction, ...] | None


@dataclass(frozen=True)
class MinimalObstruction:
    request: RepackingRequest
    env: RepackingEnvironment
    background: tuple[int, ...]
    stations: tuple[int, ...]
    actions: tuple[LRATAction, ...]
    deletions: dict[int, dict[int, int]]
    probes: tuple[DeletionProbe, ...]

    @property
    def charges(self):
        return len(self.probes)


class ObstructionFailure(ValueError):
    """Even unsuccessful searches retain a debit for every dispatched probe."""

    def __init__(self, reason, probes):
        super().__init__(reason)
        self.probes = tuple(probes)
        self.charges = len(probes)


def solve_synthetic_repacking(request, env, *, prepay=None):
    """Small deterministic oracle. A verdict alone is never a certificate."""
    stations = request.active_stations
    for values in product(*(request.active_domains[s] for s in stations)):
        if prepay is not None:
            prepay("verification", detail=f"{request.request_id} test assignment {values}")
        assignment = dict(zip(stations, values))
        if verify_repacking_assignment(request, env, assignment):
            return assignment
    if prepay is not None:
        prepay("compilation", detail=f"{request.request_id} encode CNF")
    encoded = encode_repacking_to_cnf(request, env)
    if prepay is not None:
        prepay("compilation", detail=f"{request.request_id} emit LRAT")
    return generate_synthetic_lrat_proof(encoded, prepay=prepay)


def find_minimal_obstruction(background, request, env, solver=None, *, prepay=None):
    """Probe the full request, then try removing each optional station once.

    The solver returns an assignment dict or an LRAT action tuple. Unknown
    answers abort the entire search. Small conflicts remain negative controls.
    """
    _validate(request, env)
    bg = _ids(background)
    if not set(bg) <= set(request.active_stations):
        raise ValueError("background must be fixed within the request")
    probes = []

    def probe(optional):
        q = _restrict(request, tuple(sorted((*bg, *optional))), env)
        probes.append(DeletionProbe(q.active_stations, None))
        try:
            if solver is None:
                if prepay is not None:
                    category = "discovery" if q.active_stations == request.active_stations else "minimization"
                    prepay(category, detail=f"solve {q.active_stations}")
                answer = solve_synthetic_repacking(q, env, prepay=prepay)
            else:
                answer = solver(q, env)
        except TimeoutError as exc:
            raise ObstructionFailure("solver timeout", probes) from exc
        if isinstance(answer, dict):
            if prepay is not None:
                prepay("verification", detail=f"check deletion assignment {q.active_stations}")
            if not verify_repacking_assignment(q, env, answer):
                raise ObstructionFailure("unverified solver answer", probes)
            answer = dict(answer)
        elif isinstance(answer, tuple) and answer:
            if prepay is not None:
                prepay("compilation", detail=f"reconstruct obstruction CNF {q.active_stations}")
            encoded = encode_repacking_to_cnf(q, env)
            if prepay is not None:
                prepay("verification", detail=f"check obstruction proof {q.active_stations}")
            if not verify_cnf_unsat_lean435(encoded, answer)["verified"]:
                raise ObstructionFailure("unverified solver answer", probes)
        else:
            raise ObstructionFailure("unverified solver answer", probes)
        probes[-1] = DeletionProbe(q.active_stations, answer)
        return answer

    optional = tuple(s for s in request.active_stations if s not in bg)
    h = optional
    proof = probe(h)
    if isinstance(proof, dict):
        raise ObstructionFailure("feasible request", probes)
    witnesses = {}
    simple, _ = _collapse_channels(request, env)
    _, order = _canonical_graph(simple, env, background=bg)
    for s in order:
        if s in bg:
            continue
        reduced = tuple(t for t in h if t != s)
        answer = probe(reduced)
        if isinstance(answer, dict):
            witnesses[s] = answer
        else:
            h, proof = reduced, answer
    if not h:
        raise ObstructionFailure("infeasible background", probes)
    # An earlier SAT probe can contain stations deleted later. Restrict its
    # actual assignment, without a new solver call or a new client.
    deletions = {s: {t: witnesses[s][t] for t in (*bg, *h) if t != s} for s in h}
    return MinimalObstruction(request, env, bg, h, proof, deletions, tuple(probes))


# Every unary scope is also a binary scope with the second argument ignored.
# The first three bits already supply a deletion outside any pair of indices.
_O5 = """prelude
import Init
def kept (k i : Nat) : Bool := !(k == i)

theorem outside (i j : Nat) :
    ∃ k, k < 3 ∧ kept k i = true ∧ kept k j = true :=
  match i, j with
  | 0, 0 => ⟨1, by decide, rfl, rfl⟩
  | 0, 1 => ⟨2, by decide, rfl, rfl⟩
  | 0, _+2 => ⟨1, by decide, rfl, rfl⟩
  | 1, 0 => ⟨2, by decide, rfl, rfl⟩
  | _+2, 0 => ⟨1, by decide, rfl, rfl⟩
  | _+1, _+1 => ⟨0, by decide, rfl, rfl⟩

theorem binary (n : Nat) (large : 3 ≤ n) (i j : Fin n) (p : Bool → Bool → Prop)
    (pass : ∀ k : Fin n, p (kept k.val i.val) (kept k.val j.val)) : p true true := by
  obtain ⟨k, h, a, b⟩ := outside i.val j.val
  have t : p (kept k i.val) (kept k j.val) := pass ⟨k, Nat.lt_of_lt_of_le h large⟩
  rw [a, b] at t
  exact t

theorem unary (n : Nat) (large : 3 ≤ n) (i : Fin n) (p : Bool → Prop)
    (pass : ∀ k : Fin n, p (kept k.val i.val)) : p true :=
  binary n large i i (fun x _ => p x) pass

theorem conjunction (n : Nat) (large : 3 ≤ n) (I : Type)
    (i j : I → Fin n) (p : I → Bool → Bool → Prop)
    (pass : ∀ k : Fin n, ∀ t, p t (kept k.val (i t).val) (kept k.val (j t).val)) :
    ∀ t, p t true true :=
  fun t => binary n large (i t) (j t) (p t) (fun k => pass k t)
"""


def _accepts(scope, table, face):
    row = sum(1 << index for index, s in enumerate(scope) if s in face)
    return bool(table & (1 << row))


def verify_repacking_transition_o1_o5(obstruction, *, old_memory=None, core_cases=(), prepay=None):
    """Replay a charged certificate. A memory item is (scope, truth-table mask).

    A core case pairs a tuple of optional stations with an assignment including
    the background. Only this fixed face is in scope.
    """
    failed = dict(verified=False, O1=False, O2=False, O3=False, O4=False, O5=False)
    if not isinstance(obstruction, MinimalObstruction):
        return failed
    q, env, bg = obstruction.request, obstruction.env, obstruction.background
    try:
        answers = iter(obstruction.probes)
        # Recompute the minimizer, including its full dispatch order. A claimed
        # proof, witness or probe count is never an authority.
        replay = find_minimal_obstruction(bg, q, env, lambda *_: next(answers).answer, prepay=prepay)
        if replay != obstruction:
            return failed
    except (StopIteration, AttributeError, KeyError, TypeError, ValueError):
        return failed
    h = replay.stations
    faces = [r for n in range(len(h) + 1) for r in combinations(h, n)]
    proper = faces[:-1]
    tables = [(scope, mask) for n in (1, 2) for scope in combinations(h, n)
              for mask in range(1 << (1 << n))]
    sound = [item for item in tables if all(_accepts(*item, r) for r in proper)]
    old = sound if old_memory is None else tuple(old_memory)
    g2 = {r for r in faces if all(_accepts(*item, r) for item in sound)}
    new = g2 - {h}
    o1 = all(item in sound for item in old) and new <= g2
    o2 = h in g2  # The replay above verified LRAT for exactly B ∪ H.

    def check(r, assignment):
        if prepay is not None:
            prepay("verification", detail=f"face assignment {r}")
        return verify_repacking_assignment(_restrict(q, tuple(sorted((*bg, *r))), env), env, assignment)

    o3 = True
    for r in sorted(new):
        missing = next(s for s in h if s not in r)
        restricted = {s: replay.deletions[missing][s] for s in (*bg, *r)}
        if not check(r, restricted):
            o3 = False
    o4 = (len(new - {()}) >= 2 and
          all(r in new and check(r, assignment) for r, assignment in core_cases))
    control = {r for r in faces if any(s not in r for s in h)}
    boolean_guard = control == new == set(proper)
    names = ("binary", "unary", "conjunction")
    kernel = (_kernel(_O5, names, allowed=frozenset()) if len(h) >= 3
              else dict(verified=False, axioms=None))
    by_name = kernel.get("theorem_axioms")
    o5 = kernel["verified"] and not kernel["axioms"] and by_name == {name: [] for name in names}
    return dict(verified=all((o1, o2, o3, o4, o5, boolean_guard)),
                O1=o1, O2=o2, O3=o3, O4=o4, O5=o5, o5_axioms=kernel["axioms"], o5_theorem_axioms=by_name,
                table_count=len(tables), sound_count=len(sound),
                rejecting_count=sum(not _accepts(*item, h) for item in sound),
                accepted=tuple(sorted(new)), arbitrary_boolean_expressible=boolean_guard)


def _structurally_feasible(q, env):
    """Sufficient test for a deletion, without searching any assignments.

    A station with fewer incident neighbors than channels can always be
    extended when each neighbor choice forbids at most one of its channels.
    For the last two stations count the allowed pairs directly.
    """
    edges = _validate(q, env)
    remaining = set(q.active_stations)
    while len(remaining) > 2:
        for u in sorted(remaining):
            neighbors = [b for edge in edges for a, b in (edge, edge[::-1]) if a[0] == u]
            if (len(set(neighbors)) == len(neighbors)
                    and len({s for s, _ in neighbors}) < len(q.active_domains[u])):
                remaining.remove(u)
                edges = tuple(e for e in edges if u not in (e[0][0], e[1][0]))
                break
        else:
            return False
    if len(remaining) == 2:
        u, v = remaining
        return len(edges) < len(q.active_domains[u]) * len(q.active_domains[v])
    return True


def _channel_neighbors(q, env):
    neighbors = {(s, c): set() for s, cs in q.active_domains.items() for c in cs}
    for a, b in _validate(q, env):
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def _canonical_graph(q, env, *, fixed_order=None, tie_break=None, background=()):
    """Exact code and a minimizing station order for a small synthetic graph.

    Each next station records every channel's degree and incidence to all
    preceding choices. This encodes every ban once. Only equal prefixes can
    tie, so branch only on those stations and orderings of their tied rows.
    Raw IDs break ties only after the entire graph code agrees.
    """
    neighbors = _channel_neighbors(q, env)

    def extend(order, cells):
        if len(order) == len(q.active_stations):
            return (), tie_break(order) if tie_break else (), order
        candidates = {}
        stations = (fixed_order[len(order)],) if fixed_order is not None else q.active_stations
        for s in stations:
            if s in order:
                continue
            rows = {}
            for c in q.active_domains[s]:
                adjacent = neighbors[s, c]
                row = len(adjacent), tuple(cell in adjacent for cell in cells)
                rows.setdefault(row, []).append((s, c))
            # Preserve the fixed background and visit isolated riders last.
            profile = tuple(sorted(row for row, choices in rows.items() for _ in choices))
            code = s in background, not any(degree for degree, _ in profile), len(profile), profile
            candidates.setdefault(code, []).append((s, rows))
        first = min(candidates)
        suffixes = (extend((*order, s), cells + tuple(chain.from_iterable(blocks)))
                    for s, rows in candidates[first]
                    for blocks in product(*(permutations(rows[row]) for row in sorted(rows))))
        suffix, secondary, labels = min(suffixes)
        return (first, *suffix), secondary, labels

    code, _, order = extend((), ())
    return code, order


def _unconditionally_extendable(q, env, u):
    """Can every locally valid assignment of the neighbors extend to u?"""
    neighbors = _channel_neighbors(q, env)
    blocked = {}
    for c in q.active_domains[u]:
        for cell in neighbors[u, c]:
            blocked.setdefault(cell, set()).add(c)
    stations = sorted({s for s, _ in blocked})
    worst = sum(max(len(blocked.get((s, c), ())) for c in q.active_domains[s])
                for s in stations)
    if worst < len(q.active_domains[u]):
        return True
    domains = [q.active_domains[s] for s in stations]
    if prod(map(len, domains)) > 4096:
        return False  # Leave larger neighborhoods to ordinary deletion probes.
    has_valid = False
    for values in product(*domains):
        choices = tuple(zip(stations, values))
        if any(a in neighbors[b] for a, b in combinations(choices, 2)):
            continue
        has_valid = True
        forbidden = set().union(*(blocked.get(cell, ()) for cell in choices))
        if len(forbidden) == len(q.active_domains[u]):
            return False
    # An inconsistent neighborhood alone cannot justify priority over ordinary deletions.
    return has_valid


def _station_support(q, env, prepay, *, tie_break=None):
    """Strip extendable stations first and certify each smaller UNSAT graph."""
    required = set()

    def candidates(core):
        if prepay is not None:
            prepay("indexing", detail=f"{q.request_id} canonicalize support")
        simple, _ = _collapse_channels(core, env)
        secondary = tie_break(core) if tie_break else None
        _, order = _canonical_graph(simple, env, tie_break=secondary)
        ambiguous = []
        for u in order:
            if u in required:
                continue
            if prepay is not None:
                prepay("verification", detail=f"{q.request_id} structural deletion {u}")
            reduced = _restrict(core, (s for s in core.active_stations if u != s), env)
            if _structurally_feasible(reduced, env):
                required.add(u)
            elif _unconditionally_extendable(simple, env, u):
                yield u, reduced
            else:
                ambiguous.append((u, reduced))
        yield from ambiguous

    core = q
    while True:
        for u, reduced in candidates(core):
            if prepay is not None:
                prepay("minimization", detail=f"{q.request_id} probe deletion {u}")
            answer = solve_synthetic_repacking(reduced, env, prepay=prepay)
            if isinstance(answer, dict):
                if prepay is not None:
                    prepay("verification", detail=f"{q.request_id} replay deletion witness {u}")
                if not verify_repacking_assignment(reduced, env, answer):
                    raise ValueError("invalid deletion witness")
                # SAT witnesses restrict to every subsequent sub-instance.
                required.add(u)
                continue
            if prepay is not None:
                prepay("compilation", detail=f"{q.request_id} encode deletion {u}")
            encoded = encode_repacking_to_cnf(reduced, env)
            if prepay is not None:
                prepay("verification", detail=f"{q.request_id} certify deletion {u}")
            if not verify_cnf_unsat_lean435(encoded, answer)["verified"]:
                raise ValueError("unverified obstruction support")
            core = reduced
            break  # Rebuild both labelings before probing the next deletion.
        else:
            return core


def _collapse_channels(q, env):
    """Identify interchangeable choices by their exact active forbidden neighbors."""
    neighbors = _channel_neighbors(q, env)
    representatives, domains = {}, {}
    for s, values in q.active_domains.items():
        labels = {}
        for c in values:
            representatives[s, c] = labels.setdefault(frozenset(neighbors[s, c]), c)
        domains[s] = tuple(labels.values())
    return _with_domains(q, domains, env), representatives


def _reduce_dominated(q, env, *, all_representatives=False):
    """Collapse twins and remove strictly worse choices to a fixed point."""
    representatives = {(s, c): (c,) for s, cs in q.active_domains.items() for c in cs}
    while True:
        simple, twins = _collapse_channels(q, env)
        neighbors = _channel_neighbors(simple, env)
        # All stations see the same snapshot. Removing a choice may expose
        # new twins or a new strict inclusion only in the next round.
        domains = {}
        for s, cs in simple.active_domains.items():
            domains[s] = tuple(d for d in cs if not any(
                neighbors[s, c] < neighbors[s, d] for c in cs))
        # Compose only replacements valid before this round's deletions.
        # Several incomparable minima can dominate the same choice.
        for (s, original), choices in representatives.items():
            banned = [neighbors[s, twins[s, c]] for c in choices]
            representatives[s, original] = tuple(
                c for c in domains[s] if any(neighbors[s, c] <= bans for bans in banned))
        if domains == simple.active_domains:
            break
        q = _with_domains(simple, domains, env)
    if all_representatives:
        return simple, representatives
    return simple, {cell: choices[0] for cell, choices in representatives.items()}


def _with_domains(q, domains, env):
    if domains == q.active_domains:
        return q
    if q.branch_path:
        root = q.root_request
        root = replace(root, active_domains=dict(root.active_domains) | domains)
        return _replay(root, env, q.branch_path)
    return replace(q, active_domains=domains)


def obstruction_support(q, env, *, prepay=None):
    """Return the normalized support for comparing certified obstructions."""
    return _collapse_channels(_station_support(q, env, prepay), env)[0]


# Projection certificates and the independent containment ledger.
@dataclass(frozen=True)
class RepackingProjectionMap:
    station_map: Mapping[int, int]
    channel_maps: Mapping[int, Mapping[int, int]]
    # A policy switch must be explicitly scoped (target policy, source policy).
    # Only policies fully represented by the finite domains and bans are modeled.
    policy_translation: tuple[str, str] | None = None

    def __post_init__(self):
        object.__setattr__(self, "station_map", MappingProxyType(dict(self.station_map)))
        object.__setattr__(self, "channel_maps", MappingProxyType({
            s: MappingProxyType(dict(p)) for s, p in self.channel_maps.items()}))

    @property
    def semantic_digest(self):
        return digest((sorted(self.station_map.items()),
                       sorted((s, sorted(p.items())) for s, p in self.channel_maps.items()),
                       self.policy_translation))

    def project(self, assignment):
        return {s: self.channel_maps[s][assignment[t]] for s, t in self.station_map.items()}


def _local_projection(source, target, env_source, env_target, mapping):
    """Check implication before any denial lookup. Return a local gap or ().

    None means invalid. An empty witness can only support a competing baseline.
    """
    try:
        left = set(_validate(source, env_source))
        right = set(_validate(target, env_target))
        i, p = mapping.station_map, mapping.channel_maps
        a, b = source.active_domains, target.active_domains
        policies = (target.policy_id, source.policy_id)
        if (mapping.policy_translation != (policies if policies[0] != policies[1] else None)
                or _ids(i) != source.active_stations or _ids(p) != source.active_stations
                or not set(_ids(i.values())) <= b.keys() or not i):
            return None
        for u in a:
            if (_ids(p[u]) != b[i[u]]
                    or any(not _nat(c) or c not in a[u] for c in p[u].values())):
                return None
    except (AttributeError, TypeError, KeyError, ValueError):
        return None

    # Only stations participating in an actual source ban can witness strictness.
    incident = {s for edge in left for s, _ in edge}
    gap = next((((u, c),) for u in a if u in incident
                for c in a[u] if c not in p[u].values()), ())
    support = {u: set() for u in a}
    target_edges = {frozenset((u, v)) for (u, _), (v, _) in right}
    if any(frozenset((i[u], i[v])) not in target_edges for (u, _), (v, _) in left):
        # Even a vacuously avoided constraint cannot certify a missing edge.
        return None
    for u, v in combinations(a, 2):
        image = set()
        for x, y in product(b[i[u]], b[i[v]]):
            projected = ((u, p[u][x]), (v, p[v][y]))
            if _edge((i[u], x), (i[v], y)) in right:
                if projected in left:
                    support[u].add(v)
                    support[v].add(u)
            elif projected in left:
                # This includes every pair in the absence of a target edge.
                return None
            else:
                image.add(projected)
        if not gap and u in incident and v in incident:
            gap = next((pair for x, y in product(a[u], a[v])
                        if (pair := ((u, x), (v, y))) not in left | image), ())
    if not gap:
        return ()
    # Require one connected component of actually preserved bans. In particular
    # a separate, satisfiable rider component cannot supply the only local gap.
    seen = set()
    pending = [gap[0][0]]
    while pending:
        u = pending.pop()
        if u not in seen:
            seen.add(u)
            pending.extend(support[u] - seen)
    touched = {v for edge in target_edges if edge.intersection(i.values()) for v in edge}
    return gap if seen == a.keys() and touched == b.keys() else ()


def _projection(source, target, env_source, env_target, mapping):
    """Return None for invalid, () for non-strict, or a core-local witness."""
    return RepackingBridge(source, target, env_source, env_target, mapping).witness


def verify_projection_map(source, target, env_source, env_target, mapping) -> bool:
    """Strict structural admission. Baseline quarantine is a separate test."""
    return bool(_projection(source, target, env_source, env_target, mapping))


def _isomorphic(q, env, r, other, *, containment=False, compatible=None):
    """Exact renaming, optionally allowing stronger obligations in r."""
    a, b = q.active_domains, r.active_domains
    left, right = set(_validate(q, env)), set(_validate(r, other))
    if len(a) > len(b) or (not containment and (
            sorted(map(len, a.values())) != sorted(map(len, b.values())) or len(left) != len(right))):
        return False

    def extend(remaining, available, cells):
        if not remaining:
            return True
        u, *rest = remaining
        for v in available:
            if len(a[u]) < len(b[v]) or (not containment and len(a[u]) != len(b[v])):
                continue
            for ordering in permutations(a[u], len(b[v])):
                delta = {(u, c): (v, d) for c, d in zip(ordering, b[v])}
                if compatible is not None and not delta.items() <= compatible:
                    continue
                # With equal edge counts, preserving bans in one direction
                # under a bijection gives equality automatically.
                if all(_edge(x, y) not in left or _edge(px, py) in right
                       for x, px in delta.items() for y, py in cells.items()):
                    if extend(rest, tuple(t for t in available if t != v), cells | delta):
                        return True
        return False

    return extend(q.active_stations, r.active_stations, {})


def _baseline(source, target, env_source, env_target):
    a, b = source.active_domains, target.active_domains
    left = set(_validate(source, env_source))
    right = set(_validate(target, env_target))
    if a == b and left == right:
        return "IDENTICAL_QUERY"
    if _isomorphic(source, env_source, target, env_target):
        return "RENAMED_DUPLICATE"
    if a.keys() <= b.keys() and all(a[s] == b[s] for s in a) and left <= right:
        return "SYNTACTIC_INCLUSION"
    if a.keys() <= b.keys() and all(set(b[s]) <= set(a[s]) for s in a):
        if all(c not in b[u] or d not in b[v] or ((u, c), (v, d)) in right
               for (u, c), (v, d) in left):
            return "ELEMENTARY_CONTAINMENT"
    return None


def _restricted_baseline(source, target, env_source, env_target):
    """Restricted ledger. Inclusion and narrowing must preserve station IDs."""
    # A target can split a twin class by strengthening just one copy.
    direct = _baseline(source, target, env_source, env_target)
    if direct:
        return direct
    # Only exact twins may be collapsed when testing arbitrary renamings.
    simple, _ = _collapse_channels(source, env_source)
    other, _ = _collapse_channels(target, env_target)
    kind = _baseline(simple, other, env_source, env_target)
    if kind:
        return kind
    if not source.active_domains.keys() <= target.active_domains.keys():
        return None
    q, left = _reduce_dominated(source, env_source, all_representatives=True)
    r, right = _reduce_dominated(target, env_target, all_representatives=True)
    # Containment must preserve station IDs. A shared original channel ID
    # may have different representatives at the two endpoints.
    shared = {((s, x), (s, y)) for s, c in left.keys() & right.keys()
              for x, y in product(left[s, c], right[s, c])}
    if not _isomorphic(q, env_source, r, env_target, containment=True, compatible=shared):
        return None
    if all(len(cs) == len(r.active_domains[s]) for s, cs in q.active_domains.items()):
        return "SYNTACTIC_INCLUSION"
    return "ELEMENTARY_CONTAINMENT"


def _endpoint_forms(q, env):
    """Distinct forms of one endpoint, each derived from its original graph."""
    forms = [q]
    for normalize in (_collapse_channels, _reduce_dominated):
        form, _ = normalize(q, env)
        if form not in forms:
            forms.append(form)
    return tuple(forms)


def _renamed_containment(source, target, env_source, env_target):
    """Compose arbitrary renaming with narrowing and added bans, without a proposed map."""
    for left, right in product(_endpoint_forms(source, env_source), _endpoint_forms(target, env_target)):
        if _isomorphic(left, env_source, right, env_target, containment=True):
            return "RENAMED_CONTAINMENT"
    return None


def _core_baseline(core, target, env_source, env_target, compare):
    """Check competing explanations independently of the proposed injection."""
    direct = compare(core, target, env_source, env_target)
    if direct:
        return direct
    if len(core.active_stations) >= len(target.active_stations):
        return None
    for stations in combinations(target.active_stations, len(core.active_stations)):
        subset = _restrict(target, stations, env_target)
        kind = compare(core, subset, env_source, env_target)
        if kind:
            return kind
    return None


def _channel_baseline(source, target, env_source, env_target, *, prepare_support=None):
    """Exhaust restricted comparisons across supports before composing renamings."""
    baseline = _restricted_baseline(source, target, env_source, env_target)
    if baseline == "IDENTICAL_QUERY":
        return baseline
    core = prepare_support() if prepare_support else source
    has_subsets = len(core.active_stations) < len(target.active_stations)
    if core != source or (has_subsets and not baseline):
        baseline = _core_baseline(core, target, env_source, env_target, _restricted_baseline) or baseline
    if baseline:
        return baseline
    if core == source:
        return _core_baseline(core, target, env_source, env_target, _renamed_containment)
    return (_renamed_containment(source, target, env_source, env_target)
            or _core_baseline(core, target, env_source, env_target, _renamed_containment))


def _claim(req, env):
    # Neither client_id nor request_id alone can distinguish a root from a branch.
    key = digest(("F", req.semantic_digest, env.semantic_digest))
    return ClaimRecord(key, env.semantic_digest, claim_version=digest(("B2-v2.1", key)))


@dataclass(frozen=True)
class RepackingBridge:
    source: RepackingRequest
    target: RepackingRequest
    env_source: RepackingEnvironment
    env_target: RepackingEnvironment
    mapping: RepackingProjectionMap
    _core: RepackingRequest | None = field(default=None, init=False, compare=False,
                                           repr=False, metadata={"wire": False})

    def prepare_support(self, prepay=None):
        """Each paid preparation replays all probes, even after a free preview."""
        def tie_break(core):
            # Break source automorphisms by the image graph. A malformed
            # proposal must still allow independent checks of the source.
            try:
                image, _ = _collapse_channels(self._mapped_core(core), self.env_target)
            except (AttributeError, KeyError, TypeError, ValueError):
                return None

            @lru_cache(maxsize=None)
            def target_code(order):
                mapped = tuple(self.mapping.station_map[s] for s in order)
                return _canonical_graph(image, self.env_target, fixed_order=mapped)[0]

            return target_code

        if prepay is not None or self._core is None:
            core = _station_support(self.source, self.env_source, prepay, tie_break=tie_break)
            object.__setattr__(self, "_core", core)
        return self._core

    def _mapped_core(self, core):
        return _restrict(self.target, (self.mapping.station_map[u] for u in core.active_stations),
                         self.env_target)

    @property
    def witness(self):
        # Check all original obligations first, including any later deleted.
        gap = _local_projection(self.source, self.target, self.env_source, self.env_target, self.mapping)
        if not gap:
            return gap
        try:
            core, representatives = _collapse_channels(self.prepare_support(), self.env_source)
        except ValueError:
            return None
        target = self._mapped_core(core)
        _, twins = _collapse_channels(target, self.env_target)
        stations = {u: self.mapping.station_map[u] for u in core.active_stations}
        # Keep every distinct projected image of a target twin class. Taking
        # only its first image could manufacture a missing source pair.
        channels = {}
        for u, v in stations.items():
            choices = {}
            for x in target.active_domains[v]:
                c = representatives[u, self.mapping.channel_maps[u][x]]
                choices.setdefault((twins[v, x], c), x)
            channels[u] = {x: c for (_, c), x in choices.items()}
        domains = {v: tuple(channels[u]) for u, v in stations.items()}
        target = _with_domains(target, domains, self.env_target)
        reduced = RepackingProjectionMap(stations, channels, self.mapping.policy_translation)
        return _local_projection(core, target, self.env_source, self.env_target, reduced)

    @property
    def kind(self):
        # A bad proposal cannot conceal an independently available cache hit.
        try:
            baseline = _channel_baseline(self.source, self.target, self.env_source, self.env_target,
                                         prepare_support=self.prepare_support)
            if baseline:
                return baseline
            gap = self.witness
            if gap is None:
                return "INVALID"
        except TimeoutError:
            return "UNRESOLVED"
        except ValueError:
            return "INVALID"
        return "STRICT_PROJECTION_TRANSPORT" if gap else "NON_STRICT_PROJECTION"

    @property
    def independent(self):
        if self.source.is_proof_aid or self.target.is_proof_aid:
            return False
        return all(getattr(self.source, field) != getattr(self.target, field)
                   for field in ("request_id", "client_id", "trajectory_id", "profile_id"))

    @property
    def primary_credit(self):
        return self.independent and self.kind == "STRICT_PROJECTION_TRANSPORT"

    @property
    def claims(self):
        return _claim(self.source, self.env_source), _claim(self.target, self.env_target)

    @property
    def bridge_id(self):
        return digest((self.claims, self.mapping.semantic_digest))

    def initial_state(self):
        contexts = tuple(dict.fromkeys(ContextRecord(c.context_id, c.context_id) for c in self.claims))
        return CoreState(self.claims, contexts)


def classify_repacking_bridge(source, target, env_source, env_target, mapping) -> RepackingBridge:
    """The returned .kind and .primary_credit are computed from the endpoints."""
    return RepackingBridge(source, target, env_source, env_target, mapping)


def tagged_projection(source, env, name, *, variant="west") -> RepackingBridge:
    """Two incomparable synthetic lifts of the same two-color triangle.

    Each channel encodes a color and a binary tag. Both lifts omit the same
    ordered color pair. Different constraints on tags distinguish them even
    after station and channel renaming. Construction makes no solver calls.
    """
    if variant not in ("west", "north") or source.active_stations != (1, 2, 3):
        raise ValueError("expected a synthetic three-station tag variant")
    stations = source.active_stations
    channels = (7, 8, 9, 10)
    color = {x: 1 + (x - 7) % 2 for x in channels}
    tag = {x: (x - 7) // 2 for x in channels}

    def banned(edge, x, y):
        pair = color[x], color[y]
        if color[x] == color[y] or (edge == (1, 3) and pair == (1, 2)):
            return True
        unrestricted = (edge == (1, 3) if variant == "west"
                        else edge == (1, 2) and pair == (2, 1))
        return not unrestricted and tag[x] != tag[y]

    domains = dict.fromkeys(stations, channels)
    edges = tuple(((u, x), (v, y)) for u, v in combinations(stations, 2)
                  for x, y in product(channels, repeat=2) if banned((u, v), x, y))
    target = RepackingRequest(name, name, "synthetic", name, name, stations, domains, (), env.policy_id)
    other = RepackingEnvironment(stations, domains, edges, env.policy_id)
    mapping = RepackingProjectionMap({s: s for s in stations}, dict.fromkeys(stations, color))
    return classify_repacking_bridge(source, target, env, other, mapping)


def _claim_dependency(claim):
    return ("claim:" + claim.claim_id, claim.claim_version)


def repacking_source_refutation(req, env, encoded, lrat_actions, context_digest, *,
                                bridge=None) -> VerifierReceipt | None:
    if (context_digest != env.semantic_digest or type(encoded) is not EncodedRepackingCNF
            or encoded.request != req or encoded.environment != env):
        return None
    result = verify_cnf_unsat_lean435(encoded, lrat_actions, bridge=bridge)
    if not result["verified"]:
        return None
    claim = _claim(req, env)
    receipt_id = digest((claim, result["cnf_sha256"], result["proof_sha256"], result["denial_sha256"]))
    return VerifierReceipt(receipt_id, claim.claim_id, context_digest, S.T_MINUS_C0,
                           verified=True, dependencies=(_claim_dependency(claim),))


def repacking_target_exclusion(bridge, state, witness_id, encoded_src, lrat_actions) -> VerifierReceipt | None:
    """Rebind and recheck a live source denial. A result covers one residual only."""
    if not bridge.independent:
        return None
    source, target = bridge.claims
    if any(c not in state.claims or ContextRecord(c.context_id, c.context_id) not in state.contexts
           for c in (source, target)):
        return None
    evidence = next((e for e in state.evidence if e.evidence_id == witness_id), None)
    if not evidence or evidence.claim_id != source.claim_id or evidence.status != S.T_MINUS_C0:
        return None
    dependencies = ((witness_id, evidence.version), _claim_dependency(source), _claim_dependency(target))
    if not _live(state, dependencies):
        return None
    replay = repacking_source_refutation(bridge.source, bridge.env_source, encoded_src,
                                         lrat_actions, source.context_id, bridge=bridge)
    if not replay or evidence.receipt != replay:
        return None
    return VerifierReceipt(bridge.bridge_id, target.claim_id, target.context_id, S.T_MINUS_C0,
                           verified=True, dependencies=dependencies, witness_id=witness_id,
                           translation_checked=True, neg_rechecked=True, entailment_checked=True,
                           direction="TARGET_IMPLIES_SOURCE")


def _online_attempt(bridge):
    pair = PairedExecution(bridge.initial_state())
    source, target = bridge.claims
    encoded = encode_repacking_to_cnf(bridge.source, bridge.env_source)
    proof = generate_synthetic_lrat_proof(encoded)
    refutation = repacking_source_refutation(bridge.source, bridge.env_source, encoded,
                                             proof, source.context_id)
    initial = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", source.claim_id),
                          ObservationRecord(receipt=refutation), "source")
    if initial.verdict == S.T_MINUS_C0:
        receipt = repacking_target_exclusion(bridge, pair.state, initial.evidence_id, encoded, proof)
        action = ActionTuple("REUSE_WITNESS", target.claim_id, initial.evidence_id, bridge.bridge_id)
        pair.commit(action, ObservationRecord(receipt=receipt), "transport")
    return pair.state.audit


def _seal(events):
    prefix = b"".join((canonical_json(e) + "\n").encode() for e in events)
    seal = dict(event="phase2_trace_sealed", prefix_sha256=sha256(prefix).hexdigest())
    data = prefix + (canonical_json(seal) + "\n").encode()
    with NamedTemporaryFile(dir="/tmp", prefix="b21-synthetic-", suffix=".jsonl", delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    path = Path(f.name)
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    if path.read_bytes() != data:
        raise OSError("sealed trace mismatch")
    return path, data


_UNCOMPUTED = object()


def run_synthetic_repacking_session(schedule, *, offline_auditor):
    """One paired episode per attempted bridge. Auditing starts only after fsync.

    The caller owns the returned temporary trace file. Only deterministic
    semantic data enter the seal, never timing, temporary paths or scores.
    """
    # A bridge ID commits both versioned claims, their contexts and the
    # positive map. A generator must finish before any support lookup.
    plan = tuple(schedule)
    keys = tuple(bridge.bridge_id for bridge in plan)
    events = [dict(event="schedule_bound", schedule=keys)]
    settled, successful, proven = set(), set(), set()
    gaps = [_UNCOMPUTED] * len(plan)
    for index, bridge in enumerate(plan):
        key = keys[index]
        source, target = bridge.claims
        if not bridge.independent or target.claim_id in settled or target.claim_id in proven:
            events.append(dict(event="skipped", index=index, bridge=key))
            continue
        gaps[index] = bridge.witness
        if not gaps[index]:
            events.append(dict(event="skipped", index=index, bridge=key))
            continue
        audit = _online_attempt(bridge)
        events.append(dict(event="paired_attempt", index=index, bridge=key, audit=audit))
        if audit[0].verdict == S.T_MINUS_C0:
            proven.add(source.claim_id)
        if len(audit) == 2 and audit[1].verdict == S.T_MINUS_C0:
            settled.add(target.claim_id)
            successful.add(index)
            events.append(dict(event="knowledge_settled", target=target.claim_id, index=index))
    path, data = _seal(events)

    baseline, pairs, credited = [], set(), {}
    valid = strict = 0
    for index, bridge in enumerate(plan):
        key = keys[index]
        gap = bridge.witness if gaps[index] is _UNCOMPUTED else gaps[index]
        kind = bridge.kind
        if gap is not None:
            valid += 1
            if bridge.independent:
                pairs.add(tuple(sorted((bridge.source.client_id, bridge.target.client_id))))
        if kind == "INVALID":
            continue
        if kind != "STRICT_PROJECTION_TRANSPORT":
            baseline.append(dict(index=index, bridge=key, kind=kind, valid_map=gap is not None,
                                 primary_credit=False))
            continue
        strict += 1
        if index not in successful or not gap or offline_auditor(bridge) is not True:
            continue
        core = _collapse_channels(bridge.prepare_support(), bridge.env_source)[0]
        try:
            target = obstruction_support(bridge._mapped_core(core), bridge.env_target)
        except ValueError:
            continue
        signature = (_canonical_graph(core, bridge.env_source)[0],
                     _canonical_graph(target, bridge.env_target)[0])
        credited.setdefault(signature, key)
    return dict(trace_path=path, sealed_trace=data, competing_baseline_ledger=tuple(baseline),
                credited=tuple(credited.values()),
                counters=dict(raw_expansions=len(plan), valid_maps=valid,
                              unique_independent_client_pairs=len(pairs), strict_bridges=strict,
                              proven_source_denials=len(proven), novel_target_exclusions=len(settled),
                              credited_certificates=len(credited)))
