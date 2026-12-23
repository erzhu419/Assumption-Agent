"""Turn 13 section 3.A. One serial, synthetic engineering qualification.

The matrix is fixed independently of solver results. No cell is an admission,
a discovery opportunity, or evidence about an untested input distribution.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import resource
import stat
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import chain, combinations, permutations, product
from pathlib import Path

from . import arena_b_v21_repacking as rep
from .arena_b_v21_repacking import (
    RepackingEnvironment, RepackingRequest, encode_repacking_to_cnf,
    generate_synthetic_lrat_proof, verify_repacking_assignment,
)

_CHANNELS = tuple(range(14, 37))
_SPACED = tuple(range(14, 36, 3))
_NATIVE = tuple((a, b) for a in _CHANNELS for b in _CHANNELS if abs(a - b) <= 2)
_POLICY = "synthetic-uhf-offsets-v1"
_TRIO = rep.EXPECTED_CHECK_SOUND_AXIOMS
_CHECKER = rep._LRAT + ".check_sound"
_KERNEL_CAP = 30.0
_ROOT_CAP = 60.0
_SEARCH_CAP = 10_000
_ADDRESS_LIMIT = 8 * 1024**3
_CLOCK = "UTC start plus monotonic elapsed time"


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class StressCell:
    name: str
    n: int
    C: int
    kind: str = "sat"
    support_size: int = 0

    def __post_init__(self):
        if not 14 <= self.n <= 70 or not 0 < self.C <= 254*self.n + 109*math.comb(self.n, 2):
            raise ValueError("infeasible scale")
        if self.support_size not in {"sat": (0,), "full_clique": (9,),
                                     "restricted": (4, 6, 8, 9, 12)}[self.kind]:
            raise ValueError("invalid support design")


# The 70-station upper bound combines extremes synthetically. All counts are
# clauses (one ALO per station, pairwise AMOs, and one clause per native ban).
FROZEN_STRESS_MATRIX = (
    StressCell("sat14", 14, 8500),
    StressCell("path4", 14, 8500, "restricted", 4),
    StressCell("sat14_low", 14, 8347),
    StressCell("sat24", 24, 20000),
    StressCell("sat32", 32, 24700),
    StressCell("sat47", 47, 35300),
    StressCell("sat61", 61, 48085),
    StressCell("sat70", 70, 60601),
    StressCell("clique14_low", 14, 8347, "full_clique", 9),
    StressCell("clique14", 14, 8500, "full_clique", 9),
    StressCell("clique32", 32, 24700, "full_clique", 9),
    StressCell("clique61", 61, 48085, "full_clique", 9),
    StressCell("clique70", 70, 60601, "full_clique", 9),
    StressCell("path6", 24, 20000, "restricted", 6),
    StressCell("path8", 32, 24700, "restricted", 8),
    StressCell("path9", 47, 35300, "restricted", 9),
    StressCell("path12", 61, 48085, "restricted", 12),
    StressCell("path12_high", 70, 60601, "restricted", 12),
)


@dataclass(frozen=True)
class SyntheticCase:
    root: RepackingRequest
    env: RepackingEnvironment
    support: RepackingRequest | None
    assignment: dict[int, int] | None

    @property
    def planted_synthetic(self):
        return self.support is not None

    opportunity_credit = novelty_credit = 0


def _plant(cell, ids, domains):
    if cell.kind == "full_clique":
        # Nine distinct values separated by >= 3 need span >= 24, but the
        # available span is 22. Every deletion admits the eight spaced values.
        return [((u, c), (v, d)) for u, v in combinations(ids, 2) for c, d in _NATIVE]
    if len(ids) == 4:
        # A forces B=24, which forces C=30, exhausting D. Extra alternatives
        # killed by A keep the 14-station root large enough for 8,500 clauses.
        a, b, c, d = ids
        domains.update({a: (18,), b: (16, 17, 18, 19, 20, 24),
                        c: (17, 22, 23, 25, 26, 30), d: (16, 19, 20, 28, 29, 31, 32)})
        return [((u, x), (v, y)) for u, x, v in ((a, 18, b), (a, 18, c), (a, 18, d),
                                                (b, 24, c), (c, 30, d))
                for y in domains[v] if abs(x - y) <= 2]
    if ids:
        # The left endpoint forces 14 all the way to the right endpoint 15.
        # Reverse bans distinguish interiors and preserve each deletion's
        # witness (14 to its left, 15 to its right).
        domains.update(dict.fromkeys(ids, (14, 15)))
        domains[ids[0]], domains[ids[-1]] = (14,), (15,)
        return ([((u, 14), (v, 15)) for u, v in zip(ids, ids[1:])] +
                [((u, 15), (v, 14)) for u, v in combinations(ids[1:-1], 2)])
    return []


def build_stress_case(cell: StressCell) -> SyntheticCase:
    """Construct deterministic, dispersed supports and balanced pair loads."""
    stations = tuple(range(1, cell.n + 1))
    domains = dict.fromkeys(stations, _CHANNELS)
    order = sorted(stations, key=lambda s: sha256(f"{cell.n}/{s}".encode()).digest())
    ids = tuple(order[:cell.support_size])
    core = set(ids)
    edges = _plant(cell, ids, domains)
    target = cell.C - sum(1 + math.comb(len(cs), 2) for cs in domains.values())
    assignment = {s: _SPACED[i % 8] for i, s in enumerate(stations)} if not ids else None
    # Each pair rotates through the native offsets once. No filler edge is
    # internal to a planted support or conflicts with the supplied SAT witness.
    pairs = [(u, v) for u, v in combinations(stations, 2) if not {u, v} <= core]
    for i in range(len(_NATIVE)):
        for u, v in pairs:
            if len(edges) >= target:
                break
            c, d = _NATIVE[(31*i + 17*u + 41*v) % len(_NATIVE)]
            if c in domains[u] and d in domains[v] and (
                    assignment is None or (c, d) != (assignment[u], assignment[v])):
                edges.append(((u, c), (v, d)))
        if len(edges) >= target:
            break
    env = RepackingEnvironment(stations, domains, tuple(edges), _POLICY)
    if len(env.interference) != target:
        raise ValueError("unrealized clause target")
    root = RepackingRequest(f"invented-{cell.n}-{cell.C}", "synthetic", "stress",
                            "single", "uhf", stations, domains, (), _POLICY)
    if assignment is not None and not verify_repacking_assignment(root, env, assignment):
        raise ValueError("invalid synthetic witness")
    return SyntheticCase(root, env, rep._restrict(root, ids) if ids else None, assignment)


def _dimensions(encoded):
    histogram = Counter(len(cs) for _, cs in encoded.domains)
    m = len({(u, v) for (u, _), (v, _) in encoded.interference})
    return dict(n=len(encoded.domains), V=len(encoded.variables), m=m,
                b=len(encoded.interference), C=len(encoded.clauses),
                domain_histogram={str(k): v for k, v in sorted(histogram.items())})


class CanonicalizationBudgetExceeded(RuntimeError):
    """The exact minimizing code could not be established within the bounds."""


def guarded_canonical_graph(q, env, *, max_permutation_pool=4096, max_nodes=4096, max_depth=128):
    """Match the default v2.1 canonicalizer, including its final label tie break."""
    return _canonical(q, env, max_permutation_pool, max_nodes, max_depth, None)


def _canonical(q, env, pool_limit, node_limit, depth_limit, pay):
    neighbors = rep._channel_neighbors(q, env)
    visited = 0

    def extend(order, cells):
        nonlocal visited
        if visited >= node_limit or len(order) > depth_limit:
            raise CanonicalizationBudgetExceeded
        if pay:
            pay("canonical_node")
        visited += 1
        if len(order) == len(q.active_stations):
            return (), order
        candidates = defaultdict(list)
        for s in q.active_stations:
            if s in order:
                continue
            rows = defaultdict(list)
            for c in q.active_domains[s]:
                adjacent = neighbors[s, c]
                row = len(adjacent), tuple(cell in adjacent for cell in cells)
                rows[row].append((s, c))
            profile = tuple(sorted(row for row, choices in rows.items() for _ in choices))
            code = False, not any(degree for degree, _ in profile), len(profile), profile
            candidates[code].append((s, rows))
        first = min(candidates)
        # Equal profiles have identical row multiplicities. Check the entire
        # fanout before itertools.product can cache even its first pool.
        rows = candidates[first][0][1]
        pool = math.prod(math.factorial(len(rows[r])) for r in rows)
        branches = len(candidates[first]) * pool
        if branches > pool_limit or visited + branches > node_limit or len(order) >= depth_limit:
            raise CanonicalizationBudgetExceeded
        suffix, labels = min(
            extend((*order, s), cells + tuple(chain.from_iterable(blocks)))
            for s, rows in candidates[first]
            for blocks in product(*(permutations(rows[row]) for row in sorted(rows))))
        return (first, *suffix), labels

    return extend((), ())


def classify_blind_support(sub, env, known_classes, *, max_canon_pool=4096,
                           max_nodes=4096, max_depth=128, pay):
    """Prepay one indexed lookup after the guarded canonical search finishes."""
    if (type(known_classes) not in (set, frozenset)
            or len(known_classes) > len(FROZEN_STRESS_MATRIX)
            or not all(_hash(value) for value in known_classes)):
        raise ValueError("invalid obstruction class index")
    code, _ = _canonical(sub, env, min(4096, max_canon_pool), min(4096, max_nodes),
                         min(128, max_depth), pay)
    canon_digest = rep.digest(code)
    pay("classification")
    decision = ("KNOWN_OBSTRUCTION_CLASS" if canon_digest in known_classes
                else "NOVEL_OBSTRUCTION_CLASS")
    return dict(canonical_sha256=canon_digest, classification_compared_classes=len(known_classes),
                classification_decision=decision)


def _masks(edges):
    """Bit 23*(a-14)+(b-14) denotes exactly ((u,a),(v,b)), with u < v."""
    masks = defaultdict(int)
    for (u, a), (v, b) in edges:
        masks[u, v] |= 1 << (23*(a-14) + b-14)
    rows = [(u, v, bits) for (u, v), bits in sorted(masks.items())]
    return [rows[i:i+48] for i in range(0, len(rows), 48)]


def _mask_table(name, edges):
    blocks = _masks(edges)
    decls = [f"def block{i} : List PairMask := {rows}" for i, rows in enumerate(blocks)]
    refs = ", ".join(f"block{i}" for i in range(len(blocks)))
    return "\n".join([*decls, f"def {name} : List (List PairMask) := [{refs}]"])


def _valid_root(root, env, encoded):
    return (type(root) is RepackingRequest and type(env) is RepackingEnvironment
            and not root.is_proof_aid and not root.branch_path
            and 0 < len(root.active_stations) <= 70
            and all(14 <= c <= 36 for cs in root.active_domains.values() for c in cs)
            and type(encoded) is rep.EncodedRepackingCNF and encoded.request == root
            and encoded.environment == env and rep._authentic(encoded)
            and all(abs(a-b) <= 2 for (_, a), (_, b) in encoded.interference))


def _rejection(reason):
    return dict(verified=False, reason=reason, axioms=[], theorem_axioms={},
                wall_seconds=0.0, source_bytes=0, peak_rss_mb=0.0)


def _kernel_worker(pipe, source, names, allowed, timeout):
    with pipe:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = _ADDRESS_LIMIT if soft < 0 else min(soft, _ADDRESS_LIMIT)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
        pipe.send(rep._kernel(source, names, allowed=allowed, timeout=timeout))


def _lean_high_water(pid):
    """Sample Lean itself, since bubblewrap may exit without reaping its descendants."""
    try:
        for _ in range(5):
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
            if not children:
                break
            pid = int(children[0])
            status = Path(f"/proc/{pid}/status").read_text()
            if status.startswith("Name:\tlean\n"):
                for line in status.splitlines():
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) * 1024 / 1_000_000
    except (OSError, IndexError):
        pass  # A process can exit between the two procfs reads.
    return 0.0


def _source_commitment(source, names):
    """Match the exact UTF-8 input to the pinned kernel, including diagnostic order."""
    footer = "".join(f"#print axioms {name}\n" for name in names)
    payload = (source.rstrip() + "\n" + footer).encode()
    return dict(source_bytes=len(payload), source_sha256=sha256(payload).hexdigest())


def _exact_axioms(report, names, empty):
    """Only the six UNSAT declarations depend on the complete checker trio."""
    trio = sorted(_TRIO)
    return (report["axioms"] == (trio if _CHECKER in names else [])
            and report.get("theorem_axioms") == {k: [] if k in empty else trio for k in names})


def _replay_kernel(source, names, empty, timeout):
    """Bound the serial worker too, including import checks on a cold start."""
    timeout = min(_KERNEL_CAP, timeout)
    if timeout <= 0:
        return _rejection("TIMEOUT")
    start = time.monotonic()
    ctx = multiprocessing.get_context("fork")
    allowed = _TRIO if _CHECKER in names else frozenset()
    rx, tx = ctx.Pipe(duplex=False)
    peak = 0.0
    child = ctx.Process(target=_kernel_worker, args=(tx, source, names, allowed, timeout))
    with rx, tx, closing(child) as worker:
        worker.start()
        tx.close()
        try:
            report = _rejection("TIMEOUT")
            while (remaining := start + timeout - time.monotonic()) > 0:
                if rx.poll(min(remaining, 0.005)):
                    received = rx.recv()
                    if time.monotonic() <= start + timeout:
                        report = received
                    break
                peak = max(peak, _lean_high_water(worker.pid))
        except EOFError:
            report = _rejection("INFRA")
        finally:
            worker.join(0 if report["reason"] == "TIMEOUT" else 0.1)
            if worker.is_alive():
                worker.kill()
                worker.join()
    report["peak_rss_mb"] = peak
    if report["verified"] and not _exact_axioms(report, names, empty):
        report.update(verified=False, reason="AXIOMS")
    if report["wall_seconds"] > timeout or report["reason"] == "TIMEOUT":
        report.update(verified=False, reason="TIMEOUT", wall_seconds=time.monotonic() - start)
        report.update(_source_commitment(source, names))
    return report


_PAIR_SOURCE = """
abbrev PairMask := Nat × Nat × Nat
def clearPair (y : Nat → Nat) (e : PairMask) : Bool :=
  Nat.beq (Nat.mod (Nat.shiftRight e.2.2 ((y e.1 - 14) * 23 + (y e.2.1 - 14))) 2) 0
"""
_SAT_NAMES = ("PairMask", "clearPair", "rootDomains", "rootBans", "answer", "root_sat", "repacking_sat")


def _sat_names(block_count):
    return _SAT_NAMES + tuple(f"block{i}" for i in range(block_count))


def _sat_source(encoded, assignment):
    domains = [(s, list(cs)) for s, cs in encoded.domains]
    rows = "".join(f"  | {s} => {assignment[s]}\n" for s, _ in domains)
    return """prelude
import Init
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000
""" + _PAIR_SOURCE + f"""
def rootDomains : List (Nat × List Nat) := {domains}
{_mask_table("rootBans", encoded.interference)}
def answer : Nat → Nat
{rows}  | _ => 0
def root_sat (y : Nat → Nat) : Prop :=
  rootDomains.all (fun r => r.2.any (Nat.beq (y r.1))) = true ∧
  rootBans.all (fun block => block.all (clearPair y)) = true
theorem repacking_sat : ∃ y : Nat → Nat, root_sat y := ⟨answer, rfl, rfl⟩
"""


def verify_root_sat_lean435(req, env, encoded, assignment, timeout=30.0):
    """Require both the frozen direct check and one complete kernel witness."""
    deadline = time.monotonic() + timeout
    if not isinstance(assignment, Mapping):
        return _rejection("INVALID_ASSIGNMENT")
    assignment = dict(assignment)
    if not _valid_root(req, env, encoded) or not verify_repacking_assignment(req, env, assignment):
        return _rejection("INVALID_ASSIGNMENT")
    source = _sat_source(encoded, assignment)
    names = _sat_names(source.count("def block"))
    report = _replay_kernel(source, names, names, deadline - time.monotonic())
    return dict(report, cnf_sha256=encoded.semantic_digest)


def _restriction_source(root_encoded, sub_encoded):
    # Split the *root* table independently. Store the small head literally and
    # all remaining pairs in the same native masks as full-root SAT. The
    # kernel checks the cut, including absence of any induced pair in the tail.
    ids = sub_encoded.request.active_stations
    chosen = set(ids)
    head, tail, internal, external = [], [], [], []
    for s, cs in root_encoded.domains:
        (head if s in chosen else tail).append([(s, c) for c in cs])
    for a, b in root_encoded.interference:
        (internal if a[0] in chosen and b[0] in chosen else external).append((a, b))
    parent = root_encoded.request
    lifted = replace(sub_encoded.request, active_stations=parent.active_stations,
                     active_domains=parent.active_domains, is_proof_aid=False)
    # The parent CNF digest includes its context, policy, environment and
    # variable bijection. Reconstruct the expected context from the proof aid.
    binding = root_encoded.semantic_digest
    expected = rep.digest((lifted.semantic_digest, sub_encoded.environment.semantic_digest,
                           root_encoded.bijection_sha256, root_encoded.clauses))
    return _PAIR_SOURCE + f"""
abbrev Slice := Nat × List (List Cell) × List (Cell × Cell)
def rootHead : Slice := ({int(binding, 16)}, {head}, {internal})
def otherDomains : List (List Cell) := {tail}
{_mask_table("otherBans", external)}
def supportIds : List Nat := {list(ids)}
def onSupport (s : Nat) := supportIds.any (Nat.beq s)
def cutOK : Bool :=
  rootHead.2.1.map (fun d => (d.headD (0,0)).1) == supportIds &&
  rootHead.2.1.all (fun d => d.all (fun a => onSupport a.1)) &&
  rootHead.2.2.all (fun e => onSupport e.1.1 && onSupport e.2.1) &&
  otherDomains.all (fun d => d.all (fun a => !(onSupport a.1))) &&
  otherBans.all (fun block => block.all (fun e => !(onSupport e.1 && onSupport e.2.1)))
def projected : Slice := ({int(expected, 16)}, domains, bans)
theorem projection_exact : (rootHead, cutOK) = (projected, true) := rfl
def holdsOn (t : Slice) (y : Nat → Nat) : Prop :=
  (∀ d ∈ t.2.1, ∃ a ∈ d, y a.1 = a.2) ∧
  (∀ e ∈ t.2.2, y e.1.1 = e.1.2 → y e.2.1 ≠ e.2.2)
def root_sat (y : Nat → Nat) : Prop :=
  holdsOn rootHead y ∧
  (∀ d ∈ otherDomains, ∃ a ∈ d, y a.1 = a.2) ∧
  otherBans.all (fun block => block.all (clearPair y)) = true
def support_sat (y : Nat → Nat) := holdsOn projected y
theorem support_unsat : ∀ y, ¬ support_sat y :=
  fun y h => repacking_unsat ⟨y, h⟩
theorem root_restricts_to_support : ∀ y : Nat → Nat, root_sat y → support_sat y :=
  fun y h => Eq.mp (congrArg (fun t => holdsOn t.1 y) projection_exact) h.1
theorem root_unsat : ∀ y : Nat → Nat, ¬ root_sat y :=
  fun y h => support_unsat y (root_restricts_to_support y h)
"""


_EMPTY_NAMES = ("projection_exact", "root_restricts_to_support")
_UNSAT_NAMES = (_CHECKER, "cnf_unsat", "semantic_to_cnf", "repacking_unsat",
                "support_unsat", *_EMPTY_NAMES, "root_unsat")


def _unsat_source(root_encoded, sub_encoded, proof):
    source, size = rep._lean_refutation(sub_encoded, proof)
    source += rep._semantic_bridge(sub_encoded)
    source += _restriction_source(root_encoded, sub_encoded)
    return source, size


def verify_root_unsat_via_restriction_lean435(root, sub, env, root_encoded, sub_encoded, proof,
                                             timeout=30.0):
    """Extend exactly the frozen denial source within the same isolated file."""
    deadline = time.monotonic() + timeout
    if (not _valid_root(root, env, root_encoded) or type(sub) is not RepackingRequest
            or not sub.active_stations or not set(sub.active_stations) < set(root.active_stations)
            or sub != rep._restrict(root, sub.active_stations)
            or type(sub_encoded) is not rep.EncodedRepackingCNF or sub_encoded.request != sub
            or sub_encoded.environment != env or not rep._authentic(sub_encoded)
            or not rep._well_formed(proof, sub_encoded)):
        return _rejection("INVALID_CERTIFICATE")
    source, size = _unsat_source(root_encoded, sub_encoded, proof)
    report = _replay_kernel(source, _UNSAT_NAMES, _EMPTY_NAMES, deadline - time.monotonic())
    return dict(report, cnf_sha256=root_encoded.semantic_digest, steps=len(proof),
                proof_bytes=size, proof_sha256=rep.digest(proof))


class _Exhausted(RuntimeError):
    pass


@dataclass
class _Budget:
    cap: int
    deadline: float
    spent: int = 0
    counts: Counter = field(default_factory=Counter)

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError
        return seconds

    def pay(self, operation, count=1):
        self.remaining()
        if self.spent + count > self.cap:
            raise _Exhausted
        self.spent += count
        self.counts[operation] += count


def _paid_proof(encoded, budget):
    """Meter the exact frozen DPLL trail, then prepay the frozen emitter.

    The v2.1 hook runs once before an entire propagation sweep. Trace its
    deterministic first-unit order so even individual units are charged
    *before* use. A stopped trace can report completed conflicts, but cannot
    supply a partial proof. The second pass pays again for the measured work.
    """
    clauses = list(encoded.clauses)
    prefix, sweeps, actions = (), [], []
    while True:
        budget.pay("dpll_sweep")
        trail, hints = set(prefix), []
        while True:
            pivot = 0
            for index, clause in enumerate(clauses, 1):
                if trail.intersection(clause):
                    continue
                free = [lit for lit in clause if -lit not in trail]
                if len(free) < 2:
                    budget.pay("unit" if free else "conflict")
                    hints.append(index)
                    if not free:
                        pivot = None
                    else:
                        trail.add(free[0])
                    break
                pivot = pivot or abs(free[0])
            else:
                break
            if pivot is None:
                break
        sweeps.append((len(hints), bool(pivot)))
        if pivot is None:
            budget.pay("learn")
            learned = tuple(-lit for lit in prefix)
            clauses.append(learned)
            actions.append(rep.LRATAction(len(clauses), learned, tuple(hints)))
            if not prefix:
                break
            prefix = prefix[:-1]
        elif pivot:
            budget.pay("decision")
            prefix = (*prefix, pivot)
        else:
            return ()

    planned = iter(sweeps)

    def prepay(_kind, *, detail):
        hint_count, decision = next(planned)
        budget.pay("emit_sweep")
        budget.pay("emit_hints", hint_count)
        budget.pay("emit_decision" if decision else "emit_learn")

    budget.pay("lrat")
    proof = generate_synthetic_lrat_proof(encoded, prepay=prepay)
    if proof != tuple(actions) or next(planned, None) is not None:
        raise ValueError("DPLL trace diverged")
    return proof


def _feasible(stations, domains, neighbors, pay):
    """Complete finite search, cut short only by the enclosing shared budget."""
    pay("probe")
    order = sorted(stations, key=lambda u: (len(domains[u]), u))
    selected = set()

    def visit(i):
        if i == len(order):
            return dict(selected)
        u = order[i]
        for c in domains[u]:
            pay("trial")
            if selected.isdisjoint(neighbors[u, c]):
                selected.add((u, c))
                result = visit(i + 1)
                if result is not None:
                    return result
                selected.remove((u, c))
        return None

    return visit(0)


def _discover(root, env, pay):
    """Use only graph data. Try a small-domain cohort, then dense neighborhoods."""
    pay("graph")
    domains = root.active_domains
    neighbors = rep._channel_neighbors(root, env)
    pay("candidate")
    width = max(map(len, domains.values()))
    cohort = tuple(u for u, cs in domains.items() if len(cs) < width)
    if cohort and _feasible(cohort, domains, neighbors, pay) is None:
        return cohort, None, neighbors
    # A greedy pass is a cheap complete witness if it reaches every station.
    pay("greedy")
    choices = set()
    for u in sorted(domains, key=lambda s: (len(domains[s]), s)):
        for c in domains[u]:
            pay("trial")
            if choices.isdisjoint(neighbors[u, c]):
                choices.add((u, c))
                break
        else:
            break
    if len(choices) == len(domains):
        return (), dict(choices), neighbors
    pay("neighborhoods")
    weights = Counter((u, v) for (u, _), adjacent in neighbors.items() for v, _ in adjacent)
    dense = defaultdict(set)
    for (u, v), count in weights.items():
        if count == sum(abs(c-d) <= 2 for c in domains[u] for d in domains[v]):
            dense[u].add(v)
    seen = set()
    for u in sorted(dense, key=lambda s: -len(dense[s])):
        pay("candidate")
        candidate = tuple(sorted(dense[u] | {u}))
        if candidate in seen or len(candidate) == len(domains):
            continue
        seen.add(candidate)
        if _feasible(candidate, domains, neighbors, pay) is None:
            return candidate, None, neighbors
    witness = _feasible(root.active_stations, domains, neighbors, pay)
    return (() if witness else root.active_stations), witness, neighbors


def _minimize(root, env, candidate, neighbors, pay):
    current = candidate
    for u in candidate:
        pay("minimize")
        part = tuple(v for v in current if v != u)
        if _feasible(part, root.active_domains, neighbors, pay) is None:
            current = part
    for u in current:
        pay("deletion")
        part = tuple(v for v in current if v != u)
        y = _feasible(part, root.active_domains, neighbors, pay)
        pay("witness_check")
        if y is None or not verify_repacking_assignment(rep._restrict(root, part), env, y):
            raise ValueError("uncertified minimality")
    return rep._restrict(root, current)


_PHASES = ("discovery", "minimization", "canon", "emit", "lean")
_OPERATIONS = frozenset("""
storage fallback validation graph candidate probe trial greedy neighborhoods minimize
deletion witness_check classification canonical_node translate dpll_sweep unit
conflict learn decision lrat emit_sweep emit_hints emit_decision emit_learn verification
""".split())
_BLIND_OPERATIONS = frozenset("""
graph candidate probe trial greedy neighborhoods minimize deletion witness_check
classification canonical_node
""".split())


@contextmanager
def _phase(result, name):
    started = time.monotonic()
    try:
        yield
    finally:
        result[name + "_sec"] += time.monotonic() - started


def _run_path(root, env, *, blind, sub=None, assignment=None, search_cap=_SEARCH_CAP,
              kernel_cap=_KERNEL_CAP, root_cap=_ROOT_CAP, max_canon_pool=4096,
              known_obstruction_classes: frozenset[str] = frozenset()):
    start = time.monotonic()
    budget = _Budget(max(0, min(search_cap, _SEARCH_CAP)), start + min(root_cap, _ROOT_CAP))
    pay = budget.pay
    result = dict(outcome="UNKNOWN", reason="INVALID", hard_credit=0, incomplete_comparison=False,
                  support_size=0, deletion_witnesses=0, canonical_sha256=None,
                  classification_decision="UNKNOWN" if blind else "NOT_APPLICABLE_REPLAY",
                  classification_compared_classes=0,
                  lrat_steps=0, lrat_bytes=0, lrat_emit_sec=0.0, lean=None,
                  **{name + "_sec": 0.0 for name in _PHASES})
    try:
        # Reserve the fallback and receipt at entry. Never overdraw for a
        # retry, nor start a new budget when changing phases or supports.
        pay("fallback")
        pay("storage")
        pay("validation")
        if not 0 < len(root.active_stations) <= 70 or root.is_proof_aid or root.branch_path:
            raise ValueError("not an original root")
        if blind:
            with _phase(result, "discovery"):
                candidate, assignment, neighbors = _discover(root, env, pay)
            if candidate:
                with _phase(result, "minimization"):
                    sub = _minimize(root, env, candidate, neighbors, pay)
                    result["deletion_witnesses"] = len(sub.active_stations)
            with _phase(result, "canon"):
                if sub is None:
                    pay("classification")
                    result["classification_decision"] = "NOT_APPLICABLE_SAT"
                else:
                    result["support_size"] = len(sub.active_stations)
                    result.update(classify_blind_support(sub, env, known_obstruction_classes,
                                                         max_canon_pool=max_canon_pool, pay=pay))
        with _phase(result, "emit"):
            pay("translate")
            encoded = encode_repacking_to_cnf(root, env)
            if sub is not None:
                result["support_size"] = len(sub.active_stations)
                pay("translate")
                support = encode_repacking_to_cnf(sub, env)
                with _phase(result, "lrat_emit"):
                    proof = _paid_proof(support, budget)
                    if not proof:
                        raise ValueError("no denial")
                    result.update(lrat_steps=len(proof),
                                  lrat_bytes=len(rep._array(map(rep._lean_action, proof)).encode()))
        with _phase(result, "lean"):
            pay("verification")
            timeout = min(kernel_cap, _KERNEL_CAP, budget.remaining())
            if timeout <= 0:
                raise TimeoutError
            if sub is None:
                report = verify_root_sat_lean435(root, env, encoded, assignment, timeout)
            else:
                report = verify_root_unsat_via_restriction_lean435(
                    root, sub, env, encoded, support, proof, timeout)
            # Diagnostic strings may contain host paths. They stay local.
            report.pop("error", None)
            result.update(lean=report, reason=report["reason"])
        budget.remaining()
        if report["verified"]:
            result.update(outcome="UNSAT" if sub else "SAT", hard_credit=1)
    except CanonicalizationBudgetExceeded:
        result.update(reason="CANONICALIZATION_BUDGET_EXCEEDED", incomplete_comparison=True)
    except _Exhausted:
        result.update(reason="BUDGET_EXHAUSTED")
    except TimeoutError:
        result.update(reason="TIMEOUT")
    except (ValueError, KeyError, TypeError, RecursionError, MemoryError, OSError):
        result.update(reason="INVALID")
    # Trace counts survive a stopped sweep. lrat_steps and lrat_bytes refer
    # exclusively to a completed certificate from the frozen generator.
    result.update(dpll_sweeps=budget.counts["dpll_sweep"], dpll_units=budget.counts["unit"],
                  dpll_learned_clauses=budget.counts["learn"],
                  total_sec=time.monotonic() - start, search_debits_spent=budget.spent,
                  debits=dict(budget.counts))
    if result["total_sec"] >= min(root_cap, _ROOT_CAP):
        result.update(outcome="UNKNOWN", reason="TIMEOUT", hard_credit=0)
    if blind and not result["hard_credit"]:
        result["classification_decision"] = "UNKNOWN"
    result["status"] = "VERIFIED" if result["hard_credit"] else result["reason"]
    return result


def run_blind_end_to_end_cell(root, env, *, search_cap=10_000, kernel_cap=30.0,
                              root_cap=60.0, max_canon_pool=4096,
                              known_obstruction_classes: frozenset[str] = frozenset()):
    """No request metadata or fixture identity is used to pick a candidate."""
    return _run_path(root, env, blind=True, search_cap=search_cap, kernel_cap=kernel_cap,
                     root_cap=root_cap, max_canon_pool=max_canon_pool,
                     known_obstruction_classes=known_obstruction_classes)


_CONTROL_NAMES = (
    "altered_support_domain", "missing_or_fabricated_ban", "stale_root",
    "wrong_policy_or_context", "corrupt_lrat", "invalid_assignment", "satisfying_restriction",
)


def run_negative_controls():
    """Attack the public verification gates with independently mutated inputs."""
    case = build_stress_case(FROZEN_STRESS_MATRIX[1])
    root, sub, env = case.root, case.support, case.env
    parent = encode_repacking_to_cnf(root, env)
    child = encode_repacking_to_cnf(sub, env)
    proof = generate_synthetic_lrat_proof(child)
    if not rep._well_formed(proof, child):
        raise ValueError("missing control certificate")

    def denial(q=sub, enc=child, original=root, actions=proof):
        return verify_root_unsat_via_restriction_lean435(original, q, env, parent, enc, actions)

    s = next(s for s, cs in child.domains if len(cs) > 1)
    narrow = replace(sub, active_domains={**sub.active_domains, s: sub.active_domains[s][1:]})
    missing = replace(env, interference=tuple(e for e in env.interference if e != child.interference[0]))
    fake = next(((u, a), (v, b)) for u, v in combinations(sub.active_stations, 2)
                for a in sub.active_domains[u] for b in sub.active_domains[v]
                if abs(a-b) <= 2 and ((u, a), (v, b)) not in child.interference)
    added = replace(env, interference=(*env.interference, fake))
    stale = replace(root, request_id="stale-root")
    other = replace(sub, client_id="different-context")
    corrupt = replace(proof[-1], hints=proof[-1].hints[:-1])
    sat = build_stress_case(FROZEN_STRESS_MATRIX[0])
    full = encode_repacking_to_cnf(sat.root, sat.env)
    (u, a), (v, b) = full.interference[-1]
    violating = {**sat.assignment, u: a, v: b}

    # Exhibit a genuine satisfying deletion of an UNSAT support. Neither its
    # proof-aid encoding nor its partial witness may certify the original root.
    part = rep._restrict(root, sub.active_stations[1:])
    budget = _Budget(_SEARCH_CAP, time.monotonic() + _ROOT_CAP)
    y = _feasible(part.active_stations, part.active_domains,
                  rep._channel_neighbors(part, env), budget.pay)
    if not verify_repacking_assignment(part, env, y):
        raise ValueError("missing satisfying restriction")
    restricted = encode_repacking_to_cnf(part, env)
    attempts = (
        [denial(narrow, encode_repacking_to_cnf(narrow, env))],
        [denial(enc=encode_repacking_to_cnf(sub, e)) for e in (missing, added)],
        [denial(original=stale)],
        [denial(replace(sub, policy_id="wrong")), denial(other, encode_repacking_to_cnf(other, env))],
        [denial(actions=(*proof[:-1], corrupt))],
        [verify_root_sat_lean435(sat.root, sat.env, full, violating),
         verify_root_sat_lean435(sat.root, sat.env, full, {**sat.assignment, u: 37})],
        [verify_root_sat_lean435(part, env, restricted, y),
         verify_root_sat_lean435(root, env, parent, y)],
    )
    controls = {}
    for name, reports in zip(_CONTROL_NAMES, attempts, strict=True):
        refused = all(not r["verified"] and r["reason"] in
                      ("INVALID_CERTIFICATE", "INVALID_ASSIGNMENT") for r in reports)
        controls[name] = _control(refused)
    return controls


def _control(refused):
    return dict(status="REJECTED" if refused else "CONTROL_FAILED", outcome="UNKNOWN", hard_credit=0)


def _verdicts(rows, controls):
    def expected(row):
        return "SAT" if row["kind"] == "sat" else "UNSAT"

    def passed(path, kinds):
        relevant = [row for row in rows if row["kind"] in kinds]
        return bool(relevant) and all(row[path]["outcome"] == expected(row)
                                      and row[path]["hard_credit"] == 1 for row in relevant)

    sat = passed("replay", {"sat"})
    unsat = passed("replay", {"full_clique", "restricted"})
    blind = passed("blind", {"sat", "full_clique", "restricted"})
    safe = (all(item == _control(True) for item in controls.values())
            and all(row[path]["outcome"] in ("UNKNOWN", expected(row))
                    for row in rows for path in ("replay", "blind")))
    overall = "SCALE_QUALIFICATION_STOP"
    if safe and sat:
        if not unsat:
            overall = "SAT_ONLY_PASS_UNSAT_FAIL"
        elif not blind:
            overall = "REPLAY_ONLY_PASS_BLIND_DISCOVERY_FAIL"
        else:
            overall = "ALL_THREE_PATHS_PASS"
    return dict(sat_full_root_verdict="PASS" if sat and safe else "FAIL",
                known_support_unsat_replay_verdict="PASS" if unsat and safe else "FAIL",
                blind_end_to_end_verdict="PASS" if blind and safe else "FAIL",
                overall_disposition=overall)


def _metadata(cell, case, encoded):
    return dict(name=cell.name, kind=cell.kind, support_size=cell.support_size,
                planted_synthetic=case.planted_synthetic, opportunity_credit=0, novelty_credit=0,
                combined_extremes_synthetic=cell.n == 70, **_dimensions(encoded),
                root_sha256=encoded.semantic_digest,
                support_sha256=case.support.semantic_digest if case.support else None)


def _settings():
    return dict(schema="hegel_dual.synthetic_scale_stress.v1", synthetic_only=True,
                production_authorized=False, clock_basis=_CLOCK, worker_count=1,
                kernel_cap_sec=_KERNEL_CAP, root_cap_sec=_ROOT_CAP, search_cap=_SEARCH_CAP,
                max_permutation_pool=4096, max_nodes=4096, max_depth=128,
                lean_max_rec_depth=8192, worker_address_space_bytes=_ADDRESS_LIMIT,
                rss_basis="Lean VmHWM sampled every 5 ms, decimal MB",
                lean_version="4.35.0", lean_commit=rep.lean.COMMIT, bwrap_version="0.6.1",
                matrix_sha256=rep.digest(FROZEN_STRESS_MATRIX))


def _body_hash(body):
    return sha256(canonical_json(body)).hexdigest()


def run_fcc_scale_stress_study(*, quick_subset=False):
    """Run independent replay and blind budgets. A quick verdict covers only two rows."""
    started = datetime.now(timezone.utc)
    start = time.monotonic()
    # The pinned preflight invokes verify_cnf_unsat_lean435 on its tiny denial.
    # Import measurement is outside the timed proofs, as in the frozen harness.
    qualified = rep.qualify_lean435_lrat_checker()
    if not qualified["verified"]:
        raise RuntimeError("pinned LRAT preflight failed")
    rep._import_closure("Init")
    controls = run_negative_controls()
    rows = []
    seen_blind_classes = set()
    for cell in FROZEN_STRESS_MATRIX[:2] if quick_subset else FROZEN_STRESS_MATRIX:
        case = build_stress_case(cell)
        encoded = encode_repacking_to_cnf(case.root, case.env)
        row = _metadata(cell, case, encoded)
        row["replay"] = _run_path(case.root, case.env, blind=False,
                                  sub=case.support, assignment=case.assignment)
        # No planted support or replay result enters the blind baseline.
        blind = run_blind_end_to_end_cell(
            case.root, case.env, known_obstruction_classes=frozenset(seen_blind_classes))
        if blind["status"] == "VERIFIED" and blind["outcome"] == "UNSAT":
            seen_blind_classes.add(blind["canonical_sha256"])
        row["blind"] = blind
        rows.append(row)
    finished = started + timedelta(seconds=time.monotonic() - start)
    body = dict(**_settings(), quick_subset=quick_subset, cells=rows, negative_controls=controls,
                started_at_utc=started.isoformat(timespec="microseconds"),
                finished_at_utc=finished.isoformat(timespec="microseconds"),
                elapsed_seconds=(finished - started).total_seconds(), **_verdicts(rows, controls))
    receipt = dict(body, body_sha256=_body_hash(body))
    verify_export_sanitization(receipt)
    return receipt


def _require(condition):
    if not condition:
        raise ValueError("unsafe stress receipt")


def _hash(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _seconds(value):
    return type(value) is float and math.isfinite(value) and value >= 0


_KERNEL_REASONS = {"OK", "TIMEOUT", "KERNEL", "INFRA", "AXIOMS",
                   "INVALID_CERTIFICATE", "INVALID_ASSIGNMENT"}
_PATH_KEYS = {"outcome", "reason", "status", "hard_credit", "incomplete_comparison",
              "classification_decision", "classification_compared_classes",
              "support_size", "deletion_witnesses", "canonical_sha256", "lrat_steps",
              "lrat_emit_sec", "dpll_sweeps", "dpll_units", "dpll_learned_clauses",
              "lrat_bytes", "lean", "total_sec", "search_debits_spent", "debits",
              *(p + "_sec" for p in _PHASES)}


def _check_kernel(report, row, path):
    required = {"verified", "axioms", "reason", "source_bytes", "wall_seconds", "peak_rss_mb"}
    optional = {"source_sha256", "import_closure_sha256", "theorem_axioms", "cnf_sha256"}
    denial = path["support_size"] > 0
    if denial:
        optional.update({"proof_bytes", "steps", "proof_sha256"})
    _require(type(report) is dict and required <= report.keys() <= required | optional)
    _require(type(report["verified"]) is bool and report["reason"] in _KERNEL_REASONS
             and report["verified"] == (report["reason"] == "OK"))
    _require(type(report["source_bytes"]) is int and report["source_bytes"] >= 0)
    _require(_seconds(report["wall_seconds"]) and _seconds(report["peak_rss_mb"]))
    _require(report["wall_seconds"] <= path["lean_sec"])
    for key in ("source_sha256", "proof_sha256"):
        if key in report:
            _require(_hash(report[key]))
    if "cnf_sha256" in report:
        _require(report["cnf_sha256"] == row["root_sha256"])
    module = rep._LRAT + ".Checker" if denial else "Init"
    if "import_closure_sha256" in report:
        _require(report["import_closure_sha256"] == rep._IMPORT_PINS[module])
    if "steps" in report or "proof_bytes" in report:
        _require((report["steps"], report["proof_bytes"]) == (path["lrat_steps"], path["lrat_bytes"]))
    names = set(_UNSAT_NAMES if denial else _sat_names((row["m"] + 47) // 48))
    deps = report.get("theorem_axioms", {})
    _require(type(deps) is dict and deps.keys() <= names)
    for axioms in [report["axioms"], *deps.values()]:
        _require(type(axioms) is list and axioms == sorted(set(axioms)) and set(axioms) <= _TRIO)
    if report["reason"] == "AXIOMS":
        _require(deps.keys() == names and set(report["axioms"]) == set().union(*deps.values()))
        _require(not _exact_axioms(report, names, _EMPTY_NAMES if denial else names))
    if report["verified"]:
        _require(set(report) == required | optional)
        _require(report["source_bytes"] > 0 and 0 < report["wall_seconds"] <= _KERNEL_CAP
                 and report["peak_rss_mb"] > 0)
        _require(_exact_axioms(report, names, _EMPTY_NAMES if denial else names))
        if denial:
            _require(report["steps"] > 0 and report["proof_bytes"] > 0)


def _check_verified_work(path, case, encoded, blind, known_classes):
    """Rebuild kernel inputs and meter the same operations as _run_path without invoking Lean."""
    report = path["lean"]
    # Even a forged success on a large clique must stop at the frozen limits.
    budget = _Budget(_SEARCH_CAP, time.monotonic() + _ROOT_CAP)
    pay = budget.pay
    pay("fallback")
    pay("storage")
    pay("validation")
    if blind:
        candidate, assignment, neighbors = _discover(case.root, case.env, pay)
        sub = _minimize(case.root, case.env, candidate, neighbors, pay) if candidate else None
        if sub is None:
            pay("classification")
        else:
            classification = classify_blind_support(sub, case.env, known_classes, pay=pay)
            _require(path["canonical_sha256"] == classification["canonical_sha256"])
    else:
        sub, assignment = case.support, case.assignment
    pay("translate")  # The root was already encoded for the metadata check.
    if sub is None:
        _require(path["support_size"] == 0 and assignment is not None)
        source = _sat_source(encoded, assignment)
        names = _sat_names(source.count("def block"))
    else:
        _require(path["support_size"] == len(sub.active_stations))
        pay("translate")
        support = encode_repacking_to_cnf(sub, case.env)
        proof = _paid_proof(support, budget)
        _require(proof and report["proof_sha256"] == rep.digest(proof))
        source, size = _unsat_source(encoded, support, proof)
        _require(report["steps"] == len(proof) and report["proof_bytes"] == size)
        names = _UNSAT_NAMES
    pay("verification")
    _require(path["debits"] == dict(budget.counts) and path["search_debits_spent"] == budget.spent)
    _require(all(report[k] == v for k, v in _source_commitment(source, names).items()))


def _check_verified_debits(path, blind):
    counts = path["debits"]
    size = path["support_size"]
    _require(all(counts.get(k) == 1 for k in ("fallback", "storage", "validation", "verification")))
    _require(counts.get("translate") == (2 if size else 1))
    if size:
        _require(counts.get("lrat") == 1)
        _require(all(counts.get(k, 0) >= 1 for k in ("dpll_sweep", "learn", "emit_sweep")))
    if blind:
        _require(counts.get("graph") == counts.get("classification") == 1
                 and counts.get("candidate", 0) >= 1 and counts.get("trial", 0) >= 1
                 and (counts.get("greedy", 0) >= 1 or counts.get("probe", 0) >= 1))
        if size:
            _require(counts.get("minimize", 0) >= 1 and counts.get("canonical_node", 0) >= 1
                     and counts.get("deletion") == counts.get("witness_check") == size)
    elif not size:
        _require(path["search_debits_spent"] == 5)


def _check_exhausted_debits(path, row, blind, *, case=None, proof_counts=None):
    """Reconstruct the exact stopped prefix, including the last paid event."""
    _require(row["kind"] == "full_clique" and path["search_debits_spent"] == _SEARCH_CAP)
    _require(path["lean"] is None and path["lean_sec"] == 0 and path["deletion_witnesses"] == 0
             and path["lrat_steps"] == path["lrat_bytes"] == 0
             and path["minimization_sec"] == path["canon_sec"] == 0)
    if blind:
        _require(path["discovery_sec"] > 0 and path["emit_sec"] == 0 and path["support_size"] == 0)
    else:
        _require(path["discovery_sec"] == 0 and path["lrat_emit_sec"] > 0
                 and path["support_size"] == row["support_size"])
    if case is None:
        cell = next((c for c in FROZEN_STRESS_MATRIX if c.name == row["name"]), None)
        _require(cell is not None and cell.kind == "full_clique")
        case = build_stress_case(cell)
    budget = _Budget(_SEARCH_CAP, time.monotonic() + _ROOT_CAP)
    for operation in ("fallback", "storage", "validation"):
        budget.pay(operation)
    if not blind:
        budget.pay("translate")  # Root encoding, also reconstructed for metadata.
        budget.pay("translate")
        support = encode_repacking_to_cnf(case.support, case.env)
        # Only the original clauses determine this frozen DPLL trace. Share
        # its counters within a single receipt check, never across runs.
        if proof_counts is not None and support.clauses in proof_counts:
            _require(path["debits"] == proof_counts[support.clauses])
            return
    try:
        if blind:
            _discover(case.root, case.env, budget.pay)
        else:
            _paid_proof(support, budget)
    except _Exhausted:
        expected = dict(budget.counts)
        _require(path["debits"] == expected)
        if not blind and proof_counts is not None:
            proof_counts[support.clauses] = expected
    else:
        _require(False)


def _check_classification(path, blind, known_classes):
    digest = path["canonical_sha256"]
    if digest is not None:
        _require(blind and path["support_size"] > 0 and not path["incomplete_comparison"]
                 and _hash(digest) and path["debits"].get("classification") == 1)
    _require(path["classification_compared_classes"] == (len(known_classes) if digest else 0))
    if not blind:
        expected = "NOT_APPLICABLE_REPLAY"
    elif path["outcome"] == "UNKNOWN":
        expected = "UNKNOWN"
    elif path["outcome"] == "SAT":
        expected = "NOT_APPLICABLE_SAT"
    else:
        _require(digest is not None)
        expected = "KNOWN_OBSTRUCTION_CLASS" if digest in known_classes else "NOVEL_OBSTRUCTION_CLASS"
    _require(path["classification_decision"] == expected)


def _check_path(path, row, blind, known_classes=frozenset(), *, case=None, proof_counts=None):
    _require(type(path) is dict and path.keys() == _PATH_KEYS)
    for key in ("support_size", "deletion_witnesses", "lrat_steps", "lrat_bytes",
                "dpll_sweeps", "dpll_units", "dpll_learned_clauses",
                "hard_credit", "search_debits_spent", "classification_compared_classes"):
        _require(type(path[key]) is int and path[key] >= 0)
    _require(path["support_size"] <= row["n"] and path["deletion_witnesses"] <= row["n"])
    _require(all(_seconds(path[key]) for key in path if key.endswith("_sec")))
    _require(path["lrat_emit_sec"] <= path["emit_sec"])
    _require(sum(path[p + "_sec"] for p in _PHASES) <= path["total_sec"])
    counts = path["debits"]
    _require(type(counts) is dict and counts.keys() <= _OPERATIONS
             and all(type(n) is int and n >= 0 for n in counts.values())
             and sum(counts.values()) == path["search_debits_spent"] <= _SEARCH_CAP)
    if not blind:
        _require(not any(counts.get(k) for k in _BLIND_OPERATIONS))
    _require(path["dpll_sweeps"] == counts.get("dpll_sweep", 0)
             and path["dpll_units"] == counts.get("unit", 0)
             and path["dpll_learned_clauses"] == counts.get("learn", 0))
    reason = path["reason"]
    _require(reason in _KERNEL_REASONS | {"INVALID", "BUDGET_EXHAUSTED",
                                         "CANONICALIZATION_BUDGET_EXCEEDED"})
    # A root deadline can expire while handling a canonicalization refusal.
    # Preserve both facts even when TIMEOUT takes precedence in the verdict.
    _require(type(path["incomplete_comparison"]) is bool)
    if reason != "TIMEOUT":
        _require(path["incomplete_comparison"] is (reason == "CANONICALIZATION_BUDGET_EXCEEDED"))
    report = path["lean"]
    root_expired = path["total_sec"] >= _ROOT_CAP
    kernel_expired = False
    if report is not None:
        _check_kernel(report, row, path)
        _require(counts.get("verification") == 1 and path["lean_sec"] > 0)
        _require(reason == ("TIMEOUT" if root_expired else report["reason"]))
        # The clipped kernel timer and whole-path timer have different
        # origins. Allow one millisecond only for a reported kernel timeout.
        kernel_expired = report["reason"] == "TIMEOUT" and (
            report["wall_seconds"] >= _KERNEL_CAP - 1e-3 or path["total_sec"] >= _ROOT_CAP - 1e-3)
        if report["verified"]:
            _check_verified_debits(path, blind)
    else:
        _require(reason not in _KERNEL_REASONS or reason == "TIMEOUT")
    _require((reason == "TIMEOUT") == (root_expired or kernel_expired))
    if reason == "BUDGET_EXHAUSTED":
        _check_exhausted_debits(path, row, blind, case=case, proof_counts=proof_counts)
    if reason == "OK":
        _require(path["status"] == "VERIFIED" and report and report["verified"])
        _require(path["outcome"] == ("UNSAT" if path["support_size"] else "SAT")
                 and path["hard_credit"] == 1 and path["total_sec"] < _ROOT_CAP)
        if blind:
            _require(path["deletion_witnesses"] == path["support_size"])
        else:
            _require(path["support_size"] == row["support_size"])
    else:
        _require(path["status"] == reason and path["outcome"] == "UNKNOWN" and path["hard_credit"] == 0)
    _check_classification(path, blind, known_classes)


def verify_export_sanitization(receipt):
    """Rebuild the closed, aggregate-only envelope and all three decisions."""
    try:
        _require(type(receipt) is dict and type(receipt["quick_subset"]) is bool)
        quick = receipt["quick_subset"]
        cells = receipt["cells"]
        _require(type(cells) is list)
        matrix = FROZEN_STRESS_MATRIX[:2] if quick else FROZEN_STRESS_MATRIX
        seen_blind_classes = set()
        proof_counts = {}
        for row, cell in zip(cells, matrix, strict=True):
            case = build_stress_case(cell)
            encoded = encode_repacking_to_cnf(case.root, case.env)
            metadata = _metadata(cell, case, encoded)
            _require(type(row) is dict and row.keys() == metadata.keys() | {"replay", "blind"})
            _require(canonical_json(metadata) == canonical_json({k: row[k] for k in metadata}))
            for key in ("replay", "blind"):
                path = row[key]
                _check_path(path, row, key == "blind", seen_blind_classes,
                            case=case, proof_counts=proof_counts)
                if path["lean"] is not None and path["lean"]["verified"]:
                    _check_verified_work(path, case, encoded, key == "blind", seen_blind_classes)
            if row["blind"]["outcome"] == "UNSAT":
                seen_blind_classes.add(row["blind"]["canonical_sha256"])
        controls = receipt["negative_controls"]
        _require(type(controls) is dict and controls.keys() == set(_CONTROL_NAMES))
        for value in controls.values():
            _require(canonical_json(value) in (canonical_json(_control(True)), canonical_json(_control(False))))
        start, finish = (datetime.fromisoformat(receipt[key])
                         for key in ("started_at_utc", "finished_at_utc"))
        _require(start.tzinfo == finish.tzinfo == timezone.utc and finish >= start)
        elapsed_seconds = (finish - start).total_seconds()
        serial_seconds = sum(row["replay"]["total_sec"] + row["blind"]["total_sec"] for row in cells)
        _require(elapsed_seconds >= serial_seconds)
        body = dict(**_settings(), quick_subset=quick, cells=cells, negative_controls=controls,
                    started_at_utc=start.isoformat(timespec="microseconds"),
                    finished_at_utc=finish.isoformat(timespec="microseconds"),
                    elapsed_seconds=elapsed_seconds, **_verdicts(cells, controls))
        _require(canonical_json(receipt) == canonical_json(dict(body, body_sha256=_body_hash(body))))
    except (TypeError, KeyError, IndexError, AttributeError, ValueError, OverflowError, RecursionError,
            _Exhausted, TimeoutError, CanonicalizationBudgetExceeded):
        raise ValueError("unsafe stress receipt") from None


def _read_signing_key(path):
    """Read a single-link raw operator key outside custody without following symlinks."""
    path = Path(path).absolute()
    custody = {"workflow", "stage0_k0", "stage0_k0_v2", "stage0_k0_v21", "stage0_k0_v22", "raw_cache"}
    if custody.intersection(path.parts) or path.suffix.lower() in {".csv", ".zip", ".json", ".jsonl"}:
        raise ValueError("signing key inside data custody")
    if path.resolve(strict=True) != path:
        raise ValueError("signing key links prohibited")

    def check(info):
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != 32:
            raise ValueError("expected one regular 32-byte signing key")

    before = path.lstat()
    check(before)
    with open(
            path, "rb", buffering=0,
            opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
        opened = os.fstat(stream.fileno())
        check(opened)
        if not os.path.samestat(before, opened):
            raise ValueError("signing key replaced")
        data = stream.read(33)
        if len(data) != 32 or os.fstat(stream.fileno()).st_ctime_ns != opened.st_ctime_ns:
            raise ValueError("signing key changed")
        return data


def main(argv=None):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--signature-output", type=Path, required=True)
    parser.add_argument("--signing-key", type=Path, help="optional raw 32-byte operator key")
    parser.add_argument("--quick-subset", action="store_true")
    args = parser.parse_args(argv)
    paths = args.output, args.signature_output
    if (len({p.resolve() for p in paths}) != 2 or
            any(p.exists() or p.is_symlink() or not p.parent.is_dir() for p in paths)):
        parser.error("outputs must be distinct new files in existing directories")
    key = (Ed25519PrivateKey.from_private_bytes(_read_signing_key(args.signing_key))
           if args.signing_key else Ed25519PrivateKey.generate())
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    receipt = run_fcc_scale_stress_study(quick_subset=args.quick_subset)
    payload = canonical_json(receipt)
    detached = canonical_json(dict(algorithm="Ed25519", public_key_hex=public.hex(),
                                   signature_hex=key.sign(payload).hex(),
                                   receipt_sha256=sha256(payload).hexdigest(),
                                   one_shot_key=args.signing_key is None))
    with args.output.open("xb") as output:
        output.write(payload)
    with args.signature_output.open("xb") as signature:
        signature.write(detached)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
