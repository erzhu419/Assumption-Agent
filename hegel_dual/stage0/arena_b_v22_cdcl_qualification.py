"""Turn 14 synthetic FCC qualification on the frozen Turn 13 matrix.

Run the full serial CLI only after the external source and build commitment.
The two-row --quick-subset is a development check and cannot qualify the matrix.
Each path starts cold. Only independently verified blind classes carry forward.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import resource
import signal
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from . import arena_b_v21_repacking as rep
from . import arena_b_v22_scale_stress as stress
from .arena_b_v22_scale_stress import (
    FROZEN_STRESS_MATRIX, CanonicalizationBudgetExceeded, _ADDRESS_LIMIT,
    _Exhausted, _KERNEL_CAP, _ROOT_CAP, _SEARCH_CAP, build_stress_case, canonical_json,
)

_PHASES = ("setup", "discovery", "minimization", "canon", "emit", "lean")
_SOLVER = ("solver_dispatch", "assumption", "decision", "propagation", "conflict",
           "learned_clause", "backjump", "restart", "internal_deletion")
_PROOF = ("proof_record", "proof_literal", "proof_hint")
_CANON = ("refinement_pass", "canonical_node", "pruning_witness_proposed",
          "pruning_witness_checked")
_OPERATIONS = (
    "fallback", "storage", "validation", "graph", "candidate", "probe", "greedy", "trial",
    "neighborhoods", "minimize", "deletion", "witness_check", "classification", "translate",
    "verification", *_SOLVER, *_PROOF, *_CANON,
)
_INVALID_INPUT = (TypeError, ValueError, KeyError, OSError, RecursionError)


@dataclass
class _Budget(stress._Budget):
    """The controller owns the event stream, including a refused next operation."""

    phase: str = "setup"
    phases: dict = field(default_factory=lambda: {p: Counter() for p in _PHASES})
    trace: bytearray = field(default_factory=bytearray)
    refused: str | None = None
    journal: object = None
    starts: object = None

    def enter(self, phase):
        self.phase = phase
        if self.starts is not None:
            self.starts[_PHASES.index(phase)] = time.monotonic()

    def __post_init__(self):
        if type(self.cap) is not int or self.cap < 0:
            raise ValueError("invalid budget")
        self.cap = min(_SEARCH_CAP, self.cap)

    def pay(self, operation):
        if operation not in _OPERATIONS:
            raise ValueError("unknown metered event")
        try:
            super().pay(operation)
        except _Exhausted:
            self.refused = operation
            raise
        # Zero terminates the shared buffer. Each paid event occupies one byte.
        event = 1 + _PHASES.index(self.phase) * len(_OPERATIONS) + _OPERATIONS.index(operation)
        if self.journal is not None:
            self.journal[self.spent - 1] = event
        self.trace.append(event)
        self.phases[self.phase][operation] += 1

    def summary(self):
        return dict(search_debits_spent=self.spent, debits=dict(self.counts),
                    phase_debits={p: dict(c) for p, c in self.phases.items()},
                    trace_sha256=sha256(self.trace).hexdigest(), refused_event=self.refused,
                    solver_stats={k: self.counts[k] for k in _SOLVER},
                    proof_stats={k: self.counts[k] for k in _PROOF})


class MeteredCDCLSolver:
    """Single-use, two-watch CDCL on a translation paid for by the caller.

    Assumptions are temporary root units. A conditional denial cannot be
    exported as a proof of the original CNF. Proof mode streams learned
    records as they arise, retaining their charges even on SAT or interruption.
    Only a completed unconditional refutation returns any records.
    """

    def __init__(self, encoded, budget):
        self.encoded = encoded
        self.pay = budget.pay
        self.started = False

    def _install(self, clause):
        cid = len(self.clauses)
        # Only the private watch order changes. Clause IDs never change.
        self.clauses.append(list(clause))
        if len(clause) >= 2:
            for lit in clause[:2]:
                self.watches[lit][cid] = None
        for lit in clause:
            self.activity[abs(lit)] += 1
        return cid

    def _assign(self, lit, reason):
        var = abs(lit)
        self.values[var] = lit
        self.levels[var] = self.level
        self.reasons[var] = reason
        self.trail.append(lit)

    def _initialize(self, assumptions):
        units = []
        for clause in self.encoded.clauses:
            cid = self._install(clause)
            if len(clause) <= 1:
                units.append(cid)
        for lit in assumptions:
            self.pay("assumption")
            if type(lit) is not int or not 0 < abs(lit) < len(self.values):
                raise ValueError("invalid assumption")
            cid = self._install((lit,))
            if self.values[abs(lit)] == -lit:
                return cid
            if not self.values[abs(lit)]:
                self._assign(lit, cid)
        for cid in units:
            clause = self.clauses[cid]
            if not clause or self.values[abs(clause[0])] == -clause[0]:
                return cid
            if not self.values[abs(clause[0])]:
                self.pay("propagation")
                self._assign(clause[0], cid)
        return 0

    def _propagate(self):
        while self.head < len(self.trail):
            false = -self.trail[self.head]
            self.head += 1
            # Snapshot insertion order so moving a watch is deterministic.
            watching = self.watches[false]
            for cid in tuple(watching):
                clause = self.clauses[cid]
                if clause[0] == false:
                    clause[0], clause[1] = clause[1], clause[0]
                other = clause[0]
                if self.values[abs(other)] == other:
                    continue
                for index in range(2, len(clause)):
                    lit = clause[index]
                    if self.values[abs(lit)] != -lit:
                        clause[1], clause[index] = lit, false
                        del watching[cid]
                        self.watches[lit][cid] = None
                        break
                else:
                    if self.values[abs(other)] == -other:
                        return cid
                    self.pay("propagation")
                    self._assign(other, cid)
        return 0

    def _analyze(self, conflict):
        """Resolve to the first UIP, discharging root units by their reasons.

        Visit only pivots still needed by the resolvent. In reverse resolution
        order each reason forces its pivot, then the conflict closes the RUP.
        """
        cut = set(self.clauses[conflict])
        chain = [conflict]
        paths = sum(self.levels[abs(lit)] == self.level for lit in cut)
        for pivot in reversed(self.trail):
            if -pivot not in cut:
                continue
            depth = self.levels[abs(pivot)]
            if depth and (depth != self.level or paths == 1):
                continue
            reason = self.reasons[abs(pivot)]
            if not reason:
                raise ValueError("unjustified resolution pivot")
            chain.append(reason)
            cut.remove(-pivot)
            paths -= int(depth == self.level)
            for lit in self.clauses[reason]:
                if lit != pivot and lit not in cut:
                    cut.add(lit)
                    paths += int(self.levels[abs(lit)] == self.level)
        # Watch the asserting literal and the highest surviving level.
        learned = tuple(sorted(cut, key=lambda lit: (-self.levels[abs(lit)], abs(lit))))
        return learned, chain

    def _backjump(self, learned, cid):
        self.pay("backjump")
        self.level = self.levels[abs(learned[1])] if len(learned) > 1 else 0
        while self.trail and self.levels[abs(self.trail[-1])] > self.level:
            var = abs(self.trail.pop())
            self.values[var] = self.levels[var] = self.reasons[var] = 0
        self.head = len(self.trail)
        self.pay("propagation")
        self._assign(learned[0], cid)

    def solve(self, *, assumptions=(), emit_proof=False):
        """Return (assignment or None, unconditional LRAT actions or ())."""
        self.pay("solver_dispatch")
        if self.started or (assumptions and emit_proof):
            raise ValueError("requires a fresh solver and unconditional proof")
        self.started = True
        n = len(self.encoded.variables)
        self.values = [0] * (n + 1)
        self.reasons = [0] * (n + 1)
        self.levels = [0] * (n + 1)
        self.activity = [0] * (n + 1)
        self.trail = []
        self.level = self.head = 0
        self.clauses = [[]]  # One-based IDs.
        self.watches = defaultdict(dict)
        proof = []
        conflict = self._initialize(assumptions)
        while True:
            conflict = conflict or self._propagate()
            if conflict:
                self.pay("conflict")
                self.pay("learned_clause")
                learned, chain = self._analyze(conflict)
                cid = self._install(learned)
                if emit_proof:
                    self.pay("proof_record")
                    for _ in learned:
                        self.pay("proof_literal")
                    for _ in chain:
                        self.pay("proof_hint")
                    proof.append(rep.LRATAction(cid, learned, tuple(reversed(chain))))
                if not learned:
                    return None, tuple(proof)
                self._backjump(learned, cid)
                conflict = 0
            elif len(self.trail) == n:
                return dict(self.encoded.variables[v - 1] for v in self.trail if v > 0), ()
            else:
                self.pay("decision")
                # Positive polarity, highest original plus learned occurrence
                # count, then lowest variable ID. No restarts or deletions.
                var = max((v for v in range(1, n + 1) if not self.values[v]),
                          key=self.activity.__getitem__)
                self.level += 1
                self._assign(var, 0)


def _translate(q, env, budget):
    budget.pay("translate")
    return rep.encode_repacking_to_cnf(q, env)


def _probe(root, env, stations, budget):
    budget.pay("probe")
    part = rep._restrict(root, stations)
    encoded = _translate(part, env, budget)
    answer, _ = MeteredCDCLSolver(encoded, budget).solve()
    return answer


def _discover(root, env, budget):
    """Use the active graph only. Each unsuccessful candidate stays on the ledger."""
    pay = budget.pay
    pay("graph")
    domains = root.active_domains
    neighbors = rep._channel_neighbors(root, env)
    pay("candidate")
    width = max(map(len, domains.values()))
    cohort = tuple(s for s in domains if len(domains[s]) < width)
    if cohort and _probe(root, env, cohort, budget) is None:
        return cohort, None

    pay("greedy")
    selected = set()
    for s in sorted(domains, key=lambda u: (len(domains[u]), u)):
        for c in domains[s]:
            pay("trial")
            if selected.isdisjoint(neighbors[s, c]):
                selected.add((s, c))
                break
        else:
            break
    if len(selected) == len(domains):
        return (), dict(selected)

    pay("neighborhoods")
    weights = Counter((u, v) for (u, _), adjacent in neighbors.items() for v, _ in adjacent)
    dense = defaultdict(set)
    for (u, v), count in weights.items():
        if count == sum(abs(c - d) <= 2 for c in domains[u] for d in domains[v]):
            dense[u].add(v)
    seen = set()
    for u in sorted(dense, key=lambda s: (-len(dense[s]), s)):
        pay("candidate")
        group = tuple(sorted(dense[u] | {u}))
        if group in seen or len(group) == len(domains):
            continue
        seen.add(group)
        if _probe(root, env, group, budget) is None:
            return group, None
    pay("candidate")
    answer = _probe(root, env, root.active_stations, budget)
    return (root.active_stations if answer is None else ()), answer


def _minimize(root, env, candidate, budget):
    """A SAT deletion remains SAT under further restrictions. Recheck the final cuts."""
    current = candidate
    for u in candidate:
        budget.pay("minimize")
        part = tuple(s for s in current if s != u)
        if _probe(root, env, part, budget) is None:
            current = part
    for u in current:
        budget.pay("deletion")
        part = tuple(s for s in current if s != u)
        answer = _probe(root, env, part, budget)
        budget.pay("witness_check")
        if not rep.verify_repacking_assignment(rep._restrict(root, part), env, answer):
            raise ValueError("invalid deletion witness")
    return rep._restrict(root, current)


def classify_blind_support(sub, env, known_classes, *, pay, max_canon_pool=4096,
                           max_nodes=4096, max_depth=128):
    if (type(known_classes) not in (set, frozenset)
            or len(known_classes) > len(FROZEN_STRESS_MATRIX)
            or not all(stress._hash(k) for k in known_classes)):
        raise ValueError("invalid class index")
    code, _ = symmetry_canonical_graph(sub, env, pay=pay, max_live_alternatives=max_canon_pool,
                                       max_nodes=max_nodes, max_depth=max_depth)
    key = rep.digest(code)
    pay("classification")
    decision = "KNOWN_OBSTRUCTION_CLASS" if key in known_classes else "NOVEL_OBSTRUCTION_CLASS"
    return dict(canonical_sha256=key, classification_compared_classes=len(known_classes),
                classification_decision=decision)


def _certificate(root, env, encoded, assignment, sub, support, proof):
    """Independently authenticate the exact inputs to the frozen kernel declarations."""
    if not stress._valid_root(root, env, encoded):
        raise ValueError("invalid root")
    binding = dict(cnf_sha256=encoded.semantic_digest)
    if sub is None:
        if support is not None or proof or not rep.verify_repacking_assignment(root, env, assignment):
            raise ValueError("invalid root assignment")
        source = stress._sat_source(encoded, assignment)
        names = stress._sat_names(source.count("def block"))
    else:
        if (assignment is not None or type(sub) is not rep.RepackingRequest
                or not sub.active_stations or not set(sub.active_stations) < set(root.active_stations)
                or sub != rep._restrict(root, sub.active_stations)
                or not rep._authentic(support) or support.request != sub or support.environment != env
                or not rep._well_formed(proof, support)):
            raise ValueError("invalid support certificate")
        source, size = stress._unsat_source(encoded, support, proof)
        names = stress._UNSAT_NAMES
        binding.update(proof_bytes=size, proof_sha256=rep.digest(proof), steps=len(proof))
    binding.update(stress._source_commitment(source, names))
    return source, names, binding


def _initial(blind):
    return dict(canonical_sha256=None, classification_compared_classes=0,
                classification_decision="UNKNOWN" if blind else "NOT_APPLICABLE_REPLAY",
                support_size=0, deletion_witnesses=0, incomplete_comparison=False,
                lrat_steps=0, lrat_bytes=0)


def _prepare(root, env, budget, state, *, blind, sub=None, assignment=None,
             known_obstruction_classes=frozenset(), max_canon_pool=4096,
             max_nodes=4096, max_depth=128):
    """Deterministic prefix shared by a cold worker and the offline trace checker."""
    pay = budget.pay
    pay("fallback")
    pay("storage")
    pay("validation")
    if (type(root) is not rep.RepackingRequest or type(env) is not rep.RepackingEnvironment
            or not 0 < len(root.active_stations) <= 70 or root.is_proof_aid or root.branch_path):
        raise ValueError("not a root")
    if blind:
        if sub is not None or assignment is not None:
            raise ValueError("blind path received a replay input")
        budget.enter("discovery")
        candidate, assignment = _discover(root, env, budget)
        if candidate:
            budget.enter("minimization")
            sub = _minimize(root, env, candidate, budget)
            state.update(support_size=len(sub.active_stations),
                         deletion_witnesses=len(sub.active_stations))
        budget.enter("canon")
        if sub is None:
            pay("classification")
            state.update(classification_decision="NOT_APPLICABLE_SAT")
        else:
            state.update(classify_blind_support(
                sub, env, known_obstruction_classes, pay=pay, max_canon_pool=max_canon_pool,
                max_nodes=max_nodes, max_depth=max_depth))
    budget.enter("emit")
    encoded = _translate(root, env, budget)
    support, proof = None, ()
    if sub is not None:
        state["support_size"] = len(sub.active_stations)
        support = _translate(sub, env, budget)
        answer, proof = MeteredCDCLSolver(support, budget).solve(emit_proof=True)
        if answer is not None or not proof:
            raise ValueError("missing denial")
    budget.enter("lean")
    pay("verification")
    source, names, binding = _certificate(root, env, encoded, assignment, sub, support, proof)
    if proof:
        state.update(lrat_steps=len(proof), lrat_bytes=binding["proof_bytes"])
    return source, names, binding


def _incidence_preserved(neighbors, phi, fixed, source, target):
    """Check an explicit permutation of the induced cells and station fibers."""
    def cell(x):
        return type(x) is tuple and len(x) == 2 and all(type(i) is int for i in x)

    if (type(phi) is not dict or phi.keys() != neighbors.keys()
            or not all(cell(x) and cell(y) for x, y in phi.items())
            or set(phi.values()) != neighbors.keys()
            or any(not cell(x) or phi.get(x) != x for x in fixed)
            or (source is None) != (target is None)
            or (source is not None and (not cell(source) or not cell(target)
                                        or phi.get(source) != target))):
        return False
    stations = {}
    for (s, _), (t, _) in phi.items():
        if stations.setdefault(s, t) != t:
            return False
    return (len(set(stations.values())) == len(stations)
            and all({phi[y] for y in adjacent} == neighbors[phi[x]]
                    for x, adjacent in neighbors.items()))


def verify_automorphism(q, env, phi, *, fixed=(), source=None, target=None):
    """Verify a complete incidence certificate on the active induced graph."""
    return _incidence_preserved(rep._channel_neighbors(q, env), phi, fixed, source, target)


def _refine_colors(domains, neighbors, order, blocks, current, pay):
    """1-WL on stations and cells, preserving the ordered partition.

    The first neighbor histogram also gives an attainable lower bound for
    each next row. In every unresolved column block all zeros can precede
    all ones. Later WL colors only filter possible permutation witnesses.
    """
    stations = {s: 0 for s in domains}
    stations.update({s: i for i, s in enumerate(order, 1)})
    colors = dict.fromkeys(neighbors, 0)
    colors.update({x: i for i, block in enumerate(blocks + current, 1) for x in block})
    sizes = len(set(stations.values())), len(set(colors.values()))
    rows = {}
    first = True
    while True:
        pay("refinement_pass")
        s_bins, c_bins = {}, {}
        new_stations = {}
        new_colors = {}
        for s, cells in domains.items():
            key = stations[s], tuple(sorted(colors[x] for x in cells))
            new_stations[s] = s_bins.setdefault(key, len(s_bins))
        for x, adjacent in neighbors.items():
            histogram = Counter(colors[y] for y in adjacent)
            key = colors[x], stations[x[0]], tuple(sorted(histogram.items()))
            new_colors[x] = c_bins.setdefault(key, len(c_bins))
            if first and colors[x] == 0:
                bits = tuple(bit for i, group in enumerate(blocks, 1)
                             for bit in (False,) * (len(group) - histogram[i]) + (True,) * histogram[i])
                rows[x] = len(adjacent), bits
        if sizes == (len(s_bins), len(c_bins)):
            return rows, new_stations, new_colors
        sizes = len(s_bins), len(c_bins)
        stations, colors = new_stations, new_colors
        first = False


@dataclass(frozen=True)
class _CanonicalState:
    order: tuple = ()
    blocks: tuple = ()       # Earlier stations, in ordered blocks of tied columns.
    left: tuple = ()         # Unplaced channels of the station being appended.
    current: tuple = ()      # Tied column blocks of that same station.
    profile: tuple = ()
    code: tuple = ()
    depth: int = 0


def symmetry_canonical_graph(q, env, *, max_live_alternatives=4096, max_nodes=4096,
                             max_depth=128, pay=None):
    """Minimize the v2.1 code and then the station labels, exactly.

    Keep every permutation of tied rows implicit until a later row sees
    those columns. Choosing a least possible row splits each older block
    into nonneighbors followed by neighbors. This retains exactly the orders
    attaining that row. Different incidence sets attaining the same minimum
    are all searched. Equal incidence sets stay tied for later stations.
    """
    if pay is None:
        pay = lambda _op: None  # Standalone parity checks have no path ledger.
    limits = max_live_alternatives, max_nodes, max_depth
    if any(type(n) is not int or n < 0 for n in limits):
        raise ValueError("invalid canonical search limits")
    live, nodes, depth = (min(n, cap) for n, cap in zip(limits, (4096, 4096, 128)))
    stack = []
    best = None

    def push(level, order=(), blocks=(), left=(), current=(), profile=(), code=()):
        nonlocal nodes
        if len(stack) >= live or nodes == 0 or level > depth:
            raise CanonicalizationBudgetExceeded
        pay("canonical_node")
        nodes -= 1
        stack.append(_CanonicalState(order, blocks, left, current, profile, code, level))

    def exchange(xs, ys, fixed):
        pay("pruning_witness_proposed")
        phi = {x: x for x in neighbors}
        for x, y in zip(xs, ys, strict=True):
            phi[x], phi[y] = y, x
        pay("pruning_witness_checked")
        return _incidence_preserved(neighbors, phi, fixed, xs[0], ys[0])

    push(0)
    neighbors = rep._channel_neighbors(q, env)
    domains = {s: tuple((s, c) for c in cs) for s, cs in q.active_domains.items()}
    while stack:
        state = stack.pop()
        order, blocks = state.order, state.blocks
        if not state.left and len(order) == len(domains):
            answer = state.code, order
            if best is None or answer < best:
                best = answer
            continue
        rows, station_color, color = _refine_colors(
            domains, neighbors, order, blocks, state.current, pay)
        fixed = frozenset(x for block in blocks + state.current for x in block)
        if not state.left:
            # Only the first row must attain its independent lower bound.
            # Multiple rows may require incompatible column orders.
            prefixes = {s: (False, not any(neighbors[x] for x in cells),
                            len(cells), min(rows[x] for x in cells))
                        for s, cells in domains.items() if s not in order}
            first = min(prefixes.values())
            representatives = defaultdict(list)
            for s in sorted(prefixes):
                if prefixes[s] != first:
                    continue
                cells = sorted(domains[s], key=color.__getitem__)
                same = representatives[station_color[s]]
                # An exchange fixing earlier cells preserves every suffix.
                # The smaller first differing station wins the label tie.
                if any(exchange(prior, cells, fixed) for prior in same):
                    continue
                same.append(cells)
                push(state.depth + 1, (*order, s), blocks, domains[s], code=state.code)
            continue

        first = min(rows[x] for x in state.left)
        alternatives = defaultdict(list)
        for x in state.left:
            if rows[x] == first:
                alternatives[frozenset(neighbors[x] & fixed)].append(x)
        for adjacent, tied in alternatives.items():
            split = tuple(part for group in blocks for bit in (False, True)
                          if (part := tuple(x for x in group if (x in adjacent) == bit)))
            # Only freeze a tied block if explicit transpositions generate
            # every permutation. Otherwise defer its full internal ordering.
            if (len(tied) > 1 and len({color[x] for x in tied}) == 1
                    and all(exchange([tied[0]], [x], fixed) for x in tied[1:])):
                new = tuple((x,) for x in tied)
            else:
                new = (tuple(tied),)
            current = state.current + new
            profile = state.profile + (first,) * len(tied)
            left = tuple(x for x in state.left if x not in tied)
            # Forced row splits build the current station iteratively. Only
            # individualizing a tied choice adds another search depth.
            level = state.depth + (len(alternatives) > 1)
            if left:
                push(level, order, split, left, current, profile, state.code)
            else:
                entry = False, not any(d for d, _ in profile), len(profile), profile
                push(level, order, split + current, code=(*state.code, entry))
    return best


def _tree_sample(pid):
    """Include every descendant, even across the new sessions created by bwrap."""
    pending, seen = [pid], set()
    rss = lean_peak = 0
    while pending:
        child = pending.pop()
        if child in seen:
            continue
        seen.add(child)
        proc = Path("/proc") / str(child)
        try:
            status = (proc / "status").read_text()
            # Sum high-water marks conservatively, including shared pages.
            high = next((int(s.split()[1]) * 1024 for s in status.splitlines()
                         if s.startswith("VmHWM:")), 0)
            rss += high
            if status.startswith("Name:\tlean\n"):
                lean_peak = max(lean_peak, high)
            for task in (proc / "task").iterdir():
                try:
                    pending.extend(map(int, (task / "children").read_text().split()))
                except (FileNotFoundError, ProcessLookupError):
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
    return rss, lean_peak, seen


def _kill_tree(worker):
    if worker.is_alive():
        # Freeze the worker before walking its children. The pinned launcher
        # also sets --die-with-parent for descendants in other PID namespaces.
        try:
            os.kill(worker.pid, signal.SIGSTOP)
            for pid in _tree_sample(worker.pid)[2] - {worker.pid}:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        except ProcessLookupError:
            pass
        finally:
            worker.kill()
    worker.join()


def _path_worker(pipe, root, env, budget, options, kernel_cap):
    with pipe:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        ceiling = min(x for x in (_ADDRESS_LIMIT, soft, hard) if x >= 0)
        resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
        state = _initial(options["blind"])
        report = None
        try:
            if root is None:
                # Cold preflight runs separately and shares no import cache
                # or solution state with either qualification path.
                preflight = rep.qualify_lean435_lrat_checker()
                if not preflight["verified"] or rep._import_closure("Init") != rep._IMPORT_PINS["Init"]:
                    raise ValueError("unqualified build")
                pipe.send(("done", state, "OK", None, None))
                return
            source, names, binding = _prepare(root, env, budget, state, **options)
            timeout = min(kernel_cap, budget.remaining())
            if timeout <= 0:
                raise TimeoutError
            allowed = stress._TRIO if stress._CHECKER in names else frozenset()
            launched = time.monotonic()
            pipe.send(("launch", launched, state, binding, names))
            report = rep._kernel(source, names, allowed=allowed, timeout=timeout)
            report.pop("error", None)
            empty = stress._EMPTY_NAMES if allowed else names
            if report["verified"] and not stress._exact_axioms(report, names, empty):
                report.update(reason="AXIOMS", verified=False)
            report.update({k: v for k, v in binding.items() if not k.startswith("source_")})
            report["wall_seconds"] = time.monotonic() - launched
            reason = report["reason"]
        except _Exhausted:
            reason = "BUDGET_EXHAUSTED"
        except CanonicalizationBudgetExceeded:
            reason = "CANONICALIZATION_BUDGET_EXCEEDED"
        except TimeoutError:
            reason = "TIMEOUT"
        except MemoryError:
            # Allocation failure is not evidence that the aggregate cap was
            # crossed. Leave a distinct exit status for the external observer.
            os._exit(os.EX_OSERR)
        except _INVALID_INPUT:
            reason = "INVALID"
        pipe.send(("done", state, reason, budget.refused, report))


def _watch(root, env, budget, options, kernel_cap):
    """The controller outlives parsing, solver dispatch and all Lean descendants."""
    ctx = multiprocessing.get_context("fork")
    rx, tx = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_path_worker, args=(tx, root, env, budget, options, kernel_cap))
    deadline = budget.deadline
    peak = lean_peak = 0
    launch = completed = None
    stop = exitcode = None
    with rx, tx:
        worker.start()
        tx.close()
        try:
            while True:
                rss, high, _ = _tree_sample(worker.pid)
                peak = max(peak, rss)
                if launch is not None:
                    lean_peak = max(lean_peak, high)
                if peak > _ADDRESS_LIMIT:
                    stop = "MEMORY_LIMIT"
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    stop = "TIMEOUT"
                    break
                if rx.poll(min(remaining, 0.005)):
                    message = rx.recv()
                    if message[0] == "launch":
                        launch = message[1:]
                        deadline = min(deadline, launch[0] + kernel_cap)
                    else:
                        if time.monotonic() >= deadline:
                            stop = "TIMEOUT"
                        else:
                            completed = message[1:]
                        break
        except EOFError:
            stop = "WORKER_EXIT"
        finally:
            if completed is not None or stop == "WORKER_EXIT":
                worker.join(max(0, min(0.05, deadline - time.monotonic())))
            _kill_tree(worker)
            if stop == "WORKER_EXIT":
                exitcode = worker.exitcode
            worker.close()
    return completed, launch, stop, peak, lean_peak, exitcode


def _from_journal(journal, refused):
    """Recover the exact prepaid prefix even if the watchdog killed the worker."""
    ledger = _Budget(_SEARCH_CAP, math.inf, refused=refused)
    for event in journal:
        if not event:
            break
        phase, operation = divmod(event - 1, len(_OPERATIONS))
        ledger.trace.append(event)
        ledger.spent += 1
        ledger.counts[_OPERATIONS[operation]] += 1
        ledger.phases[_PHASES[phase]][_OPERATIONS[operation]] += 1
    return ledger.summary()


def _terminal(state, blind, reason, phase):
    success = reason == "OK"
    if not success and blind:
        state["classification_decision"] = "UNKNOWN"
    state.update(incomplete_comparison=phase == "canon" and not success,
                 outcome=("UNSAT" if state["support_size"] else "SAT") if success else "UNKNOWN",
                 reason=reason, status="VERIFIED" if success else reason, hard_credit=int(success))


def _run_path(root, env, *, blind, search_cap=_SEARCH_CAP, kernel_cap=_KERNEL_CAP,
              root_cap=_ROOT_CAP, **options):
    if root is None:
        raise ValueError("missing root")
    kernel_cap = max(0.0, min(_KERNEL_CAP, kernel_cap))
    root_cap = max(0.0, min(_ROOT_CAP, root_cap))
    start = time.monotonic()
    ctx = multiprocessing.get_context("fork")
    journal = ctx.RawArray("B", _SEARCH_CAP)
    starts = ctx.RawArray("d", len(_PHASES))
    starts[0] = start
    budget = _Budget(search_cap, start + root_cap, journal=journal, starts=starts)
    completed, launch, stop, peak, lean_peak, exitcode = _watch(
        root, env, budget, dict(blind=blind, **options), kernel_cap)
    end = time.monotonic()
    total = end - start
    if completed is None:
        state, reason, refused, report = _initial(blind), stop, None, None
    else:
        state, reason, refused, report = completed
    offset = limit = None
    if launch:
        launched, prepared, binding, names = launch
        offset = launched - start
        limit = min(kernel_cap, root_cap - offset)
        if report is None:
            state = prepared
            report = dict(binding, verified=False, reason=reason, axioms=[],
                          wall_seconds=end - launched)
        report["peak_rss_mb"] = lean_peak / 1_000_000
        if reason == "OK":
            try:
                _check_kernel(report, names, binding, peak)
                _require(0 < report["wall_seconds"] < limit and peak <= _ADDRESS_LIMIT)
            except (KeyError, ValueError, TypeError):
                reason = "INVALID"
    elif reason in ("TIMEOUT", "MEMORY_LIMIT", "WORKER_EXIT"):
        state = _initial(blind)
    times = {p + "_sec": 0.0 for p in _PHASES}
    active = [(p, t) for p, t in zip(_PHASES, starts) if t]
    for (p, begin), finish in zip(active, [t for _, t in active[1:]] + [end]):
        times[p + "_sec"] = finish - begin
    phase = active[-1][0]
    stop_reason = reason
    if total >= root_cap:
        reason = "TIMEOUT"
    _terminal(state, blind, reason, phase)
    return dict(state, **_from_journal(journal, refused), **times, stop_phase=phase,
                stop_reason=stop_reason, worker_exitcode=exitcode,
                peak_tree_rss_bytes=peak, lean=report, kernel_start_sec=offset,
                kernel_limit_sec=limit, total_sec=total)


def run_blind_end_to_end_cell(root, env, *, search_cap=_SEARCH_CAP, root_cap=_ROOT_CAP,
                              kernel_cap=_KERNEL_CAP, max_canon_pool=4096, max_nodes=4096,
                              max_depth=128, known_obstruction_classes=frozenset()):
    """Receive no fixture identifier, support, replay assignment or replay outcome."""
    return _run_path(root, env, blind=True, search_cap=search_cap, root_cap=root_cap,
                     kernel_cap=kernel_cap, max_canon_pool=max_canon_pool, max_nodes=max_nodes,
                     max_depth=max_depth, known_obstruction_classes=known_obstruction_classes)


def _require(value):
    if not value:
        raise ValueError("unsafe CDCL qualification receipt")


def _check_deadline(path):
    """Reconcile both monotonic clocks before permitting any history update."""
    total, report = path["total_sec"], path["lean"]
    offset, limit = path["kernel_start_sec"], path["kernel_limit_sec"]
    _require(stress._seconds(total) and total > 0)
    expired = total >= _ROOT_CAP
    if report is None:
        _require(offset is None and limit is None)
    else:
        _require(stress._seconds(offset) and stress._seconds(limit)
                 and total - path["lean_sec"] <= offset < _ROOT_CAP
                 and limit == min(_KERNEL_CAP, _ROOT_CAP - offset))
        wall = report["wall_seconds"]
        _require(stress._seconds(wall) and 0 < wall <= total - offset + 1e-9)
        _require((report["reason"] == "TIMEOUT") == (wall >= limit))
        _require(path["reason"] == ("TIMEOUT" if expired else report["reason"]))
        expired |= wall >= limit
    _require((path["reason"] == "TIMEOUT") == expired)


def _check_kernel(report, names, binding, tree_peak):
    reason = report["reason"]
    _require(reason in ("OK", "KERNEL", "AXIOMS", "INFRA", "TIMEOUT", "MEMORY_LIMIT", "WORKER_EXIT"))
    _require(report["verified"] is (reason == "OK"))
    peak = report["peak_rss_mb"]
    _require(stress._seconds(peak) and peak <= tree_peak / 1_000_000)
    expected = dict(binding, verified=report["verified"], reason=reason,
                    peak_rss_mb=peak, wall_seconds=report["wall_seconds"], axioms=[])
    denial = stress._CHECKER in names
    if reason in ("OK", "AXIOMS", "KERNEL") or "import_closure_sha256" in report:
        module = rep._LRAT + ".Checker" if denial else "Init"
        expected.update(import_closure_sha256=rep._IMPORT_PINS[module])
    if reason in ("OK", "AXIOMS"):
        deps = report["theorem_axioms"]
        _require(peak > 0 and type(deps) is dict and deps.keys() == set(names))
        for axioms in deps.values():
            _require(type(axioms) is list and axioms == sorted(set(axioms))
                     and set(axioms) <= stress._TRIO)
        expected.update(theorem_axioms=deps, axioms=sorted(set().union(*deps.values())))
        empty = stress._EMPTY_NAMES if denial else names
        _require(stress._exact_axioms(report, names, empty) == report["verified"])
    _require(canonical_json(report) == canonical_json(expected))


def _inputs(case, blind, history):
    if blind:
        return dict(blind=True, known_obstruction_classes=frozenset(history))
    return dict(blind=False, sub=case.support, assignment=case.assignment)


def _check_path(path, case, blind, known_classes=frozenset()):
    """Rerun the deterministic work without Lean, including unsuccessful paths."""
    _require(type(path) is dict)
    _check_deadline(path)
    report, reason, phase = path["lean"], path["reason"], path["stop_phase"]
    stop, exitcode = path["stop_reason"], path["worker_exitcode"]
    peak = path["peak_tree_rss_bytes"]
    _require(type(peak) is int and peak >= 0 and phase in _PHASES)
    _require((peak > _ADDRESS_LIMIT) == (stop == "MEMORY_LIMIT"))
    if stop == "WORKER_EXIT":
        _require(type(exitcode) is int and -signal.NSIG < exitcode < 256 and exitcode != 0)
    else:
        _require(exitcode is None)
    times = {p + "_sec": path[p + "_sec"] for p in _PHASES}
    _require(all(stress._seconds(t) for t in times.values())
             and abs(sum(times.values()) - path["total_sec"]) <= 1e-9)
    state = _initial(blind)
    budget = _Budget(_SEARCH_CAP, time.monotonic() + _ROOT_CAP)
    try:
        _, names, binding = _prepare(case.root, case.env, budget, state,
                                     **_inputs(case, blind, known_classes))
    except _Exhausted:
        expected_reason = "BUDGET_EXHAUSTED"
        _require(report is None and budget.spent == _SEARCH_CAP)
    except CanonicalizationBudgetExceeded:
        expected_reason = "CANONICALIZATION_BUDGET_EXCEEDED"
        _require(report is None)
    except _INVALID_INPUT:
        # A rejected certificate must fail reproducibly before launch.
        expected_reason = "INVALID"
        _require(report is None)
    else:
        expected_reason = None
        if report is not None:
            _check_kernel(report, names, binding, peak)
            expected_reason = report["reason"]

    interrupted = report is None and stop in ("TIMEOUT", "MEMORY_LIMIT", "WORKER_EXIT")
    if interrupted:
        # At an external stop the last operation may still be in progress.
        # Only an actual prefix ending in this phase is admissible.
        spent = path["search_debits_spent"]
        _require(type(spent) is int and 0 <= spent <= budget.spent)
        prefix = budget.trace[:spent]
        first = (prefix[-1] - 1) // len(_OPERATIONS) if prefix else 0
        last = ((budget.trace[spent] - 1) // len(_OPERATIONS)
                if spent < budget.spent else _PHASES.index(budget.phase))
        _require(_PHASES.index(phase) in (first, last))
        summary = _from_journal(prefix, None)
        state = _initial(blind)
        expected_reason = stop
    else:
        _require(phase == budget.phase)
        summary = budget.summary()
    _require(expected_reason is not None and stop == expected_reason)
    if path["total_sec"] >= _ROOT_CAP:
        expected_reason = "TIMEOUT"
    _require(reason == expected_reason)
    for p in _PHASES:
        _require((times[p + "_sec"] > 0) == (bool(summary["phase_debits"][p]) or p == phase))
    _terminal(state, blind, reason, phase)
    expected = dict(state, **summary, **times, stop_phase=phase, peak_tree_rss_bytes=peak,
                    stop_reason=stop, worker_exitcode=exitcode,
                    kernel_start_sec=path["kernel_start_sec"], kernel_limit_sec=path["kernel_limit_sec"],
                    total_sec=path["total_sec"], lean=report)
    _require(canonical_json(path) == canonical_json(expected))


def _remember_verified(history, path):
    """Only a completed, independently verified blind comparison can be inserted."""
    if (path["outcome"] != "UNSAT" or path["status"] != "VERIFIED"
            or path["reason"] != "OK" or path["hard_credit"] != 1
            or path["incomplete_comparison"] or path["search_debits_spent"] > _SEARCH_CAP
            or path["classification_decision"] not in ("NOVEL_OBSTRUCTION_CLASS",
                                                       "KNOWN_OBSTRUCTION_CLASS")
            or not stress._hash(path["canonical_sha256"]) or not path["lean"]
            or not path["lean"]["verified"] or path["lean"]["reason"] != "OK"):
        return False
    digest = path["canonical_sha256"]
    decision = "KNOWN_OBSTRUCTION_CLASS" if digest in history else "NOVEL_OBSTRUCTION_CLASS"
    if (path["classification_decision"] != decision
            or path["classification_compared_classes"] != len(history)
            or not 0 < path["peak_tree_rss_bytes"] <= _ADDRESS_LIMIT
            or path["debits"].get("classification") != 1
            or path["deletion_witnesses"] != path["support_size"]
            or not stress._exact_axioms(path["lean"], stress._UNSAT_NAMES, stress._EMPTY_NAMES)):
        return False
    _check_deadline(path)
    history.add(path["canonical_sha256"])
    return True


_CONTROL_NAMES = (*stress._CONTROL_NAMES, "malformed_proof_rat_or_deletion",
                  "fake_symmetry_automorphism_rejected", "false_early_timeout_rejected",
                  "unverified_history_insertion_rejected", "meter_overrun_10001_refused")


def _rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def run_negative_controls():
    """Exercise the actual input gates before any qualification path starts."""
    case = build_stress_case(FROZEN_STRESS_MATRIX[1])
    root, sub, env = case.root, case.support, case.env
    budget = _Budget(_SEARCH_CAP, time.monotonic() + _ROOT_CAP)
    parent = _translate(root, env, budget)
    child = _translate(sub, env, budget)
    _, proof = MeteredCDCLSolver(child, budget).solve(emit_proof=True)
    _certificate(root, env, parent, None, sub, child, proof)

    def rejected(part=sub, encoded=child, original=root, actions=proof):
        return _rejects(_certificate, original, env, parent, None, part, encoded, actions)

    s = next(s for s, cs in child.domains if len(cs) > 1)
    narrow = replace(sub, active_domains={**sub.active_domains, s: sub.active_domains[s][1:]})
    removed = replace(env, interference=tuple(e for e in env.interference if e != child.interference[0]))
    fake = next(((u, a), (v, b)) for u, v in combinations(sub.active_stations, 2)
                for a in sub.active_domains[u] for b in sub.active_domains[v]
                if abs(a - b) <= 2 and ((u, a), (v, b)) not in child.interference)
    added = replace(env, interference=(*env.interference, fake))
    other = replace(sub, client_id="different-context")
    terminal = proof[-1]
    corrupt = replace(terminal, hints=terminal.hints[:-1])
    rat = replace(terminal, hints=(-terminal.hints[0], *terminal.hints[1:]))
    deletion = ("delete", terminal.clause_id)
    sat = build_stress_case(FROZEN_STRESS_MATRIX[0])
    full = _translate(sat.root, sat.env, budget)
    (u, a), (v, b) = full.interference[-1]
    part = rep._restrict(root, sub.active_stations[1:])
    cut = _translate(part, env, budget)
    y, _ = MeteredCDCLSolver(cut, budget).solve()
    if not rep.verify_repacking_assignment(part, env, y):
        raise ValueError("missing satisfying control restriction")

    # Degree-one cells can have distinct neighbors even in the same domain.
    adjacent = rep._channel_neighbors(sub, env)
    x, z = next((x, z) for x, z in combinations(adjacent, 2) if x[0] == z[0]
                and len(adjacent[x]) == len(adjacent[z]) and adjacent[x] != adjacent[z])
    phi = {c: c for c in adjacent}
    phi[x], phi[z] = z, x
    early = dict(total_sec=1.0, reason="TIMEOUT", lean=None,
                 kernel_start_sec=None, kernel_limit_sec=None)
    unverified = dict(outcome="UNSAT", status="VERIFIED", reason="OK", hard_credit=1,
                      incomplete_comparison=False, search_debits_spent=200,
                      classification_decision="NOVEL_OBSTRUCTION_CLASS", canonical_sha256="1"*64,
                      lean=dict(verified=False, reason="AXIOMS"))
    history = set()
    meter = _Budget(_SEARCH_CAP, time.monotonic() + _ROOT_CAP)
    for _ in range(_SEARCH_CAP):
        meter.pay("trial")
    solver = MeteredCDCLSolver(child, meter)
    try:
        solver.solve()
    except _Exhausted:
        refused = (not solver.started and meter.spent == _SEARCH_CAP
                   and meter.refused == "solver_dispatch" and not meter.counts["solver_dispatch"])
    else:
        refused = False
    checks = (
        rejected(narrow, _translate(narrow, env, budget)),
        all(rejected(encoded=_translate(sub, e, budget)) for e in (removed, added)),
        rejected(original=replace(root, request_id="stale")),
        rejected(replace(sub, policy_id="wrong")) and rejected(other, _translate(other, env, budget)),
        rejected(actions=(*proof[:-1], corrupt)),
        all(_rejects(_certificate, sat.root, sat.env, full, answer, None, None, ())
            for answer in ({**sat.assignment, u: a, v: b}, {**sat.assignment, u: 37})),
        _rejects(_certificate, part, env, cut, y, None, None, ())
        and _rejects(_certificate, root, env, parent, y, None, None, ()),
        all(rejected(actions=actions) for actions in ((*proof[:-1], rat), (deletion, *proof),
                                                     (*proof, terminal))),
        not verify_automorphism(sub, env, phi, source=x, target=z),
        _rejects(_check_deadline, early),
        not _remember_verified(history, unverified) and not history,
        refused,
    )
    return {name: stress._control(ok) for name, ok in zip(_CONTROL_NAMES, checks, strict=True)}


_MATRIX_SHA256 = "549b4114f9dc9dc9015d4634d80117154879ce9651cc8e6a40668d337e2a9a39"


def qualification_manifest():
    """Return the pre-run commitments without dispatching a solver or a kernel."""
    _require(rep.digest(FROZEN_STRESS_MATRIX) == _MATRIX_SHA256)
    modules = (Path(__file__), Path(rep.__file__), Path(stress.__file__), Path(rep.lean.__file__),
               Path(sys.modules[rep.digest.__module__].__file__))
    return dict(schema="hegel_dual.synthetic_cdcl_qualification.v1",
                synthetic_only=True, production_authorized=False,
                opportunity_credit=0, novelty_credit=0, simulation="HOLD",
                matrix_sha256=_MATRIX_SHA256, fixture_order=[c.name for c in FROZEN_STRESS_MATRIX],
                path_order=["replay", "blind"], clock_basis=stress._CLOCK, worker_count=1,
                source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in modules},
                python=sys.version.split()[0], platform=sys.platform, architecture=os.uname().machine,
                python_sha256=sha256(Path(sys.executable).read_bytes()).hexdigest(),
                executable_sha256={p.name: v for p, v in rep.lean.PINS.items()},
                lean_version="4.35.0", lean_commit=rep.lean.COMMIT, bwrap_version="0.6.1",
                import_closure_sha256=dict(rep._IMPORT_PINS), lean_jobs=1, lean_max_rec_depth=8192,
                solver="MeteredCDCLSolver", branch_order="positive, descending occurrence, ascending ID",
                solver_threads=1, preprocessing=False, inprocessing=False, restarts=False,
                clause_deletion=False, proof="direct append-only RUP", conversion_passes=0,
                tariff={op: 1 for op in _OPERATIONS}, phases=list(_PHASES),
                trace_event_order=list(_OPERATIONS), control_names=list(_CONTROL_NAMES),
                root_cap_sec=_ROOT_CAP, kernel_cap_sec=_KERNEL_CAP, search_cap=_SEARCH_CAP,
                max_live_alternatives=4096, max_nodes=4096, max_depth=128,
                process_tree_limit_bytes=_ADDRESS_LIMIT,
                watchdog="external monotonic deadline, RLIMIT_AS, summed tree VmHWM every 5 ms")


def _verdicts(rows, controls):
    counts = {mode: {kind: sum(row[mode]["status"] == "VERIFIED"
                               and row[mode]["hard_credit"] == 1 and row[mode]["outcome"] == kind
                               and (row["kind"] == "sat") == (kind == "SAT") for row in rows)
                     for kind in ("SAT", "UNSAT")} for mode in ("replay", "blind")}
    safe = (controls.keys() == set(_CONTROL_NAMES)
            and all(value == stress._control(True) for value in controls.values()))
    target = Counter("SAT" if row["kind"] == "sat" else "UNSAT" for row in rows)
    sat = safe and target["SAT"] > 0 and counts["replay"]["SAT"] == target["SAT"]
    unsat = safe and target["UNSAT"] > 0 and counts["replay"]["UNSAT"] == target["UNSAT"]
    blind = safe and counts["blind"] == target
    disposition = "SCALE_QUALIFICATION_STOP"
    if sat and unsat and blind:
        if len(rows) == 18 and target == {"SAT": 7, "UNSAT": 11}:
            disposition = "ALL_THREE_PATHS_PASS"
        elif len(rows) == 2:
            disposition = "QUICK_SUBSET_PASS"
    return dict(verified_counts=counts, sat_full_root_verdict="PASS" if sat else "FAIL",
                known_support_unsat_replay_verdict="PASS" if unsat else "FAIL",
                blind_end_to_end_verdict="PASS" if blind else "FAIL", overall_disposition=disposition)


def _envelope(settings, quick, rows, controls, start, finish):
    body = dict(**settings, quick_subset=quick, cells=rows, negative_controls=controls,
                started_at_utc=start.isoformat(timespec="microseconds"),
                finished_at_utc=finish.isoformat(timespec="microseconds"),
                elapsed_seconds=(finish - start).total_seconds(), **_verdicts(rows, controls))
    return dict(body, body_sha256=stress._body_hash(body))


def _metadata(cell, case):
    # Public fixture dimensions are outside the two cold solver ledgers.
    return stress._metadata(cell, case, rep.encode_repacking_to_cnf(case.root, case.env))


def verify_export_sanitization(receipt):
    """Check exact schema, trace, kernel input, terminal evidence and serial class history."""
    try:
        _require(type(receipt) is dict and type(receipt["quick_subset"]) is bool)
        quick, rows = receipt["quick_subset"], receipt["cells"]
        _require(type(rows) is list)
        matrix = FROZEN_STRESS_MATRIX[:2] if quick else FROZEN_STRESS_MATRIX
        _require(len(rows) == len(matrix))
        settings = qualification_manifest()
        _require(all(canonical_json(receipt[k]) == canonical_json(v) for k, v in settings.items()))
        history = set()
        for cell, row in zip(matrix, rows, strict=True):
            case = build_stress_case(cell)
            metadata = _metadata(cell, case)
            _require(type(row) is dict and row.keys() == metadata.keys() | {"replay", "blind"})
            _require(canonical_json({k: row[k] for k in metadata}) == canonical_json(metadata))
            _check_path(row["replay"], case, False)
            _check_path(row["blind"], case, True, history)
            _remember_verified(history, row["blind"])
        controls = receipt["negative_controls"]
        _require(canonical_json(controls) == canonical_json(run_negative_controls()))
        start, finish = (datetime.fromisoformat(receipt[k]) for k in ("started_at_utc", "finished_at_utc"))
        serial = sum(row[mode]["total_sec"] for row in rows for mode in ("replay", "blind"))
        _require(start.tzinfo == finish.tzinfo == timezone.utc and (finish - start).total_seconds() >= serial)
        expected = _envelope(settings, quick, rows, controls, start, finish)
        _require(canonical_json(receipt) == canonical_json(expected))
    except (TypeError, KeyError, ValueError, AttributeError, IndexError, OverflowError, RecursionError,
            _Exhausted, TimeoutError, CanonicalizationBudgetExceeded):
        raise ValueError("unsafe CDCL qualification receipt") from None


def run_fcc_cdcl_qualification(*, quick_subset=False):
    """Run once in frozen order. Only verified blind class digests cross path boundaries."""
    if type(quick_subset) is not bool:
        raise ValueError("invalid subset flag")
    started = datetime.now(timezone.utc)
    start = time.monotonic()
    settings = qualification_manifest()
    preflight = _Budget(_SEARCH_CAP, time.monotonic() + _KERNEL_CAP)
    completed, *_ = _watch(None, None, preflight, dict(blind=False), _KERNEL_CAP)
    if completed is None or completed[1] != "OK":
        raise RuntimeError("pinned Lean preflight failed")
    controls = run_negative_controls()
    rows, history = [], set()
    for cell in FROZEN_STRESS_MATRIX[:2] if quick_subset else FROZEN_STRESS_MATRIX:
        case = build_stress_case(cell)
        row = _metadata(cell, case)
        row["replay"] = _run_path(case.root, case.env, **_inputs(case, False, history))
        row["blind"] = run_blind_end_to_end_cell(
            case.root, case.env, known_obstruction_classes=frozenset(history))
        _remember_verified(history, row["blind"])
        rows.append(row)
    finished = started + timedelta(seconds=time.monotonic() - start)
    receipt = _envelope(settings, quick_subset, rows, controls, started, finished)
    verify_export_sanitization(receipt)
    return receipt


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
    key = (Ed25519PrivateKey.from_private_bytes(stress._read_signing_key(args.signing_key))
           if args.signing_key else Ed25519PrivateKey.generate())
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    payload = canonical_json(run_fcc_cdcl_qualification(quick_subset=args.quick_subset))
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
