"""Metered offline Q2 solvers, parameter-only deployment and fixture controls."""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod

from hegel_dual.controls.flat_exact import FlatState, flat_select_action
from hegel_dual.core.schema import (
    ActionTuple, CoreState, EvidenceStatus, ObservationRecord, TraceEvent, VisibleFeatures,
)
from hegel_dual.policy.policies import P000

from . import generator, metering, spec, verifiers
from .metering import (
    COLD_CLIENT_CAP, MATCHED_PANEL_CAP, PROOF_SYMBOL_CAP,
    CoreEpisodeGuard, FitTransitionTracker, MeteredLedger, ProofSymbolCapExceededError,
    SurroundingBudgetExceededError, reconstruct_and_verify_invoice, monitored,
)
from .spec import MCFGInstance, MFSMInstance, PaidProbeReceipt
from .verifiers import (
    verify_enlargement_o1_o5, verify_mfsm_trace, verify_positive_rup_lrat,
)


def _fixture(namespace):
    spec._require_fixture(namespace)
    if (spec.OFFICIAL_SEED_EXECUTION_AUTHORIZED is not False
            or spec.OFFICIAL_MATERIALIZATION_AUTHORIZED is not False
            or spec.STUDY_RUN_AUTHORIZED is not False):
        raise PermissionError("offline fixtures only")


def _episode(kind, key, tracker=None):
    return CoreEpisodeGuard(kind, key, CoreState(), FlatState({}, {}), tracker)


def _symbols(ledger, count):
    ledger.charge("proof", "proof_symbol", count, proof_symbols=count)


class _Refused(Exception):
    """A supplied certificate did not verify."""


def _terminal_ledger(ledger):
    if ledger.cap_units > COLD_CLIENT_CAP or ledger.cap_symbols > PROOF_SYMBOL_CAP:
        return type(ledger)(parent=ledger)
    return ledger


@monitored(attempt=True)
def _attempt(instance, ledger, solve):
    """One terminal attempt. Both engines observe the same checked result."""
    guard = _episode("COLD_ROOT", instance.instance_id)
    result = dict(solved=False, sat=None, verdict="BUDGET_EXHAUSTED", proof=None)

    def evaluate(action):
        try:
            sat, proof = solve()
        except (SurroundingBudgetExceededError, ProofSymbolCapExceededError):
            return ObservationRecord(outcome="UNAVAILABLE")
        except _Refused as exc:
            result.update(verdict="TRANSPORT_REFUSED", reason=str(exc))
        else:
            result.update(solved=True, sat=sat, verdict="SAT" if sat else "UNSAT", proof=proof)
        # This is a diagnostic report. No routing channel promotes evidence.
        return ObservationRecord(payload=result["verdict"])

    guard.dispatch(ActionTuple("ATTEMPT_CANDIDATE", instance.instance_id), evaluate,
                   "terminal", surrounding=ledger, phase="terminal")
    return dict(result, units_spent=ledger.spent_units, symbols_spent=ledger.spent_symbols,
                trace=guard.trace)


def _validate_fsm(instance, ledger):
    if type(instance) is not MFSMInstance:
        raise ValueError("expected MFSMInstance")
    ledger.charge("decode", "table_transition", 4 * len(instance.transitions))
    ledger.charge("decode", "tuple_inspect",
                  len(instance.init_states) + len(instance.bad_states) + len(instance.observables))
    instance.__post_init__()


def _fsm_bfs(instance, ledger):
    # The frozen public replay functions revalidate the entire root. Replay
    # here on the already checked immutable table, without trusting parent
    # pointers or any other intermediate search data as evidence.
    _validate_fsm(instance, ledger)
    ledger.charge("bfs", "index_op", len(instance.init_states) + len(instance.bad_states))
    queue = deque(instance.init_states)
    parent = dict.fromkeys(instance.init_states)
    bad = set(instance.bad_states)
    while queue:
        ledger.charge("bfs", "index_op")
        state = queue.popleft()
        if state in bad:
            path = []
            while parent[state] is not None:
                ledger.charge("parent", "index_op")
                state, symbol = parent[state]
                path.append(symbol)
            _symbols(ledger, 1 + len(path))
            proof = state, tuple(reversed(path))
            ledger.charge("trace", "verifier_call")
            ledger.charge("trace", "replay_step", len(instance.init_states) + len(path) + 1)
            if state not in instance.init_states:
                raise AssertionError("invalid initial state")
            for symbol in proof[1]:
                if type(symbol) is not int or not 0 <= symbol < 4:
                    raise AssertionError("invalid input")
                state = instance.transitions[state][symbol]
            if state not in bad:
                raise AssertionError("invalid shortest trace")
            return True, proof
        ledger.charge("bfs", "table_transition", 4)
        for symbol, successor in enumerate(instance.transitions[state]):
            if successor not in parent:
                parent[successor] = state, symbol
                queue.append(successor)
    _symbols(ledger, len(parent))
    invariant = frozenset(parent)
    if not _check_invariant(instance, invariant, ledger, validated=True):
        raise AssertionError("invalid BFS closure")
    return False, invariant


def _check_invariant(instance, invariant, ledger, *, validated=False):
    if not validated:
        _validate_fsm(instance, ledger)
    ledger.charge("invariant", "verifier_call")
    ledger.charge("invariant", "replay_step",
                  len(instance.init_states) + len(instance.bad_states) + 5 * len(invariant))
    return (type(invariant) is frozenset and invariant.issuperset(instance.init_states)
            and invariant.isdisjoint(instance.bad_states)
            and all(type(s) is int and 0 <= s < len(instance.transitions)
                    and invariant.issuperset(instance.transitions[s]) for s in invariant))


def solve_mfsm_direct_bfs(instance: MFSMInstance, ledger: MeteredLedger, *,
                          namespace: str = "fixture") -> dict:
    _fixture(namespace)
    ledger = _terminal_ledger(ledger)
    return _attempt(instance, ledger, lambda: _fsm_bfs(instance, ledger))


def _translation(instance, ledger):
    """The encoder validates the typed input and inverts each indicator as it emits it."""
    return verifiers.reconstruct_mcfg_cnf(instance, charge=ledger.charge)


def _assignment_ok(instance, assignment, ledger, *, validated=False):
    """Check the original typed constraints, stopping at the first counterexample."""
    _symbols(ledger, len(assignment))
    ledger.charge("assignment", "verifier_call")
    if not validated:
        instance.__post_init__(charge=ledger.charge)
    if type(assignment) is not tuple or len(assignment) != len(instance.option_domains):
        return False
    for i, value in enumerate(assignment):
        ledger.charge("assignment", "tuple_inspect")
        if type(value) is not int or not 0 <= value < instance.option_domains[i]:
            return False
    for i, value in instance.request_pins:
        ledger.charge("assignment", "tuple_inspect")
        if assignment[i] != value:
            return False
    for table in instance.hard_tables:
        ledger.charge("assignment", "index_op", len(table.scope))
        row = tuple(assignment[i] for i in table.scope)
        for ban in table.forbidden_tuples:
            ledger.charge("assignment", "tuple_inspect")
            if row == ban:
                return False
    return True


def _charged_items(ledger, phase, op, items):
    """Batch paid scans. Near a cap stop just before the first unpaid item."""
    if not items:
        return items
    if ledger.effective_remaining >= len(items):
        ledger.charge(phase, op, len(items))
        return items

    def partial():
        for item in items:
            ledger.charge(phase, op)
            yield item

    return partial()


def _cdcl(instance, ledger, *, use_derived_coordinate=False, advice_scope=()):
    """Positive-phase, occurrence-activity, two-watch CDCL with first UIP.

    Clause IDs are one-based throughout. Resolution visits the implication
    graph backwards. Reversing the used reasons gives a forward unit proof
    under precisely the negation of the learned clause, even at level zero.
    """
    if type(use_derived_coordinate) is not bool:
        raise ValueError("expected a Boolean coordinate")
    cnf = _translation(instance, ledger)
    base, n = cnf["clauses"], cnf["num_vars"]
    # Same decision key and debits as generator.probe_mcfg_cdcl, extended
    # to SAT models and unit clauses. No knowledge of the root's truth is
    # available when deciding which search to run.
    ledger.charge("inference", "param_op")
    priority = None
    if use_derived_coordinate:
        ledger.charge("binary graph", "index_op", len(instance.option_domains))
        degree = [set() for _ in instance.option_domains]
        for table in instance.hard_tables:
            ledger.charge("binary graph", "tuple_inspect")
            if len(table.scope) == 2:
                ledger.charge("binary graph", "index_op", 2)
                i, j = table.scope
                degree[i].add(j)
                degree[j].add(i)
        ledger.charge("coordinate", "map_check", n)
        priority = [0] + [len(degree[i]) for i, _ in cnf["var_id"]]
    elif advice_scope:
        ledger.charge("advice priority", "map_check", n)
        priority = [0] + [int(i in advice_scope) for i, _ in cnf["var_id"]]

    def decision_key(var):
        return activity[var] if priority is None else (priority[var], activity[var])

    watches = defaultdict(dict)
    rows, steps, trail = [None], [], []
    activity, value, depth, reason = ([0] * (n + 1) for _ in range(4))
    level = head = 0

    def install(clause, *, precharged=False):
        cid = len(rows)
        if not precharged:
            ledger.charge("install", "index_op")
        scanned = clause if precharged else _charged_items(ledger, "install", "literal_inspect", clause)
        installed = []
        rows.append(installed)
        for pos, lit in enumerate(scanned):
            installed.append(lit)
            activity[abs(lit)] += 1
            if pos < 2 and len(clause) >= 2:
                watches[lit][cid] = None
        return cid

    def push(lit, cause):
        if cause:
            ledger.charge("propagate", "clause_propagate")
        v = abs(lit)
        value[v], depth[v], reason[v] = lit, level, cause
        trail.append(lit)

    def propagate():
        nonlocal head
        while head < len(trail):
            ledger.charge("propagate", "literal_inspect")
            false = -trail[head]
            head += 1
            pending = _charged_items(ledger, "watch index", "index_op", watches[false])
            for cid in tuple(pending):
                row = rows[cid]
                ledger.charge("watch", "literal_inspect")
                first = row[0]
                ledger.charge("watch", "literal_inspect")
                second = row[1]
                if first == false:
                    row[0], row[1] = second, first
                other = second if first == false else first
                if value[abs(other)] == other:
                    continue
                for pos in range(2, len(row)):
                    ledger.charge("watch", "literal_inspect")
                    lit = row[pos]
                    if value[abs(lit)] != -lit:
                        row[1], row[pos] = lit, false
                        del watches[false][cid]
                        watches[lit][cid] = None
                        break
                else:
                    if value[abs(other)]:
                        return cid
                    push(other, cid)
        return None

    def selected(i, d):
        for v in range(d):
            ledger.charge("assignment", "index_op")
            if value[cnf["var_id"][i, v]] > 0:
                return v
        raise AssertionError("empty one-hot domain")

    conflict = None
    literals = sum(map(len, base))
    precharged = ledger.effective_remaining >= len(base) + literals
    if precharged:
        ledger.charge("install", "index_op", len(base))
        ledger.charge("install", "literal_inspect", literals)
    for clause in base:
        cid = install(clause, precharged=precharged)
        if len(clause) == 1 and not conflict:
            ledger.charge("unit", "literal_inspect")
            lit = clause[0]
            if value[abs(lit)] == -lit:
                conflict = cid
            elif not value[abs(lit)]:
                push(lit, cid)

    while True:
        conflict = conflict or propagate()
        if not conflict:
            candidates = _charged_items(ledger, "decision", "index_op", range(1, n + 1))
            free = [v for v in candidates if not value[v]]
            if not free:
                assignment = tuple(selected(i, d) for i, d in enumerate(instance.option_domains))
                if not _assignment_ok(instance, assignment, ledger, validated=True):
                    raise AssertionError("CDCL assignment failed typed verification")
                return True, assignment
            level += 1
            push(max(_charged_items(ledger, "decision", "index_op", free),
                     key=decision_key), None)
            continue

        ledger.charge("analyze", "conflict_analyze")
        cut = set(_charged_items(ledger, "analyze", "literal_inspect", rows[conflict]))
        hints = [conflict]
        for pivot in reversed(trail):
            ledger.charge("reverse trail", "conflict_analyze")
            if -pivot not in cut:
                continue
            here = depth[abs(pivot)]
            if here:
                if here < level:
                    continue
                scan = _charged_items(ledger, "cut", "literal_inspect", cut)
                if sum(depth[abs(lit)] == level for lit in scan) == 1:
                    continue
            cause = reason[abs(pivot)]
            ledger.charge("resolve", "conflict_analyze")
            hints.append(cause)
            cut.remove(-pivot)
            reason_row = _charged_items(ledger, "resolve", "literal_inspect", rows[cause])
            cut.update(lit for lit in reason_row if lit != pivot)

        learned = tuple(sorted(_charged_items(ledger, "learn", "literal_inspect", cut),
                               key=lambda lit: (-depth[abs(lit)], abs(lit))))
        _symbols(ledger, 1 + len(learned) + len(hints))
        steps.append((len(rows), learned, tuple(reversed(hints))))
        if not learned:
            ledger.charge("proof index", "index_op", len(steps))
            proof = tuple(steps)
            valid, error = verifiers.verify_positive_rup_lrat(n, base, proof, charge=ledger.charge)
            if not valid:
                raise AssertionError(f"CDCL proof failed independent replay: {error}")
            return False, proof

        if len(learned) > 1:
            ledger.charge("backjump", "literal_inspect")
        level = depth[abs(learned[1])] if len(learned) > 1 else 0
        while trail:
            ledger.charge("backtrack", "literal_inspect")
            if depth[abs(trail[-1])] <= level:
                break
            ledger.charge("backtrack", "replay_step")
            value[abs(trail.pop())] = 0
        head = len(trail)
        ledger.charge("asserting", "literal_inspect")
        push(learned[0], install(learned))
        conflict = None


def solve_mcfg_direct_cdcl(instance: MCFGInstance, ledger: MeteredLedger, *,
                           use_derived_coordinate: bool = False, namespace: str = "fixture") -> dict:
    _fixture(namespace)
    ledger = _terminal_ledger(ledger)
    return _attempt(instance, ledger, lambda: _cdcl(
        instance, ledger, use_derived_coordinate=use_derived_coordinate))


def _local_rows(root, indices, ledger):
    """Meter the induced problem lazily. A counterexample stops the product."""
    if indices or root.request_pins:
        ledger.charge("local index", "index_op", len(indices) + len(root.request_pins))
    pins = dict(root.request_pins)
    domains = [(pins[i],) if i in pins else range(root.option_domains[i]) for i in indices]
    rules = []
    for table in root.hard_tables:
        ledger.charge("local scope", "index_op", len(table.scope))
        if set(table.scope).issubset(indices):
            if table.forbidden_tuples:
                ledger.charge("local bans", "tuple_inspect", len(table.forbidden_tuples))
            rules.append((table.scope, set(table.forbidden_tuples)))
    for row in product(*domains):
        ledger.charge("local product", "tuple_inspect")
        assignment = dict(zip(indices, row, strict=True))
        for scope, bans in rules:
            ledger.charge("local lookup", "tuple_inspect")
            if tuple(assignment[i] for i in scope) in bans:
                break
        else:
            yield assignment


def _twins(root, support, ledger):
    """Recompute incidence *after* restriction, on already validated rows."""
    ledger.charge("twin index", "index_op", sum(root.option_domains[i] for i in support))
    incidence = {i: [[] for _ in range(root.option_domains[i])] for i in support}
    for i, value in root.request_pins:
        ledger.charge("twin incidence", "tuple_inspect")
        if i in incidence:
            incidence[i][value].append(("pin",))
    tables = []
    for table in root.hard_tables:
        ledger.charge("twin scope", "index_op", len(table.scope))
        if set(table.scope) <= incidence.keys():
            tables.append(table)
            for row in table.forbidden_tuples:
                ledger.charge("twin incidence", "tuple_inspect", len(table.scope))
                for pos, i in enumerate(table.scope):
                    incidence[i][row[pos]].append((table.table_id, row[:pos] + row[pos + 1:]))
    labels = {}
    for i, option in incidence.items():
        ledger.charge("twin classes", "map_check", len(option))
        classes = {}
        labels[i] = tuple(classes.setdefault(tuple(rows), len(classes)) for rows in option)
    return labels, tables


def _face_cnf(root, support, ledger):
    labels, tables = _twins(root, support, ledger)
    ledger.charge("face index", "index_op", len(support) + len(root.request_pins))
    index = {i: j for j, i in enumerate(support)}
    widths = tuple(len(set(labels[i])) for i in support)
    pins = tuple((index[i], labels[i][v]) for i, v in root.request_pins if i in index)
    rules = []
    for table in tables:
        ledger.charge("face labels", "map_check", len(table.scope) * (1 + len(table.forbidden_tuples)))
        scope = tuple(index[i] for i in table.scope)
        rows = {tuple(labels[i][v] for i, v in zip(table.scope, row, strict=True))
                for row in table.forbidden_tuples}
        rules.append((scope, rows))
    _, clauses = verifiers._encode_rules(widths, pins, rules, charge=ledger.charge)
    ledger.charge("face sets", "literal_inspect", sum(map(len, clauses)))
    return widths, frozenset(map(frozenset, clauses))


def _quotient_error(source, target, options, maps, ledger):
    """Stage the #2A quotient checks so no later phase can bill a rejected map."""
    n, m = len(target.option_domains), len(source.option_domains)
    ledger.charge("quotient", "map_check", n)
    if (type(options) is not tuple or type(maps) is not tuple or len(options) != n or len(maps) != n
            or any(type(i) is not int for i in options) or set(options) != set(range(m))):
        return "OPTION_MAP"
    ledger.charge("quotient", "map_check", 1 + len(target.visible_options))
    if {options[i] for i in target.visible_options} != set(source.visible_options):
        return "VISIBLE_INTERFACE"
    fibers = [[] for _ in range(m)]
    for i, (j, values) in enumerate(zip(options, maps)):
        ledger.charge("quotient", "map_check", target.option_domains[i])
        if (type(values) is not tuple or len(values) != target.option_domains[i]
                or any(type(v) is not int or not 0 <= v < source.option_domains[j] for v in values)
                or len(set(values)) < 2):
            return "VALUE_MAP"
        fibers[j].append(i)

    src, _ = _twins(source, range(m), ledger)
    tgt, _ = _twins(target, range(n), ledger)
    strict_pair = False
    for i, values in enumerate(maps):
        for a, b in combinations(range(len(values)), 2):
            ledger.charge("twin separation", "map_check")
            if values[a] == values[b] and tgt[i][a] != tgt[i][b]:
                strict_pair = True
                break
        if strict_pair:
            break
    if not strict_pair:
        return verifiers._TRIVIAL_CFG
    ledger.charge("containment", "map_check", n + m)
    sizes = Counter(len(set(labels)) for labels in src.values())
    widths = tuple(len(set(labels)) for labels in tgt.values())
    if sizes <= Counter(widths):
        for indices in combinations(range(n), m):
            ledger.charge("containment", "map_check", m)
            if (Counter(widths[i] for i in indices) == sizes
                    and (m == n or next(_local_rows(target, indices, ledger), None) is None)):
                return verifiers._TRIVIAL_CFG

    for fiber in fibers:
        supported = False
        for row in _local_rows(target, fiber, ledger):
            ledger.charge("fiber", "map_check", len(fiber))
            if len({maps[i][row[i]] for i in fiber}) != 1:
                return "FIBER_DISAGREEMENT"
            supported = True
        if not supported:
            return "EMPTY_FIBER"
    ledger.charge("source scope", "index_op", 1 + len(source.request_pins) + len(source.hard_tables))
    pins = dict(source.request_pins)
    scopes = {(i,) for i in pins} | {t.scope for t in source.hard_tables}
    strict = False
    for scope in sorted(scopes):
        ledger.charge("fiber", "index_op", len(scope))
        indices = tuple(i for j in scope for i in fibers[j])
        if len(indices) == n:
            return "GLOBAL_SCOPE"
        representatives = tuple(fibers[j][0] for j in scope)
        bans = set()
        for table in source.hard_tables:
            ledger.charge("source scope", "index_op")
            if table.scope == scope and table.forbidden_tuples:
                ledger.charge("source bans", "tuple_inspect", len(table.forbidden_tuples))
                bans.update(table.forbidden_tuples)
        images = set()
        for row in _local_rows(target, indices, ledger):
            ledger.charge("fiber", "map_check", len(scope))
            image = tuple(maps[i][row[i]] for i in representatives)
            if image in bans or any(j in pins and pins[j] != v for j, v in zip(scope, image)):
                return "LOCAL_IMPLICATION"
            ledger.charge("local image", "map_check", len(scope))
            images.add(tuple(src[j][v] for j, v in zip(scope, image)))
        if not images:
            return "EMPTY_LOCAL_SUPPORT"
        if not strict:
            for row in _local_rows(source, scope, ledger):
                ledger.charge("strict gap", "map_check", len(scope))
                if tuple(src[j][row[j]] for j in scope) not in images:
                    strict = True
                    break
    if not strict:
        return verifiers._TRIVIAL_CFG
    core = tuple(range(m))
    for i in reversed(core):
        ledger.charge("restriction", "index_op", len(core))
        smaller = tuple(j for j in core if j != i)
        if next(_local_rows(source, smaller, ledger), None) is None:
            core = smaller
    widths, source_cnf = _face_cnf(source, core, ledger)
    for support in product(*(fibers[i] for i in core)):
        if next(_local_rows(target, support, ledger), None) is not None:
            continue
        sizes, target_cnf = _face_cnf(target, support, ledger)
        ledger.charge("restriction", "map_check", len(source_cnf) + len(core))
        if source_cnf <= target_cnf or sorted(widths) == sorted(sizes):
            return verifiers._TRIVIAL_CFG
    return None


def _verify_quotient(args, ledger, *, supplied):
    ledger.charge("quotient", "verifier_call")
    source, target = args["source"], args["target"]
    src, tgt = _translation(source, ledger), _translation(target, ledger)
    reason = _quotient_error(source, target, args["option_map"], args["value_maps"], ledger)
    if reason:
        return False, reason
    original = args["source_cnf_clauses"]
    if type(original) is not tuple or len(original) != len(src["clauses"]):
        return False, "SOURCE_CNF"
    for row, expected in zip(original, src["clauses"]):
        if type(row) is not tuple or len(row) != len(expected):
            return False, "SOURCE_CNF"
        for lit, value in zip(row, expected):
            ledger.charge("source CNF binding", "literal_inspect")
            if type(lit) is not int or lit != value:
                return False, "SOURCE_CNF"
    for side, cnf in (("source", src), ("target", tgt)):
        steps = args[side + "_lrat_steps"]
        if supplied and type(steps) is tuple:
            for step in steps:
                if (type(step) is not tuple or len(step) != 3 or type(step[1]) is not tuple
                        or type(step[2]) is not tuple):
                    return False, f"{side.upper()}_STEP"
                _symbols(ledger, 1 + len(step[1]) + len(step[2]))
        valid, reason = verifiers.verify_positive_rup_lrat(
            cnf["num_vars"], cnf["clauses"], steps, charge=ledger.charge)
        if not valid:
            return False, f"{side.upper()}_{reason}"
    return True, "OK"


def _bill_fsm_reachability(instance, ledger, phase, *, witness=None):
    # External reachability runs a validation on entry and again on
    # certificate replay. Reserve a full closure for early-exit traces.
    n = len(instance.transitions)
    initials = len(instance.init_states)
    bad = len(instance.bad_states) if witness is None else 1
    expanded, popped, replay = n, n, 6 * n
    if witness is not None and initials == 1:
        # A named successor of the unique start is dequeued within the
        # first four children. Its shortest replay uses at most one edge.
        ledger.charge(phase, "table_transition", 4)
        if witness in instance.transitions[instance.init_states[0]]:
            expanded, popped, replay = 4, 5, 2
    ledger.charge(phase, "table_transition", 2 * 4 * n + 4 * expanded)
    ledger.charge(phase, "tuple_inspect",
                  2 * (initials + bad + len(instance.observables)))
    ledger.charge(phase, "index_op", popped + initials + bad)
    ledger.charge(phase, "replay_step", replay)
    ledger.charge(phase, "verifier_call", 2)


def _reachable(target, ledger, *, close_counterexample=False):
    """The contrary graph is closed in a separate, prepaid pass ignoring bad states."""
    phase = "counterexample closure" if close_counterexample else "target reachability"
    ledger.charge(phase, "index_op", len(target.init_states))
    reached = set(target.init_states)
    queue = deque(target.init_states)
    while queue:
        ledger.charge(phase, "index_op")
        state = queue.popleft()
        if not close_counterexample and state in target.bad_states:
            ledger.charge("counterexample closure", "verifier_call")
            return _reachable(target, ledger, close_counterexample=True)
        ledger.charge(phase, "table_transition", 4)
        for successor in target.transitions[state]:
            if successor not in reached:
                reached.add(successor)
                queue.append(successor)
    return reached


def _verify_simulation(args, ledger):
    ledger.charge("simulation", "verifier_call")
    source, target = args["source"], args["target"]
    _validate_fsm(source, ledger)
    _validate_fsm(target, ledger)
    denial = args["direction"] == "TARGET_IMPLIES_SOURCE"
    if not denial and args["direction"] != "SOURCE_IMPLIES_TARGET":
        return False, "DIRECTION"
    domain, codomain = (target, source) if denial else (source, target)
    mapping = args["state_map"]
    n = len(domain.transitions)
    ledger.charge("simulation", "map_check", n)
    if (type(mapping) is not tuple or len(mapping) != n
            or any(type(s) is not int or not 0 <= s < len(codomain.transitions) for s in mapping)):
        return False, "MAP_DOMAIN"
    ledger.charge("affine map", "map_check", domain.state_bits + n - 1)
    if not verifiers._affine_state_map(mapping, domain.state_bits):
        return False, verifiers._TRIVIAL_FSM
    if domain.observables != codomain.observables:
        return False, "OBSERVABLE_INTERFACE"
    mask = sum(1 << i for i in domain.observables)
    if denial:
        ledger.charge("target reachability", "verifier_call")
        reached = _reachable(target, ledger)
        ledger.charge("reachable images", "map_check", 2 * len(reached))
        if ((len(reached) >= 2 and len({mapping[s] for s in reached}) <= 1)
                or any((s ^ mapping[s]) & mask for s in reached)):
            return False, verifiers._TRIVIAL_FSM
    ledger.charge("images", "map_check", n)
    if len(set(mapping)) < 2:
        return False, "VACUOUS_MAP"
    ledger.charge("safe images", "map_check", n + len(domain.bad_states))
    bad = set(domain.bad_states)
    if n - len(bad) > 1 and len({v for s, v in enumerate(mapping) if s not in bad}) == 1:
        return False, verifiers._TRIVIAL_FSM
    for state, image in enumerate(mapping):
        ledger.charge("simulation", "map_check", 2)
        if (state ^ image) & mask:
            return False, "OBSERVABLE"
        if state in domain.init_states and image not in codomain.init_states:
            return False, "INIT"
        for symbol in range(4):
            ledger.charge("simulation", "table_transition", 2)
            ledger.charge("simulation", "map_check")
            if mapping[domain.transitions[state][symbol]] != codomain.transitions[image][symbol]:
                return False, "STEP"
        ledger.charge("simulation", "map_check")
        if state in bad and image not in codomain.bad_states:
            return False, "BAD"
    if (n == len(codomain.transitions) and len(domain.init_states) == len(codomain.init_states)
            and len(bad) == len(codomain.bad_states)):
        return False, verifiers._TRIVIAL_FSM
    sat, proof = _fsm_bfs(source, ledger)
    if denial:
        if sat:
            return False, "SOURCE_NOT_DENIED"
        ledger.charge("pullback", "map_check", n)
        pulled = frozenset(s for s, image in enumerate(mapping) if image in proof)
        if not _check_invariant(target, pulled, ledger, validated=True):
            return False, "PULLBACK"
    else:
        if not sat:
            return False, "SOURCE_NO_WITNESS"
        state, inputs = proof
        ledger.charge("target witness", "map_check")
        ledger.charge("target witness", "verifier_call")
        ledger.charge("target witness", "table_transition", 4 * len(target.transitions))
        ledger.charge("target witness", "replay_step", 1 + len(inputs))
        if not verify_mfsm_trace(target, mapping[state], inputs):
            return False, "TARGET_WITNESS"
    return True, "OK"


def verify_metered_transport(args, ledger, *, supplied=True):
    """Fail at the first invalid stage. Never reserve replay for a rejected map."""
    ledger.charge("binding", "verifier_call")
    ledger.charge("binding", "dep_check", 2)
    reason = verifiers._map_error(args["source"], args["source_version"],
                                  args["expected_source_version"], args.get("map_depends_on_answer", False))
    if reason:
        return False, reason
    if type(args["target"]) is MFSMInstance:
        return _verify_simulation(args, ledger)
    return _verify_quotient(args, ledger, supplied=supplied)


def verify_metered_enlargement(claim, ledger, *, transport_events=None):
    """Prepay the full logical domains for O1–O5, including nested checks."""
    instance, witnesses = claim["instance"], claim["witnesses"]
    fsm = type(instance) is MFSMInstance
    width = instance.state_bits if fsm else len(instance.option_domains)
    support = claim.get("derived_scope") or tuple(range(width))
    scopes = width + comb(width, 2)
    size = 1 << width
    ledger.charge("O1-O5", "verifier_call")
    ledger.charge("O1 preservation", "tuple_inspect", size * (1 + len(claim["old_items"])))
    ledger.charge("O2 exclusion", "map_check", scopes * size)
    ledger.charge("O3 coordinate", "map_check", size * len(support))
    ledger.charge("O4 protected", "tuple_inspect", 1 + len(claim["protected_core"]))
    ledger.charge("O5 witnesses", "map_check", scopes + width * len(witnesses))
    if fsm:
        # Submit each witness state, the excluded state and the protected core.
        _symbols(ledger, len(witnesses) + 1 + len(claim["protected_core"]))
        _bill_fsm_reachability(instance, ledger, "O3 reachability")
        ledger.charge("O3 invariant", "verifier_call")
        ledger.charge("O3 invariant", "table_transition", 8 * size)
        ledger.charge("O3 invariant", "replay_step", 6 * size)
        # Each witness constructs a typed singleton predicate and executes
        # its own independent reachability query and certificate replay.
        for witness in witnesses.values():
            ledger.charge("O5 predicate", "table_transition", 4 * size)
            _bill_fsm_reachability(instance, ledger, "O5 reachability", witness=witness)
    else:
        quotient = claim["quotient"]
        # Faces carry a presence mask and the values at each present option.
        _symbols(ledger, width * (1 + len(claim["protected_core"]))
                 + sum(len(mask) + len(values) for mask, values in witnesses.values()))
        # The frozen O3 checker independently reruns the very same quotient.
        # Prepay its checked primitive schedule, without issuing the source or
        # target symbols a second time. Never debit a skipped proof on refusal.
        if transport_events is None:
            begin = len(ledger.events)
            valid, reason = verify_metered_transport(quotient, ledger)
            if not valid:
                return False, reason
            transport_events = ledger.events[begin:]
        if (len(witnesses) == scopes and claim["protected_core"]
                and claim["old_items"] == claim["preserved_items"]):
            for event in transport_events:
                if event.op != "proof_symbol":
                    ledger.charge(event.phase, event.op, event.count, detail=event.detail)
        domains = instance.option_domains
        choices = prod(domains)
        ledger.charge("O3 obstruction", "tuple_inspect",
                      prod(domains[i] for i in support) + sum(choices // domains[i] for i in support))
        source_domains = quotient["source"].option_domains
        ledger.charge("O2 injection", "tuple_inspect", sum(prod(source_domains) // d for d in source_domains))
        # One deletion witness per core coordinate plus all submitted faces.
        # Each is checked on both the active subinstance and the full root.
        faces = len(support) + len(witnesses)
        ledger.charge("O5 face", "verifier_call", 2 * faces)
        rows = sum(len(t.forbidden_tuples) for t in instance.hard_tables)
        ledger.charge("O5 face", "tuple_inspect", faces * (3 * width + 5 * rows))
    return verify_enlargement_o1_o5(**claim)


def _simulation(args, ledger, invariant):
    source, target = args["source"], args["target"]
    mapping = args["state_map"]
    if args["direction"] != "TARGET_IMPLIES_SOURCE":
        raise _Refused("DIRECTION")
    if invariant is None:
        sat, invariant = _fsm_bfs(source, ledger)
        if sat:
            raise _Refused("SOURCE_NOT_DENIED")
    else:
        if type(invariant) not in (frozenset, tuple) or not invariant:
            raise _Refused("SOURCE_INVARIANT")
        _symbols(ledger, len(invariant))
        invariant = frozenset(invariant)
        if not _check_invariant(source, invariant, ledger):
            raise _Refused("SOURCE_INVARIANT")

    valid, reason = verify_metered_transport(args, ledger)
    if not valid:
        raise _Refused(reason)
    ledger.charge("pullback", "map_check", len(mapping))
    pulled = frozenset(s for s, image in enumerate(mapping) if image in invariant)
    _symbols(ledger, len(pulled))
    if not _check_invariant(target, pulled, ledger):
        raise _Refused("PULLBACK")
    return False, pulled


_LIFT_FIELDS = ("source", "target", "source_lrat_steps", "option_map", "value_maps")


def _check_lift_inputs(args):
    if "target_lrat_steps" in args:
        raise ValueError("precomputed target proof forbidden on solver path")
    if (not set(_LIFT_FIELDS).issubset(args)
            or set(args).difference(_LIFT_FIELDS, ("source_version", "expected_source_version"))):
        raise ValueError("expected five transfer inputs and optional version labels")


def _lift_transport(args, ledger):
    _check_lift_inputs(args)
    inputs = {k: args[k] for k in _LIFT_FIELDS}
    source = inputs["source"]
    if "source_version" in args or "expected_source_version" in args:
        ledger.charge("binding", "dep_check", 2)
        version = args.get("source_version", source.version_tag)
        expected = args.get("expected_source_version", source.version_tag)
        if verifiers._map_error(source, version, expected, False):
            raise _Refused("STALE")
    try:
        lifted = generator.lift_mcfg_transfer_proof(**inputs, namespace="fixture", charge=ledger.charge)
    except ValueError as exc:
        raise _Refused(str(exc)) from exc

    # Rebuild and replay both *original* roots independently. The lifting
    # algorithm already checked the typed projection and non-twin witnesses.
    # Each issued proof symbol is paid once, even when the proof is replayed.
    for side, proof in (("source", inputs["source_lrat_steps"]),
                        ("target", lifted["target_lrat_steps"])):
        cnf = _translation(inputs[side], ledger)
        valid, reason = verifiers.verify_positive_rup_lrat(
            cnf["num_vars"], cnf["clauses"], proof, charge=ledger.charge)
        if not valid:
            raise _Refused(f"{side.upper()}_{reason}")
    return False, lifted["target_lrat_steps"]


def solve_with_certified_transport(bundle: dict, ledger: MeteredLedger, *,
                                   source_invariant=None, namespace: str = "fixture") -> dict:
    """Construct the target certificate before submitting it for independent replay."""
    _fixture(namespace)
    if "target_lrat_steps" in bundle or "target_lrat_steps" in bundle.get("transport", {}):
        raise ValueError("precomputed target proof forbidden on solver path")
    target = bundle["target"]
    ledger = _terminal_ledger(ledger)
    if type(target) is MCFGInstance:
        _check_lift_inputs(bundle)
        if source_invariant is not None:
            raise ValueError("unexpected invariant for M-CFG")
        return _attempt(target, ledger, lambda: _lift_transport(bundle, ledger))
    return _attempt(target, ledger, lambda: _simulation(bundle, ledger, source_invariant))


_MANIFEST = spec.build_comparison_manifest()
_FULL = _MANIFEST["aligned_paid_descendant"]


def _policy_id(arm):
    # Keep the experimental mask solely on the outer manifest cell.
    key = arm["cell_id"]
    return key.rsplit("|", 1)[0] if arm["structurally_invariant_with"] else key


_POLICY_ARMS = {_policy_id(arm): arm for arm in _MANIFEST["arms"].values()}


@dataclass(frozen=True, slots=True)
class ProjectedColdPolicy:
    policy_id: str
    prior_mode: str
    representation_mode: str
    use_derived_coordinate: bool
    routing_weight: Fraction
    background_version: str

    def __post_init__(self):
        for key in ("policy_id", "prior_mode", "representation_mode", "background_version"):
            spec._require_canonical_str(getattr(self, key), key)
        arm = _MANIFEST["arms"].get(self.policy_id) or _POLICY_ARMS.get(self.policy_id)
        if (type(self.use_derived_coordinate) is not bool or type(self.routing_weight) is not Fraction
                or self.prior_mode not in spec.PRIOR_CONDITIONS
                or self.representation_mode not in spec.REPRESENTATION_CONDITIONS
                or arm is None or self.prior_mode != arm["prior"]
                or self.representation_mode != arm["representation"]
                or self.background_version != spec.Q2_SCHEMA_VERSION
                or not -10 <= self.routing_weight <= 10 or self.routing_weight.denominator > 10_000
                or (self.use_derived_coordinate and self.representation_mode in ("Fixed-Old", "Failed-Sham"))):
            raise ValueError("invalid projected parameters")


def project_cold_policy(fit_artifact: dict, *, namespace: str = "fixture") -> ProjectedColdPolicy:
    """Reject extra channels, including nested containers and mutable numeric proxies."""
    _fixture(namespace)
    names = {f.name for f in fields(ProjectedColdPolicy)}
    if (type(fit_artifact) is not dict or set(fit_artifact) != names
            or any(type(k) is not str for k in fit_artifact)):
        raise ValueError("only the six frozen deployment fields may cross the seal")
    return ProjectedColdPolicy(**fit_artifact)


class ArchiveAccessViolation(PermissionError):
    """No archive or replay capability is installed at deployment."""


@dataclass(frozen=True, slots=True)
class SealedColdDeployment:
    policy: ProjectedColdPolicy

    def __post_init__(self):
        if type(self.policy) is not ProjectedColdPolicy:
            raise ValueError("cold deployment requires a projection")
        self.policy.__post_init__()

    def query_archive(self, *args, **kwargs):
        raise ArchiveAccessViolation("training archive unavailable at cold Eval")

    def replay_cache(self, *args, **kwargs):
        raise ArchiveAccessViolation("replay cache unavailable at cold Eval")

    def evaluate(self, root, ledger, *, offer=None, namespace="fixture"):
        """Cold capabilities are exactly the projected policy and a single blind client."""
        _fixture(namespace)
        ledger = _terminal_ledger(ledger)
        policy = self.policy
        fsm = type(root) is MFSMInstance
        if policy.policy_id == "Direct Proof-First":
            direct = solve_mfsm_direct_bfs if fsm else solve_mcfg_direct_cdcl
            return direct(root, ledger)

        advice = {}
        reused = False

        def solve():
            nonlocal reused
            if offer is not None:
                advice.update(_assess_offer(root, offer, ledger))
            if policy.policy_id == "P000":
                if advice.get("valid") or offer is None:
                    # The verified relation selects a reusable search template.
                    # A stream can try the frozen template without a prior.
                    if fsm:
                        candidate = _fsm_template(root, ledger)
                    elif offer is None:
                        candidate = _cycle_candidate(root, ledger)
                    else:
                        candidate = _cdcl(root, ledger, advice_scope=root.hard_tables[0].scope)
                    if candidate is not None:
                        reused = True
                        return candidate
            elif policy.use_derived_coordinate:
                if not fsm:
                    return _cdcl(root, ledger, use_derived_coordinate=True)
                candidate = _parity_candidate(root, ledger)
                if candidate is not None:
                    return candidate
            elif (policy.policy_id in ("Local-CEGIS", "CTMR-Style", "Trinity-Routing", "Local-Only")
                  or (policy.policy_id in ("Flat-Strong", "Dream-RSI-Replay", "D1-Only",
                                           "Cache-Equality", "Cache-Containment", "Cache-Incremental")
                      and policy.routing_weight > 0)):
                candidate = _local_candidate(root, ledger, policy.policy_id)
                if candidate is not None:
                    return candidate
            if fsm:
                ledger.charge("inference", "param_op")
                return _fsm_bfs(root, ledger)
            return _cdcl(root, ledger)

        return dict(_attempt(root, ledger, solve), advice=advice, reuse_verified=reused)


def _assess_offer(root, offer, ledger):
    """Replay both rows. A narrower guard cannot settle the original problem."""
    ledger.charge("offer", "param_op", detail="PRIOR" if offer else "NULL_PRIOR")
    if type(offer) is not tuple or len(offer) not in (0, 2):
        raise ValueError("expected one blind pair or a null offer")
    good, bad, refutations = [], [], []

    def actual(point):
        if type(root) is MFSMInstance:
            ledger.charge("advice", "table_transition")
            return root.transitions[point[0]][point[1]]
        table = root.hard_tables[0]
        for row in table.forbidden_tuples:
            ledger.charge("advice", "tuple_inspect")
            if point == row:
                return True
        return False

    for row in offer:
        point, claimed = row
        value = actual(point)
        if type(value) is not type(claimed):
            raise ValueError("ill-typed advice")
        if value == claimed:
            good.append(row)
        else:
            bad.append(row)
            refutations.append((point, claimed, value))
    if bad:
        ledger.charge("quarantine", "invalidation_op", len(bad))
    repaired = bool(good and bad)
    core = tuple(point for point, _ in good)
    guard = tuple(core) if repaired else ()
    if repaired:
        ledger.charge("repair", "map_check", len(offer))
        if not all(p in guard for p in core) or any(p in guard for p, _ in bad):
            raise ValueError("repair must preserve the core and exclude the refuted point")
        ledger.charge("repair", "verifier_call")
        if any(actual(p) != claimed for p, claimed in good):
            raise AssertionError("failed protected core replay")
    return dict(accepted=tuple(good), refuted=tuple(bad), refutations=tuple(refutations),
                repaired=repaired, quarantined=bool(bad and not good), valid=bool(good and not bad),
                paid_null=not offer, protected_core=core, guard=guard, core_covered=repaired,
                repair_claim_id=root.instance_id + "/repair" if repaired else None,
                regression_replayed=repaired, silent_weakening=False)


def fit_paid_replies(receipts: tuple[PaidProbeReceipt, ...], ledger: MeteredLedger, *,
                     guard_events: tuple[TraceEvent, ...], policy_id=_FULL, prior_mode="Aligned",
                     representation_mode="Paid-Enlarged", namespace="fixture"):
    """Authenticate each vote on the issuing ledger before semantic deduplication."""
    _fixture(namespace)
    if type(receipts) is not tuple or type(guard_events) is not tuple:
        raise ValueError("expected a sealed paid history")
    events = {}
    for event in guard_events:
        if type(event) is not TraceEvent:
            raise ValueError("expected guard events")
        if event.action.op == "REQUEST_PROBE" and event.charged == 2:
            digest = spec.canonical_sha256(event)
            if digest in events:
                raise ValueError("duplicate purchase event")
            events[digest] = event
    votes, purchases = {}, set()
    for receipt in receipts:
        if type(receipt) is not PaidProbeReceipt:
            raise ValueError("unauthenticated paid probe")
        receipt.__post_init__()
        ledger.charge("fit", "fit_op")
        key = receipt.trace_event_sha256
        event = events.get(key)
        pair = (receipt.semantic_source_digest, receipt.semantic_target_digest)
        binding = ledger.paid_probes.get(key)
        if (event is None or event.observation is None or event.evidence_id is not None
                or event.action.probe_slot != event.observation.probe_slot
                or receipt.menu_id != receipt.episode_id or not binding
                or binding[:3] != (receipt.episode_id, *pair)
                or receipt.o1_o5_verified is not (binding[3] and receipt.reply == "PRESERVED")
                or (receipt.reply != "ERASED" and event.observation.payload != receipt.reply)):
            raise ValueError("unbound paid receipt")
        ledger.charge("fit", "param_op")
        purchases.add(key)
        if receipt.reply in ("UNKNOWN", "ERASED"):
            continue
        if receipt.reply == "PRESERVED" and receipt.o1_o5_verified is not True:
            raise ValueError("unverified positive vote")
        if votes.setdefault(pair, receipt.reply) != receipt.reply:
            raise ValueError("contradictory verified votes")
    actual_probe_purchases = len(purchases)
    confirmed = sum(value == "PRESERVED" for value in votes.values())
    weight = Fraction(confirmed - sum(v == "COUNTEREXAMPLE" for v in votes.values()), 2)
    ledger.charge("projection", "param_op", 2)
    return project_cold_policy(dict(
        policy_id=policy_id, prior_mode=prior_mode, representation_mode=representation_mode,
        use_derived_coordinate=(actual_probe_purchases >= 2 and confirmed >= 2
                                and representation_mode in ("Paid-Enlarged", "Enlarged-From-Start")),
        routing_weight=weight, background_version=spec.Q2_SCHEMA_VERSION))


def _fsm_template(root, ledger):
    """Try a bit invariant or a one-step witness, checking the entire typed table once."""
    size = len(root.transitions)
    ledger.charge("template", "param_op")
    initial = root.init_states[0]
    ledger.charge("template", "table_transition", 2)
    successor, second = root.transitions[initial][:2]
    ledger.charge("template", "tuple_inspect", max(1, len(root.bad_states)))
    if successor in root.bad_states:
        _symbols(ledger, 2)
        _validate_fsm(root, ledger)
        ledger.charge("template", "verifier_call")
        ledger.charge("template", "replay_step", 2)
        if root.transitions[initial][0] in root.bad_states:
            return True, (initial, (0,))
        return None
    # Single-pass formation and validation of a proposed closed cut.
    ledger.charge("template", "param_op", size)
    mask = (size - 8) if second & 8 else 8
    cut = frozenset(i for i in range(size) if (i & mask).bit_count() % 2 == 0)
    _symbols(ledger, len(cut))
    ledger.charge("template", "verifier_call")
    ledger.charge("template", "tuple_inspect",
                  2 * (len(root.init_states) + len(root.bad_states)) + len(root.observables))
    spec._labels(instance_id=root.instance_id, version_tag=root.version_tag, family_id=root.family_id)
    spec._require_int(root.state_bits, 4, 8)
    spec._require_int(root.input_bits, 2, 2)
    spec._require_tuple(root.transitions, 1 << root.state_bits)
    spec._indices(root.init_states, size, ordered=True)
    spec._indices(root.bad_states, size, ordered=True)
    spec._indices(root.observables, root.state_bits, ordered=True)
    closed = cut.issuperset(root.init_states) and cut.isdisjoint(root.bad_states)
    for i, row in enumerate(root.transitions):
        spec._require_tuple(row, 4)
        ledger.charge("template", "table_transition", 4)
        for target in row:
            spec._require_int(target, 0, size - 1)
            if i in cut and target not in cut:
                closed = False
    return (False, cut) if closed else None


def _parity_candidate(root, ledger):
    ledger.charge("inference", "param_op")
    return _fsm_template(root, ledger)


def _local_candidate(root, ledger, policy_id):
    """Root-local candidates need no cross-client library or promoted coordinate."""
    if type(root) is MFSMInstance:
        if policy_id == "Trinity-Routing" and root.state_bits > 4:
            return None
        # Try the raw low half, refining a rejected candidate by exact search.
        states = 1 << (root.state_bits - 1)
        _symbols(ledger, states)
        invariant = frozenset(range(states))
        if _check_invariant(root, invariant, ledger):
            return False, invariant
    elif policy_id in ("Local-Only", "Local-CEGIS"):
        if _assignment_ok(root, root.defaults, ledger):
            return True, root.defaults
    elif policy_id in ("CTMR-Style", "Flat-Strong") or root.option_domains[:4] == (2,) * 4:
        return _cycle_candidate(root, ledger)
    return None


def _cycle_candidate(root, ledger):
    """Expand a four-edge Boolean cycle into a model or two checked unit lemmas.

    Every table and pin remains in the root. The template is only a search
    order and falls back to unrestricted CDCL on a failed applicability check.
    """
    ledger.charge("cycle", "index_op", 4)
    edges = root.hard_tables[:4]
    if root.option_domains[:4] != (2,) * 4 or len(edges) != 4:
        return None
    for i, edge in enumerate(edges):
        ledger.charge("cycle", "tuple_inspect", 2)
        if (edge.scope != (i, (i + 1) % 4) or len(edge.forbidden_tuples) != 2
                or tuple(a for a, _ in edge.forbidden_tuples) != (0, 1)):
            return None

    paths = []
    for start in (0, 1):
        row = list(root.defaults)
        row[0] = start
        for i, edge in enumerate(edges[:3]):
            ledger.charge("cycle", "tuple_inspect")
            row[i + 1] = 1 - edge.forbidden_tuples[row[i]][1]
        ledger.charge("cycle", "tuple_inspect")
        if edges[3].forbidden_tuples[row[3]][1] != start:
            if _assignment_ok(root, tuple(row), ledger):
                return True, tuple(row)
        else:
            paths.append(row)
    if len(paths) != 2:
        return None

    cnf = _translation(root, ledger)
    base = cnf["clauses"]
    first_ban = 1 + sum(1 + comb(d, 2) for d in root.option_domains) + len(root.request_pins)
    first_id = len(base) + 1
    steps = []
    for row in paths:
        # Under x0=start, follow the forbidden pair then the next ALO clause.
        hints = []
        for i in range(4):
            hints.append(first_ban + 2 * i + row[i])
            if i < 3:
                hints.append(1 + 2 * (i + 1))
        steps.append((first_id + len(steps), (-cnf["var_id"][0, row[0]],), tuple(hints)))
    steps.append((first_id + 2, (), (first_id, first_id + 1, 1)))
    proof = tuple(steps)
    _symbols(ledger, sum(1 + len(row) + len(hints) for _, row, hints in proof))
    valid, reason = verify_positive_rup_lrat(cnf["num_vars"], base, proof, charge=ledger.charge)
    if not valid:
        raise AssertionError(f"cycle proof failed replay: {reason}")
    return False, proof


def predict_cold_scores(policy: ProjectedColdPolicy, eval_roots: tuple, *,
                        namespace: str = "fixture") -> tuple[Fraction, ...]:
    """Verified individual net outcomes, before the common paid prefix share."""
    _fixture(namespace)
    deployment = SealedColdDeployment(policy)
    scores = []
    for root in eval_roots:
        ledger = MeteredLedger()
        result = deployment.evaluate(root, ledger)
        scores.append(Fraction(int(result["solved"])) - Fraction(_invoice(ledger)["spent_units"], 100_000))
    return tuple(scores)


def _invoice(ledger):
    events = ledger.events
    totals = reconstruct_and_verify_invoice(
        events, cap_units=ledger.cap_units, cap_symbols=ledger.cap_symbols)
    if (totals["spent_units"], totals["spent_symbols"]) != (ledger.spent_units, ledger.spent_symbols):
        raise AssertionError("invoice does not match ledger")
    return dict(totals, events=events)


def _check_mirrors(trace, events):
    expected = tuple((e.action.op, e.charged) for e in trace if e.charged)
    actual = tuple((e.detail, e.units) for e in events if e.op == "core_action_mirror")
    if expected != actual:
        raise AssertionError("divergent core debit")


def _bind_menu(menu, source, ledger):
    """Evaluator-side dependency closure. A routing location confers no authority."""
    tape, visible = menu["evaluator_sealed"], menu["learner_view"]
    args, target = tape["transport"], menu["target"]
    ledger.charge("binding", "dep_check", 6)
    if (source != menu["source"] or source != tape["source"] or source != args["source"]
            or target != args["target"] or target != tape["target"]
            or source.version_tag != args["source_version"] or args["expected_source_version"] != source.version_tag
            or source.version_tag != "v1" or target.version_tag != "v1"
            or args.get("map_depends_on_answer", False) is not False
            or menu["conditioning_signature"] != spec.canonical_sha256(menu["conditioning"])
            or visible["menu_id"] != menu["menu_id"] or visible["interface"] != generator._interface(target)
            or visible["alternatives"] != tuple((a["slot_id"], a["kind"]) for a in menu["alternatives"])
            or tuple(k for _, k in visible["alternatives"]) != ("routine", "derived")
            or visible["costs"] != (2, 2)):
        raise ValueError("unbound or stale menu dependency")
    return tape


def _group_claim(group):
    claim = group["evaluator_sealed"].get("enlargement")
    if type(claim) is not dict or not claim:
        raise ValueError("missing group enlargement")
    return claim


def _verify_link(menu, source, ledger, *, group_claim=None, sham=False):
    tape = _bind_menu(menu, source, ledger)
    args = tape["transport"]
    if sham:
        if "state_map" in args:
            args = dict(args, state_map=(0,) * len(args["state_map"]))
        else:
            args = dict(args, value_maps=tuple((0,) * len(row) for row in args["value_maps"]))
    transport_start = len(ledger.events)
    valid, reason = verify_metered_transport(args, ledger)
    if sham:
        if valid:
            raise AssertionError("constant sham map verified")
        ledger.charge("sham", "failure_charge")
        return False
    if not valid:
        raise ValueError(f"uncertified transport: {reason}")
    claim = tape.get("enlargement")
    if (not claim or claim["instance"] != menu["target"]
            or (group_claim is not None and group_claim != claim)
            or (type(source) is MCFGInstance and claim["quotient"] != args)):
        raise ValueError("unbound enlargement")
    valid, reason = verify_metered_enlargement(
        group_claim if group_claim is not None else claim, ledger,
        transport_events=ledger.events[transport_start:])
    if not valid:
        raise ValueError(f"enlargement refused: {reason}")
    return True


def _menu_reply(menu, index, source, ledger, *, group_claim=None, checked=False):
    """Open just the selected tape. A failed proof alone never means COUNTEREXAMPLE."""
    if source is None:
        if index:
            raise ValueError("an ablated source cannot support transfer")
        ledger.charge("ablated routine", "dep_check")
        return ObservationRecord(probe_slot=menu["learner_view"]["alternatives"][0][0],
                                 payload="UNKNOWN")
    tape = _bind_menu(menu, source, ledger)
    args, target = tape["transport"], menu["target"]
    fsm = type(source) is MFSMInstance
    if not index:
        if fsm:
            ledger.charge("routine", "table_transition", 2)
            verified = args["state_map"][target.transitions[0][1]] == source.transitions[0][1]
        else:
            ledger.charge("routine", "tuple_inspect", 1 + len(target.hard_tables[0].forbidden_tuples))
            verified = target.hard_tables[0] == source.hard_tables[0]
        reply = "PRESERVED" if verified else "UNKNOWN"
    elif tape["checked_neg_link"] is True:
        if not checked:
            _verify_link(menu, source, ledger, group_claim=group_claim)
        reply = "PRESERVED"
    else:
        linked, reason = verify_metered_transport(args, ledger)
        proof = tape["proof"]
        if fsm:
            _symbols(ledger, 1 + len(proof[1]))
            ledger.charge("counterexample", "table_transition", 4 * len(target.transitions))
            ledger.charge("counterexample", "replay_step", 1 + len(proof[1]))
            ledger.charge("counterexample", "verifier_call")
            contrary = (reason == "STEP" and verify_mfsm_trace(target, *proof)
                        and args["state_map"][target.transitions[0][0]] != source.transitions[0][0])
        else:
            ledger.charge("counterexample", "map_check", len(proof))
            image = tuple(m[v] for m, v in zip(args["value_maps"], proof, strict=True))
            contrary = (reason == "LOCAL_IMPLICATION" and _assignment_ok(target, proof, ledger)
                        and not _assignment_ok(source, image, ledger))
        if linked or not contrary:
            raise ValueError("refusal is not a verified counterexample")
        reply = "COUNTEREXAMPLE"
    if tape["replies"][index] != reply or (index and tape["reply"] != reply):
        raise ValueError("unverified reply")
    return ObservationRecord(probe_slot=menu["learner_view"]["alternatives"][index][0], payload=reply)


def _routing(group):
    """Route on the committed proposal window, including the intervened query.

    The first pointer is the group proposal, issued before either world is
    opened. Its slot is still live when the selected endpoint refutes it.
    """
    menus = group["d2_menus"]
    index = group["evaluator_sealed"]["query_index"]
    linked = tuple(m["learner_view"]["menu_id"] for i, m in enumerate(menus[:5])
                   if i == index or "enlargement" in m["evaluator_sealed"])
    if (len(linked) != 2 or len(set(linked)) != 2 or type(index) is not int or not 0 <= index < 5
            or len({m["target"].instance_id for m in menus}) != 10
            or linked[0] != menus[index]["learner_view"]["menu_id"]):
        raise ValueError("invalid observed routing")
    return linked


def _precommit(arm, menus, group_id, formalism):
    label = arm["policy"]
    if label == "Batch":
        return (1,) * len(menus)
    if label in ("Direct-Decoder", "Inverse-Decoder"):
        # Both decoders commit their substreams to one shared, balanced ordering.
        step_key = "orientation"
        keys = tuple(tuple(spec.derive_substream_seed(
            master_seed=spec.Q2_SCHEMA_VERSION, namespace="fixture", group=group_id,
            formalism=formalism, family="acquisition", stage="D2", slot=m["menu_id"],
            purpose=f"policy:{arm_id}:{step_key}") for arm_id in ("Direct-Decoder", "Inverse-Decoder"))
            for m in menus)
        pivot = sorted(keys)[5]
        return tuple(int((k < pivot) != (label == "Inverse-Decoder")) for k in keys)
    if arm["schedule"] == "Open-Loop" or label == "Forced-Common-Decisions":
        return tuple(i % 2 for i in range(len(menus)))
    return None


def _evaluate_purchase(group, i, index, source, ledger, null_mode):
    menu = group["d2_menus"][i]
    if source is None:
        menu = {"learner_view": menu["learner_view"]}
    # All live proposal checks precede dispatch. Only the evaluator opens
    # the actual reply and verifies a contrary endpoint on the paid branch.
    obs = _menu_reply(menu, index, source, ledger, checked=True)
    if null_mode and index:
        return ObservationRecord(probe_slot=obs.probe_slot, payload="UNKNOWN")
    return obs


def _preflight(group, menu, source, ledger, verified):
    """Authenticate the route's certificate without requiring a positive answer."""
    tape = _bind_menu(menu, source, ledger)
    query = group["d2_menus"][group["evaluator_sealed"]["query_index"]]
    claim = _group_claim(group)
    if menu is query or "enlargement" not in tape:
        # A relocated pointer carries its original proof, never authority
        # over the new target. In the contrary world the query's original
        # endpoint is committed by the group claim, independently of truth.
        proposal = query
        if query is not menu:
            active = query["evaluator_sealed"]["transport"]
            keys = (("direction", "state_map") if type(source) is MFSMInstance else
                    ("option_map", "value_maps", "source_cnf_clauses", "source_lrat_steps"))
            ledger.charge("projection binding", "dep_check", len(keys))
            if any(tape["transport"].get(k) != active[k] for k in keys):
                raise ValueError("unbound routed projection")
        if "enlargement" not in query["evaluator_sealed"]:
            bound = _bind_menu(query, source, ledger)
            original = claim["instance"]
            args = bound["transport"]
            if original.instance_id != query["target"].instance_id:
                raise ValueError("unbound proposal identity")
            if type(source) is MFSMInstance:
                args = dict(args, target=original)
            else:
                if any(args[k] != claim["quotient"][k] for k in args
                       if k not in ("target", "target_lrat_steps")):
                    raise ValueError("unbound projection")
                args = claim["quotient"]
            proposal = dict(query, target=original, evaluator_sealed=dict(
                bound, target=original, transport=args, enlargement=claim))
        if tape.get("checked_neg_link") is True and "enlargement" not in tape:
            raise ValueError("missing live enlargement")
    else:
        proposal, claim = menu, None
    key = proposal["menu_id"]
    if key not in verified:
        _verify_link(proposal, source, ledger, group_claim=claim)
        verified.add(key)
    else:
        ledger.charge("live proposal", "dep_check")
    return proposal["target"] == menu["target"]


def _bill_typed_input(root, ledger, phase):
    """Prepay the immutable schema pass in the frozen digest and O3 routines."""
    if type(root) is MFSMInstance:
        ledger.charge(phase, "table_transition", 4 * len(root.transitions))
        ledger.charge(phase, "tuple_inspect",
                      len(root.init_states) + len(root.bad_states) + len(root.observables))
    else:
        ledger.charge(phase, "map_check", 3 + 2 * len(root.option_domains)
                      + len(root.visible_options) + 3 * len(root.request_pins))
        for table in root.hard_tables:
            ledger.charge(phase, "tuple_inspect",
                          (1 + len(table.scope)) * (1 + len(table.forbidden_tuples)))


def _receipt_digest(root, ledger):
    _bill_typed_input(root, ledger, "receipt validation")
    if type(root) is MCFGInstance:
        for table in root.hard_tables:
            if table.forbidden_tuples:
                ledger.charge("receipt normalization", "map_check",
                              len(table.scope) * len(table.forbidden_tuples))
    return spec.semantic_instance_digest(root)


def _failed_o3(claim, ledger):
    """The repeated coordinate cannot expand to a valid new three-way scope."""
    root = claim["instance"]
    _bill_typed_input(root, ledger, "sham")
    ledger.charge("sham", "map_check", 3 + len(claim["witnesses"]))
    ledger.charge("sham", "verifier_call")
    result = verify_enlargement_o1_o5(**dict(claim, derived_scope=(0, 1, 1)))
    if result != (False, "O3_COORDINATE"):
        raise ValueError("sham must fail at O3")
    ledger.charge("sham", "failure_charge")
    return ObservationRecord(payload="FAILED_O3")


def _selector_features(features, mask):
    if not mask:
        return features
    return replace(features, risk_flag=False, statistical_status=EvidenceStatus.UNKNOWN,
                   raw_failures=tuple(x for x in features.raw_failures
                                      if x != EvidenceStatus.S_MINUS_STAT.value))


def _acquire(group, arm, ledger, *, routing=None, replay_pool=None, null_mode=False,
             erase_menu_id=None):
    """Run all paid menus. Only the first-read projection may update learner state."""
    label = arm["policy"]
    public = group["learner_view"]
    menus, d1 = public["d2_menus"], public["d1_positions"]
    if (len(menus) != 10 or len(d1) != 20 or len({m["menu_id"] for m in menus}) != 10
            or len({slot for m in menus for slot, _ in m["alternatives"]}) != 20):
        raise ValueError("incomplete D1 or D2 schedule")
    empty = dict(paid_pool=(), learner_reads=(), verified_slots=(), acquisition_trace=(),
                 paid_receipts=(), selector_trace=(), stat_fields_masked=False)
    if label in ("Direct Proof-First", "Predecessor"):
        return dict(empty, acquisition_invoice=_invoice(ledger))
    formalism = "M-FSM" if len(menus[0]["interface"]) == 3 else "M-CFG"
    fixed = _precommit(arm, menus, group["group_id"], formalism)
    if replay_pool is not None:
        purchases = tuple(dict.fromkeys(replay_pool))
        if len(purchases) != len(menus):
            raise ValueError("incomplete paid schedule")
        fixed = tuple(m["alternatives"].index(row[:2]) for m, row in zip(menus, purchases, strict=True))
    source = None if label == "Source-Ablation" else d1[0]["instance"]
    if source is None:
        ledger.charge("ablation", "invalidation_op")
        eligible = False
    else:
        with metering.ResourceMonitor("D1", attempt=True):
            search = _fsm_bfs if type(source) is MFSMInstance else _cdcl
            sat, _ = search(source, type(ledger)(parent=ledger))
        eligible = not sat
    if label == "D1-Only":
        return dict(empty, acquisition_invoice=_invoice(ledger))
    representation = arm["representation"]
    offer = {"Aligned": "projection", "Permuted": "routine", "Withheld": "NULL_PRIOR"}[arm["prior"]]
    can_route = (eligible and arm["mask"] and fixed is None and offer == "projection"
                 and representation not in ("Fixed-Old", "Failed-Sham") and label in (
                     "Paid-Descendant", "Same-Pool Refit", "Paid-Value-Withholding",
                     "Stat-Field-Mask", "Equal-Cost-Dummy"))
    pointers = ()
    if can_route:
        pointers = _routing(group) if routing is None else routing
        if (len(pointers) != 2 or len(set(pointers)) != 2
                or not set(pointers) <= {m["menu_id"] for m in menus[:5]}):
            raise ValueError("out-of-stratum routing")
    if label == "Paid-Value-Withholding":
        erase_menu_id = pointers[0]
    masked = label == "Stat-Field-Mask"
    tracker = FitTransitionTracker()
    pool, reads, confirmed, traces, receipts, selection = [], [], {}, [], [], []
    proposals = set()
    for i, visible in enumerate(menus):
        key = visible["menu_id"]
        menu = group["d2_menus"][i]
        if menu["learner_view"] != visible:
            raise ValueError("unbound visible menu")
        guard = _episode("D2_MENU", key, tracker)
        choose = (lambda x: flat_select_action("P000", x)) if guard.flat_only else P000
        with metering.ResourceMonitor(key, attempt=True):
            previous_failure = bool(reads and reads[-1][2] == "COUNTEREXAMPLE")
            status = EvidenceStatus.S_MINUS_STAT if previous_failure else EvidenceStatus.UNKNOWN
            prior = _selector_features(VisibleFeatures(pending_prior=offer, statistical_status=status,
                                                        risk_flag=previous_failure), masked)
            guard.dispatch(choose(prior), lambda _: ObservationRecord(payload=offer),
                           "offer", surrounding=ledger)
            ledger.charge("selector", "param_op")
            index = int(key in pointers) if fixed is None else fixed[i]
            if representation == "Failed-Sham" and not tracker.extension_used:
                guard.dispatch(ActionTuple("EXTEND_ONCE", "projection"),
                               lambda _: _failed_o3(_group_claim(group), ledger),
                               "transition", surrounding=ledger)
            withheld = key == erase_menu_id or label == "Equal-Cost-Dummy"
            binding = None
            if index:
                if not eligible:
                    raise ValueError("missing live source")
                live = _preflight(group, menu, source, ledger, proposals)
                ledger.charge("receipt", "dep_check", 2)
                binding = (_receipt_digest(source, ledger), _receipt_digest(menu["target"], ledger),
                           live and not withheld)
            chosen, kind = visible["alternatives"][index]
            features = _selector_features(VisibleFeatures(
                prior_offered=True, unprobed_slot=chosen, statistical_status=status), masked)
            selection.append(dict(menu_id=key, stat_fields_masked=masked,
                                  statistical_status=features.statistical_status, risk_flag=features.risk_flag))
            action = choose(features)
            if action.probe_slot != chosen:
                raise AssertionError("selector return discarded")

            event, called = guard.dispatch(
                action, lambda _: _evaluate_purchase(group, i, index, source, ledger, null_mode),
                "purchase", surrounding=ledger, probe_binding=binding)
            reply = None if withheld else event.observation.payload
            if not called or event.observation.probe_slot != chosen or event.evidence_id:
                raise AssertionError("missing or non-diagnostic probe")
            if index:
                verified = reply == "PRESERVED" and live
                receipt = PaidProbeReceipt(key, guard.episode_id, spec.canonical_sha256(event),
                                           action.op, event.charged, *binding[:2], reply or "ERASED", verified)
                receipts.append(receipt)
                if verified:
                    confirmed.setdefault(binding[:2], chosen)
            traces.extend(guard.trace)
            # Raw paid data are kept only for the evaluator's audit and refit tape.
            row = (chosen, kind, event.observation.payload)
            reads.append((chosen, kind, reply))
            if replay_pool is not None and replay_pool[len(pool):len(pool) + 1] != (row,):
                raise ValueError("changed paid acquisition order")
            pool.append(row)
            while replay_pool is not None and len(pool) < len(replay_pool) and replay_pool[len(pool)] in pool:
                repeat = replay_pool[len(pool)]
                ledger.charge("paid-repeat", "replay_step", 2, detail=repeat[0])
                reads.append(reads[pool.index(repeat)])
                pool.append(repeat)
    # The paid purchase invoice is sealed before spending the fit's transition
    # right. A withheld read cannot populate the confirmation set or spend it.
    paid = _invoice(ledger)
    if len(confirmed) >= 2 and representation == "Paid-Enlarged":
        event, called = guard.dispatch(ActionTuple("EXTEND_ONCE", "projection"),
                                       lambda _: ObservationRecord(payload="VERIFIED"),
                                       "transition", surrounding=ledger, phase="transition")
        if not called or event.charged != 4:
            raise AssertionError("unpaid extension")
        traces.append(event)
    return dict(paid_pool=tuple(pool), learner_reads=tuple(reads), verified_slots=tuple(confirmed.values()),
                paid_receipts=tuple(receipts), acquisition_trace=tuple(traces), selector_trace=tuple(selection),
                acquisition_invoice=paid, stat_fields_masked=masked)


def _development_replay(label, d1, ledger):
    """Fit a single local-search preference. Never export a stored example."""
    cache = {}
    use_local = 0
    for position in d1:
        root = position["instance"]
        if label in ("Dream-RSI-Replay", "D1-Only"):
            with metering.ResourceMonitor("D1 local fit", attempt=True):
                search = _fsm_bfs if type(root) is MFSMInstance else _cdcl
                direct = type(ledger)(parent=ledger)
                sat, _ = search(root, direct)
                if label == "D1-Only":
                    use_local += int(not sat)
                    continue
                # Replay the same development question under a local template.
                trial = type(ledger)(parent=ledger)
                trial.charge("replay", "replay_step")
                answer = _local_candidate(root, trial, label)
                if answer is not None:
                    if answer[0] != sat:
                        raise AssertionError("contradictory replay result")
                    use_local += int(trial.spent_units < direct.spent_units)
            continue
        if type(root) is MFSMInstance:
            facts = frozenset((("init", root.init_states), ("bad", root.bad_states),
                               ("observables", root.observables), *enumerate(root.transitions)))
        else:
            facts = frozenset((t.scope, row) for t in root.hard_tables for row in t.forbidden_tuples)
            facts = facts.union((("domains", root.option_domains), ("pins", root.request_pins)))
        ledger.charge("cache-build", "cache_op", 1 + len(facts))
        matches = 0
        for previous in cache:
            ledger.charge("cache-query", "cache_op", min(len(previous), len(facts)))
            if label == "Cache-Equality":
                hit = previous == facts
            elif label == "Cache-Containment":
                hit = previous <= facts
            else:
                hit = len(previous & facts) > 2
            if hit:
                ledger.charge("cache-recheck", "dep_check")
                matches += 1
        use_local += int(matches > 0)
        cache[facts] = True
    ledger.charge("development preference", "fit_op", len(d1))
    return Fraction(use_local, len(d1))


def _release(group, view):
    """Evaluator boundary. A solver never receives the base, siblings, view label or answer."""
    if view == "Stream":
        if len(group["stream_slots"]) != 2:
            raise ValueError("incomplete stream")
        slots = tuple(s["learner_view"] for s in group["stream_slots"])
        if any(set(s) != {"instance"} for s in slots):
            raise ValueError("invalid stream client")
        return slots
    if len(group["bases"]) != 8 or len(group["matched_slots"]) != 32:
        raise ValueError("incomplete matched panel")
    rows = []
    for base in group["bases"]:
        slots = base["views"]
        if len(slots) != 4:
            raise ValueError("incomplete advice panel")
        slot = slots[spec.ADVICE_VIEWS.index(view)]["learner_view"]
        root = slot["instance"]
        if set(slot) != {"offer", "instance", "slot_id"} or root != base["learner_view"]["instance"]:
            raise ValueError("invalid blind offer")
        rows.append(slot)
    return tuple(rows)


def _flat_tuning(public, ledger):
    """Select between direct and local template search on disjoint tuning roots."""
    costs = {}
    for candidate in ("Direct Proof-First", "CTMR-Style"):
        trial = ProjectedColdPolicy(candidate, "Aligned", "Paid-Enlarged", False,
                                    Fraction(0), spec.Q2_SCHEMA_VERSION)
        costs[candidate] = 0
        for key in ("cal", "nested_tuning"):
            result = SealedColdDeployment(trial).evaluate(public[key]["instance"], type(ledger)(parent=ledger))
            costs[candidate] += result["units_spent"] if result["solved"] else COLD_CLIENT_CAP
    ledger.charge("flat-select", "fit_op", 2)
    return Fraction(int(costs["CTMR-Style"] < costs["Direct Proof-First"]))


def _twin_reply(pair, i, slot, panel, ledger):
    """A resolvable twin gets an independently checked response on its own endpoint."""
    declared = pair["evaluator_sealed"]["replies"][i]
    reply = "UNKNOWN"
    if panel == "R1":
        root = pair["roots"][i]
        search = _fsm_bfs if type(root) is MFSMInstance else _cdcl
        sat, _ = search(root, type(ledger)(parent=ledger))
        reply = "COUNTEREXAMPLE" if sat else "PRESERVED"
    if reply != declared:
        raise ValueError("unverified twin tape")
    return ObservationRecord(probe_slot=slot, payload=reply)


def _twin_history(group, ledger, *, scripted):
    """Blind equal-interface decisions, then compare separately paid replies."""
    rows, counts = [], []
    for panel in ("I1", "R1"):
        correct = 0
        if len(group["twins"][panel]) != 10:
            raise ValueError("incomplete twin panel")
        for pair in group["twins"][panel]:
            visible = pair["learner_view"]
            if (set(visible) != {"pair_id", "interfaces"}
                    or visible["interfaces"] != tuple(map(generator._interface, pair["roots"]))):
                raise ValueError("unbound twin interface")
            if visible["interfaces"][0] != visible["interfaces"][1]:
                raise ValueError("distinguishable twin interfaces")
            actions, replies = [], []
            for i in range(2):
                key = f"{visible['pair_id']}/{i}"
                with metering.ResourceMonitor(key, attempt=True):
                    guard = _episode("COLD_ROOT", key)
                    features = VisibleFeatures(prior_offered=True, unprobed_slot=visible["pair_id"])
                    ledger.charge("twin selector", "param_op")
                    if scripted:
                        action = ActionTuple("REQUEST_PROBE", probe_slot=visible["pair_id"])
                    else:
                        action = flat_select_action("P000", features) if guard.flat_only else P000(features)
                    event, called = guard.dispatch(
                        action, lambda a: _twin_reply(pair, i, a.probe_slot, panel, ledger),
                        "twin", surrounding=ledger, phase="twin")
                    if not called or event.charged != 2 or event.action.probe_slot != visible["pair_id"]:
                        raise AssertionError("missing twin read")
                    actions.append((visible["interfaces"][i], features, action))
                    replies.append(event.observation.payload)
            if actions[0] != actions[1]:
                raise AssertionError("twin history leaked before purchase")
            rows.append((tuple(actions), tuple(replies)))
            correct += (replies == ["UNKNOWN", "UNKNOWN"] if panel == "I1"
                        else set(replies) == {"PRESERVED", "COUNTEREXAMPLE"})
        counts.append(correct)
    return tuple(rows), tuple(counts)


def _twin_panel(group, ledger):
    scripted, counts = _twin_history(group, ledger, scripted=True)
    blind, independent = _twin_history(group, ledger, scripted=False)
    if scripted != blind or counts != independent or counts[0] != 10 or counts[1] < 9:
        raise AssertionError("inconsistent independent twin adjudication")
    return dict(scripted_history=scripted, blinded_history=blind, histories_match=True,
                pre_probe_actions=tuple(tuple(r[2] for r in pair) for pair, _ in blind),
                impossible_unknown=counts[0], resolvable_distinguished=counts[1])


def _training(group, arm, prefix, *, routing=None, erase_menu_id=None, null_mode=False,
              original_pool=None, original_invoice=None):
    label = arm["policy"]
    extra = {}
    if label == "Twin-Panel":
        extra.update(_twin_panel(group, prefix))
    if label.startswith("Cache-") or label in ("Dream-RSI-Replay", "D1-Only"):
        extra["development_weight"] = _development_replay(label, group["learner_view"]["d1_positions"], prefix)
    acquisition = _acquire(group, arm, prefix, routing=routing, replay_pool=original_pool,
                           null_mode=null_mode, erase_menu_id=erase_menu_id)
    paid, pool = acquisition["acquisition_invoice"], acquisition["paid_pool"]
    if original_pool is not None and (pool != original_pool or paid != original_invoice):
        raise ValueError("incomplete acquisition invoice")
    policy_id = _policy_id(arm)
    if label in ("P000", "Direct Proof-First", "Predecessor", "Flat-Strong") or "development_weight" in extra:
        weight = (_flat_tuning(group["learner_view"], prefix) if label == "Flat-Strong"
                  else extra.get("development_weight", Fraction()))
        policy = ProjectedColdPolicy(policy_id, arm["prior"], arm["representation"],
                                     False, weight, spec.Q2_SCHEMA_VERSION)
    else:
        policy = fit_paid_replies(acquisition["paid_receipts"], prefix,
                                  guard_events=acquisition["acquisition_trace"],
                                  policy_id=policy_id, prior_mode=arm["prior"],
                                  representation_mode=arm["representation"])
    return dict(queries=tuple(row[0] for row in pool), replies=tuple(row[2] for row in pool),
                acquisition_bill=paid["spent_units"], fit=policy, deployment=policy,
                fit_count=int(label not in ("P000", "Direct Proof-First", "Predecessor")),
                **acquisition, **extra)


def _cold_attempt(sealed, slot, ledger):
    result = sealed.evaluate(slot["instance"], ledger, offer=slot.get("offer"))
    result.pop("wall_compliance")
    result.pop("wall_compliance_clean")
    if type(result["proof"]) is frozenset:
        result["proof"] = tuple(sorted(result["proof"]))
    invoice = _invoice(ledger)
    if (invoice["spent_units"], invoice["spent_symbols"]) != (result["units_spent"], result["symbols_spent"]):
        raise AssertionError("terminal invoice mismatch")
    terminal = result["trace"][-1].observation
    verdict = terminal.payload if terminal and terminal.payload else "BUDGET_EXHAUSTED"
    if (verdict != result["verdict"] or result["solved"] != (verdict in ("SAT", "UNSAT"))
            or result["sat"] != (verdict == "SAT" if result["solved"] else None)):
        raise AssertionError("terminal trace disagrees with outcome")
    return result, invoice


def _panel(group, formalism, arm, view, **intervention):
    cap = metering.STREAM_PANEL_CAP if view == "Stream" else MATCHED_PANEL_CAP
    panel = MeteredLedger(cap, cap, compact=True)
    prefix = MeteredLedger(cap // 2, cap // 2, parent=panel)
    with metering.unscored_work():
        training = _training(group, arm, prefix, **intervention)
    sealed = SealedColdDeployment(training["deployment"])
    invoices, outcomes = [_invoice(prefix)], []
    for slot in _release(group, view):
        result, invoice = _cold_attempt(sealed, slot, MeteredLedger(parent=panel))
        invoices.append(invoice)
        outcomes.append(result)
    total = _invoice(panel)
    if sum(i["spent_units"] for i in invoices) != total["spent_units"]:
        raise AssertionError("incomplete panel")
    rate = Fraction(sum(r["solved"] for r in outcomes), len(outcomes))
    return dict(formalism=formalism, group_id=group["group_id"], advice_view=view,
                invoices=tuple(invoices), panel_invoice=total, outcomes=tuple(outcomes), solve_rate=rate,
                net_utility=rate - Fraction(total["spent_units"], cap), **training)


def flat_reconstruct_panel_and_scores(group, formalism, arm, view, *, decision_tape,
                                      namespace="fixture", **intervention):
    """Replay the actions on Flat-Exact, reconstructing all surrounding costs locally."""
    _fixture(namespace)
    _fixture(group.get("namespace", namespace))
    cap = metering.STREAM_PANEL_CAP if view == "Stream" else MATCHED_PANEL_CAP
    flat = metering.FlatSurroundingLedger
    block = flat(cap, cap, compact=True)
    prefix = flat(cap // 2, cap // 2, parent=block)
    with metering.flat_execution():
        training = _training(group, arm, prefix, **intervention)
        if training["acquisition_trace"] != decision_tape:
            raise AssertionError("different Flat-Exact decision tape")
        deployment = SealedColdDeployment(training["fit"])
        rows = tuple(_cold_attempt(deployment, slot, flat(parent=block)) for slot in _release(group, view))
    flat_outcomes, attempts = zip(*rows, strict=True)
    invoices = (_invoice(prefix), *attempts)
    total = _invoice(block)
    flat_invoice_total = sum(e.units for child in invoices for e in child["events"])
    if flat_invoice_total != total["spent_units"]:
        raise AssertionError("unreconciled flat surrounding ledger")
    successes = sum(r["verdict"] in ("SAT", "UNSAT") and r["proof"] is not None for r in flat_outcomes)
    flat_solve_rate = Fraction(successes, len(attempts))
    flat_net_utility = Fraction(successes * cap - flat_invoice_total * len(attempts), cap * len(attempts))
    return dict(formalism=formalism, group_id=group["group_id"], advice_view=view,
                invoices=invoices, panel_invoice=total, outcomes=flat_outcomes, solve_rate=flat_solve_rate,
                net_utility=flat_net_utility, **training)


def _parity_wire(result):
    # All running fields, prices and sequence numbers have been reconstructed.
    # Compare every debit once on its parent tape, retaining all child boundaries.
    invoices = (*result["invoices"], result["acquisition_invoice"])
    summary = tuple({k: v for k, v in invoice.items() if k != "events"} for invoice in invoices)
    bundle = {k: v for k, v in result.items() if k not in ("invoices", "acquisition_invoice")}
    # The native integer/string rows are already semantic. Encode their full
    # ordered columns once, without a second traversal of each dataclass.
    invoice = result["panel_invoice"]
    tape = json.dumps([(e.seq, e.phase, e.op, e.count, e.unit_price, e.units, e.proof_symbols, e.detail,
                        e.cumulative_units, e.cumulative_symbols) for e in invoice["events"]],
                      separators=(",", ":"), ensure_ascii=False)
    bundle["panel_invoice"] = dict(invoice, events=tape)
    return spec.canonical_json(dict(bundle, child_invoices=summary))


@monitored()
def _paired_panel(group, formalism, arm, view, **intervention):
    core = _panel(group, formalism, arm, view, **intervention)
    flat = flat_reconstruct_panel_and_scores(group, formalism, arm, view,
                                             decision_tape=core["acquisition_trace"], **intervention)
    core_wire, flat_wire = _parity_wire(core), _parity_wire(flat)
    if core_wire != flat_wire or core["invoices"] != flat["invoices"]:
        raise AssertionError("full invoice, outcomes or score parity failure")
    for path in (core, flat):
        _check_mirrors(path["acquisition_trace"],
                       (e for e in path["invoices"][0]["events"] if e.phase in ("episode", "transition")))
        for outcome, invoice in zip(path["outcomes"], path["invoices"][1:], strict=True):
            _check_mirrors(outcome["trace"], invoice["events"])
    digest = spec.canonical_sha256(core_wire)
    if digest != spec.canonical_sha256(flat_wire):
        raise AssertionError("parity digest mismatch")
    return dict(core, full_invoice_parity_clean=True, parity_sha256=digest, parity_hash=digest)


@monitored()
def run_single_cell_fixture(suite, cell_id, *, group_index=0, advice_view=None, include_streams=True,
                            original_pool=None, original_invoice=None, master_seed=None, namespace="fixture"):
    """One isolated cell and view. The natural panel pays for an independent fit."""
    _fixture(namespace)
    _fixture(suite.get("namespace"))
    if not spec.verify_exposure_and_permutation_commitments(
            suite, master_seed=master_seed, namespace=namespace):
        raise ValueError("invalid exposure or permutation commitment")
    spec._require_int(group_index, 0, 5)
    group = suite["groups"][group_index]
    _fixture(group.get("namespace", "fixture"))
    view = "Valid" if advice_view is None else advice_view
    if (view not in spec.ADVICE_VIEWS or type(include_streams) is not bool
            or group["group_id"] != f"G{group_index}" or suite["schema_version"] != spec.Q2_SCHEMA_VERSION):
        raise ValueError("invalid cell or view")
    aliases = {**_MANIFEST["primary_comparators"], **_MANIFEST["ancillary_controls"], "Paid-Descendant": _FULL}
    arm = _MANIFEST["arms"].get(aliases.get(cell_id, cell_id))
    if arm is None:
        raise ValueError("unknown comparator or control")
    if cell_id == "Same-Pool Refit":
        if type(original_pool) is not tuple or not original_pool or type(original_invoice) is not dict or not original_invoice:
            raise ValueError("original_pool and original_invoice required")
    elif original_pool is not None or original_invoice is not None:
        raise ValueError("replay inputs reserved for Same-Pool Refit")
    inputs = dict(original_pool=original_pool, original_invoice=original_invoice)
    from . import harness

    def run(selected):
        result = _paired_panel(group, suite["formalism"], arm, selected, **inputs)
        result["arm_id"] = arm["cell_id"]
        if cell_id == "Post-Seal-Auditor":
            trace = result["acquisition_trace"] + tuple(e for row in result["outcomes"] for e in row["trace"])
            manifest = harness._seal_phase_two(trace, result)
            audit = harness.run_post_seal_auditor_invariance(trace, manifest=manifest)
            result.update(sealed_online_trace=trace, sealed_trace_manifest=manifest, **audit["adjudications"])
        return harness._bind_execution("panel", suite, result)

    result = run(view)
    if include_streams:
        result["stream"] = run("Stream")
    return result
