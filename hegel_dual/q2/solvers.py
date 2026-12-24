"""Metered offline Q2 solvers, parameter-only deployment and fixture controls."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, fields
from fractions import Fraction
from math import comb, prod

from hegel_dual.controls.flat_exact import FlatState, flat_select_action
from hegel_dual.core.schema import ActionTuple, CoreState, ObservationRecord, VisibleFeatures
from hegel_dual.policy.policies import P000

from . import generator, metering, spec
from .metering import (
    COLD_CLIENT_CAP, MATCHED_PANEL_CAP, MATCHED_PREFIX_CAP, PROOF_SYMBOL_CAP,
    CoreEpisodeGuard, FitTransitionTracker, MeteredLedger, ProofSymbolCapExceededError,
    SurroundingBudgetExceededError, reconstruct_and_verify_invoice, monitored,
)
from .spec import MCFGInstance, MFSMInstance
from .verifiers import (
    reconstruct_mcfg_cnf, verify_mcfg_assignment, verify_mcfg_quotient_transport,
    verify_mfsm_invariant, verify_mfsm_simulation_transport, verify_mfsm_trace,
    verify_positive_rup_lrat, verify_enlargement_o1_o5,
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
        return MeteredLedger(parent=ledger)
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
    # Each generated clause and each generated literal, including duplicates
    # before the frozen canonicalizer coalesces equal clauses.
    count = (sum(1 + d + 3 * comb(d, 2) for d in instance.option_domains)
             + 2 * len(instance.request_pins)
             + sum((1 + len(t.scope)) * len(t.forbidden_tuples) for t in instance.hard_tables))
    ledger.charge("cnf", "translation_op", count)
    ledger.charge("variables", "index_op", sum(instance.option_domains))


def _bill_replay(widths, steps, ledger, *, supplied):
    """Price the original base and each positive-hint pass separately.

    _valid_clause traverses every literal twice (bounds and distinct IDs).
    Issued symbols are charged once, irrespective of later replay count.
    """
    lengths = [0, *widths]
    ledger.charge("clause widths", "index_op", len(lengths) - 1)
    ledger.charge("base validation", "literal_inspect", 2 * sum(lengths))
    ledger.charge("base install", "index_op", len(lengths) - 1)
    if type(steps) is not tuple:
        raise _Refused("STEP")
    for step in steps:
        if type(step) is not tuple or len(step) != 3:
            raise _Refused("STEP")
        cid, row, hints = step
        if (type(cid) is not int or cid != len(lengths) or type(row) is not tuple
                or type(hints) is not tuple or not hints):
            raise _Refused("STEP")
        if supplied:
            _symbols(ledger, 1 + len(row) + len(hints))
        if row:
            ledger.charge("addition validation", "literal_inspect", 2 * len(row))
        ledger.charge("rup", "replay_step", 1 + len(hints))
        ledger.charge("hint lookup", "index_op", len(hints))
        if len(row) + len(hints) > 1:
            ledger.charge("rup", "clause_propagate", len(row) + len(hints) - 1)
        ledger.charge("rup", "conflict_analyze")
        inspected = 0
        for hint in hints:
            if type(hint) is not int or not 0 < hint < len(lengths):
                raise _Refused("HINT_ID")
            inspected += lengths[hint]
        if inspected:
            ledger.charge("hint literals", "literal_inspect", inspected)
        lengths.append(len(row))
    ledger.charge("rup", "verifier_call")


def _assignment_ok(instance, assignment, ledger):
    _symbols(ledger, len(assignment))
    ledger.charge("assignment", "verifier_call")
    ledger.charge("assignment", "tuple_inspect",
                  len(assignment) + len(instance.request_pins) +
                  sum(len(t.forbidden_tuples) for t in instance.hard_tables))
    return verify_mcfg_assignment(instance, assignment)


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


def _cdcl(instance, ledger):
    """Positive-phase, occurrence-activity, two-watch CDCL with first UIP.

    Clause IDs are one-based throughout. Resolution visits the implication
    graph backwards. Reversing the used reasons gives a forward unit proof
    under precisely the negation of the learned clause, even at level zero.
    """
    _translation(instance, ledger)
    cnf = reconstruct_mcfg_cnf(instance)
    base, n = cnf["clauses"], cnf["num_vars"]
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
        # Consecutive watch reads share a single event. No other work
        # can debit this single-worker budget until the batch is flushed.
        pending = 0

        def flush():
            nonlocal pending
            if pending:
                ledger.charge("watch", "literal_inspect", pending)
                pending = 0

        def read(row, pos):
            nonlocal pending
            if pending == available:
                flush()
                ledger.charge("watch", "literal_inspect")  # denied before reading
            pending += 1
            return row[pos]

        while head < len(trail):
            ledger.charge("propagate", "literal_inspect")
            false = -trail[head]
            head += 1
            available = ledger.effective_remaining
            for cid in tuple(watches[false]):
                row = rows[cid]
                first, second = read(row, 0), read(row, 1)
                if first == false:
                    row[0], row[1] = second, first
                other = second if first == false else first
                if value[abs(other)] == other:
                    continue
                for pos in range(2, len(row)):
                    lit = read(row, pos)
                    if value[abs(lit)] != -lit:
                        row[1], row[pos] = lit, false
                        del watches[false][cid]
                        watches[lit][cid] = None
                        break
                else:
                    flush()
                    if value[abs(other)]:
                        return cid
                    push(other, cid)
                    available = ledger.effective_remaining
            flush()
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
                if not _assignment_ok(instance, assignment, ledger):
                    raise AssertionError("CDCL assignment failed typed verification")
                return True, assignment
            level += 1
            push(max(_charged_items(ledger, "decision", "index_op", free),
                     key=activity.__getitem__), None)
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
            proof = tuple(steps)
            _bill_replay(map(len, base), proof, ledger, supplied=False)
            valid, error = verify_positive_rup_lrat(n, base, proof)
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
                           namespace: str = "fixture") -> dict:
    _fixture(namespace)
    ledger = _terminal_ledger(ledger)
    return _attempt(instance, ledger, lambda: _cdcl(instance, ledger))


def _cnf_widths(instance):
    """Mirror only the clause widths for the invoice. The verifier builds the CNF."""
    for d in instance.option_domains:
        yield d
        for _ in range(comb(d, 2)):
            yield 2
    for _ in instance.request_pins:
        yield 1
    # Bans on distinct options cannot coincide with an at-most-one clause.
    seen = set()
    for table in instance.hard_tables:
        for row in table.forbidden_tuples:
            key = table.scope, row
            if key not in seen:
                seen.add(key)
                yield len(row)


def _bill_quotient(args, ledger, *, supplied):
    source, target = args["source"], args["target"]
    options = args["option_map"]
    ledger.charge("quotient", "map_check", len(target.option_domains) + sum(target.option_domains))
    if (type(options) is not tuple or len(options) != len(target.option_domains)
            or any(type(i) is not int for i in options)
            or set(options) != set(range(len(source.option_domains)))):
        raise _Refused("OPTION_MAP")

    # Account for the entire local product even where an implication fails
    # on the first row. Include the singleton checks for each option fiber.
    pinned = dict(target.request_pins)
    scopes = {(i,) for i, _ in source.request_pins} | {t.scope for t in source.hard_tables}
    for scope in (*((j,) for j in range(len(source.option_domains))), *sorted(scopes)):
        size = prod(d for i, d in enumerate(target.option_domains)
                    if i not in pinned and options[i] in scope)
        ledger.charge("fiber", "tuple_inspect", size)
        ledger.charge("fiber", "map_check", size)

    for instance, side in ((source, "source"), (target, "target")):
        _translation(instance, ledger)
        _bill_replay(_cnf_widths(instance), args[side + "_lrat_steps"], ledger, supplied=supplied)
    ledger.charge("source CNF binding", "literal_inspect", 2 * sum(map(len, args["source_cnf_clauses"])))
    ledger.charge("quotient", "verifier_call")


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


def _bill_simulation(args, ledger):
    source, target = args["source"], args["target"]
    ledger.charge("simulation", "verifier_call")
    ledger.charge("simulation", "table_transition", 4 * (len(source.transitions) + len(target.transitions)))
    ledger.charge("simulation", "map_check", 8 * len(target.transitions))
    _bill_fsm_reachability(target, ledger, "target reachability")
    _bill_fsm_reachability(source, ledger, "source reachability")
    if args["direction"] == "TARGET_IMPLIES_SOURCE":
        ledger.charge("simulation", "map_check", len(args["state_map"]))
        ledger.charge("pullback", "verifier_call")
        ledger.charge("pullback", "table_transition", 4 * len(target.transitions))
        ledger.charge("pullback", "replay_step", 6 * len(target.transitions))


def verify_metered_transport(args, ledger, *, supplied=True):
    """Evaluator-side proposal check. A solver may only submit its own lift."""
    ledger.charge("binding", "dep_check", 2)
    if type(args["target"]) is MFSMInstance:
        _bill_simulation(args, ledger)
        result = verify_mfsm_simulation_transport(**args)
        # The contrary fixture also closes its graph with the bad
        # predicate erased before rejecting the broken step.
        if result[1] == "STEP":
            _bill_fsm_reachability(args["target"], ledger, "counterexample closure")
        return result
    try:
        _bill_quotient(args, ledger, supplied=supplied)
    except _Refused as exc:
        return False, str(exc)
    return verify_mcfg_quotient_transport(**args)


def verify_metered_enlargement(claim, ledger):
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
        try:
            _bill_quotient(quotient, ledger, supplied=False)
        except _Refused as exc:
            return False, str(exc)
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
    version = args.get("source_version", source.version_tag)
    expected = args.get("expected_source_version", source.version_tag)
    if version != expected or version != source.version_tag:
        ledger.charge("binding", "dep_check", 2)
        raise _Refused("STALE")
    try:
        lifted = generator.lift_mcfg_transfer_proof(**inputs, namespace="fixture", charge=ledger.charge)
    except ValueError as exc:
        raise _Refused(str(exc)) from exc

    # The independent quotient verifier builds both CNFs again. On the
    # quaternary fixture its 6,036 translation operations and 4,776 base
    # literals alone add at least 10,812 to the 27,740-unit construction.
    # Neither the evaluator's source CNF nor its target proof is available.
    _translation(source, ledger)
    proposal = dict(inputs, source_version=version, expected_source_version=expected,
                    source_cnf_clauses=reconstruct_mcfg_cnf(source)["clauses"],
                    target_lrat_steps=lifted["target_lrat_steps"])
    valid, reason = verify_metered_transport(proposal, ledger, supplied=False)
    if not valid:
        raise _Refused(reason)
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
        if (type(self.use_derived_coordinate) is not bool or type(self.routing_weight) is not Fraction
                or self.prior_mode not in spec.PRIOR_CONDITIONS
                or self.representation_mode not in spec.REPRESENTATION_CONDITIONS
                or self.policy_id not in _MANIFEST["arms"]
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

    def evaluate(self, root, ledger, *, offer=(), solver_input=None, namespace="fixture"):
        """The evaluator releases one blind offer and, for transport, only the five public inputs."""
        _fixture(namespace)
        ledger = _terminal_ledger(ledger)
        policy = self.policy
        if policy.policy_id in ("Direct Proof-First", "P000"):
            direct = solve_mfsm_direct_bfs if type(root) is MFSMInstance else solve_mcfg_direct_cdcl
            return direct(root, ledger)

        advice = {}

        def solve():
            advice.update(_assess_offer(root, offer, ledger))
            ledger.charge("inference", "param_op")
            fsm = type(root) is MFSMInstance
            if policy.use_derived_coordinate and policy.routing_weight > 0:
                if not fsm and solver_input is not None:
                    if solver_input["target"] != root:
                        raise _Refused("ROOT_BINDING")
                    return _lift_transport(solver_input, ledger)
                result = (_parity_candidate if fsm else _cycle_candidate)(root, ledger)
                if result is not None:
                    return result
            elif (policy.policy_id in ("Local-CEGIS", "CTMR-Style", "Trinity-Routing", "Local-Only")
                  or (policy.policy_id in ("Flat-Strong", "Dream-RSI-Replay", "D1-Only",
                                           "Cache-Equality", "Cache-Containment", "Cache-Incremental")
                      and policy.routing_weight > 0)):
                result = _local_candidate(root, ledger, policy.policy_id)
                if result is not None:
                    return result
            return _fsm_bfs(root, ledger) if fsm else _cdcl(root, ledger)

        return dict(_attempt(root, ledger, solve), advice=advice)


def _assess_offer(root, offer, ledger):
    """Check local claims directly. A repair must retain and recheck a nonempty core."""
    ledger.charge("offer", "param_op")
    good, bad = [], []
    fsm = type(root) is MFSMInstance

    def check(point, claimed):
        if fsm:
            ledger.charge("advice", "table_transition")
            value = root.transitions[point[0]][point[1]]
        else:
            table = root.hard_tables[0]
            ledger.charge("advice", "tuple_inspect", 1 + len(table.forbidden_tuples))
            value = point in table.forbidden_tuples
        return type(value) is type(claimed) and value == claimed

    for row in offer:
        (good if check(*row) else bad).append(row)
    if bad:
        ledger.charge("quarantine", "invalidation_op", len(bad))
    repaired = bool(good and bad)
    if repaired:
        ledger.charge("repair", "verifier_call")
        if not all(check(*row) for row in good):
            raise AssertionError("failed protected core replay")
    return dict(accepted=tuple(good), refuted=tuple(bad), repaired=repaired,
                quarantined=bool(bad and not good))


def fit_paid_replies(paid_pool, ledger, *, policy_id=_FULL, prior_mode="Aligned",
                     representation_mode="Paid-Enlarged", namespace="fixture"):
    """Count independent, checked purchases. A repeat, missing read or wrong slot cannot vote."""
    _fixture(namespace)
    # Only checks completed on this acquisition ledger can authorize a vote.
    # A caller's pool by itself carries no certificate or transition right.
    verified_slots = {e.detail for e in ledger.events
                      if e.phase == "verified enlargement" and e.op == "dep_check"}
    votes = {}
    for slot, kind, reply in paid_pool:
        ledger.charge("fit", "fit_op")
        if kind not in ("routine", "derived") or reply not in (
                "PRESERVED", "COUNTEREXAMPLE", "UNKNOWN", None):
            raise ValueError("unexpected paid observation")
        if kind == "derived":
            ledger.charge("fit", "param_op")
            if votes.setdefault(slot, reply) != reply:
                raise ValueError("inconsistent repeated observation")
    confirmed = {s for s in votes if votes[s] == "PRESERVED" and s in verified_slots}
    weight = Fraction(len(confirmed) - sum(v == "COUNTEREXAMPLE" for v in votes.values()), 2)
    ledger.charge("projection", "param_op", 2)
    return project_cold_policy(dict(
        policy_id=policy_id, prior_mode=prior_mode, representation_mode=representation_mode,
        use_derived_coordinate=(len(paid_pool) >= 10 and len(confirmed) == 2 and representation_mode in (
            "Paid-Enlarged", "Enlarged-From-Start")),
        routing_weight=weight, background_version=spec.Q2_SCHEMA_VERSION))


def _parity_candidate(root, ledger):
    # Try an immediate violation, then expand the high-bit parity coordinate.
    ledger.charge("coordinate", "table_transition")
    initial = root.init_states[0]
    if root.transitions[initial][0] in root.bad_states:
        _symbols(ledger, 2)
        ledger.charge("coordinate", "replay_step", 2)
        ledger.charge("coordinate", "verifier_call")
        ledger.charge("coordinate", "table_transition", 4 * len(root.transitions))
        ledger.charge("coordinate", "tuple_inspect",
                      len(root.init_states) + len(root.bad_states) + len(root.observables))
        if verify_mfsm_trace(root, initial, (0,)):
            return True, (initial, (0,))
    ledger.charge("coordinate", "param_op", len(root.transitions))
    invariant = frozenset(s for s in range(len(root.transitions)) if (s >> 3).bit_count() % 2 == 0)
    _symbols(ledger, len(invariant))
    if _check_invariant(root, invariant, ledger):
        return False, invariant
    return None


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

    _translation(root, ledger)
    cnf = reconstruct_mcfg_cnf(root)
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
    _bill_replay(map(len, base), proof, ledger, supplied=True)
    valid, reason = verify_positive_rup_lrat(cnf["num_vars"], base, proof)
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
    valid, reason = verify_metered_enlargement(group_claim if group_claim is not None else claim, ledger)
    if not valid:
        raise ValueError(f"enlargement refused: {reason}")
    return True


def _menu_reply(menu, index, source, ledger, *, group_claim=None, checked=False):
    """Open just the selected tape. A failed proof alone never means COUNTEREXAMPLE."""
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
    menus = group["d2_menus"]
    linked = tuple(m["learner_view"]["menu_id"] for m in menus[:5]
                   if m["evaluator_sealed"]["checked_neg_link"] is True)
    index = group["evaluator_sealed"]["query_index"]
    if (len(linked) != 2 or len(set(linked)) != 2 or not 0 <= index < 5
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
    sealed = group["evaluator_sealed"]
    claim = _group_claim(group) if i == sealed["query_index"] and index else None
    obs = _menu_reply(menu, index, source, ledger, group_claim=claim)
    # A null channel withholds every derived value after paying for its check.
    if null_mode and index:
        return ObservationRecord(probe_slot=obs.probe_slot, payload="UNKNOWN")
    return obs


def _acquire(group, arm, ledger, *, routing=None, replay_pool=None, null_mode=False):
    """Run a complete ordered history. Only menu views and routing bits reach the selector."""
    label = arm["policy"]
    public = group["learner_view"]
    menus, d1 = public["d2_menus"], public["d1_positions"]
    if (len(menus) != 10 or len(d1) != 20 or len({m["menu_id"] for m in menus}) != 10
            or len({slot for m in menus for slot, _ in m["alternatives"]}) != 20):
        raise ValueError("incomplete D1 or D2 schedule")
    if label in ("Direct Proof-First", "Predecessor"):
        return (), (), ()
    formalism = "M-FSM" if type(d1[0]["instance"]) is MFSMInstance else "M-CFG"
    fixed = _precommit(arm, menus, group["group_id"], formalism)
    if replay_pool is not None:
        # Replay the recorded decisions even if the original selector was open-loop.
        purchases = tuple(dict.fromkeys(replay_pool))
        if len(purchases) != len(menus):
            raise ValueError("incomplete paid schedule")
        fixed = tuple(m["alternatives"].index(row[:2]) for m, row in zip(menus, purchases, strict=True))
    source = d1[0]["instance"]
    if label == "Source-Ablation":
        ledger.charge("ablation", "invalidation_op")
        eligible = False
    else:
        with metering.ResourceMonitor("D1", attempt=True):
            search = _fsm_bfs if type(source) is MFSMInstance else _cdcl
            sat, _ = search(source, MeteredLedger(parent=ledger))
        eligible = not sat
    if label == "D1-Only":
        return (), (), ()
    representation = arm["representation"]
    offer = {"Aligned": "projection", "Permuted": "routine", "Withheld": "NULL_PRIOR"}[arm["prior"]]
    can_route = (eligible and arm["mask"] and fixed is None and offer == "projection"
                 and representation != "Fixed-Old" and label in (
                     "Paid-Descendant", "Same-Pool Refit", "Paid-Value-Withholding",
                     "Stat-Field-Mask", "Equal-Cost-Dummy"))
    if can_route:
        pointers = _routing(group) if routing is None else routing
        if (len(pointers) != 2 or len(set(pointers)) != 2
                or not set(pointers) <= {m["menu_id"] for m in menus[:5]}):
            raise ValueError("out-of-stratum routing")
    else:
        pointers = ()
    tracker = FitTransitionTracker()
    pool, verified, traces = [], [], []
    for i, visible in enumerate(menus):
        key = visible["menu_id"]
        menu = group["d2_menus"][i]
        if menu["learner_view"] != visible:
            raise ValueError("unbound visible menu")
        guard = _episode("D2_MENU", key, tracker)
        choose = (lambda x: flat_select_action("P000", x)) if guard.flat_only else P000
        with metering.ResourceMonitor(key, attempt=True):
            guard.dispatch(choose(VisibleFeatures(pending_prior=offer)),
                           lambda _: ObservationRecord(payload=offer), "offer", surrounding=ledger)
            ledger.charge("selector", "param_op")
            index = int(key in pointers) if fixed is None else fixed[i]
            if index and representation == "Failed-Sham" and not tracker.extension_used:
                def sham(_):
                    _verify_link(menu, source, ledger, sham=True)
                    return ObservationRecord(payload="FAILED_O3")
                guard.dispatch(ActionTuple("EXTEND_ONCE", "projection"), sham,
                               "transition", surrounding=ledger)
            chosen, kind = visible["alternatives"][index]
            action = choose(VisibleFeatures(prior_offered=True, unprobed_slot=chosen))
            if action.probe_slot != chosen:
                raise AssertionError("selector return discarded")

            event, called = guard.dispatch(
                action, lambda _: _evaluate_purchase(group, i, index, source, ledger, null_mode),
                "purchase", surrounding=ledger)
            if not called or event.observation.probe_slot != chosen or event.evidence_id:
                raise AssertionError("missing or non-diagnostic probe")
            reply = event.observation.payload
            if (index and i < 5 and reply == "PRESERVED" and eligible
                    and representation in ("Paid-Enlarged", "Enlarged-From-Start")):
                if representation == "Paid-Enlarged" and not tracker.extension_used:
                    guard.dispatch(ActionTuple("EXTEND_ONCE", "projection"),
                                   lambda _: ObservationRecord(payload="VERIFIED"),
                                   "transition", surrounding=ledger)
                ledger.charge("verified enlargement", "dep_check", detail=chosen)
                verified.append(chosen)
            traces.extend(guard.trace)
            row = (chosen, kind, reply)
            if replay_pool is not None and replay_pool[len(pool):len(pool) + 1] != (row,):
                raise ValueError("changed paid acquisition order")
            pool.append(row)
            while replay_pool is not None and len(pool) < len(replay_pool) and replay_pool[len(pool)] in pool:
                repeat = replay_pool[len(pool)]
                ledger.charge("paid-repeat", "replay_step", 2, detail=repeat[0])
                pool.append(repeat)
    return tuple(pool), tuple(verified), tuple(traces)


def _development_replay(label, d1, ledger):
    """Fit a single local-search preference. Never export a stored example."""
    cache = {}
    use_local = 0
    for position in d1:
        root = position["instance"]
        if label in ("Dream-RSI-Replay", "D1-Only"):
            with metering.ResourceMonitor("D1 local fit", attempt=True):
                search = _fsm_bfs if type(root) is MFSMInstance else _cdcl
                direct = MeteredLedger(parent=ledger)
                sat, _ = search(root, direct)
                if label == "D1-Only":
                    use_local += int(not sat)
                    continue
                # Replay the same development question under a local template.
                trial = MeteredLedger(parent=ledger)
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


def _release(group, view, *, allow_transfer):
    """Evaluator boundary. A solver never receives the base, siblings, view label or answer."""
    if view == "Stream":
        if len(group["stream_slots"]) != 2:
            raise ValueError("incomplete stream")
        return tuple((s["learner_view"], None) for s in group["stream_slots"])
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
        inputs = None
        if allow_transfer and type(root) is MCFGInstance and root.option_domains == (4,) * 8:
            inputs = base["evaluator_sealed"]["control"]["solver_input"]
            if inputs["target"] != root or inputs["source"] != base["source"]:
                raise ValueError("wrong scored transfer client")
            _check_lift_inputs(inputs)
        rows.append((slot, inputs))
    return tuple(rows)


def _flat_tuning(public, ledger):
    """Select between direct and local template search on disjoint tuning roots."""
    costs = {}
    for candidate in ("Direct Proof-First", "CTMR-Style"):
        trial = ProjectedColdPolicy(candidate, "Aligned", "Paid-Enlarged", False,
                                    Fraction(0), spec.Q2_SCHEMA_VERSION)
        costs[candidate] = 0
        for key in ("cal", "nested_tuning"):
            result = SealedColdDeployment(trial).evaluate(public[key]["instance"], MeteredLedger(parent=ledger))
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
        sat, _ = search(root, MeteredLedger(parent=ledger))
        reply = "COUNTEREXAMPLE" if sat else "PRESERVED"
    if reply != declared:
        raise ValueError("unverified twin tape")
    return ObservationRecord(probe_slot=slot, payload=reply)


def _twin_panel(group, ledger):
    """Blind equal-interface decisions, then compare separately paid replies."""
    rows, counts = [], []
    for panel in ("I1", "R1"):
        correct = 0
        if len(group["twins"][panel]) != 10:
            raise ValueError("incomplete twin panel")
        for pair in group["twins"][panel]:
            visible = pair["learner_view"]
            if visible["interfaces"] != tuple(map(generator._interface, pair["roots"])):
                raise ValueError("unbound twin interface")
            if visible["interfaces"][0] != visible["interfaces"][1]:
                raise ValueError("distinguishable twin interfaces")
            actions, replies = [], []
            for i in range(2):
                key = f"{visible['pair_id']}/{i}"
                with metering.ResourceMonitor(key, attempt=True):
                    guard = _episode("COLD_ROOT", key)
                    features = VisibleFeatures(prior_offered=True, unprobed_slot=visible["pair_id"])
                    action = flat_select_action("P000", features) if guard.flat_only else P000(features)
                    event, called = guard.dispatch(
                        action, lambda a: _twin_reply(pair, i, a.probe_slot, panel, ledger),
                        "twin", surrounding=ledger, phase="twin")
                    if not called:
                        raise AssertionError("missing twin read")
                    actions.append(action)
                    replies.append(event.observation.payload)
            rows.append(tuple(actions))
            correct += (replies == ["UNKNOWN", "UNKNOWN"] if panel == "I1"
                        else set(replies) == {"PRESERVED", "COUNTEREXAMPLE"})
        counts.append(correct)
    return dict(pre_probe_actions=tuple(rows), impossible_unknown=counts[0], resolvable_distinguished=counts[1])


def _panel(group, formalism, arm, view, *, routing=None, erase_slot=None, null_mode=False,
           original_pool=None, original_invoice=None):
    stream = view == "Stream"
    cap = metering.STREAM_PANEL_CAP if stream else MATCHED_PANEL_CAP
    panel = MeteredLedger(cap, cap)
    prefix = MeteredLedger(cap // 2, cap // 2, parent=panel)
    label = arm["policy"]
    extra = {}
    if label == "Twin-Panel":
        extra.update(_twin_panel(group, prefix))
    if label.startswith("Cache-") or label in ("Dream-RSI-Replay", "D1-Only"):
        extra["development_weight"] = _development_replay(label, group["learner_view"]["d1_positions"], prefix)
    pool, verified, trace = _acquire(group, arm, prefix, routing=routing, replay_pool=original_pool,
                                     null_mode=null_mode)
    paid = _invoice(prefix)
    if original_pool is not None and (pool != original_pool or paid != original_invoice):
        raise ValueError("incomplete acquisition invoice")
    if label == "Paid-Value-Withholding":
        erase_slot = next(s for s, kind, _ in pool if kind == "derived")
    reads = tuple((s, k, None if s == erase_slot or label == "Equal-Cost-Dummy" else v) for s, k, v in pool)
    if label in ("P000", "Direct Proof-First", "Predecessor", "Flat-Strong") or "development_weight" in extra:
        weight = (_flat_tuning(group["learner_view"], prefix) if label == "Flat-Strong"
                  else extra.get("development_weight", Fraction()))
        policy = ProjectedColdPolicy(arm["cell_id"], arm["prior"], arm["representation"],
                                     False, weight, spec.Q2_SCHEMA_VERSION)
    else:
        policy = fit_paid_replies(reads, prefix, policy_id=arm["cell_id"], prior_mode=arm["prior"],
                                  representation_mode=arm["representation"])
    sealed = SealedColdDeployment(policy)
    invoices, outcomes = [_invoice(prefix)], []
    for slot, inputs in _release(group, view, allow_transfer=policy.use_derived_coordinate):
        ledger = MeteredLedger(parent=panel)
        result = sealed.evaluate(slot["instance"], ledger, offer=slot.get("offer", ()), solver_input=inputs)
        # ResourceMonitor forwards these records to the enclosing block.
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
        invoices.append(invoice)
        outcomes.append(result)
    total = _invoice(panel)
    if sum(i["spent_units"] for i in invoices) != total["spent_units"]:
        raise AssertionError("incomplete panel")
    rate = Fraction(sum(r["solved"] for r in outcomes), len(outcomes))
    return dict(formalism=formalism, group_id=group["group_id"], advice_view=view,
                queries=tuple(row[0] for row in pool), replies=tuple(row[2] for row in pool),
                paid_pool=pool, learner_reads=reads, acquisition_bill=paid["spent_units"],
                acquisition_invoice=paid, verified_slots=verified, acquisition_trace=trace,
                invoices=tuple(invoices), panel_invoice=total, fit=policy, deployment=policy,
                fit_count=int(label not in ("P000", "Direct Proof-First", "Predecessor")),
                outcomes=tuple(outcomes), solve_rate=rate,
                net_utility=rate - Fraction(total["spent_units"], cap), **extra)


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
    with metering.flat_execution():
        flat = _panel(group, formalism, arm, view, **intervention)
    core_wire, flat_wire = _parity_wire(core), _parity_wire(flat)
    if core_wire != flat_wire or core["invoices"] != flat["invoices"]:
        raise AssertionError("full invoice, outcomes or score parity failure")
    for path in (core, flat):
        _check_mirrors(path["acquisition_trace"],
                       (e for e in path["acquisition_invoice"]["events"] if e.phase == "episode"))
        for outcome, invoice in zip(path["outcomes"], path["invoices"][1:], strict=True):
            _check_mirrors(outcome["trace"], invoice["events"])
    digest = spec.canonical_sha256(core_wire)
    if digest != spec.canonical_sha256(flat_wire):
        raise AssertionError("parity digest mismatch")
    return dict(core, full_invoice_parity_clean=True, parity_sha256=digest)


@monitored()
def run_single_cell_fixture(suite, cell_id, *, group_index=0, advice_view=None, include_streams=True,
                            original_pool=None, original_invoice=None, namespace="fixture"):
    """One isolated cell and view. The natural panel pays for an independent fit."""
    _fixture(namespace)
    _fixture(suite.get("namespace"))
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
    result = _paired_panel(group, suite["formalism"], arm, view, **inputs)
    if include_streams:
        result["stream"] = _paired_panel(group, suite["formalism"], arm, "Stream", **inputs)
    if cell_id == "Post-Seal-Auditor":
        from .harness import run_post_seal_auditor_invariance
        trace = result["acquisition_trace"] + tuple(e for row in result["outcomes"] for e in row["trace"])
        audit = run_post_seal_auditor_invariance(trace, sealed_trace_digest=spec.canonical_sha256(trace))
        result.update(sealed_online_trace=trace, **audit["adjudications"])
    return result
