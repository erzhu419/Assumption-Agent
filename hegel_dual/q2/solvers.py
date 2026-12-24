"""Metered offline Q2 solvers, parameter-only deployment and fixture controls."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, fields
from fractions import Fraction
from math import comb, prod

from hegel_dual.controls.flat_exact import FlatState
from hegel_dual.core.schema import ActionTuple, CoreState, ObservationRecord, VisibleFeatures
from hegel_dual.policy.policies import P000

from . import spec
from .metering import (
    COLD_CLIENT_CAP, MATCHED_PANEL_CAP, MATCHED_PREFIX_CAP, PROOF_SYMBOL_CAP,
    CoreEpisodeGuard, FitTransitionTracker, MeteredLedger, ProofSymbolCapExceededError,
    SurroundingBudgetExceededError, reconstruct_and_verify_invoice,
)
from .spec import MCFGInstance, MFSMInstance
from .verifiers import (
    reconstruct_mcfg_cnf, verify_mcfg_assignment, verify_mcfg_quotient_transport,
    verify_mfsm_invariant, verify_mfsm_simulation_transport, verify_mfsm_trace,
    verify_positive_rup_lrat,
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
    return dict(result, units_spent=ledger.spent_units, symbols_spent=ledger.spent_symbols)


def _fsm_bfs(instance, ledger):
    # Decode the two state predicates and four input columns per state.
    ledger.charge("decode", "table_transition", 6 * len(instance.transitions))
    instance.__post_init__()
    ledger.charge("bfs", "index_op", len(instance.init_states))
    queue = deque(instance.init_states)
    parent = dict.fromkeys(instance.init_states)
    bad = set(instance.bad_states)
    while queue:
        ledger.charge("bfs", "index_op")
        state = queue.popleft()
        if state in bad:
            path = []
            while parent[state] is not None:
                state, symbol = parent[state]
                path.append(symbol)
            proof = state, tuple(reversed(path))
            _symbols(ledger, 1 + len(path))
            ledger.charge("trace", "verifier_call")
            ledger.charge("trace", "replay_step", 1 + len(path))
            if not verify_mfsm_trace(instance, *proof):
                raise AssertionError("invalid shortest trace")
            return True, proof
        ledger.charge("bfs", "table_transition", 4)
        for symbol, successor in enumerate(instance.transitions[state]):
            if successor not in parent:
                parent[successor] = state, symbol
                queue.append(successor)
    invariant = frozenset(parent)
    _symbols(ledger, len(invariant))
    if not _check_invariant(instance, invariant, ledger):
        raise AssertionError("invalid BFS closure")
    return False, invariant


def _check_invariant(instance, invariant, ledger):
    ledger.charge("invariant", "verifier_call")
    ledger.charge("invariant", "replay_step",
                  len(instance.init_states) + len(instance.bad_states) + 4 * len(invariant))
    return verify_mfsm_invariant(instance, invariant)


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


def _bill_replay(widths, steps, ledger, *, supplied):
    """Index only the clauses named by each positive hint, in replay order."""
    lengths = [0, *widths]
    if type(steps) is not tuple:
        raise _Refused("STEP")
    for step in steps:
        if type(step) is not tuple or len(step) != 3:
            raise _Refused("STEP")
        _, row, hints = step
        if type(row) is not tuple or type(hints) is not tuple:
            raise _Refused("STEP")
        if supplied:
            _symbols(ledger, 1 + len(row) + len(hints))
        ledger.charge("rup", "replay_step", 1 + len(hints))
        for hint in hints:
            if type(hint) is not int or not 0 < hint < len(lengths):
                raise _Refused("HINT_ID")
            if lengths[hint]:
                ledger.charge("rup", "literal_inspect", lengths[hint])
        lengths.append(len(row))
    ledger.charge("rup", "verifier_call")


def _assignment_ok(instance, assignment, ledger):
    _symbols(ledger, len(assignment))
    ledger.charge("assignment", "verifier_call")
    ledger.charge("assignment", "tuple_inspect",
                  len(assignment) + len(instance.request_pins) +
                  sum(len(t.forbidden_tuples) for t in instance.hard_tables))
    return verify_mcfg_assignment(instance, assignment)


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

    def install(clause):
        cid = len(rows)
        ledger.charge("install", "literal_inspect", len(clause))
        rows.append(list(clause))
        for lit in clause:
            activity[abs(lit)] += 1
        if len(clause) >= 2:
            for lit in clause[:2]:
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
            false = -trail[head]
            head += 1
            for cid in tuple(watches[false]):
                row = rows[cid]
                ledger.charge("watch", "literal_inspect")
                if row[0] == false:
                    row[0], row[1] = row[1], row[0]
                ledger.charge("watch", "literal_inspect")
                other = row[0]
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

    conflict = None
    for clause in base:
        cid = install(clause)
        if len(clause) == 1 and not conflict:
            lit = clause[0]
            if value[abs(lit)] == -lit:
                conflict = cid
            elif not value[abs(lit)]:
                push(lit, cid)

    while True:
        conflict = conflict or propagate()
        if not conflict:
            ledger.charge("decision", "index_op", n)
            free = [v for v in range(1, n + 1) if not value[v]]
            if not free:
                assignment = tuple(next(v for v in range(d) if value[cnf["var_id"][i, v]] > 0)
                                   for i, d in enumerate(instance.option_domains))
                if not _assignment_ok(instance, assignment, ledger):
                    raise AssertionError("CDCL assignment failed typed verification")
                return True, assignment
            level += 1
            push(max(free, key=activity.__getitem__), None)
            continue

        ledger.charge("analyze", "conflict_analyze")
        ledger.charge("analyze", "literal_inspect", len(rows[conflict]))
        cut = set(rows[conflict])
        hints = [conflict]
        for pivot in reversed(trail):
            if -pivot not in cut:
                continue
            here = depth[abs(pivot)]
            if here and (here < level or sum(depth[abs(lit)] == level for lit in cut) == 1):
                continue
            cause = reason[abs(pivot)]
            ledger.charge("resolve", "conflict_analyze")
            ledger.charge("resolve", "literal_inspect", len(rows[cause]))
            hints.append(cause)
            cut.remove(-pivot)
            cut.update(lit for lit in rows[cause] if lit != pivot)

        learned = tuple(sorted(cut, key=lambda lit: (-depth[abs(lit)], abs(lit))))
        _symbols(ledger, 1 + len(learned) + len(hints))
        steps.append((len(rows), learned, tuple(reversed(hints))))
        if not learned:
            proof = tuple(steps)
            _bill_replay(map(len, base), proof, ledger, supplied=False)
            valid, error = verify_positive_rup_lrat(n, base, proof)
            if not valid:
                raise AssertionError(f"CDCL proof failed independent replay: {error}")
            return False, proof

        level = depth[abs(learned[1])] if len(learned) > 1 else 0
        while trail and depth[abs(trail[-1])] > level:
            value[abs(trail.pop())] = 0
        head = len(trail)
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


def _quotient(args, ledger):
    source, target = args["source"], args["target"]
    options, values = args["option_map"], args["value_maps"]
    ledger.charge("quotient", "map_check", len(target.option_domains) + sum(target.option_domains))
    if (type(options) is not tuple or type(values) is not tuple
            or len(options) != len(target.option_domains)
            or any(type(i) is not int for i in options)
            or set(options) != set(range(len(source.option_domains)))):
        raise _Refused("OPTION_MAP")

    # Full local products of the induced fibers, respecting actual request
    # pins. A row pays for enumeration and for checking the local map.
    pinned = dict(target.request_pins)
    pins = {(i,) for i, _ in source.request_pins}
    scopes = pins | {table.scope for table in source.hard_tables}
    for scope in (*((j,) for j in range(len(source.option_domains))), *sorted(scopes)):
        size = prod(d for i, d in enumerate(target.option_domains)
                    if i not in pinned and options[i] in scope)
        ledger.charge("fiber", "tuple_inspect", size)
        ledger.charge("fiber", "map_check", size)

    # The frozen verifier reconstructs both roots and invokes
    # verify_positive_rup_lrat once per root. Charge each operation once.
    for instance, side in ((source, "source"), (target, "target")):
        _translation(instance, ledger)
        _bill_replay(_cnf_widths(instance), args[side + "_lrat_steps"], ledger, supplied=True)
    ledger.charge("quotient", "verifier_call")
    valid, reason = verify_mcfg_quotient_transport(
        source=source, target=target, option_map=options, value_maps=values,
        source_cnf_clauses=args["source_cnf_clauses"],
        source_lrat_steps=args["source_lrat_steps"], target_lrat_steps=args["target_lrat_steps"],
        source_version=args["source_version"], expected_source_version=args["expected_source_version"],
        map_depends_on_answer=args.get("map_depends_on_answer", False))
    if not valid:
        raise _Refused(reason)
    return False, args["target_lrat_steps"]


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

    # Domain, observable, init, bad and all four simulation obligations.
    ledger.charge("simulation", "map_check", 8 * len(target.transitions))
    # The frozen checker also performs its own source BFS and two replays.
    ledger.charge("simulation", "table_transition", 6 * len(source.transitions))
    ledger.charge("simulation", "replay_step", 6 * (len(source.transitions) + len(target.transitions)))
    ledger.charge("simulation", "verifier_call", 3)
    valid, reason = verify_mfsm_simulation_transport(
        source=source, target=target, state_map=mapping, direction=args["direction"],
        source_version=args["source_version"], expected_source_version=args["expected_source_version"],
        map_depends_on_answer=args.get("map_depends_on_answer", False))
    if not valid:
        raise _Refused(reason)
    ledger.charge("pullback", "map_check", len(mapping))
    pulled = frozenset(s for s, image in enumerate(mapping) if image in invariant)
    _symbols(ledger, len(pulled))
    if not _check_invariant(target, pulled, ledger):
        raise _Refused("PULLBACK")
    return False, pulled


def solve_with_certified_transport(transport: dict, ledger: MeteredLedger, *,
                                   source_invariant=None, namespace: str = "fixture") -> dict:
    """Check supplied T-_C0 material against its original typed roots."""
    _fixture(namespace)
    ledger = _terminal_ledger(ledger)
    args = transport.get("transport", transport)
    target = args["target"]

    def check():
        ledger.charge("binding", "dep_check", 2)
        if any(transport.get(key, args[key]) != args[key] for key in ("source", "target")):
            raise _Refused("ROOT_BINDING")
        version = args["source_version"]
        if version != args["expected_source_version"] or version != args["source"].version_tag:
            raise _Refused("STALE")
        if args.get("map_depends_on_answer", False) is not False:
            raise _Refused("ANSWER_CODED")
        if type(target) is MFSMInstance:
            return _simulation(args, ledger, source_invariant)
        return _quotient(args, ledger)

    return _attempt(target, ledger, check)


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
                or self.representation_mode not in spec.REPRESENTATION_CONDITIONS):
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

    def evaluate(self, root, ledger, *, namespace="fixture"):
        _fixture(namespace)
        ledger = _terminal_ledger(ledger)
        if self.policy.policy_id in ("Direct Proof-First", "P000"):
            direct = solve_mfsm_direct_bfs if type(root) is MFSMInstance else solve_mcfg_direct_cdcl
            return direct(root, ledger)

        def solve():
            ledger.charge("inference", "param_op")
            if self.policy.use_derived_coordinate and self.policy.routing_weight > 0:
                candidate = _parity_candidate if type(root) is MFSMInstance else _cycle_candidate
                result = candidate(root, ledger)
                if result is not None:
                    return result
            return _fsm_bfs(root, ledger) if type(root) is MFSMInstance else _cdcl(root, ledger)

        return _attempt(root, ledger, solve)


def fit_paid_replies(paid_pool, ledger, *, policy_id="Paid-Descendant", prior_mode="Aligned",
                     representation_mode="Paid-Enlarged", namespace="fixture") -> ProjectedColdPolicy:
    """Fit once in observed order. Erasure removes the value at the first read."""
    _fixture(namespace)
    total = count = 0
    for _, kind, reply in paid_pool:
        ledger.charge("fit", "fit_op")
        if kind not in ("routine", "derived") or reply not in (
                "PRESERVED", "COUNTEREXAMPLE", "UNKNOWN", None):
            raise ValueError("unexpected paid observation")
        if kind == "derived":
            ledger.charge("fit", "param_op")
            total += int(reply == "PRESERVED") - int(reply == "COUNTEREXAMPLE")
            count += 1
    weight = Fraction(total, max(1, count))
    ledger.charge("projection", "param_op", 2)
    return project_cold_policy(dict(
        policy_id=policy_id, prior_mode=prior_mode, representation_mode=representation_mode,
        use_derived_coordinate=(weight > 0 and representation_mode in (
            "Paid-Enlarged", "Enlarged-From-Start")),
        routing_weight=weight, background_version=spec.Q2_SCHEMA_VERSION))


def _parity_candidate(root, ledger):
    # Try an immediate violation, then expand the high-bit parity coordinate.
    initial = root.init_states[0]
    ledger.charge("coordinate", "table_transition")
    if root.transitions[initial][0] in root.bad_states:
        _symbols(ledger, 2)
        ledger.charge("coordinate", "replay_step", 2)
        ledger.charge("coordinate", "verifier_call")
        if verify_mfsm_trace(root, initial, (0,)):
            return True, (initial, (0,))
    ledger.charge("coordinate", "param_op", len(root.transitions))
    invariant = frozenset(s for s in range(len(root.transitions)) if (s >> 3).bit_count() % 2 == 0)
    _symbols(ledger, len(invariant))
    if _check_invariant(root, invariant, ledger):
        return False, invariant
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
    return dict(totals, events=events)


def _flat_tuning(group, ledger):
    """Independent flat selection between two complete, unrestricted strategies."""
    costs = [0, 0]
    for key in ("cal", "nested_tuning"):
        root = group[key]["instance"]
        for i in range(2):
            trial = MeteredLedger(parent=ledger)
            policy = ProjectedColdPolicy("Flat-Strong", "Aligned", "Paid-Enlarged",
                                         bool(i), Fraction(i), spec.Q2_SCHEMA_VERSION)
            result = SealedColdDeployment(policy).evaluate(root, trial)
            units = _invoice(trial)["spent_units"]
            costs[i] += units if result["solved"] else COLD_CLIENT_CAP
    ledger.charge("flat-select", "fit_op", 2)
    return costs[1] < costs[0]


def _verify_link(menu, source, proof, ledger, sham=False):
    args = menu["transport"]
    ledger.charge("link", "dep_check", 2)
    if args["source"] != source or args["target"] != menu["target"]:
        raise ValueError("wrong transfer endpoint")
    try:
        if type(source) is MFSMInstance:
            if sham:
                args = dict(args, state_map=(0,) * len(args["state_map"]))
            _simulation(args, ledger, proof)
        else:
            if sham:
                args = dict(args, value_maps=tuple((0,) * len(row) for row in args["value_maps"]))
            _quotient(args, ledger)
    except _Refused:
        if not sham:
            raise ValueError("uncertified routing pointer") from None
        ledger.charge("sham", "failure_charge")
        return False
    if sham:
        raise AssertionError("constant sham map verified")
    return True


def _menu_reply(menu, index):
    """Evaluator-side replay. Return only the selected checked tape value."""
    source, target = menu["source"], menu["target"]
    args = menu["transport"]
    if (source, target) != (args["source"], args["target"]):
        raise ValueError("unbound probe")
    fsm = type(source) is MFSMInstance
    if not index:
        if fsm:
            verified = args["state_map"][target.transitions[0][1]] == source.transitions[0][1]
        else:
            verified = target.hard_tables[0] == source.hard_tables[0]
        reply = "PRESERVED" if verified else "UNKNOWN"
    else:
        check = verify_mfsm_simulation_transport if fsm else verify_mcfg_quotient_transport
        linked, reason = check(**args)
        reply = "PRESERVED" if linked else "COUNTEREXAMPLE"
        if not linked:
            proof = menu["proof"]
            if fsm:
                contrary = reason == "STEP" and verify_mfsm_trace(target, *proof)
            else:
                image = tuple(m[v] for m, v in zip(args["value_maps"], proof, strict=True))
                contrary = (reason == "LOCAL_IMPLICATION" and verify_mcfg_assignment(target, proof)
                            and not verify_mcfg_assignment(source, image))
            if not contrary:
                raise ValueError("refusal is not a counterexample")
    slot = menu["alternatives"][index]
    if slot["reply"] != reply:
        raise ValueError("unverified reply")
    return ObservationRecord(probe_slot=slot["slot_id"], payload=reply)


def _acquire(group, label, arm, mask, ledger, replay_pool):
    # Seal the entire open-loop purchase order before touching D1. No pointer
    # or derivative is read on this path, even for a z=1 request.
    menus = group["d2_menus"]
    fixed = None
    if arm["schedule"] == "Open-Loop":
        fixed = tuple(1 if label == "Batch" else i % 2 for i in range(len(menus)))
    if len(menus) != 10 or len(group["d1_positions"]) != 20:
        raise ValueError("incomplete D1 or D2 schedule")
    if label in ("Direct Proof-First", "Flat-Strong"):
        return ()

    source = group["d1_positions"][0]["instance"]
    search = _fsm_bfs if type(source) is MFSMInstance else _cdcl
    sat, proof = search(source, MeteredLedger(parent=ledger))
    if label == "Source-Ablation":
        # Fork before discovery or acquisition. Nothing computed below this
        # point can consult source evidence through the learner interface.
        ledger.charge("ablation", "invalidation_op")
        source = proof = None
    eligible = (source is not None and not sat and label not in (
        "Local-Only", "Positive-Only", "P000") and mask and fixed is None)
    prior = arm["prior"]
    templates = {"Aligned": ("projection", "routine"), "Permuted": ("routine", "projection"),
                 "Withheld": ()}[prior]
    representation = arm["representation"]
    tracker = FitTransitionTracker()
    enlarged = representation == "Enlarged-From-Start"
    pool = []
    for i, menu in enumerate(menus):
        guard = _episode("D2_MENU", menu["menu_id"], tracker)
        offer = templates[0] if templates else "NULL_PRIOR"
        offer_action = (P000(VisibleFeatures(pending_prior=offer)) if label == "P000"
                        else ActionTuple("OFFER_PRIOR", offer))
        guard.dispatch(offer_action, lambda _: ObservationRecord(payload=offer), "offer", surrounding=ledger)
        ledger.charge("selector", "param_op")
        index = 0 if fixed is None else fixed[i]
        if (eligible and offer == "projection" and representation != "Fixed-Old"
                and menu["checked_neg_link"]):
            if not enlarged and not tracker.extension_used:
                def discover(_):
                    ok = _verify_link(menu, source, proof, ledger, representation == "Failed-Sham")
                    return ObservationRecord(payload="VERIFIED" if ok else "FAILED_O3")

                event, _ = guard.dispatch(ActionTuple("EXTEND_ONCE", "projection"), discover,
                                          "transition", surrounding=ledger)
                enlarged = event.observation.payload == "VERIFIED"
            elif enlarged:
                _verify_link(menu, source, proof, ledger)
            index = int(enlarged)
        chosen = menu["alternatives"][index]
        action = (P000(VisibleFeatures(prior_offered=True, unprobed_slot=chosen["slot_id"]))
                  if label == "P000" else ActionTuple("REQUEST_PROBE", probe_slot=chosen["slot_id"]))
        event, called = guard.dispatch(action, lambda _: _menu_reply(menu, index),
                                       "purchase", surrounding=ledger)
        if not called or event.observation.probe_slot != action.probe_slot:
            raise AssertionError("missing paid probe")
        row = action.probe_slot, chosen["kind"], event.observation.payload
        if replay_pool is not None and replay_pool[len(pool):len(pool) + 1] != (row,):
            raise ValueError("changed paid acquisition order")
        pool.append(row)
        # An interleaved paid repeat replays a previously observed row. It
        # never grants another probe or opens another episode for that menu.
        while replay_pool is not None and len(pool) < len(replay_pool) and replay_pool[len(pool)] in pool:
            repeat = replay_pool[len(pool)]
            ledger.charge("paid-repeat", "replay_step", 2, detail=repeat[0])
            pool.append(repeat)
    return tuple(pool)


def run_single_cell_fixture(group: dict, policy_id: str, *, z: int = 1, paid_pool=None,
                            acquisition_bill=None, namespace: str = "fixture") -> dict:
    """One isolated eight-base fixture fit. Scores include the full paid prefix."""
    _fixture(namespace)
    _fixture(group.get("namespace", "fixture"))
    if type(z) is not int or z not in (0, 1):
        raise ValueError("invalid mask")
    manifest = spec.build_comparison_manifest()
    names = {**manifest["primary_comparators"], **manifest["ancillary_controls"],
             "Paid-Descendant": manifest["aligned_paid_descendant"]}
    cell = names.get(policy_id, policy_id)
    if cell not in names.values() and cell not in {c["cell_id"] for c in manifest["factorial_cells"]}:
        raise ValueError("unknown comparator or control")
    arm = manifest["arms"][cell]
    label = arm["policy"]
    if (paid_pool is not None or acquisition_bill is not None) and (
            label != "Same-Pool Refit" or type(paid_pool) is not tuple or type(acquisition_bill) is not int):
        raise ValueError("expected the original ordered paid pool and bill")
    panel = MeteredLedger(MATCHED_PANEL_CAP, MATCHED_PANEL_CAP)
    prefix = MeteredLedger(MATCHED_PREFIX_CAP, MATCHED_PREFIX_CAP, parent=panel)
    pool = _acquire(group, label, arm, z and arm["mask"], prefix, paid_pool)
    if paid_pool is not None and (pool != paid_pool or acquisition_bill != prefix.spent_units):
        raise ValueError("incomplete acquisition invoice")
    paid = prefix.spent_units

    if label in ("P000", "Direct Proof-First"):
        policy = ProjectedColdPolicy(label, arm["prior"], arm["representation"],
                                     False, Fraction(0), spec.Q2_SCHEMA_VERSION)
    elif label == "Flat-Strong":
        use = _flat_tuning(group, prefix)
        policy = ProjectedColdPolicy(label, arm["prior"], arm["representation"], use,
                                     Fraction(use), spec.Q2_SCHEMA_VERSION)
    else:
        policy = fit_paid_replies(pool, prefix, policy_id=label, prior_mode=arm["prior"],
                                  representation_mode=arm["representation"])
    sealed = SealedColdDeployment(policy)
    outcomes, invoices = [], [_invoice(prefix)]
    for base in group["bases"]:
        ledger = MeteredLedger(parent=panel)
        result = sealed.evaluate(base["target"], ledger)
        invoices.append(_invoice(ledger))
        if type(result["proof"]) is frozenset:
            result["proof"] = tuple(sorted(result["proof"]))
        outcomes.append(result)
    if len(outcomes) != 8 or sum(i["spent_units"] for i in invoices) != _invoice(panel)["spent_units"]:
        raise AssertionError("incomplete matched panel")
    rate = Fraction(sum(r["solved"] for r in outcomes), len(outcomes))
    return dict(queries=tuple(row[0] for row in pool), replies=tuple(row[2] for row in pool),
                paid_pool=pool, acquisition_bill=paid, invoices=tuple(invoices),
                fit_count=int(label not in ("P000", "Direct Proof-First")), fit=policy,
                deployment=policy, outcomes=tuple(outcomes), solve_rate=rate,
                net_utility=rate - Fraction(panel.spent_units, MATCHED_PANEL_CAP))
