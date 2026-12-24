"""Exact Q2 fixture checks. Only the explicit Lean boundary invokes a process."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import replace
from itertools import combinations, product
from math import prod

from .spec import MCFGHardTable, MCFGInstance, MFSMInstance, _require_int

Clause = tuple[int, ...]
RUPStep = tuple[int, Clause, tuple[int, ...]]


def _validate(instance, kind):
    if type(instance) is not kind:
        raise ValueError(f"expected {kind.__name__}")
    instance.__post_init__()


def verify_mfsm_trace(instance: MFSMInstance, initial_state: int, inputs: tuple[int, ...]) -> bool:
    _validate(instance, MFSMInstance)
    if (type(initial_state) is not int or type(inputs) is not tuple
            or any(type(symbol) is not int for symbol in inputs)):
        raise ValueError("expected an integer state and tuple of integer inputs")
    if initial_state not in instance.init_states:
        return False
    state = initial_state
    for symbol in inputs:
        if not 0 <= symbol < 4:
            return False
        state = instance.transitions[state][symbol]
    return state in instance.bad_states


def verify_mfsm_invariant(instance: MFSMInstance, invariant_states: frozenset[int]) -> bool:
    _validate(instance, MFSMInstance)
    if type(invariant_states) is not frozenset or any(type(s) is not int for s in invariant_states):
        raise ValueError("expected a frozenset of integer states")
    return (all(0 <= s < len(instance.transitions) for s in invariant_states)
            and invariant_states.issuperset(instance.init_states)
            and invariant_states.isdisjoint(instance.bad_states)
            and all(invariant_states.issuperset(instance.transitions[s]) for s in invariant_states))


def mfsm_exact_reachability_oracle(
    instance: MFSMInstance,
) -> tuple[bool, tuple[int, tuple[int, ...]] | frozenset[int]]:
    """Independent multi-source BFS, with replay of the resulting certificate."""
    _validate(instance, MFSMInstance)
    queue = deque(instance.init_states)
    parents = dict.fromkeys(instance.init_states)
    bad = set(instance.bad_states)
    while queue:
        state = queue.popleft()
        if state in bad:
            reverse_path = []
            while parents[state] is not None:
                state, symbol = parents[state]
                reverse_path.append(symbol)
            path = tuple(reversed(reverse_path))
            if not verify_mfsm_trace(instance, state, path):
                raise ValueError("BFS trace failed independent replay")
            return True, (state, path)
        for symbol, successor in enumerate(instance.transitions[state]):
            if successor not in parents:
                parents[successor] = state, symbol
                queue.append(successor)
    reached = frozenset(parents)
    if not verify_mfsm_invariant(instance, reached):
        raise ValueError("BFS closure failed independent replay")
    return False, reached


def _map_error(source, source_version, expected_source_version, map_depends_on_answer):
    if (type(source_version) is not str or type(expected_source_version) is not str
            or source_version != expected_source_version or source_version != source.version_tag):
        return "STALE"
    if map_depends_on_answer is not False:
        return "ANSWER_CODED"
    return None


def verify_mfsm_simulation_transport(
    *, source: MFSMInstance, target: MFSMInstance, state_map: tuple[int, ...],
    direction: str, source_version: str, expected_source_version: str,
    map_depends_on_answer: bool = False,
) -> tuple[bool, str]:
    """Check a total, output-preserving simulation before consulting source truth."""
    _validate(source, MFSMInstance)
    _validate(target, MFSMInstance)
    error = _map_error(source, source_version, expected_source_version, map_depends_on_answer)
    if error:
        return False, error
    if direction == "TARGET_IMPLIES_SOURCE":
        domain, codomain = target, source
    elif direction == "SOURCE_IMPLIES_TARGET":
        domain, codomain = source, target
    else:
        return False, "DIRECTION"
    if (type(state_map) is not tuple or len(state_map) != len(domain.transitions)
            or any(type(s) is not int or not 0 <= s < len(codomain.transitions) for s in state_map)):
        return False, "MAP_DOMAIN"
    if len(set(state_map)) < 2:
        return False, "VACUOUS_MAP"
    # A second image used solely to label bad states does not rescue a
    # constant safe-loop shortcut, even with an empty observation interface.
    bad = set(domain.bad_states)
    if len(state_map) - len(bad) > 1 and len({
            image for state, image in enumerate(state_map) if state not in bad}) == 1:
        return False, "ANSWER_CODED"
    if domain.observables != codomain.observables:
        return False, "OBSERVABLE_INTERFACE"
    mask = sum(1 << i for i in domain.observables)
    for state, image in enumerate(state_map):
        if (state ^ image) & mask:
            return False, "OBSERVABLE"
        if state in domain.init_states and image not in codomain.init_states:
            return False, "INIT"
        for symbol, successor in enumerate(domain.transitions[state]):
            if state_map[successor] != codomain.transitions[image][symbol]:
                return False, "STEP"
        if state in domain.bad_states and image not in codomain.bad_states:
            return False, "BAD"

    positive, proof = mfsm_exact_reachability_oracle(source)
    if direction == "TARGET_IMPLIES_SOURCE":
        if positive:
            return False, "SOURCE_NOT_DENIED"
        pulled = frozenset(s for s, image in enumerate(state_map) if image in proof)
        if not verify_mfsm_invariant(target, pulled):
            return False, "PULLBACK"
    else:
        if not positive:
            return False, "SOURCE_NO_WITNESS"
        initial, inputs = proof
        if not verify_mfsm_trace(target, state_map[initial], inputs):
            return False, "TARGET_WITNESS"
    return True, "OK"


def mfsm_direct_saturation_proof(
    max_state_bits: int = 8, input_bits: int = 2, cold_cap: int = 50_000,
    proof_symbol_cap: int = 16_384,
) -> dict:
    _require_int(max_state_bits, 4, 8)
    _require_int(input_bits, 2, 2)
    for cap in (cold_cap, proof_symbol_cap):
        _require_int(cap, 0, 2**63 - 1)
    # One table pass includes both state predicates and every transition.
    states = 1 << max_state_bits
    table_pass = states * (2 + (1 << input_bits))
    # Decoding, BFS, at most N proof symbols, and one core attempt.
    common = 2 * table_pass + states + 2
    unsat = common + table_pass
    sat = common + states  # initial state plus a shortest simple trace
    saturated = max(unsat, sat) <= cold_cap and states <= proof_symbol_cap
    return dict(saturated=saturated,
                joint_solve_claim=("STRUCTURALLY_UNATTAINABLE_AT_4_8_BITS" if saturated
                                   else "SATURATION_NOT_ESTABLISHED"),
                worst_case_unsat_units=unsat, worst_case_sat_units=sat,
                worst_case_symbols=states, cold_cap=cold_cap, proof_symbol_cap=proof_symbol_cap)


def reconstruct_mcfg_cnf(instance: MCFGInstance) -> dict:
    """Reconstruct ordered, one-based clauses and invert every clause to its typed rule."""
    _validate(instance, MCFGInstance)
    domains = instance.option_domains
    var_id = {}
    clauses = []
    for i, size in enumerate(domains):
        for v in range(size):
            var_id[i, v] = len(var_id) + 1
        choices = tuple(var_id[i, v] for v in range(size))
        clauses.append(choices)
        clauses.extend((-a, -b) for a, b in combinations(choices, 2))
    clauses.extend((var_id[pin],) for pin in instance.request_pins)
    for table in instance.hard_tables:
        for row in table.forbidden_tuples:
            clauses.append(tuple(-var_id[i, v] for i, v in zip(table.scope, row, strict=True)))
    clauses = tuple(dict.fromkeys(clauses))

    # Independently decode the dictionary in domain order. A positive unit
    # denotes a pin, and a negative pair on one option denotes AMO. A ban
    # cannot collide with AMO because its option indices are distinct.
    inverse = tuple((i, v) for i, d in enumerate(domains) for v in range(d))
    if var_id != {key: j for j, key in enumerate(inverse, 1)}:
        raise ValueError("one-hot dictionary failed inverse check")
    decoded = set()
    for clause in clauses:
        if not clause or not all(0 < abs(lit) <= len(inverse) for lit in clause):
            raise ValueError("invalid indicator")
        if any((lit > 0) != (clause[0] > 0) for lit in clause):
            raise ValueError("mixed clause")
        decoded.add((clause[0] > 0, tuple(inverse[abs(lit) - 1] for lit in clause)))
    expected = {(True, (pin,)) for pin in instance.request_pins}
    for i, size in enumerate(domains):
        expected.add((True, tuple((i, v) for v in range(size))))
        for b in range(size):
            for a in range(b):
                expected.add((False, ((i, a), (i, b))))
    for table in instance.hard_tables:
        for row in table.forbidden_tuples:
            expected.add((False, tuple(zip(table.scope, row, strict=True))))
    if decoded != expected:
        raise ValueError("CNF and typed rules disagree")
    return dict(num_vars=len(inverse), var_id=var_id, clauses=clauses, bidirectional_verified=True)


def verify_mcfg_assignment(instance: MCFGInstance, assignment: tuple[int, ...]) -> bool:
    _validate(instance, MCFGInstance)
    return (type(assignment) is tuple and len(assignment) == len(instance.option_domains)
            and all(type(v) is int and 0 <= v < instance.option_domains[i]
                    for i, v in enumerate(assignment))
            and all(assignment[i] == v for i, v in instance.request_pins)
            and all(tuple(assignment[i] for i in t.scope) not in t.forbidden_tuples
                    for t in instance.hard_tables))


def mcfg_exhaustive_oracle(instance: MCFGInstance) -> tuple[bool, tuple[int, ...] | None]:
    """Enumerate typed choices independently of the CNF, propagation and maps."""
    _validate(instance, MCFGInstance)
    if prod(instance.option_domains) > 65_536:
        raise ValueError("fixture too large for exhaustive enumeration")
    rules = [(t.scope, set(t.forbidden_tuples)) for t in instance.hard_tables]
    choices = [range(d) for d in instance.option_domains]
    for i, value in instance.request_pins:
        choices[i] = (value,)
    for assignment in product(*choices):
        for scope, bans in rules:
            if tuple(map(assignment.__getitem__, scope)) in bans:
                break
        else:
            if not verify_mcfg_assignment(instance, assignment):
                raise ValueError("typed assignment failed independent replay")
            return True, assignment
    return False, None


def _local_rows(target, indices):
    """Enumerate the induced subinstance with just its own pins and surviving scopes."""
    pins = dict(target.request_pins)
    domains = [(pins[i],) if i in pins else range(target.option_domains[i]) for i in indices]
    rules = [(t.scope, set(t.forbidden_tuples)) for t in target.hard_tables
             if set(t.scope).issubset(indices)]
    for row in product(*domains):
        assignment = dict(zip(indices, row, strict=True))
        if all(tuple(assignment[i] for i in scope) not in bans for scope, bans in rules):
            yield assignment


def _quotient_error(source, target, option_map, value_maps):
    n = len(target.option_domains)
    if (type(option_map) is not tuple or type(value_maps) is not tuple
            or len(option_map) != n or len(value_maps) != n
            or any(type(j) is not int for j in option_map)
            or set(option_map) != set(range(len(source.option_domains)))):
        return "OPTION_MAP"
    if {option_map[i] for i in target.visible_options} != set(source.visible_options):
        return "VISIBLE_INTERFACE"
    fibers = [[] for _ in source.option_domains]
    for i, (j, values) in enumerate(zip(option_map, value_maps)):
        if (type(values) is not tuple or len(values) != target.option_domains[i]
                or any(type(v) is not int or not 0 <= v < source.option_domains[j] for v in values)
                or len(set(values)) < 2):
            return "VALUE_MAP"
        fibers[j].append(i)

    # A fiber must admit an internal assignment. Each such row has a
    # well-defined image independent of the representative chosen below.
    for fiber in fibers:
        supported = False
        for row in _local_rows(target, fiber):
            if len({value_maps[i][row[i]] for i in fiber}) != 1:
                return "FIBER_DISAGREEMENT"
            supported = True
        if not supported:
            return "EMPTY_FIBER"

    pins = dict(source.request_pins)
    scopes = {(i,) for i in pins} | {t.scope for t in source.hard_tables}
    for scope in sorted(scopes):
        indices = tuple(i for j in scope for i in fibers[j])
        if len(indices) == n:
            return "GLOBAL_SCOPE"
        representatives = tuple(fibers[j][0] for j in scope)
        bans = {r for t in source.hard_tables if t.scope == scope for r in t.forbidden_tuples}
        supported = False
        for row in _local_rows(target, indices):
            image = tuple(value_maps[i][row[i]] for i in representatives)
            if image in bans or any(j in pins and pins[j] != v for j, v in zip(scope, image)):
                return "LOCAL_IMPLICATION"
            supported = True
        if not supported:
            return "EMPTY_LOCAL_SUPPORT"
    return None


def verify_mcfg_quotient_transport(
    *, source: MCFGInstance, target: MCFGInstance, option_map: tuple[int, ...],
    value_maps: tuple[tuple[int, ...], ...], source_cnf_clauses: tuple[Clause, ...],
    source_lrat_steps: tuple[RUPStep, ...], target_lrat_steps: tuple[RUPStep, ...],
    source_version: str, expected_source_version: str, map_depends_on_answer: bool = False,
) -> tuple[bool, str]:
    """Check target-to-source option and value maps and replay both original roots.

    option_map[i] names the source coordinate of target option i, with value
    translation value_maps[i]. Success proves transport, without awarding credit
    for strictness, novelty, cost or reuse.
    """
    src = reconstruct_mcfg_cnf(source)
    tgt = reconstruct_mcfg_cnf(target)
    error = _map_error(source, source_version, expected_source_version, map_depends_on_answer)
    if error:
        return False, error
    error = _quotient_error(source, target, option_map, value_maps)
    if error:
        return False, error
    if (type(source_cnf_clauses) is not tuple
            or not all(_valid_clause(c, src["num_vars"]) for c in source_cnf_clauses)
            or source_cnf_clauses != src["clauses"]):
        return False, "SOURCE_CNF"
    for side, cnf, steps in (("SOURCE", src, source_lrat_steps), ("TARGET", tgt, target_lrat_steps)):
        valid, reason = verify_positive_rup_lrat(cnf["num_vars"], cnf["clauses"], steps)
        if not valid:
            return False, f"{side}_{reason}"
    return True, "OK"


def _valid_clause(clause, num_vars):
    return (type(clause) is tuple
            and all(type(lit) is int and 1 <= abs(lit) <= num_vars for lit in clause)
            and len(set(map(abs, clause))) == len(clause))


def verify_positive_rup_lrat(
    num_vars: int, base_clauses: tuple[Clause, ...], steps: tuple[RUPStep, ...],
) -> tuple[bool, str]:
    """Replay the positive-hint, addition-only fragment. No implicit propagation."""
    if (type(num_vars) is not int or not 1 <= num_vars < 2**63
            or type(base_clauses) is not tuple
            or not all(_valid_clause(c, num_vars) for c in base_clauses)):
        return False, "BASE"
    if type(steps) is not tuple or not steps:
        return False, "MISSING_EMPTY"
    clauses = list(base_clauses)
    for index, step in enumerate(steps):
        if type(step) is not tuple or len(step) != 3:
            return False, "STEP"
        cid, clause, hints = step
        if type(cid) is not int or cid != len(clauses) + 1:
            return False, "CLAUSE_ID"
        if not _valid_clause(clause, num_vars):
            return False, "CLAUSE"
        if not clause and index != len(steps) - 1:
            return False, "TRAILING_DATA"
        if type(hints) is not tuple or not hints:
            return False, "MISSING_CONFLICT"
        # Negate this clause only. Assumptions and units expire after each step.
        trail = {-lit for lit in clause}
        for position, hint in enumerate(hints):
            if type(hint) is not int or not 1 <= hint < cid:
                return False, "HINT_ID"
            unit = None
            for lit in clauses[hint - 1]:
                if lit in trail:
                    return False, "SATISFIED_HINT"
                if -lit not in trail:
                    if unit is not None:
                        return False, "NON_UNIT"
                    unit = lit
            if position == len(hints) - 1:
                if unit is not None:
                    return False, "NO_CONFLICT"
            elif unit is None:
                return False, "EARLY_CONFLICT"
            else:
                trail.add(unit)
        clauses.append(clause)
    return (True, "OK") if not clauses[-1] else (False, "MISSING_EMPTY")


# Evaluator-owned unit fixtures only. The Lean root is reconstructed directly,
# with no solver output, generated declaration or user-provided proof text.
_LEAN_UNIT = """import Std.Tactic.BVDecide.LRAT.Checker
open Std.Tactic.BVDecide.LRAT
def q2Even (x y z : Bool) : Bool := !(x ^^ y ^^ z)
theorem q2Direct : (q2Even true true true, q2Even true true false,
    q2Even true false true, q2Even false true true) = (false, true, true, true) := rfl
theorem q2Translation (a b : Bool) :
    ((a || b) && !(a && b)) = (a ^^ b) := by cases a <;> cases b <;> rfl
theorem q2Restriction (a b c : Bool) :
    ((a == b) && (b == c)) = true → (a == b) = true := by
  cases a <;> cases b <;> cases c <;> decide
theorem q2Projection (a b c : Bool) :
    q2Even a b c = ((a ^^ b) == c) := by cases a <;> cases b <;> cases c <;> rfl
def q2Root : Std.Sat.CNF Nat :=
  ⟨#[.ofLiterals [(0, true)], .ofLiterals [(0, false)]]⟩
theorem q2Denial : q2Root.Unsat :=
  check_sound #[.addEmpty 3 #[1, 2]] q2Root (by with_unfolding_all rfl)
"""


def verify_q2_lean435_boundary() -> dict:
    """Compile a parity separation and a one-variable LRAT contradiction under bwrap."""
    from hegel_dual.adapters import lean435_verifier as lean

    if re.search(r"\b(?:sorry\w*|admit|axiom|native_decide|ofReduce\w*|trustCompiler)\b", _LEAN_UNIT):
        raise ValueError("forbidden Lean shortcut")
    lean._check_pins()
    version = lean._run(("/lean/bin/lean", "--version")).require().strip()
    if not version.startswith("Lean (version 4.35.0,") or lean.COMMIT not in version:
        raise ValueError("unqualified Lean version")
    checker = "Std.Tactic.BVDecide.LRAT.check_sound"
    direct = ("q2Direct", "q2Translation", "q2Restriction", "q2Projection")
    names = (*direct, checker, "q2Denial")
    first = _LEAN_UNIT.count("\n") + 1
    source = _LEAN_UNIT + "".join(f"#print axioms {name}\n" for name in names)
    result = lean._run(lean._CHECK, source)
    result.require()
    messages = lean._messages(result)
    if result.err or len(messages) != len(names):
        raise ValueError("unexpected Lean diagnostics")
    audits = {name: lean._axioms(messages, name, line)
              for line, name in enumerate(names, first)}
    if (any(audits[name] for name in direct) or audits[checker] != lean.ALLOWED_TRUST_AXIOMS
            or not audits["q2Denial"] <= lean.ALLOWED_TRUST_AXIOMS):
        raise ValueError("unexpected Lean dependencies")
    return dict(passed=True, version=version, direct_axioms=sorted(audits["q2Direct"]),
                lrat_axioms=sorted(audits["q2Denial"]), checker_axioms=sorted(audits[checker]),
                theorem_axioms={name: sorted(axioms) for name, axioms in audits.items()})


def _bits(point, width):
    _require_int(point, 0, (1 << width) - 1)
    return tuple((point >> i) & 1 for i in range(width))


def _presence(mask, width):
    if (type(mask) is not tuple or len(mask) != width
            or any(type(x) is not int or x not in (0, 1) for x in mask)):
        raise ValueError("invalid presence vector")
    return mask


def _face_assignment(root, mask, values):
    """Bind just the retained pins and tables. Absent variables are inert.

    Keep original indices and domains even for faces with fewer than four
    options. Fill unused slots only after checking the exact witness width.
    """
    active = tuple(i for i, present in enumerate(mask) if present)
    if type(values) is not tuple or len(values) != len(active):
        return False
    face = replace(root, instance_id=root.instance_id + "/face/" + "".join(map(str, mask)),
                   visible_options=tuple(i for i in root.visible_options if mask[i]),
                   request_pins=tuple(p for p in root.request_pins if mask[p[0]]),
                   hard_tables=tuple(t for t in root.hard_tables if set(t.scope) <= set(active)))
    lifted = list(root.defaults)
    for i, value in zip(active, values):
        lifted[i] = value
    return verify_mcfg_assignment(face, tuple(lifted))


def _check_obstruction(instance, support):
    # A denial on H excludes every superset. A satisfying one-deletion
    # assignment on the full face restricts to every subface missing that bit.
    width = len(instance.option_domains)
    if next(_local_rows(instance, support), None) is not None:
        return False
    for omitted in support:
        active = tuple(i for i in range(width) if i != omitted)
        mask = tuple(int(i != omitted) for i in range(width))
        row = next(_local_rows(instance, active), None)
        if row is None or not _face_assignment(instance, mask, tuple(row[i] for i in active)):
            return False
    return True


def verify_enlargement_o1_o5(
    *, instance: MFSMInstance | MCFGInstance, excluded_point: int | tuple[int, ...],
    witnesses: dict, protected_core: tuple, old_items: tuple[MCFGHardTable, ...],
    preserved_items: tuple[MCFGHardTable, ...], derived_scope: tuple[int, ...] = (),
    accepted_parity: int = 0, quotient: dict | None = None,
) -> tuple[bool, str]:
    """Check a raw-bit table extension, with no caller-supplied truth flags.

    FSM points are states. The new Boolean coordinate is XOR on derived_scope.
    CFG points are presence vectors. Witnesses pair each vector with values in
    increasing retained-option order. Supply the full quotient verifier kwargs.
    On a presence face derived_scope is the obstruction H (default all options).
    The new predicate excludes exactly the masks containing H.
    Old items use hard-table IDs, scopes and forbidden rows over binary inputs.
    """
    fsm = type(instance) is MFSMInstance
    _validate(instance, MFSMInstance if fsm else MCFGInstance)
    n = instance.state_bits if fsm else len(instance.option_domains)
    scopes = {s for k in (1, 2) for s in combinations(range(n), k)}
    if (type(old_items) is not tuple or type(preserved_items) is not tuple
            or old_items != preserved_items):
        return False, "O1"
    for table in old_items + preserved_items:
        _validate(table, MCFGHardTable)
        if (tuple(sorted(table.scope)) not in scopes
                or any(v > 1 for row in table.forbidden_tuples for v in row)):
            return False, "O1"

    def old_accepts(bits):
        return all(tuple(bits[i] for i in t.scope) not in t.forbidden_tuples for t in old_items)

    if type(protected_core) is not tuple or not protected_core:
        return False, "O4"
    if (type(witnesses) is not dict or set(witnesses) != scopes
            or any(type(s) is not tuple or any(type(i) is not int for i in s) for s in witnesses)):
        return False, "O5_SCOPE"
    if (type(derived_scope) is not tuple
            or any(type(i) is not int or not 0 <= i < n for i in derived_scope)
            or len(set(derived_scope)) != len(derived_scope)):
        return False, "O3_COORDINATE"
    if fsm:
        excluded = _bits(excluded_point, n)
        if excluded_point not in instance.bad_states or quotient is not None:
            return False, "O2"
        _require_int(accepted_parity, 0, 1)
        if len(derived_scope) < 3:
            return False, "O3_COORDINATE"
        sat, reached = mfsm_exact_reachability_oracle(instance)
        if sat:
            return False, "O3"
        accepted = {_bits(s, n) for s in reached}
        invariant = frozenset(
            s for s in range(1 << n) if old_accepts(_bits(s, n))
            and sum((s >> i) & 1 for i in derived_scope) % 2 == accepted_parity)
        if not verify_mfsm_invariant(instance, invariant):
            return False, "O3_INVARIANT"
        core = tuple(_bits(s, n) for s in protected_core)
    else:
        excluded = _presence(excluded_point, n)
        support = derived_scope or tuple(range(n))
        if len(support) < 3 or not all(excluded[i] for i in support):
            return False, "O2"
        if (type(quotient) is not dict or quotient.get("target") != instance
                or not verify_mcfg_quotient_transport(**quotient)[0]):
            return False, "O3_QUOTIENT"
        if not _check_obstruction(instance, support):
            return False, "O3_FACE"
        # An old injection must cover H, else it denies a feasible subface.
        # Even the largest available source domains must fit all target
        # values on H. Fail closed if this size argument is inconclusive.
        source = quotient["source"]
        source_support = tuple(range(len(source.option_domains)))
        # Any purported full injection would still work on the restricted
        # denial. Discard irrelevant options before comparing domain sizes.
        for i in source_support:
            smaller = tuple(j for j in source_support if j != i)
            if next(_local_rows(source, smaller), None) is None:
                source_support = smaller
        sizes = sorted((source.option_domains[i] for i in source_support), reverse=True)
        required = sorted((instance.option_domains[i] for i in support), reverse=True)
        if len(sizes) >= len(required) and all(a <= b for a, b in zip(required, sizes)):
            return False, "O2_INJECTION_NOT_EXCLUDED"
        accepted = {mask for mask in product((0, 1), repeat=n)
                    if not all(mask[i] for i in support)}
        core = tuple(_presence(mask, n) for mask in protected_core)

    if not all(map(old_accepts, accepted)):
        return False, "O1_REPLAY"
    if not old_accepts(excluded):
        return False, "O2"
    if not accepted.issuperset(core):
        return False, "O4_CORE"
    examples = set()
    for scope, witness in witnesses.items():
        if fsm:
            point = _bits(witness, n)
            # Rebind the reachability question to this point alone. The BFS
            # certificate replays the trace against that singleton predicate.
            query = replace(instance, bad_states=(witness,))
            if not mfsm_exact_reachability_oracle(query)[0]:
                return False, "O5_UNREACHABLE"
        else:
            if type(witness) is not tuple or len(witness) != 2:
                return False, "O5_BINDING"
            point = _presence(witness[0], n)
            if point not in accepted or not _face_assignment(instance, point, witness[1]):
                return False, "O5_BINDING"
        if point not in accepted or any(point[i] != excluded[i] for i in scope):
            return False, "O5_AGREEMENT"
        if any(point):
            examples.add(point)
    # Every signed/constant or single-option recoding of a unary/binary
    # table reads at most these same two raw inputs. Thus each sound table
    # admits the excluded point, and so does their conjunction.
    return (True, "OK") if len(examples) >= 2 else (False, "O4_EXAMPLES")
