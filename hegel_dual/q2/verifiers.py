"""Exact Q2 fixture checks. Only the explicit Lean boundary invokes a process."""

from __future__ import annotations

import re
from collections import Counter, deque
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


_TRIVIAL_FSM = "ANSWER_CODED_OR_TRIVIAL_MAP"
_TRIVIAL_CFG = "TRIVIAL_TWIN_COLLAPSE_OR_NO_STRICT_GAP"


def _affine_state_map(images, bits):
    """Recover all output masks at once from zero and the unit vectors.

    Column j contains the coefficient of input bit j in each output bit.
    Clearing the low set bit reduces every check to a smaller vertex, so
    induction checks the resulting affine expressions on the entire cube.
    """
    columns = {1 << j: images[1 << j] ^ images[0] for j in range(bits)}
    for state in range(1, 1 << bits):
        bit = state & -state
        if images[state] != images[state ^ bit] ^ columns[bit]:
            return False
    return True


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
    if not _affine_state_map(state_map, domain.state_bits):
        return False, _TRIVIAL_FSM
    if domain.observables != codomain.observables:
        return False, "OBSERVABLE_INTERFACE"
    mask = sum(1 << i for i in domain.observables)
    if direction == "TARGET_IMPLIES_SOURCE":
        # A denial needs the entire initialized closure. A counterexample
        # trace ends early, so independently close the same graph in that case.
        hit, reached = mfsm_exact_reachability_oracle(target)
        if hit:
            _, reached = mfsm_exact_reachability_oracle(replace(target, bad_states=()))
        if ((len(reached) >= 2 and len({state_map[s] for s in reached}) <= 1)
                or any((s ^ state_map[s]) & mask for s in reached)):
            return False, _TRIVIAL_FSM
    if len(set(state_map)) < 2:
        return False, "VACUOUS_MAP"
    # A second image used solely to label bad states does not rescue a
    # constant safe-loop shortcut, even with an empty observation interface.
    bad = set(domain.bad_states)
    if len(state_map) - len(bad) > 1 and len({
            image for state, image in enumerate(state_map) if state not in bad}) == 1:
        return False, _TRIVIAL_FSM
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

    # Different spellings of state or client IDs provide no gap. With
    # equal carriers require an actual refinement of init or bad. This
    # also excludes copies submitted with a non-bijective endomorphism.
    if (len(domain.transitions) == len(codomain.transitions)
            and len(domain.init_states) == len(codomain.init_states)
            and len(domain.bad_states) == len(codomain.bad_states)):
        return False, _TRIVIAL_FSM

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


def _encode_rules(domains, pins, tables, *, charge=None, verify_inverse=False):
    """One-hot rows in first-occurrence order, including singleton quotient classes."""
    var_id = {}
    inverse = []
    for i, size in enumerate(domains):
        if charge is not None:
            charge("variables", "index_op", 1 + size)
        for value in range(size):
            var_id[i, value] = len(var_id) + 1
    if verify_inverse:
        # Independent numbering by domain order, without consulting var_id.
        for i, size in enumerate(domains):
            if charge is not None:
                charge("inverse dictionary", "index_op", 1 + size)
            inverse.extend((i, value) for value in range(size))

    def emit(positive, scope, values):
        if charge is not None:
            charge("cnf", "translation_op", 1 + len(scope))
        sign = 1 if positive else -1
        clause = tuple(sign * var_id[key] for key in zip(scope, values, strict=True))
        if verify_inverse:
            # Check each emitted indicator once against its original typed rule.
            if charge is not None:
                charge("inverse", "literal_inspect", len(clause))
            for lit, i, value in zip(clause, scope, values, strict=True):
                if (not 1 <= abs(lit) <= len(inverse) or (lit > 0) != positive
                        or inverse[abs(lit) - 1] != (i, value)):
                    raise ValueError("CNF and typed rules disagree")
        return clause

    def clauses():
        for i, size in enumerate(domains):
            if charge is not None:
                charge("domains", "index_op", 1)
            choices = range(size)
            yield emit(True, (i,) * size, choices)
            for pair in combinations(choices, 2):
                yield emit(False, (i, i), pair)
        for i, value in pins:
            yield emit(True, (i,), (value,))
        # Typed rows are unique within each table. Only repeated scopes
        # can produce duplicate bans. No ban can equal a pin or an AMO.
        if charge is not None and tables:
            charge("scope index", "index_op", len(tables))
        occurrences = Counter(scope for scope, _ in tables)
        seen = set()
        for scope, rows in tables:
            if charge is not None:
                charge("table lookup", "index_op", 1)
            shared = occurrences[scope] > 1
            for row in rows:
                if shared:
                    if charge is not None:
                        charge("duplicate check", "index_op", 1)
                    if (scope, row) in seen:
                        continue
                    seen.add((scope, row))
                yield emit(False, scope, row)

    return var_id, tuple(clauses())


def reconstruct_mcfg_cnf(instance: MCFGInstance, *, charge=None) -> dict:
    """Validate, encode and invert each typed rule. charge takes (phase, op, count)."""
    if charge is not None:
        charge("cnf", "verifier_call", 1)
    if type(instance) is not MCFGInstance:
        raise ValueError("expected MCFGInstance")
    instance.__post_init__(charge=charge)
    if charge is not None and instance.hard_tables:
        charge("table index", "index_op", len(instance.hard_tables))
    tables = tuple((t.scope, t.forbidden_tuples) for t in instance.hard_tables)
    ids, clauses = _encode_rules(instance.option_domains, instance.request_pins, tables,
                                 charge=charge, verify_inverse=True)
    return dict(num_vars=len(ids), var_id=ids, clauses=clauses, bidirectional_verified=True)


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


def _normalize_mcfg_twins(instance: MCFGInstance) -> tuple[tuple[int, ...], ...]:
    """Return the dense class number of every raw value, independently per option.

    Two values are interchangeable exactly when substituting one for the
    other preserves every forbidden row and pin. A normalized option can
    have just one value, so this quotient is not itself an MCFGInstance.
    """
    _validate(instance, MCFGInstance)
    incidence = [[[] for _ in range(d)] for d in instance.option_domains]
    for i, value in instance.request_pins:
        incidence[i][value].append(("pin",))
    for table in instance.hard_tables:
        for row in table.forbidden_tuples:
            for pos, i in enumerate(table.scope):
                incidence[i][row[pos]].append((table.table_id, row[:pos] + row[pos + 1:]))
    labels = []
    for option in incidence:
        # Filtering canonical, sorted rows at a fixed value preserves
        # lexicographic order on the remaining coordinates.
        classes = {}
        labels.append(tuple(classes.setdefault(tuple(rows), len(classes)) for rows in option))
    return tuple(labels)


def _minimal_denial_support(source):
    """Delete dispensable coordinates, keeping each surviving rule intact."""
    support = tuple(range(len(source.option_domains)))
    for i in reversed(support):
        smaller = tuple(j for j in support if j != i)
        if next(_local_rows(source, smaller), None) is None:
            support = smaller
    return support


def _normalized_face_cnf(instance, support):
    """Restrict first, then recompute twin classes and their one-hot CNF.

    Omitted options are inert until compacting the indices. This also
    covers faces below the four-option wire minimum and singleton classes.
    """
    index = {i: j for j, i in enumerate(support)}
    face = replace(instance,
                   visible_options=tuple(i for i in instance.visible_options if i in index),
                   request_pins=tuple(p for p in instance.request_pins if p[0] in index),
                   hard_tables=tuple(t for t in instance.hard_tables if set(t.scope) <= index.keys()))
    classes = _normalize_mcfg_twins(face)
    widths = tuple(len(set(classes[i])) for i in support)
    pins = tuple((index[i], classes[i][v]) for i, v in face.request_pins)
    tables = []
    for table in face.hard_tables:
        scope = tuple(index[i] for i in table.scope)
        rows = {tuple(classes[i][v] for i, v in zip(table.scope, row, strict=True))
                for row in table.forbidden_tuples}
        tables.append((scope, rows))
    _, clauses = _encode_rules(widths, pins, tables)
    return widths, frozenset(map(frozenset, clauses))


def _excludes_restricted_containment(source, target, fibers):
    """Test every choice of one target representative per source core option."""
    core = _minimal_denial_support(source)
    widths, source_cnf = _normalized_face_cnf(source, core)
    for support in product(*(fibers[i] for i in core)):
        # A feasible face cannot contain a denial. This prunes auxiliary
        # representatives without enumerating the full target product.
        if next(_local_rows(target, support), None) is not None:
            continue
        sizes, target_cnf = _normalized_face_cnf(target, support)
        if source_cnf <= target_cnf:
            return False
        # As on the full roots, withhold credit when a renamed copy
        # remains possible on an infeasible face of the same widths.
        if sorted(widths) == sorted(sizes):
            return False
    return True


def _excludes_cfg_containment(source_classes, target_classes, target):
    """Rule out even a renamed copy of the normalized source CNF.

    A typed copy needs one target option of the same normalized width per
    source option (the one-hot clauses). Every such induced target must
    itself be UNSAT to contain the denied source. Refuse credit if these
    tests leave a candidate, including isomorphic full endpoints.
    """
    sizes = Counter(len(set(values)) for values in source_classes)
    widths = tuple(len(set(values)) for values in target_classes)
    if not sizes <= Counter(widths):
        return True
    for indices in combinations(range(len(widths)), len(source_classes)):
        if Counter(widths[i] for i in indices) == sizes:
            if len(indices) == len(widths) or next(_local_rows(target, indices), None) is None:
                return False
    return True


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

    source_classes = _normalize_mcfg_twins(source)
    target_classes = _normalize_mcfg_twins(target)
    # A proper quotient has to identify two distinguishable target
    # values. Extra aliases, even under a permutation, do not qualify.
    if (not any(values[a] == values[b] and labels[a] != labels[b]
                for values, labels in zip(value_maps, target_classes)
                for a, b in combinations(range(len(values)), 2))
            or not _excludes_cfg_containment(source_classes, target_classes, target)):
        return _TRIVIAL_CFG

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
    strict = False
    for scope in sorted(scopes):
        indices = tuple(i for j in scope for i in fibers[j])
        if len(indices) == n:
            return "GLOBAL_SCOPE"
        representatives = tuple(fibers[j][0] for j in scope)
        bans = {r for t in source.hard_tables if t.scope == scope for r in t.forbidden_tuples}
        images = set()
        for row in _local_rows(target, indices):
            image = tuple(value_maps[i][row[i]] for i in representatives)
            if image in bans or any(j in pins and pins[j] != v for j, v in zip(scope, image)):
                return "LOCAL_IMPLICATION"
            images.add(tuple(source_classes[j][v] for j, v in zip(scope, image)))
        if not images:
            return "EMPTY_LOCAL_SUPPORT"
        # Exhibit an allowed local source row with no target preimage,
        # modulo source twins. No global UNSAT implication can witness this.
        if not strict:
            strict = any(tuple(source_classes[j][row[j]] for j in scope) not in images
                         for row in _local_rows(source, scope))
    if not strict or not _excludes_restricted_containment(source, target, fibers):
        return _TRIVIAL_CFG
    return None


def verify_mcfg_quotient_transport(
    *, source: MCFGInstance, target: MCFGInstance, option_map: tuple[int, ...],
    value_maps: tuple[tuple[int, ...], ...], source_cnf_clauses: tuple[Clause, ...],
    source_lrat_steps: tuple[RUPStep, ...], target_lrat_steps: tuple[RUPStep, ...],
    source_version: str, expected_source_version: str, map_depends_on_answer: bool = False,
) -> tuple[bool, str]:
    """Check target-to-source option and value maps and replay both original roots.

    option_map[i] names the source coordinate of target option i, with value
    translation value_maps[i]. Check a strict local projection after twin
    normalization. Novelty, cost and reuse require separate evidence.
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


def _valid_clause(clause, num_vars, *, charge=None, assumptions=None):
    if type(clause) is not tuple:
        return False
    seen = set()
    for lit in clause:
        if charge is not None:
            phase = "base validation" if assumptions is None else "addition validation"
            charge(phase, "literal_inspect", 1)
        if type(lit) is not int or not 1 <= abs(lit) <= num_vars or abs(lit) in seen:
            return False
        seen.add(abs(lit))
        if assumptions is not None:
            if charge is not None:
                charge("rup", "clause_propagate", 1)
            assumptions.add(-lit)
    return True


def verify_positive_rup_lrat(
    num_vars: int, base_clauses: tuple[Clause, ...], steps: tuple[RUPStep, ...], *, charge=None,
) -> tuple[bool, str]:
    """Replay the positive-hint, addition-only fragment. No implicit propagation."""
    if charge is not None:
        charge("rup", "verifier_call", 1)
    if (type(num_vars) is not int or not 1 <= num_vars < 2**63
            or type(base_clauses) is not tuple):
        return False, "BASE"
    clauses = []
    for row in base_clauses:
        if charge is not None:
            charge("base install", "index_op", 1)
        if not _valid_clause(row, num_vars, charge=charge):
            return False, "BASE"
        clauses.append(row)
    if type(steps) is not tuple or not steps:
        return False, "MISSING_EMPTY"
    for index, step in enumerate(steps):
        if charge is not None:
            charge("rup", "replay_step", 1)
        if type(step) is not tuple or len(step) != 3:
            return False, "STEP"
        cid, clause, hints = step
        if type(cid) is not int or cid != len(clauses) + 1:
            return False, "CLAUSE_ID"
        trail = set()
        if not _valid_clause(clause, num_vars, charge=charge, assumptions=trail):
            return False, "CLAUSE"
        if not clause and index != len(steps) - 1:
            return False, "TRAILING_DATA"
        if type(hints) is not tuple or not hints:
            return False, "MISSING_CONFLICT"
        # Negate this clause only. Assumptions and units expire after each step.
        for position, hint in enumerate(hints):
            if charge is not None:
                charge("rup", "replay_step", 1)
            if type(hint) is not int or not 1 <= hint < cid:
                return False, "HINT_ID"
            if charge is not None:
                charge("hint lookup", "index_op", 1)
            unit = None
            for lit in clauses[hint - 1]:
                if charge is not None:
                    charge("hint literals", "literal_inspect", 1)
                if lit in trail:
                    return False, "SATISFIED_HINT"
                if -lit not in trail:
                    if unit is not None:
                        return False, "NON_UNIT"
                    unit = lit
            if position == len(hints) - 1:
                if charge is not None:
                    charge("rup", "conflict_analyze", 1)
                if unit is not None:
                    return False, "NO_CONFLICT"
            elif unit is None:
                return False, "EARLY_CONFLICT"
            else:
                if charge is not None:
                    charge("rup", "clause_propagate", 1)
                trail.add(unit)
        if charge is not None:
            charge("addition install", "index_op", 1)
        clauses.append(clause)
    return (True, "OK") if not clauses[-1] else (False, "MISSING_EMPTY")


# Only validated numbers cross this boundary. The two programs below own
# every identifier, definition, proof term and tactic used in the sandbox.
_LEAN_UNIT = """import Std.Tactic.BVDecide.LRAT.Checker
open Std.Tactic.BVDecide.LRAT
set_option maxHeartbeats 6000000
set_option maxRecDepth 4096
abbrev Row := List Nat
abbrev Pin := Nat × Nat
abbrev Face := Row × Row
structure CFG where
  domains : Row
  visible : Row
  pins : List Pin
  tables : List (Row × List Row)

def atD {α} (xs : List α) (i : Nat) (d : α) : α := (xs.drop i).headD d
def val (xs : Row) (i : Nat) := atD xs i 1000
def readRow (xs scope : Row) := scope.map (val xs)
def coords (g : CFG) := List.range g.domains.length

def rules (g : CFG) : List (List (Pin × Bool)) :=
  let domains := (coords g).flatMap fun i =>
    let vs := List.range (val g.domains i)
    (vs.map fun v => ((i,v),true)) :: (vs.flatMap fun v =>
      (vs.drop (v+1)).map fun w => [((i,v),false),((i,w),false)])
  let pins := g.pins.map fun p => [(p,true)]
  let bans := g.tables.flatMap fun t =>
    t.2.map fun r => (t.1.zip r).map fun p => (p,false)
  domains ++ pins ++ bans.eraseDups

def indicators (g : CFG) :=
  (coords g).flatMap fun i => (List.range (val g.domains i)).map fun v => (i,v)

def holds (g : CFG) (active a : Row) : Bool :=
  a.length == g.domains.length &&
  active.all (fun i => val a i < val g.domains i) &&
  g.pins.all (fun p => !active.contains p.1 || val a p.1 == p.2) &&
  g.tables.all (fun t =>
    !(t.1.all active.contains) || !t.2.contains (readRow a t.1))

def rows : Row → List Row
  | [] => [[]]
  | d :: ds => (List.range d).flatMap fun v => (rows ds).map (v :: ·)

def locals (g : CFG) (active : Row) :=
  let ds := (coords g).map fun i => if active.contains i then val g.domains i else 1
  (rows ds).filter (holds g active)

theorem both {a b : Bool} (h : (a && b) = true) : a = true ∧ b = true := by
  cases a <;> cases b <;> cases h
  exact ⟨rfl, rfl⟩

theorem every {x : Row} {xs : List Row} {p : Row → Bool}
    (hx : x ∈ xs) (h : xs.all p = true) : p x = true := by
  induction hx with
  | head => exact (both h).1
  | tail _ _ ih => exact ih (both h).2
"""

_LEAN_CHECKS = """
theorem q2TranslationCFG :
    (rules target).map (List.map fun p => ((indicators target).idxOf p.1, p.2)) = cnf ∧
    cnf.map (List.map fun p => (atD (indicators target) p.1 (99,99), p.2)) = rules target :=
  ⟨rfl, rfl⟩

def active (mask : Row) := (coords target).filter fun i => val mask i == 1
def minus (i : Nat) := (coords target).filter (· != i)

theorem q2RestrictionCFG :
    locals target core = [] ∧ core.all (fun i => val excluded i == 1) = true ∧
    core.all (fun i => !(locals target (minus i)).isEmpty) = true := ⟨rfl,rfl,rfl⟩

def fiber (s : Row) := (coords target).filter fun i => s.contains (val omap i)
def image (i v : Nat) := val (atD vmaps i []) v
def project (a : Row) :=
  (coords src).map fun j =>
    let i := (fiber [j]).headD 1000
    image i (val a i)

def preserves (s : Row) :=
  let is := fiber s
  let xs := locals target is
  !xs.isEmpty && xs.all fun a =>
    let b := project a
    holds src s b && is.all fun i => image i (val a i) == val b (val omap i)

def typed :=
  (coords target).all (fun i =>
    let j := val omap i
    let vs := atD vmaps i []
    j < src.domains.length && vs.length == val target.domains i &&
    vs.all (fun v => v < val src.domains j)) &&
  (coords src).all (fun j => !(fiber [j]).isEmpty &&
    (src.visible.contains j == (target.visible.map (val omap)).contains j))

theorem q2ProjectionCFG : typed = true ∧
    (coords src).all (fun j => preserves [j]) = true ∧
    src.tables.all (fun t => preserves t.1) = true := ⟨rfl,rfl,rfl⟩

def scopes := (coords target).flatMap fun i =>
  [i] :: ((coords target).drop (i+1)).map (fun j => [i,j])
def faceOK (w : Face) :=
  w.1.length == target.domains.length && w.1.all (· < 2) &&
  !(core.all (fun i => val w.1 i == 1)) &&
  holds target (active w.1) w.2 && !holds target (coords target) w.2
def agrees (s : Row) :=
  let w := choose s
  faceOK w && decide (readRow w.1 s = readRow excluded s)

theorem q2O5Separation (s : Row) (hs : s ∈ scopes) (old : Row → Bool)
    (ok : ∀ w : Face, faceOK w = true → old (readRow w.1 s) = true) :
    old (readRow excluded s) = true := by
  have allScopes : scopes.all agrees = true := by with_unfolding_all rfl
  have ev := both (every hs allScopes)
  exact (of_decide_eq_true ev.2 : readRow (choose s).1 s = readRow excluded s) ▸ ok (choose s) ev.1

-- Keep the platform-specific hash buckets abstract. These proved lookup laws
-- let cbv produce a kernel proof for every LRAT propagation step.
open Std.Tactic.BVDecide.LRAT.Internal
attribute [cbv_opaque] Assignment.insert Assignment.empty
attribute [cbv_eval] Assignment.get?_empty

@[cbv_eval] theorem lookup (a : Assignment) (k i : Nat) (b : Bool) :
    (a.insert k b).get? i = if i == k then some b else a.get? i := by
  by_cases h : i = k
  · simp [h]
  · simp [h, Assignment.get?_insert_of_ne (Ne.symm h)]

def q2Root : Std.Sat.CNF Nat := ⟨(cnf.map (.ofLiterals ·)).toArray⟩
theorem q2LRATDenial : q2Root.Unsat :=
  check_sound proof q2Root (by cbv)
"""


def _lean_list(items, render=str):
    return "[" + ",".join(map(render, items)) + "]"


def _lean_fsm(fsm):
    sat, cert = mfsm_exact_reachability_oracle(fsm)
    root = f"""
def initial : Row := {_lean_list(fsm.init_states)}
def bad : Row := {_lean_list(fsm.bad_states)}
def transitions : List Row := {_lean_list(fsm.transitions, _lean_list)}
"""
    if sat:
        start, path = cert
        return root + f"""
def inputs : Row := {_lean_list(path)}
def finish := inputs.foldl (fun s u => val (atD transitions s []) u) {start}
theorem q2DirectFSM :
    initial.contains {start} = true ∧ inputs.all (· < 4) = true ∧
    bad.contains finish = true := ⟨rfl,rfl,rfl⟩
"""
    return root + f"""
def inv : Row := {_lean_list(sorted(cert))}
theorem q2DirectFSM :
    initial.all inv.contains = true ∧
    inv.all (fun i => i < transitions.length && !bad.contains i &&
      (atD transitions i []).all inv.contains) = true := ⟨rfl,rfl⟩
"""


def _lean_cfg(root):
    tables = _lean_list(f"({_lean_list(t.scope)},{_lean_list(t.forbidden_tuples, _lean_list)})"
                        for t in root.hard_tables)
    return (f"⟨{_lean_list(root.option_domains)},{_lean_list(root.visible_options)},"
            f"{_lean_list(root.request_pins)},{tables}⟩")


def _lean_cfg_inputs(claim, clauses, steps):
    """Serialize both endpoints and the *original*, ordered, one-based proof."""
    target, quotient = claim["instance"], claim["quotient"]
    support = claim.get("derived_scope") or tuple(range(len(target.option_domains)))

    def witness(scope):
        mask, row = claim["witnesses"][scope]
        values = iter(row)
        full = _lean_list(next(values) if b else d
                          for b, d in zip(mask, target.defaults, strict=True))
        return f"({_lean_list(scope)},({_lean_list(mask)},{full}))"

    def action(step):
        cid, row, hints = step
        prefix = f".addRup {cid} #{_lean_list(row)}" if row else f".addEmpty {cid}"
        return f"{prefix} #{_lean_list(hints)}"

    # Std.Sat.CNF uses zero-based atoms. IntAction expects DIMACS literals.
    def clause(row):
        return _lean_list(f"({abs(lit) - 1},{'true' if lit > 0 else 'false'})" for lit in row)

    return f"""
def src : CFG := {_lean_cfg(quotient["source"])}
def target : CFG := {_lean_cfg(target)}
def core : Row := {_lean_list(support)}
def excluded : Row := {_lean_list(claim["excluded_point"])}
def omap : Row := {_lean_list(quotient["option_map"])}
def vmaps : List Row := {_lean_list(quotient["value_maps"], _lean_list)}
def choices : List (Row × Face) := {_lean_list(sorted(claim["witnesses"]), witness)}
def choose (s : Row) : Face := ((choices.find? (fun p => p.1 == s)).getD ([],([],[]))).2
def cnf : List (List (Nat × Bool)) := {_lean_list(clauses, clause)}
def proof : Array IntAction := #{_lean_list(steps, action)}
"""


def _lean_default(formalism):
    from .generator import generate_q2_fixture_suite

    panel = generate_q2_fixture_suite(master_seed="lean-audit", formalism=formalism)
    return panel["groups"][0]["evaluator_sealed"]["enlargement"]


def _lean_linked_cfg(target):
    """Recover the D1 rules from a generated D2 lift without a supplied map."""
    from .generator import _enlargement, _probe

    _validate(target, MCFGInstance)
    tables = target.hard_tables
    if (target.option_domains != (2, 2, 4, 2, 3, 4)
            or tuple(t.scope for t in tables[:4]) != ((0, 1), (1, 2), (2, 3), (3, 0))
            or tuple(t.scope for t in tables[4:]) != ((0, 1), (0, 4, 5), (0, 4, 5), (2, 0))
            or {t.table_id for t in tables} != {f"t{i}" for i in range(8)}):
        raise ValueError("supply a complete O5 witness for a non-D2 target")
    # Take representatives 0 and 1 of each parity class. The original
    # coupling survives unchanged. The three refinement rules belong to D2.
    edges = tuple(replace(t, forbidden_tuples=tuple(r for r in t.forbidden_tuples if max(r) < 2))
                  for t in tables[:4])
    source = replace(target, instance_id=target.instance_id + "/quotient",
                     option_domains=(2,) * 4 + target.option_domains[4:],
                     hard_tables=(*edges, tables[5]))
    probe = _probe(source, target)
    if not probe["checked_neg_link"]:
        raise ValueError("expected a linked D2 denial")
    try:
        return _enlargement(probe)
    except StopIteration as exc:
        raise ValueError("missing D2 one-deletion witness") from exc


def verify_q2_lean435_boundary(
    mfsm_instance=None, mcfg_instance=None, mcfg_lrat_steps=None, o5_witness=None,
) -> dict:
    """Audit a trace/invariant and a linked CFG denial in a fresh pinned sandbox.

    o5_witness supplies the complete verify_enlargement_o1_o5 arguments,
    including the quotient. For generated linked D2 targets, the quotient
    can be reconstructed if only the scope dictionary or target is supplied.
    All five CFG declarations use one and the same target.
    """
    from hashlib import sha256

    from hegel_dual.adapters import lean435_verifier as lean
    from .spec import canonical_sha256

    forbidden = re.compile(r"\b(?:sorry\w*|admit|axiom|native_decide|ofReduce\w*|trustCompiler)\b")
    if forbidden.search(_LEAN_UNIT + _LEAN_CHECKS):
        raise ValueError("forbidden Lean shortcut")
    if type(o5_witness) is dict and "instance" in o5_witness:
        claim = o5_witness
    else:
        claim = _lean_default("M-CFG") if mcfg_instance is None else _lean_linked_cfg(mcfg_instance)
        if o5_witness is not None:
            claim = dict(claim, witnesses=o5_witness)
    if mcfg_instance is None:
        mcfg_instance = claim["instance"]
    _validate(mcfg_instance, MCFGInstance)
    if claim["instance"] != mcfg_instance or not verify_enlargement_o1_o5(**claim)[0]:
        raise ValueError("invalid or mismatched CFG O5 witness")
    cnf = reconstruct_mcfg_cnf(mcfg_instance)
    if mcfg_lrat_steps is None:
        mcfg_lrat_steps = claim["quotient"]["target_lrat_steps"]
    if not verify_positive_rup_lrat(cnf["num_vars"], cnf["clauses"], mcfg_lrat_steps)[0]:
        raise ValueError("invalid CFG LRAT proof")
    if mfsm_instance is None:
        mfsm_instance = _lean_default("M-FSM")["instance"]
    program = (_LEAN_UNIT + _lean_fsm(mfsm_instance)
               + _lean_cfg_inputs(claim, cnf["clauses"], mcfg_lrat_steps) + _LEAN_CHECKS)
    if forbidden.search(program):
        raise ValueError("forbidden Lean shortcut")
    lean._check_pins()
    version = lean._run(("/lean/bin/lean", "--version")).require().strip()
    if not version.startswith("Lean (version 4.35.0,") or lean.COMMIT not in version:
        raise ValueError("unqualified Lean version")
    checker = "Std.Tactic.BVDecide.LRAT.check_sound"
    direct = ("q2DirectFSM", "q2TranslationCFG", "q2RestrictionCFG", "q2ProjectionCFG",
              "q2O5Separation")
    names = (*direct, checker, "q2LRATDenial")
    first = program.count("\n") + 1
    source = program + "".join(f"#print axioms {name}\n" for name in names)
    result = lean._run(lean._CHECK, source)
    result.require()
    messages = lean._messages(result)
    if result.err or len(messages) != len(names):
        raise ValueError("unexpected Lean diagnostics")
    audits = {name: lean._axioms(messages, name, line)
              for line, name in enumerate(names, first)}
    if (any(audits[name] for name in direct) or audits[checker] != lean.ALLOWED_TRUST_AXIOMS
            or audits["q2LRATDenial"] != lean.ALLOWED_TRUST_AXIOMS):
        raise ValueError("unexpected Lean dependencies")
    return dict(passed=True, version=version, direct_axioms=sorted(audits["q2DirectFSM"]),
                lrat_axioms=sorted(audits["q2LRATDenial"]), checker_axioms=sorted(audits[checker]),
                theorem_axioms={name: sorted(axioms) for name, axioms in audits.items()},
                source_sha256=sha256(source.encode()).hexdigest(),
                mfsm_sha256=canonical_sha256(mfsm_instance), mcfg_sha256=canonical_sha256(mcfg_instance),
                cnf_clauses=len(cnf["clauses"]), lrat_steps=len(mcfg_lrat_steps),
                o5_scopes=len(claim["witnesses"]))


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
    assignment = tuple(lifted)
    return (verify_mcfg_assignment(face, assignment)
            and not verify_mcfg_assignment(root, assignment))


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
        if type(quotient) is not dict or quotient.get("target") != instance:
            return False, "O3_QUOTIENT"
        valid, reason = verify_mcfg_quotient_transport(**quotient)
        if not valid:
            return False, reason if reason == _TRIVIAL_CFG else "O3_QUOTIENT"
        if not _check_obstruction(instance, support):
            return False, "O3_FACE"
        # An old injection must cover H, else it denies a feasible subface.
        # Even the largest available source domains must fit all target
        # values on H. Fail closed if this size argument is inconclusive.
        source = quotient["source"]
        # Check the actual submitted obstruction as well. It may contain
        # several members of a fiber, or be given in a different order.
        mapped = sorted(support, key=quotient["option_map"].__getitem__)
        sizes, source_cnf = _normalized_face_cnf(source, _minimal_denial_support(source))
        required, target_cnf = _normalized_face_cnf(instance, mapped)
        if source_cnf <= target_cnf:
            return False, _TRIVIAL_CFG
        sizes, required = sorted(sizes, reverse=True), sorted(required, reverse=True)
        if len(sizes) >= len(required) and all(a <= b for a, b in zip(required, sizes)):
            return False, "O2_INJECTION_NOT_EXCLUDED"
        accepted = {mask for mask in product((0, 1), repeat=n)
                    if not all(mask[i] for i in support)}
        core = tuple(_presence(mask, n) for mask in protected_core)

    if not all(map(old_accepts, accepted)):
        return False, "O1_REPLAY"
    if not old_accepts(excluded):
        return False, "O2"
    # Check failure of the entire old grammar independently of the
    # submitted O5 witnesses. Even the strongest sound table on each
    # unary or binary scope must admit the excluded projection. Signed
    # bits, constants and single-option recodings preserve that agreement.
    for scope in scopes:
        if not any(all(point[i] == excluded[i] for i in scope) for point in accepted):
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
